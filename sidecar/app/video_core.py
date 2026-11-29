"""视频风格化核心：ffmpeg 抽帧 → 逐帧风格化 → 合成回视频。

帧间稳定性（关键，踩坑后的正确路线）：
  - 不能用光流 warp 画好的笔触图——那是插值模糊，等于给画面加了一层糊。
  - 运动补偿：锚帧算一次笔触几何（方向场 + 落笔决策），中间帧用 Farneback 光流
    把几何 warp 到当前帧——笔触随画面运动（水流动/镜头平移）而移动、跟手不钉死；
    但每帧仍用锐利笔刷重画（warp 的是低频几何，不是像素图）-> 跟手且不糊。
    decision 用最近邻 warp 保二值，field 线性 warp 后方向 renormalize。
  - 手绘呼吸（phase=帧号）：每根笔毛有固定相位/周期，用帧号驱动低频正弦扰动，
    让笔触每帧都轻微游走、浓淡与飞白变化——像画师逐帧重绘。因为扰动是连续/
    每毛异相的，不会出现随机跳变。运动几何 + 呼吸 = 跟手、又活又不闪。
  - reset_every 帧重锚几何：控制累积光流漂移、让镜头切换后笔触跟上新结构。
  - anime 赛璐璐：复用首帧色板，颜色不跳。

其他：纯 CPU；按 max_size 降采样处理、成片输出原分辨率；保留音轨；可取消。
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import pipelines, style_core

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


# ---------- 运动补偿：光流 warp 笔触几何，让笔触跟随画面运动 ----------
# 关键：warp 的是低频几何(decision 掩码 + 方向场)，不是画好的笔触像素图。
# 每帧仍用锐利笔刷重画 -> 笔触跟手且不糊。之前 warp 像素图的方案会插值模糊=加一层糊，已废弃。
def _calc_flow(prev_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
    """Farneback 稠密光流：prev_gray -> cur_gray 的 (h,w,2) 位移场。"""
    return cv2.calcOpticalFlowFarneback(prev_gray, cur_gray, None, 0.5, 3, 24, 3, 5, 1.2, 0)


def _accumulate_flow(prev_cum: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """累计 锚帧->当前帧 的流：把上一累计流按本帧 delta 再搬一次再加 delta。"""
    h, w = delta.shape[:2]
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    mx = (gx + delta[..., 0]).astype(np.float32)
    my = (gy + delta[..., 1]).astype(np.float32)
    wx = cv2.remap(prev_cum[..., 0], mx, my, cv2.INTER_LINEAR)
    wy = cv2.remap(prev_cum[..., 1], mx, my, cv2.INTER_LINEAR)
    return np.stack([wx + delta[..., 0], wy + delta[..., 1]], -1)


def _warp_geometry(field, decision, flow: np.ndarray):
    """用累计光流把锚帧几何 warp 到当前帧。
    decision: 最近邻(保二值落笔掩码)；field: 线性 warp 后方向 renormalize；mag/tex 保持低频。
    """
    tx, ty, mag, tex = field[:4]
    h, w = mag.shape
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    mx = (gx + flow[..., 0]).astype(np.float32)
    my = (gy + flow[..., 1]).astype(np.float32)
    wtx = cv2.remap(tx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wty = cv2.remap(ty, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wmag = cv2.remap(mag, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wtex = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    n = np.hypot(wtx, wty) + 1e-6
    wdec = cv2.remap(decision, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) \
        if decision is not None else None
    return (wtx / n, wty / n, wmag, wtex), wdec


def _run(cmd: list[str], *, capture=False):
    return subprocess.run(
        cmd, check=True,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.PIPE if capture else subprocess.DEVNULL,
    )


def probe(video_path: str) -> dict:
    """读取视频元信息：宽、高、帧率、帧数、时长、是否有音轨。"""
    out = _run([
        FFPROBE, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration", "-of", "json", video_path,
    ], capture=True).stdout
    info = json.loads(out or b"{}")
    st = (info.get("streams") or [{}])[0]
    fmt = info.get("format", {})
    # 帧率可能是 "30000/1001"
    fps = 24.0
    rfr = st.get("r_frame_rate", "24/1")
    try:
        a, b = rfr.split("/")
        fps = float(a) / float(b) if float(b) else 24.0
    except Exception:
        pass
    duration = float(st.get("duration") or fmt.get("duration") or 0)
    nb = st.get("nb_frames")
    frames = int(nb) if nb and str(nb).isdigit() else int(round(fps * duration))
    # 音轨
    ao = _run([
        FFPROBE, "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", video_path,
    ], capture=True).stdout
    return {
        "width": int(st.get("width", 0)), "height": int(st.get("height", 0)),
        "fps": round(fps, 3), "frames": frames, "duration": round(duration, 2),
        "audio": bool((ao or b"").strip()),
    }


def decode_video(data_uri: str, path: str) -> None:
    """data URI / 裸 base64 → 本地视频文件。"""
    if data_uri.startswith("data:") and "," in data_uri:
        data_uri = data_uri.split(",", 1)[1]
    raw = base64.b64decode(data_uri)
    with open(path, "wb") as f:
        f.write(raw)


def encode_video(data: bytes) -> str:
    b64 = base64.b64encode(data).decode("ascii")
    return "data:video/mp4;base64," + b64


def stylize_video(tid: str, payload: dict) -> dict:
    """执行视频风格化，返回 {video, meta}。进度写回 pipelines.TASKS。"""
    style = payload.get("style", "oilbrush")
    max_size = int(payload.get("max_size", 720))   # 处理分辨率上限（成片保持原分辨率）
    max_frames = int(payload.get("max_frames", 600))  # 防止超长视频把 CPU 跑死
    target_fps = payload.get("fps")                # 可选：限制输出帧率
    stabilize = bool(payload.get("stabilize", True))  # 时序稳定（默认开，消除笔触闪烁）
    reset_every = max(1, int(payload.get("reset_every", 15)))  # 每 N 帧重锚几何(运动补偿防漂移)

    with tempfile.TemporaryDirectory(prefix="violet_vid_") as td:
        td = Path(td)
        src = td / "input.mp4"
        decode_video(payload["video"], str(src))

        meta = probe(str(src))
        if not meta["width"] or not meta["height"]:
            raise RuntimeError("无法读取视频，请确认文件格式（MP4/MOV/WebM）")
        if pipelines.is_cancelled(tid):
            return {}

        fps = float(target_fps) if target_fps else meta["fps"]
        # 按目标帧率抽帧
        frames_dir = td / "frames"
        frames_dir.mkdir()
        vf = f"fps={fps}"
        _run([FFMPEG, "-y", "-v", "error", "-i", str(src),
              "-vf", vf, "-vsync", "0", str(frames_dir / "f_%05d.png")])

        frame_files = sorted(frames_dir.glob("f_*.png"))
        total = min(len(frame_files), max_frames)
        if total == 0:
            raise RuntimeError("视频中没有可处理的帧")
        pipelines._set(tid, stage="逐帧绘制", progress=12, total_frames=total,
                       meta=meta, done_frames=0)

        # 处理尺寸：长边不超过 max_size，成片再放大回原分辨率
        ow, oh = meta["width"], meta["height"]
        sc = min(1.0, max_size / max(ow, oh))
        pw, ph = max(16, int(ow * sc) // 2 * 2), max(16, int(oh * sc) // 2 * 2)

        out_dir = td / "out"
        out_dir.mkdir()
        frame_meta = {}     # 帧间稳定性状态：{'field','decision'} 或 {'palette'}
        # 运动补偿状态：锚帧几何 + 锚帧->当前的累计光流。仅 paint_* 风格(有 field)启用。
        # stabilize=False 时退回"冻结几何"（不再运动补偿），仅保留呼吸；默认开。
        flow_active = stabilize and style in style_core._PAINT_CFG_KEY
        anchor_field = anchor_decision = None
        cum_flow = None
        last_gray = None
        t0 = __import__("time").time()
        for i, fp in enumerate(frame_files[:total]):
            if pipelines.is_cancelled(tid):
                return {}
            im = Image.open(fp).convert("RGB")
            small = im.resize((pw, ph), Image.LANCZOS) if (pw, ph) != (ow, oh) else im
            gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)

            paint_meta = dict(frame_meta)
            if flow_active:
                # 锚帧：重算几何、重置累计流。其余帧：光流把锚帧几何 warp 到当前帧，
                # 使笔触随画面运动(水流动/镜头平移)而移动，仍每帧锐利重绘 -> 跟手不糊。
                if i % reset_every == 0 or anchor_field is None:
                    _, fresh = style_core.apply_frame(small, style, meta={})
                    anchor_field = fresh.get("field")
                    anchor_decision = fresh.get("decision")
                    cum_flow = np.zeros((ph, pw, 2), np.float32)
                    last_gray = gray
                else:
                    delta = _calc_flow(last_gray, gray)
                    cum_flow = _accumulate_flow(cum_flow, delta)
                    last_gray = gray
                if anchor_field is not None:
                    wf, wd = _warp_geometry(anchor_field, anchor_decision, cum_flow)
                    paint_meta["field"] = wf
                    paint_meta["decision"] = wd
            else:
                # 非运动补偿路径：anime/ink/pencil 等无几何风格，或 stabilize=False 的
                # paint 风格(退回冻结几何)。周期性清空状态以跟上镜头切换。
                # meta 可能是 None(纯滤镜)或 dict(色板/几何)，统一兜底成 dict。
                if i % reset_every == 0 or frame_meta is None:
                    frame_meta = {}
                paint_meta = dict(frame_meta)

            # phase 用全局帧号（重置骨架时也不回退），保证呼吸连续；
            # 运动几何 + 每帧呼吸 = 笔触跟手、逐帧都不同、不闪不糊。
            paint_meta["phase"] = i
            styled, new_meta = style_core.apply_frame(small, style, meta=paint_meta)
            # 回写轻量状态(如 anime 色板)；paint_* 的几何由 anchor_field 维护，不回写。
            if not flow_active:
                frame_meta = new_meta
            cur = np.asarray(styled, np.float32) / 255.0

            out_im = Image.fromarray((np.clip(cur, 0, 1) * 255).astype(np.uint8))
            if out_im.size != (ow, oh):
                out_im = out_im.resize((ow, oh), Image.LANCZOS)
            out_im.save(out_dir / f"o_{i:05d}.png")

            if i % 2 == 0 or i == total - 1:
                pct = 12 + int(76 * (i + 1) / total)
                pipelines._set(tid, stage=f"逐帧绘制 {i+1}/{total}",
                               progress=pct, done_frames=i + 1)

        pipelines._set(tid, stage="合成视频", progress=90)
        out_mp4 = td / "output.mp4"
        cmd = [FFMPEG, "-y", "-v", "error",
               "-framerate", str(fps), "-i", str(out_dir / "o_%05d.png")]
        if meta["audio"]:
            cmd += ["-i", str(src)]
        cmd += ["-c:v", "libopenh264", "-b:v", "2500k", "-pix_fmt", "yuv420p"]
        if meta["audio"]:
            cmd += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd.append(str(out_mp4))
        _run(cmd)

        data = out_mp4.read_bytes()
        meta_out = dict(meta)
        meta_out.update({"processed_frames": total, "fps_out": round(fps, 3),
                         "elapsed": round(__import__("time").time() - t0, 1),
                         "size_bytes": len(data)})
        return {"video": encode_video(data), "meta": meta_out}
