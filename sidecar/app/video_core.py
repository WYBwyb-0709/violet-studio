"""视频风格化核心：ffmpeg 抽帧 → 逐帧风格化 → 合成回视频。

帧间稳定性（关键，踩坑后的正确路线）：
  - 不能用光流 warp 画好的笔触图——那是插值模糊，等于给画面加了一层糊。
  - 冻结笔触"骨架"（方向场 + 落笔决策），整段视频复用同一套笔触结构；
    颜色逐帧从当前画面采样 -> 画面内容随视频流动（是活的）。
  - 手绘呼吸（phase=帧号）：每根笔毛有固定相位/周期，用帧号驱动低频正弦扰动，
    让笔触每帧都轻微游走、浓淡与飞白变化——像画师逐帧重绘。因为扰动是连续/
    每毛异相的，不会出现随机跳变。骨架不变 + 呼吸在变 = 又活又不闪。
  - anime 赛璐璐：复用首帧色板，颜色不跳。
  - 周期 reset_every 帧重算骨架，让镜头大幅切换后笔触能跟上新画面结构。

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

import numpy as np
from PIL import Image

from . import pipelines, style_core

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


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
    reset_every = max(1, int(payload.get("reset_every", 30)))  # 每 N 帧重算几何防漂移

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
        t0 = __import__("time").time()
        for i, fp in enumerate(frame_files[:total]):
            if pipelines.is_cancelled(tid):
                return {}
            im = Image.open(fp).convert("RGB")
            small = im.resize((pw, ph), Image.LANCZOS) if (pw, ph) != (ow, oh) else im

            # 周期性重置：清空几何，让该帧按当前画面重算笔触方向/落笔决策，
            # 使镜头大幅切换后笔触能跟上新结构。其余帧沿用冻结的几何。
            if i % reset_every == 0:
                frame_meta = {}
            # phase 用全局帧号（重置骨架时也不回退），保证笔触呼吸连续平滑；
            # 冻结骨架 + 每帧呼吸 = 笔触逐帧都不同，但走向稳定、不闪、不糊。
            frame_meta["phase"] = i

            styled, frame_meta = style_core.apply_frame(small, style, meta=frame_meta)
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
