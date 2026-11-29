#!/usr/bin/env python3
"""验证"手绘呼吸"笔触：逐帧变化 + 不闪。

产出（写到 /workspace/gallery_styles/）：
  - breath_frozen.mp4  冻结几何（旧行为：笔触每帧相同）
  - breath_animated.mp4 冻结骨架 + 每帧呼吸（新行为）
  - breath_still_phases.png 同一张静止图用不同 phase 渲染的笔触对比
  - 打印帧间 MAD / 高频差指标
"""
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sidecar", "app"))
import style_core  # noqa: E402

SRC = "/root/.pyenv/versions/3.11.1/lib/python3.11/site-packages/gradio/media_assets/videos/world.mp4"
OUT = "/workspace/gallery_styles"
STYLE = "oilbrush"
N = 18  # 处理帧数


def frame_stats(frames):
    """相邻帧 MAD 与高频差（拉普拉斯能量）。"""
    mads, hfs = [], []
    for a, b in zip(frames, frames[1:]):
        mads.append(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
        la = cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
        lb = cv2.Laplacian(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
        hfs.append(np.abs(la - lb).mean())
    return float(np.mean(mads)), float(np.mean(hfs))


def main():
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="breath_") as td:
        fd = os.path.join(td, "f")
        os.makedirs(fd)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", SRC,
                        "-vf", f"select='between(n,120,120+{N}-1)'", "-vsync", "0",
                        os.path.join(fd, "f_%03d.png")], check=True)
        files = sorted(os.listdir(fd))
        frames = [np.asarray(Image.open(os.path.join(fd, f)).convert("RGB")) for f in files]
        print(f"[info] 源帧 {len(frames)} 张 {frames[0].shape}")

        frozen, animated = [], []
        meta_frozen = {}
        for i, fr in enumerate(frames):
            im = Image.fromarray(fr)
            # 冻结版：完全不传 phase -> 旧行为
            of, meta_frozen = style_core.apply_frame(im, STYLE, meta=meta_frozen)
            frozen.append(np.asarray(of))
            # 呼吸版：复用同一套几何 meta_frozen，仅注入 phase -> 唯一变量=呼吸
            m = dict(meta_frozen)
            m["phase"] = i
            oa, _ = style_core.apply_frame(im, STYLE, meta=m)
            animated.append(np.asarray(oa))
            if i % 4 == 0:
                print(f"  帧 {i}/{len(frames)}")

        mf = frame_stats(frozen)
        ma = frame_stats(animated)
        src = frame_stats(frames)
        print(f"[源视频]   MAD={src[0]:.3f}  高频差={src[1]:.3f}")
        print(f"[冻结版]   MAD={mf[0]:.3f}  高频差={mf[1]:.3f}")
        print(f"[呼吸版]   MAD={ma[0]:.3f}  高频差={ma[1]:.3f}")

        # 静止帧：同一张图不同 phase，证明笔触本身在变（画面内容不变）
        still = frames[3]
        base_meta = {}
        still_outs = []
        # 先建立几何（不传 phase，纯稳定）
        style_core.apply_frame(Image.fromarray(still), STYLE, meta=base_meta)
        for p in [0, 8, 16, 24, 32]:
            m = dict(base_meta); m["phase"] = p
            o, _ = style_core.apply_frame(Image.fromarray(still), STYLE, meta=m)
            still_outs.append(np.asarray(o))
        # 拼成一行对比图
        hs, ws = still_outs[0].shape[:2]
        strip = Image.new("RGB", (ws * len(still_outs), hs), (20, 20, 20))
        for k, o in enumerate(still_outs):
            strip.paste(Image.fromarray(o), (k * ws, 0))
        strip.save(os.path.join(OUT, "breath_still_phases.png"))
        sd = [np.abs(still_outs[0].astype(np.float32) - o.astype(np.float32)).mean()
              for o in still_outs[1:]]
        print(f"[静止帧 phase 差异] phase0 vs 8/16/24/32 = {[round(x,3) for x in sd]}")

        # 合成两个视频
        for name, seq in [("frozen", frozen), ("animated", animated)]:
            d = os.path.join(td, name); os.makedirs(d)
            for i, o in enumerate(seq):
                Image.fromarray(o).save(os.path.join(d, f"o_{i:04d}.png"))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "12",
                            "-i", os.path.join(d, "o_%04d.png"),
                            "-c:v", "libopenh264", "-b:v", "2500k", "-pix_fmt", "yuv420p",
                            os.path.join(OUT, f"breath_{name}.mp4")], check=True)
        print("[done] 视频与对比图已写出")


if __name__ == "__main__":
    main()
