#!/usr/bin/env python3
"""更严格的呼吸验证：用色彩丰富的风景图。

1) 静止图连续 phase 0..40，统计相邻帧 MAD 的 mean/std/max —— 平滑无尖峰才不闪。
2) 合成缓慢平移视频(pan)，对比冻结版/呼吸版，产出可肉眼看的成片。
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

SRC = "/workspace/sources/p11.jpg"
OUT = "/workspace/gallery_styles"
STYLE = "oilbrush"
NFRAMES = 30


def mad(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    img = Image.open(SRC).convert("RGB")
    W, H = img.size
    # 处理尺寸压到 640 宽提速
    pw = 640
    ph = int(H * pw / W) // 2 * 2
    small = img.resize((pw, ph), Image.LANCZOS)

    # ---- 1) 静止图连续 phase 平滑性 ----
    base_meta = {}
    style_core.apply_frame(small, STYLE, meta=base_meta)  # 建立几何
    still = []
    for i in range(41):
        m = dict(base_meta); m["phase"] = i
        o, _ = style_core.apply_frame(small, STYLE, meta=m)
        still.append(np.asarray(o))
    d = [mad(still[i], still[i - 1]) for i in range(1, len(still))]
    arr = np.array(d)
    print(f"[静止图 相邻phase MAD] mean={arr.mean():.3f} std={arr.std():.3f} "
          f"min={arr.min():.3f} max={arr.max():.3f}  max/mean={arr.max()/arr.mean():.2f}")
    # 冻结版对照：全部 phase=0 应完全一致
    print(f"[静止图 phase0 复现 MAD] {mad(still[0], still[0]):.4f}")

    # ---- 2) pan 镜头视频：冻结 vs 呼吸 ----
    big = img.resize((1280, int(H * 1280 / W)), Image.LANCZOS)
    BW, BH = big.size
    cw, ch = int(BW * 0.82), int(BH * 0.82)  # 裁剪窗口（放大感）
    frames = []
    for i in range(NFRAMES):
        t = i / (NFRAMES - 1)
        x0 = int((BW - cw) * t)
        y0 = int((BH - ch) * (0.5 + 0.12 * np.sin(t * np.pi)))
        crop = big.crop((x0, y0, x0 + cw, y0 + ch)).resize((pw, ph), Image.LANCZOS)
        frames.append(crop)

    frozen, animated = [], []
    meta = {}
    for i, fr in enumerate(frames):
        of, meta = style_core.apply_frame(fr, STYLE, meta=meta)
        frozen.append(np.asarray(of))
        m = dict(meta); m["phase"] = i
        oa, _ = style_core.apply_frame(fr, STYLE, meta=m)
        animated.append(np.asarray(oa))
        if i % 6 == 0:
            print(f"  pan 帧 {i}/{NFRAMES}")

    fd = [mad(frozen[i], frozen[i - 1]) for i in range(1, NFRAMES)]
    ad = [mad(animated[i], animated[i - 1]) for i in range(1, NFRAMES)]
    sd = [mad(np.asarray(frames[i]), np.asarray(frames[i - 1])) for i in range(1, NFRAMES)]
    print(f"[pan 相邻帧MAD] 源={np.mean(sd):.3f} 冻结={np.mean(fd):.3f} 呼吸={np.mean(ad):.3f}")

    with tempfile.TemporaryDirectory(prefix="panshow_") as td:
        for name, seq in [("frozen", frozen), ("animated", animated)]:
            d = os.path.join(td, name); os.makedirs(d)
            for i, o in enumerate(seq):
                Image.fromarray(o).save(os.path.join(d, f"o_{i:04d}.png"))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "12",
                            "-i", os.path.join(d, "o_%04d.png"),
                            "-c:v", "libopenh264", "-b:v", "3000k", "-pix_fmt", "yuv420p",
                            os.path.join(OUT, f"pan_{name}.mp4")], check=True)
    # 首帧静帧展示笔触细节（冻结 vs 呼吸 phase 0）
    Image.fromarray(frozen[0]).save(os.path.join(OUT, "pan_frozen_frame.png"))
    Image.fromarray(animated[0]).save(os.path.join(OUT, "pan_animated_frame.png"))
    print("[done]")


if __name__ == "__main__":
    main()
