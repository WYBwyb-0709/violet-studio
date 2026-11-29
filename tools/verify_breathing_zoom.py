#!/usr/bin/env python3
"""局部放大：同一张静止图在不同 phase 下的笔触细节对比。"""
import os
import sys
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sidecar", "app"))
import style_core  # noqa: E402

SRC = "/workspace/sources/p11.jpg"
OUT = "/workspace/gallery_styles/breath_zoom.png"
STYLE = "oilbrush"
PHASES = [0, 5, 10, 15, 20]

img = Image.open(SRC).convert("RGB")
W, H = img.size
pw = 640
ph = int(H * pw / W) // 2 * 2
small = img.resize((pw, ph), Image.LANCZOS)

base_meta = {}
style_core.apply_frame(small, STYLE, meta=base_meta)  # 建立几何
outs = []
for p in PHASES:
    m = dict(base_meta); m["phase"] = p
    o, _ = style_core.apply_frame(small, STYLE, meta=m)
    outs.append(o)

# 裁剪包含草地/河流/树林的局部，放大 2.2 倍
crop_box = (60, 120, 400, 300)
cw = crop_box[2] - crop_box[0]
ch = crop_box[3] - crop_box[1]
ZW = int(cw * 2.2)
ZH = int(ch * 2.2)
canvas = Image.new("RGB", (ZW * len(outs), ZH + 24), (20, 20, 20))
d = ImageDraw.Draw(canvas)
for i, (p, o) in enumerate(zip(PHASES, outs)):
    tile = o.crop(crop_box).resize((ZW, ZH), Image.LANCZOS)
    canvas.paste(tile, (i * ZW, 24))
    d.text((i * ZW + 6, 5), f"phase={p}", fill=(255, 255, 255))
canvas.save(OUT)
print("saved", OUT, canvas.size)
