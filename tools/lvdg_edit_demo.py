#!/usr/bin/env python3
"""LVDG 可编辑性演示：读取分解出的 JSON 图层栈，逐层改色/删除/重排，
用 source-over 重新渲染，证明「每个图层可独立编辑」（LVDG §7.4）。

用法:
  python tools/lvdg_edit_demo.py --stack /workspace/lvdg_out/astronaut.json
"""
import argparse
import json

import cv2
import numpy as np
from PIL import Image


def srgb_to_linear(s):
    s = np.asarray(s, dtype=np.float32)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(l):
    l = np.asarray(l, dtype=np.float32)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055)


def hex2lin(h):
    h = h.lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], dtype=np.float32)
    return srgb_to_linear(rgb)


def render(prims, W, H, scale=1.0):
    w, h = int(W * scale), int(H * scale)
    bg = hex2lin(prims[0]["fill"])
    canvas = np.tile(bg, (h, w, 1))
    for p in prims[1:]:  # 跳过背景
        poly = (np.array(p["points"]) * np.array([w, h])).astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 1)
        m = mask.astype(np.float32)[:, :, None]
        c = hex2lin(p["fill"])[None, None, :]
        canvas = c * m + canvas * (1 - m)
    return Image.fromarray((np.clip(linear_to_srgb(canvas), 0, 1) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--out", default="/workspace/lvdg_out/edit_demo.png")
    args = ap.parse_args()

    d = json.load(open(args.stack))
    prims = json.loads(json.dumps(d["primitives"]))  # deep copy
    W, H = d["source_size"]

    # 找到面积最大的非背景图层（皮卡丘身体），把它改成青色
    candidates = [p for p in prims if p["semantic"] != "background"]
    biggest = max(candidates, key=lambda p: p["area_frac"])
    old = biggest["fill"]
    biggest["fill"] = "#00d9ff"  # 改色：皮卡丘身体 -> 青色
    print(f"[edit] set_color({biggest['id']}) {old} -> #00d9ff", flush=True)

    # 删除：面积最小的一个 accent 图层（模拟删掉一个装饰斑点）
    accents = [p for p in prims if p["semantic"] == "accent"]
    if accents:
        victim = min(accents, key=lambda p: p["area_frac"])
        prims.remove(victim)
        print(f"[edit] delete({victim['id']}) accent", flush=True)

    edited = render(prims, W, H, scale=0.5)
    edited.save(args.out)
    print(f"[edit] saved edited preview: {args.out} {edited.size}", flush=True)


if __name__ == "__main__":
    main()
