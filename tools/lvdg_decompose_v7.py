#!/usr/bin/env python3
"""LVDG 单图分解器 v7 —— 确定性无损调色板描摹（run-length path）。

=== 为什么是 v7 ===
v5/v6 用 findContours+evenodd，白色层的"背景连通域"被 evenodd 填满整幅，
导致重建崩坏（MAE 0.16~0.19），而纯量化 MAE 仅 0.017。
诊断确认：逐层 mask paste 重建 = 量化图（误差 0）。问题 100% 在 轮廓->SVG。

=== v7 方案：run-length 行段编码 ===
对每个颜色层的二值 mask，逐行找连续像素段(run)，每段编码为 SVG path 的
矩形子路径 "M x y h w v h h -w Z"，所有段拼进一个 <path>。
- 像素级精确：与 mask 逐层 paste 完全一致，零覆盖歧义、零 evenodd 问题
- 每个颜色仍是一个独立 <g>（整层可改色），符合 LVDG 分涂层可编辑
- 相邻行同 x 范围的 run 可纵向合并成更高矩形，减少 path 数

评价：cairosvg 真实渲染 MAE/SSIM。

用法: python tools/lvdg_decompose_v7.py --image X.png --out prefix --k 16
"""
import argparse
import io
import json
import os
import time

import cairosvg
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from lvdg_decompose_v5 import quantize


def hexcolor(rgb01):
    r, g, b = [int(round(max(0, min(1, c)) * 255)) for c in rgb01]
    return f"#{r:02x}{g:02x}{b:02x}"


def mask_to_runs(mask):
    """二值 mask[h,w] -> 矩形列表 (x,y,w,h)，纵向合并相邻行相同 x 段。"""
    h, w = mask.shape
    # 先逐行提取 run
    row_runs = []  # list of list of (x0,x1)
    for y in range(h):
        row = mask[y].astype(np.int8)
        d = np.diff(np.pad(row, (1, 1)))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        row_runs.append(list(zip(starts.tolist(), ends.tolist())))

    # 纵向合并：跟踪上一行各 run (x0,x1)->(y_start)
    active = {}  # (x0,x1) -> y_start
    rects = []
    for y in range(h):
        cur = set(row_runs[y])
        # 结束不再延续的
        for key in list(active):
            if key not in cur:
                y0 = active.pop(key)
                rects.append((key[0], y0, key[1] - key[0], y - y0))
        # 开始新的
        for key in cur:
            if key not in active:
                active[key] = y
    for key, y0 in active.items():
        rects.append((key[0], y0, key[1] - key[0], h - y0))
    return rects


def rects_to_path(rects, sx, sy):
    """矩形列表 -> SVG path d（每矩形一个闭合子路径）。"""
    parts = []
    for x, y, rw, rh in rects:
        X, Y, W, Hh = x * sx, y * sy, rw * sx, rh * sy
        parts.append(f"M{X:.1f} {Y:.1f}h{W:.1f}v{Hh:.1f}h{-W:.1f}Z")
    return " ".join(parts)


def render_eval(svg_text, orig, W, H):
    png = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"),
                           output_width=W, output_height=H)
    im = Image.open(io.BytesIO(png)).convert("RGB")
    rec = np.asarray(im).astype(np.float32) / 255.0
    mae = float(np.mean(np.abs(rec - orig)))
    ss = float(structural_similarity(orig, rec, channel_axis=2, data_range=1.0))
    return mae, ss, im


def decompose(args):
    t0 = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    arr_full = np.asarray(img).astype(np.float32) / 255.0
    scale = args.work_res / max(W, H)
    small = img.resize((max(8, int(W * scale)), max(8, int(H * scale))), Image.NEAREST)
    arr = np.asarray(small).astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    sx, sy = W / w, H / h
    print(f"[v7] {W}x{H} -> work {w}x{h}, K={args.k}", flush=True)

    labels, centers, counts = quantize(arr, args.k, seed=args.seed)
    order = np.argsort(-counts)

    prims = []
    bg_k = int(order[0])
    prims.append({
        "id": "layer_bg", "type": "rect", "color_k": bg_k,
        "fill": hexcolor(centers[bg_k]), "layer": 0,
        "area_frac": 1.0, "n_rects": 1, "semantic": "background",
    })

    for k in order:
        k = int(k)
        mask = (labels == k)
        rects = mask_to_runs(mask)
        if not rects:
            continue
        d = rects_to_path(rects, sx, sy)
        prims.append({
            "id": f"layer_{len(prims):02d}", "type": "color_layer", "color_k": k,
            "fill": hexcolor(centers[k]), "layer": len(prims) - 1,
            "area_frac": round(float(counts[k] / (h * w)), 5),
            "path": d, "n_rects": len(rects), "semantic": "color-group",
        })
    total_rects = sum(p["n_rects"] for p in prims)
    print(f"[v7] {len(prims)-1} color layers, {total_rects} merged rects", flush=True)

    # ---------- 导出 SVG ----------
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    for pr in prims:
        svg.append(f'  <g id="{pr["id"]}" data-layer="{pr["layer"]}" '
                   f'data-color="{pr["fill"]}" data-semantic="{pr["semantic"]}" '
                   f'data-rects="{pr["n_rects"]}">')
        if pr["type"] == "rect":
            svg.append(f'    <rect x="0" y="0" width="{W}" height="{H}" fill="{pr["fill"]}"/>')
        else:
            svg.append(f'    <path d="{pr["path"]}" fill="{pr["fill"]}" shape-rendering="crispEdges"/>')
        svg.append("  </g>")
    svg.append("</svg>")
    svg_text = "\n".join(svg) + "\n"
    with open(args.out + ".svg", "w", encoding="utf-8") as f:
        f.write(svg_text)

    mae, ss, recon = render_eval(svg_text, arr_full, W, H)
    recon.save(args.out + "_rendered.png")

    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "source_image": args.image, "source_size": [W, H], "trigger": "violetpika",
            "pipeline": "SD1.5+LoRA -> LVDG v7 (deterministic run-length palette tracing)",
            "K": args.k, "n_color_layers": len(prims) - 1, "n_rects": total_rects,
            "metrics": {"mae": round(mae, 5), "ssim": round(ss, 5)},
            "palette": [hexcolor(c) for c in centers],
            "primitives": prims,
        }, f, indent=2, ensure_ascii=False)

    comp = Image.new("RGB", (W * 2, H), (30, 30, 30))
    comp.paste(img, (0, 0)); comp.paste(recon, (W, 0))
    comp.save(args.out + "_compare.png")

    print(f"[v7] DONE: {len(prims)-1} layers, MAE={mae:.4f} SSIM={ss:.4f}, {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--work-res", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    decompose(args)


if __name__ == "__main__":
    main()
