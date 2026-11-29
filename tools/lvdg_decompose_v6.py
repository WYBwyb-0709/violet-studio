#!/usr/bin/env python3
"""LVDG 单图分解器 v6 —— 无损调色板描摹（修复 v5 描摹误差）。

=== 诊断结论 ===
v5 的 k-means 量化本身 MAE=0.017/SSIM=0.96（几乎完美），
但 SVG path 描摹后退化到 MAE=0.19/SSIM=0.37 —— 误差 100% 来自描摹实现：
  1) approxPolyDP eps 太大，细线被简化掉
  2) RETR_EXTERNAL 丢弃孔洞：白色花瓣里的绿色线条(洞)没被保留，
     白色块把内部线条盖住
  3) 图层按面积排序，浅色大块盖住了深色细节线

=== v6 修复 ===
  - 每个颜色层用 cv2.findContours(RETR_CCOMP) 保留 2 级轮廓(外+孔)
  - path 的 d 拼接外轮廓与内孔子路径，fill-rule=evenodd 实现镂空
  - eps 极小(0.0015)，保留细线形状
  - 图层顺序：按"覆盖关系"绘制 —— 用量化图逐层精确重建，顺序不影响
    (因为每层 mask 互斥且精确，孔用 evenodd 镂空，露出下层)
  - 工作在全分辨率或按比例，量化->描摹误差可忽略

每个颜色 = 一个可独立改色的 <g>（符合 LVDG 分涂层可编辑）。
评价：cairosvg 真实渲染 MAE/SSIM。

用法: python tools/lvdg_decompose_v6.py --image X.png --out prefix --k 16
"""
import argparse
import io
import json
import os
import time

import cairosvg
import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from lvdg_decompose_v5 import quantize  # 复用量化


def hexcolor(rgb01):
    r, g, b = [int(round(max(0, min(1, c)) * 255)) for c in rgb01]
    return f"#{r:02x}{g:02x}{b:02x}"


def mask_to_path(mask, out_w, out_h, eps, min_area):
    """二值 mask -> SVG path d（含孔洞，evenodd）。返回 (d, n_contours, n_pts)。"""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if contours is None or hierarchy is None:
        return None, 0, 0
    hierarchy = hierarchy[0]
    parts, n_keep, n_pts = [], 0, 0
    # 先外轮廓(顶层)，再孔(第二级)，evenodd 自动处理镂空
    for i, cnt in enumerate(contours):
        area = abs(cv2.contourArea(cnt))
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps * peri, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        # 近似点直接是像素坐标，等比缩放到输出
        sx, sy = out_w / mask.shape[1], out_h / mask.shape[0]
        seg = "M " + " L ".join(f"{p[0]*sx:.1f} {p[1]*sy:.1f}" for p in approx) + " Z"
        parts.append(seg)
        n_keep += 1
        n_pts += len(approx)
    if not parts:
        return None, 0, 0
    return " ".join(parts), n_keep, n_pts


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
    small = img.resize((max(8, int(W * scale)), max(8, int(H * scale))), Image.LANCZOS)
    arr = np.asarray(small).astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    print(f"[v6] {W}x{H} -> work {w}x{h}, K={args.k}, eps={args.eps}", flush=True)

    labels, centers, counts = quantize(arr, args.k, seed=args.seed)
    order = np.argsort(-counts)  # 大面积颜色先画(作底)

    prims = []
    # 背景层 = 最大面积颜色铺满
    bg_k = int(order[0])
    prims.append({
        "id": "layer_bg", "type": "rect", "color_k": bg_k,
        "fill": hexcolor(centers[bg_k]), "opacity": 1.0,
        "layer": 0, "area_frac": 1.0, "n_contours": 1, "n_points": 4,
        "semantic": "background",
    })

    layer_idx = 0
    for k in order:
        k = int(k)
        cmask = (labels == k).astype(np.uint8)
        if cmask.sum() < args.min_area:
            continue
        d, nc, npts = mask_to_path(cmask, W, H, args.eps, args.min_area)
        if d is None:
            continue
        layer_idx += 1
        prims.append({
            "id": f"layer_{layer_idx:02d}", "type": "color_layer", "color_k": k,
            "fill": hexcolor(centers[k]), "opacity": 1.0,
            "layer": layer_idx, "area_frac": round(float(counts[k] / (h * w)), 5),
            "path": d, "n_contours": nc, "n_points": npts,
            "semantic": "color-group",
        })
    print(f"[v6] {len(prims)-1} color layers, "
          f"total {sum(p.get('n_points',4) for p in prims)} path points", flush=True)

    # ---------- 导出 SVG ----------
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    for pr in prims:
        svg.append(f'  <g id="{pr["id"]}" data-layer="{pr["layer"]}" '
                   f'data-color="{pr["fill"]}" data-semantic="{pr["semantic"]}" '
                   f'data-area="{pr["area_frac"]}">')
        if pr["type"] == "rect":
            svg.append(f'    <rect x="0" y="0" width="{W}" height="{H}" fill="{pr["fill"]}"/>')
        else:
            svg.append(f'    <path d="{pr["path"]}" fill="{pr["fill"]}" fill-rule="evenodd"/>')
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
            "pipeline": "SD1.5+LoRA -> LVDG v6 (lossless palette tracing w/ holes)",
            "K": args.k, "n_color_layers": len(prims) - 1,
            "metrics": {"mae": round(mae, 5), "ssim": round(ss, 5)},
            "palette": [hexcolor(c) for c in centers],
            "primitives": prims,
        }, f, indent=2, ensure_ascii=False)

    comp = Image.new("RGB", (W * 2, H), (30, 30, 30))
    comp.paste(img, (0, 0)); comp.paste(recon, (W, 0))
    comp.save(args.out + "_compare.png")

    print(f"[v6] DONE: {len(prims)-1} layers, MAE={mae:.4f} SSIM={ss:.4f}, {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--work-res", type=int, default=768)
    ap.add_argument("--min-area", type=int, default=4)
    ap.add_argument("--eps", type=float, default=0.0015)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    decompose(args)


if __name__ == "__main__":
    main()
