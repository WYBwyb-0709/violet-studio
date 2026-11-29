#!/usr/bin/env python3
"""LVDG 单图分解器 v5 —— 调色板分层描摹（palette-layer tracing）。

=== 范式转变 ===
v1/v2/v3/v4 都在"猜"：切块猜色、猜残差、猜线条。对线描画/有限色调图，
最稳健的是描摹软件(potrace/Vectorizer)的做法：
  1) k-means 把图像量化到 K 个颜色（线描画 K=10~16 足够）
  2) 每个颜色 = 一个独立可编辑图层
  3) 每层：对该色 mask 做连通域 -> 轮廓 -> SVG path（多边形/贝塞尔）
  4) 每个像素精确归属一个颜色层 -> 白线作为独立图层被完整保留，不再被"均值"抹掉

=== 特性 ===
- 每个颜色层是独立 <g>，可整层改色/删除（符合 LVDG 分涂层可编辑）
- 面积最大的颜色作背景 rect 兜底，避免轮廓缝隙露底
- 支持 --smooth 用 Catmull-Rom 贝塞尔平滑（默认多边形，更精确）
- 评价：cairosvg 真实渲染 -> MAE/SSIM

用法:
  python tools/lvdg_decompose_v5.py --image X.png --out prefix --k 14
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


def hexcolor(rgb01):
    r, g, b = [int(round(max(0, min(1, c)) * 255)) for c in rgb01]
    return f"#{r:02x}{g:02x}{b:02x}"


def quantize(arr, K, seed=0):
    """arr:[h,w,3] sRGB[0,1] -> (labels[h,w], centers[K,3] sRGB[0,1], counts[K])"""
    h, w = arr.shape[:2]
    data = (arr.reshape(-1, 3) * 255).astype(np.float32)
    # 采样加速 kmeans
    rng = np.random.default_rng(seed)
    if len(data) > 60000:
        sample = data[rng.choice(len(data), 60000, replace=False)]
    else:
        sample = data
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    _, lab_small, centers = cv2.kmeans(sample, K, None, criteria, 6, cv2.KMEANS_PP_CENTERS)
    # 全图用最近中心归类
    centers_f = centers.astype(np.float32)
    # 分块算距离，避免大内存
    labels = np.empty(len(data), dtype=np.int32)
    for i in range(0, len(data), 20000):
        chunk = data[i:i + 20000]
        d = ((chunk[:, None, :] - centers_f[None, :, :]) ** 2).sum(axis=2)
        labels[i:i + 20000] = d.argmin(axis=1)
    return labels.reshape(h, w), centers_f / 255.0, np.bincount(labels, minlength=K)


def contour_path(contour, w, h, out_w, out_h, smooth, eps):
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, eps * peri, True).reshape(-1, 2)
    if len(approx) < 3:
        return None, 0
    p = approx.astype(np.float32) / np.array([w, h], dtype=np.float32)
    n = len(p)
    if not smooth or n < 4:
        d = "M " + " L ".join(f"{a*out_w:.1f} {b*out_h:.1f}" for a, b in p) + " Z"
        return d, n
    parts = [f"M {p[0,0]*out_w:.1f} {p[0,1]*out_h:.1f}"]
    for i in range(n):
        P0, P1 = p[(i - 1) % n], p[i]
        P2, P3 = p[(i + 1) % n], p[(i + 2) % n]
        C1 = P1 + (P2 - P0) / 6.0
        C2 = P2 - (P3 - P1) / 6.0
        parts.append(f"C {C1[0]*out_w:.1f} {C1[1]*out_h:.1f} "
                     f"{C2[0]*out_w:.1f} {C2[1]*out_h:.1f} "
                     f"{P2[0]*out_w:.1f} {P2[1]*out_h:.1f}")
    parts.append("Z")
    return " ".join(parts), n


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
    print(f"[v5] {W}x{H} -> work {w}x{h}, K={args.k}, smooth={args.smooth}", flush=True)

    labels, centers, counts = quantize(arr, args.k, seed=args.seed)
    order = np.argsort(-counts)  # 面积大的颜色先画
    print(f"[v5] palette: top colors " +
          ", ".join(f"{hexcolor(centers[k])}({counts[k]*100//(h*w)}%)" for k in order[:5]),
          flush=True)

    prims = []
    layers = []  # (color_k, list_of_path_dicts)
    bg_k = int(order[0])
    # 背景层：最大面积颜色铺满
    prims.append({
        "id": "prim_bg", "type": "rect", "color_k": bg_k,
        "fill": hexcolor(centers[bg_k]), "opacity": 1.0,
        "layer": 0, "area_frac": 1.0, "n_paths": 1,
    })

    for layer_idx, k in enumerate(order):
        cmask = (labels == k)
        if cmask.sum() < args.min_area:
            continue
        # 背景色那一层：整块已由 bg rect 覆盖，跳过逐连通域（除非有孤岛）
        contours, hierarchy = cv2.findContours(cmask.astype(np.uint8),
                                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        paths = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < args.min_area:
                continue
            d, nv = contour_path(cnt, w, h, W, H, args.smooth, args.eps)
            if d is None:
                continue
            paths.append({"d": d, "nv": nv, "area": round(float(area), 1)})
        if not paths:
            continue
        # 单色层可整层改色：把该色的所有 path 放一个 <g>
        layers.append((int(k), paths))

    # 按面积大小排序图层（背景已在最底）
    for li, (k, paths) in enumerate(layers):
        prims.append({
            "id": f"layer_{li:02d}", "type": "color_layer", "color_k": k,
            "fill": hexcolor(centers[k]), "opacity": 1.0,
            "layer": li + 1, "area_frac": round(float(counts[k] / (h * w)), 5),
            "n_paths": len(paths), "paths": paths,
            "semantic": "color-group",
        })

    # ---------- 导出 SVG（每个颜色一个 <g>，整层可改色）----------
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    for pr in prims:
        svg.append(f'  <g id="{pr["id"]}" data-layer="{pr["layer"]}" '
                   f'data-color="{pr["fill"]}" data-paths="{pr["n_paths"]}">')
        if pr["type"] == "rect":
            svg.append(f'    <rect x="0" y="0" width="{W}" height="{H}" fill="{pr["fill"]}"/>')
        else:
            for pd in pr["paths"]:
                svg.append(f'    <path d="{pd["d"]}" fill="{pr["fill"]}" fill-rule="evenodd"/>')
        svg.append("  </g>")
    svg.append("</svg>")
    svg_text = "\n".join(svg) + "\n"
    with open(args.out + ".svg", "w", encoding="utf-8") as f:
        f.write(svg_text)

    mae, ss, recon = render_eval(svg_text, arr_full, W, H)
    recon.save(args.out + "_rendered.png")

    n_paths = sum(p.get("n_paths", 1) for p in prims)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "source_image": args.image, "source_size": [W, H], "trigger": "violetpika",
            "pipeline": "SD1.5+LoRA -> LVDG v5 (palette-layer tracing)",
            "K": args.k, "n_color_layers": len(prims) - 1, "n_paths_total": n_paths,
            "metrics": {"mae": round(mae, 5), "ssim": round(ss, 5)},
            "palette": [hexcolor(c) for c in centers],
            "primitives": prims,
        }, f, indent=2, ensure_ascii=False)

    comp = Image.new("RGB", (W * 2, H), (30, 30, 30))
    comp.paste(img, (0, 0)); comp.paste(recon, (W, 0))
    comp.save(args.out + "_compare.png")

    print(f"[v5] DONE: {len(prims)-1} color layers, {n_paths} paths, "
          f"MAE={mae:.4f} SSIM={ss:.4f}, {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=14)
    ap.add_argument("--work-res", type=int, default=640)
    ap.add_argument("--min-area", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.006)
    ap.add_argument("--smooth", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    decompose(args)


if __name__ == "__main__":
    main()
