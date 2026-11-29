#!/usr/bin/env python3
"""LVDG 单图分解器 v2 —— 加入线性渐变填充与精细分层。

相比 v1 的改进：
  1. 线性渐变填充（LVDG §4.1）：每个区域用 PCA 主轴取两端分位色，
     色差够大则输出 <linearGradient>，不再只有平色块 —— 保留明暗层次。
  2. 更高工作分辨率(512) + 更多图层(默认120) + 更小 DP 容差 —— 轮廓更贴合。
  3. 颜色用区域中位色（对异常像素鲁棒）。

严格遵循 /workspace/LVDG-架构设计.md §4.1/§4.2/§5.2/§5.7/§7。

用法:
  python tools/lvdg_decompose_v2.py --image X.png --out prefix \
      --n-segments 400 --target-regions 120 --work-res 512 --eps 0.012
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image
from skimage.segmentation import slic


# ---------- 颜色空间 ----------
def srgb_to_linear(s):
    s = np.asarray(s, dtype=np.float32)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(l):
    l = np.asarray(l, dtype=np.float32)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055)


def hexcolor(rgb01):
    r, g, b = [int(max(0, min(1, c)) * 255) for c in rgb01]
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------- 区域合并（连通约束） ----------
def build_adjacency(labels):
    edges = set()
    right = labels[:, 1:] != labels[:, :-1]
    down = labels[1:, :] != labels[:-1, :]
    ys, xs = np.nonzero(right)
    for y, x in zip(ys, xs):
        edges.add((int(labels[y, x]), int(labels[y, x + 1])))
    ys, xs = np.nonzero(down)
    for y, x in zip(ys, xs):
        edges.add((int(labels[y, x]), int(labels[y + 1, x])))
    return edges


def merge_regions(labels, mean_lin, target):
    n = int(labels.max()) + 1
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for a, b in build_adjacency(labels):
        pairs.append((float(np.linalg.norm(mean_lin[a] - mean_lin[b])), a, b))
    pairs.sort()
    count = n
    for d, a, b in pairs:
        if count <= target:
            break
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            count -= 1
    remap, nid = {}, 0
    for i in range(n):
        r = find(i)
        if r not in remap:
            remap[r] = nid
            nid += 1
    return np.array([remap[find(i)] for i in range(n)])[labels], nid


# ---------- 语义打标 ----------
def tag_region(cx, cy, area_frac, rgb01, edge_density):
    hsv = cv2.cvtColor((np.array(rgb01) * 255).astype(np.uint8).reshape(1, 1, 3),
                       cv2.COLOR_RGB2HSV)[0, 0]
    hue, sat, val = int(hsv[0]), int(hsv[1]) / 255.0, int(hsv[2]) / 255.0
    r, g, b = rgb01
    if cy < 0.33 and area_frac > 0.10 and (b > r * 1.05 or val > 0.8):
        return "sky"
    if cy > 0.66 and area_frac > 0.12 and (g > r * 1.05 or val < 0.45):
        return "ground"
    if 0.30 < cy < 0.70 and b > r * 1.1 and g > r * 1.05:
        return "water"
    if 35 <= hue <= 90 and sat > 0.25 and edge_density > 0.5:
        return "vegetation"
    if area_frac < 0.015 and sat > 0.4:
        return "accent"
    return "object" if area_frac > 0.015 else "accent"


# ---------- 区域渐变拟合（核心改进，LVDG §4.1） ----------
def fit_gradient(coords, colors_lin, bbox, grad_thresh):
    """用 PCA 主轴把区域像素投影，取 25%/75% 分位色。
    若两端色差 > grad_thresh 则返回渐变参数，否则返回 None。
    coords: [N,2] 像素坐标; colors_lin: [N,3] 线性光颜色; bbox=(x,y,w,h)
    """
    n = len(coords)
    if n < 12:
        return None
    c = coords.astype(np.float32)
    c -= c.mean(axis=0)
    # PCA 主轴
    cov = c.T @ c / n
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, np.argmax(vals)]
    proj = c @ axis
    lo_t, hi_t = np.percentile(proj, 25), np.percentile(proj, 75)
    lo_mask, hi_mask = proj <= lo_t, proj >= hi_t
    if lo_mask.sum() < 4 or hi_mask.sum() < 4:
        return None
    c_lo = np.median(colors_lin[lo_mask], axis=0)
    c_hi = np.median(colors_lin[hi_mask], axis=0)
    delta = float(np.linalg.norm(c_hi - c_lo))
    if delta < grad_thresh:
        return None
    # 渐变向量（线性光空间）转成 SVG 端点：取投影极值点坐标
    pmin, pmax = proj.min(), proj.max()
    if pmax - pmin < 1e-3:
        return None
    x, y, bw, bh = bbox
    # 归一化到 bbox 内的 [0,1] 坐标，供 objectBoundingBox 使用
    def to_unit(pt):
        return [float(np.clip((pt[0] + c.mean(axis=0)[0] - x) / max(bw, 1), 0, 1)),
                float(np.clip((pt[1] + c.mean(axis=0)[1] - y) / max(bh, 1), 0, 1))]
    p0 = axis * pmin + c.mean(axis=0)
    p1 = axis * pmax + c.mean(axis=0)
    u0, u1 = to_unit(p0), to_unit(p1)
    return {
        "c0": [round(float(v), 5) for v in np.clip(linear_to_srgb(c_lo), 0, 1)],
        "c1": [round(float(v), 5) for v in np.clip(linear_to_srgb(c_hi), 0, 1)],
        "x1": round(u0[0], 4), "y1": round(u0[1], 4),
        "x2": round(u1[0], 4), "y2": round(u1[1], 4),
        "delta": round(delta, 5),
    }


# ---------- 主分解 ----------
def decompose(args):
    t0 = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    scale = args.work_res / max(W, H)
    small = img.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
    arr = np.array(small).astype(np.float32) / 255.0
    lin = srgb_to_linear(arr)
    h, w = arr.shape[:2]
    print(f"[v2] {W}x{H} -> work {w}x{h}, regions={args.target_regions}, grad_thresh={args.grad_thresh}", flush=True)

    labels = slic(arr, n_segments=args.n_segments, compactness=args.compactness,
                  sigma=1, start_label=0)
    n_sp = int(labels.max()) + 1
    mean_lin = np.zeros((n_sp, 3), dtype=np.float32)
    for i in range(3):
        mean_lin[:, i] = np.bincount(labels.ravel(), weights=lin[:, :, i].ravel(), minlength=n_sp)
    mean_lin /= np.bincount(labels.ravel(), minlength=n_sp)[:, None]

    labels, n_reg = merge_regions(labels, mean_lin, args.target_regions)
    print(f"[v2] {n_sp} superpixels -> {n_reg} regions", flush=True)

    ys_grid, xs_grid = np.mgrid[0:h, 0:w]
    prims, gradients = [], []
    for rid in range(n_reg):
        mask = (labels == rid)
        if mask.sum() < args.min_area:
            continue
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt_big = max(contours, key=cv2.contourArea)
        area_px = cv2.contourArea(cnt_big)
        if area_px < args.min_area:
            continue
        peri = cv2.arcLength(cnt_big, True)
        approx = cv2.approxPolyDP(cnt_big, args.eps * peri, True).reshape(-1, 2)
        if len(approx) < 3:
            approx = cv2.approxPolyDP(cnt_big, args.eps * 0.5 * peri, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        pts = approx.astype(np.float32) / np.array([w, h], dtype=np.float32)

        # 区域像素坐标与颜色
        py, px = np.nonzero(mask)
        coords = np.stack([px, py], axis=1).astype(np.float32)
        cols = lin[py, px]
        x0, y0, bw, bh = cv2.boundingRect(cnt_big)
        grad = fit_gradient(coords.copy(), cols, (x0, y0, bw, bh), args.grad_thresh) if args.use_gradient else None

        # 中位色（线性光）
        med_lin = np.median(cols, axis=0)
        rgb01 = np.clip(linear_to_srgb(med_lin), 0, 1)
        M = cv2.moments(cnt_big)
        cx = (M["m10"] / M["m00"]) / w if M["m00"] > 0 else 0.5
        cy = (M["m01"] / M["m00"]) / h if M["m00"] > 0 else 0.5
        area_frac = area_px / (w * h)
        edge_density = peri / (2 * np.pi * np.sqrt(area_px / np.pi) + 1e-6)
        sem = tag_region(cx, cy, area_frac, rgb01, edge_density)

        gid = None
        if grad is not None:
            gid = f"grad_{len(gradients):03d}"
            gradients.append((gid, grad))

        prims.append({
            "id": f"prim_{len(prims):03d}", "type": "polygon",
            "points": [[round(float(a), 5), round(float(b), 5)] for a, b in pts],
            "fill_rgb_linear": [round(float(v), 5) for v in med_lin],
            "fill": hexcolor(rgb01), "gradient_id": gid,
            "opacity": 1.0, "paint_order": 0,
            "area_frac": round(float(area_frac), 5),
            "centroid": [round(float(cx), 4), round(float(cy), 4)],
            "semantic": sem, "n_vertices": int(len(approx)),
        })

    prims.sort(key=lambda p: -p["area_frac"])
    # 底色图元
    corners = np.concatenate([lin[0, :8], lin[-1, :8], lin[:8, 0], lin[:8, -1]], axis=0)
    bg = corners.mean(axis=0).astype(np.float32)
    bg_rgb01 = np.clip(linear_to_srgb(bg), 0, 1)
    prims.insert(0, {
        "id": "prim_bg", "type": "rect",
        "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "fill_rgb_linear": [round(float(v), 5) for v in bg],
        "fill": hexcolor(bg_rgb01), "gradient_id": None,
        "opacity": 1.0, "paint_order": 0, "area_frac": 1.0,
        "centroid": [0.5, 0.5], "semantic": "background", "n_vertices": 4,
    })
    for i, p in enumerate(prims):
        p["paint_order"] = i

    # source-over 重建（线性光）；渐变区域用两端色中点近似
    canvas = np.tile(bg, (h, w, 1))
    for p in prims[1:]:
        poly = (np.array(p["points"]) * np.array([w, h])).astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 1)
        m = mask.astype(np.float32)[:, :, None]
        c = np.array(p["fill_rgb_linear"], dtype=np.float32)[None, None, :]
        canvas = c * m + canvas * (1 - m)
    recon_srgb = np.clip(linear_to_srgb(canvas), 0, 1)
    recon = Image.fromarray((recon_srgb * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)

    # 导出 SVG（§7.1，含渐变 defs）
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    svg_path = args.out + ".svg"
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n')
        if gradients:
            f.write("  <defs>\n")
            for gid, g in gradients:
                f.write(f'    <linearGradient id="{gid}" x1="{g["x1"]}" y1="{g["y1"]}" '
                        f'x2="{g["x2"]}" y2="{g["y2"]}">\n')
                f.write(f'      <stop offset="0%" stop-color="{hexcolor(g["c0"])}"/>\n')
                f.write(f'      <stop offset="100%" stop-color="{hexcolor(g["c1"])}"/>\n')
                f.write("    </linearGradient>\n")
            f.write("  </defs>\n")
        for p in prims:
            pts = " ".join(f"{a*W:.1f},{b*H:.1f}" for a, b in p["points"])
            fill = f'url(#{p["gradient_id"]})' if p["gradient_id"] else p["fill"]
            f.write(f'  <g id="{p["id"]}" data-layer="{p["paint_order"]}" '
                    f'data-semantic="{p["semantic"]}" data-area="{p["area_frac"]}">\n')
            f.write(f'    <polygon points="{pts}" fill="{fill}" fill-opacity="{p["opacity"]}"/>\n')
            f.write("  </g>\n")
        f.write("</svg>\n")

    # JSON
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "source_image": args.image, "source_size": [W, H], "trigger": "violetpika",
            "pipeline": "SD1.5+LoRA -> LVDG v2 (gradient-aware) decomposition",
            "n_layers": len(prims), "n_gradients": len(gradients),
            "compositing": "source-over", "color_space": "linear-light fit / sRGB export",
            "gradients": [{"id": gid, **g} for gid, g in gradients],
            "primitives": prims,
        }, f, indent=2, ensure_ascii=False)

    recon.save(args.out + "_reconstructed.png")
    base = img.copy()
    comp = Image.new("RGB", (W * 2, H), (30, 30, 30))
    comp.paste(base, (0, 0)); comp.paste(recon, (W, 0))
    comp.save(args.out + "_compare.png")

    mae = float(np.mean(np.abs(recon_srgb - arr)))
    print(f"[v2] {len(prims)} layers, {len(gradients)} gradients, MAE={mae:.4f}, {time.time()-t0:.1f}s", flush=True)
    print(f"[v2] exported {svg_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-segments", type=int, default=400)
    ap.add_argument("--target-regions", type=int, default=120)
    ap.add_argument("--work-res", type=int, default=512)
    ap.add_argument("--compactness", type=float, default=10.0)
    ap.add_argument("--eps", type=float, default=0.012)
    ap.add_argument("--min-area", type=int, default=20)
    ap.add_argument("--use-gradient", action="store_true", default=True)
    ap.add_argument("--grad-thresh", type=float, default=0.04)
    args = ap.parse_args()
    decompose(args)


if __name__ == "__main__":
    main()
