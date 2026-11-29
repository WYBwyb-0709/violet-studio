#!/usr/bin/env python3
"""LVDG 单图分解器 v3 —— 多尺度残差分层 + 贝塞尔平滑 + 半透明罩染。

=== 与 v2 的本质区别 ===
v2: 一次性 SLIC 切块 -> 每块填一个纯色/单渐变。纹理第一刀就没了。
v3: 借鉴 LVDG §4.2「图层栈 source-over」+ §5.4「闭式颜色解」的原本设计，
    改成「逐层残差拟合」(vector gradient boosting)：
      layer 0  : 大结构不透明块（带渐变），铺骨架
      layer 1..: 对「目标 - 当前重建」的残差，用更细的 SLIC 分割，
                 每块拟合「颜色 c + 不透明度 α」半透明图元叠加，
                 只保留使 MSE 显著下降的图元。
    半透明多层叠加能逼近纹理/柔和过渡（这是 v2 做不到的）。
    轮廓用 Catmull-Rom -> 三次贝塞尔，边缘平滑自然。

=== 颜色闭式解（固定 α，LVDG §5.4 修订版）===
    O = α·c + (1-α)·B   (source-over, 区域内 m=1)
    min_c Σ(O-I)²  ->  c* = mean(B) + mean(I-B)/α   (clip 到 [0,1])
    遍历 α 选全图 MSE 下降最多者。

=== 评价口径（诚实）===
    导出 SVG 后用 cairosvg 真实渲染再算 MAE/SSIM —— 用户实际看到的就是这个。

用法:
  python tools/lvdg_decompose_v3.py --image X.png --out prefix \
      --layers 3 --work-res 512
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
from skimage.segmentation import slic


# ---------------- 颜色空间 ----------------
def srgb_to_linear(s):
    s = np.asarray(s, dtype=np.float32)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(l):
    l = np.asarray(l, dtype=np.float32)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055)


def hexcolor(rgb01):
    r, g, b = [int(round(max(0, min(1, c)) * 255)) for c in rgb01]
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------------- 区域合并（连通约束） ----------------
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


# ---------------- 语义打标（弱启发式，LVDG §5.7） ----------------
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


# ---------------- 贝塞尔平滑轮廓（Catmull-Rom -> 三次贝塞尔） ----------------
def contour_to_bezier(approx, work_w, work_h, out_w, out_h):
    """approx: [N,2] 折线顶点(工作分辨率像素) -> SVG path d(输出分辨率像素)。"""
    p = approx.astype(np.float32) / np.array([work_w, work_h], dtype=np.float32)
    n = len(p)
    if n < 3:
        return None
    # 闭合 Catmull-Rom：P1->P2 段控制点 C1=P1+(P2-P0)/6, C2=P2-(P3-P1)/6
    parts = [f"M {p[0,0]*out_w:.1f} {p[0,1]*out_h:.1f}"]
    for i in range(n):
        P0, P1 = p[(i - 1) % n], p[i]
        P2, P3 = p[(i + 1) % n], p[(i + 2) % n]
        C1 = P1 + (P2 - P0) / 6.0
        C2 = P2 - (P3 - P1) / 6.0
        parts.append(
            f"C {C1[0]*out_w:.1f} {C1[1]*out_h:.1f} "
            f"{C2[0]*out_w:.1f} {C2[1]*out_h:.1f} "
            f"{P2[0]*out_w:.1f} {P2[1]*out_h:.1f}"
        )
    parts.append("Z")
    return " ".join(parts)


# ---------------- 渐变拟合（structure 层用，LVDG §4.1） ----------------
def fit_gradient(coords, cols_lin, bbox, thresh):
    n = len(coords)
    if n < 16:
        return None
    c = coords.astype(np.float32).copy()
    center = c.mean(axis=0)
    c -= center
    cov = c.T @ c / n
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, np.argmax(vals)]
    proj = c @ axis
    lo_t, hi_t = np.percentile(proj, 20), np.percentile(proj, 80)
    lo_m, hi_m = proj <= lo_t, proj >= hi_t
    if lo_m.sum() < 6 or hi_m.sum() < 6:
        return None
    c_lo = np.median(cols_lin[lo_m], axis=0)
    c_hi = np.median(cols_lin[hi_m], axis=0)
    if float(np.linalg.norm(c_hi - c_lo)) < thresh:
        return None
    pmin, pmax = float(proj.min()), float(proj.max())
    if pmax - pmin < 1e-3:
        return None
    x, y, bw, bh = bbox
    def unit(pt):
        return [float(np.clip((pt[0] - x) / max(bw, 1), 0, 1)),
                float(np.clip((pt[1] - y) / max(bh, 1), 0, 1))]
    u0 = unit(axis * pmin + center)
    u1 = unit(axis * pmax + center)
    return {
        "c0": [round(float(v), 5) for v in np.clip(linear_to_srgb(c_lo), 0, 1)],
        "c1": [round(float(v), 5) for v in np.clip(linear_to_srgb(c_hi), 0, 1)],
        "x1": round(u0[0], 4), "y1": round(u0[1], 4),
        "x2": round(u1[0], 4), "y2": round(u1[1], 4),
    }


# ---------------- 半透明图元闭式拟合 ----------------
def fit_semitransparent(B_pix, I_pix, alphas):
    """给定区域内当前背景 B_pix[N,3] 与目标 I_pix[N,3]，
    遍历 alpha，用闭式解 c*=mean(B)+mean(I-B)/α (clip)，返回 MSE 最小的 (α, c, mse_before, mse_after)。"""
    mb = B_pix.mean(axis=0)
    diff = I_pix - B_pix
    md = diff.mean(axis=0)
    mse_before = float(np.mean(np.sum(diff ** 2, axis=1)))
    best = None
    for a in alphas:
        c = mb + md / a
        c = np.clip(c, 0, 1)
        out = a * c + (1 - a) * B_pix
        mse_after = float(np.mean(np.sum((out - I_pix) ** 2, axis=1)))
        if best is None or mse_after < best[2]:
            best = (a, c, mse_after)
    return best[0], best[1], mse_before, best[2]


# ---------------- cairosvg 真实渲染评价 ----------------
def render_eval(svg_text, orig_srgb, W, H):
    png = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"),
                           output_width=W, output_height=H)
    im = Image.open(io.BytesIO(png)).convert("RGB")
    rec = np.asarray(im).astype(np.float32) / 255.0
    mae = float(np.mean(np.abs(rec - orig_srgb)))
    ss = float(structural_similarity(orig_srgb, rec, channel_axis=2, data_range=1.0))
    return mae, ss, im


# ---------------- 主分解 ----------------
def decompose(args):
    t0 = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    scale = args.work_res / max(W, H)
    small = img.resize((max(8, int(W * scale)), max(8, int(H * scale))), Image.LANCZOS)
    arr_srgb_full = np.asarray(img).astype(np.float32) / 255.0
    arr = np.asarray(small).astype(np.float32) / 255.0
    lin = srgb_to_linear(arr)
    h, w = arr.shape[:2]
    print(f"[v3] {W}x{H} -> work {w}x{h}, layers={args.layers}", flush=True)

    # 全局底色（四角线性光均值）
    corners = np.concatenate([lin[0, :8], lin[-1, :8], lin[:8, 0], lin[:8, -1]], axis=0)
    bg = corners.mean(axis=0).clip(0, 1).astype(np.float32)
    canvas = np.tile(bg, (h, w, 1))  # 当前重建（线性光）
    canvas[arr.sum(axis=2) >= 0] = canvas[arr.sum(axis=2) >= 0]  # no-op, explicit float

    alphas = [0.3, 0.5, 0.75, 1.0]
    prims = []
    gradients = []

    # 背景图元
    prims.append({
        "id": "prim_bg", "type": "rect", "path": None,
        "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "fill": hexcolor(np.clip(linear_to_srgb(bg), 0, 1)), "gradient_id": None,
        "opacity": 1.0, "layer": 0, "semantic": "background",
    })

    layer_cfg = []
    for li in range(args.layers):
        # 区域数随层递增：structure 少 -> detail 多
        reg = int(args.regions0 * (args.regions_growth ** li))
        reg = min(reg, 700)
        layer_cfg.append(reg)

    for li, target_regions in enumerate(layer_cfg):
        is_structure = (li == 0)
        # 分割始终基于原图结构（稳定），残差只用于筛选图元
        seg_img = arr if args.slic_on_image else np.clip(
            linear_to_srgb(canvas + (lin - canvas) * 0.5), 0, 1)
        n_seg = int(target_regions * args.seg_factor)
        labels = slic(seg_img, n_segments=n_seg, compactness=args.compactness,
                      sigma=1, start_label=0)
        n_sp = int(labels.max()) + 1
        mean_lin = np.zeros((n_sp, 3), dtype=np.float32)
        for ci in range(3):
            mean_lin[:, ci] = np.bincount(labels.ravel(), weights=lin[:, :, ci].ravel(), minlength=n_sp)
        mean_lin /= np.bincount(labels.ravel(), minlength=n_sp)[:, None]
        labels, n_reg = merge_regions(labels, mean_lin, target_regions)

        added = 0
        for rid in range(n_reg):
            mask = (labels == rid)
            if mask.sum() < args.min_area:
                continue
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(cnt) < args.min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, args.eps * peri, True).reshape(-1, 2)
            if len(approx) < 3:
                continue

            B_pix = canvas[mask]
            I_pix = lin[mask]
            if is_structure:
                # 结构层：不透明，带渐变
                alpha, c, mse_before, mse_after = fit_semitransparent(B_pix, I_pix, [1.0])
            else:
                alpha, c, mse_before, mse_after = fit_semitransparent(B_pix, I_pix, alphas)

            gain = mse_before - mse_after
            # 显著性筛选：残差小的块不生成图元
            if mse_before < args.min_residual or gain < args.min_gain * mse_before:
                continue

            gid = None
            if is_structure and args.use_gradient:
                py, px = np.nonzero(mask)
                coords = np.stack([px, py], axis=1).astype(np.float32)
                x0, y0, bw, bh = cv2.boundingRect(cnt)
                g = fit_gradient(coords, lin[py, px], (x0, y0, bw, bh), args.grad_thresh)
                if g is not None:
                    gid = f"grad_{len(gradients):03d}"
                    gradients.append((gid, g))

            path_d = contour_to_bezier(approx, w, h, W, H)
            M = cv2.moments(cnt)
            cx = (M["m10"] / M["m00"]) / w if M["m00"] > 0 else 0.5
            cy = (M["m01"] / M["m00"]) / h if M["m00"] > 0 else 0.5
            area_frac = cv2.contourArea(cnt) / (w * h)
            edge_density = peri / (2 * np.pi * np.sqrt(cv2.contourArea(cnt) / np.pi) + 1e-6)
            rgb01 = np.clip(linear_to_srgb(c), 0, 1)
            sem = tag_region(cx, cy, area_frac, rgb01, edge_density)

            prims.append({
                "id": f"prim_{len(prims):03d}", "type": "path",
                "path": path_d,
                "points": [[round(float(a), 5), round(float(b), 5)] for a, b in
                           (approx.astype(np.float32) / np.array([w, h]))],
                "fill_rgb_linear": [round(float(v), 5) for v in c],
                "fill": hexcolor(rgb01), "gradient_id": gid,
                "opacity": round(float(alpha), 3), "layer": li + 1,
                "area_frac": round(float(area_frac), 5),
                "centroid": [round(float(cx), 4), round(float(cy), 4)],
                "semantic": sem, "n_vertices": int(len(approx)),
                "mse_reduction": round(float(gain), 6),
            })

            # source-over 更新 canvas（线性光）
            m = mask.astype(np.float32)[:, :, None]
            canvas = (alpha * c[None, None, :] + (1 - alpha) * canvas) * m + canvas * (1 - m)
            added += 1

        print(f"[v3] layer {li+1}/{args.layers}: regions={n_reg}, added={added}, "
              f"cumulative={len(prims)}", flush=True)

    # ---------- 导出 SVG ----------
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}">']
    if gradients:
        svg.append("  <defs>")
        for gid, g in gradients:
            svg.append(f'    <linearGradient id="{gid}" x1="{g["x1"]}" y1="{g["y1"]}" '
                       f'x2="{g["x2"]}" y2="{g["y2"]}">')
            svg.append(f'      <stop offset="0%" stop-color="{hexcolor(g["c0"])}"/>')
            svg.append(f'      <stop offset="100%" stop-color="{hexcolor(g["c1"])}"/>')
            svg.append("    </linearGradient>")
        svg.append("  </defs>")
    for p in prims:
        fill = f'url(#{p["gradient_id"]})' if p["gradient_id"] else p["fill"]
        svg.append(f'  <g id="{p["id"]}" data-layer="{p["layer"]}" '
                   f'data-semantic="{p["semantic"]}" data-alpha="{p["opacity"]}">')
        if p["type"] == "rect":
            svg.append(f'    <rect x="0" y="0" width="{W}" height="{H}" fill="{fill}"/>')
        else:
            svg.append(f'    <path d="{p["path"]}" fill="{fill}" fill-opacity="{p["opacity"]}"/>')
        svg.append("  </g>")
    svg.append("</svg>")
    svg_text = "\n".join(svg) + "\n"
    with open(args.out + ".svg", "w", encoding="utf-8") as f:
        f.write(svg_text)

    # ---------- cairosvg 真实渲染评价 ----------
    mae, ss, recon_im = render_eval(svg_text, arr_srgb_full, W, H)
    recon_im.save(args.out + "_rendered.png")

    # JSON
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "source_image": args.image, "source_size": [W, H], "trigger": "violetpika",
            "pipeline": "SD1.5+LoRA -> LVDG v3 (residual layers + bezier + alpha)",
            "n_layers_total": len(prims), "n_gradients": len(gradients),
            "layer_config": layer_cfg, "metrics": {"mae": round(mae, 5), "ssim": round(ss, 5)},
            "compositing": "source-over", "color_space": "linear-light fit / sRGB export",
            "gradients": [{"id": gid, **g} for gid, g in gradients],
            "primitives": prims,
        }, f, indent=2, ensure_ascii=False)

    # 对比图
    comp = Image.new("RGB", (W * 2, H), (30, 30, 30))
    comp.paste(img, (0, 0)); comp.paste(recon_im, (W, 0))
    comp.save(args.out + "_compare.png")

    print(f"[v3] DONE: {len(prims)} layers, {len(gradients)} grads, "
          f"MAE={mae:.4f} SSIM={ss:.4f}, {time.time()-t0:.1f}s", flush=True)
    print(f"[v3] exported {args.out}.svg", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--regions0", type=int, default=60)
    ap.add_argument("--regions-growth", type=float, default=2.2)
    ap.add_argument("--seg-factor", type=int, default=4)
    ap.add_argument("--work-res", type=int, default=512)
    ap.add_argument("--compactness", type=float, default=10.0)
    ap.add_argument("--eps", type=float, default=0.010)
    ap.add_argument("--min-area", type=int, default=12)
    ap.add_argument("--min-residual", type=float, default=0.0004)
    ap.add_argument("--min-gain", type=float, default=0.05)
    ap.add_argument("--use-gradient", action="store_true", default=True)
    ap.add_argument("--grad-thresh", type=float, default=0.05)
    ap.add_argument("--slic-on-image", action="store_true", default=True)
    args = ap.parse_args()
    decompose(args)


if __name__ == "__main__":
    main()
