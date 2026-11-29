#!/usr/bin/env python3
"""LVDG 单图分解器 v4 —— 描摹式矢量化（色块骨架 + 残差连通域描摹）。

=== 为什么需要 v4 ===
v2(纯色块)/v3(半透明残差层) 都是「区域填充」范式：把图切成块再填色。
对线描画/细线纹理（莲花、水波、线稿、logo 描边）这会把线糊成斑块 ——
因为线条是「细长的连通结构」，不是「面块」，切片填充必然抹掉它。

=== v4 核心：两级描摹 ===
  1) 色块骨架层：SLIC 少量大区域 -> 中位色不透明填充（只抓大色块/背景，不求还原线条）
  2) 残差连通域描摹层（关键）：
     - 计算 residual = 目标 - 当前重建（线性光）
     - 分别对「正残差(亮细节,如白线)」和「负残差(暗细节)」阈值化
     - 对阈值掩膜做连通域标记 —— 每根细线天然是一个细长连通域
     - 每个连通域 -> 轮廓 -> 贝塞尔 path -> 独立图元（面积>=阈值）
     - 来源顺序：大域先画，小域后画；逐域 source-over 更新
     - 可做多遍(passes)，每遍重新算残差，逐次逼近细节

这样线条作为独立 SVG path 被精确还原，且每根线可单独编辑（改色/删/移）。

=== 评价 ===  导出 SVG -> cairosvg 真实渲染 -> MAE/SSIM。

用法:
  python tools/lvdg_decompose_v4.py --image X.png --out prefix \
      --base-regions 40 --passes 4 --res-thresh 0.06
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


# ---------------- 区域合并 ----------------
def merge_regions(labels, mean_lin, target):
    n = int(labels.max()) + 1
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    edges = set()
    right = labels[:, 1:] != labels[:, :-1]
    down = labels[1:, :] != labels[:-1, :]
    ys, xs = np.nonzero(right)
    for y, x in zip(ys, xs):
        edges.add((int(labels[y, x]), int(labels[y, x + 1])))
    ys, xs = np.nonzero(down)
    for y, x in zip(ys, xs):
        edges.add((int(labels[y, x]), int(labels[y + 1, x])))
    pairs = sorted((float(np.linalg.norm(mean_lin[a] - mean_lin[b])), a, b) for a, b in edges)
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


# ---------------- 贝塞尔平滑 ----------------
def contour_to_bezier(approx, work_w, work_h, out_w, out_h):
    p = approx.astype(np.float32) / np.array([work_w, work_h], dtype=np.float32)
    n = len(p)
    if n < 3:
        return None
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
    return " ".join(parts)


# ---------------- 生成连通域图元 ----------------
def trace_components(canvas, lin, positive, thresh, min_area, merge_dilate,
                     max_comps, work_w, work_h, out_w, out_h, alpha_mode):
    """对残差(lin-canvas)阈值化 -> 连通域 -> 图元列表。返回 (new_canvas, prims)。"""
    residual = lin - canvas  # [h,w,3] 线性光，正=目标比当前亮
    # 显著性：用最大通道绝对偏差，突出单色细线
    if positive:
        sig = residual.max(axis=2)
        mask = (sig > thresh).astype(np.uint8)
    else:
        sig = (-residual).max(axis=2)
        mask = (sig > thresh).astype(np.uint8)
    if mask.sum() < min_area:
        return canvas, []
    if merge_dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (merge_dilate, merge_dilate))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for lab in range(1, nlab):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comps.append((area, lab))
    comps.sort(reverse=True)
    comps = comps[:max_comps]

    new_canvas = canvas.copy()
    prims = []
    for area, lab in comps:
        cmask = labels == lab
        contours, _ = cv2.findContours(cmask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.012 * peri, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        path_d = contour_to_bezier(approx, work_w, work_h, out_w, out_h)
        if path_d is None:
            continue
        # 颜色：该连通域内目标的均值（线性光）；alpha=1 精确覆盖
        I_pix = lin[cmask]
        c = np.clip(I_pix.mean(axis=0), 0, 1)
        # source-over 更新（alpha=1：直接覆盖）
        new_canvas[cmask] = c
        prims.append({
            "type": "path", "path": path_d,
            "points": [[round(float(a), 5), round(float(b), 5)] for a, b in
                       (approx.astype(np.float32) / np.array([work_w, work_h]))],
            "fill": hexcolor(np.clip(linear_to_srgb(c), 0, 1)),
            "fill_rgb_linear": [round(float(v), 5) for v in c],
            "opacity": 1.0, "area_px": area,
            "polarity": "light" if positive else "dark",
            "n_vertices": int(len(approx)),
        })
    return new_canvas, prims


# ---------------- cairosvg 评价 ----------------
def render_eval(svg_text, orig, W, H):
    png = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"),
                           output_width=W, output_height=H)
    im = Image.open(io.BytesIO(png)).convert("RGB")
    rec = np.asarray(im).astype(np.float32) / 255.0
    mae = float(np.mean(np.abs(rec - orig)))
    ss = float(structural_similarity(orig, rec, channel_axis=2, data_range=1.0))
    return mae, ss, im


# ---------------- 主分解 ----------------
def decompose(args):
    t0 = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    scale = args.work_res / max(W, H)
    small = img.resize((max(8, int(W * scale)), max(8, int(H * scale))), Image.LANCZOS)
    arr_full = np.asarray(img).astype(np.float32) / 255.0
    arr = np.asarray(small).astype(np.float32) / 255.0
    lin = srgb_to_linear(arr)
    h, w = arr.shape[:2]
    print(f"[v4] {W}x{H} -> work {w}x{h}, base_regions={args.base_regions}, passes={args.passes}", flush=True)

    # 底色
    corners = np.concatenate([lin[0, :8], lin[-1, :8], lin[:8, 0], lin[:8, -1]], axis=0)
    bg = corners.mean(axis=0).clip(0, 1).astype(np.float32)
    canvas = np.tile(bg, (h, w, 1))
    prims = [{
        "id": "prim_bg", "type": "rect", "path": None,
        "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "fill": hexcolor(np.clip(linear_to_srgb(bg), 0, 1)),
        "opacity": 1.0, "layer": 0, "area_px": h * w, "n_vertices": 4,
    }]

    # ---- 1) 色块骨架层 ----
    labels = slic(arr, n_segments=args.base_regions * 3, compactness=12,
                  sigma=1, start_label=0)
    n_sp = int(labels.max()) + 1
    mean_lin = np.zeros((n_sp, 3), dtype=np.float32)
    for ci in range(3):
        mean_lin[:, ci] = np.bincount(labels.ravel(), weights=lin[:, :, ci].ravel(), minlength=n_sp)
    mean_lin /= np.bincount(labels.ravel(), minlength=n_sp)[:, None]
    labels, n_reg = merge_regions(labels, mean_lin, args.base_regions)
    for rid in range(n_reg):
        cmask = labels == rid
        if cmask.sum() < 24:
            continue
        contours, _ = cv2.findContours(cmask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 24:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.010 * peri, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        path_d = contour_to_bezier(approx, w, h, W, H)
        c = np.clip(lin[cmask].mean(axis=0), 0, 1)
        canvas[cmask] = c
        prims.append({
            "id": f"prim_{len(prims):03d}", "type": "path", "path": path_d,
            "fill_rgb_linear": [round(float(v), 5) for v in c],
            "points": [[round(float(a), 5), round(float(b), 5)] for a, b in
                       (approx.astype(np.float32) / np.array([w, h]))],
            "fill": hexcolor(np.clip(linear_to_srgb(c), 0, 1)),
            "fill_rgb_linear": [round(float(v), 5) for v in c],
            "opacity": 1.0, "layer": 1, "area_px": int(cmask.sum()), "n_vertices": int(len(approx)),
        })
    print(f"[v4] base layer: {n_reg} regions -> {len(prims)} prims", flush=True)

    # ---- 2) 残差连通域描摹层 ----
    for p in range(args.passes):
        added = 0
        # 交替描摹亮线 / 暗线，避免单次阈值混合正负
        for positive in (True, False):
            thresh = args.res_thresh * (args.thresh_decay ** p)
            canvas, newprims = trace_components(
                canvas, lin, positive, thresh,
                args.min_area, args.merge_dilate, args.max_comps,
                w, h, W, H, args.alpha_mode)
            for np_ in newprims:
                np_["id"] = f"prim_{len(prims):03d}"
                np_["layer"] = p + 2
                prims.append(np_)
            added += len(newprims)
        print(f"[v4] trace pass {p+1}/{args.passes}: +{added} line-prims, total={len(prims)}",
              flush=True)
        if added < 5:
            break

    # ---- 导出 SVG ----
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    for pr in prims:
        svg.append(f'  <g id="{pr["id"]}" data-layer="{pr["layer"]}" '
                   f'data-area="{pr["area_px"]}" data-pol="{pr.get("polarity","base")}">')
        if pr.get("type") == "rect":
            svg.append(f'    <rect x="0" y="0" width="{W}" height="{H}" fill="{pr["fill"]}"/>')
        else:
            svg.append(f'    <path d="{pr["path"]}" fill="{pr["fill"]}" fill-opacity="{pr["opacity"]}"/>')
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
            "pipeline": "SD1.5+LoRA -> LVDG v4 (tracing: base blocks + residual components)",
            "n_primitives": len(prims), "metrics": {"mae": round(mae, 5), "ssim": round(ss, 5)},
            "params": {"base_regions": args.base_regions, "passes": args.passes,
                       "res_thresh": args.res_thresh, "min_area": args.min_area},
            "primitives": prims,
        }, f, indent=2, ensure_ascii=False)

    comp = Image.new("RGB", (W * 2, H), (30, 30, 30))
    comp.paste(img, (0, 0)); comp.paste(recon, (W, 0))
    comp.save(args.out + "_compare.png")

    print(f"[v4] DONE: {len(prims)} primitives, MAE={mae:.4f} SSIM={ss:.4f}, {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-regions", type=int, default=40)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--res-thresh", type=float, default=0.06)
    ap.add_argument("--thresh-decay", type=float, default=0.7)
    ap.add_argument("--work-res", type=int, default=512)
    ap.add_argument("--min-area", type=int, default=6)
    ap.add_argument("--merge-dilate", type=int, default=3)
    ap.add_argument("--max-comps", type=int, default=600)
    ap.add_argument("--alpha-mode", default="opaque")
    args = ap.parse_args()
    decompose(args)


if __name__ == "__main__":
    main()
