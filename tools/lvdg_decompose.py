#!/usr/bin/env python3
"""LVDG 单图分解器 —— 融合 SD1.5+LoRA 与 LVDG 矢量分层架构。

把 SD 生成的位图反解成「逐层可改色改形」的矢量图层栈。
这是 LVDG 设计中「分析流水线」的纯推理部分：不训练、不建 codebook、
不改动现有模型 —— 直接对单张图做 分割→轮廓→多边形→线性光颜色→语义打标。

严格遵循 /workspace/LVDG-架构设计.md 的 §5.2 / §5.4 / §5.7 / §7。

用法:
  python tools/lvdg_decompose.py --image /workspace/gallery_v2/astronaut_720p.png \
      --out /workspace/lvdg_out/astronaut --n-segments 200 --target-regions 32 --work-res 384
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image
from skimage.segmentation import slic, mark_boundaries


# ---------- 颜色空间：sRGB <-> linear（LVDG §4.1 / §5.4） ----------
def srgb_to_linear(s):
    s = np.asarray(s, dtype=np.float32)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(l):
    l = np.asarray(l, dtype=np.float32)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055)


def hexcolor(rgb01):
    r, g, b = [int(max(0, min(1, c)) * 255) for c in rgb01]
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------- 区域合并：邻接约束 + 颜色相似（LVDG §5.2 step 2） ----------
def build_adjacency(labels):
    """返回 {(a,b)} 相邻超像素对（4-邻接）。"""
    edges = set()
    h, w = labels.shape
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
    """贪心合并颜色相近的相邻区域，直到区域数 <= target。连通性由相邻约束保证。"""
    n = int(labels.max()) + 1
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    edges = build_adjacency(labels)
    pairs = []
    for a, b in edges:
        d = float(np.linalg.norm(mean_lin[a] - mean_lin[b]))
        pairs.append((d, a, b))
    pairs.sort()
    count = n
    for d, a, b in pairs:
        if count <= target:
            break
        if union(a, b):
            count -= 1
    remap = {}
    next_id = 0
    for i in range(n):
        r = find(i)
        if r not in remap:
            remap[r] = next_id
            next_id += 1
    flat = np.array([remap[find(i)] for i in range(n)])
    return flat[labels], next_id


# ---------- 语义启发式打标（LVDG §5.7） ----------
def tag_region(cx, cy, area_frac, rgb01, edge_density):
    hsv = cv2.cvtColor((np.array(rgb01) * 255).astype(np.uint8).reshape(1, 1, 3),
                       cv2.COLOR_RGB2HSV)[0, 0]
    hue, sat, val = int(hsv[0]), int(hsv[1]) / 255.0, int(hsv[2]) / 255.0
    r, g, b = rgb01
    if cy < 0.33 and area_frac > 0.10 and (b > r * 1.05 or (r > 0.7 and g > 0.7) or val > 0.8):
        return "sky"
    if cy > 0.66 and area_frac > 0.12 and (g > r * 1.05 or (0.25 < r < 0.6 and g < r) or val < 0.5):
        return "ground"
    if 0.30 < cy < 0.70 and b > r * 1.1 and g > r * 1.05:
        return "water"
    if 35 <= hue <= 90 and sat > 0.25 and edge_density > 0.5:
        return "vegetation"
    if area_frac < 0.02 and sat > 0.4:
        return "accent"
    if 0.02 <= area_frac <= 0.25 and sat > 0.2 and 0.35 < cy < 0.85:
        return "object"
    return "object" if area_frac > 0.02 else "accent"


# ---------- 主分解流程 ----------
def decompose(args):
    t0 = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    scale = args.work_res / max(W, H)
    small = img.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
    arr = np.array(small).astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    print(f"[lvdg] {W}x{H} -> work {w}x{h}, target regions={args.target_regions}", flush=True)

    # 1) SLIC 超像素（LVDG §5.2 step 1）
    labels = slic(arr, n_segments=args.n_segments, compactness=args.compactness,
                  sigma=1, start_label=0)
    n_sp = int(labels.max()) + 1

    # 每个超像素的平均线性光颜色
    lin = srgb_to_linear(arr)
    mean_lin = np.zeros((n_sp, 3), dtype=np.float32)
    cnt = np.zeros(n_sp, dtype=np.float32)
    for i in range(3):
        mean_lin[:, i] = np.bincount(labels.ravel(), weights=lin[:, :, i].ravel(), minlength=n_sp)
    cnt = np.bincount(labels.ravel(), minlength=n_sp).astype(np.float32)
    mean_lin /= cnt[:, None]

    # 2) 合并（LVDG §5.2 step 2，连通性约束）
    labels, n_reg = merge_regions(labels, mean_lin, args.target_regions)
    print(f"[lvdg] SLIC {n_sp} superpixels -> {n_reg} merged regions", flush=True)

    # 重新计算合并后区域统计
    cnt = np.bincount(labels.ravel(), minlength=n_reg).astype(np.float32)
    mean_lin = np.zeros((n_reg, 3), dtype=np.float32)
    for i in range(3):
        mean_lin[:, i] = np.bincount(labels.ravel(), weights=lin[:, :, i].ravel(), minlength=n_reg)
    mean_lin /= cnt[:, None]

    # 底色（§5.5）：四角平均线性光色，供底色图元与重建共用
    corners = np.concatenate([lin[0, :8], lin[-1, :8], lin[:8, 0], lin[:8, -1]], axis=0)
    bg = corners.mean(axis=0).astype(np.float32)

    # 3) 每个区域 -> 轮廓 -> DP 多边形 + 颜色 + 语义（LVDG §5.2 step 3 / §5.7）
    prims = []
    for rid in range(n_reg):
        mask = (labels == rid).astype(np.uint8)
        if mask.sum() < args.min_area:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
        pts = approx.astype(np.float32) / np.array([w, h], dtype=np.float32)  # 归一化 [0,1]
        M = cv2.moments(cnt_big)
        cx = (M["m10"] / M["m00"]) / w if M["m00"] > 0 else 0.5
        cy = (M["m01"] / M["m00"]) / h if M["m00"] > 0 else 0.5
        area_frac = area_px / (w * h)
        rgb_lin = mean_lin[rid]
        rgb01 = np.clip(linear_to_srgb(rgb_lin), 0, 1)
        # 边缘密度：轮廓周长 / (等效圆周长)，>1 表示不规则
        edge_density = peri / (2 * np.pi * np.sqrt(area_px / np.pi) + 1e-6)
        sem = tag_region(cx, cy, area_frac, rgb01, edge_density)
        prims.append({
            "id": f"prim_{len(prims):03d}",
            "type": "polygon",
            "points": [[round(float(x), 5), round(float(y), 5)] for x, y in pts],
            "fill_rgb_linear": [round(float(v), 5) for v in rgb_lin],
            "fill": hexcolor(rgb01),
            "opacity": 1.0,
            "paint_order": 0,
            "area_frac": round(float(area_frac), 5),
            "centroid": [round(float(cx), 4), round(float(cy), 4)],
            "semantic": sem,
            "n_vertices": int(len(approx)),
        })

    # 大色块在下（source-over 绘制顺序）
    prims.sort(key=lambda p: -p["area_frac"])
    # 插入底色图元（§5.5），作为最底层
    bg_rgb01 = np.clip(linear_to_srgb(bg), 0, 1)
    bg_prim = {
        "id": "prim_bg", "type": "rect",
        "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "fill_rgb_linear": [round(float(v), 5) for v in bg],
        "fill": hexcolor(bg_rgb01), "opacity": 1.0, "paint_order": 0,
        "area_frac": 1.0, "centroid": [0.5, 0.5], "semantic": "background",
        "n_vertices": 4,
    }
    prims.insert(0, bg_prim)
    for i, p in enumerate(prims):
        p["paint_order"] = i

    # 4) source-over 重建（LVDG §4.2）：按 paint_order 画多边形
    # §5.5：从底色开始，避免轮廓缝隙露出黑底
    canvas = np.tile(bg, (h, w, 1))  # linear 光底色
    for p in prims:
        poly = (np.array(p["points"]) * np.array([w, h])).astype(np.int32)
        cmask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(cmask, [poly], 1)
        m = cmask.astype(np.float32)[:, :, None]
        c = np.array(p["fill_rgb_linear"], dtype=np.float32)[None, None, :]
        canvas = c * m + canvas * (1 - m)
    recon_srgb = np.clip(linear_to_srgb(canvas), 0, 1)
    recon = Image.fromarray((recon_srgb * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)

    # 5) 导出 SVG（LVDG §7.1：每图元独立 <g>）
    os.makedirs(args.out.rsplit("/", 1)[0] if "/" in args.out else ".", exist_ok=True)
    svg_path = args.out + ".svg"
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
                f'viewBox="0 0 {W} {H}">\n')
        f.write(f'<!-- LVDG decomposition of {os.path.basename(args.image)} | '
                f'{len(prims)} layers | trigger: violetpika -->\n')
        for p in prims:
            pts = " ".join(f"{x*W:.1f},{y*H:.1f}" for x, y in p["points"])
            f.write(f'  <g id="{p["id"]}" data-layer="{p["paint_order"]}" '
                    f'data-semantic="{p["semantic"]}" data-area="{p["area_frac"]}">\n')
            f.write(f'    <polygon points="{pts}" fill="{p["fill"]}" '
                    f'fill-opacity="{p["opacity"]}"/>\n')
            f.write(f'  </g>\n')
        f.write("</svg>\n")

    # 6) 导出 JSON 图层栈（LVDG §7.2）
    json_path = args.out + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "source_image": args.image,
            "source_size": [W, H],
            "trigger": "violetpika",
            "pipeline": "SD1.5+LoRA -> LVDG single-image decomposition",
            "n_layers": len(prims),
            "compositing": "source-over",
            "color_space": "linear-light (fit) / sRGB (export)",
            "primitives": prims,
        }, f, indent=2, ensure_ascii=False)

    recon.save(args.out + "_reconstructed.png")

    # 7) 对比图：原图 | 矢量重建
    base = img.copy()
    comp = Image.new("RGB", (W * 2, H), (30, 30, 30))
    comp.paste(base, (0, 0))
    comp.paste(recon, (W, 0))
    comp.save(args.out + "_compare.png")

    # 拟合误差（工作分辨率线性光 MSE + sRGB MAE）
    recon_lin = srgb_to_linear(recon_srgb)
    mse_lin = float(np.mean((recon_lin - lin) ** 2))
    mae_srgb = float(np.mean(np.abs(recon_srgb - arr)))
    print(f"[lvdg] fit error: linear-MSE={mse_lin:.5f}, sRGB-MAE={mae_srgb:.4f}", flush=True)
    print(f"[lvdg] exported: {svg_path}, {json_path}", flush=True)
    print(f"[lvdg] {len(prims)} editable layers, total {time.time()-t0:.1f}s", flush=True)
    return prims, W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True, help="输出前缀（不含扩展名）")
    ap.add_argument("--n-segments", type=int, default=200)
    ap.add_argument("--target-regions", type=int, default=32)
    ap.add_argument("--work-res", type=int, default=384)
    ap.add_argument("--compactness", type=float, default=10.0)
    ap.add_argument("--eps", type=float, default=0.02, help="DP 简化容差(周长比例)")
    ap.add_argument("--min-area", type=int, default=40)
    args = ap.parse_args()
    decompose(args)


if __name__ == "__main__":
    main()
