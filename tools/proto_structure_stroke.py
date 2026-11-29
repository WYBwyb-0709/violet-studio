#!/usr/bin/env python3
"""原型：先分割出"东西"(区域结构)，再在每个区域内部画笔触，不跨边界。

对比三种：原图 / 当前笔触(搅拌) / 结构化笔触(认得出东西)。
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.segmentation import slic, find_boundaries

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sidecar", "app"))
import stylize as S  # noqa: E402


def segment_structure(bgr, n_seg=150, k=14, seed=7):
    """把画面分解成若干"物体部分"区域。
    返回 regions[h,w]int32(区域id) 与 region_colors[K,3]。
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    try:
        sp = slic(lab, n_segments=n_seg, compactness=9, sigma=1.0,
                  start_label=0, seed_num=seed)
    except TypeError:
        sp = slic(lab, n_segments=n_seg, compactness=9, sigma=1.0,
                  start_label=0)
    nsp = sp.max() + 1
    sp_col = np.zeros((nsp, 3), np.float32)
    for i in range(nsp):
        sp_col[i] = lab[sp == i].mean(0)
    # 颜色相近的超像素合并为同一"色类"，再按连通域细分
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=min(k, nsp), random_state=seed, n_init=6).fit(sp_col)
    lab_id = km.labels_
    centers = km.cluster_centers_
    cls = lab_id[sp]
    regions = np.full(sp.shape, -1, np.int32)
    colors = []
    rid = 0
    for c in range(k):
        mask = (cls == c).astype(np.uint8)
        n, cc = cv2.connectedComponents(mask)
        for j in range(1, n):
            comp = cc == j
            if comp.sum() < 60:   # 太碎的并入邻近，先直接丢弃用底图
                continue
            regions[comp] = rid
            colors.append((centers[c] * 255).astype(np.float32))
            rid += 1
    colors = np.array(colors, np.float32) if colors else np.zeros((1, 3), np.float32)
    return regions, colors


def draw_structured(bgr, regions, colors, cfg, seed=7, phase=None):
    """结构内笔触：每个区域独立落笔，路径遇边界即停，颜色取区域内。"""
    h, w = bgr.shape[:2]
    ref = cv2.bilateralFilter(bgr, 9, 45, 45)
    tx, ty, mag = S._paint_field(ref, seed=seed)
    rng = np.random.default_rng(seed)
    trng = np.random.default_rng(seed + 10007) if phase is not None else None
    canvas = ref.copy()
    brush = cfg.get("brush", {})
    nbr = int(brush.get("nbr", 9))
    dry = float(brush.get("dry", 0.46))
    spill = float(brush.get("spill", 0.42))
    shade = float(brush.get("shade", 0.28))

    for (r, step, thr, lscale) in cfg["layers"]:
        pts = [(int(x + rng.integers(0, step)), int(y + rng.integers(0, step)))
               for y in range(0, h, step) for x in range(0, w, step)]
        rng.shuffle(pts)
        for (x, y) in pts:
            x = min(max(x, 1), w - 2)
            y = min(max(y, 1), h - 2)
            rid = regions[y, x]
            if rid < 0:
                continue
            m = float(mag[y, x])
            length = r * lscale * (2.6 - 1.9 * m)
            wdt = r * (0.42 + 0.58 * m)
            jit = 0.06 * (1 - m) + 0.03
            fx, fy = float(tx[y, x]), float(ty[y, x])
            if rng.random() < 0.5:
                fx, fy = -fx, -fy
            arr = []
            cx, cy = float(x), float(y)
            for _ in range(max(2, int(length))):
                iy, ix = int(cy), int(cx)
                # 关键：出区域即停，笔触不跨物体边界
                if not (0 <= ix < w and 0 <= iy < h) or regions[iy, ix] != rid:
                    break
                arr.append((cx, cy))
                fx = 0.85 * fx + 0.15 * tx[iy, ix]
                fy = 0.85 * fy + 0.15 * ty[iy, ix]
                nn = np.hypot(fx, fy) + 1e-6
                fx, fy = fx / nn, fy / nn
                cx += fx
                cy += fy
            if len(arr) < 2:
                continue
            arr = np.array(arr, np.float32)
            # 颜色：区域色为主 + 当前点明暗变化，保证认得出物体
            col = 0.5 * colors[rid] + 0.5 * ref[y, x].astype(np.float32)
            col = np.clip(col * (1 + rng.normal(0, jit)), 0, 255)
            layer_dry = dry * min(1.0, max(0.0, (r - 2.0) / 12.0))
            S._tapered_stroke(canvas, arr, wdt, col, rng=rng,
                              nbr=nbr, dry=layer_dry, spill=spill, shade=shade,
                              phase=phase if phase is not None else 0.0, trng=trng)
    return canvas


def stylize_structured(bgr, cfg, seed=7):
    h, w = bgr.shape[:2]
    nseg = max(60, min(320, (h * w) // 1400))
    regions, colors = segment_structure(bgr, n_seg=nseg, k=14, seed=seed)
    base = cv2.pyrMeanShiftFiltering(bgr, int(cfg["sp"]), int(cfg["sr"]))
    strokes = draw_structured(bgr, regions, colors, cfg, seed=seed)
    # 边界保护：区域边界处回退到底图，保持结构清晰
    bnd = find_boundaries(regions, mode="thick").astype(np.float32)
    bnd = cv2.GaussianBlur(bnd, (0, 0), 1.2)
    mag = S._paint_field(cv2.bilateralFilter(bgr, 9, 45, 45), seed=seed)[2]
    wmap = np.clip(cfg["wgt"] * (0.55 + 0.6 * mag) * (1 - 0.9 * bnd), 0, 0.88)[..., None]
    mixed = (base.astype(np.float32) * (1 - wmap) + strokes.astype(np.float32) * wmap).astype(np.uint8)
    return mixed, regions


def main():
    tests = [
        ("/workspace/sources/p11.jpg", "风景"),
        ("/tmp/ba_01.png", "地球"),
    ]
    cfg = S.PAINT_CFG["oil"]
    for path, name in tests:
        if not os.path.exists(path):
            continue
        bgr = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        h, w = bgr.shape[:2]
        scale = 560 / w
        bgr = cv2.resize(bgr, (560, int(h * scale)), interpolation=cv2.INTER_AREA)
        # 当前算法
        cur = S.paint_oilbrush(bgr)
        # 结构化
        st, regions = stylize_structured(bgr, cfg)
        st_rgb = cv2.cvtColor(st, cv2.COLOR_BGR2RGB)
        # 分区可视化
        vis = cv2.cvtColor((regions / max(1, regions.max()) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        tiles = [bgr, (cur * 255).astype(np.uint8), st_rgb, vis]
        labels = ["原图", "当前(搅拌)", "结构化(认得出)", "区域分解"]
        hh, ww = tiles[0].shape[:2]
        canvas = Image.new("RGB", (ww * 2, hh * 2 + 48), (20, 20, 20))
        d = ImageDraw.Draw(canvas)
        for i, (t, lab) in enumerate(zip(tiles, labels)):
            xx = (i % 2) * ww
            yy = (i // 2) * (hh + 24) + 24
            canvas.paste(Image.fromarray(t), (xx, yy))
            d.text((xx + 6, yy - 18), lab, fill=(255, 255, 255))
        out = f"/workspace/gallery_styles/proto_{name}.png"
        canvas.save(out)
        print(f"已保存 {out}  区域数={regions.max()+1}")


if __name__ == "__main__":
    main()
