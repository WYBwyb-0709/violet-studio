#!/usr/bin/env python3
"""原型2：先保住可辨识的底图结构，再把笔触当质感层顺结构叠上去。

根因修复：
  1) canvas 从 mean-shift 底图开始(底图本身认得出东西)，不从颜色均值开始
  2) 笔触颜色取起点局部色(不取路径中点) -> 不跨物体搅色
  3) 笔触积分遇强边缘停止 -> 不跨越物体边界
  4) 混合权重：边缘处低(保轮廓)、平坦处高(铺质感) —— 和原来相反
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import stylize as S  # noqa: E402


def structure_strokes(bgr, cfg, seed=7):
    h, w = bgr.shape[:2]
    base = cv2.pyrMeanShiftFiltering(bgr, int(cfg["sp"]), int(cfg["sr"]))
    ref = cv2.bilateralFilter(bgr, 9, 45, 45)
    # 方向场 + 边缘强度
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gs = cv2.GaussianBlur(gray, (0, 0), 5)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, 3)
    edge = np.sqrt(gx * gx + gy * gy)
    edge_n = np.clip(edge / (np.percentile(edge, 96) + 1e-6), 0, 1)
    tx, ty, mag = S._paint_field(ref, seed=seed)

    rng = np.random.default_rng(seed)
    canvas = base.copy()          # 关键1：从能认出东西的底图开始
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
            e0 = float(edge_n[y, x])
            if e0 > 0.72:          # 强边缘上不落笔，保护轮廓
                continue
            m = float(mag[y, x])
            # 边缘附近笔触短、平坦区稍长；整体比原来短很多
            length = r * lscale * (1.0 - 0.55 * e0) * (1.6 - 0.8 * m)
            wdt = r * (0.32 + 0.4 * m)
            fx, fy = float(tx[y, x]), float(ty[y, x])
            if rng.random() < 0.5:
                fx, fy = -fx, -fy
            arr = []
            cx, cy = float(x), float(y)
            for _ in range(max(2, int(length))):
                iy, ix = int(cy), int(cx)
                if not (0 <= ix < w and 0 <= iy < h):
                    break
                # 关键3：遇到明显更强的边缘就停，笔触不跨物体
                if edge_n[iy, ix] > e0 + 0.26 and edge_n[iy, ix] > 0.30:
                    break
                arr.append((cx, cy))
                fx = 0.82 * fx + 0.18 * tx[iy, ix]
                fy = 0.82 * fy + 0.18 * ty[iy, ix]
                nn = np.hypot(fx, fy) + 1e-6
                fx, fy = fx / nn, fy / nn
                cx += fx
                cy += fy
            if len(arr) < 2:
                continue
            arr = np.array(arr, np.float32)
            # 关键2：颜色取起点局部小邻域色，不取路径中点
            col = base[max(0, y - 1):y + 2, max(0, x - 1):x + 2].reshape(-1, 3).mean(0)
            col = np.clip(col * (1 + rng.normal(0, 0.04)), 0, 255)
            layer_dry = dry * min(1.0, max(0.0, (r - 2.0) / 12.0))
            S._tapered_stroke(canvas, arr, wdt, col, rng=rng,
                              nbr=nbr, dry=layer_dry, spill=spill, shade=shade)

    # 关键4：边缘处回退到底图保住结构，平坦处保留笔触质感
    wmap = np.clip(cfg["wgt"] * (0.95 - 0.85 * edge_n), 0, 0.92)[..., None]
    mixed = (base.astype(np.float32) * (1 - wmap) + canvas.astype(np.float32) * wmap).astype(np.uint8)
    return mixed, edge_n


def stylize_v2(bgr, cfg):
    mixed, _ = structure_strokes(bgr, cfg)
    c = cv2.cvtColor(mixed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    c = S._soft_sat(c, cfg["sat"], knee=0.28)
    c = S._anchor_color(c, bgr, cfg["anchor"])
    c = np.clip((c - 0.5) * cfg["contrast"] + 0.5, 0, 1)
    c = np.clip(c * np.array(cfg["warm"], np.float32), 0, 1)
    if cfg["imp"] > 0:
        c = S._paint_ridge(c, mixed, cfg["imp"])
    if cfg["sharpen"]:
        blur = cv2.GaussianBlur(c, (0, 0), 1.2)
        c = np.clip(c + 0.55 * (c - blur), 0, 1)
    c = S._canvas_tex(c, amt=0.02)
    return np.clip(c, 0, 1)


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
        cur = S.paint_oilbrush(bgr)
        v2 = stylize_v2(bgr, cfg)
        base = cv2.pyrMeanShiftFiltering(bgr, int(cfg["sp"]), int(cfg["sr"]))
        tiles = [bgr, (cur * 255).astype(np.uint8), (v2 * 255).astype(np.uint8),
                 cv2.cvtColor(base, cv2.COLOR_BGR2RGB)]
        labels = ["原图", "当前(搅拌)", "原型2(结构保持)", "mean-shift底图"]
        hh, ww = tiles[0].shape[:2]
        canvas = Image.new("RGB", (ww * 2, hh * 2 + 48), (20, 20, 20))
        d = ImageDraw.Draw(canvas)
        for i, (t, lab) in enumerate(zip(tiles, labels)):
            xx = (i % 2) * ww
            yy = (i // 2) * (hh + 24) + 24
            canvas.paste(Image.fromarray(t), (xx, yy))
            d.text((xx + 6, yy - 18), lab, fill=(255, 255, 255))
        out = f"/workspace/gallery_styles/proto2_{name}.png"
        canvas.save(out)
        print(f"已保存 {out}")


if __name__ == "__main__":
    main()
