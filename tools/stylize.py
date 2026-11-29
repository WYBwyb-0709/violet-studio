#!/usr/bin/env python3
"""多风格绘画化引擎 v3 —— 稳定版。

设计原则（踩坑后的正确路线）：
  - 画笔基础 = OpenCV stylization（参数谱系已验证，稳、无噪点）
  - 风格差异 = sigma_s/sigma_r(笔触) + 温和全局色彩(饱和/对比/色调提亮)
  - 极简风格例外：纯 k-means 大色块（不走 stylization）
  - 绝不再用 Canny 全局勾线（在硬边上爆炸成黑点）
  - 纸纹是低频、微弱的，不引入噪点

预设: ink水墨(黑白) / ink-color彩墨 / anime二次元 / oil油画 / watercolor水彩 /
      ukiyo-e浮世绘 / minimal极简 / pencil素描 / custom自定义

水墨黑白/彩色两种选择：
  --style ink                         # 黑白水墨（默认）
  --style ink-color                   # 彩墨（保留颜料色）
  --style ink --ink-mode color        # 等价彩墨；mono 切回黑白

用法:
  python tools/stylize.py --image X.jpg --style ink --out prefix
  python tools/stylize.py --image X.jpg --style ink-color --out prefix
  python tools/stylize.py --image X.jpg --style custom --s 90 --r 0.5 --saturate 1.4 ...
"""
import argparse
import math
import os
import time

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.morphology import skeletonize, remove_small_objects
from skimage.segmentation import slic, find_boundaries

from lvdg_decompose_v5 import quantize  # k-means


# sigma_s: 笔触空间尺度(越大色块越大); sigma_r: 色彩保真(越大越平滑抽象)
PRESETS = {
    "oilbrush": {
        "desc": "油画笔触（推荐）：真实笔刷逐层绘制 + 颜料厚涂 + 画布肌理",
        "mode": "paint_oil",
    },
    "impression": {
        "desc": "印象派：碎笔触 + 明亮并列色点",
        "mode": "paint_impression",
    },
    "watercolor": {
        "desc": "水彩：淡彩湿画 + 柔和渗化 + 留纸白",
        "mode": "paint_watercolor",
    },
    "ink": {
        "desc": "写意水墨(黑白)：概括墨块 + 墨分五色 + 远淡近浓 + 留白",
        "mode": "ink_wash",
        "contrast": 1.0, "saturate": 0.0, "paper": 0.05, "bleed": 0.0,
        "ink_mode": "mono", "ink_levels": 5, "ink_soft": 0.24,
        "ink_white": 0.90, "ink_bleed": 1.4, "ink_gamma": 0.95,
    },
    "ink-color": {
        "desc": "写意水墨(彩墨)：淡彩概括 + 墨骨 + 留白",
        "mode": "ink_color",
        "contrast": 1.0, "saturate": 0.92, "paper": 0.05, "bleed": 0.0,
        "ink_mode": "color", "ink_levels": 5, "ink_soft": 0.24,
        "ink_white": 0.90, "ink_bleed": 1.4, "ink_gamma": 0.95,
    },
    "anime": {
        "desc": "二次元：赛璐璐平涂 + 干净色块边 + 明快通透配色（动画背景感）",
        "mode": "paint_anime",
    },
    "ukiyo-e": {
        "desc": "浮世绘：有限色平涂 + 平面化",
        "mode": "styl_quant", "s": 90, "r": 0.5, "k": 10, "median": 1,
        "contrast": 1.15, "saturate": 1.2, "paper": 0.12, "bleed": 0.0,
    },
    "minimal": {
        "desc": "极简：极少色大色块 + 几何化",
        "mode": "quant", "k": 5, "work": 220,
        "contrast": 1.1, "saturate": 1.25, "paper": 0.0, "bleed": 0.6,
        "up_blur": 0.8,
    },
    "pencil": {
        "desc": "素描：彩色铅笔速写",
        "mode": "pencil_color", "s": 60, "r": 0.07, "shade": 0.05,
        "contrast": 1.05, "saturate": 1.0, "paper": 0.12, "bleed": 0.7,
    },
}


# ---------------- 绘画化引擎：笔刷绘制（真·画出来，不是调滤镜） ----------------
# 构成：stylization 铺出大的色块关系 -> 笔刷按结构方向逐层绘制真实笔触
#      -> 颜料脊的厚涂高光/暗部 -> 画布肌理 -> 柔性饱和与颜色锚定（防艳成纯色）
_GRAY_W = np.array([0.299, 0.587, 0.114], np.float32)

def _paint_field(bgr, sigma=6, sigma_lo=34, seed=7):
    """笔触方向场：高梯度处沿等照度线（贴结构），平坦处用低频方向（天空长笔）。"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gs = cv2.GaussianBlur(g, (0, 0), sigma)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, 3)
    mag = np.sqrt(gx * gx + gy * gy)
    magn = np.clip(cv2.GaussianBlur(mag / (np.percentile(mag, 97) + 1e-6), (0, 0), 4), 0, 1)
    safe = mag + 1e-6
    tx, ty = -gy / safe, gx / safe
    n = np.hypot(tx, ty) + 1e-6
    tx, ty = tx / n, ty / n

    gl = cv2.GaussianBlur(g, (0, 0), sigma_lo)
    gx2 = cv2.Sobel(gl, cv2.CV_32F, 1, 0, 3)
    gy2 = cv2.Sobel(gl, cv2.CV_32F, 0, 1, 3)
    m2 = np.hypot(gx2, gy2)
    safe2 = m2 + 1e-6
    tx2, ty2 = -gy2 / safe2, gx2 / safe2
    # 极平坦处（天空）退化为水平笔势；用平滑过渡混合，避免方向突变产生竖向接缝
    flatness = np.clip(m2 / (m2.max() * 0.10 + 1e-6), 0, 1)
    tx2 = flatness * tx2 + (1 - flatness) * 1.0
    ty2 = flatness * ty2 + (1 - flatness) * 0.0

    txf = magn * tx + (1 - magn) * tx2
    tyf = magn * ty + (1 - magn) * ty2
    nf = np.hypot(txf, tyf) + 1e-6

    # 局部纹理量 tex：区分"空气"(大面积均匀、tex≈0)与"有细节的平坦区"(草地/树林, tex 高)。
    # 仅靠 mag 分不清二者——天空和草地内部 mag 都低，但 tex 差 3 倍以上。
    # 用局部标准差(p19)，按 90 分位归一到 0~1，随 field 一起冻结 -> 视频不闪。
    gm = g.astype(np.float32)
    mean = cv2.blur(gm, (19, 19))
    mean2 = cv2.blur(gm * gm, (19, 19))
    tex = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    texn = np.clip(tex / (np.percentile(tex, 90) + 1e-6), 0, 1).astype(np.float32)

    return ((txf / nf).astype(np.float32), (tyf / nf).astype(np.float32),
            magn.astype(np.float32), texn)

_TAU = 6.283185307179586


def _tapered_stroke(canvas, pts, width, color, rng=None,
                    nbr=9, dry=0.46, spill=0.42, shade=0.28,
                    phase=0.0, trng=None):
    """真实笔刷：一束笔毛，根根分明、末端翘出、深浅不一、墨少处渐淡(飞白)。

    旧版用一个光滑实心多边形填充 -> 密铺后像磨砂玻璃。新版一笔拆成 nbr 根平行
    细毛：每根横向铺满笔宽、长度不等(少数翘出笔锋)、沾色深浅不同；命中飞白的
    长毛末段颜色渐淡(墨快用完)而非戳洞——短笔(细笔层)不飞白，避免碎洞噪点。

    手绘呼吸感（phase + trng）：真实手绘动画每一帧都重画，笔触会轻微游走。
    这里给每根毛一组固定的相位/周期（trng 派生，帧间一致），再用 phase（帧号）
    驱动平滑正弦扰动——
      · 横向 off 微摆   · 长度 endf 伸缩（笔锋翘出程度变化）
      · 深浅 sh 浓淡    · 飞白 cut 位置滑动
    因为是低频、连续、每根毛相位各异，视觉上像画师逐帧重绘的"活"笔触，
    而不会出现随机跳变的闪烁。phase=0 / trng=None 时退化为完全稳定（静态图）。
    """
    n = len(pts)
    if n < 2:
        return
    if rng is None:
        rng = np.random.default_rng(7)
    d = np.gradient(pts, axis=0)
    nn = np.hypot(d[:, 0], d[:, 1]) + 1e-6
    nx, ny = -d[:, 1] / nn, d[:, 0] / nn
    base = np.asarray(color, np.float32)
    thick = max(1, int(round(width / max(1, nbr) * 1.25)))
    # 每根毛的呼吸参数：相位/周期/幅度从 trng 取，帧间固定
    if trng is not None:
        ph_off = trng.random(nbr) * _TAU
        ph_end = trng.random(nbr) * _TAU
        ph_sh = trng.random(nbr) * _TAU
        ph_cut = trng.random(nbr) * _TAU
        per_off = 16.0 + 26.0 * trng.random(nbr)   # 周期(帧)：横向摆动慢
        per_end = 10.0 + 18.0 * trng.random(nbr)   # 笔锋伸缩稍快
        per_sh = 12.0 + 20.0 * trng.random(nbr)
        per_cut = 18.0 + 28.0 * trng.random(nbr)
        a_off = 0.10 + 0.14 * trng.random(nbr)
        a_end = 0.09 + 0.12 * trng.random(nbr)
        a_sh = 0.05 + 0.07 * trng.random(nbr)
    else:
        ph_off = ph_end = ph_sh = ph_cut = np.zeros(nbr)
        per_off = per_end = per_sh = per_cut = np.ones(nbr)
        a_off = a_end = a_sh = np.zeros(nbr)

    for b in range(nbr):
        u = (b / (nbr - 1) * 2 - 1) if nbr > 1 else 0.0
        off = u * width * 0.5 * (0.82 + 0.34 * rng.random())
        if rng.random() < spill:
            endf = 1.0 + 0.10 + 0.22 * rng.random()   # 翘出笔锋的毛
        else:
            endf = 0.66 + 0.32 * rng.random()
        m = max(2, min(n, int(n * endf)))
        sh = float(np.clip(1.0 + rng.normal(0, shade * 0.5), 0.60, 1.40))
        # 时间相干扰动：只改几何/浓淡，不改 rng 调用顺序（序列仍逐帧一致）
        if trng is not None:
            off += width * a_off[b] * math.sin(phase * _TAU / per_off[b] + ph_off[b])
            endf *= 1.0 + a_end[b] * math.sin(phase * _TAU / per_end[b] + ph_end[b])
            sh *= 1.0 + a_sh[b] * math.sin(phase * _TAU / per_sh[b] + ph_sh[b])
            m = max(2, min(n, int(n * endf)))
            sh = float(np.clip(sh, 0.52, 1.52))
        seg = (pts[:m] + np.stack([nx[:m] * off, ny[:m] * off], 1)).astype(np.int32)
        c = tuple(int(v) for v in np.clip(base * sh, 0, 255))
        # 飞白只在足够长的毛上发生：末段渐淡模拟墨尽，不做断洞。
        # dry_roll 无条件掷出：rng 调用次数只依赖笔序，与 phase/m 无关，
        # 否则 m 跨过 10 的帧会错位整条随机序列 -> 闪烁。
        dry_roll = rng.random()
        dry_hit = dry_roll < dry and m >= 10
        if trng is not None and dry_hit:
            # 飞白起点随时间缓慢滑动，局部分配在 [0.55,0.9] 内
            cut = int(m * (0.72 + 0.16 * math.sin(phase * _TAU / per_cut[b] + ph_cut[b])))
        elif dry_hit:
            cut = int(rng.integers(int(m * 0.55), int(m * 0.9)))
        if dry_hit:
            cv2.polylines(canvas, [seg[:cut]], False, c, thick, cv2.LINE_AA)
            pale = tuple(int(v) for v in np.clip(base * 1.06, 0, 255))
            cv2.polylines(canvas, [seg[cut:]], False, pale, max(1, thick - 1), cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [seg], False, c, thick, cv2.LINE_AA)

def _stroke_layer(bgr, layers, seed=7, field=None, decision=None,
                  brush=None, phase=None, base=None):
    """结构保持的分层笔刷绘制：先认出结构(mag=边缘强度)，笔触贴结构走、不跨边界。

    核心修复（旧版"看不出东西"的根因）：
      · 旧：笔触颜色取路径中点 -> 横跨亮暗物体把颜色搅成漩涡。
        新：颜色取起点局部小邻域 -> 不跨物体搅色。
      · 旧：长笔触沿方向场一直冲，穿越物体边界 -> 搅乱结构。
        新：强边缘不落笔、积分遇更强边缘即停 -> 笔触留在结构内部。
      · 旧：canvas 从全图均值色开始(丢失结构)。
        新：传入 base(mean-shift 概括图) 作为底色 -> 结构一直在。
    边缘强度直接用 field[2](归一化梯度，高=边缘)，它是冻结的、帧间一致，
    因此落笔点/路径的确定性判断不会因帧而异 -> 不闪。

    field:    外部方向场 (tx,ty,mag)。视频模式传入的稳定场。
    decision: 首帧落笔掩码，后续复用保证 rng 序列逐帧相同。
    base:     mean-shift 概括底图，作为 canvas 底色（结构基底）。
    brush:    笔毛参数 dict(nbr, dry, spill, shade)。
    phase:    视频帧号；None=静态图。数值时开启手绘呼吸（每根毛相位固定、逐帧平滑）。
    ref 只用于取色：始终取当前帧颜色，画面内容是"活"的。

    返回 (canvas, decision, field)。
    """
    brush = brush or {}
    nbr = int(brush.get("nbr", 9))
    dry = float(brush.get("dry", 0.46))
    spill = float(brush.get("spill", 0.42))
    shade = float(brush.get("shade", 0.28))
    rng = np.random.default_rng(seed)
    trng = np.random.default_rng(seed + 10007) if phase is not None else None
    phase_v = float(phase) if phase is not None else 0.0
    h, w = bgr.shape[:2]
    ref = cv2.bilateralFilter(bgr, 11, 70, 70)
    if field is None:
        tx, ty, mag, tex = _paint_field(ref, seed=seed)
        field = (tx, ty, mag, tex)
    else:
        tx, ty, mag = field[:3]
        tex = field[3] if len(field) > 3 else None
    canvas = base.copy() if base is not None else np.zeros_like(ref)
    if base is None:
        canvas[:] = ref.reshape(-1, 3).mean(0).astype(np.uint8)
    new_decision = np.zeros((h, w), np.uint8) if decision is None else None
    for (r, step, thr, lscale) in layers:
        pts = [(int(x + rng.integers(0, step)), int(y + rng.integers(0, step)))
               for y in range(0, h, step) for x in range(0, w, step)]
        rng.shuffle(pts)
        for (x, y) in pts:
            x = min(max(x, 1), w - 2)
            y = min(max(y, 1), h - 2)
            m = float(mag[y, x])   # 边缘强度：高=结构边缘
            if thr > 0:
                if decision is not None:
                    skip = decision[y, x] == 0
                else:
                    skip = np.abs(canvas[y, x].astype(np.float32) - ref[y, x]).mean() < thr
                if skip:
                    continue
                if new_decision is not None:
                    new_decision[y, x] = 1
            # 强边缘上不落笔（保护轮廓），平坦区/色块内部才画
            if m > 0.70:
                continue
            length = r * lscale * (1.0 - 0.5 * m) * (1.6 - 0.8 * m)
            wdt = r * (0.42 + 0.35 * m)
            fx, fy = float(tx[y, x]), float(ty[y, x])
            if rng.random() < 0.5:
                fx, fy = -fx, -fy
            arr = []
            cx, cy = float(x), float(y)
            for _ in range(max(2, int(length))):
                iy, ix = int(cy), int(cx)
                if not (0 <= ix < w and 0 <= iy < h):
                    break
                # 积分遇更强边缘即停：笔触不跨越物体边界
                m2 = float(mag[iy, ix])
                if m2 > m + 0.25 and m2 > 0.35:
                    break
                arr.append((cx, cy))
                fx = 0.85 * fx + 0.15 * tx[iy, ix]
                fy = 0.85 * fy + 0.15 * ty[iy, ix]
                n_ = np.hypot(fx, fy) + 1e-6
                fx, fy = fx / n_, fy / n_
                cx += fx
                cy += fy
            if len(arr) < 2:
                continue
            arr = np.array(arr, np.float32)
            # 颜色取起点局部小邻域（不取路径中点）-> 不跨物体搅色
            col = ref[max(0, y - 1):y + 2, max(0, x - 1):x + 2].reshape(-1, 3).mean(0)
            col = np.clip(col * (1 + rng.normal(0, 0.04)), 0, 255)
            # 飞白深度按笔层：粗笔(r大)飞白强，细笔(r小)几乎不飞白 -> 避免碎洞
            layer_dry = dry * min(1.0, max(0.0, (r - 2.0) / 12.0))
            _tapered_stroke(canvas, arr, wdt, col, rng=rng,
                            nbr=nbr, dry=layer_dry, spill=spill, shade=shade,
                            phase=phase_v, trng=trng)
    return canvas, new_decision, field

def _soft_sat(c, gain, knee=0.30, cap=0.62, squeeze=0.35):
    """柔性饱和：只增强本就有色的区域；已经很艳的部分反而压一档，
    避免湖水/天空被推成刺眼的电光色（颜料不会那么纯）。"""
    hsv = cv2.cvtColor((np.clip(c, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    s = hsv[..., 1] / 255.0
    gate = np.clip((s - knee) / (1 - knee), 0, 1)
    s2 = s * (1 + (gain - 1) * gate)
    s2 = s2 - np.maximum(s2 - cap, 0) * squeeze
    hsv[..., 1] = np.clip(s2, 0, 1) * 255
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

def _anchor_color(c, bgr, amount=0.16):
    """颜色锚定：Lab 的 a/b 向原图拉回一部分，防止色相整体漂移。"""
    o = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab_c = cv2.cvtColor((np.clip(c, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_o = cv2.cvtColor((np.clip(o, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_c[..., 1:] = lab_c[..., 1:] * (1 - amount) + lab_o[..., 1:] * amount
    return cv2.cvtColor(lab_c.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0

def _paint_ridge(c, base_bgr, amount=0.35):
    """厚涂：把笔触的高频起伏当作颜料厚度，用斜光压出凸脊与凹槽。"""
    g = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hi = g - cv2.GaussianBlur(g, (0, 0), 1.6)
    e = cv2.Sobel(hi, cv2.CV_32F, 1, 1, 3)
    e = e / (np.abs(e).max() + 1e-6)
    lit = np.clip(e, 0, 1)[..., None] * np.array([1.0, 0.98, 0.92], np.float32)
    shd = np.clip(-e, 0, 1)[..., None] * np.array([0.70, 0.74, 0.84], np.float32)
    return np.clip(c * (1 + amount * 0.5 * lit) - amount * 0.32 * shd, 0, 1)

def _canvas_tex(c, amt=0.022, den=48, seed=2):
    h, w = c.shape[:2]
    rng = np.random.default_rng(seed)
    ny, nx = max(8, h // den), max(8, w // den)
    ry = cv2.resize(rng.normal(0, 1, (ny, 1)), (w, h), interpolation=cv2.INTER_CUBIC)
    rx = cv2.resize(rng.normal(0, 1, (1, nx)), (w, h), interpolation=cv2.INTER_CUBIC)
    tex = cv2.GaussianBlur(0.6 * rx + 0.6 * ry, (0, 0), 1.0)
    return np.clip(c + amt * (tex / (tex.std() + 1e-6))[..., None], 0, 1)

# 三种绘画风格：同一个笔刷引擎，不同笔性/色彩/概括程度
PAINT_CFG = {
    # 油画：中粗概括、厚涂明显、色彩沉稳浓郁
    "oil": dict(sp=28, sr=42, wgt=0.80, sat=1.34, imp=0.55, contrast=1.10,
                warm=(1.05, 1.0, 0.94), anchor=0.12, wash=0.0, sharpen=True,
                brush=dict(nbr=9, dry=0.46, spill=0.42, shade=0.28),
                layers=((26, 16, 0, 2.2), (14, 10, 7, 2.4), (7, 7, 13, 2.6), (3.4, 4, 20, 2.4))),
    # 印象派：更细碎笔触、更亮更艳、色点并列
    "impression": dict(sp=24, sr=38, wgt=0.88, sat=1.52, imp=0.40, contrast=1.16,
                       warm=(1.06, 1.0, 0.92), anchor=0.10, wash=0.0, sharpen=True,
                       brush=dict(nbr=7, dry=0.52, spill=0.55, shade=0.34),
                       layers=((20, 12, 0, 1.7), (11, 8, 6, 1.9), (5.5, 5, 12, 2.1), (3.0, 3, 18, 2.1))),
    # 水彩：强概括、淡彩、湿润留白、弱笔触（几乎不飞白，保持湿润连贯）
    "watercolor": dict(sp=34, sr=50, wgt=0.45, sat=1.12, imp=0.0, contrast=0.98,
                       warm=(1.01, 1.0, 0.97), anchor=0.10, wash=0.60, sharpen=False,
                       brush=dict(nbr=6, dry=0.10, spill=0.25, shade=0.16),
                       layers=((18, 14, 0, 2.6), (9, 9, 8, 2.4), (4.5, 6, 16, 2.2))),
}


def paint_painterly(bgr, cfg, target=None, field=None, decision=None,
                    return_meta=False, phase=None):
    """绘画化：mean-shift 概括出干净色块 -> 按结构方向分层落笔 -> 厚涂/画布收尾。

    field/decision: 视频模式传入的稳定笔触几何（见 _stroke_layer）。
    return_meta: True 时返回 (rgb, field, decision) 供下一帧复用。
    phase: 视频帧号；None=静态图。数值时笔触按帧呼吸（每帧都不同但不闪）。
    """
    H, W = target if target else bgr.shape[:2]
    work = bgr
    maxdim = 1280
    if max(work.shape[:2]) > maxdim:
        sc = maxdim / max(work.shape[:2])
        work = cv2.resize(work, (int(work.shape[1] * sc), int(work.shape[0] * sc)),
                          interpolation=cv2.INTER_AREA)
    h, w = work.shape[:2]

    base = cv2.pyrMeanShiftFiltering(work, int(cfg["sp"]), int(cfg["sr"]))
    # 笔触颜色取自"轻度保边平滑的原图"而不是被抹平的底图：
    # 这样大色块内部仍有真实的明暗/色彩变化，像颜料一层层盖上去，而不是刷一块平色
    src = cv2.bilateralFilter(work, 9, 45, 45)
    # field/decision 统一由 _stroke_layer 生成/沿用。首帧(decision=None)先用内容判断
    # 生成几何，再用它重绘一次——让首帧与后续冻结帧走完全相同的绘制路径。
    # 否则首帧内容判断(decision=None)与后续掩码判断(decision!=None)的落笔点不同，
    # rng 序列错位 -> 笔毛/飞白图案帧间跳变(闪烁)。静态图(return_meta=False)只画一次。
    strokes, new_decision, field = _stroke_layer(src, cfg["layers"], field=field,
                                                 decision=decision, brush=cfg.get("brush"),
                                                 phase=phase, base=base)
    if decision is None and return_meta and new_decision is not None:
        # 视频首帧：用刚生成的 field/decision 重绘，与后续帧路径一致（同 phase）
        strokes, _, field = _stroke_layer(src, cfg["layers"], field=field,
                                          decision=new_decision, brush=cfg.get("brush"),
                                          phase=phase, base=base)
    if new_decision is None:      # 复用了传入的 decision，保持不变
        new_decision = decision

    # 混合权重：边缘(mag高)处回退到底图保结构，平坦区铺笔触质感。
    # 旧版是 wgt*(0.60+1.0*mag)——边缘权重反而最高，把物体轮廓盖住 -> 看不出东西。
    mag = field[2]
    bw = cfg["wgt"] * (0.95 - 0.85 * mag)
    # 空气压淡：天空/空气是大面积均匀区(tex≈0)，草地/树林虽平坦但有细节(tex 高)。
    # 只用 mag 时二者权重都最高 -> 天空铺满鱼鳞笔触；再用 tex 打一档折扣：
    # tex≈0 处只保留 22% 笔触权重(淡而透)，tex 高处不打折(质感完整保留)。
    tex = field[3] if len(field) > 3 else None
    if tex is not None:
        air = 0.22 + 0.78 * tex
        bw = bw * air
    wmap = np.clip(bw, 0, 0.92)[..., None]
    mixed = (base.astype(np.float32) * (1 - wmap) + strokes.astype(np.float32) * wmap).astype(np.uint8)

    c = cv2.cvtColor(mixed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if cfg["wash"] > 0:                      # 水彩：亮部往纸白洗 + 轻微湿边柔化
        paper = np.array([0.985, 0.975, 0.955], np.float32)
        lum = c @ _GRAY_W
        wv = (np.clip((lum - 0.76) / 0.18, 0, 1) ** 1.2)[..., None] * cfg["wash"]
        c = c * (1 - wv) + paper[None, None, :] * wv
        c = cv2.GaussianBlur(c, (0, 0), 0.7)
    c = _soft_sat(c, cfg["sat"], knee=0.28)
    c = _anchor_color(c, work, cfg["anchor"])
    c = np.clip((c - 0.5) * cfg["contrast"] + 0.5, 0, 1)
    c = np.clip(c * np.array(cfg["warm"], np.float32), 0, 1)
    if cfg["imp"] > 0:
        c = _paint_ridge(c, mixed, cfg["imp"])
    if cfg["sharpen"]:                       # 收笔锐化，让笔触边缘干脆
        blur = cv2.GaussianBlur(c, (0, 0), 1.2)
        c = np.clip(c + 0.55 * (c - blur), 0, 1)
    c = _canvas_tex(c, amt=0.02 if cfg["wash"] == 0 else 0.012)

    if (h, w) != (H, W):
        c = np.asarray(Image.fromarray((np.clip(c, 0, 1) * 255).astype(np.uint8))
                       .resize((W, H), Image.LANCZOS)).astype(np.float32) / 255.0
    out = np.clip(c, 0, 1)
    if return_meta:
        return out, field, new_decision
    return out


def paint_oilbrush(bgr, target=None):
    """油画笔触（默认主力风格）。"""
    return paint_painterly(bgr, PAINT_CFG["oil"], target)


def paint_impression(bgr, target=None):
    """印象派：碎笔触 + 高饱和并列色点。"""
    return paint_painterly(bgr, PAINT_CFG["impression"], target)


def paint_watercolor(bgr, target=None):
    """水彩：淡彩湿画 + 留纸白。"""
    return paint_painterly(bgr, PAINT_CFG["watercolor"], target)


# ---------------- 二次元 / 赛璐璐：有限色板平涂 + 硬边明暗 ----------------
# 与"描轮廓"彻底不同：色块边界用同色系暗边分色，绝无黑色勾线。
# 明暗做 2~3 阶硬边（动画赛璐璐的特征），天空等大面积保持干净。
ANIME_CFG = dict(
    sp=20, sr=46,          # mean-shift 概括强度（抹掉树叶/碎石碎细节）
    k=14,                  # 有限色板数量
    t1=0.36, t2=0.66, sw=0.035,   # 明暗分层阈值 + 过渡宽度（越小越硬边）
    shadow=(0.78, 0.15, 0.12),    # 暗阶基准 + 两阶提亮量 -> 0.78 / 0.93 / 1.05
    edge=0.10,             # 同色系分界暗边强度（非黑线）
    sat=1.18, lift=0.02, contrast=1.06,
)


def _cel_step(x, t, w):
    """窄过渡的硬边阶梯（smoothstep），用于赛璐璐明暗分界。"""
    y = np.clip((x - (t - w)) / (2 * w), 0, 1)
    return y * y * (3 - 2 * y)


def paint_anime(bgr, target=None, palette=None):
    """二次元赛璐璐：概括色块 -> 有限色板平涂 -> 硬边明暗 -> 同色分界 -> 通透配色。

    palette: 可选的固定色板[K,3]（0~1）。视频模式复用首帧色板，避免帧间色板漂移闪烁。
    返回 (rgb, centers) —— centers 为本次使用的色板，供后续帧复用。
    """
    H, W = target if target else bgr.shape[:2]
    work = bgr
    maxdim = 1280
    if max(work.shape[:2]) > maxdim:
        sc = maxdim / max(work.shape[:2])
        work = cv2.resize(work, (int(work.shape[1] * sc), int(work.shape[0] * sc)),
                          interpolation=cv2.INTER_AREA)
    h, w = work.shape[:2]
    cfg = ANIME_CFG

    # 1) 强概括：抹掉碎细节，只留大色块
    sm = cv2.pyrMeanShiftFiltering(work, cfg["sp"], cfg["sr"])
    sm = cv2.bilateralFilter(sm, 9, 45, 45)

    # 2) 有限色板量化（小图 kmeans 加速）
    sw, sh = max(160, w // 2), max(90, h // 2)
    small = cv2.resize(sm, (sw, sh), interpolation=cv2.INTER_AREA)
    srgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if palette is None:
        labels, centers, _ = quantize(srgb, cfg["k"], seed=7)
    else:
        centers = np.asarray(palette, np.float32)
        d = ((srgb[:, :, None, :] - centers[None, None, :, :]) ** 2).sum(-1)
        labels = d.argmin(-1)
    q = np.clip(centers[labels], 0, 1)

    # 3) Lanczos 上采样柔化锯齿，保留色块
    base = cv2.resize((q * 255).astype(np.uint8), (w, h),
                      interpolation=cv2.INTER_LANCZOS4).astype(np.float32) / 255.0
    base = cv2.GaussianBlur(base, (0, 0), 0.8)

    # 4) 赛璐璐硬边明暗：在 Lab 的 L 通道做阶梯，保色相
    lab = cv2.cvtColor((base * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] / 255.0
    s1 = _cel_step(L, cfg["t1"], cfg["sw"])
    s2 = _cel_step(L, cfg["t2"], cfg["sw"])
    f = cfg["shadow"][0] + cfg["shadow"][1] * s1 + cfg["shadow"][2] * s2
    lab[..., 0] = np.clip(L * f * 255, 0, 255)
    cel = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0

    # 5) 同色系分界（色块之间的淡淡暗边，让平涂分色更清晰；不是黑色描边）
    if cfg["edge"] > 0:
        lb = cv2.resize(labels.astype(np.float32), (w, h),
                        interpolation=cv2.INTER_NEAREST).astype(np.int32)
        bd = cv2.GaussianBlur(find_boundaries(lb, mode="thick").astype(np.float32), (0, 0), 0.6)
        cel = cel * (1 - cfg["edge"] * bd[..., None])

    # 6) 通透配色：柔性饱和 + 提亮 + 冷调高光（动画背景感）
    c = _soft_sat(cel, cfg["sat"], knee=0.22)
    c = np.clip(c * cfg["contrast"] + cfg["lift"], 0, 1)

    # 高光保护：原图里接近纯白的天空，色板量化+提亮后容易糊成死白一片。
    # 把极亮且原本就偏冷的色板中心，压回带一点蓝的"天空色"，保留通透层次而非纸白洞。
    sky_tint = np.array([0.86, 0.92, 1.0], np.float32)
    lum = c @ _GRAY_W
    hi = np.clip((lum - 0.90) / 0.08, 0, 1)[..., None]
    c = c * (1 - 0.55 * hi) + sky_tint[None, None, :] * (0.55 * hi)
    hm = np.clip((lum - 0.72) / 0.25, 0, 1)[..., None]
    c = np.clip(c + hm * np.array([0.0, 0.012, 0.035], np.float32), 0, 1)

    if (h, w) != (H, W):
        c = np.asarray(Image.fromarray((c * 255).astype(np.uint8))
                       .resize((W, H), Image.LANCZOS)).astype(np.float32) / 255.0
    return np.clip(c, 0, 1), centers


def add_paper(img, amount, seed=0):
    if amount <= 0:
        return img
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.normal(0, 1, (max(8, h // 24), max(8, w // 24))),
                        (w, h), interpolation=cv2.INTER_CUBIC)
    fine = gaussian_filter(rng.normal(0, 1, (h, w)), 0.8)
    tex = 0.7 * coarse + 0.3 * fine
    tex = tex / (tex.std() + 1e-6)
    return np.clip(img + amount * 0.035 * tex[..., None], 0, 1)


def colorize(rgb, kind):
    """温和的色调风格化"""
    if kind == "cel":
        # 二次元：轻微提亮 + 冷调高光
        return np.clip(rgb * 1.05 + np.array([0.01, 0.01, 0.03]), 0, 1)
    if kind == "oil":
        # 油画：暖褐底 + 轻微暗角
        return np.clip(rgb * np.array([1.05, 1.0, 0.93]), 0, 1)
    return rgb


def stylize(img, p, seed=0):
    bgr_full = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    H, W = bgr_full.shape[:2]
    mode = p["mode"]

    # ---- 二次元赛璐璐：返回 (rgb, palette) ----
    if mode == "paint_anime":
        rgb, _ = paint_anime(bgr_full, (H, W))
        return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))

    # ---- "从照片到画"三种画风：自带完整色彩，用原尺寸处理并直接返回 ----
    if mode.startswith("paint_"):
        fn = {"paint_oil": paint_oilbrush,
              "paint_impression": paint_impression,
              "paint_watercolor": paint_watercolor}[mode]
        rgb = fn(bgr_full, (H, W))
        return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))

    bgr = bgr_full
    maxdim = 900
    if max(H, W) > maxdim:
        sc = maxdim / max(H, W)
        bgr = cv2.resize(bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]

    # ---- 画笔 / 色块基础 ----
    if mode == "styl":
        out = cv2.stylization(bgr, sigma_s=int(p["s"]), sigma_r=float(p["r"]))
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    elif mode == "styl_quant":
        out = cv2.stylization(bgr, sigma_s=int(p["s"]), sigma_r=float(p["r"]))
        base = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # 在 styl 基础上做轻度量化（保勾边）
        small = cv2.resize(bgr, (max(16, int(w // 2)), max(16, int(h // 2))),
                           interpolation=cv2.INTER_AREA)
        srgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lab, cen, _ = quantize(srgb, int(p["k"]), seed)
        q = np.clip(cen[lab], 0, 1)
        if p.get("median"):
            m = int(p["median"])
            q = cv2.medianBlur((q * 255).astype(np.uint8), m if m % 2 else m + 1).astype(np.float32) / 255.0
        if q.ndim == 2:
            q = np.stack([q, q, q], axis=-1)
        qbig = np.asarray(Image.fromarray((q * 255).astype(np.uint8))
                          .resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0
        if qbig.ndim == 2:
            qbig = np.stack([qbig, qbig, qbig], axis=-1)
        rgb = base * 0.45 + qbig * 0.55
    elif mode == "quant":
        work = p.get("work", 220)
        sc = work / max(h, w)
        small = cv2.resize(bgr, (max(16, int(w * sc)), max(16, int(h * sc))),
                           interpolation=cv2.INTER_AREA)
        srgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lab, cen, _ = quantize(srgb, int(p["k"]), seed)
        q = np.clip(cen[lab], 0, 1)
        if q.ndim == 2:
            q = np.stack([q, q, q], axis=-1)
        rgb = np.asarray(Image.fromarray((np.clip(q, 0, 1) * 255).astype(np.uint8))
                         .resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        if p.get("up_blur"):
            rgb = gaussian_filter(rgb, sigma=(p["up_blur"], p["up_blur"], 0))
    elif mode in ("ink_wash", "ink_color", "pencil_color"):
        # 写意山水：概括成墨块 + 墨分五色 + 远淡近浓 + 留白 + 渗墨
        # 关键：不是照片去色，而是把画面概括成"几笔墨"（用户追求水墨意境）
        if mode in ("ink_wash", "ink_color"):
            # 1) 强双边概括：抹掉碎石/树叶碎细节，只留大明暗结构
            base = cv2.bilateralFilter(bgr, 19, 110, 110)
            g = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            # 2) 渗墨：多级高斯柔化边缘（宣纸吸水感）
            g = cv2.GaussianBlur(g, (0, 0), float(p.get("ink_bleed", 1.4)))

            # 3) 空气透视：远(上)淡、近(下)浓
            hh = g.shape[0]
            depth = 0.86 + 0.14 * np.linspace(0, 1, hh, dtype=np.float32)[:, None]

            # 4) 亮度 -> 墨：墨分五色(levels) + 软过渡(soft) + 克制留白(white)
            gamma = float(p.get("ink_gamma", 0.95))
            levels = int(p.get("ink_levels", 5))
            soft = float(p.get("ink_soft", 0.24))
            white = float(p.get("ink_white", 0.90))
            # 自适应：仅对"碎石滩等极碎场景"退化墨阶避免碎斑；一般山水保持浓墨块
            # 判据：小尺度拉普拉斯能量高的像素比例（碎石滩~0.23，一般山水<0.04）
            if p.get("ink_adaptive", 1):
                lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
                busy = float(np.mean(np.abs(lap) > 0.05))
                if busy > 0.15:            # 碎石滩等极碎场景：柔和墨韵
                    levels = 0
                    soft = 0.0
            gg = np.clip(g, 0, 1) ** gamma * depth
            keep = np.clip((gg - white) / max(1 - white, 1e-3), 0, 1)
            keep = keep * keep * (3 - 2 * keep)  # smoothstep，亮部留白
            ink = 1.0 - gg
            if levels > 0:
                q = np.round(ink * (levels - 1)) / (levels - 1)
                ink = (1 - soft) * q + soft * ink
            ink = np.clip(ink * (1 - 0.96 * keep) * 1.06, 0, 1)  # 浓墨点睛

            paper = np.array([0.968, 0.955, 0.930], np.float32)
            dark = np.array([0.06, 0.065, 0.08], np.float32)
            if mode == "ink_wash":
                rgb = paper[None, None, :] * (1 - ink[..., None]) + \
                      dark[None, None, :] * ink[..., None]
            else:
                # 彩墨：概括后的色彩淡彩化 + 轻墨骨 + 留白，清新的写意淡彩
                c = cv2.cvtColor(base, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                gray = (c @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
                c = gray + (c - gray) * 0.85  # 淡彩（保色）
                c = c * (1.0 - 0.42 * ink[..., None]) + 0.10  # 轻墨骨 + 提亮
                wm = keep[..., None] * 0.92
                c = c * (1 - wm) + paper[None, None, :] * wm
                rgb = c
            rgb = np.clip(rgb, 0, 1)
        else:
            sk, _ = cv2.pencilSketch(bgr, sigma_s=int(p["s"]), sigma_r=float(p["r"]),
                                     shade_factor=float(p["shade"]))
            if sk.ndim == 2:
                rgb = np.stack([sk, sk, sk], axis=-1).astype(np.float32) / 255.0
            else:
                rgb = sk.astype(np.float32) / 255.0
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)

    # ---- 色调风格化 ----
    if p.get("colorize"):
        rgb = colorize(rgb, p["colorize"])

    # ---- 温和色彩调整 ----
    sat = p.get("saturate", 1.0)
    if abs(sat - 1.0) > 1e-3:
        gray = (rgb @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
        rgb = np.clip(gray + (rgb - gray) * sat, 0, 1)
    con = p.get("contrast", 1.0)
    if abs(con - 1.0) > 1e-3:
        rgb = np.clip((rgb - 0.5) * con + 0.5, 0, 1)
    if p.get("lift"):
        rgb = np.clip(rgb + p["lift"], 0, 1)

    # ---- 暗角（油画）----
    if p.get("vignette"):
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w / 2, h / 2
        d = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2) / 1.414
        v = 1 - p["vignette"] * np.clip(d - 0.4, 0, 1)[..., None]
        rgb = np.clip(rgb * v, 0, 1)

    # ---- 渗透柔化 ----
    if p.get("bleed"):
        rgb = gaussian_filter(rgb, sigma=(p["bleed"], p["bleed"], 0))

    # ---- 放大回原尺寸 ----
    if (h, w) != (H, W):
        rgb = np.asarray(Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
                         .resize((W, H), Image.LANCZOS)).astype(np.float32) / 255.0

    # ---- 纸纹 ----
    rgb = add_paper(rgb, p.get("paper", 0), seed)

    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--style", default="ink", choices=list(PRESETS.keys()) + ["custom"])
    ap.add_argument("--ink-mode", choices=["mono", "color"], default=None,
                    help="水墨子模式：mono 黑白 / color 彩墨（style=ink 或 ink-color 时生效）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ov = {"k": int, "work": int, "s": int, "r": float, "shade": float,
          "contrast": float, "saturate": float, "paper": float, "bleed": float,
          "ink_levels": int, "ink_soft": float, "ink_white": float,
          "ink_bleed": float, "ink_gamma": float}
    for key, typ in ov.items():
        # ink_* 参数同时支持连字符写法 --ink-levels
        opts = [f"--{key}"]
        if key.startswith("ink_"):
            opts.append(f"--{key.replace('_', '-')}")
        ap.add_argument(*opts, type=typ, default=None, dest=key)
    args = ap.parse_args()

    if args.list:
        for k, v in PRESETS.items():
            print(f"{k:12s} {v['desc']}")
        return
    if not args.out:
        ap.error("需要 --out 指定输出路径（除非使用 --list）")

    base = dict(PRESETS["minimal"]) if args.style == "custom" else dict(PRESETS[args.style])
    if args.style == "custom":
        base.update({"mode": "styl", "s": 90, "r": 0.5, "k": 0})
    p = base
    if args.ink_mode and args.style in ("ink", "ink-color"):
        # 整份模板切换，保证 --ink-mode 与快捷预设输出完全一致
        p = dict(PRESETS["ink"] if args.ink_mode == "mono" else PRESETS["ink-color"])
    for key in ov:
        val = getattr(args, key)
        if val is not None:
            p[key] = val

    t0 = time.time()
    img = Image.open(args.image).convert("RGB")
    out = stylize(img, p, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.save(args.out)
    comp = Image.new("RGB", (img.width * 2, img.height), (30, 30, 30))
    comp.paste(img, (0, 0)); comp.paste(out, (img.width, 0))
    comp.save(args.out.replace(".png", "_compare.png"))
    print(f"[stylize] {args.style}: {img.size} -> {args.out} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
