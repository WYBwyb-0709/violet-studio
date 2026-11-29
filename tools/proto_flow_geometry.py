"""原型：光流 warp 笔触几何（落笔决策+方向场），让笔触跟随画面运动。

与失败的旧路线区别：
  · 旧：warp 画好的笔触像素图 -> 插值模糊 = 加一层糊。
  · 新：warp 稀疏/低频的几何(decision 掩码 + 方向场)，每帧仍用锐利笔刷重画。
        笔触位置跟着画面走，但每一笔都是现画的 -> 跟手且不糊。

流程：
  1) 锚帧(每 reset 帧)算一次 field/decision。
  2) 逐帧用 Farneback 光流把锚帧几何 warp 到当前帧。
  3) decision 最近邻 warp(保二值)，field 线性 warp 后方向 renormalize。
  4) 用 warp 后的几何 + 当前帧颜色重绘。
输出对比：冻结版 vs 运动补偿版的关键帧 + 水区放大。
"""
import os, sys, subprocess, tempfile
import cv2, numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sidecar", "app"))
import style_core

SRC = "/workspace/sources/p11.jpg"
OUT = "/workspace/gallery_styles"
STYLE = "oilbrush"
N = 30
PW = 640


def build_frames():
    img = Image.open(SRC).convert("RGB")
    W, H = img.size
    ph = int(H * PW / W) // 2 * 2
    big = img.resize((1280, int(H * 1280 / W)), Image.LANCZOS)
    BW, BH = big.size
    cw, ch = int(BW * 0.82), int(BH * 0.82)
    frames = []
    for i in range(N):
        t = i / (N - 1)
        x0 = int((BW - cw) * t)
        y0 = int((BH - ch) * (0.5 + 0.12 * np.sin(t * np.pi)))
        frames.append(np.asarray(big.crop((x0, y0, x0 + cw, y0 + ch)).resize((PW, ph), Image.LANCZOS)))
    return frames


def flow_warp_field(field, flow):
    """用光流 warp 方向场(field=(tx,ty,mag,tex))，方向分量 renormalize。"""
    tx, ty, mag, tex = field[:4]
    h, w = mag.shape
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    mx = (gx + flow[..., 0]).astype(np.float32)
    my = (gy + flow[..., 1]).astype(np.float32)
    wtx = cv2.remap(tx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wty = cv2.remap(ty, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wmag = cv2.remap(mag, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wtex = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    n = np.hypot(wtx, wty) + 1e-6
    return (wtx / n, wty / n, wmag, wtex)


def flow_warp_decision(decision, flow):
    h, w = decision.shape
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    mx = (gx + flow[..., 0]).astype(np.float32)
    my = (gy + flow[..., 1]).astype(np.float32)
    return cv2.remap(decision, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)


def calc_flow(prev_gray, cur_gray):
    return cv2.calcOpticalFlowFarneback(prev_gray, cur_gray, None, 0.5, 3, 24, 3, 5, 1.2, 0)


def accumulate_flow(prev_cum, delta):
    """把上一累计流按 delta 再搬一次，加上 delta：得到 锚帧->当前帧 的累计流。"""
    h, w = delta.shape[:2]
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    mx = (gx + delta[..., 0]).astype(np.float32)
    my = (gy + delta[..., 1]).astype(np.float32)
    wx = cv2.remap(prev_cum[..., 0], mx, my, cv2.INTER_LINEAR)
    wy = cv2.remap(prev_cum[..., 1], mx, my, cv2.INTER_LINEAR)
    return np.stack([wx + delta[..., 0], wy + delta[..., 1]], -1)


def main():
    frames = build_frames()
    print("帧数", len(frames), frames[0].shape)

    frozen, flowseq = [], []
    reset = 15
    anchor_meta = {}
    cum = None
    last_gray = None
    anchor_idx = -1
    for i, fr in enumerate(frames):
        # 冻结版：几何整段复用
        mf = dict(anchor_meta); mf["phase"] = i
        of, _ = style_core.apply_frame(Image.fromarray(fr), STYLE, meta=mf)
        frozen.append(np.asarray(of))

        if i % reset == 0 or i == 0:
            anchor_meta = {}
            _, anchor_meta = style_core.apply_frame(Image.fromarray(fr), STYLE, meta=anchor_meta)
            anchor_meta["field"] = tuple(anchor_meta["field"])
            cum = np.zeros((fr.shape[0], fr.shape[1], 2), np.float32)
            last_gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
            anchor_idx = i
        else:
            delta = calc_flow(last_gray, cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY))
            cum = accumulate_flow(cum, delta)
            last_gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)

        field_w = flow_warp_field(anchor_meta["field"], cum)
        dec_w = flow_warp_decision(anchor_meta["decision"], cum)
        m = {"field": field_w, "decision": dec_w, "phase": i}
        oa, _ = style_core.apply_frame(Image.fromarray(fr), STYLE, meta=m)
        flowseq.append(np.asarray(oa))
        if i % 6 == 0:
            print("  帧", i)

    def mad(a, b):
        return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
    fd = [mad(frozen[i], frozen[i-1]) for i in range(1, N)]
    ad = [mad(flowseq[i], flowseq[i-1]) for i in range(1, N)]
    sd = [mad(frames[i], frames[i-1]) for i in range(1, N)]
    print(f"帧间MAD 源={np.mean(sd):.2f} 冻结={np.mean(fd):.2f} 光流几何={np.mean(ad):.2f}")

    # 拼接：上排冻结、下排光流几何，各4帧；每帧下方裁水区放大
    picks = [0, 6, 12, 24]
    h, w = frozen[0].shape[:2]
    y0, y1 = int(h * 0.55), int(h * 0.9)
    x0, x1 = int(w * 0.1), int(w * 0.8)
    water_h = y1 - y0
    canvas = Image.new("RGB", (w * 4, (h + water_h + 20) * 2), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for r, (label, seq) in enumerate([("冻结", frozen), ("光流几何", flowseq)]):
        for c, idx in enumerate(picks):
            full = Image.fromarray(seq[idx])
            canvas.paste(full, (c * w, r * (h + water_h + 20) + 20))
            water = full.crop((x0, y0, x1, y1)).resize((w, water_h), Image.LANCZOS)
            canvas.paste(water, (c * w, r * (h + water_h + 20) + 20 + h))
            d.text((c * w + 5, r * (h + water_h + 20) + 4), f"{label} frame{idx}", fill=(255, 255, 255))
    canvas.save(os.path.join(OUT, "proto_flow_geo.png"))
    print("saved proto_flow_geo.png", canvas.size)

    # 导出成片
    with tempfile.TemporaryDirectory() as td:
        for name, seq in [("frozen", frozen), ("flowgeo", flowseq)]:
            dd = os.path.join(td, name); os.makedirs(dd)
            for i, o in enumerate(seq):
                Image.fromarray(o).save(os.path.join(dd, f"o_{i:03d}.png"))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "12",
                            "-i", os.path.join(dd, "o_%03d.png"), "-c:v", "libopenh264",
                            "-b:v", "3000k", "-pix_fmt", "yuv420p",
                            os.path.join(OUT, f"pan_{name}.mp4")], check=True)
    print("done")


if __name__ == "__main__":
    main()
