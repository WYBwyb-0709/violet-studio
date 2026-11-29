"""原型：用局部纹理量区分'空气'与'有细节的平坦区'，压淡天空笔触。

天空/空气 = 大面积均匀、纹理极少；草地/树林 = 有细碎纹理的平坦区。
当前 wmap 只看边缘梯度 mag，天空 mag≈0 反而笔触权重最高 -> 空气笔触最密。
加一个局部纹理图 tex：tex 低处（空气）大幅压低笔触权重，tex 高处（草地）保持。
"""
import sys, cv2, numpy as np
sys.path.insert(0, 'tools')
import stylize as S
from PIL import Image, ImageDraw

GRAY_W = np.array([0.299, 0.587, 0.114], np.float32)

def local_texture(gray, k=19):
    """局部纹理量 = 局部标准差。天空≈0，草地/树林高。"""
    g = gray.astype(np.float32) / 255.0
    m = cv2.blur(g, (k, k))
    m2 = cv2.blur(g * g, (k, k))
    return np.sqrt(np.maximum(m2 - m * m, 0.0))

def make(base, strokes, mag, tex, wgt, floor):
    """floor=空气处保留的笔触权重比例。floor 越小空气越淡。"""
    texn = np.clip(tex / (np.percentile(tex, 90) + 1e-6), 0, 1)
    air = floor + (1 - floor) * texn          # 空气处≈floor，纹理丰富处≈1
    w = np.clip(wgt * (0.95 - 0.85 * mag) * air, 0, 0.92)[..., None]
    return (base.astype(np.float32) * (1 - w) + strokes.astype(np.float32) * w).astype(np.uint8)

def postprocess(mixed, cfg, work):
    c = cv2.cvtColor(mixed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    c = S._soft_sat(c, cfg["sat"], knee=0.28)
    c = S._anchor_color(c, work, cfg["anchor"])
    c = np.clip((c - 0.5) * cfg["contrast"] + 0.5, 0, 1)
    c = np.clip(c * np.array(cfg["warm"], np.float32), 0, 1)
    if cfg["imp"] > 0:
        c = S._paint_ridge(c, mixed, cfg["imp"])
    if cfg["sharpen"]:
        blur = cv2.GaussianBlur(c, (0, 0), 1.2)
        c = np.clip(c + 0.55 * (c - blur), 0, 1)
    c = S._canvas_tex(c, amt=0.02)
    return (np.clip(c, 0, 1) * 255).astype(np.uint8)

def main():
    for path, name in [('/workspace/sources/p11.jpg', '风景')]:
        bgr = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        oh, ow = bgr.shape[:2]
        sc = 560 / ow
        work = cv2.resize(bgr, (560, int(oh * sc)), interpolation=cv2.INTER_AREA)
        h, w = work.shape[:2]
        cfg = S.PAINT_CFG['oil']
        base = cv2.pyrMeanShiftFiltering(work, int(cfg['sp']), int(cfg['sr']))
        src = cv2.bilateralFilter(work, 9, 45, 45)
        strokes, decision, field = S._stroke_layer(src, cfg['layers'], brush=cfg['brush'], base=base)
        mag = field[2]
        tex = local_texture(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY))
        texn = np.clip(tex / (np.percentile(tex, 90) + 1e-6), 0, 1)

        print(f'{name}: tex 天空区(上1/3)均值={texn[:h//3].mean():.3f} '
              f'纹理区(下2/3)均值={texn[2*h//3:].mean():.3f} '
              f'mag 天空={mag[:h//3].mean():.3f} 纹理区={mag[2*h//3:].mean():.3f}')

        outs = []
        labels = []
        outs.append(work); labels.append('原图')
        cur = postprocess(make(base, strokes, mag, tex, cfg['wgt'], 1.0), cfg, work)
        outs.append(cur); labels.append('当前(air=1.0)')
        for floor in [0.30, 0.15]:
            o = postprocess(make(base, strokes, mag, tex, cfg['wgt'], floor), cfg, work)
            outs.append(o); labels.append(f'空气压淡 air={floor}')

        # tex 可视化
        tvis = cv2.applyColorMap((texn * 255).astype(np.uint8), cv2.COLORMAP_JET)
        outs.append(cv2.cvtColor(tvis, cv2.COLOR_BGR2RGB)); labels.append('纹理图tex(蓝=空气)')

        H, W = outs[0].shape[:2]
        cols = len(outs)
        canvas = Image.new('RGB', (W * cols, H + 24), (25, 25, 25))
        d = ImageDraw.Draw(canvas)
        for i, (o, lab) in enumerate(zip(outs, labels)):
            canvas.paste(Image.fromarray(o), (i * W, 24))
            d.text((i * W + 5, 5), lab, fill=(255, 255, 255))
        outp = f'/workspace/gallery_styles/proto_air_{name}.png'
        canvas.save(outp)
        print('saved', outp, canvas.size)

if __name__ == '__main__':
    main()
