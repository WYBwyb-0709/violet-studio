"""风格化核心：复用 tools/stylize.py 的算法，向 API 暴露风格列表与处理函数。

设计：不重复实现算法，用 importlib 从仓库 tools/ 目录加载唯一实现，
保证 CLI 与桌面端行为完全一致。打包（PyInstaller）时需把 tools/ 作为 datas 一并打包。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

_spec = importlib.util.spec_from_file_location("violet_stylize", _TOOLS / "stylize.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # type: ignore[union-attr]

PRESETS: dict = _mod.PRESETS
stylize = _mod.stylize


def list_styles() -> list[dict]:
    """可用风格列表（含中文说明）。"""
    return [{"key": k, "desc": v["desc"]} for k, v in PRESETS.items()]


def apply(image, style: str, **overrides):
    """对 PIL 图片套用风格，返回 PIL 图片。overrides 覆盖预设参数。"""
    if style not in PRESETS:
        raise ValueError(f"未知风格: {style}")
    p = dict(PRESETS[style])
    for k, v in overrides.items():
        if v is not None:
            p[k] = v
    return stylize(image, p, 0)


# paint_* 风格 key -> PAINT_CFG key
_PAINT_CFG_KEY = {
    "oilbrush": "oil", "impression": "impression", "watercolor": "watercolor",
}


def apply_frame(image, style: str, meta=None, **overrides):
    """视频单帧风格化：返回 (PIL 图片, meta)。

    meta 是帧间传递的稳定性状态（字典），由 video_core 沿光流更新：
      - paint_* 笔触风格：{'field': (tx,ty,mag), 'decision': 落笔掩码}
        —— 笔触几何稳定，颜色逐帧从当前帧采样，画面"活"且不闪、不糊。
      - anime 赛璐璐：{'palette': 色板} —— 复用首帧色板，颜色不跳。
    """
    if style not in PRESETS:
        raise ValueError(f"未知风格: {style}")
    p = dict(PRESETS[style])
    for k, v in overrides.items():
        if v is not None:
            p[k] = v
    meta = dict(meta or {})
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    if p["mode"] == "paint_anime":
        rgb, pal = _mod.paint_anime(bgr, (image.height, image.width),
                                    palette=meta.get("palette"))
        meta["palette"] = pal
    elif style in _PAINT_CFG_KEY:
        cfg = _mod.PAINT_CFG[_PAINT_CFG_KEY[style]]
        # phase = 帧号，驱动笔触"手绘呼吸"：每帧笔毛都轻微游走、浓淡/飞白变化，
        # 但方向场与落笔决策冻结，故不闪。静态图(apply)不传 phase -> 完全稳定。
        phase = meta.get("phase")
        rgb, field, decision = _mod.paint_painterly(
            bgr, cfg, (image.height, image.width),
            field=meta.get("field"), decision=meta.get("decision"),
            return_meta=True, phase=phase,
        )
        meta["field"], meta["decision"] = field, decision
    else:
        return apply(image, style, **overrides), None

    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)), meta
