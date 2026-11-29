"""任务管线：图片风格化（照片 → 画）。

本产品是「图片风格修改器」：输入一张照片，输出同一画面的绘画风格版本。
不涉及任何文本生图 / 模型训练。任务在后台线程执行，主线程轮询 /api/task/{id}。
"""
from __future__ import annotations

import base64
import io
import threading
import time
import uuid
from typing import Any

from PIL import Image

from . import style_core

TASKS: dict[str, dict] = {}
_lock = threading.RLock()  # RLock：_set 内部会重入 _task


def _task(tid: str) -> dict:
    with _lock:
        return TASKS.setdefault(tid, {"state": "running", "progress": 0, "stage": "排队"})


def _set(tid: str, **kw):
    with _lock:
        _task(tid).update(kw)


def is_cancelled(tid: str) -> bool:
    with _lock:
        return _task(tid).get("state") == "cancelled"


def run_async(fn, *args):
    tid = uuid.uuid4().hex[:12]
    _task(tid)

    def wrapper():
        try:
            fn(tid, *args)
        except Exception as e:  # noqa: BLE001
            _set(tid, state="error", error=str(e))
    threading.Thread(target=wrapper, daemon=True).start()
    return tid


def decode_image(data_uri: str) -> Image.Image:
    """支持 data:image/...;base64,xxx 或裸 base64。"""
    if data_uri.startswith("data:") and "," in data_uri:
        data_uri = data_uri.split(",", 1)[1]
    raw = base64.b64decode(data_uri)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def encode_image(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/png;base64," + b64


def stylize_task(tid: str, payload: dict[str, Any]):
    style = payload.get("style", "oilbrush")
    _set(tid, stage="解码图片", progress=8, style=style)
    t0 = time.time()
    img = decode_image(payload["image"])
    _set(tid, stage=f"风格化：{style}", progress=35)

    overrides = {k: payload[k] for k in (
        "ink_levels", "ink_soft", "ink_white", "ink_bleed", "ink_gamma",
        "contrast", "saturate", "paper", "bleed",
    ) if k in payload}
    out = style_core.apply(img, style, **overrides)

    _set(tid, stage="编码输出", progress=90)
    _set(tid, state="done", progress=100, stage="完成",
         image=encode_image(out), size=[out.width, out.height],
         elapsed=round(time.time() - t0, 2))


def video_task(tid: str, payload: dict[str, Any]):
    """视频风格化任务：抽帧 → 逐帧绘制 → 合成。进度由 video_core 写回。"""
    from . import video_core

    style = payload.get("style", "oilbrush")
    _set(tid, stage="读取视频", progress=5, style=style, kind="video")
    result = video_core.stylize_video(tid, payload)
    if is_cancelled(tid):
        return
    _set(tid, state="done", progress=100, stage="完成",
         video=result["video"], meta=result["meta"],
         elapsed=result["meta"].get("elapsed", 0))
