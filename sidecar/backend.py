"""Violet Studio Python sidecar 入口（FastAPI）—— 图片风格修改器。

定位：输入照片 → 输出绘画风格版本（工笔白描 / 赛璐璐 / 油画笔触 / 水墨等）。
不提供文本生图与模型训练。Electron 主进程通过 localhost:PORT 与其通信。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 支持 PyInstaller one-folder：把 sidecar 根目录加入 sys.path
BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
sys.path.insert(0, str(BASE))

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
import uvicorn  # noqa: E402

from app import pipelines, renderer, style_core  # noqa: E402
from app.hardware import detect  # noqa: E402

app = FastAPI(title="Violet Studio Sidecar", version="0.2.0")


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "0.2.0", "mode": "image-styler"}


@app.get("/api/capabilities")
def capabilities():
    """硬件信息（用于界面展示；风格化为纯 CPU 图像处理，无需推理后端）。"""
    h = detect()
    d = h.as_dict()
    d["mode"] = "image-styler"
    return d


@app.get("/api/styles")
def styles():
    """可用风格列表。"""
    return {"styles": style_core.list_styles()}


@app.post("/api/stylize")
def stylize(body: dict):
    """提交风格化任务：{image: data-uri, style: key, ...可选参数}"""
    if not body.get("image"):
        return JSONResponse({"detail": "缺少 image（data URI 或 base64）"}, status_code=400)
    if body.get("style", "oilbrush") not in style_core.PRESETS:
        return JSONResponse({"detail": f"未知风格: {body.get('style')}"}, status_code=400)
    tid = pipelines.run_async(pipelines.stylize_task, body)
    return {"task_id": tid}


@app.post("/api/stylize-video")
def stylize_video(body: dict):
    """提交视频风格化任务：{video: data-uri, style: key, max_size?, max_frames?, fps?}"""
    if not body.get("video"):
        return JSONResponse({"detail": "缺少 video（data URI 或 base64）"}, status_code=400)
    if body.get("style", "oilbrush") not in style_core.PRESETS:
        return JSONResponse({"detail": f"未知风格: {body.get('style')}"}, status_code=400)
    tid = pipelines.run_async(pipelines.video_task, body)
    return {"task_id": tid}


@app.get("/api/task/{tid}")
def task(tid: str):
    with pipelines._lock:
        return JSONResponse(pipelines.TASKS.get(tid, {"state": "not_found"}))


@app.post("/api/task/{tid}/cancel")
def cancel(tid: str):
    pipelines._set(tid, state="cancelled", stage="已取消")
    return {"ok": True}


@app.post("/api/render")
def render(body: dict):
    """矢量场景渲染（LVDG 可编辑图层）。"""
    scene = body.get("scene", {})
    if isinstance(scene, str):
        try:
            scene = json.loads(Path(scene).read_text(encoding="utf-8"))
        except Exception:
            return JSONResponse({"detail": "无法读取场景文件"}, status_code=400)
    img = renderer.render(scene, body.get("lighting", {}))
    return {"image": renderer.to_data_uri(img)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
