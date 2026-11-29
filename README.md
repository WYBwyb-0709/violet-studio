# Violet Studio · 图片 / 视频风格修改器

把一个画面，改成另一种画风。**输入图片或视频，输出同一画面的绘画版本**——不做文生图，不训练模型，纯本地 CPU 处理，图片几秒出图、视频逐帧绘制。

> 仓库：https://github.com/WYBwyb-0709/violet-studio

## 这是什么

一个"画风转换器"：给你一张照片，选一种画风，得到一张**像画**的图（构图和内容不变，只换画风）。
核心是**先认出东西，再画笔触**：先用 mean-shift 概括出可辨识的结构底图（物体轮廓/明暗先保住），再让笔触**贴着结构走、不跨越物体边界**——强边缘不落笔、遇边界即停、颜色取局部而非横跨物体取样，于是画出来的还是那个东西，只是变成了画。天空/空气这类均匀区靠局部纹理量 `tex` 识别并自动压淡笔触（空气留白、主体有质感）。每一笔不是实心色块，而是**一束笔毛**——毛有长有短、末端会翘出笔锋、沾的颜料深浅不一、墨快用完时留下渐淡的飞白，最后压出颜料厚涂和画布纹理。不是给照片套滤镜，也不是一层毛玻璃。全部本地 CPU 处理，无 GPU、无模型。

### 支持的画风

| 画风 key | 说明 | 效果 |
|---|---|---|
| `oilbrush` | 油画笔触（推荐） | 一束束笔毛逐层绘制（翘出的毛 / 深浅不一 / 墨尽飞白）+ 颜料厚涂 + 画布肌理，最像手绘油画 |
| `impression` | 印象派 | 更细碎的笔触、更亮更艳的并列色，像户外写生 |
| `watercolor` | 水彩 | 淡彩湿画、柔和渗化、亮部留纸白 |
| `ink` | 写意水墨（黑白） | 概括墨块 + 墨分五色 + 远淡近浓 + 留白 |
| `ink-color` | 写意水墨（彩墨） | 淡彩概括 + 墨骨 + 留白 |
| `anime` | 二次元（赛璐璐） | 有限色板平涂 + 硬边明暗分层 + 同色分界 + 明快通透配色，动画背景质感（视频帧间复用色板，不闪烁） |
| `ukiyo-e` / `minimal` / `pencil` | 浮世绘 / 极简 / 素描 | — |

## 用法

### 命令行（最简单）

```bash
# 列出全部画风
python tools/stylize.py --image photo.jpg --list

# 套用画风（自动产出 photo_oilbrush.png 和对比图）
python tools/stylize.py --image photo.jpg --style oilbrush --out out/oil
python tools/stylize.py --image photo.jpg --style impression --out out/impression

# 水墨黑白 / 彩墨
python tools/stylize.py --image photo.jpg --style ink --out out/ink_mono
python tools/stylize.py --image photo.jpg --style ink-color --out out/ink_color

# 微调参数（水墨：墨阶数 / 过渡软硬 / 留白阈值 / 渗墨 / 墨色浓淡）
python tools/stylize.py --image photo.jpg --style ink \
    --ink-levels 4 --ink-soft 0.2 --ink-white 0.92 --out out/ink_custom
```

### 桌面端

Electron 界面：上传**图片或视频** → 选画风 → 开始转化 → 左右对比（视频可直接播放）→ 下载。界面通过本地 HTTP 调用 Python sidecar。

### 视频处理

在界面直接选择视频（MP4 / MOV / WebM）即可，后端处理链路：

```
ffmpeg 抽帧 → 逐帧用同一风格引擎绘制 → ffmpeg 合成 MP4（保留原声）
```

- 逐帧复用 `tools/stylize.py` 的同一算法，**风格与图片完全一致**。
- **运动补偿 + 每帧手绘呼吸**（关键，见 `docs/LVDG-SD15-融合方案.md` §14.5~14.9）：
  逐帧独立绘制会让笔触每帧重画、画面"沙沙"闪；用光流 warp 画好的笔触图又等于加一层模糊。
  正解分两层：① **骨架**（笔触方向场 + 落笔决策）在锚帧算一次，中间帧用光流把几何
  warp 到当前帧 → 笔触随水流动/镜头平移而移动、跟手不钉死；warp 的是低频几何、每帧仍用
  锐利笔刷重画 → 不糊。② **呼吸**（每根笔毛的摆动/伸缩/浓淡/飞白滑动）以帧号为相位做
  低频正弦扰动 → 像画师逐帧重绘，连续、每毛异相，所以不闪。颜色每帧取当前画面（画面是活的）。
  `reset_every`（默认 15）控制多久重锚一次几何以控制光流漂移、跟上镜头切换。
- 二次元赛璐璐复用首帧色板，颜色不跳。
- 处理时长边默认 720px（成片仍输出原分辨率）；可调 `max_size` / `fps` / `max_frames`。
- 全程 CPU，速度取决于帧数与分辨率（30 帧 720p 约 2 分钟）。

API：`POST /api/stylize-video {video, style, max_size?, fps?, max_frames?, stabilize?, reset_every?}`，进度与结果走同一个 `/api/task/{id}`。

## 架构

```
Electron 壳（HTML/CSS/JS，三套紫系主题）
   │  contextBridge 白名单 IPC
Main 进程（窗口 / sidecar 生命周期）
   │  localhost HTTP
Python sidecar（FastAPI）
   ├─ /api/styles         画风列表
   ├─ /api/stylize        提交图片风格化任务（data URI 进 → data URI 出）
   ├─ /api/stylize-video  提交视频风格化任务
   ├─ /api/task/{id}      统一进度 / 结果查询（图片或视频）
   ├─ /api/render         LVDG 矢量场景渲染（可编辑图层）
   ├─ app/style_core.py   加载 tools/stylize.py（唯一算法实现，CLI 与桌面端同源）
   └─ app/video_core.py   ffmpeg 抽帧 / 合成 + 逐帧绘制调度
```

## 目录

```
tools/
  stylize.py            画风引擎（唯一实现，含 9 种预设）
  lvdg_decompose*.py    LVDG 矢量分层分解（照片 → 可编辑 SVG 图层）
  lvdg_edit_demo.py     图层编辑演示
sidecar/
  backend.py            FastAPI 入口（/api/styles /api/stylize /api/stylize-video /api/render）
  app/style_core.py     加载 tools/stylize.py 并暴露给 API（含视频单帧接口）
  app/video_core.py     视频：ffmpeg 抽帧 → 逐帧风格化 → 合成
  app/renderer.py       LVDG 场景渲染（重打光/视差）
docs/
  LVDG-SD15-融合方案.md  完整技术演进记录（含每轮风格迭代的踩坑与结论）
```

## 依赖

- Python 3.11+，`opencv-python`、`numpy`、`scipy`、`scikit-image`、`Pillow`
- 视频处理需 `ffmpeg` / `ffprobe`（已加入 PATH 即可）
- 桌面端：Node 18+ / pnpm，Electron

## 已移除的能力

本项目早前版本包含文生图、SD1.5 LoRA 训练、模型融合等模块，现已全部移除——定位收窄为**纯粹的图片 / 视频风格修改器**，不再下载或运行任何生成式模型。历史设计记录保留在 `docs/LVDG-SD15-融合方案.md`。

## 许可

MIT
