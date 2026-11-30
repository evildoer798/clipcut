# AI 图影混剪智能 Agent (MVP Demo)

结合 **AutoClip**（多模态素材感知与高光提取）与 **OpenFilm**（声明式时间线编排 + `Look` 抽帧视觉质检闭环）核心思想实现的轻量端到端 MVP：
**输入一个混放照片和视频的文件夹，AI 自动筛除废片/连拍重复，挑出精彩照片与精彩视频片段，按音乐节拍卡点合成成片。**

## 模块结构

- `config.py`：读取 `.env`（支持 OpenAI 兼容网关 / Gemini API），自动发现系统 `ffmpeg` / `ffprobe`，提供多模态结构化 JSON 调用与模型自动降级。
- `schemas.py`：全链路 Pydantic 数据契约（`AssetCandidate` → `CuratedPhoto` / `CuratedVideoClip` → `EditPlan` → `VerificationReport`）。
- `modules/prefilter.py`：本地初筛漏斗（EXIF 自动正立旋转、拉普拉斯清晰度过滤、pHash 感知哈希连拍去重、`PySceneDetect` 视频物理分镜与胶片条抽帧）。
- `modules/curator.py`：Gemini 多模态选片官（美学打分、识别人物/主体中心坐标 `[cx, cy]`、精准框定视频高光秒数 `[start_sec, end_sec]` 与原声保留判断）。
- `modules/director.py`：AI 剪辑导演与音乐卡点引擎（`librosa` 提取 BGM 鼓点 / 未提供 BGM 时自动合成 112 BPM 温暖和弦节拍配乐，将镜头切换自动吸附到鼓点）。
- `modules/photo_processor.py`：精选照片增强导出与自适应画幅卡片合成（同色系高斯模糊毛玻璃背景 + 圆角拍立得边框，避免横竖混排黑边）。
- `modules/video_renderer.py`：FFmpeg 超采样丝滑推拉运镜（Ken Burns `zoompan`）+ `xfade` 转场 + 原声/BGM 智能闪避混音 + **OpenFilm 风格 `Look` 九宫格抽帧自检**。

## 快速运行

### 方式一：启动现代 Web 工作台界面（推荐）
```powershell
.\.venv\Scripts\python.exe -m uvicorn web_app:app --host 127.0.0.1 --port 8765
```
随后在浏览器打开 `http://127.0.0.1:8765`，拖拽多张照片和视频即可可视化查看实时剪辑进度、在线预览混剪成片、放大检视精选照片与九宫格质检图，并一键打包下载 `.zip`。

### 方式二：命令行批处理运行
```powershell
# 1. 使用自己的照片+视频文件夹一键出片（自动配乐，默认 9:16 竖屏）
.\.venv\Scripts\python.exe main.py --input "你的素材文件夹路径" --output .\output --prompt "周末旅行高光回忆"

# 2. 指定自定义背景音乐与 16:9 横屏画幅
.\.venv\Scripts\python.exe main.py --input "你的素材文件夹路径" --bgm "music.mp3" --ratio 16:9 --output .\output

# 3. 生成测试样例并跑通端到端演示
.\.venv\Scripts\python.exe generate_demo_samples.py
.\.venv\Scripts\python.exe main.py --input .\demo_input --output .\demo_output --prompt "户外山海露营与烟花之夜"
```

## 输出产物 (`output/`)

- `photos/`：筛除模糊与连拍重复后的高清美化精选图，以及 `photos/cards/` 画幅适配分享卡片。
- `clips/`：从长视频中单独截取出的高光短视频片段（`.mp4`）。
- `final_video.mp4`：照片推拉动效 + 高光视频穿插 + 音乐鼓点卡点混剪成片。
- `look_contact_sheet.jpg`：成片 3×3 九宫格抽帧质检预览图。
- `edit_plan.json`：完整的 AI 选片评分、理由、时间线切点与质检报告。
