# Object Detection, Depth, and Velocity Precision

[中文说明](#中文说明) | [English](#english)

An end-to-end computer vision workbench for object detection, instance segmentation, metric depth estimation, camera calibration, video tracking, and velocity estimation.

## English

### Overview

This project combines YOLO-World, SAM2, and Metric3D in a Flask-based browser interface. It supports:

- Open-vocabulary object detection with YOLO-World
- Instance segmentation with SAM2
- Metric monocular depth estimation with Metric3D
- Checkerboard camera calibration and manual intrinsics
- Image, video, and live-camera processing
- Object position calculation in camera XYZ coordinates
- Per-axis and total velocity estimation with downloadable CSV data
- Automatic CUDA detection with CPU fallback

The main application is the unified Vision Workbench. Standalone command-line scripts are also included for segmentation and depth experiments.

### Features

#### Unified browser workbench

- Detect objects and select a target in uploaded images or live camera frames.
- Generate segmentation masks and metric depth maps.
- Estimate the median depth of the selected object.
- Process video from a chosen preview frame.
- Propagate the selected box and mask with optical flow.
- Export four stages: detection, segmentation, depth, and distance.
- Export velocity measurements to `velocity.csv`.

#### Camera calibration

The application accepts:

- Checkerboard calibration photos
- Manual focal length and principal point values
- Lens focal length, sensor dimensions, and image resolution
- A saved intrinsics JSON file

Camera parameters are scaled to the active frame resolution at inference time. A missing or invalid calibration falls back to the Metric3D canonical horizontal focal length of `fx=1000 px`.

### Project structure

```text
vision_workbench/
├── web_app.py             Flask application entry point
├── image_routes.py        Image processing endpoints
├── video_routes.py        Video tracking and export endpoints
├── camera_routes.py       Live-camera endpoints
├── shared.py              Model loading and shared inference helpers
├── config.py              Paths and application limits
├── camera_calibration.py  Camera calibration helpers
├── Metric_test.py         Metric3D command-line processing
├── SAM2_test.py           YOLO-World + SAM2 command-line processing
├── YOLOWorldtest.py       YOLO-World helpers
├── templates/index.html   Browser interface
├── weights/               YOLO-World, SAM2, and Metric3D weights
├── output/                Generated images and video results
└── log/                   Rotating application logs
test/
├── animal_test.jpg
├── frute.webp
├── frute2.jpg
├── table.jpg
└── 12.mp4
```

### Requirements

- Python 3.11 or 3.12
- A local Metric3D repository
- CUDA optional; CPU inference is supported
- `ffmpeg` with the `libvpx` VP8 encoder for WebM video output

Install Python dependencies from the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

On Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

Model weights are stored in `vision_workbench/weights/`. Existing weights are reused; missing YOLO-World and SAM2 weights are downloaded when needed. The Metric3D ViT-Small weight is also downloaded when needed unless a local checkpoint is supplied.

The default local Metric3D path is machine-specific. Supply the correct path with `--metric3d-repo` or the `METRIC3D_REPO` environment variable:

```bash
export METRIC3D_REPO=/absolute/path/to/Metric3D
python -m vision_workbench.web_app --metric3d-repo /absolute/path/to/Metric3D
```

On Windows:

```powershell
$env:METRIC3D_REPO="C:\path\to\Metric3D"
python -m vision_workbench.web_app --metric3d-repo "C:\path\to\Metric3D"
```

### Run the browser workbench

```bash
python -m vision_workbench.web_app
```

Open `http://127.0.0.1:7862`.

For a custom host or port:

```bash
python -m vision_workbench.web_app --host 0.0.0.0 --port 7862
```

Browser camera access requires `localhost` or HTTPS. Upload limits are 25 MB for images and camera calibration requests and 512 MB for videos.

### Command-line tools

Run these scripts from `vision_workbench/`:

#### YOLO-World + SAM2

```bash
cd vision_workbench
python SAM2_test.py --source ../test/animal_test.jpg --classes person --show --save
```

`--device 0` selects a GPU in this script; use `--device cpu` for CPU inference.

#### YOLO-World + SAM2 + Metric3D

```bash
cd vision_workbench
python Metric_test.py --source ../test/animal_test.jpg --classes person --save
```

Useful options include:

```text
--metric3d-repo PATH
--metric-checkpoint PATH
--camera-params PATH
--calibrate-dir calibration_images
--chessboard-cols 9
--chessboard-rows 6
--square-size-mm 25
--lens-focal-mm 4
--sensor-width-mm 6.4
--sensor-height-mm 4.8
--image-width 1920
--image-height 1440
--focal-length 1200
--no-save
```

### Running tests

```bash
python -m unittest vision_workbench.tests.test_workbench
```

### Generated files and logs

- Image results are written to `vision_workbench/output/`.
- Video results include poster images, rendered WebM or MP4 videos, and `velocity.csv`.
- Request and model logs are written to `vision_workbench/log/web_app.log`.
- Logs rotate at 5 MB and retain five backups.
- Source uploads and model-generated output are not recorded in the text log.

### Notes on accuracy

Depth and velocity values are estimates. Accuracy depends on:

- Camera and lens calibration
- Image resolution and capture mode
- Same-camera settings during calibration and inference
- Tracking stability
- Depth quality and valid per-frame depth
- Frame timing and optical-flow propagation

The position calculation uses `fx`, `fy`, `cx`, and `cy`. If no principal point is supplied, the image center is used.

### License

This project is licensed under the [MIT License](LICENSE).

### Sensitive information notice

Do not commit local absolute paths, credentials, API keys, access tokens, private
camera addresses, or personal machine information.

- Set `METRIC3D_REPO` or pass `--metric3d-repo` when configuring a local Metric3D checkout.
- Let VS Code select or activate a project virtual environment instead of committing a machine-specific interpreter path.
- Keep private camera URLs and calibration files outside the repository, or ignore them with `.gitignore`.
- Before publishing changes, run a repository-wide search for `/home/`, `/Users/`, `/media/`, email addresses, passwords, tokens, and private IP ranges.

---

## 中文说明

### 项目简介

本项目是一个基于 Flask 的计算机视觉工作台，整合 YOLO-World、SAM2 与 Metric3D，可用于：

- YOLO-World 开放词汇目标检测
- SAM2 实例分割
- Metric3D 单目度量深度估计
- 相机棋盘格标定及焦距参数设置
- 图片、视频与实时摄像头处理
- 摄像机坐标系中的 XYZ 位置估计
- 三轴及合速度估计，并导出 CSV
- 自动启用 CUDA，不可用时回退到 CPU

主要入口为统一 Vision Workbench，同时保留独立的命令行实验脚本。

### 功能特性

#### 浏览器统一工作台

- 上传图片或使用实时摄像头检测并选择目标。
- 生成实例分割掩膜和度量深度图。
- 计算所选目标的中位深度。
- 从视频预览帧开始进行目标跟踪。
- 使用光流传播目标框与分割掩膜，不重复运行 YOLO-World。
- 导出检测、分割、深度和距离四个阶段的视频或图片结果。
- 将速度测量保存为 `velocity.csv`。

#### 相机标定

支持以下相机参数来源：

- 棋盘格标定图片
- 手动输入 `fx`、`fy`、`cx` 和 `cy`
- 镜头实际焦距、传感器尺寸与图像分辨率
- 已保存的内参 JSON 文件

推理时会将内参缩放到当前帧分辨率。未提供有效标定时，使用 Metric3D 默认水平焦距 `fx=1000 px`。

### 项目结构

```text
vision_workbench/
├── web_app.py             Flask 应用入口
├── image_routes.py        图片处理接口
├── video_routes.py        视频跟踪与导出接口
├── camera_routes.py       实时摄像头接口
├── shared.py              模型加载与推理公共逻辑
├── config.py              路径与请求限制
├── camera_calibration.py  相机标定工具
├── Metric_test.py         Metric3D 命令行工具
├── SAM2_test.py           YOLO-World + SAM2 命令行工具
├── YOLOWorldtest.py       YOLO-World 公共逻辑
├── templates/index.html   浏览器界面
├── weights/               模型权重目录
├── output/                生成的图片与视频结果
└── log/                   应用日志
test/
├── animal_test.jpg
├── frute.webp
├── frute2.jpg
├── table.jpg
└── 12.mp4
```

### 环境要求

- Python 3.11 或 3.12
- 本地 Metric3D 仓库
- 可选 NVIDIA CUDA；CPU 推理可用
- `ffmpeg` 需包含 `libvpx` VP8 编码器，用于生成 WebM 视频

在项目根目录安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

Windows：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

模型权重保存在 `vision_workbench/weights/`。已有权重会直接复用；缺失的 YOLO-World 与 SAM2 权重在首次使用时下载。未指定本地 Metric3D checkpoint 时，ViT-Small 权重也会在首次使用时下载。

默认 Metric3D 仓库路径是本机相关的。可通过参数或环境变量指定：

```bash
export METRIC3D_REPO=/absolute/path/to/Metric3D
python -m vision_workbench.web_app --metric3d-repo /absolute/path/to/Metric3D
```

Windows：

```powershell
$env:METRIC3D_REPO="C:\path\to\Metric3D"
python -m vision_workbench.web_app --metric3d-repo "C:\path\to\Metric3D"
```

### 启动浏览器工作台

```bash
python -m vision_workbench.web_app
```

浏览器访问：`http://127.0.0.1:7862`

自定义监听地址或端口：

```bash
python -m vision_workbench.web_app --host 0.0.0.0 --port 7862
```

浏览器摄像头一般要求访问 `localhost` 或 HTTPS。图片和标定请求限制为 25 MB，视频上传限制为 512 MB。

### 命令行工具

独立脚本需从 `vision_workbench/` 目录运行：

#### YOLO-World + SAM2

```bash
cd vision_workbench
python SAM2_test.py --source ../test/animal_test.jpg --classes person --show --save
```

该脚本可使用 `--device 0` 启用 GPU，或使用 `--device cpu` 强制 CPU。

#### YOLO-World + SAM2 + Metric3D

```bash
cd vision_workbench
python Metric_test.py --source ../test/animal_test.jpg --classes person --save
```

常用参数：

```text
--metric3d-repo PATH
--metric-checkpoint PATH
--camera-params PATH
--calibrate-dir calibration_images
--chessboard-cols 9
--chessboard-rows 6
--square-size-mm 25
--lens-focal-mm 4
--sensor-width-mm 6.4
--sensor-height-mm 4.8
--image-width 1920
--image-height 1440
--focal-length 1200
--no-save
```

### 运行测试

```bash
python -m unittest vision_workbench.tests.test_workbench
```

### 生成文件与日志

- 图片结果保存在 `vision_workbench/output/`。
- 视频结果包含预览图、渲染视频以及 `velocity.csv`。
- 请求和模型日志保存在 `vision_workbench/log/web_app.log`。
- 日志达到 5 MB 时轮转，最多保留五个备份。
- 文本日志不会记录上传源文件内容或模型生成的图片内容。

### 精度说明

深度和速度均为估计值。精度受以下因素影响：

- 相机与镜头标定
- 图像分辨率及拍摄模式
- 标定和推理时使用相同的相机设置
- 跟踪稳定性
- 深度质量及连续帧有效深度
- 帧间隔和光流传播

位置计算使用 `fx`、`fy`、`cx`、`cy`。未提供主点时，默认使用图像中心。

### 许可证

本项目采用 [MIT License](LICENSE)。

### 敏感信息提示

请勿将本机绝对路径、密码、API Key、访问令牌、私有摄像头地址或个人设备信息提交到仓库。

- 使用 `METRIC3D_REPO` 环境变量或 `--metric3d-repo` 参数指定本地 Metric3D 仓库。
- 在 VS Code 中选择或激活项目虚拟环境，不要提交机器专用解释器路径。
- 将私有摄像头地址和标定文件放在仓库外，或在 `.gitignore` 中忽略。
- 发布修改前，请在仓库中搜索 `/home/`、`/Users/`、`/media/`、邮箱、密码、令牌及内网 IP 地址。
