import base64
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torchvision


WORKBENCH_DIR = Path(__file__).resolve().parent
PROJECT_DIR = WORKBENCH_DIR.parent
WEIGHT_DIR = WORKBENCH_DIR / "weights"
YOLO_WEIGHT_PATH = WEIGHT_DIR / "yolov8s-worldv2.pt"
SAM_WEIGHT_PATH = WEIGHT_DIR / "sam2.1_b.pt"
METRIC_WEIGHT_PATH = WEIGHT_DIR / "metric_depth_vit_small_800k.pth"
MODEL_WEIGHT_URLS = {
    "yolov8s-worldv2.pt": (
        "https://github.com/ultralytics/assets/releases/download/"
        "v8.3.0/yolov8s-worldv2.pt"
    ),
    "sam2.1_b.pt": (
        "https://github.com/ultralytics/assets/releases/download/"
        "v8.3.0/sam2.1_b.pt"
    ),
}
METRIC_WEIGHT_URLS = {
    "metric3d_vit_small": (
        "metric_depth_vit_small_800k.pth",
        "https://huggingface.co/JUGGHM/Metric3D/resolve/main/"
        "metric_depth_vit_small_800k.pth",
    ),
    "metric3d_vit_large": (
        "metric_depth_vit_large_800k.pth",
        "https://huggingface.co/JUGGHM/Metric3D/resolve/main/"
        "metric_depth_vit_large_800k.pth",
    ),
    "metric3d_vit_giant2": (
        "metric_depth_vit_giant2_800k.pth",
        "https://huggingface.co/JUGGHM/Metric3D/resolve/main/"
        "metric_depth_vit_giant2_800k.pth",
    ),
}
OUTPUT_DIR = WORKBENCH_DIR / "output"
LOG_DIR = WORKBENCH_DIR / "log"
MAX_VIDEO_BYTES = 512 * 1024 * 1024
MAX_IMAGE_REQUEST_BYTES = 25 * 1024 * 1024
VIDEO_SESSION_TTL_SECONDS = 60 * 60
ALLOWED_VIDEO_EXTENSIONS = {
    ".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm", ".wmv"
}
STAGES = ("detection", "segmentation", "depth", "distance")
STAGE_LABELS = {
    "detection": "目标检测",
    "segmentation": "实例分割",
    "depth": "深度估计",
    "distance": "距离估计",
}

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import vision_workbench.Metric_test as pipeline
import camera_calibration as calibration


logger = logging.getLogger("vision.unified.models")


def detect_inference_device():
    if not pipeline.torch.cuda.is_available():
        return "cpu"

    try:
        boxes = pipeline.torch.tensor(
            [[0.0, 0.0, 1.0, 1.0]],
            device="cuda:0",
        )
        scores = pipeline.torch.tensor([1.0], device="cuda:0")
        torchvision.ops.nms(boxes, scores, 0.5)
        pipeline.torch.cuda.synchronize()
    except (NotImplementedError, RuntimeError) as error:
        logger.warning(
            "CUDA is available but torchvision CUDA NMS failed (%s; "
            "torch=%s, torchvision=%s); "
            "falling back to CPU.",
            type(error).__name__,
            pipeline.torch.__version__,
            torchvision.__version__,
        )
        return "cpu"
    return "cuda:0"


INFERENCE_DEVICE = detect_inference_device()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

inference_lock = threading.Lock()
yolo_model = None
sam_model = None
metric_model = None
settings = {
    "model": YOLO_WEIGHT_PATH,
    "sam_model": SAM_WEIGHT_PATH,
    "metric3d_repo": Path(pipeline.DEFAULT_METRIC3D_REPO),
    "metric_model": "metric3d_vit_small",
    "metric_checkpoint": None,
}


def update_settings(values):
    settings.update(values)


def _resolve_project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path


def ensure_weight_file(path, url, fallback_path=None):
    path = Path(path).expanduser().resolve()
    if path.is_file() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    fallback_path = (
        Path(fallback_path).expanduser()
        if fallback_path is not None
        else None
    )
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".part",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            if (
                fallback_path is not None
                and fallback_path.is_file()
                and fallback_path.stat().st_size > 0
            ):
                logger.info(
                    "copying existing model weight source=%s destination=%s",
                    fallback_path,
                    path,
                )
                shutil.copyfile(fallback_path, temporary_path)
            else:
                logger.info("downloading model weight url=%s destination=%s", url, path)
                with urllib.request.urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, temporary_file)

        if temporary_path.stat().st_size == 0:
            raise OSError(f"下载的模型权重文件为空：{url}")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def metric_weight_path(model_name):
    try:
        filename, url = METRIC_WEIGHT_URLS[model_name]
    except KeyError as error:
        raise ValueError(f"不支持自动下载的 Metric3D 模型：{model_name}") from error
    path = (
        METRIC_WEIGHT_PATH
        if model_name == "metric3d_vit_small"
        else WEIGHT_DIR / filename
    )
    return path, url


def _load_metric_model():
    model_name = settings["metric_model"]
    checkpoint_path = settings["metric_checkpoint"]
    if checkpoint_path is None:
        checkpoint_path, checkpoint_url = metric_weight_path(model_name)
        checkpoint_path = ensure_weight_file(checkpoint_path, checkpoint_url)
    else:
        checkpoint_path = _resolve_project_path(checkpoint_path)
    return pipeline.load_metric_model(
        settings["metric3d_repo"],
        model_name,
        checkpoint_path,
        device=INFERENCE_DEVICE,
    )


def load_yolo_and_sam():
    global yolo_model, sam_model
    with inference_lock:
        if yolo_model is None:
            model_path = _resolve_project_path(settings["model"])
            model_url = MODEL_WEIGHT_URLS.get(model_path.name)
            if model_url is not None:
                model_path = ensure_weight_file(
                    model_path, model_url, PROJECT_DIR / model_path.name
                )
            yolo = pipeline.YOLO(str(model_path))
            pipeline.SAM2.set_model_device(
                yolo, INFERENCE_DEVICE, "YOLO-World"
            )
            yolo_model = yolo
        if sam_model is None:
            sam_path = _resolve_project_path(settings["sam_model"])
            sam_url = MODEL_WEIGHT_URLS.get(sam_path.name)
            if sam_url is not None:
                sam_path = ensure_weight_file(
                    sam_path, sam_url, PROJECT_DIR / sam_path.name
                )
            sam = pipeline.SAM(str(sam_path))
            pipeline.SAM2.set_model_device(sam, INFERENCE_DEVICE, "SAM2")
            sam_model = sam
    return yolo_model, sam_model


def load_processing_models():
    global sam_model, metric_model
    with inference_lock:
        if sam_model is None:
            sam_path = _resolve_project_path(settings["sam_model"])
            sam_url = MODEL_WEIGHT_URLS.get(sam_path.name)
            if sam_url is not None:
                sam_path = ensure_weight_file(
                    sam_path, sam_url, PROJECT_DIR / sam_path.name
                )
            sam = pipeline.SAM(str(sam_path))
            pipeline.SAM2.set_model_device(sam, INFERENCE_DEVICE, "SAM2")
            sam_model = sam
        if metric_model is None:
            metric_model = _load_metric_model()
    return sam_model, metric_model


def load_metric_model():
    global metric_model
    with inference_lock:
        if metric_model is None:
            metric_model = _load_metric_model()
    return metric_model


def encode_image(image, extension=".jpg", quality=None):
    parameters = (
        [cv2.IMWRITE_JPEG_QUALITY, quality]
        if quality is not None and extension in {".jpg", ".jpeg"}
        else []
    )
    success, encoded = cv2.imencode(extension, image, parameters)
    if not success:
        raise RuntimeError("无法编码处理结果图像。")
    mime_type = "image/png" if extension == ".png" else "image/jpeg"
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:{mime_type};base64,{payload}"


def parse_camera_params(data):
    if not isinstance(data, dict):
        raise ValueError("相机参数格式无效。")
    try:
        fx = float(data["fx"])
        fy = float(data.get("fy", fx))
        cx = float(data["cx"]) if data.get("cx") is not None else None
        cy = float(data["cy"]) if data.get("cy") is not None else None
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("相机内参缺少有效的 fx、fy 或图像分辨率。") from error
    dimensions = []
    for key in ("image_width", "image_height"):
        value = data.get(key)
        if value is None:
            dimensions.append(None)
            continue
        try:
            dimension = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key} 必须是正整数。") from error
        if not math.isfinite(dimension) or not dimension.is_integer() or dimension <= 0:
            raise ValueError(f"{key} 必须是正整数。")
        dimensions.append(int(dimension))
    width, height = dimensions
    params = calibration.create_intrinsics(fx, fy, cx, cy, width, height)
    params["method"] = str(data.get("method", "manual_intrinsics"))
    return params


def parse_video_intrinsics(data, width, height):
    if not data:
        return (
            1000.0,
            1000.0,
            width / 2,
            height / 2,
            "metric3d_canonical_default",
        )
    try:
        params = json.loads(data)
        fx = float(params["fx"])
        fy_value = params.get("fy")
        fy = float(fx if fy_value is None else fy_value)
        calibration_width = params.get("image_width")
        calibration_height = params.get("image_height")
        scale_x = 1.0
        scale_y = 1.0
        if calibration_width is not None:
            calibration_width = float(calibration_width)
            if not math.isfinite(calibration_width) or calibration_width <= 0:
                raise ValueError("标定图像宽度必须是大于 0 的有限数值。")
            scale_x = width / calibration_width
            scale_y = scale_x
        if calibration_height is not None:
            calibration_height = float(calibration_height)
            if not math.isfinite(calibration_height) or calibration_height <= 0:
                raise ValueError("标定图像高度必须是大于 0 的有限数值。")
            scale_y = height / calibration_height
        fx *= scale_x
        fy *= scale_y
        cx = (
            width / 2
            if params.get("cx") is None
            else float(params["cx"]) * scale_x
        )
        cy = (
            height / 2
            if params.get("cy") is None
            else float(params["cy"]) * scale_y
        )
        if (
            not all(math.isfinite(value) for value in (fx, fy, cx, cy))
            or fx <= 0
            or fy <= 0
        ):
            raise ValueError("相机内参必须是有限数值且焦距大于 0。")
        return fx, fy, cx, cy, str(params.get("method", "manual_intrinsics"))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("相机内参格式无效或焦距无效。") from error


def parse_video_fx(data, width, height):
    fx, _, _, _, method = parse_video_intrinsics(data, width, height)
    return fx, method


def depth_frame(metric, image, mask, box, class_name, confidence, fx):
    depth = pipeline.predict_metric_depth(metric, image, fx)
    valid = mask & np.isfinite(depth) & (depth > 0) & (
        depth <= pipeline.METRIC_MAX_DEPTH_METERS
    )
    values = depth[valid]
    median = float(np.median(values)) if values.size else None
    valid_scene = np.isfinite(depth) & (depth > 0) & (
        depth <= pipeline.METRIC_MAX_DEPTH_METERS
    )
    display_max = (
        max(3.0, float(np.percentile(depth[valid_scene], 95)))
        if np.any(valid_scene)
        else 30.0
    )
    depth_visual, _ = pipeline.make_depth_visualization(depth, display_max)
    distance_label = (
        f"{class_name} | Distance: {median:.2f} m"
        if median is not None
        else f"{class_name} | Distance unavailable"
    )
    distance_visual = detection_overlay(image, box, distance_label)
    return depth_visual, distance_visual, median


def detection_overlay(image, box, label, confidence=None):
    rendered = image.copy()
    x1, y1, x2, y2 = [int(value) for value in box]
    color = (72, 91, 246)
    cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {confidence:.2f}" if confidence is not None else label
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, 0.65, 2)
    label_y = max(y1, text_height + 8)
    cv2.rectangle(
        rendered,
        (x1, label_y - text_height - 8),
        (min(rendered.shape[1] - 1, x1 + text_width + 10), label_y + baseline + 3),
        color,
        -1,
    )
    cv2.putText(
        rendered,
        text,
        (x1 + 5, label_y),
        font,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return rendered


def segmentation_overlay(image, mask):
    rendered = image.copy()
    tint = np.array((78, 223, 142), dtype=np.uint8)
    rendered[mask] = (
        rendered[mask].astype(np.float32) * 0.48
        + tint.astype(np.float32) * 0.52
    ).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(rendered, contours, -1, (78, 223, 142), 2)
    return rendered
