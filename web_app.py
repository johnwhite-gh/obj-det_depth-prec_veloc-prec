import argparse
import base64
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

import Metric_test as pipeline
import camera_calibration as calibration
from logging_config import configure_file_logger


PROJECT_DIR = Path(__file__).resolve().parent
logger = configure_file_logger("vision.web", "web_app.log")
app = Flask(__name__, template_folder=str(PROJECT_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

inference_lock = threading.Lock()
yolo_model = None
sam_model = None
metric_model = None
settings = {}


@app.before_request
def start_request_timer():
    g.request_started_at = time.perf_counter()


@app.after_request
def log_request(response):
    elapsed_ms = (time.perf_counter() - g.request_started_at) * 1000
    logger.info(
        "request method=%s endpoint=%s status=%s duration_ms=%.1f",
        request.method,
        request.endpoint or "unknown",
        response.status_code,
        elapsed_ms,
    )
    return response


class InvalidUploadedImage(ValueError):
    pass


def decode_uploaded_image():
    uploaded = request.files.get("image")
    if uploaded is None:
        raise InvalidUploadedImage("没有收到可读取的图像，请重新选择图片或视频。")

    image_bytes = uploaded.read()
    if not image_bytes:
        raise InvalidUploadedImage("所选文件为空，请重新选择有效文件。")
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidUploadedImage(
            "无法识别或读取此文件，请重新选择有效的图片或视频。"
        )
    return image


def load_yolo_and_sam():
    global yolo_model, sam_model
    if yolo_model is None:
        yolo_path = Path(settings["model"])
        if not yolo_path.is_absolute():
            yolo_path = PROJECT_DIR / yolo_path
        logger.info("loading model=YOLO-World")
        yolo_model = pipeline.YOLO(str(yolo_path))
        pipeline.SAM2.set_model_device(yolo_model, "cpu", "YOLO-World")
        logger.info("loaded model=YOLO-World device=cpu")

    if sam_model is None:
        sam_path = Path(settings["sam_model"])
        if not sam_path.is_absolute():
            sam_path = PROJECT_DIR / sam_path
        logger.info("loading model=SAM2")
        sam_model = pipeline.SAM(str(sam_path))
        pipeline.SAM2.set_model_device(sam_model, "cpu", "SAM2")
        logger.info("loaded model=SAM2 device=cpu")


def load_metric_model():
    global metric_model
    if metric_model is None:
        logger.info("loading model=Metric3D name=%s", settings["metric_model"])
        metric_model = pipeline.load_metric_model(
            settings["metric3d_repo"],
            settings["metric_model"],
            settings["metric_checkpoint"],
        )
        logger.info("loaded model=Metric3D")


def encode_image(image, extension=".jpg"):
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise RuntimeError("无法编码处理结果图像。")
    mime_type = "image/png" if extension == ".png" else "image/jpeg"
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:{mime_type};base64,{payload}"


def prompt_terms(raw_prompt):
    prompt = (raw_prompt or "").strip()
    if not prompt:
        raise ValueError("请输入要检测的目标提示词。")
    if len(prompt) > 300:
        raise ValueError("提示词请控制在 300 个字符以内。")
    terms = [term.strip() for term in prompt.split(",") if term.strip()]
    if not terms:
        raise ValueError("请输入有效的目标提示词。")
    return terms


def parse_optional_float(name, label):
    value = request.form.get(name, "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{label}必须是数字。") from error


def parse_optional_int(name, label):
    value = request.form.get(name, "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{label}必须是整数。") from error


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
        if not np.isfinite(dimension) or not dimension.is_integer():
            raise ValueError(f"{key} 必须是正整数。")
        dimensions.append(int(dimension))
    width, height = dimensions
    params = calibration.create_intrinsics(fx, fy, cx, cy, width, height)
    params["method"] = str(data.get("method", "manual_intrinsics"))
    return params


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/camera/manual")
def set_manual_camera_params():
    try:
        fx = parse_optional_float("fx", "fx")
        fy = parse_optional_float("fy", "fy")
        if fx is None:
            raise ValueError("请填写水平像素焦距 fx。")
        if fy is None:
            fy = fx

        cx = parse_optional_float("cx", "cx")
        cy = parse_optional_float("cy", "cy")
        width = parse_optional_int("image_width", "图像宽度")
        height = parse_optional_int("image_height", "图像高度")
        params = calibration.create_intrinsics(
            fx,
            fy,
            cx,
            cy,
            width,
            height,
            method="manual_intrinsics",
        )
    except ValueError as error:
        logger.warning("manual camera parameters rejected: %s", error)
        return jsonify(error=str(error)), 400

    logger.info(
        "manual camera parameters accepted fx=%.2f fy=%.2f",
        params["fx"],
        params["fy"],
    )
    return jsonify(camera_params=params)


@app.post("/api/camera/calibrate")
def calibrate_camera():
    uploads = request.files.getlist("calibration_images")
    if len(uploads) < 3:
        logger.warning("checkerboard calibration rejected: images=%d (minimum 3)", len(uploads))
        return jsonify(error="棋盘格标定至少需要上传 3 张不同角度的照片。"), 400
    if len(uploads) > 30:
        logger.warning("checkerboard calibration rejected: images=%d (maximum 30)", len(uploads))
        return jsonify(error="一次最多上传 30 张棋盘格照片。"), 400

    try:
        started_at = time.perf_counter()
        columns = parse_optional_int("chessboard_columns", "棋盘格内角点列数")
        rows = parse_optional_int("chessboard_rows", "棋盘格内角点行数")
        square_size_mm = parse_optional_float("square_size_mm", "方格边长")
        if columns is None or rows is None or square_size_mm is None:
            raise ValueError("请填写棋盘格内角点列数、行数和方格边长。")
        if columns < 2 or rows < 2:
            raise ValueError("棋盘格内角点列数和行数都必须至少为 2。")
        if square_size_mm <= 0 or not np.isfinite(square_size_mm):
            raise ValueError("棋盘格方格边长必须是大于 0 的毫米数值。")

        with tempfile.TemporaryDirectory(prefix="camera-calibration-") as temp_dir:
            image_dir = Path(temp_dir)
            for index, upload in enumerate(uploads):
                suffix = Path(upload.filename or "").suffix.lower()
                if suffix not in calibration.IMAGE_EXTENSIONS:
                    raise ValueError(
                        f"不支持的棋盘格图片格式：{suffix or '无扩展名'}。"
                    )
                image_bytes = upload.read()
                if not image_bytes:
                    raise ValueError(f"第 {index + 1} 张棋盘格图片为空。")
                (image_dir / f"calibration_{index:03d}{suffix}").write_bytes(
                    image_bytes
                )

            params, rejected = calibration.calibrate_checkerboard(
                image_dir,
                columns,
                rows,
                square_size_mm,
            )
    except (ValueError, RuntimeError, OSError) as error:
        logger.warning("checkerboard calibration failed: %s", error)
        return jsonify(error=str(error)), 400

    logger.info(
        "checkerboard calibration completed images=%d rejected=%d fx=%.2f fy=%.2f "
        "reprojection_error_px=%.4f duration_ms=%.1f",
        params["calibration_images"],
        len(rejected),
        params["fx"],
        params["fy"],
        params["reprojection_error"],
        (time.perf_counter() - started_at) * 1000,
    )
    return jsonify(
        camera_params=params,
        rejected=[{"filename": name, "reason": reason} for name, reason in rejected],
    )


@app.post("/api/detect")
def detect():
    try:
        image = decode_uploaded_image()
        terms = prompt_terms(request.form.get("prompt"))
    except InvalidUploadedImage as error:
        logger.warning("detection upload rejected: %s", error)
        return jsonify(error=str(error), code="invalid_file"), 400
    except ValueError as error:
        logger.warning("detection request rejected: %s", error)
        return jsonify(error=str(error)), 400

    started_at = time.perf_counter()
    with inference_lock:
        load_yolo_and_sam()
        yolo_model.set_classes(terms)
        results = yolo_model.predict(
            source=image,
            conf=0.25,
            iou=0.7,
            imgsz=640,
            device="cpu",
            verbose=False,
        )

        detection = results[0]
        boxes = detection.boxes
        found = []
        if boxes is not None:
            names = yolo_model.names
            for index, box in enumerate(boxes):
                class_id = int(box.cls[0].cpu().item())
                class_name = (
                    names.get(class_id, str(class_id))
                    if isinstance(names, dict)
                    else names[class_id]
                )
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                found.append(
                    {
                        "index": index,
                        "class_name": class_name,
                        "confidence": float(box.conf[0].cpu().item()),
                        "box": [x1, y1, x2, y2],
                    }
                )

    height, width = image.shape[:2]
    logger.info(
        "detection completed image_width=%d image_height=%d prompt_count=%d "
        "detection_count=%d duration_ms=%.1f",
        width,
        height,
        len(terms),
        len(found),
        (time.perf_counter() - started_at) * 1000,
    )
    return jsonify(
        prompt=", ".join(terms),
        width=width,
        height=height,
        boxes=found,
    )


@app.post("/api/analyze")
def analyze():
    try:
        image = decode_uploaded_image()
        box_data = json.loads(request.form.get("box", ""))
        box = [float(value) for value in box_data["box"]]
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("所选目标框无效，请重新检测并选择目标。")
        height, width = image.shape[:2]
        x1, y1, x2, y2 = box
        x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width))
        y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height))
        if x1 >= x2 or y1 >= y2:
            raise ValueError("所选目标框超出图像范围，请重新选择。")
        camera_params_text = request.form.get("camera_params")
        if camera_params_text:
            raw_camera_params = json.loads(camera_params_text)
            camera_params = parse_camera_params(raw_camera_params)
            scaled_params = calibration.scale_intrinsics_to_image(
                camera_params,
                width,
                height,
            )
            focal_length = scaled_params["fx"]
            focal_length_y = scaled_params["fy"]
            camera_params_source = camera_params["method"]
        else:
            focal_length = float(request.form.get("focal_length", "1000"))
            if not np.isfinite(focal_length) or focal_length <= 0:
                raise ValueError("焦距必须是大于 0 的数字。")
            focal_length_y = focal_length
            camera_params_source = "metric3d_canonical_default"
    except InvalidUploadedImage as error:
        logger.warning("analysis upload rejected: %s", error)
        return jsonify(error=str(error), code="invalid_file"), 400
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        logger.warning("analysis request rejected: %s", error)
        return jsonify(error=str(error) or "请求参数无效。"), 400

    started_at = time.perf_counter()
    with inference_lock:
        load_yolo_and_sam()
        sam_results = sam_model.predict(
            source=image,
            bboxes=[[x1, y1, x2, y2]],
            conf=0.0,
            device="cpu",
            verbose=False,
        )
        if not sam_results or sam_results[0].masks is None:
            raise RuntimeError("SAM2 未返回分割掩膜，请重新选择目标后重试。")

        mask = sam_results[0].masks.data[0].cpu().numpy().astype(bool)
        if mask.shape != image.shape[:2]:
            raise RuntimeError(
                f"SAM2 掩膜尺寸 {mask.shape} 与图像尺寸 {image.shape[:2]} 不一致。"
            )
        clipped_mask = np.zeros_like(mask)
        box_coords = [int(x1), int(y1), int(x2), int(y2)]
        clipped_mask[box_coords[1]:box_coords[3], box_coords[0]:box_coords[2]] = (
            mask[box_coords[1]:box_coords[3], box_coords[0]:box_coords[2]]
        )

        load_metric_model()
        depth = pipeline.predict_metric_depth(metric_model, image, focal_length)

    valid_depth = (
        clipped_mask
        & np.isfinite(depth)
        & (depth > 0)
        & (depth <= pipeline.METRIC_MAX_DEPTH_METERS)
    )
    depth_values = depth[valid_depth]
    median_depth = float(np.median(depth_values)) if depth_values.size else None
    mean_depth = float(np.mean(depth_values)) if depth_values.size else None

    color = np.array((78, 223, 142), dtype=np.uint8)
    segmentation = image.copy()
    segmentation[clipped_mask] = (
        segmentation[clipped_mask].astype(np.float32) * 0.48
        + color.astype(np.float32) * 0.52
    ).astype(np.uint8)
    contours, _ = cv2.findContours(
        clipped_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(segmentation, contours, -1, (78, 223, 142), 2)

    annotated = image.copy()
    cv2.rectangle(
        annotated,
        (box_coords[0], box_coords[1]),
        (box_coords[2], box_coords[3]),
        (78, 223, 142),
        2,
    )
    distance_label = (
        f"Distance: {median_depth:.2f} m"
        if median_depth is not None
        else "Distance unavailable"
    )
    label = f"{request.form.get('class_name', 'Object')} | {distance_label}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(label, font, 0.55, 1)
    label_y = max(box_coords[1], text_height + 8)
    cv2.rectangle(
        annotated,
        (box_coords[0], label_y - text_height - 8),
        (
            min(annotated.shape[1] - 1, box_coords[0] + text_width + 10),
            label_y + baseline + 3,
        ),
        (36, 47, 62),
        -1,
    )
    cv2.putText(
        annotated,
        label,
        (box_coords[0] + 5, label_y),
        font,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    scene_depth_values = depth[
        np.isfinite(depth)
        & (depth > 0)
        & (depth <= pipeline.METRIC_MAX_DEPTH_METERS)
    ]
    depth_display_max = (
        max(3.0, float(np.percentile(scene_depth_values, 95)))
        if scene_depth_values.size
        else 30.0
    )
    depth_visual, _ = pipeline.make_depth_visualization(depth, depth_display_max)
    logger.info(
        "analysis completed image_width=%d image_height=%d camera_params=%s "
        "fx_px=%.2f median_depth_m=%s valid_pixels=%d duration_ms=%.1f",
        width,
        height,
        camera_params_source,
        focal_length,
        f"{median_depth:.3f}" if median_depth is not None else "unavailable",
        int(depth_values.size),
        (time.perf_counter() - started_at) * 1000,
    )
    return jsonify(
        segmentation=encode_image(segmentation),
        depth_map=encode_image(depth_visual, ".png"),
        annotated=encode_image(annotated),
        median_depth_m=median_depth,
        mean_depth_m=mean_depth,
        valid_pixels=int(depth_values.size),
        focal_length_px=focal_length,
        focal_length_y_px=focal_length_y,
        camera_params_source=camera_params_source,
        depth_display_max_m=depth_display_max,
    )


@app.errorhandler(413)
def request_too_large(_error):
    logger.warning("request rejected: payload exceeds %d bytes", app.config["MAX_CONTENT_LENGTH"])
    return jsonify(error="文件过大，请选择小于 25 MB 的文件。"), 413


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        return error
    logger.exception(
        "unhandled request error method=%s endpoint=%s",
        request.method,
        request.endpoint or "unknown",
    )
    return jsonify(error="服务器处理失败，请查看 log/web_app.log 获取详细信息。"), 500


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO-World + SAM2 + Metric3D 网页")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model", default="yolov8s-worldv2.pt")
    parser.add_argument("--sam-model", default="sam2.1_b.pt")
    parser.add_argument(
        "--metric3d-repo",
        type=Path,
        default=Path(os.environ.get("METRIC3D_REPO", pipeline.DEFAULT_METRIC3D_REPO)),
    )
    parser.add_argument("--metric-model", default="metric3d_vit_small")
    parser.add_argument("--metric-checkpoint", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    settings = {
        "model": args.model,
        "sam_model": args.sam_model,
        "metric3d_repo": args.metric3d_repo,
        "metric_model": args.metric_model,
        "metric_checkpoint": args.metric_checkpoint,
    }
    logger.info(
        "starting web app host=%s port=%d model=%s sam_model=%s metric_model=%s",
        args.host,
        args.port,
        args.model,
        args.sam_model,
        args.metric_model,
    )
    app.run(host=args.host, port=args.port, threaded=True)
