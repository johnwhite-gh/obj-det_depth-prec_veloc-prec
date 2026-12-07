import json
import math
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, current_app, jsonify, request, send_file
from werkzeug.exceptions import abort

from . import shared


image_routes = Blueprint("image", __name__)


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
        raise InvalidUploadedImage("无法识别或读取此文件，请重新选择有效的图片或视频。")
    return image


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


def save_analysis_outputs(segmentation, depth_visual, annotated):
    result_id = uuid.uuid4().hex
    result_dir = shared.OUTPUT_DIR / f"image_{result_id}"
    result_dir.mkdir()
    images = {
        "segmentation.jpg": segmentation,
        "depth-map.png": depth_visual,
        "distance.jpg": annotated,
    }
    for filename, image in images.items():
        if not cv2.imwrite(str(result_dir / filename), image):
            raise OSError(f"无法保存处理结果：{filename}")
    return result_id


@image_routes.post("/api/detect")
def detect():
    try:
        image = decode_uploaded_image()
        terms = prompt_terms(request.form.get("prompt"))
    except InvalidUploadedImage as error:
        current_app.logger.warning("detection upload rejected: %s", error)
        return jsonify(error=str(error), code="invalid_file"), 400
    except ValueError as error:
        current_app.logger.warning("detection request rejected: %s", error)
        return jsonify(error=str(error)), 400

    started_at = time.perf_counter()
    yolo_model, _ = shared.load_yolo_and_sam()
    with shared.inference_lock:
        yolo_model.set_classes(terms)
        results = yolo_model.predict(
            source=image,
            conf=0.25,
            iou=0.7,
            imgsz=640,
            device=shared.INFERENCE_DEVICE,
            verbose=False,
        )
        detection = results[0]
        found = []
        if detection.boxes is not None:
            names = yolo_model.names
            for index, box in enumerate(detection.boxes):
                class_id = int(box.cls[0].cpu().item())
                class_name = (
                    names.get(class_id, str(class_id))
                    if isinstance(names, dict)
                    else names[class_id]
                )
                coordinates = box.xyxy[0].cpu().numpy().astype(float).tolist()
                found.append(
                    {
                        "index": index,
                        "class_name": class_name,
                        "confidence": float(box.conf[0].cpu().item()),
                        "box": coordinates,
                    }
                )

    height, width = image.shape[:2]
    current_app.logger.info(
        "detection completed image_width=%d image_height=%d prompt_count=%d "
        "detection_count=%d duration_ms=%.1f",
        width,
        height,
        len(terms),
        len(found),
        (time.perf_counter() - started_at) * 1000,
    )
    return jsonify(prompt=", ".join(terms), width=width, height=height, boxes=found)


@image_routes.post("/api/analyze")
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
            camera_params = shared.parse_camera_params(json.loads(camera_params_text))
            scaled_params = shared.calibration.scale_intrinsics_to_image(
                camera_params, width, height
            )
            focal_length = scaled_params["fx"]
            focal_length_y = scaled_params["fy"]
            camera_params_source = camera_params["method"]
        else:
            focal_length = float(request.form.get("focal_length", "1000"))
            if not math.isfinite(focal_length) or focal_length <= 0:
                raise ValueError("焦距必须是大于 0 的数字。")
            focal_length_y = focal_length
            camera_params_source = "metric3d_canonical_default"
    except InvalidUploadedImage as error:
        current_app.logger.warning("analysis upload rejected: %s", error)
        return jsonify(error=str(error), code="invalid_file"), 400
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        current_app.logger.warning("analysis request rejected: %s", error)
        return jsonify(error=str(error) or "请求参数无效。"), 400

    started_at = time.perf_counter()
    _, sam_model = shared.load_yolo_and_sam()
    metric_model = shared.load_metric_model()
    with shared.inference_lock:
        sam_results = sam_model.predict(
            source=image,
            bboxes=[[x1, y1, x2, y2]],
            conf=0.0,
            device=shared.INFERENCE_DEVICE,
            verbose=False,
        )
        if (
            not sam_results
            or sam_results[0].masks is None
            or len(sam_results[0].masks.data) == 0
        ):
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
        if not np.any(clipped_mask):
            raise RuntimeError("所选目标的分割掩膜为空，请重新选择检测框。")
        depth = shared.pipeline.predict_metric_depth(metric_model, image, focal_length)

    valid_depth = (
        clipped_mask
        & np.isfinite(depth)
        & (depth > 0)
        & (depth <= shared.pipeline.METRIC_MAX_DEPTH_METERS)
    )
    depth_values = depth[valid_depth]
    median_depth = float(np.median(depth_values)) if depth_values.size else None
    mean_depth = float(np.mean(depth_values)) if depth_values.size else None

    tint = np.array((78, 223, 142), dtype=np.uint8)
    segmentation = image.copy()
    segmentation[clipped_mask] = (
        segmentation[clipped_mask].astype(np.float32) * 0.48
        + tint.astype(np.float32) * 0.52
    ).astype(np.uint8)
    contours, _ = cv2.findContours(
        clipped_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(segmentation, contours, -1, (78, 223, 142), 2)

    class_name = str(box_data.get("class_name", "Object"))[:100]
    distance_label = (
        f"Distance: {median_depth:.2f} m"
        if median_depth is not None
        else "Distance unavailable"
    )
    annotated = shared.detection_overlay(
        image,
        box_coords,
        f"{class_name} | {distance_label}",
    )

    scene_values = depth[
        np.isfinite(depth)
        & (depth > 0)
        & (depth <= shared.pipeline.METRIC_MAX_DEPTH_METERS)
    ]
    display_max = (
        max(3.0, float(np.percentile(scene_values, 95)))
        if scene_values.size
        else 30.0
    )
    depth_visual, _ = shared.pipeline.make_depth_visualization(depth, display_max)
    result_id = save_analysis_outputs(segmentation, depth_visual, annotated)
    current_app.logger.info(
        "analysis completed image_width=%d image_height=%d camera_params=%s "
        "fx_px=%.2f median_depth_m=%s valid_pixels=%d output_id=%s duration_ms=%.1f",
        width,
        height,
        camera_params_source,
        focal_length,
        f"{median_depth:.3f}" if median_depth is not None else "unavailable",
        int(depth_values.size),
        result_id,
        (time.perf_counter() - started_at) * 1000,
    )
    return jsonify(
        segmentation=shared.encode_image(segmentation),
        depth_map=shared.encode_image(depth_visual, ".png"),
        annotated=shared.encode_image(annotated),
        result_id=result_id,
        result_files={
            "segmentation": f"/api/results/{result_id}/segmentation.jpg",
            "depth_map": f"/api/results/{result_id}/depth-map.png",
            "distance": f"/api/results/{result_id}/distance.jpg",
        },
        median_depth_m=median_depth,
        mean_depth_m=mean_depth,
        valid_pixels=int(depth_values.size),
        focal_length_px=focal_length,
        focal_length_y_px=focal_length_y,
        camera_params_source=camera_params_source,
        depth_display_max_m=display_max,
    )


@image_routes.get("/api/results/<result_id>/<filename>")
def get_image_result(result_id, filename):
    if len(result_id) != 32 or any(char not in "0123456789abcdef" for char in result_id):
        abort(404)
    if filename not in {"segmentation.jpg", "depth-map.png", "distance.jpg"}:
        abort(404)
    path = shared.OUTPUT_DIR / f"image_{result_id}" / filename
    if not path.is_file():
        abort(404)
    mime_type = "image/png" if filename.endswith(".png") else "image/jpeg"
    return send_file(path, mimetype=mime_type, as_attachment=True, download_name=filename)
