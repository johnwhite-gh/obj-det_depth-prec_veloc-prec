import json
import math
import tempfile
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, abort, current_app, jsonify, request

import shared
import video_routes as video_processing

from config import VIDEO_SESSION_TTL_SECONDS

camera_routes = Blueprint("camera", __name__)
camera_sessions_lock = threading.Lock()
camera_sessions = {}


def decode_camera_frame():
    upload = request.files.get("image")
    if upload is None:
        raise ValueError("没有收到相机画面。")
    image_bytes = upload.read()
    if not image_bytes:
        raise ValueError("相机画面为空。")
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法读取相机画面。")
    return image


def encode_camera_results(stage_images):
    results = {}
    for stage, image in stage_images.items():
        height, width = image.shape[:2]
        scale = min(1.0, 720 / width)
        if scale < 1:
            image = cv2.resize(
                image,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        results[stage] = shared.encode_image(image, quality=78)
    return results


def get_camera_session(session_id):
    if len(session_id) != 32 or any(char not in "0123456789abcdef" for char in session_id):
        return None
    with camera_sessions_lock:
        session = camera_sessions.get(session_id)
        if session is None:
            return None
        if time.time() - session["last_access"] > VIDEO_SESSION_TTL_SECONDS:
            del camera_sessions[session_id]
            return None
        session["last_access"] = time.time()
        return session


def camera_frame_result(session, image, timestamp):
    started_at = time.perf_counter()
    current_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    box, mask, points = video_processing.track_selected_object(
        session["previous_gray"],
        current_gray,
        session["box"],
        session["mask"],
        session["points"],
    )
    stage_images, depth_m = video_processing.make_stage_frames(
        image,
        box,
        mask,
        session["class_name"],
        session["confidence"],
        session["fx"],
    )
    position = video_processing.object_position_xyz(
        box, depth_m, session["intrinsics"]
    )
    elapsed = timestamp - session["previous_timestamp"]
    velocity = (
        video_processing.velocity_components(
            session["position"], position, elapsed
        )
        if session["position"] is not None
        and position is not None
        and elapsed > 0
        else None
    )
    session.update(
        previous_gray=current_gray,
        box=box,
        mask=mask,
        points=points,
        position=position,
        previous_timestamp=timestamp,
        last_access=time.time(),
    )
    return {
        "frames": encode_camera_results(stage_images),
        "position_xyz_m": position,
        "velocity_xyz_m_s": velocity[:3] if velocity is not None else None,
        "speed_m_s": velocity[3] if velocity is not None else None,
        "depth_m": depth_m,
        "processing_ms": (time.perf_counter() - started_at) * 1000,
    }


@camera_routes.post("/api/camera/stream")
def start_camera_stream():
    try:
        image = decode_camera_frame()
        box_data = json.loads(request.form.get("box", ""))
        box = [float(value) for value in box_data["box"]]
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("所选目标检测框无效。")
        height, width = image.shape[:2]
        x1 = float(np.clip(box[0], 0, width - 1))
        y1 = float(np.clip(box[1], 0, height - 1))
        x2 = float(np.clip(box[2], 0, width))
        y2 = float(np.clip(box[3], 0, height))
        if x1 >= x2 or y1 >= y2:
            raise ValueError("检测框不在当前相机画面范围内。")
        class_name = str(box_data.get("class_name", "Object"))[:100]
        confidence = float(box_data.get("confidence", 0.0))
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("目标置信度参数无效。")
        timestamp = float(request.form.get("timestamp_s", "0"))
        if not math.isfinite(timestamp):
            raise ValueError("相机帧时间戳无效。")
        fx, fy, cx, cy, params_source = shared.parse_video_intrinsics(
            request.form.get("camera_params"),
            width,
            height,
        )
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        current_app.logger.warning("camera stream start rejected: %s", error)
        return jsonify(error=str(error) or "相机实时处理参数无效。"), 400

    shared.load_processing_models()
    with shared.inference_lock:
        mask = video_processing.segmentation_for_box(image, [x1, y1, x2, y2])
    stage_images, depth_m = video_processing.make_stage_frames(
        image, [x1, y1, x2, y2], mask, class_name, confidence, fx
    )
    position = video_processing.object_position_xyz(
        [x1, y1, x2, y2], depth_m, (fx, fy, cx, cy)
    )
    session_id = uuid.uuid4().hex
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    with camera_sessions_lock:
        expiry = time.time() - VIDEO_SESSION_TTL_SECONDS
        expired = [
            key
            for key, value in camera_sessions.items()
            if value["last_access"] < expiry
        ]
        for key in expired:
            del camera_sessions[key]
        camera_sessions[session_id] = {
            "previous_gray": gray,
            "box": [x1, y1, x2, y2],
            "mask": mask,
            "points": video_processing.feature_points(
                gray,
                [x1, y1, x2, y2],
                mask,
            ),
            "class_name": class_name,
            "confidence": confidence,
            "fx": fx,
            "intrinsics": (fx, fy, cx, cy),
            "position": position,
            "previous_timestamp": timestamp,
            "last_access": time.time(),
            "lock": threading.Lock(),
        }
    return jsonify(
        session_id=session_id,
        frames=encode_camera_results(stage_images),
        position_xyz_m=position,
        velocity_xyz_m_s=None,
        speed_m_s=None,
        depth_m=depth_m,
        camera_params_source=params_source,
    ), 201


@camera_routes.post("/api/camera/stream/<session_id>/frame")
def process_camera_stream_frame(session_id):
    session = get_camera_session(session_id)
    if session is None:
        abort(404)
    try:
        image = decode_camera_frame()
        timestamp = float(request.form.get("timestamp_s", ""))
        if not math.isfinite(timestamp):
            raise ValueError("相机帧时间戳无效。")
        if image.shape[:2] != session["previous_gray"].shape:
            raise ValueError("相机画面尺寸发生变化，请重新检测目标。")
    except ValueError as error:
        current_app.logger.warning(
            "camera stream frame rejected session=%s: %s",
            session_id,
            error,
        )
        return jsonify(error=str(error)), 400
    with session["lock"]:
        result = camera_frame_result(session, image, timestamp)
    return jsonify(result)


@camera_routes.delete("/api/camera/stream/<session_id>")
def stop_camera_stream(session_id):
    if len(session_id) != 32 or any(char not in "0123456789abcdef" for char in session_id):
        abort(404)
    with camera_sessions_lock:
        camera_sessions.pop(session_id, None)
    return "", 204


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


@camera_routes.post("/api/camera/manual")
def set_manual_camera_params():
    try:
        fx = parse_optional_float("fx", "fx")
        fy = parse_optional_float("fy", "fy")
        if fx is None:
            raise ValueError("请填写水平像素焦距 fx。")
        if fy is None:
            fy = fx
        params = shared.calibration.create_intrinsics(
            fx,
            fy,
            parse_optional_float("cx", "cx"),
            parse_optional_float("cy", "cy"),
            parse_optional_int("image_width", "图像宽度"),
            parse_optional_int("image_height", "图像高度"),
            method="manual_intrinsics",
        )
    except ValueError as error:
        current_app.logger.warning("manual camera parameters rejected: %s", error)
        return jsonify(error=str(error)), 400

    current_app.logger.info(
        "manual camera parameters accepted fx=%.2f fy=%.2f",
        params["fx"],
        params["fy"],
    )
    return jsonify(camera_params=params)


@camera_routes.post("/api/camera/calibrate")
def calibrate_camera():
    uploads = request.files.getlist("calibration_images")
    if len(uploads) < 3:
        current_app.logger.warning(
            "checkerboard calibration rejected: images=%d (minimum 3)",
            len(uploads),
        )
        return jsonify(error="棋盘格标定至少需要上传 3 张不同角度的照片。"), 400
    if len(uploads) > 30:
        current_app.logger.warning(
            "checkerboard calibration rejected: images=%d (maximum 30)",
            len(uploads),
        )
        return jsonify(error="一次最多上传 30 张棋盘格照片。"), 400

    started_at = time.perf_counter()
    try:
        columns = parse_optional_int("chessboard_columns", "棋盘格内角点列数")
        rows = parse_optional_int("chessboard_rows", "棋盘格内角点行数")
        square_size_mm = parse_optional_float("square_size_mm", "方格边长")
        if columns is None or rows is None or square_size_mm is None:
            raise ValueError("请填写棋盘格内角点列数、行数和方格边长。")
        if columns < 2 or rows < 2:
            raise ValueError("棋盘格内角点列数和行数都必须至少为 2。")
        if not math.isfinite(square_size_mm) or square_size_mm <= 0:
            raise ValueError("棋盘格方格边长必须是大于 0 的毫米数值。")

        with tempfile.TemporaryDirectory(
            prefix="camera-calibration-",
            dir=current_app.config["WORKBENCH_OUTPUT"],
        ) as temp_dir:
            image_dir = Path(temp_dir)
            for index, upload in enumerate(uploads):
                suffix = Path(upload.filename or "").suffix.lower()
                if suffix not in shared.calibration.IMAGE_EXTENSIONS:
                    raise ValueError(
                        f"不支持的棋盘格图片格式：{suffix or '无扩展名'}。"
                    )
                image_bytes = upload.read()
                if not image_bytes:
                    raise ValueError(f"第 {index + 1} 张棋盘格图片为空。")
                (image_dir / f"calibration_{index:03d}{suffix}").write_bytes(
                    image_bytes
                )
            params, rejected = shared.calibration.calibrate_checkerboard(
                image_dir,
                columns,
                rows,
                square_size_mm,
            )
    except (ValueError, RuntimeError, OSError) as error:
        current_app.logger.warning("checkerboard calibration failed: %s", error)
        return jsonify(error=str(error)), 400

    current_app.logger.info(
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
