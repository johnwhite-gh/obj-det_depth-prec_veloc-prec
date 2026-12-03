import math
import tempfile
import time
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request

from . import shared


camera_routes = Blueprint("camera", __name__)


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
