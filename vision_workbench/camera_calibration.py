import json
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def create_intrinsics(fx, fy, cx, cy, width, height, **metadata):
    focal_values = (fx, fy)
    if not all(np.isfinite(value) for value in focal_values):
        raise ValueError("相机参数必须是有限数值。")
    if (width is None) != (height is None):
        raise ValueError("图像宽度和高度必须同时提供或同时省略。")
    if width is not None and (width <= 0 or height <= 0):
        raise ValueError("图像宽高必须大于 0。")
    if cx is not None and not np.isfinite(cx):
        raise ValueError("主点 cx 必须是有限数值。")
    if cy is not None and not np.isfinite(cy):
        raise ValueError("主点 cy 必须是有限数值。")
    if fx <= 0 or fy <= 0:
        raise ValueError("焦距必须大于 0。")
    return {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx) if cx is not None else None,
        "cy": float(cy) if cy is not None else None,
        "image_width": int(width) if width is not None else None,
        "image_height": int(height) if height is not None else None,
        **metadata,
    }


def save_intrinsics(path, intrinsics):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(intrinsics, file, indent=2, ensure_ascii=False)
        file.write("\n")
    return path


def load_intrinsics(path):
    path = Path(path).expanduser()
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    required = ("fx", "fy")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"相机参数文件缺少字段：{', '.join(missing)}")
    intrinsics = create_intrinsics(
        float(data["fx"]),
        float(data["fy"]),
        float(data["cx"]) if data.get("cx") is not None else None,
        float(data["cy"]) if data.get("cy") is not None else None,
        int(data["image_width"]) if data.get("image_width") is not None else None,
        int(data["image_height"]) if data.get("image_height") is not None else None,
        **{
            key: value
            for key, value in data.items()
            if key not in {"fx", "fy", "cx", "cy", "image_width", "image_height"}
        }
    )
    if "distortion" in data:
        distortion = np.asarray(data["distortion"], dtype=np.float64)
        if not np.all(np.isfinite(distortion)):
            raise ValueError("相机畸变参数包含非有限数值。")
    return intrinsics


def intrinsics_from_lens(focal_length_mm, sensor_width_mm, sensor_height_mm,
                         image_width, image_height):
    values = (focal_length_mm, sensor_width_mm, sensor_height_mm)
    if not all(np.isfinite(value) and value > 0 for value in values):
        raise ValueError("镜头焦距和传感器宽高必须是大于 0 的数值。")

    fx = focal_length_mm * image_width / sensor_width_mm
    fy = focal_length_mm * image_height / sensor_height_mm
    return create_intrinsics(
        fx,
        fy,
        image_width / 2.0,
        image_height / 2.0,
        image_width,
        image_height,
        method="lens_and_sensor_specifications",
        lens_focal_length_mm=float(focal_length_mm),
        sensor_width_mm=float(sensor_width_mm),
        sensor_height_mm=float(sensor_height_mm),
    )


def calibrate_checkerboard(image_dir, columns, rows, square_size_mm):
    image_dir = Path(image_dir).expanduser()
    if not image_dir.is_dir():
        raise NotADirectoryError(f"棋盘格图片目录不存在：{image_dir}")
    if columns < 2 or rows < 2:
        raise ValueError("棋盘格内角点列数和行数都必须至少为 2。")
    if not np.isfinite(square_size_mm) or square_size_mm <= 0:
        raise ValueError("棋盘格方格边长必须是大于 0 的毫米数值。")

    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"目录中没有支持的图片：{image_dir}")

    object_template = np.zeros((rows * columns, 3), dtype=np.float32)
    object_template[:, :2] = (
        np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size_mm
    )
    object_points = []
    image_points = []
    image_size = None
    rejected = []
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    for path in image_paths:
        image = cv2.imread(str(path))
        if image is None:
            rejected.append((path.name, "图片无法读取"))
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = (gray.shape[1], gray.shape[0])
        if image_size is not None and current_size != image_size:
            rejected.append((path.name, "图片分辨率与其他标定图片不同"))
            continue
        image_size = current_size
        found, corners = cv2.findChessboardCorners(
            gray,
            (columns, rows),
            flags
        )
        if not found:
            rejected.append((path.name, "未找到完整棋盘格"))
            continue
        refined = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )
        object_points.append(object_template.copy())
        image_points.append(refined)

    if len(object_points) < 3:
        rejected_text = "; ".join(f"{name}: {reason}" for name, reason in rejected[:8])
        raise RuntimeError(
            f"成功检测到棋盘格的图片只有 {len(object_points)} 张，至少需要 3 张。"
            + (f" 未采用的图片：{rejected_text}" if rejected_text else "")
        )

    reprojection_error, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None
    )
    params = create_intrinsics(
        camera_matrix[0, 0],
        camera_matrix[1, 1],
        camera_matrix[0, 2],
        camera_matrix[1, 2],
        image_size[0],
        image_size[1],
        method="opencv_chessboard",
        checkerboard_inner_corners=[columns, rows],
        square_size_mm=float(square_size_mm),
        distortion=distortion.reshape(-1).tolist(),
        reprojection_error=float(reprojection_error),
        calibration_images=len(object_points),
    )
    return params, rejected


def scale_intrinsics_to_image(intrinsics, width, height):
    source_width = intrinsics.get("image_width")
    source_height = intrinsics.get("image_height")
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])

    if source_width is not None and source_height is not None:
        scale_x = width / source_width
        scale_y = height / source_height
        fx *= scale_x
        fy *= scale_y

    return {
        "fx": fx,
        "fy": fy,
        "cx": float(intrinsics["cx"]) * (width / source_width)
        if source_width and intrinsics.get("cx") is not None else intrinsics.get("cx"),
        "cy": float(intrinsics["cy"]) * (height / source_height)
        if source_height and intrinsics.get("cy") is not None else intrinsics.get("cy"),
    }
