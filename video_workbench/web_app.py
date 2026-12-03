import argparse
import base64
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException


WORKBENCH_DIR = Path(__file__).resolve().parent
PROJECT_DIR = WORKBENCH_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import Metric_test as pipeline

OUTPUT_DIR = WORKBENCH_DIR / "output"
LOG_DIR = WORKBENCH_DIR / "log"
MAX_VIDEO_BYTES = 512 * 1024 * 1024
VIDEO_SESSION_TTL_SECONDS = 60 * 60
ALLOWED_VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm", ".wmv"}
STAGES = ("detection", "segmentation", "depth", "distance")
STAGE_LABELS = {
    "detection": "目标检测",
    "segmentation": "实例分割",
    "depth": "深度估计",
    "distance": "距离估计",
}

app = Flask(__name__, template_folder=str(WORKBENCH_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_BYTES

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("vision.video_workbench")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = RotatingFileHandler(
        LOG_DIR / "video_workbench.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)

inference_lock = threading.Lock()
jobs_lock = threading.Lock()
video_sessions_lock = threading.Lock()
jobs = {}
video_sessions = {}
yolo_model = None
sam_model = None
metric_model = None
settings = {}


def load_detection_model():
    global yolo_model
    with inference_lock:
        if yolo_model is None:
            model_path = Path(settings["model"])
            if not model_path.is_absolute():
                model_path = PROJECT_DIR / model_path
            logger.info("loading YOLO-World")
            yolo_model = pipeline.YOLO(str(model_path))
            pipeline.SAM2.set_model_device(yolo_model, "cpu", "YOLO-World")


def load_processing_models():
    global sam_model, metric_model
    with inference_lock:
        if sam_model is None:
            sam_path = Path(settings["sam_model"])
            if not sam_path.is_absolute():
                sam_path = PROJECT_DIR / sam_path
            logger.info("loading SAM2")
            sam_model = pipeline.SAM(str(sam_path))
            pipeline.SAM2.set_model_device(sam_model, "cpu", "SAM2")

        if metric_model is None:
            logger.info("loading Metric3D model=%s", settings["metric_model"])
            metric_model = pipeline.load_metric_model(
                settings["metric3d_repo"],
                settings["metric_model"],
                settings["metric_checkpoint"],
            )


def parse_camera_params(data, width, height):
    if not data:
        return 1000.0, "metric3d_canonical_default"
    try:
        params = json.loads(data)
        fx = float(params["fx"])
        if not math.isfinite(fx) or fx <= 0:
            raise ValueError("相机焦距 fx 必须是大于 0 的有限数值。")
        calibration_width = params.get("image_width")
        calibration_height = params.get("image_height")
        if calibration_width and calibration_height:
            fx *= width / float(calibration_width)
        return fx, str(params.get("method", "manual_intrinsics"))
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("相机内参格式无效。") from error


def read_video_info(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("无法打开视频文件，请选择可正常播放的视频。")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or total_frames <= 0 or width <= 0 or height <= 0:
            raise ValueError("无法读取视频时长、帧率或画面尺寸。")
        return {
            "fps": fps,
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration": total_frames / fps,
        }
    finally:
        capture.release()


def read_video_frame(path, frame_index):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("无法打开视频文件。")
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError(f"无法读取视频第 {frame_index + 1} 帧。")
        return frame
    finally:
        capture.release()


def encode_preview(image, destination):
    if not cv2.imwrite(str(destination), image):
        raise OSError(f"无法保存预览图：{destination.name}")


def cleanup_video_sessions():
    now = time.time()
    with video_sessions_lock:
        expired = [
            session_id
            for session_id, session in video_sessions.items()
            if now - session["last_access"] > VIDEO_SESSION_TTL_SECONDS
        ]
        directories = [
            OUTPUT_DIR / f"selection_{session_id}" for session_id in expired
        ]
        for session_id in expired:
            del video_sessions[session_id]
    for directory in directories:
        shutil.rmtree(directory, ignore_errors=True)


def get_video_session(session_id):
    if not valid_job_id(session_id):
        return None
    with video_sessions_lock:
        session = video_sessions.get(session_id)
        if session is None:
            return None
        session["last_access"] = time.time()
        return session["path"]


def detection_overlay(image, box, class_name, confidence=None):
    rendered = image.copy()
    x1, y1, x2, y2 = [int(value) for value in box]
    color = (72, 91, 246)
    cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)
    label = f"{class_name} {confidence:.2f}" if confidence is not None else class_name
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(label, font, 0.65, 2)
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
        label,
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
    label = (
        f"{class_name} | Distance: {median:.2f} m"
        if median is not None
        else f"{class_name} | Distance unavailable"
    )
    distance_visual = detection_overlay(image, box, label)
    return depth_visual, distance_visual, median


def initial_segmentation(image, box):
    x1, y1, x2, y2 = [float(value) for value in box]
    results = sam_model.predict(
        source=image,
        bboxes=[[x1, y1, x2, y2]],
        conf=0.0,
        device="cpu",
        verbose=False,
    )
    if not results or results[0].masks is None or len(results[0].masks.data) == 0:
        raise RuntimeError("SAM2 未返回分割掩膜，请重新选择目标。")
    mask = results[0].masks.data[0].cpu().numpy().astype(bool)
    if mask.shape != image.shape[:2]:
        raise RuntimeError(
            f"SAM2 掩膜尺寸 {mask.shape} 与图像尺寸 {image.shape[:2]} 不一致。"
        )
    clipped = np.zeros_like(mask)
    ix1, iy1, ix2, iy2 = [int(value) for value in (x1, y1, x2, y2)]
    clipped[iy1:iy2, ix1:ix2] = mask[iy1:iy2, ix1:ix2]
    if not np.any(clipped):
        raise RuntimeError("所选目标的分割掩膜为空，请重新选择检测框。")
    return clipped


def feature_points(gray, box, mask=None, max_corners=100):
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    x1, x2 = max(0, x1), min(gray.shape[1], x2)
    y1, y2 = max(0, y1), min(gray.shape[0], y2)
    if x1 >= x2 or y1 >= y2:
        return None
    feature_mask = np.zeros(gray.shape, dtype=np.uint8)
    if mask is None:
        feature_mask[y1:y2, x1:x2] = 255
    else:
        feature_mask[y1:y2, x1:x2] = mask[y1:y2, x1:x2].astype(np.uint8) * 255
    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=5,
        mask=feature_mask,
        blockSize=7,
    )


def track_selected_object(previous_gray, current_gray, box, mask, points):
    if points is None or len(points) < 3:
        points = feature_points(previous_gray, box, mask)
    if points is None or len(points) < 3:
        return box, mask, feature_points(current_gray, box, mask)

    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if next_points is None or status is None:
        return box, mask, feature_points(current_gray, box, mask)

    old_good = points[status.reshape(-1) == 1]
    new_good = next_points[status.reshape(-1) == 1]
    if len(new_good) < 3:
        return box, mask, feature_points(current_gray, box, mask)

    transform, inliers = cv2.estimateAffinePartial2D(
        old_good,
        new_good,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
    )
    if transform is None:
        displacement = np.median(new_good - old_good, axis=0).reshape(2)
        transform = np.array(
            [[1.0, 0.0, displacement[0]], [0.0, 1.0, displacement[1]]],
            dtype=np.float32,
        )

    corners = np.array(
        [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
        dtype=np.float32,
    )
    moved = cv2.transform(corners.reshape(1, -1, 2), transform).reshape(-1, 2)
    height, width = current_gray.shape
    next_box = [
        float(np.clip(np.min(moved[:, 0]), 0, width - 1)),
        float(np.clip(np.min(moved[:, 1]), 0, height - 1)),
        float(np.clip(np.max(moved[:, 0]), 1, width)),
        float(np.clip(np.max(moved[:, 1]), 1, height)),
    ]
    next_mask = cv2.warpAffine(
        mask.astype(np.uint8),
        transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    x1, y1, x2, y2 = [int(value) for value in next_box]
    box_mask = np.zeros_like(next_mask)
    box_mask[y1:y2, x1:x2] = True
    next_mask &= box_mask
    if not np.any(next_mask):
        next_mask[y1:y2, x1:x2] = True
    next_points = feature_points(current_gray, next_box, next_mask)
    if next_points is None or len(next_points) < 3:
        next_points = feature_points(current_gray, next_box)
    return next_box, next_mask, next_points


def make_stage_frames(image, box, mask, class_name, confidence, fx):
    detect_image = detection_overlay(image, box, class_name, confidence)
    segment_image = segmentation_overlay(image, mask)
    depth_image, distance_image, median_depth = depth_frame(
        metric_model,
        image,
        mask,
        box,
        class_name,
        confidence,
        fx,
    )
    return {
        "detection": detect_image,
        "segmentation": segment_image,
        "depth": depth_image,
        "distance": distance_image,
    }, median_depth


def update_job(job_id, **updates):
    with jobs_lock:
        jobs[job_id].update(updates)


def valid_job_id(job_id):
    return re.fullmatch(r"[a-f0-9]{32}", job_id) is not None


def create_writers(job_dir, fps, width, height):
    writers = {}
    for stage in STAGES:
        path = job_dir / f"{stage}_source.mp4"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            for existing in writers.values():
                existing.release()
            raise RuntimeError(f"无法创建{STAGE_LABELS[stage]}视频。")
        writers[stage] = writer
    return writers


def transcode_videos(job_dir):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法生成浏览器可播放的视频。")
    for stage in STAGES:
        source = job_dir / f"{stage}_source.mp4"
        destination = job_dir / f"{stage}.webm"
        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-an",
            "-c:v",
            "libvpx",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-b:v",
            "0",
            "-crf",
            "32",
            str(destination),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"{STAGE_LABELS[stage]}视频编码失败：{result.stderr[-1000:]}"
            )
        source.unlink(missing_ok=True)


def process_video_job(job_id, video_path, start_frame, initial_image, initial_box,
                      initial_mask, initial_frames, class_name, confidence, fx, fps,
                      width, height, job_dir):
    writers = {}
    capture = None
    try:
        writers = create_writers(job_dir, fps, width, height)
        for stage, writer in writers.items():
            writer.write(initial_frames[stage])

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError("后台处理时无法重新打开视频文件。")
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame + 1)

        previous_gray = cv2.cvtColor(initial_image, cv2.COLOR_BGR2GRAY)
        previous_box = list(initial_box)
        previous_mask = initial_mask.copy()
        points = feature_points(previous_gray, previous_box, previous_mask)
        frame_index = start_frame
        processed = 1
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        update_job(job_id, status="processing", progress=processed, total=max(1, total_frames - start_frame))

        while True:
            success, image = capture.read()
            if not success or image is None:
                break
            current_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            current_box, current_mask, points = track_selected_object(
                previous_gray,
                current_gray,
                previous_box,
                previous_mask,
                points,
            )
            with inference_lock:
                frame_images, _ = make_stage_frames(
                    image, current_box, current_mask, class_name, confidence, fx
                )
                for stage, writer in writers.items():
                    writer.write(frame_images[stage])

            previous_gray = current_gray
            previous_box = current_box
            previous_mask = current_mask
            frame_index += 1
            processed += 1
            if processed % 3 == 0 or frame_index >= total_frames - 1:
                update_job(
                    job_id,
                    progress=processed,
                    total=max(1, total_frames - start_frame),
                    current_frame=frame_index,
                )

        if processed == 0:
            raise RuntimeError("视频没有可处理的画面。")
        for writer in writers.values():
            writer.release()
        writers.clear()
        if capture is not None:
            capture.release()
            capture = None

        transcode_videos(job_dir)
        update_job(
            job_id,
            status="complete",
            progress=processed,
            total=processed,
            videos={stage: f"/api/jobs/{job_id}/video/{stage}" for stage in STAGES},
        )
        logger.info(
            "video job completed id=%s start_frame=%d processed=%d",
            job_id,
            start_frame,
            processed,
        )
    except Exception as error:
        logger.exception("video job failed id=%s", job_id)
        update_job(job_id, status="failed", error=str(error))
    finally:
        for writer in writers.values():
            writer.release()
        if capture is not None:
            capture.release()
        video_path.unlink(missing_ok=True)


def save_request_video(upload, job_dir, basename="source"):
    if upload is None or not upload.filename:
        raise ValueError("请先选择视频文件。")
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError("不支持此视频格式，请选择 MP4、MOV、AVI、MKV 或 WebM。")
    path = job_dir / f"{basename}{suffix}"
    upload.save(path)
    if path.stat().st_size == 0:
        raise ValueError("视频文件为空。")
    return path, read_video_info(path)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/video/info")
def video_info():
    cleanup_video_sessions()
    upload = request.files.get("video")
    session_id = uuid.uuid4().hex
    session_dir = OUTPUT_DIR / f"selection_{session_id}"
    session_dir.mkdir()
    try:
        path, info = save_request_video(upload, session_dir)
        with video_sessions_lock:
            video_sessions[session_id] = {
                "path": path,
                "last_access": time.time(),
            }
        logger.info(
            "video loaded for frame selection frames=%d fps=%.3f size=%dx%d",
            info["total_frames"],
            info["fps"],
            info["width"],
            info["height"],
        )
        return jsonify({**info, "video_id": session_id})
    except (ValueError, OSError) as error:
        logger.warning("video info failed: %s", error)
        shutil.rmtree(session_dir, ignore_errors=True)
        return jsonify(error=str(error)), 400


@app.get("/api/video/<session_id>/frame/<int:frame_index>")
def video_frame(session_id, frame_index):
    path = get_video_session(session_id)
    if path is None:
        abort(404)
    try:
        info = read_video_info(path)
        if frame_index < 0 or frame_index >= info["total_frames"]:
            abort(404)
        frame = read_video_frame(path, frame_index)
        success, encoded = cv2.imencode(".jpg", frame)
        if not success:
            raise OSError("无法生成所选帧预览。")
        return Response(encoded.tobytes(), mimetype="image/jpeg")
    except (ValueError, OSError) as error:
        logger.warning("video frame preview failed id=%s frame=%d: %s", session_id, frame_index, error)
        return jsonify(error=str(error)), 400


@app.delete("/api/video/<session_id>")
def delete_video_session(session_id):
    if not valid_job_id(session_id):
        abort(404)
    with video_sessions_lock:
        exists = video_sessions.pop(session_id, None) is not None
    if exists:
        shutil.rmtree(OUTPUT_DIR / f"selection_{session_id}", ignore_errors=True)
    return "", 204


@app.post("/api/detect")
def detect():
    job_dir = Path(tempfile.mkdtemp(prefix="video-detect-", dir=OUTPUT_DIR))
    path = None
    try:
        path, info = save_request_video(request.files.get("video"), job_dir)
        frame_index = int(request.form.get("frame_index", "0"))
        prompt = request.form.get("prompt", "").strip()
        if not prompt or len(prompt) > 300:
            raise ValueError("请输入有效的目标提示词。")
        if frame_index < 0 or frame_index >= info["total_frames"]:
            raise ValueError("所选帧超出视频范围，请调整滑块。")
        image = read_video_frame(path, frame_index)
        classes = [term.strip() for term in prompt.split(",") if term.strip()]
        if not classes:
            raise ValueError("请输入有效的目标提示词。")

        load_detection_model()
        with inference_lock:
            yolo_model.set_classes(classes)
            result = yolo_model.predict(
                source=image,
                conf=0.25,
                iou=0.7,
                imgsz=640,
                device="cpu",
                verbose=False,
            )[0]
        boxes = []
        if result.boxes is not None:
            for index, box in enumerate(result.boxes):
                class_id = int(box.cls[0].cpu().item())
                names = yolo_model.names
                name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
                boxes.append(
                    {
                        "index": index,
                        "class_name": name,
                        "confidence": float(box.conf[0].cpu().item()),
                        "box": box.xyxy[0].cpu().numpy().astype(float).tolist(),
                    }
                )

        preview_path = job_dir / "selected_frame.jpg"
        encode_preview(image, preview_path)
        response = {
            "frame_index": frame_index,
            "width": info["width"],
            "height": info["height"],
            "fps": info["fps"],
            "total_frames": info["total_frames"],
            "frame_image": f"data:image/jpeg;base64,{base64.b64encode(preview_path.read_bytes()).decode('ascii')}",
            "boxes": boxes,
        }
        logger.info(
            "selected frame detected frame=%d detections=%d",
            frame_index,
            len(boxes),
        )
        return jsonify(response)
    except (ValueError, OSError) as error:
        logger.warning("video detection rejected: %s", error)
        return jsonify(error=str(error)), 400
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
        shutil.rmtree(job_dir, ignore_errors=True)


@app.post("/api/jobs")
def start_job():
    job_id = uuid.uuid4().hex
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True)
    video_path = None
    try:
        video_path, info = save_request_video(request.files.get("video"), job_dir)
        start_frame = int(request.form.get("frame_index", "0"))
        box_data = json.loads(request.form.get("box", ""))
        box = [float(value) for value in box_data["box"]]
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("所选目标检测框无效。")
        if start_frame < 0 or start_frame >= info["total_frames"]:
            raise ValueError("所选帧超出视频范围，请重新选择。")

        image = read_video_frame(video_path, start_frame)
        height, width = image.shape[:2]
        x1 = float(np.clip(box[0], 0, width - 1))
        y1 = float(np.clip(box[1], 0, height - 1))
        x2 = float(np.clip(box[2], 0, width))
        y2 = float(np.clip(box[3], 0, height))
        if x1 >= x2 or y1 >= y2:
            raise ValueError("检测框不在所选视频帧范围内。")
        class_name = str(box_data.get("class_name", "Object"))[:100]
        confidence = float(box_data.get("confidence", 0.0))
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("目标置信度参数无效。")
        fx, camera_params_source = parse_camera_params(
            request.form.get("camera_params"),
            width,
            height,
        )

        load_processing_models()
        with inference_lock:
            mask = initial_segmentation(image, [x1, y1, x2, y2])
            stage_images, median_depth = make_stage_frames(
                image, [x1, y1, x2, y2], mask, class_name, confidence, fx
            )

        for stage, preview in stage_images.items():
            encode_preview(preview, job_dir / f"{stage}.jpg")
        with jobs_lock:
            jobs[job_id] = {
                "status": "queued",
                "progress": 0,
                "total": max(1, info["total_frames"] - start_frame),
                "start_frame": start_frame,
                "fps": info["fps"],
                "median_depth_m": median_depth,
                "camera_params_source": camera_params_source,
                "previews": {
                    stage: f"/api/jobs/{job_id}/preview/{stage}" for stage in STAGES
                },
            }

        worker = threading.Thread(
            target=process_video_job,
            args=(
                job_id,
                video_path,
                start_frame,
                image,
                [x1, y1, x2, y2],
                mask,
                stage_images,
                class_name,
                confidence,
                fx,
                info["fps"],
                width,
                height,
                job_dir,
            ),
            daemon=True,
        )
        worker.start()
        logger.info(
            "video job started id=%s start_frame=%d fps=%.3f camera_params=%s",
            job_id,
            start_frame,
            info["fps"],
            camera_params_source,
        )
        return jsonify(
            job_id=job_id,
            start_frame=start_frame,
            fps=info["fps"],
            total_frames=info["total_frames"],
            median_depth_m=median_depth,
            previews={stage: f"/api/jobs/{job_id}/preview/{stage}" for stage in STAGES},
        ), 202
    except (ValueError, OSError, json.JSONDecodeError) as error:
        logger.warning("video job rejected: %s", error)
        if video_path is not None:
            video_path.unlink(missing_ok=True)
        shutil.rmtree(job_dir, ignore_errors=True)
        return jsonify(error=str(error) or "视频任务参数无效。"), 400
    except Exception as error:
        logger.exception("video job initialization failed")
        if video_path is not None:
            video_path.unlink(missing_ok=True)
        shutil.rmtree(job_dir, ignore_errors=True)
        return jsonify(error=str(error)), 500


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    if not valid_job_id(job_id):
        abort(404)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="视频任务不存在或服务器已重启。"), 404
        return jsonify(job)


@app.get("/api/jobs/<job_id>/preview/<stage>")
def job_preview(job_id, stage):
    if stage not in STAGES or not valid_job_id(job_id):
        abort(404)
    with jobs_lock:
        if job_id not in jobs:
            abort(404)
    path = OUTPUT_DIR / job_id / f"{stage}.jpg"
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="image/jpeg", conditional=True)


@app.get("/api/jobs/<job_id>/video/<stage>")
def job_video(job_id, stage):
    if stage not in STAGES or not valid_job_id(job_id):
        abort(404)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            abort(404)
        if job["status"] != "complete":
            return jsonify(error="视频仍在生成，请稍后重试。"), 409
    path = OUTPUT_DIR / job_id / f"{stage}.webm"
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="video/webm", conditional=True)


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(error="视频文件过大，最大支持 512 MB。"), 413


@app.errorhandler(Exception)
def handle_error(error):
    if isinstance(error, HTTPException):
        return error
    logger.exception("unhandled web request error")
    return jsonify(error="服务器处理失败，请查看 video_workbench/log/video_workbench.log。"), 500


def parse_args():
    parser = argparse.ArgumentParser(description="视频目标分割与深度估计工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--model", default="yolov8s-worldv2.pt")
    parser.add_argument("--sam-model", default="sam2.1_b.pt")
    parser.add_argument(
        "--metric3d-repo",
        type=Path,
        default=Path("/media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/Metric3D"),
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
    logger.info("starting video workbench port=%d", args.port)
    app.run(host=args.host, port=args.port, threaded=True)
