import csv
import json
import logging
import math
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, Response, abort, jsonify, request, send_file

from . import shared


video_routes = Blueprint("video", __name__)
logger = logging.getLogger("vision.unified.video")
jobs_lock = threading.Lock()
sessions_lock = threading.Lock()
jobs = {}
video_sessions = {}


def valid_id(value):
    return re.fullmatch(r"[a-f0-9]{32}", value) is not None


def read_video_info(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("无法打开视频文件，请选择可正常读取的视频。")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (
            not math.isfinite(fps)
            or fps <= 0
            or total_frames <= 0
            or width <= 0
            or height <= 0
        ):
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


def cleanup_sessions():
    now = time.time()
    with sessions_lock:
        expired = [
            session_id
            for session_id, session in video_sessions.items()
            if now - session["last_access"] > shared.VIDEO_SESSION_TTL_SECONDS
        ]
        directories = [
            shared.OUTPUT_DIR / f"selection_{session_id}" for session_id in expired
        ]
        for session_id in expired:
            del video_sessions[session_id]
    for directory in directories:
        shutil.rmtree(directory, ignore_errors=True)


def save_request_video(upload, job_dir, basename="source"):
    if upload is None or not upload.filename:
        raise ValueError("请先选择视频文件。")
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in shared.ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError("不支持此视频格式，请选择常见视频文件。")
    path = job_dir / f"{basename}{suffix}"
    upload.save(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("视频文件为空或保存失败，请重新选择视频。")
    return path, read_video_info(path)


def get_video_session(session_id):
    if not valid_id(session_id):
        return None
    with sessions_lock:
        session = video_sessions.get(session_id)
        if session is None:
            return None
        session["last_access"] = time.time()
        return session["path"]


def segmentation_for_box(image, box):
    x1, y1, x2, y2 = [float(value) for value in box]
    results = shared.sam_model.predict(
        source=image,
        bboxes=[[x1, y1, x2, y2]],
        conf=0.0,
        device=shared.INFERENCE_DEVICE,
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
        feature_mask[y1:y2, x1:x2] = (
            mask[y1:y2, x1:x2].astype(np.uint8) * 255
        )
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
    valid = status.reshape(-1) == 1
    old_good = points[valid]
    new_good = next_points[valid]
    if len(new_good) < 3:
        return box, mask, feature_points(current_gray, box, mask)
    transform, _ = cv2.estimateAffinePartial2D(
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
    clipped = np.zeros_like(next_mask)
    clipped[y1:y2, x1:x2] = True
    next_mask &= clipped
    if not np.any(next_mask):
        next_mask[y1:y2, x1:x2] = True
    next_points = feature_points(current_gray, next_box, next_mask)
    if next_points is None or len(next_points) < 3:
        next_points = feature_points(current_gray, next_box)
    return next_box, next_mask, next_points


def make_stage_frames(image, box, mask, class_name, confidence, fx):
    detection = shared.detection_overlay(image, box, class_name, confidence)
    segmentation = shared.segmentation_overlay(image, mask)
    with shared.inference_lock:
        depth, distance, median = shared.depth_frame(
            shared.metric_model,
            image,
            mask,
            box,
            class_name,
            confidence,
            fx,
        )
    return {
        "detection": detection,
        "segmentation": segmentation,
        "depth": depth,
        "distance": distance,
    }, median


def object_position_xyz(box, depth_m, intrinsics):
    if depth_m is None or not math.isfinite(depth_m) or depth_m <= 0:
        return None
    fx, fy, cx, cy = intrinsics
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2
    return (
        (center_x - cx) * depth_m / fx,
        (cy - center_y) * depth_m / fy,
        depth_m,
    )


def velocity_components(previous_position, current_position, elapsed_seconds):
    if elapsed_seconds <= 0:
        raise ValueError("速度计算的时间间隔必须大于 0。")
    vx, vy, vz = (
        (current - previous) / elapsed_seconds
        for previous, current in zip(previous_position, current_position)
    )
    return vx, vy, vz, math.sqrt(vx * vx + vy * vy + vz * vz)


def update_job(job_id, **updates):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is not None:
            job.update(updates)


def create_writers(job_dir, fps, width, height):
    writers = {}
    for stage in shared.STAGES:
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
            raise RuntimeError(f"无法创建{shared.STAGE_LABELS[stage]}视频。")
        writers[stage] = writer
    return writers


def transcode_videos(job_dir):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法生成浏览器可播放的视频。")
    for stage in shared.STAGES:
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
                f"{shared.STAGE_LABELS[stage]}视频编码失败：{result.stderr[-1000:]}"
            )
        source.unlink(missing_ok=True)


def process_video_job(
    job_id,
    video_path,
    start_frame,
    initial_image,
    initial_box,
    initial_mask,
    initial_frames,
    initial_depth_m,
    class_name,
    confidence,
    fx,
    intrinsics,
    fps,
    width,
    height,
    job_dir,
):
    writers = {}
    capture = None
    velocity_file = None
    try:
        writers = create_writers(job_dir, fps, width, height)
        for stage, writer in writers.items():
            writer.write(initial_frames[stage])
        velocity_file = (job_dir / "velocity.csv").open(
            "w", newline="", encoding="utf-8-sig"
        )
        velocity_writer = csv.writer(velocity_file)
        velocity_writer.writerow(
            (
                "frame",
                "time_s",
                "x_m",
                "y_m",
                "z_m",
                "vx_m_s",
                "vy_m_s",
                "vz_m_s",
                "speed_m_s",
            )
        )
        previous_position = object_position_xyz(
            initial_box, initial_depth_m, intrinsics
        )
        previous_frame_index = start_frame
        initial_position_fields = (
            tuple(f"{value:.6f}" for value in previous_position)
            if previous_position is not None
            else ("", "", "")
        )
        velocity_writer.writerow(
            (
                start_frame + 1,
                f"{start_frame / fps:.6f}",
                *initial_position_fields,
                "",
                "",
                "",
                "",
            )
        )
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
        update_job(
            job_id,
            status="processing",
            progress=processed,
            total=max(1, total_frames - start_frame),
        )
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
            frame_images, median_depth = make_stage_frames(
                image, current_box, current_mask, class_name, confidence, fx
            )
            for stage, writer in writers.items():
                writer.write(frame_images[stage])
            current_position = object_position_xyz(
                current_box, median_depth, intrinsics
            )
            velocity = (
                velocity_components(
                    previous_position,
                    current_position,
                    (frame_index + 1 - previous_frame_index) / fps,
                )
                if previous_position is not None and current_position is not None
                else None
            )
            position_fields = (
                tuple(f"{value:.6f}" for value in current_position)
                if current_position is not None
                else ("", "", "")
            )
            velocity_fields = (
                tuple(f"{value:.6f}" for value in velocity)
                if velocity is not None
                else ("", "", "", "")
            )
            velocity_writer.writerow(
                (
                    frame_index + 2,
                    f"{(frame_index + 1) / fps:.6f}",
                    *position_fields,
                    *velocity_fields,
                )
            )
            previous_position = current_position
            previous_frame_index = frame_index + 1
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

        for writer in writers.values():
            writer.release()
        writers.clear()
        velocity_file.close()
        velocity_file = None
        capture.release()
        capture = None
        transcode_videos(job_dir)
        update_job(
            job_id,
            status="complete",
            progress=processed,
            total=processed,
            videos={
                stage: f"/api/video/jobs/{job_id}/video/{stage}"
                for stage in shared.STAGES
            },
            velocity_csv=f"/api/video/jobs/{job_id}/velocity.csv",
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
        if velocity_file is not None:
            velocity_file.close()
        if capture is not None:
            capture.release()
        video_path.unlink(missing_ok=True)


@video_routes.post("/api/video/info")
def video_info():
    cleanup_sessions()
    session_id = uuid.uuid4().hex
    session_dir = shared.OUTPUT_DIR / f"selection_{session_id}"
    session_dir.mkdir()
    try:
        path, info = save_request_video(
            request.files.get("video"),
            session_dir,
        )
        with sessions_lock:
            video_sessions[session_id] = {
                "path": path,
                "last_access": time.time(),
            }
        logger.info(
            "video loaded for frame selection id=%s frames=%d fps=%.3f size=%dx%d",
            session_id,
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


@video_routes.get("/api/video/<session_id>/frame/<int:frame_index>")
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
        logger.warning(
            "video frame preview failed id=%s frame=%d: %s",
            session_id,
            frame_index,
            error,
        )
        return jsonify(error=str(error)), 400


@video_routes.delete("/api/video/<session_id>")
def delete_video_session(session_id):
    if not valid_id(session_id):
        abort(404)
    with sessions_lock:
        exists = video_sessions.pop(session_id, None) is not None
    if exists:
        shutil.rmtree(shared.OUTPUT_DIR / f"selection_{session_id}", ignore_errors=True)
    return "", 204


@video_routes.post("/api/video/jobs")
def start_video_job():
    job_id = uuid.uuid4().hex
    job_dir = shared.OUTPUT_DIR / f"video_{job_id}"
    job_dir.mkdir()
    video_path = None
    try:
        video_path, info = save_request_video(
            request.files.get("video"),
            job_dir,
        )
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
        fx, fy, cx, cy, params_source = shared.parse_video_intrinsics(
            request.form.get("camera_params"),
            width,
            height,
        )
        intrinsics = (fx, fy, cx, cy)

        shared.load_processing_models()
        with shared.inference_lock:
            mask = segmentation_for_box(image, [x1, y1, x2, y2])
        stage_images, median_depth = make_stage_frames(
            image,
            [x1, y1, x2, y2],
            mask,
            class_name,
            confidence,
            fx,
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
                "camera_params_source": params_source,
                "previews": {
                    stage: f"/api/video/jobs/{job_id}/preview/{stage}"
                    for stage in shared.STAGES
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
                median_depth,
                class_name,
                confidence,
                fx,
                intrinsics,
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
            params_source,
        )
        return jsonify(
            job_id=job_id,
            start_frame=start_frame,
            fps=info["fps"],
            total_frames=info["total_frames"],
            median_depth_m=median_depth,
            previews={
                stage: f"/api/video/jobs/{job_id}/preview/{stage}"
                for stage in shared.STAGES
            },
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


@video_routes.get("/api/video/jobs/<job_id>")
def video_job_status(job_id):
    if not valid_id(job_id):
        abort(404)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="视频任务不存在或服务器已重启。"), 404
        return jsonify(job)


@video_routes.get("/api/video/jobs/<job_id>/preview/<stage>")
def video_job_preview(job_id, stage):
    if stage not in shared.STAGES or not valid_id(job_id):
        abort(404)
    with jobs_lock:
        if job_id not in jobs:
            abort(404)
    path = shared.OUTPUT_DIR / f"video_{job_id}" / f"{stage}.jpg"
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="image/jpeg", conditional=True)


@video_routes.get("/api/video/jobs/<job_id>/video/<stage>")
def video_job_video(job_id, stage):
    if stage not in shared.STAGES or not valid_id(job_id):
        abort(404)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            abort(404)
        if job["status"] != "complete":
            return jsonify(error="视频仍在生成，请稍后重试。"), 409
    path = shared.OUTPUT_DIR / f"video_{job_id}" / f"{stage}.webm"
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="video/webm", conditional=True)


@video_routes.get("/api/video/jobs/<job_id>/velocity.csv")
def video_job_velocity_csv(job_id):
    if not valid_id(job_id):
        abort(404)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job["status"] != "complete":
            abort(404)
    path = shared.OUTPUT_DIR / f"video_{job_id}" / "velocity.csv"
    if not path.is_file():
        abort(404)
    return send_file(
        path,
        mimetype="text/csv",
        as_attachment=True,
        download_name="velocity.csv",
        conditional=True,
    )


@video_routes.errorhandler(413)
def request_too_large(_error):
    return jsonify(error="视频文件过大，最大支持 512 MB。"), 413
