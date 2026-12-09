import argparse
import logging
import os
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from flask import Flask, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

import camera_routes, image_routes, video_routes, shared
from config import (
    WORKBENCH_DIR, LOG_DIR, OUTPUT_DIR,
    MAX_IMAGE_REQUEST_BYTES, MAX_VIDEO_BYTES,
    YOLO_WEIGHT_PATH, SAM_WEIGHT_PATH, DEFAULT_METRIC3D_REPO
    )

app = Flask(__name__, template_folder=str(WORKBENCH_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_BYTES
app.config["WORKBENCH_OUTPUT"] = OUTPUT_DIR

app.logger.setLevel(logging.INFO)
app.logger.propagate = False
app.logger.handlers.clear()
handler = RotatingFileHandler(
    LOG_DIR / "web_app.log",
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
app.logger.addHandler(handler)
video_logger = logging.getLogger("vision.unified.video")
video_logger.setLevel(logging.INFO)
video_logger.propagate = False
video_logger.handlers.clear()
video_logger.addHandler(handler)

app.register_blueprint(image_routes.image_routes)
app.register_blueprint(video_routes.video_routes)
app.register_blueprint(camera_routes.camera_routes)


@app.before_request
def start_request_timer():
    g.request_started_at = time.perf_counter()
    video_upload_endpoints = {
        "video.video_info",
        "video.start_video_job",
    }
    if (
        request.endpoint not in video_upload_endpoints
        and request.content_length is not None
        and request.content_length > MAX_IMAGE_REQUEST_BYTES
    ):
        return jsonify(error="图片和相机标定请求最大支持 25 MB。"), 413


@app.after_request
def log_request(response):
    elapsed_ms = (time.perf_counter() - g.request_started_at) * 1000
    app.logger.info(
        "request method=%s endpoint=%s status=%s duration_ms=%.1f",
        request.method,
        request.endpoint or "unknown",
        response.status_code,
        elapsed_ms,
    )
    return response


@app.get("/")
def home():
    return render_template("index.html")


@app.errorhandler(413)
def request_too_large(_error):
    app.logger.warning(
        "request rejected: payload exceeds %d bytes",
        app.config["MAX_CONTENT_LENGTH"],
    )
    return jsonify(error="视频最大支持 512 MB；图片和相机标定请求最大支持 25 MB。"), 413


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        return error
    app.logger.exception(
        "unhandled request error method=%s endpoint=%s",
        request.method,
        request.endpoint or "unknown",
    )
    return jsonify(error="服务器处理失败，请查看 vision_workbench/log/web_app.log。"), 500


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO-World + SAM2 + Metric3D 图像、视频与相机工作台"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--model", default=str(YOLO_WEIGHT_PATH))
    parser.add_argument("--sam-model", default=str(SAM_WEIGHT_PATH))
    parser.add_argument(
        "--metric3d-repo",
        type=Path,
        default=Path(os.environ.get("METRIC3D_REPO", DEFAULT_METRIC3D_REPO)),
    )
    parser.add_argument("--metric-model", default="metric3d_vit_small")
    parser.add_argument("--metric-checkpoint", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    shared.update_settings(
        {
            "model": args.model,
            "sam_model": args.sam_model,
            "metric3d_repo": args.metric3d_repo,
            "metric_model": args.metric_model,
            "metric_checkpoint": args.metric_checkpoint,
        }
    )
    app.logger.info(
        "starting unified web app host=%s port=%d model=%s sam_model=%s "
        "metric_model=%s device=%s",
        args.host,
        args.port,
        args.model,
        args.sam_model,
        args.metric_model,
        shared.INFERENCE_DEVICE,
    )
    app.run(host=args.host, port=args.port, threaded=True)
