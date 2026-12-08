import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parent / "log"
MAX_LOG_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 5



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


COLORS = (
    (255, 56, 56),
    (56, 255, 56),
    (56, 56, 255),
    (255, 200, 56),
    (200, 56, 255),
    (56, 200, 255),
    (255, 120, 56),
    (120, 56, 255),
)
VIDEO_EXTENSIONS = {".asf", ".avi", ".gif", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".wmv"}


DEFAULT_METRIC3D_REPO = Path(
    "/media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/Metric3D"
    # "C:\\Users\\xjrblg\\coding\\Metric3D"
)
METRIC_INPUT_SIZE = (616, 1064)
METRIC_MAX_DEPTH_METERS = 300.0
RGB_MEAN = (123.675, 116.28, 103.53)
RGB_STD = (58.395, 57.12, 57.375)

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}

def configure_file_logger(name, filename):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_path = (LOG_DIR / filename).resolve()
    if any(
        getattr(handler, "baseFilename", None) == str(log_path)
        for handler in logger.handlers
    ):
        return logger

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_path,
        maxBytes=MAX_LOG_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    return logger
