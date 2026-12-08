import argparse
import importlib.util
import logging
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from ultralytics import SAM, YOLO

import SAM2_test as SAM2
import YOLOWorldtest as YOLO_tools
from camera_calibration import (
    calibrate_checkerboard,
    create_intrinsics,
    intrinsics_from_lens,
    load_intrinsics,
    save_intrinsics,
    scale_intrinsics_to_image,
)
from vision_workbench.config import configure_file_logger


DEFAULT_METRIC3D_REPO = Path(
    "/media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/Metric3D"
    # "C:\\Users\\xjrblg\\coding\\Metric3D"
)
METRIC_INPUT_SIZE = (616, 1064)
METRIC_MAX_DEPTH_METERS = 300.0
RGB_MEAN = (123.675, 116.28, 103.53)
RGB_STD = (58.395, 57.12, 57.375)
logger = logging.getLogger("vision.metric")


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO-World + SAM2 + Metric3D 目标检测、分割与深度估计"
    )
    parser.add_argument("--model", default="yolov8s-worldv2.pt", help="YOLO-World 权重")
    parser.add_argument("--sam-model", default="sam2.1_b.pt", help="SAM2 权重")
    parser.add_argument(
        "--metric3d-repo",
        type=Path,
        default=DEFAULT_METRIC3D_REPO,
        help="本地 Metric3D 仓库路径"
    )
    parser.add_argument(
        "--metric-model",
        choices=(
            "metric3d_vit_small",
            "metric3d_vit_large",
            "metric3d_vit_giant2",
        ),
        default="metric3d_vit_small",
        help="Metric3D 模型名称"
    )
    parser.add_argument(
        "--metric-checkpoint",
        type=Path,
        default=None,
        help="可选的本地 Metric3D checkpoint；不填则从官方地址下载预训练权重"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="图片/视频路径、摄像头索引或 RTSP 地址；不填则进入交互模式"
    )
    parser.add_argument(
        "--camera-params",
        type=Path,
        default=None,
        help="相机参数 JSON 文件；默认读取/保存 output-dir/camera_intrinsics.json"
    )
    parser.add_argument(
        "--calibrate-dir",
        type=Path,
        default=None,
        help="包含棋盘格标定照片的目录；标定后保存相机参数并继续运行"
    )
    parser.add_argument("--chessboard-cols", type=int, default=9, help="棋盘格内角点列数")
    parser.add_argument("--chessboard-rows", type=int, default=6, help="棋盘格内角点行数")
    parser.add_argument(
        "--square-size-mm",
        type=float,
        default=None,
        help="棋盘格单个方格边长，单位毫米；与 --calibrate-dir 一起使用"
    )
    parser.add_argument("--lens-focal-mm", type=float, default=None, help="镜头实际焦距，单位毫米")
    parser.add_argument("--sensor-width-mm", type=float, default=None, help="传感器宽度，单位毫米")
    parser.add_argument("--sensor-height-mm", type=float, default=None, help="传感器高度，单位毫米")
    parser.add_argument("--image-width", type=int, default=None, help="相机输出图像宽度，像素")
    parser.add_argument("--image-height", type=int, default=None, help="相机输出图像高度，像素")
    parser.add_argument("--classes", default=None, help="检测类别，使用英文逗号分隔")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值")
    parser.add_argument("--iou", type=float, default=0.7, help="YOLO NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO 输入尺寸")
    parser.add_argument(
        "--focal-length",
        type=float,
        default=None,
        help="已知水平像素焦距 fx；不提供时使用标定参数或 Metric3D 默认值"
    )
    parser.add_argument(
        "--depth-display-max",
        type=float,
        default=30.0,
        help="深度彩图显示范围上限，单位米；只影响着色，不改变深度估计"
    )
    save_group = parser.add_mutually_exclusive_group()
    save_group.add_argument(
        "--save",
        dest="save",
        action="store_true",
        help="保存分割图、完整深度图及米制深度数组（默认）"
    )
    save_group.add_argument(
        "--no-save",
        dest="save",
        action="store_false",
        help="不保存结果"
    )
    parser.set_defaults(save=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("metric_results"),
        help="保存结果的目录"
    )
    return parser.parse_args()


def camera_params_path(args):
    if args.camera_params is not None:
        return args.camera_params.expanduser()
    return args.output_dir.expanduser() / "camera_intrinsics.json"


def build_camera_params(args):
    output_path = camera_params_path(args)
    physical_values = (
        args.lens_focal_mm,
        args.sensor_width_mm,
        args.sensor_height_mm,
        args.image_width,
        args.image_height,
    )
    has_physical_values = any(value is not None for value in physical_values)
    has_calibration = args.calibrate_dir is not None
    has_lens_specs = has_physical_values
    if has_calibration and has_lens_specs:
        raise ValueError(
            "棋盘格标定和镜头/传感器规格模式不能同时指定。"
        )
    if args.focal_length is not None and (has_calibration or has_lens_specs):
        raise ValueError(
            "--focal-length 不能与棋盘格标定或镜头/传感器规格同时使用。"
        )
    if args.square_size_mm is not None and not has_calibration:
        raise ValueError("--square-size-mm 只能与 --calibrate-dir 一起使用。")

    if has_calibration:
        if args.square_size_mm is None:
            raise ValueError("--calibrate-dir 必须同时提供 --square-size-mm。")
        params, rejected = calibrate_checkerboard(
            args.calibrate_dir,
            args.chessboard_cols,
            args.chessboard_rows,
            args.square_size_mm
        )
        save_intrinsics(output_path, params)
        print(
            f"棋盘格标定完成：使用 {params['calibration_images']} 张图片，"
            f"重投影误差={params['reprojection_error']:.4f}px"
        )
        if rejected:
            print(f"未采用图片数：{len(rejected)}")
        print(f"相机参数已保存：{output_path.resolve()}")
        return params

    if has_lens_specs:
        if any(value is None for value in physical_values):
            raise ValueError(
                "手动计算参数需要同时提供 --lens-focal-mm、--sensor-width-mm、"
                "--sensor-height-mm、--image-width 和 --image-height。"
            )
        params = intrinsics_from_lens(*physical_values)
        save_intrinsics(output_path, params)
        print(
            f"已按镜头/传感器规格计算相机参数："
            f"fx={params['fx']:.2f}px, fy={params['fy']:.2f}px"
        )
        print(f"相机参数已保存：{output_path.resolve()}")
        return params

    if args.focal_length is not None:
        params = create_intrinsics(
            args.focal_length,
            args.focal_length,
            None,
            None,
            None,
            None,
            method="manual_pixel_focal_length",
        )
        save_intrinsics(output_path, params)
        print(
            f"使用手动像素焦距 fx={args.focal_length:.2f}px；"
            f"参数已保存：{output_path.resolve()}"
        )
        return params

    if args.camera_params is not None and not output_path.is_file():
        raise FileNotFoundError(f"指定的相机参数文件不存在：{output_path}")
    if output_path.exists():
        params = load_intrinsics(output_path)
        print(f"已加载相机参数：{output_path.resolve()}")
        return params

    print(
        "没有提供相机参数，使用 Metric3D 默认 canonical 焦距 "
        "fx=1000px。可通过 /camera 标定或计算实际相机参数。"
    )
    return {
        "fx": 1000.0,
        "fy": 1000.0,
        "cx": None,
        "cy": None,
        "image_width": None,
        "image_height": None,
        "method": "metric3d_canonical_default",
    }


def validate_metric3d_setup(repo_path):
    repo_path = repo_path.expanduser().resolve()
    if not (repo_path / "hubconf.py").is_file():
        raise FileNotFoundError(f"Metric3D 仓库中没有 hubconf.py：{repo_path}")
    if (
        importlib.util.find_spec("mmcv") is None
        and importlib.util.find_spec("mmengine") is None
    ):
        raise ModuleNotFoundError(
            "Metric3D 缺少 mmcv/mmengine 依赖。请按 Metric3D/requirements_v2.txt "
            "安装 ViT 模型所需依赖后再运行。"
        )
    return repo_path


def load_metric_model(repo_path, model_name, checkpoint_path, device="cpu"):
    repo_path = validate_metric3d_setup(repo_path)

    use_official_weights = checkpoint_path is None
    logger.info("loading Metric3D model=%s", model_name)
    model = torch.hub.load(
        str(repo_path),
        model_name,
        source="local",
        pretrain=use_official_weights
    )

    if checkpoint_path is not None:
        checkpoint_path = checkpoint_path.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Metric3D checkpoint 不存在：{checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(
                "Metric3D checkpoint 必须包含 model_state_dict 键。"
            )
        load_result = model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=False
        )
        if load_result.missing_keys or load_result.unexpected_keys:
            print(
                "Checkpoint 权重键不完全匹配："
                f"missing={len(load_result.missing_keys)}, "
                f"unexpected={len(load_result.unexpected_keys)}"
            )

    model.to(device)
    configure_metric3d_device_compat(model)
    model.eval()
    print(f"Metric3D 模型已加载：{model_name}，设备={device}")
    logger.info("loaded Metric3D model=%s device=%s", model_name, device)
    return model


def configure_metric3d_device_compat(model):
    decoder = model.depth_model.decoder
    depth_regressor = decoder.depth_regressor
    min_depth = decoder.min_val
    max_depth = decoder.max_val

    def get_bins(bins_num):
        device = depth_regressor[0].weight.device
        bins = torch.linspace(
            math.log(min_depth),
            math.log(max_depth),
            bins_num,
            device=device
        )
        return torch.exp(bins)

    def create_mesh_grid(height, width, batch, device=None, set_buffer=True):
        if device is None:
            device = depth_regressor[0].weight.device
        y, x = torch.meshgrid(
            torch.arange(height, dtype=torch.float32, device=device),
            torch.arange(width, dtype=torch.float32, device=device),
            indexing="ij"
        )
        return torch.stack((x, y)).unsqueeze(0).repeat(batch, 1, 1, 1)

    decoder.get_bins = get_bins
    decoder.create_mesh_grid = create_mesh_grid


def prepare_metric_input(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    original_height, original_width = image_rgb.shape[:2]
    target_height, target_width = METRIC_INPUT_SIZE
    scale = min(target_height / original_height, target_width / original_width)
    resized_width = max(1, int(original_width * scale))
    resized_height = max(1, int(original_height * scale))
    resized = cv2.resize(
        image_rgb,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR
    )

    pad_height = target_height - resized_height
    pad_width = target_width - resized_width
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=RGB_MEAN
    )

    image_tensor = torch.from_numpy(padded.transpose(2, 0, 1).copy()).float()
    mean = torch.tensor(RGB_MEAN, dtype=torch.float32)[:, None, None]
    std = torch.tensor(RGB_STD, dtype=torch.float32)[:, None, None]
    image_tensor = ((image_tensor - mean) / std).unsqueeze(0)
    padding = (pad_top, pad_bottom, pad_left, pad_right)
    return image_tensor, scale, padding


def predict_metric_depth(model, image_bgr, focal_length):
    image_tensor, resize_scale, padding = prepare_metric_input(image_bgr)
    image_tensor = image_tensor.to(next(model.parameters()).device)
    with torch.inference_mode():
        prediction, _, _ = model.inference({"input": image_tensor})

    while prediction.ndim > 2:
        prediction = prediction[0]
    if prediction.ndim != 2:
        raise RuntimeError(
            f"Metric3D 深度输出应为二维张量，实际 shape={tuple(prediction.shape)}"
        )

    pad_top, pad_bottom, pad_left, pad_right = padding
    height, width = prediction.shape
    end_y = height - pad_bottom if pad_bottom else height
    end_x = width - pad_right if pad_right else width
    prediction = prediction[pad_top:end_y, pad_left:end_x]
    if prediction.numel() == 0:
        raise RuntimeError("Metric3D 深度输出在去除 padding 后为空。")

    original_height, original_width = image_bgr.shape[:2]
    prediction = functional.interpolate(
        prediction[None, None],
        size=(original_height, original_width),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    effective_focal_length = focal_length * resize_scale
    depth = prediction * (effective_focal_length / 1000.0)
    depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth = depth.clamp(min=0.0, max=METRIC_MAX_DEPTH_METERS)
    return depth.cpu().numpy().astype(np.float32)


def predict_sam_masks(sam_model, detection):
    boxes = detection.boxes
    height, width = detection.orig_img.shape[:2]
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, height, width), dtype=bool)

    sam_results = sam_model.predict(
        source=detection.orig_img,
        bboxes=boxes.xyxy.cpu().numpy().tolist(),
        conf=0.0,
        device="cpu",
        verbose=False
    )
    if not sam_results or sam_results[0].masks is None:
        raise RuntimeError("SAM2 未返回分割掩膜。")
    return sam_results[0].masks.data.cpu().numpy().astype(bool)


def clip_masks_to_boxes(masks, boxes, image_shape):
    height, width = image_shape[:2]
    if len(masks) != len(boxes):
        raise RuntimeError(
            f"SAM2 返回了 {len(masks)} 个掩膜，但 YOLO 检测到 {len(boxes)} 个目标。"
        )

    clipped_masks = []
    for box, mask in zip(boxes, masks):
        if mask.shape != (height, width):
            raise ValueError(
                f"SAM2 掩膜尺寸 {mask.shape} 与原图尺寸 {(height, width)} 不一致。"
            )
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        clipped = np.zeros((height, width), dtype=bool)
        if x1 < x2 and y1 < y2:
            clipped[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
        clipped_masks.append(clipped)
    return clipped_masks


def estimate_object_depths(depth, masks, boxes, model):
    estimates = []
    valid_depth = (
        np.isfinite(depth)
        & (depth > 0)
        & (depth <= METRIC_MAX_DEPTH_METERS)
    )

    for index, (box, mask) in enumerate(zip(boxes, masks)):
        values = depth[mask & valid_depth]
        class_id = int(box.cls[0].cpu().numpy())
        class_name = model.names.get(class_id, str(class_id))
        confidence = float(box.conf[0].cpu().numpy())
        if values.size:
            median_depth = float(np.median(values))
            mean_depth = float(np.mean(values))
        else:
            median_depth = None
            mean_depth = None
        estimates.append({
            "index": index,
            "class_name": class_name,
            "confidence": confidence,
            "median_depth": median_depth,
            "mean_depth": mean_depth,
            "valid_pixels": int(values.size),
        })
    return estimates


def draw_depth_estimates(image, boxes, estimates):
    rendered = image.copy()
    height, width = rendered.shape[:2]
    for box, estimate in zip(boxes, estimates):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))
        color = SAM2.COLORS[estimate["index"] % len(SAM2.COLORS)]
        if estimate["median_depth"] is None:
            label = "depth unavailable"
        else:
            label = f"median depth {estimate['median_depth']:.2f} m"

        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, text_height), baseline = cv2.getTextSize(label, font, 0.5, 1)
        text_x = min(x1 + 4, max(0, width - text_width - 8))
        text_y = max(text_height + 5, y2 - 5)
        cv2.rectangle(
            rendered,
            (text_x, text_y - text_height - 4),
            (min(width - 1, text_x + text_width + 8), min(height - 1, text_y + baseline + 2)),
            color,
            -1
        )
        cv2.putText(
            rendered,
            label,
            (text_x + 4, text_y),
            font,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )
    return rendered


def make_depth_visualization(depth, display_max):
    height, width = depth.shape
    valid_mask = np.isfinite(depth) & (depth > 0) & (depth <= METRIC_MAX_DEPTH_METERS)
    valid_depth = np.where(valid_mask, depth, 0.0).astype(np.float32)
    scaled_depth = np.clip(valid_depth / display_max, 0.0, 1.0)
    grayscale = (scaled_depth * 255).astype(np.uint8)
    color_depth = cv2.applyColorMap(grayscale, cv2.COLORMAP_TURBO)
    color_depth[~valid_mask] = 0
    return color_depth, valid_depth


def print_depth_estimates(estimates, focal_length):
    print(f"Metric3D 深度尺度使用 fx={focal_length:.1f}px。")
    logger.info(
        "depth estimates focal_length_px=%.2f object_count=%d",
        focal_length,
        len(estimates),
    )
    if not estimates:
        print("未检测到目标，无物体深度估计。")
        logger.info("no detected objects to estimate")
        return
    print("物体深度估计（掩膜内有效像素的中位数）：")
    for estimate in estimates:
        if estimate["median_depth"] is None:
            logger.info(
                "object depth unavailable class=%s confidence=%.3f valid_pixels=%d",
                estimate["class_name"],
                estimate["confidence"],
                estimate["valid_pixels"],
            )
            print(
                f"  {estimate['index'] + 1}. {estimate['class_name']}: "
                "没有有效深度像素"
            )
        else:
            logger.info(
                "object depth class=%s confidence=%.3f median_m=%.3f "
                "mean_m=%.3f valid_pixels=%d",
                estimate["class_name"],
                estimate["confidence"],
                estimate["median_depth"],
                estimate["mean_depth"],
                estimate["valid_pixels"],
            )
            print(
                f"  {estimate['index'] + 1}. {estimate['class_name']} "
                f"(YOLO conf={estimate['confidence']:.3f}): "
                f"median={estimate['median_depth']:.2f} m, "
                f"mean={estimate['mean_depth']:.2f} m, "
                f"pixels={estimate['valid_pixels']}"
            )


def output_stem(source):
    if isinstance(source, int):
        return f"camera_{source}"
    source_path = str(source).split("?", maxsplit=1)[0].rstrip("/")
    stem = Path(source_path).stem
    return stem or "stream"


def save_results(output_dir, stem, frame_index, segmentation, depth_visual, depth_map):
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f"{stem}_{frame_index:06d}"
    segmentation_path = prefix.with_name(prefix.name + "_segmentation.jpg")
    depth_image_path = prefix.with_name(prefix.name + "_depth_map.png")
    depth_array_path = prefix.with_name(prefix.name + "_depth_map_m.npy")

    if not cv2.imwrite(str(segmentation_path), segmentation):
        raise OSError(f"无法保存分割结果：{segmentation_path}")
    if not cv2.imwrite(str(depth_image_path), depth_visual):
        raise OSError(f"无法保存深度彩图：{depth_image_path}")
    np.save(depth_array_path, depth_map)
    print(f"分割结果已保存：{segmentation_path.resolve()}")
    print(f"完整深度彩图已保存：{depth_image_path.resolve()}")
    print(f"完整米制深度数组已保存：{depth_array_path.resolve()}")
    logger.info("saved result frame=%d output_dir=%s", frame_index, output_dir)


def run_once(yolo_model, sam_model, metric_model, source, classes, params,
             camera_params, depth_display_max, save=True,
             output_dir=Path("metric_results")):
    if classes is not None:
        yolo_model.set_classes(classes)
        print(f"已设置检测类别：{classes}")

    start = time.time()
    logger.info(
        "pipeline started source_type=%s parameters=%s save=%s",
        "camera" if isinstance(source, int) else "file_or_stream",
        params,
        save,
    )
    print(f"开始检测、分割和深度估计，source={source}，参数={params}")
    stem = output_stem(source)
    frame_index = 0
    aspect_ratio_warning_printed = False
    detections = None
    try:
        detections = yolo_model.predict(
            source=source,
            conf=params["conf"],
            iou=params["iou"],
            imgsz=params["imgsz"],
            device="cpu",
            stream=True,
            verbose=False
        )
        for detection in detections:
            frame_index += 1
            YOLO_tools.print_results([detection], yolo_model)
            boxes = detection.boxes
            if boxes is None or len(boxes) == 0:
                box_items = []
            else:
                box_items = list(boxes)
            logger.info(
                "frame processed frame=%d width=%d height=%d detections=%d",
                frame_index,
                detection.orig_img.shape[1],
                detection.orig_img.shape[0],
                len(box_items),
            )

            masks = predict_sam_masks(sam_model, detection)
            clipped_masks = clip_masks_to_boxes(
                masks, box_items, detection.orig_img.shape
            )
            frame_height, frame_width = detection.orig_img.shape[:2]
            camera_width = camera_params.get("image_width")
            camera_height = camera_params.get("image_height")
            if (
                not aspect_ratio_warning_printed
                and camera_width
                and camera_height
                and not math.isclose(
                    frame_width / frame_height,
                    camera_width / camera_height,
                    rel_tol=0.01
                )
            ):
                print(
                    "警告：当前图像宽高比与相机参数记录的宽高比不同；"
                    "焦距将按当前宽高比例分别缩放。"
                )
                logger.warning(
                    "frame aspect ratio differs from camera calibration; "
                    "camera=%dx%d frame=%dx%d",
                    camera_width,
                    camera_height,
                    frame_width,
                    frame_height,
                )
                aspect_ratio_warning_printed = True
            frame_intrinsics = scale_intrinsics_to_image(
                camera_params, frame_width, frame_height
            )
            focal_length = frame_intrinsics["fx"]
            depth = predict_metric_depth(
                metric_model,
                detection.orig_img,
                focal_length
            )
            estimates = estimate_object_depths(
                depth, clipped_masks, box_items, yolo_model
            )
            print_depth_estimates(estimates, focal_length)

            segmentation = SAM2.render_segmentation(
                detection.orig_img,
                box_items,
                masks,
                yolo_model
            )
            segmentation = draw_depth_estimates(
                segmentation, box_items, estimates
            )
            depth_visual, depth_map = make_depth_visualization(
                depth, depth_display_max
            )

            if save:
                save_results(
                    output_dir,
                    stem,
                    frame_index,
                    segmentation,
                    depth_visual,
                    depth_map
                )

    except Exception:
        logger.exception("pipeline failed after frame=%d", frame_index)
        raise
    finally:
        if detections is not None:
            detections.close()

    print(f"处理帧数：{frame_index}")
    print(f"检测、分割和深度估计耗时：{time.time() - start:.3f}s")
    logger.info(
        "pipeline completed frames=%d duration_seconds=%.3f",
        frame_index,
        time.time() - start,
    )


def interactive_mode(yolo_model, sam_model, metric_model, classes, params,
                     camera_params, camera_params_file, depth_display_max, save=True,
                     output_dir=Path("metric_results")):
    print("进入交互式终端模式。输入 /help 查看帮助，输入 /quit 退出。")

    while True:
        try:
            source = input("请输入图片/视频/摄像头/RTSP地址 > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("退出程序。")
            break

        if not source:
            continue
        if source == "/quit":
            print("退出程序。")
            break
        if source == "/help":
            print("可用命令：")
            print("/classes       修改 YOLO 检测类别")
            print("/params        修改 conf/iou/imgsz")
            print("/camera        棋盘格标定、按镜头参数计算、设置像素焦距或恢复默认")
            print("/save on|off   开启/关闭分割图与深度图保存")
            print("图片和深度图会保存到 metric_results/，程序不打开 GUI 窗口。")
            print("/quit          退出")
            print("其他输入会被当作图片、视频、摄像头索引或 RTSP 地址。")
            continue

        if source == "/classes":
            new_classes = YOLO_tools.get_classes_from_user()
            if new_classes is not None:
                classes = new_classes
                logger.info("updated detection prompts count=%d", len(classes))
            print(f"当前类别：{classes}")
            continue
        if source == "/params":
            params = YOLO_tools.get_params_from_user()
            logger.info("updated detection parameters=%s", params)
            print(f"当前参数：{params}")
            continue
        if source == "/camera":
            print("相机参数设置方式：")
            print("1. 使用棋盘格照片进行 OpenCV 标定")
            print("2. 根据镜头焦距、传感器尺寸和图像分辨率计算")
            print("3. 恢复 Metric3D 默认 fx=1000px")
            print("4. 手动输入像素焦距 fx")
            choice = input("请选择 [1/2/3/4] > ").strip()
            try:
                if choice == "1":
                    image_dir = input("棋盘格照片目录 > ").strip()
                    cols_text = input("棋盘格内角点列数 [9] > ").strip()
                    rows_text = input("棋盘格内角点行数 [6] > ").strip()
                    square_text = input("单个方格边长（毫米） > ").strip()
                    params, rejected = calibrate_checkerboard(
                        image_dir,
                        int(cols_text) if cols_text else 9,
                        int(rows_text) if rows_text else 6,
                        float(square_text)
                    )
                    save_intrinsics(camera_params_file, params)
                    camera_params = params
                    print(
                        f"标定成功：fx={params['fx']:.2f}px, "
                        f"fy={params['fy']:.2f}px, "
                        f"重投影误差={params['reprojection_error']:.4f}px"
                    )
                    if rejected:
                        print(f"未采用图片数：{len(rejected)}")
                    logger.info(
                        "interactive checkerboard calibration completed images=%d "
                        "rejected=%d fx=%.2f fy=%.2f reprojection_error_px=%.4f",
                        params["calibration_images"],
                        len(rejected),
                        params["fx"],
                        params["fy"],
                        params["reprojection_error"],
                    )
                elif choice == "2":
                    focal_mm = float(input("镜头实际焦距（毫米） > ").strip())
                    sensor_width_mm = float(input("传感器宽度（毫米） > ").strip())
                    sensor_height_mm = float(input("传感器高度（毫米） > ").strip())
                    image_width = int(input("相机输出图像宽度（像素） > ").strip())
                    image_height = int(input("相机输出图像高度（像素） > ").strip())
                    params = intrinsics_from_lens(
                        focal_mm,
                        sensor_width_mm,
                        sensor_height_mm,
                        image_width,
                        image_height
                    )
                    save_intrinsics(camera_params_file, params)
                    camera_params = params
                    print(
                        f"相机参数已计算：fx={camera_params['fx']:.2f}px, "
                        f"fy={camera_params['fy']:.2f}px"
                    )
                    logger.info(
                        "interactive lens parameters calculated fx=%.2f fy=%.2f",
                        params["fx"],
                        params["fy"],
                    )
                elif choice == "3":
                    if camera_params_file.exists():
                        camera_params_file.unlink()
                    camera_params = {
                        "fx": 1000.0,
                        "fy": 1000.0,
                        "cx": None,
                        "cy": None,
                        "image_width": None,
                        "image_height": None,
                        "method": "metric3d_canonical_default",
                    }
                    print("已恢复 Metric3D 默认 fx=1000px，未保存相机参数文件。")
                    logger.info("interactive camera parameters reset to fx=1000px default")
                elif choice == "4":
                    fx = float(input("水平像素焦距 fx（像素） > ").strip())
                    width = int(input("该焦距对应的图像宽度（像素） > ").strip())
                    height = int(input("该焦距对应的图像高度（像素） > ").strip())
                    params = create_intrinsics(
                        fx,
                        fx,
                        width / 2.0,
                        height / 2.0,
                        width,
                        height,
                        method="manual_pixel_focal_length",
                    )
                    save_intrinsics(camera_params_file, params)
                    camera_params = params
                    print(f"手动像素焦距已保存：fx={fx:.2f}px")
                    logger.info(
                        "interactive manual camera parameters set fx=%.2f image=%dx%d",
                        fx,
                        width,
                        height,
                    )
                else:
                    print("无效选项。")
                    continue
            except (ValueError, OSError, RuntimeError) as error:
                print(f"相机参数设置失败：{error}")
                logger.warning("interactive camera parameter update failed: %s", error)
                continue
            if choice in ("1", "2", "4"):
                print(f"相机参数已保存：{camera_params_file.resolve()}")
            continue

        if source == "/save" or source.startswith("/save "):
            mode = (
                input("on/off > ").strip().lower()
                if source == "/save"
                else source.split()[-1].lower()
            )
            if mode not in ("on", "off"):
                print("请输入 on 或 off。")
                continue
            save = mode == "on"
            logger.info("result saving %s", "enabled" if save else "disabled")
            print(f"已{'开启' if save else '关闭'}分割和深度结果保存。")
            continue

        if source.isdigit():
            source = int(source)
        run_once(
            yolo_model,
            sam_model,
            metric_model,
            source,
            classes,
            params,
            camera_params,
            depth_display_max,
            save=save,
            output_dir=output_dir
        )


def main():
    configure_file_logger("vision.metric", "metric_test.log")
    logger.info("starting Metric_test")
    args = parse_args()
    if args.depth_display_max <= 0:
        logger.error("invalid depth display maximum=%s", args.depth_display_max)
        raise ValueError("--depth-display-max 必须大于 0。")

    try:
        camera_params = build_camera_params(args)
        camera_params_file = camera_params_path(args)
        metric_repo = validate_metric3d_setup(args.metric3d_repo)
        logger.info(
            "loading YOLO-World and SAM2 model=%s sam_model=%s",
            args.model,
            args.sam_model,
        )
        yolo_model = YOLO(args.model)
        sam_model = SAM(args.sam_model)
        SAM2.set_model_device(yolo_model, "cpu", "YOLO-World")
        SAM2.set_model_device(sam_model, "cpu", "SAM2")
        metric_model = load_metric_model(
            metric_repo,
            args.metric_model,
            args.metric_checkpoint
        )
    except Exception:
        logger.exception("application initialization failed")
        raise

    logger.info(
        "application initialized camera_params_source=%s fx=%.2f",
        camera_params.get("method", "unknown"),
        camera_params["fx"],
    )

    if args.classes:
        classes = [item.strip() for item in args.classes.split(",") if item.strip()]
    else:
        classes = YOLO_tools.get_classes_from_user()
    params = {
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz
    }

    if args.source is not None:
        source = int(args.source) if args.source.isdigit() else args.source
        run_once(
            yolo_model,
            sam_model,
            metric_model,
            source,
            classes,
            params,
            camera_params,
            args.depth_display_max,
            save=args.save,
            output_dir=args.output_dir
        )
    else:
        interactive_mode(
            yolo_model,
            sam_model,
            metric_model,
            classes,
            params,
            camera_params,
            camera_params_file,
            args.depth_display_max,
            save=args.save,
            output_dir=args.output_dir
        )


if __name__ == "__main__":
    main()
