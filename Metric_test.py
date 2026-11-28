import argparse
import importlib.util
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from ultralytics import SAM, YOLO

import SAM2_test as SAM2
import YOLOWorldtest as YOLO_tools


DEFAULT_METRIC3D_REPO = Path(
    "/media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/Metric3D"
)
METRIC_INPUT_SIZE = (616, 1064)
METRIC_MAX_DEPTH_METERS = 300.0
RGB_MEAN = (123.675, 116.28, 103.53)
RGB_STD = (58.395, 57.12, 57.375)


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
    parser.add_argument("--classes", default=None, help="检测类别，使用英文逗号分隔")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值")
    parser.add_argument("--iou", type=float, default=0.7, help="YOLO NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO 输入尺寸")
    parser.add_argument("--device", default="0", help="推理设备：GPU 索引（如 0）或 cpu")
    parser.add_argument(
        "--focal-length",
        type=float,
        default=1000.0,
        help="相机水平焦距 fx，单位像素；未知时默认按 Metric3D canonical 值 1000 估算"
    )
    parser.add_argument(
        "--depth-display-max",
        type=float,
        default=30.0,
        help="深度彩图显示范围上限，单位米；只影响着色，不改变深度估计"
    )
    parser.add_argument("--save", action="store_true", help="保存分割图、深度图及原始深度数组")
    parser.add_argument("--show", action="store_true", help="显示分割结果和深度图")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("metric_results"),
        help="保存结果的目录"
    )
    return parser.parse_args()


def get_metric_device(requested_device):
    if requested_device == "cpu":
        return torch.device("cpu")

    if not torch.cuda.is_available():
        print("CUDA 不可用，Metric3D 将使用 CPU 推理。")
        return torch.device("cpu")

    if requested_device.isdigit():
        device = torch.device(f"cuda:{requested_device}")
    else:
        device = torch.device(requested_device)

    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            print(f"CUDA 设备 {device.index} 不存在，Metric3D 将使用 CPU 推理。")
            return torch.device("cpu")
    return device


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


def load_metric_model(repo_path, model_name, checkpoint_path, device):
    repo_path = validate_metric3d_setup(repo_path)

    use_official_weights = checkpoint_path is None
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

    try:
        model.to(device)
    except RuntimeError as error:
        if device.type == "cpu":
            raise
        print(f"Metric3D 无法使用 {device}：{error}，改用 CPU。")
        device = torch.device("cpu")
        model.to(device)

    model.eval()
    print(f"Metric3D 模型已加载：{model_name}，设备={device}")
    return model, device


def prepare_metric_input(image_bgr, device):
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
    image_tensor = ((image_tensor - mean) / std).unsqueeze(0).to(device)
    padding = (pad_top, pad_bottom, pad_left, pad_right)
    return image_tensor, scale, padding


def predict_metric_depth(model, image_bgr, focal_length, device):
    image_tensor, resize_scale, padding = prepare_metric_input(image_bgr, device)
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


def predict_sam_masks(sam_model, detection, sam_device):
    boxes = detection.boxes
    height, width = detection.orig_img.shape[:2]
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, height, width), dtype=bool)

    sam_results = sam_model.predict(
        source=detection.orig_img,
        bboxes=boxes.xyxy.cpu().numpy().tolist(),
        conf=0.0,
        device=sam_device,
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


def make_masked_depth_visualization(depth, masks, display_max):
    height, width = depth.shape
    depth_visual = np.zeros((height, width, 3), dtype=np.uint8)
    if not masks:
        return depth_visual, np.zeros((height, width), dtype=np.float32)

    object_mask = np.logical_or.reduce(masks)
    valid_mask = (
        object_mask
        & np.isfinite(depth)
        & (depth > 0)
        & (depth <= METRIC_MAX_DEPTH_METERS)
    )
    scaled_depth = np.clip(depth / display_max, 0.0, 1.0)
    grayscale = (scaled_depth * 255).astype(np.uint8)
    color_depth = cv2.applyColorMap(grayscale, cv2.COLORMAP_TURBO)
    depth_visual[valid_mask] = color_depth[valid_mask]
    masked_depth = np.zeros((height, width), dtype=np.float32)
    masked_depth[valid_mask] = depth[valid_mask]
    return depth_visual, masked_depth


def print_depth_estimates(estimates, focal_length):
    print(f"Metric3D 深度尺度使用 fx={focal_length:.1f}px。")
    if not estimates:
        print("未检测到目标，无物体深度估计。")
        return
    print("物体深度估计（掩膜内有效像素的中位数）：")
    for estimate in estimates:
        if estimate["median_depth"] is None:
            print(
                f"  {estimate['index'] + 1}. {estimate['class_name']}: "
                "没有有效深度像素"
            )
        else:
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


def save_results(output_dir, stem, frame_index, segmentation, depth_visual, masked_depth):
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f"{stem}_{frame_index:06d}"
    segmentation_path = prefix.with_name(prefix.name + "_segmentation.jpg")
    depth_image_path = prefix.with_name(prefix.name + "_masked_depth.png")
    depth_array_path = prefix.with_name(prefix.name + "_masked_depth_m.npy")

    if not cv2.imwrite(str(segmentation_path), segmentation):
        raise OSError(f"无法保存分割结果：{segmentation_path}")
    if not cv2.imwrite(str(depth_image_path), depth_visual):
        raise OSError(f"无法保存深度彩图：{depth_image_path}")
    np.save(depth_array_path, masked_depth)
    print(f"分割结果已保存：{segmentation_path.resolve()}")
    print(f"掩膜深度彩图已保存：{depth_image_path.resolve()}")
    print(f"米制深度数组已保存：{depth_array_path.resolve()}")


def run_once(yolo_model, sam_model, metric_model, source, classes, params,
             yolo_device, sam_device, metric_device, focal_length,
             depth_display_max, save=False, show=False, output_dir=Path("metric_results")):
    if classes is not None:
        yolo_model.set_classes(classes)
        print(f"已设置检测类别：{classes}")

    print(f"开始检测、分割和深度估计，source={source}，参数={params}")
    start = time.time()
    detections = yolo_model.predict(
        source=source,
        conf=params["conf"],
        iou=params["iou"],
        imgsz=params["imgsz"],
        device=yolo_device,
        stream=True,
        verbose=False
    )
    video_source = SAM2.is_video_source(source)
    stem = output_stem(source)
    frame_index = 0
    try:
        for detection in detections:
            frame_index += 1
            YOLO_tools.print_results([detection], yolo_model)
            boxes = detection.boxes
            if boxes is None or len(boxes) == 0:
                box_items = []
            else:
                box_items = list(boxes)

            masks = predict_sam_masks(sam_model, detection, sam_device)
            clipped_masks = clip_masks_to_boxes(
                masks, box_items, detection.orig_img.shape
            )
            depth = predict_metric_depth(
                metric_model,
                detection.orig_img,
                focal_length,
                metric_device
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
            depth_visual, masked_depth = make_masked_depth_visualization(
                depth, clipped_masks, depth_display_max
            )

            if save:
                save_results(
                    output_dir,
                    stem,
                    frame_index,
                    segmentation,
                    depth_visual,
                    masked_depth
                )

            if show:
                cv2.imshow("YOLO + SAM2 segmentation and depth", segmentation)
                cv2.imshow("Metric3D masked depth (meters)", depth_visual)
                key = cv2.waitKey(1 if video_source else 0) & 0xFF
                if key in (ord("q"), 27):
                    print("已停止当前输入源。")
                    break
    finally:
        detections.close()
        if show:
            cv2.destroyAllWindows()

    print(f"处理帧数：{frame_index}")
    print(f"检测、分割和深度估计耗时：{time.time() - start:.3f}s")


def interactive_mode(yolo_model, sam_model, metric_model, classes, params,
                     yolo_device, sam_device, metric_device, focal_length,
                     depth_display_max, save=False, show=False,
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
            print("/focal         修改相机 fx（像素）")
            print("/show on|off   开启/关闭分割和深度窗口")
            print("/save on|off   开启/关闭分割图与深度图保存")
            print("/quit          退出")
            print("其他输入会被当作图片、视频、摄像头索引或 RTSP 地址。")
            continue

        if source == "/classes":
            new_classes = YOLO_tools.get_classes_from_user()
            if new_classes is not None:
                classes = new_classes
            print(f"当前类别：{classes}")
            continue
        if source == "/params":
            params = YOLO_tools.get_params_from_user()
            print(f"当前参数：{params}")
            continue
        if source == "/focal":
            focal_text = input(f"相机水平焦距 fx（像素）[{focal_length:.1f}] > ").strip()
            if focal_text:
                try:
                    new_focal_length = float(focal_text)
                except ValueError:
                    print("焦距必须是大于 0 的数字，保留原设置。")
                    continue
                if new_focal_length <= 0:
                    print("焦距必须大于 0，保留原设置。")
                    continue
                focal_length = new_focal_length
            print(f"当前 fx：{focal_length:.1f}px")
            continue

        if source == "/show" or source.startswith("/show "):
            mode = (
                input("on/off > ").strip().lower()
                if source == "/show"
                else source.split()[-1].lower()
            )
            if mode not in ("on", "off"):
                print("请输入 on 或 off。")
                continue
            show = mode == "on"
            print(f"已{'开启' if show else '关闭'}分割和深度显示。")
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
            yolo_device,
            sam_device,
            metric_device,
            focal_length,
            depth_display_max,
            save=save,
            show=show,
            output_dir=output_dir
        )


def main():
    args = parse_args()
    if args.focal_length <= 0:
        raise ValueError("--focal-length 必须大于 0。")
    if args.depth_display_max <= 0:
        raise ValueError("--depth-display-max 必须大于 0。")

    metric_repo = validate_metric3d_setup(args.metric3d_repo)
    yolo_model = YOLO(args.model)
    sam_model = SAM(args.sam_model)
    yolo_device = SAM2.set_model_device(yolo_model, args.device, "YOLO-World")
    sam_device = SAM2.set_model_device(sam_model, args.device, "SAM2")
    metric_device = get_metric_device(args.device)
    metric_model, metric_device = load_metric_model(
        metric_repo,
        args.metric_model,
        args.metric_checkpoint,
        metric_device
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
            yolo_device,
            sam_device,
            metric_device,
            args.focal_length,
            args.depth_display_max,
            save=args.save,
            show=args.show,
            output_dir=args.output_dir
        )
    else:
        interactive_mode(
            yolo_model,
            sam_model,
            metric_model,
            classes,
            params,
            yolo_device,
            sam_device,
            metric_device,
            args.focal_length,
            args.depth_display_max,
            save=args.save,
            show=args.show,
            output_dir=args.output_dir
        )


if __name__ == "__main__":
    main()
