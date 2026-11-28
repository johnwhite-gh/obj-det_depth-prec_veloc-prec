import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import SAM, YOLO

from YOLOWorldtest import get_classes_from_user, get_params_from_user, print_results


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


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO-World + SAM2 交互式目标分割工具")
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s-worldv2.pt",
        help="YOLO-World 模型路径或名称"
    )
    parser.add_argument(
        "--sam-model",
        type=str,
        default="sam2.1_b.pt",
        help="SAM2 模型路径或名称，例如 sam2.1_b.pt"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="图片/视频路径、摄像头索引或 RTSP 地址；不填则进入交互模式"
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="YOLO 检测类别，多个类别用英文逗号分隔"
    )
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值")
    parser.add_argument("--iou", type=float, default=0.7, help="YOLO NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO 输入尺寸")
    parser.add_argument("--device", type=str, default="0", help="推理设备：GPU 填 0，CPU 填 cpu")
    parser.add_argument("--save", action="store_true", help="保存叠加分割掩膜的结果图片")
    parser.add_argument("--show", action="store_true", help="显示叠加分割掩膜的结果")
    parser.add_argument("--interactive", action="store_true", help="进入交互式终端模式")
    return parser.parse_args()


def set_model_device(model, device, model_name):
    if device == "cpu":
        model.to("cpu")
        print(f"{model_name} 使用 CPU 推理。")
        return "cpu"

    try:
        model.to(device)
        print(f"{model_name} 使用设备 {device} 推理。")
        return device
    except Exception as error:
        print(f"{model_name} 无法使用设备 {device}，回退到 CPU：{error}")
        model.to("cpu")
        return "cpu"


def is_video_source(source):
    if isinstance(source, int):
        return True

    source_text = str(source).lower()
    if source_text.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return True
    return Path(source_text.split("?", maxsplit=1)[0]).suffix in VIDEO_EXTENSIONS


def render_segmentation(image, boxes, masks, model):
    image_height, image_width = image.shape[:2]
    binary_masks = masks.astype(bool)

    if len(binary_masks) != len(boxes):
        raise RuntimeError(
            f"SAM2 返回了 {len(binary_masks)} 个掩膜，但 YOLO 检测到 {len(boxes)} 个目标。"
        )

    clipped_masks = []
    for box, mask in zip(boxes, binary_masks):
        if mask.shape != (image_height, image_width):
            raise ValueError(
                f"SAM2 掩膜尺寸 {mask.shape} 与原图尺寸 "
                f"{(image_height, image_width)} 不一致。"
            )
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        x1 = max(0, min(x1, image_width))
        y1 = max(0, min(y1, image_height))
        x2 = max(0, min(x2, image_width))
        y2 = max(0, min(y2, image_height))
        clipped_mask = np.zeros_like(mask)
        if x1 < x2 and y1 < y2:
            clipped_mask[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
        clipped_masks.append(clipped_mask)

    rendered = image.copy()
    if clipped_masks:
        object_mask = np.logical_or.reduce(clipped_masks)
        inverted_image = cv2.bitwise_not(image)
        rendered[object_mask] = inverted_image[object_mask]

    for index, (box, mask) in enumerate(zip(boxes, clipped_masks)):
        color = COLORS[index % len(COLORS)]
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rendered, contours, -1, color, 2)

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        x1 = max(0, min(x1, image_width - 1))
        y1 = max(0, min(y1, image_height - 1))
        x2 = max(0, min(x2, image_width - 1))
        y2 = max(0, min(y2, image_height - 1))
        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)

        class_id = int(box.cls[0].cpu().numpy())
        confidence = float(box.conf[0].cpu().numpy())
        class_name = model.names.get(class_id, str(class_id))
        label = f"{class_name} {confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        text_y = max(y1, text_height + 6)
        cv2.rectangle(
            rendered,
            (x1, text_y - text_height - 6),
            (min(image_width - 1, x1 + text_width + 8), text_y + baseline + 2),
            color,
            -1
        )
        cv2.putText(
            rendered,
            label,
            (x1 + 4, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return rendered


def segment_result(sam_model, detection, yolo_model, sam_device):
    boxes = detection.boxes
    if boxes is None or len(boxes) == 0:
        print("未检测到目标，跳过 SAM2 分割。")
        return detection.orig_img.copy()

    box_prompts = boxes.xyxy.cpu().numpy().tolist()
    sam_results = sam_model.predict(
        source=detection.orig_img,
        bboxes=box_prompts,
        conf=0.0,
        device=sam_device,
        verbose=False
    )
    if not sam_results or sam_results[0].masks is None:
        raise RuntimeError("SAM2 未返回分割掩膜。")

    masks = sam_results[0].masks.data.cpu().numpy()
    return render_segmentation(detection.orig_img, boxes, masks, yolo_model)


def run_once(yolo_model, sam_model, source, classes, params, yolo_device,
             sam_device, save=False, show=False):
    if classes is not None:
        yolo_model.set_classes(classes)
        print(f"已设置检测类别：{classes}")

    print(f"开始检测与分割，source={source}，参数={params}")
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
    video_source = is_video_source(source)
    window_name = "YOLO-World + SAM2 segmentation"
    frame_index = 0

    try:
        for detection in detections:
            frame_index += 1
            print_results([detection], yolo_model)
            segmented_image = segment_result(
                sam_model, detection, yolo_model, sam_device
            )

            if save:
                output_path = Path(f"sam2_result_{frame_index:06d}.jpg")
                if not cv2.imwrite(str(output_path), segmented_image):
                    raise OSError(f"无法保存分割结果：{output_path}")
                print(f"分割结果已保存：{output_path.resolve()}")

            if show:
                cv2.imshow(window_name, segmented_image)
                key = cv2.waitKey(1 if video_source else 0) & 0xFF
                if key in (ord("q"), 27):
                    print("已停止当前输入源。")
                    break
    finally:
        detections.close()
        if show:
            cv2.destroyAllWindows()

    print(f"处理帧数：{frame_index}")
    print(f"检测与分割耗时：{time.time() - start:.3f}s")


def interactive_mode(yolo_model, sam_model, classes, params, yolo_device,
                     sam_device, save=False, show=False):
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
            print("/classes    修改 YOLO 检测类别")
            print("/params     修改 conf/iou/imgsz")
            print("/save on    开启保存分割结果")
            print("/save off   关闭保存分割结果")
            print("/show on    开启掩膜可视化")
            print("/show off   关闭掩膜可视化")
            print("/quit       退出")
            print("其他输入会被当作图片、视频、摄像头索引或 RTSP 地址。")
            continue

        if source == "/classes":
            new_classes = get_classes_from_user()
            if new_classes is not None:
                classes = new_classes
            print(f"当前类别：{classes}")
            continue

        if source == "/params":
            params = get_params_from_user()
            print(f"当前参数：{params}")
            continue

        if source == "/save" or source.startswith("/save "):
            if source == "/save":
                mode = input("on/off > ").strip().lower()
            else:
                mode = source.split()[-1].lower()
            if mode not in ("on", "off"):
                print("请输入 on 或 off。")
                continue
            save = mode == "on"
            print(f"已{'开启' if save else '关闭'}保存分割结果。")
            continue

        if source == "/show" or source.startswith("/show "):
            if source == "/show":
                mode = input("on/off > ").strip().lower()
            else:
                mode = source.split()[-1].lower()
            if mode not in ("on", "off"):
                print("请输入 on 或 off。")
                continue
            show = mode == "on"
            print(f"已{'开启' if show else '关闭'}掩膜可视化。")
            continue

        if source.isdigit():
            source = int(source)
        run_once(
            yolo_model,
            sam_model,
            source,
            classes,
            params,
            yolo_device,
            sam_device,
            save=save,
            show=show
        )


def main():
    args = parse_args()
    yolo_model = YOLO(args.model)
    sam_model = SAM(args.sam_model)
    yolo_device = set_model_device(yolo_model, args.device, "YOLO-World")
    sam_device = set_model_device(sam_model, args.device, "SAM2")

    if args.classes:
        classes = [item.strip() for item in args.classes.split(",") if item.strip()]
    else:
        classes = get_classes_from_user()

    params = {
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz
    }

    if args.source:
        source = int(args.source) if args.source.isdigit() else args.source
        run_once(
            yolo_model,
            sam_model,
            source,
            classes,
            params,
            yolo_device,
            sam_device,
            save=args.save,
            show=args.show
        )
    else:
        interactive_mode(
            yolo_model,
            sam_model,
            classes,
            params,
            yolo_device,
            sam_device,
            save=args.save,
            show=args.show
        )


if __name__ == "__main__":
    main()