import argparse
import time

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO-World 终端交互检测工具")

    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s-worldv2.pt",
        help="模型路径或名称，如 yolov8s-worldv2.pt"
    )

    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="图片路径 / 视频路径 / 摄像头索引 / RTSP地址。不填则进入交互模式"
    )

    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="检测类别，多个类别用逗号分隔，如 person,helmet,dog"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="置信度阈值，默认 0.25"
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="NMS IoU 阈值，默认 0.7"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="输入图像尺寸，默认 640"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="推理设备，GPU填0，CPU填cpu"
    )

    parser.add_argument(
        "--save",
        action="store_true",
        help="是否保存检测结果图片"
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="是否显示带检测框和置信度的结果"
    )

    parser.add_argument(
        "--interactive",
        action="store_true",
        help="进入交互式终端输入模式"
    )

    return parser.parse_args()


def get_classes_from_user():
    print("请输入检测类别 prompt，多个类别用英文逗号分隔。")
    print("例如：person,helmet,car")
    print("直接回车则保持上一次类别不变。")

    raw = input("classes> ").strip()

    if raw == "":
        return None

    classes = [c.strip() for c in raw.split(",") if c.strip()]

    if len(classes) == 0:
        return None

    return classes


def get_params_from_user():
    print("可选参数设置，直接回车使用默认值。")

    conf = input("conf 置信度阈值 [0.25]> ").strip()
    iou = input("iou NMS阈值 [0.70]> ").strip()
    imgsz = input("imgsz 输入尺寸 [640]> ").strip()

    try:
        conf = float(conf) if conf else 0.25
    except ValueError:
        conf = 0.25

    try:
        iou = float(iou) if iou else 0.7
    except ValueError:
        iou = 0.7

    try:
        imgsz = int(imgsz) if imgsz else 640
    except ValueError:
        imgsz = 640

    return {
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz
    }


def print_results(results, model):
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        print("未检测到目标。")
        return

    print("检测结果：")
    print("-" * 60)

    for i, box in enumerate(boxes):
        cls_id = int(box.cls[0].cpu().numpy())
        conf = float(box.conf[0].cpu().numpy())
        xyxy = box.xyxy[0].cpu().numpy().astype(int)

        cls_name = model.names.get(cls_id, str(cls_id))

        print(
            f"{i + 1:>3}. "
            f"class={cls_name:<12} "
            f"conf={conf:.3f} "
            f"bbox=[{xyxy[0]}, {xyxy[1]}, {xyxy[2]}, {xyxy[3]}]"
        )

    print("-" * 60)


def run_once(model, source, classes, params, save=False, show=False):
    if classes is not None:
        model.set_classes(classes)
        print(f"已设置检测类别：{classes}")

    print(f"开始推理，source={source}，参数={params}")

    start = time.time()

    results = model.predict(
        source=source,
        conf=params["conf"],
        iou=params["iou"],
        imgsz=params["imgsz"],
        show=show,
        verbose=False
    )

    cost = time.time() - start

    print(f"推理耗时：{cost:.3f}s")
    print_results(results, model)

    if save:
        for r in results:
            save_path = r.save(filename="result.jpg")
            print(f"结果已保存：{save_path}")


def interactive_mode(model, classes, params, save=False, show=False):
    print("进入交互式终端模式。")
    print("输入 /help 查看帮助，输入 /quit 退出。")

    while True:
        try:
            source = input("请输入图片/视频/摄像头/RTSP地址 > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("退出程序。")
            break

        if source == "":
            continue

        if source == "/quit":
            print("退出程序。")
            break

        if source == "/help":
            print("可用命令：")
            print("/classes    修改检测类别")
            print("/params     修改 conf/iou/imgsz")
            print("/save on    开启保存结果")
            print("/save off   关闭保存结果")
            print("/show on    开启结果可视化")
            print("/show off   关闭结果可视化")
            print("/quit       退出")
            print("其他输入会被当作检测源：")
            print("图片：/path/to/test.jpg")
            print("摄像头：0 或 1")
            print("视频：/path/to/test.mp4")
            print("RTSP：rtsp://...")
            continue

        if source == "/classes":
            new_classes = get_classes_from_user()
            if new_classes is not None:
                classes = new_classes
                model.set_classes(classes)
                print(f"当前类别：{classes}")
            else:
                print(f"当前类别：{classes}")
            continue

        if source == "/params":
            params = get_params_from_user()
            print(f"当前参数：{params}")
            continue

        if source == "/save":
            mode = input("on/off > ").strip().lower()
            if mode == "on":
                save = True
                print("已开启保存结果。")
            elif mode == "off":
                save = False
                print("已关闭保存结果。")
            continue

        if source.startswith("/save "):
            mode = source.split()[-1].lower()
            if mode == "on":
                save = True
                print("已开启保存结果。")
            elif mode == "off":
                save = False
                print("已关闭保存结果。")
            continue

        if source == "/show":
            mode = input("on/off > ").strip().lower()
            if mode == "on":
                show = True
                print("已开启结果可视化。")
            elif mode == "off":
                show = False
                print("已关闭结果可视化。")
            continue

        if source.startswith("/show "):
            mode = source.split()[-1].lower()
            if mode == "on":
                show = True
                print("已开启结果可视化。")
            elif mode == "off":
                show = False
                print("已关闭结果可视化。")
            continue

        if source.isdigit():
            source = int(source)

        run_once(
            model=model,
            source=source,
            classes=classes,
            params=params,
            save=save,
            show=show
        )


def main():
    args = parse_args()

    model = YOLO(args.model)

    if args.device == "cpu":
        model.to("cpu")
        print("使用 CPU 推理。")
    else:
        try:
            model.to(args.device)
            print(f"使用设备 {args.device} 推理。")
        except Exception as e:
            print(f"设备 {args.device} 不可用，自动回退 CPU：{e}")
            model.to("cpu")

    if args.classes:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    else:
        classes = get_classes_from_user()

    params = {
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz
    }

    save = args.save

    if args.source:
        run_once(
            model=model,
            source=args.source,
            classes=classes,
            params=params,
            save=save,
            show=args.show
        )
    elif args.interactive:
        interactive_mode(
            model=model,
            classes=classes,
            params=params,
            save=save,
            show=args.show
        )
    else:
        # 默认也进入交互模式
        interactive_mode(
            model=model,
            classes=classes,
            params=params,
            save=save,
            show=args.show
        )


if __name__ == "__main__":
    main()
