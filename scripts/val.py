"""在验证集上评估训练好的 YOLOv8 模型。"""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="runs/detect/road_vehicle_yolov8s/weights/best.pt")
    parser.add_argument("--data", type=str, default="data/road_vehicle.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"找不到权重文件：{Path(args.weights).resolve()}")
    if not Path(args.data).exists():
        raise FileNotFoundError(f"找不到数据集 yaml：{Path(args.data).resolve()}")

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device, plots=True)

    print("验证完成。核心指标如下：")
    print(metrics)


if __name__ == "__main__":
    main()
