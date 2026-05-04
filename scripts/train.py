"""
训练 YOLOv8 车辆检测模型。

示例：
python scripts/train.py --data data/road_vehicle.yaml --model yolov8s.pt --epochs 50 --batch 16 --imgsz 640 --use_swanlab
"""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/road_vehicle.yaml", help="YOLO 数据集 yaml 路径")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="预训练模型，如 yolov8n.pt/yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--optimizer", type=str, default="AdamW", choices=["SGD", "Adam", "AdamW", "auto"])
    parser.add_argument("--device", type=str, default="0", help="GPU 用 0；CPU 用 cpu")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="road_vehicle_yolov8s")
    parser.add_argument("--use_swanlab", action="store_true", help="是否启用 SwanLab 训练可视化")
    parser.add_argument("--swanlab_mode", type=str, default="cloud", choices=["cloud", "local", "disabled"])
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"找不到数据集 yaml：{data_path.resolve()}")

    model = YOLO(args.model)

    if args.use_swanlab:
        try:
            from swanlab.integration.ultralytics import add_swanlab_callback

            add_swanlab_callback(
                model,
                project="road-vehicle-yolov8-tracking",
                experiment_name=args.name,
                description="YOLOv8 vehicle detection fine-tuning on Road Vehicle Images Dataset.",
                mode=args.swanlab_mode,
            )
            print("已启用 SwanLab。若首次使用，请按终端提示登录 SwanLab。")
        except Exception as exc:
            print(f"SwanLab 启用失败，将继续普通训练。原因：{exc}")

    results = model.train(
        data=str(data_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        lr0=args.lr0,
        optimizer=args.optimizer,
        device=args.device,
        project=args.project,
        name=args.name,
        pretrained=True,
        patience=20,
        cos_lr=True,
        plots=True,
    )

    print("训练完成。")
    print(f"请查看输出目录：{Path(args.project) / args.name}")
    print(f"最佳权重通常位于：{Path(args.project) / args.name / 'weights' / 'best.pt'}")
    print(results)


if __name__ == "__main__":
    main()
