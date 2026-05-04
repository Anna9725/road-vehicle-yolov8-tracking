"""
使用训练好的 YOLOv8 权重对视频做多目标跟踪。
输出结果会保存到 runs/track/track_result 下。

示例：
python scripts/track_video.py --weights runs/detect/road_vehicle_yolov8s/weights/best.pt --source videos/input_video.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="runs/detect/road_vehicle_yolov8s/weights/best.pt")
    parser.add_argument("--source", type=str, default="videos/input_video.mp4")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/track")
    parser.add_argument("--name", type=str, default="track_result")
    args = parser.parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"找不到权重文件：{Path(args.weights).resolve()}")
    if not Path(args.source).exists():
        raise FileNotFoundError(f"找不到视频文件：{Path(args.source).resolve()}")

    model = YOLO(args.weights)
    model.track(
        source=args.source,
        tracker=args.tracker,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        show=False,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    print("视频跟踪完成。")
    print(f"请查看输出目录：{Path(args.project) / args.name}")


if __name__ == "__main__":
    main()
