"""
视频多目标跟踪 + 越线计数。

核心逻辑：
1. 使用 YOLOv8 track 模式得到每个目标的 Tracking ID。
2. 计算每个检测框中心点。
3. 比较同一 ID 在相邻帧中相对于虚拟线的位置。
4. 如果中心点从线的一侧移动到另一侧，且该 ID 尚未被计数，则总数 +1。

示例：
python scripts/line_count.py --weights runs/detect/road_vehicle_yolov8s/weights/best.pt --source videos/input_video.mp4

自定义虚拟线：
python scripts/line_count.py --weights runs/detect/road_vehicle_yolov8s/weights/best.pt --source videos/input_video.mp4 --line 100 400 1100 400
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

Point = Tuple[int, int]


def point_side(point: Point, line_start: Point, line_end: Point) -> float:
    """计算点在线的哪一侧。返回值正负表示两侧，0 表示在线上。"""
    x, y = point
    x1, y1 = line_start
    x2, y2 = line_end
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


def draw_label(frame: np.ndarray, text: str, org: Point) -> None:
    """绘制带背景的文字，避免视频中文字看不清。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    cv2.rectangle(frame, (x, y - h - baseline), (x + w, y + baseline), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="runs/detect/road_vehicle_yolov8s/weights/best.pt")
    parser.add_argument("--source", type=str, default="videos/input_video.mp4")
    parser.add_argument("--output", type=str, default="videos/line_count_result.mp4")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--line", nargs=4, type=int, default=None, metavar=("x1", "y1", "x2", "y2"), help="虚拟线坐标")
    args = parser.parse_args()

    weights = Path(args.weights)
    source = Path(args.source)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not weights.exists():
        raise FileNotFoundError(f"找不到权重文件：{weights.resolve()}")
    if not source.exists():
        raise FileNotFoundError(f"找不到视频文件：{source.resolve()}")

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{source.resolve()}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 25

    if args.line is None:
        line_start = (int(width * 0.08), int(height * 0.55))
        line_end = (int(width * 0.92), int(height * 0.55))
    else:
        line_start = (args.line[0], args.line[1])
        line_end = (args.line[2], args.line[3])

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))

    model = YOLO(str(weights))

    previous_side: Dict[int, float] = {}
    counted_ids: set[int] = set()
    track_history: Dict[int, list[Point]] = {}
    total_count = 0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        results = model.track(
            frame,
            persist=True,
            tracker=args.tracker,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )

        annotated = frame.copy()
        cv2.line(annotated, line_start, line_end, (0, 255, 255), 3)
        draw_label(annotated, f"Crossing Count: {total_count}", (30, 40))
        draw_label(annotated, f"Frame: {frame_idx}", (30, 75))

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            names = results[0].names

            for box, track_id, conf, cls_id in zip(boxes, ids, confs, clss):
                x1, y1, x2, y2 = box.astype(int)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                center = (cx, cy)

                curr_side = point_side(center, line_start, line_end)
                prev_side: Optional[float] = previous_side.get(track_id)

                if prev_side is not None:
                    if prev_side * curr_side < 0 and track_id not in counted_ids:
                        total_count += 1
                        counted_ids.add(track_id)

                previous_side[track_id] = curr_side
                track_history.setdefault(track_id, []).append(center)
                track_history[track_id] = track_history[track_id][-20:]

                # 绘制框、中心点、轨迹、ID
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(annotated, center, 4, (0, 0, 255), -1)
                label = f"ID {track_id} {names.get(cls_id, cls_id)} {conf:.2f}"
                draw_label(annotated, label, (x1, max(y1 - 5, 20)))

                pts = track_history.get(track_id, [])
                for i in range(1, len(pts)):
                    cv2.line(annotated, pts[i - 1], pts[i], (255, 0, 0), 2)

        writer.write(annotated)

    cap.release()
    writer.release()
    print("越线计数完成。")
    print(f"总计数：{total_count}")
    print(f"输出视频：{output.resolve()}")


if __name__ == "__main__":
    main()
