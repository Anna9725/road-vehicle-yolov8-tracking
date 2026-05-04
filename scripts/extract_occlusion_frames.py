"""
从跟踪结果视频中截取连续 3-4 帧，用于遮挡与 ID 跳变分析。

示例：
python scripts/extract_occlusion_frames.py --source videos/line_count_result.mp4 --start_frame 120 --num_frames 4 --step 1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="videos/line_count_result.mp4")
    parser.add_argument("--start_frame", type=int, required=True, help="开始截取的帧号，从 1 开始")
    parser.add_argument("--num_frames", type=int, default=4, help="截取帧数，建议 3 或 4")
    parser.add_argument("--step", type=int, default=1, help="每隔几帧截一张")
    parser.add_argument("--output_dir", type=str, default="figures/occlusion_frames")
    args = parser.parse_args()

    source = Path(args.source)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        raise FileNotFoundError(f"找不到视频文件：{source.resolve()}")

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{source.resolve()}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频总帧数：{total_frames}")

    saved = 0
    for i in range(args.num_frames):
        frame_id = args.start_frame + i * args.step
        if frame_id > total_frames:
            print(f"帧号 {frame_id} 超过视频总帧数，跳过。")
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id - 1)
        ok, frame = cap.read()
        if not ok:
            print(f"读取第 {frame_id} 帧失败。")
            continue
        out_path = out_dir / f"occlusion_frame_{frame_id}.png"
        cv2.imwrite(str(out_path), frame)
        print(f"已保存：{out_path}")
        saved += 1

    cap.release()
    print(f"完成，共保存 {saved} 张图片。")


if __name__ == "__main__":
    main()
