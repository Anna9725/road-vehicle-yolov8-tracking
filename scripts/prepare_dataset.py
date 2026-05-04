"""
将 Kaggle 下载后的 Road Vehicle Images Dataset 整理成 YOLOv8 标准目录。

推荐用法：
python scripts/prepare_dataset.py --raw_dir datasets/raw --out_dir datasets/road_vehicle

脚本会优先寻找 raw_dir 里的 train/valid/test 或 train/val/test 结构，
并复制 images 与 labels 到标准目录：

datasets/road_vehicle/
├── images/train
├── images/val
├── images/test     可选
├── labels/train
├── labels/val
└── labels/test     可选
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_split_dir(raw_dir: Path, split_names: list[str]) -> Optional[Path]:
    """递归寻找包含 images 和 labels 的 split 文件夹。"""
    candidates = []
    for p in raw_dir.rglob("*"):
        if not p.is_dir():
            continue
        if p.name.lower() in split_names:
            img_dir = p / "images"
            label_dir = p / "labels"
            if img_dir.exists() and label_dir.exists():
                candidates.append(p)
    if candidates:
        # 选路径最短的，通常是最外层正式 split 目录
        return sorted(candidates, key=lambda x: len(str(x)))[0]
    return None


def copy_split(src_split_dir: Path, out_dir: Path, dst_split_name: str) -> tuple[int, int]:
    src_images = src_split_dir / "images"
    src_labels = src_split_dir / "labels"
    dst_images = out_dir / "images" / dst_split_name
    dst_labels = out_dir / "labels" / dst_split_name
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    image_cnt = 0
    label_cnt = 0

    for img in src_images.rglob("*"):
        if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
            shutil.copy2(img, dst_images / img.name)
            image_cnt += 1

    for lab in src_labels.rglob("*.txt"):
        if lab.is_file():
            shutil.copy2(lab, dst_labels / lab.name)
            label_cnt += 1

    return image_cnt, label_cnt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="datasets/raw", help="Kaggle 解压后的原始目录")
    parser.add_argument("--out_dir", type=str, default="datasets/road_vehicle", help="整理后的 YOLOv8 数据目录")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    if not raw_dir.exists():
        raise FileNotFoundError(f"找不到原始数据目录：{raw_dir.resolve()}")

    split_mapping = {
        "train": ["train", "training"],
        "val": ["val", "valid", "validation"],
        "test": ["test", "testing"],
    }

    print(f"原始数据目录：{raw_dir.resolve()}")
    print(f"输出数据目录：{out_dir.resolve()}")

    found_any = False
    for dst_split, src_names in split_mapping.items():
        split_dir = find_split_dir(raw_dir, src_names)
        if split_dir is None:
            print(f"未找到 {dst_split} split，跳过。")
            continue
        found_any = True
        image_cnt, label_cnt = copy_split(split_dir, out_dir, dst_split)
        print(f"{dst_split}: 来源={split_dir}，图片={image_cnt}，标签={label_cnt}")

    if not found_any:
        raise RuntimeError(
            "没有找到标准 YOLO split 目录。请检查 Kaggle 解压后是否存在 train/valid/test 下的 images 和 labels。"
        )

    print("\n整理完成。请检查 data/road_vehicle.yaml 中的 path 是否指向 datasets/road_vehicle。")


if __name__ == "__main__":
    main()
