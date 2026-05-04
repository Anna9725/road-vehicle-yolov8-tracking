"""检查 YOLO 数据集目录是否完整，并统计图片/标签数量。"""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_files(path: Path, exts: set[str]) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/road_vehicle.yaml")
    args = parser.parse_args()

    yaml_path = Path(args.data)
    if not yaml_path.exists():
        raise FileNotFoundError(f"找不到数据集配置文件：{yaml_path.resolve()}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = Path(cfg["path"])
    print(f"数据集根目录：{root.resolve()}")
    print(f"类别数量 nc：{cfg.get('nc')}")
    print(f"类别名称 names：{cfg.get('names')}")

    for split in ["train", "val", "test"]:
        img_rel = cfg.get(split)
        if not img_rel:
            continue
        img_dir = root / img_rel
        label_dir = root / img_rel.replace("images", "labels")
        img_cnt = count_files(img_dir, IMAGE_EXTS)
        label_cnt = count_files(label_dir, {".txt"})
        print(f"{split}: images={img_cnt}, labels={label_cnt}, img_dir={img_dir}, label_dir={label_dir}")

    print("\n如果 train 和 val 的图片、标签数量都大于 0，就可以开始训练。")


if __name__ == "__main__":
    main()
