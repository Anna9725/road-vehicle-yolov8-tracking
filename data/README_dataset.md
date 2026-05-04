# 数据集说明

本实验使用 Road Vehicle Images Dataset。

下载后请将原始文件解压到：

```text
datasets/raw/
```

然后运行：

```bash
python scripts/prepare_dataset.py --raw_dir datasets/raw --out_dir datasets/road_vehicle
```

最终训练使用的 YOLOv8 数据配置文件为：

```text
data/road_vehicle.yaml
```

如果原始数据集自带 `data.yaml`，请优先以原始类别顺序为准，避免类别编号错位。
