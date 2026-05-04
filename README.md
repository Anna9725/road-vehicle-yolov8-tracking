# 任务2：场景目标检测与视频多目标跟踪

本项目为“场景目标检测与视频多目标跟踪”课程实验代码。项目基于 Road Vehicle Images Dataset 微调训练 YOLOv8s 检测模型，并在测试视频中完成车辆检测、多目标跟踪、遮挡片段截取和越线计数。

## 1. 项目结构

```text
road-vehicle-yolov8-tracking/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── road_vehicle.yaml
│   └── README_dataset.md
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── check_dataset.py
│   ├── train.py
│   ├── val.py
│   ├── track_video.py
│   ├── line_count.py
│   └── extract_occlusion_frames.py
│
└── figures/
    ├── swanlab_train_loss.png
    ├── swanlab_val_loss.png
    ├── trainend_plots.png
    └── occlusion_frames/
```

以下目录不上传至 GitHub，需要本地自行准备或运行生成：

```text
datasets/     # 数据集
weights/      # 模型权重
videos/       # 测试视频和输出视频
runs/         # 训练与验证输出
swanlog/      # SwanLab 本地日志
```

## 2. 环境配置

建议使用 Python 3.10。

```bash
conda create -n yolov8_track python=3.10 -y
conda activate yolov8_track
pip install -r requirements.txt
```

如果依赖安装失败，可以手动安装核心包：

```bash
pip install ultralytics opencv-python pandas numpy matplotlib swanlab
```

## 3. 数据集准备

本实验使用 Kaggle 数据集：

```text
https://www.kaggle.com/datasets/ashfakyeafi/road-vehicle-images-dataset
```

下载后，将原始数据解压到：

```text
datasets/raw/
```

然后运行数据整理脚本：

```bash
python scripts/prepare_dataset.py --raw_dir datasets/raw --out_dir datasets/road_vehicle
```

整理后的数据集目录应为：

```text
datasets/road_vehicle/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

检查数据集是否正确：

```bash
python scripts/check_dataset.py --data data/road_vehicle.yaml
```

## 4. 模型训练

本实验使用 YOLOv8s 预训练权重进行微调训练。

```bash
python scripts/train.py --data data/road_vehicle.yaml --model yolov8s.pt --epochs 50 --batch 8 --imgsz 640 --lr0 0.001 --optimizer AdamW --device cpu --use_swanlab
```

训练完成后，模型权重通常保存在：

```text
runs/detect/.../weights/best.pt
```

本实验最终模型权重已单独上传至 Google Drive，见第 9 节。

## 5. 模型验证

将下载好的模型权重放入：

```text
weights/yolov8s_road_vehicle_best.pt
```

运行验证：

```bash
python scripts/val.py --weights weights/yolov8s_road_vehicle_best.pt --data data/road_vehicle.yaml --imgsz 640 --batch 16 --device cpu
```

本实验验证集结果：

```text
Precision     = 0.5589
Recall        = 0.5301
mAP@0.5       = 0.5136
mAP@0.5:0.95  = 0.3051
```

## 6. 视频多目标跟踪

将测试视频放入：

```text
videos/input_video.mp4
```

运行 ByteTrack 跟踪：

```bash
python scripts/track_video.py --weights weights/yolov8s_road_vehicle_best.pt --source videos/input_video.mp4 --tracker bytetrack.yaml --conf 0.25 --iou 0.5 --device cpu
```

如需尝试 BoT-SORT：

```bash
python scripts/track_video.py --weights weights/yolov8s_road_vehicle_best.pt --source videos/input_video.mp4 --tracker botsort.yaml --conf 0.25 --iou 0.5 --device cpu
```

## 7. 越线计数

本实验测试视频尺寸为：

```text
width = 568
height = 320
```

虚拟计数线设置为：

```text
(300, 20) to (300, 310)
```

运行越线计数：

```bash
python scripts/line_count.py --weights weights/yolov8s_road_vehicle_best.pt --source videos/input_video.mp4 --output videos/line_count_result.mp4 --line 300 20 300 310 --tracker bytetrack.yaml --conf 0.25 --iou 0.5 --device cpu
```

输出结果：

```text
videos/line_count_result.mp4
```

本实验最终统计结果：

```text
Crossing Count = 10
```

## 8. 遮挡片段截取

本实验截取第 189 至第 192 帧用于遮挡场景分析。

```bash
python scripts/extract_occlusion_frames.py --source videos/line_count_result.mp4 --start_frame 189 --num_frames 4 --step 1
```

输出图片保存在：

```text
figures/occlusion_frames/
```

## 9. 模型权重下载

训练好的模型权重不上传至 GitHub，请通过 Google Drive 下载：

```text
https://drive.google.com/file/d/17H35K70SnGU62ZEz3OjIpTd9evVdKZiL/view?usp=drive_link
```

下载后放入：

```text
weights/yolov8s_road_vehicle_best.pt
```

## 10. 复现顺序

从零开始复现实验时，按以下顺序执行：

```text
1. 创建 conda 环境并安装 requirements.txt
2. 下载 Kaggle 数据集并解压到 datasets/raw/
3. 运行 prepare_dataset.py 整理数据集
4. 运行 check_dataset.py 检查数据集
5. 运行 train.py 训练 YOLOv8s
6. 运行 val.py 验证模型
7. 将测试视频放入 videos/input_video.mp4
8. 运行 track_video.py 完成多目标跟踪
9. 运行 line_count.py 完成越线计数
10. 运行 extract_occlusion_frames.py 截取遮挡分析帧
```

## 11. GitHub Repository

```text
https://github.com/Anna9725/road-vehicle-yolov8-tracking
```

