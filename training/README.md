# Training (`training/`)

This package contains the YOLOv8-Seg training entrypoint for fine-tuning drivable road segmentation models on Indian road datasets.

## Files

- [`train.py`](train.py): CLI-configurable training script built on Ultralytics `YOLO`, pre-configured with the augmentation and optimizer settings used to train `Model/RoadSeg`.

## Quickstart

### Option A: Train Directly from Paired Videos (Local or Hugging Face)

```bash
# Unpack local paired MP4 videos into YOLO train/valid/test + launch training
python training/train.py \
  --original-video /path/to/originalVideoDataset.mp4 \
  --mask-video /path/to/maskVideoDataset.mp4 \
  --dataset-out dataset/indian_road_yolo \
  --stride 1 \
  --epochs 100 --imgsz 640 --batch 32 --device 0

# Or download the dataset from Hugging Face Hub & fine-tune from the HF model
python training/train.py \
  --hf-dataset-repo Thippeswammy/adas-indian-road-dataset \
  --hf-model-repo Thippeswammy/adas-indian-road-yolov8l-seg \
  --dataset-out dataset/indian_road_yolo \
  --stride 5 --epochs 30
```

### Option B: Train from an Existing `data.yaml`

```bash
python training/train.py \
  --data dataset/indian_road_yolo/data.yaml \
  --model yolov8l-seg.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 32 \
  --device 0 \
  --name RoadSeg_v2
```

## Baseline Hyperparameters (`Model/RoadSeg`)

The published `RoadSeg` checkpoint was trained with the configuration recorded in [`../Model/RoadSeg/args.yaml`](../Model/RoadSeg/args.yaml):

| Parameter | Value |
| :--- | :--- |
| Base Weights | `yolov8l-seg.pt` |
| Image Size (`imgsz`) | `640` |
| Epochs | `100` (best Mask mAP@50 at epoch 63) |
| Batch Size | `32` |
| Optimizer | `Adam` (`lr0=0.01`, `lrf=0.01`, `momentum=0.937`, `weight_decay=0.0005`) |
| Mixed Precision (`amp`) | `True` |
| Augmentations | `hsv_h=0.015`, `hsv_s=0.1`, `hsv_v=0.1`, `translate=0.1`, `scale=0.5`, `fliplr=0.25`, `mosaic=0.04`, `erasing=0.4`, `randaugment` |
