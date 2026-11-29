# Training Guide

This guide covers how to reproduce the `RoadSeg` (`YOLOv8l-Seg`) training run and fine-tune new checkpoints on custom Indian road datasets.

---

## Prerequisites

- **Python**: 3.9+
- **GPU**: NVIDIA CUDA-capable GPU (16 GB+ VRAM recommended for `yolov8l-seg.pt` at `batch=32`, `imgsz=640`; reduce `--batch` to `16` or `8` on 8–12 GB GPUs)
- **Dependencies**: Installed via `pip install -r requirements.txt`

---

## Launching Training

1. Copy the template YAML and update `path` to point to your dataset root:
   ```bash
   cp configs/road_dataset.example.yaml configs/road_dataset.yaml
   ```
2. Run `training/train.py`:
   ```bash
   python training/train.py \
     --data configs/road_dataset.yaml \
     --model yolov8l-seg.pt \
     --epochs 100 \
     --imgsz 640 \
     --batch 32 \
     --workers 8 \
     --device 0 \
     --name RoadSeg_run1
   ```

Checkpoints (`best.pt`, `last.pt`), `args.yaml`, `results.csv`, and PR/F1/confusion curves will be saved under `runs/segment/RoadSeg_run1/`.

---

## Baseline Hyperparameters (`Model/RoadSeg/args.yaml`)

| Category | Parameter | Value | Rationale |
| :--- | :--- | :--- | :--- |
| **Model** | `model` | `yolov8l-seg.pt` | High-capacity segmentation backbone for complex Indian road boundaries |
| **Schedule** | `epochs` / `patience` | `100` / `100` | Full 100-epoch schedule with best checkpoint tracking |
| **Resolution** | `imgsz` / `mask_ratio` | `640` / `4` | Standard YOLOv8-Seg training resolution |
| **Batch / AMP** | `batch` / `amp` | `32` / `True` | Mixed-precision FP16 training for speed and VRAM efficiency |
| **Optimizer** | `optimizer` | `Adam` | `lr0=0.01`, `lrf=0.01`, `momentum=0.937`, `weight_decay=0.0005` |
| **Warmup** | `warmup_epochs` | `3.0` | `warmup_momentum=0.8`, `warmup_bias_lr=0.1` |
| **Validation NMS** | `iou` | `0.8` | Strict overlap threshold for segmentation masks |
| **Augmentation** | `hsv_h / hsv_s / hsv_v` | `0.015 / 0.1 / 0.1` | Mild color/lighting robustness without distorting asphalt hues |
| **Augmentation** | `fliplr / flipud` | `0.25 / 0.0` | Horizontal flips preserve road geometry; vertical flips are disabled |
| **Augmentation** | `mosaic / erasing` | `0.04 / 0.4` | Light mosaic + random erasing (`randaugment`) to simulate occlusions |

---

## Convergence Insights from `Model/RoadSeg/results.csv`

Inspecting the 100-epoch training curve (`Model/RoadSeg/results.png` and `results.csv`) reveals important engineering insights for future training iterations:

- **Peak Validation Performance**:
  - **Best Mask mAP@50–95**: `0.7221` at **Epoch 32** (lowest `val/box_loss` = `0.1993`, `val/seg_loss` = `1.0303`).
  - **Best Mask mAP@50**: `0.8389` at **Epoch 63** (Mask Precision = `0.9979`, Mask Recall = `0.7518`).
- **Late-Epoch Overfitting**: After epoch ~65, training losses continue decreasing while `val/seg_loss` and `val/cls_loss` climb and `mAP@50-95(M)` drops from `0.72` toward `0.66`.
- **Recommendation for Future Runs**:
  - Always deploy `best.pt` (selected by validation fitness), **not** `last.pt`.
  - Use `--patience 20` or cosine LR decay (`cos_lr=True`) with `AdamW` (`lr0=1e-3`) when fine-tuning on smaller domain-specific subsets.
