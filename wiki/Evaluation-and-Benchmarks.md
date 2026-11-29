# Evaluation & Benchmarks

This page documents the quantitative evaluation methodology and benchmark results for the `RoadSeg` (`YOLOv8l-Seg`) model.

---

## 1. End-to-End Test Benchmark (854×480 Operating Point)

Evaluated across held-out Indian road test frames at **`854×480`** resolution — selected as the optimal operating point balancing real-time throughput and pixel-level segmentation fidelity:

| Metric | Score |
| :--- | :---: |
| **Mean IoU (mIoU)** | **0.8983** |
| **Precision** | **0.9692** |
| **Recall** | **0.9501** |
| **Pixel Accuracy** | **95.21%** |

---

## 2. YOLOv8l-Seg Validation Curve Summary (`Model/RoadSeg/results.csv`)

100-epoch training run on `yolov8l-seg.pt` (`imgsz=640`, `batch=32`, `Adam`, `iou=0.8`):

| Epoch | Mask Precision | Mask Recall | Mask mAP@50 | Mask mAP@50–95 | Box mAP@50 | Box mAP@50–95 | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 0.9558 | 0.7256 | 0.7465 | 0.6230 | 0.7473 | 0.7128 | Initial warmup |
| **32** | **0.9968** | **0.7514** | **0.8353** | **0.7221** | **0.8353** | **0.8170** | **Peak Mask mAP@50–95** |
| **63** | **0.9979** | **0.7518** | **0.8389** | **0.7179** | **0.8390** | **0.8248** | **Peak Mask mAP@50** |

All generated diagnostic artifacts are versioned in `Model/RoadSeg/`:
- `results.png` & `results.csv` — Loss and mAP curves across all 100 epochs
- `MaskPR_curve.png`, `MaskF1_curve.png`, `MaskP_curve.png`, `MaskR_curve.png` — Mask precision-recall and F1 curves
- `BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png` — Bounding-box curves
- `confusion_matrix.png` & `confusion_matrix_normalized.png` — `road` vs. `background` confusion matrices
- `val_batch[0-2]_labels.jpg` & `val_batch[0-2]_pred.jpg` — Visual ground truth vs. predictions

### Visual Training & Validation Diagnostics

| Training & Validation Curves | Validation Batch Predictions |
| :---: | :---: |
| ![Training Curves](https://raw.githubusercontent.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/master/Model/RoadSeg/results.png) | ![Validation Predictions](https://raw.githubusercontent.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/master/Model/RoadSeg/val_batch0_pred.jpg) |

### End-to-End Inference Demo Video

https://github.com/user-attachments/assets/c799c248-3dcf-4942-b0d6-d8d7b0c3a33e

---

## 3. Resolution vs. Speed & Hardware Telemetry

The `evaluation/resolution/` package evaluates inference across multiple resolutions (downscaling from native `1920×1080` dashcam video) while recording:
- Pixel-level **IoU** against ground-truth road masks
- End-to-end **FPS / latency** per frame
- **CPU, RAM, and GPU memory utilization** (`evaluation/monitor_system_usage.py`)

**Key Finding**: Mid-range **`854×480`** resolution retains **0.8983 Mean IoU** while significantly reducing memory footprint and inference latency compared to native 1080p frames.

---

## 4. Superpixel Boundary Ablation Studies

The `evaluation/superpixels/` suite benchmarks boundary refinement across:
- **Algorithms**: SLIC, Felzenszwalb, Quickshift, LSC, SEEDS, and CRS (`compare_superpixel_methods.py`)
- **Aggregation Rules**: Any-pixel overlap, majority-pixel voting, and perspective/height-varying superpixel density (`superpixel_segmentation_video_analysis.py`)
- **Hyperparameter Sweeps**: Varying `n_segments` and plotting IoU heatmaps, bar charts, and radar plots (`analyze_superpixel_iou.py`, `plots/`)

---

## 5. ROC & Confusion Matrix Analysis

- Run `evaluation/roc.py` to generate threshold-swept ROC curves and AUC metrics.
- Run `evaluation/confusion_matrix.py` to produce normalized confusion matrix visualizations.
