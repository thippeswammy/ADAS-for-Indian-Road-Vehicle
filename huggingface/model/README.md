---
language:
  - en
license: mit
library_name: ultralytics
pipeline_tag: image-segmentation
datasets:
  - Thippeswammy/adas-indian-road-dataset
tags:
  - adas
  - road-segmentation
  - indian-roads
  - autonomous-driving
  - yolov8
  - yolov8-seg
  - instance-segmentation
  - computer-vision
  - superpixels
model-index:
  - name: ADAS-Indian-Road-YOLOv8l-Seg (RoadSeg)
    results:
      - task:
          type: image-segmentation
          name: Road Instance Segmentation
        dataset:
          name: ADAS Indian Road Paired Video Dataset (53,611 SAM2-Annotated Frames)
          type: Thippeswammy/adas-indian-road-dataset
        metrics:
          - name: Mean IoU (854x480 Test)
            type: mean_iou
            value: 0.8983
          - name: Precision (854x480 Test)
            type: precision
            value: 0.9692
          - name: Recall (854x480 Test)
            type: recall
            value: 0.9501
          - name: Pixel Accuracy (854x480 Test)
            type: accuracy
            value: 0.9521
          - name: Mask mAP@50 (Val 640px, Epoch 63)
            type: mAP50
            value: 0.8389
          - name: Mask mAP@50-95 (Val 640px, Epoch 32)
            type: mAP50-95
            value: 0.7221
---

# ADAS Indian Road Segmentation (`YOLOv8l-Seg` / `RoadSeg`)

A fine-tuned **YOLOv8l-Seg** instance segmentation model trained specifically for **real-time drivable road segmentation on unstructured Indian roads**.

- **Model Repository**: `Thippeswammy/adas-indian-road-yolov8l-seg` *(model-only lightweight download)*
- **Paired Video Dataset**: [`Thippeswammy/adas-indian-road-dataset`](https://huggingface.co/datasets/Thippeswammy/adas-indian-road-dataset) *(53,611 aligned 1080p frames)*
- **Dataset Creation Tool**: [**AutoSegmentor**](https://github.com/thippeswammy/AutoSegmentor) ([Docs](https://thippeswammy.github.io/AutoSegmentor/) • `SAM2` + `CoTracker3` + PyQt5 UI)
- **GitHub Repository**: [thippeswammy/ADAS-for-Indian-Road-Vehicle](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle)
- **Live GitHub Wiki**: [ADAS-for-Indian-Road-Vehicle Wiki](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki)
- **Live Demo Page (GitHub Pages)**: [thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle](https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/)
- **License**: MIT (see [Ultralytics Licensing Note](#licensing-note))

---

## Model Summary

Indian roads present unstructured road edges, faded or missing lane markings, heterogeneous traffic (two-wheelers, auto-rickshaws, trucks, buses, pedestrians, animals), and rapidly shifting daylight/rain/nighttime illumination.

**`RoadSeg`** fine-tunes `yolov8l-seg.pt` on **53,611 SAM2-annotated Indian dashcam frames** (`class 0: road`). At the recommended **`854×480`** real-time operating resolution, it achieves **0.8983 Mean IoU**, **0.9692 Precision**, **0.9501 Recall**, and **95.21% Pixel Accuracy**.

---

## Model Inference Output Demo

[![ADAS Indian Road Segmentation Inference Demo](assets/portfolio/road_segmentation_full.poster.webp)](https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/)

> *Click the preview above to watch the interactive MP4 demo on [GitHub Pages](https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/), or download the MP4 clip directly: [`assets/portfolio/road_segmentation_full.mp4`](assets/portfolio/road_segmentation_full.mp4).*

- 🌐 **Interactive Demo Showcase**: [GitHub Pages](https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/) • **Direct Clip**: [`assets/portfolio/road_segmentation_full.mp4`](assets/portfolio/road_segmentation_full.mp4)
- 📊 **Training & Validation Visuals**:

| Validation Batch Inference (`val_batch0_pred.jpg`) | Training & Validation Curves (`results.png`) |
| :---: | :---: |
| ![Validation Predictions](assets/val_batch0_pred.jpg) | ![Training Curves](assets/results.png) |

| Mask Precision-Recall Curve | Normalized Confusion Matrix |
| :---: | :---: |
| ![Mask PR Curve](assets/MaskPR_curve.png) | ![Confusion Matrix](assets/confusion_matrix_normalized.png) |

> **Generate your own side-by-side inference demo clip (`Input | ADAS Output`) in one command:**
> ```bash
> python inference/predict_video.py \
>   --source path/to/dashcam.mp4 \
>   --hf-repo Thippeswammy/adas-indian-road-yolov8l-seg \
>   --resolution 854 480 \
>   --side-by-side \
>   --max-frames 300 \
>   --save outputs/demo_inference.mp4
> ```

---

## Quickstart — Model-Only Download & Inference

You do **not** need to download the 6.2 GB video dataset to run inference. Fetch only `best.pt` (~88 MB):

### Option 1: Direct Python API (`huggingface_hub` + `ultralytics`)

```bash
pip install ultralytics huggingface_hub opencv-python
```

```python
import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# 1. Download ONLY the model checkpoint from Hugging Face Hub
weights_path = hf_hub_download(
    repo_id="Thippeswammy/adas-indian-road-yolov8l-seg",
    filename="best.pt",
)

# 2. Load YOLOv8l-Seg road model
model = YOLO(weights_path)

# 3. Predict on a dashcam frame (recommended 854x480 resolution)
image = cv2.imread("indian_road_sample.jpg")
image = cv2.resize(image, (854, 480))
results = model.predict(image, conf=0.75)

# 4. Blend predicted road mask overlay
overlay = image.copy()
for result in results:
    if result.masks is not None:
        for poly in result.masks.xy:
            pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts], (0, 255, 0))

blended = cv2.addWeighted(overlay, 0.5, image, 0.5, 0)
cv2.imwrite("road_segmented.jpg", blended)
```

### Option 2: Companion Repository CLI (Single-Model or Dual-Model Safe Corridor)

```bash
git clone https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle.git
cd ADAS-for-Indian-Road-Vehicle
pip install -r requirements.txt

# Download ONLY the model weights
python hub/hf_loader.py model --output-dir weights

# Run video inference directly from Hugging Face Hub (+ optional dual-model vehicle safe-area subtraction)
python inference/predict_video.py \
  --source path/to/dashcam.mp4 \
  --hf-repo Thippeswammy/adas-indian-road-yolov8l-seg \
  --object-model yolo11x-seg.pt \
  --resolution 854 480 \
  --conf 0.75 \
  --save outputs/adas_safe_corridor.mp4
```

---

## Model Details

| Field | Specification |
| :--- | :--- |
| **Developed By** | [Thippeswamy](https://github.com/thippeswammy) |
| **Architecture** | `YOLOv8l-Seg` (Ultralytics) |
| **Classes (`nc = 1`)** | `{0: "road"}` |
| **Training Image Size** | `640 × 640` |
| **Recommended Inference Size** | `854 × 480` (optimal real-time IoU/speed balance) |
| **Training Dataset** | [`Thippeswammy/adas-indian-road-dataset`](https://huggingface.co/datasets/Thippeswammy/adas-indian-road-dataset) |
| **Checkpoint File** | `best.pt` |

---

## Training Hyperparameters (`args.yaml`)

| Hyperparameter | Value |
| :--- | :--- |
| Base Weights | `yolov8l-seg.pt` |
| Epochs | `100` |
| Image Size (`imgsz`) | `640` |
| Batch Size | `32` |
| Optimizer | `Adam` (`lr0=0.01`, `lrf=0.01`, `momentum=0.937`, `weight_decay=0.0005`) |
| Warmup | `3.0` epochs (`warmup_momentum=0.8`, `warmup_bias_lr=0.1`) |
| Mixed Precision (`amp`) | `True` |
| Validation NMS IoU | `0.8` |
| Online Augmentations | `hsv_h=0.015`, `hsv_s=0.1`, `hsv_v=0.1`, `translate=0.1`, `scale=0.5`, `fliplr=0.25`, `mosaic=0.04`, `erasing=0.4`, `randaugment` |
| Offline Augmentations | Gaussian blur, average blur, Gaussian noise, salt-and-pepper noise |

---

## Evaluation Results

### End-to-End Test Benchmark (`854×480`)

| Metric | Score |
| :--- | :---: |
| **Mean IoU (mIoU)** | **0.8983** |
| **Precision** | **0.9692** |
| **Recall** | **0.9501** |
| **Pixel Accuracy** | **95.21%** |

### Validation Metrics (`results.csv`, `640px`)

| Metric | Peak Score | Epoch |
| :--- | :---: | :---: |
| **Mask mAP@50** | **0.8389** | 63 |
| **Mask mAP@50–95** | **0.7221** | 32 |
| **Mask Precision** | **0.9979** | 63 |
| **Mask Recall** | **0.7518** | 63 |
| **Box mAP@50** | **0.8390** | 63 |
| **Box mAP@50–95** | **0.8248** | 63 |

---

## Limitations & Safety-Critical Disclaimer

- **Single-Class Output**: `RoadSeg` segments drivable `road` surfaces only; pair with an object model (e.g., `yolo11x-seg.pt`) for vehicles, pedestrians, and animals.
- **Challenging Edge Cases**: Performance may degrade under torrential monsoon downpours, dense fog, severe headlight glare, waterlogged streets, or unmarked dirt trails.
- **Camera Geometry**: Trained on forward-facing dashcam perspectives.

> **WARNING:** Provided for **research, prototyping, and educational use only**. Not certified to ISO 26262 / SOTIF automotive safety standards; must not be used as the sole perception or control system in production vehicles.

---

## Licensing Note

Repository code and documentation are under the **MIT License**. Note that the underlying `ultralytics` YOLOv8 framework is distributed under **AGPL-3.0** (or Ultralytics Enterprise licensing for commercial deployments).

---

## Citation

```bibtex
@misc{thippeswamy2025adas_indian_road_yolov8seg,
  author       = {Thippeswamy},
  title        = {ADAS Indian Road Segmentation (YOLOv8l-Seg)},
  year         = {2025},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/Thippeswammy/adas-indian-road-yolov8l-seg}}
}
```
