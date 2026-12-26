# Inference & Deployment

This page covers running real-time inference from **Hugging Face Hub (model-only)** or local weights, generating side-by-side ADAS demo clips, and exporting checkpoints for edge hardware.

---

## Sample ADAS Model Inference Output

https://github.com/user-attachments/assets/c799c248-3dcf-4942-b0d6-d8d7b0c3a33e

🌐 **Interactive Demo Showcase**: [GitHub Pages](https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/) • **Repo Video Asset**: [`assets/portfolio/road_segmentation_full.mp4`](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/blob/master/assets/portfolio/road_segmentation_full.mp4)

---

## Unified CLI Inference (`inference/predict_video.py`)

### 1. Run Directly from Hugging Face Hub (Model-Only, No Dataset Needed)

```bash
python inference/predict_video.py \
  --source path/to/dashcam.mp4 \
  --hf-repo Thippeswammy/adas-indian-road-yolov8l-seg \
  --resolution 854 480 \
  --conf 0.75 \
  --save outputs/road_segmented.mp4
```

### 2. Generate a Side-by-Side ADAS Inference Demo Clip (`Input | Output`)

Ideal for creating showcase clips for GitHub, Wiki, and the Hugging Face Model Card:

```bash
python inference/predict_video.py \
  --source path/to/dashcam.mp4 \
  --hf-repo Thippeswammy/adas-indian-road-yolov8l-seg \
  --resolution 854 480 \
  --conf 0.75 \
  --side-by-side \
  --max-frames 300 \
  --no-display \
  --save outputs/demo_inference.mp4
```

### 3. Dual-Model ADAS Safe-Corridor Mode

Combines `RoadSeg` with an obstacle model (e.g., `yolo11x-seg.pt`) to subtract detected vehicles and pedestrians from the drivable road mask:

```bash
python inference/predict_video.py \
  --source path/to/dashcam.mp4 \
  --road-model weights/best.pt \
  --object-model yolo11x-seg.pt \
  --resolution 854 480 \
  --conf 0.75 \
  --save outputs/adas_safe_corridor.mp4
```

### 4. Headless Batch Image Inference with SLIC Refinement

```bash
python inference/predict_video.py \
  --source path/to/test_images/ \
  --road-model weights/best.pt \
  --superpixel majority \
  --n-segments 500 \
  --no-display \
  --save outputs/refined_images/
```

### Key CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--source` | *(required)* | Video file, single image, directory of images, or webcam index (`0`). |
| `--road-model` | `weights/best.pt` | Local path to fine-tuned YOLOv8-Seg road weights. |
| `--hf-repo` | `None` | Hugging Face model repo ID to auto-download `best.pt` only (overrides `--road-model`). |
| `--object-model` | `None` | Optional secondary YOLO model for obstacle detection & safe-area subtraction. |
| `--resolution W H` | Original | Resize input frames before inference (recommended: `854 480`). |
| `--conf` | `0.75` | Confidence threshold for segmentation masks and obstacle boxes. |
| `--alpha` | `0.5` | Transparency weight for blending the green drivable road overlay. |
| `--superpixel` | `none` | Optional SLIC boundary post-processing: `none`, `majority`, or `any`. |
| `--side-by-side` | `False` | Render `Input Dashcam Frame | YOLOv8l-Seg ADAS Output` side-by-side. |
| `--max-frames` | `None` | Optional cap on processed frames (great for short demo clips). |
| `--device` | Auto | Explicit device string (`cuda`, `0`, or `cpu`). |
| `--save` | `None` | Output video path (`.mp4`) or output directory for images. |
| `--no-display` | `False` | Disable OpenCV GUI window for headless servers / SSH sessions. |

---

## Exporting for Edge ADAS Deployment (ONNX / TensorRT)

```bash
# Export to ONNX (simplified)
yolo export model=weights/best.pt format=onnx imgsz=640 simplify=True

# Export to TensorRT FP16 engine (run on target NVIDIA GPU / Jetson)
yolo export model=weights/best.pt format=engine imgsz=640 half=True
```

---

## Legacy & Desktop Packaging Scripts

Archived experimental scripts live under `inference/legacy/` (all refactored with CLI flags):
- `RoadSegmentPresentTesting.py`: Kalman filter tracking (`filterpy`) + morphological mask smoothing.
- `Road_segment_for_creating_exe_file.py`: Reference script prepared for bundling with PyInstaller.
