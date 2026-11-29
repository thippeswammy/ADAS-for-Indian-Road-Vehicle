# Architecture & Pipeline

This page describes the perception pipeline behind **ADAS for Indian Road Vehicle**, from raw dashcam frames to safe drivable corridor visualization.

---

## High-Level System Flow

```mermaid
flowchart TD
    A["Input Frame<br/>(Dashcam Video / Image / Webcam)"] --> B["Resize to Target Resolution<br/>(Recommended: 854×480)"]
    B --> C["Branch 1: RoadSeg (YOLOv8l-Seg)<br/>Single-Class Drivable Road Mask"]
    B --> D["Branch 2 (Optional): Object Model<br/>(e.g., YOLO11x-Seg / COCO Obstacles)"]
    C --> E{"Superpixel Refinement?"}
    E -- "Yes (SLIC)" --> F["Refine Road Boundaries<br/>(Majority / Any / Height-Varying)"]
    E -- "No (Real-Time)" --> G["Raw Binary Road Mask"]
    F --> H["Safe Drivable Corridor<br/>(Subtract Obstacle Regions)"]
    G --> H
    D --> H
    H --> I["Alpha-Blended ADAS Overlay +<br/>FPS / IoU / Telemetry Output"]
```

---

## Stage 1 — Drivable Road Segmentation (`RoadSeg`)

- **Backbone & Head**: Ultralytics **YOLOv8l-Seg** (CSPDarknet backbone + PANet neck + decoupled detection & prototype mask segmentation head).
- **Task**: Instance segmentation trained specifically on class `0: road` (`nc: 1`) from Indian dashcam footage.
- **Mask Rasterization**: Predicted polygon contours (`result.masks.xy`) are clamped to frame boundaries and rasterized via `cv2.fillPoly` into a binary drivable road mask.

---

## Stage 2 — Optional Dual-Model Safe Corridor Fusion

In dense Indian traffic, predicting the drivable surface alone is not enough — vehicles, two-wheelers, pedestrians, and animals occupy portions of that road.

When `--object-model` is enabled in `inference/predict_video.py` (or in the legacy `RoadSegmentWithMultiModel.py` script):

1. A secondary pre-trained model (e.g., `yolo11x-seg.pt`) detects dynamic obstacles (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`).
2. Detected obstacle regions are subtracted from the binary road mask (`apply_safe_area_subtraction`), producing a **safe drivable corridor** that visually excludes occupied areas.
3. Obstacle bounding boxes and confidence scores are rendered on top of the alpha-blended road overlay.

---

## Stage 3 — Optional Superpixel Boundary Refinement

Deep segmentation masks predicted at `640×640` can occasionally produce jagged edges along curbs, shadows, or road shoulders when upscaled. This repository implements and benchmarks superpixel post-processing (`evaluation/superpixels/`):

| Strategy | Behavior | Trade-off |
| :--- | :--- | :--- |
| **Majority Pixel (`majority`)** | Assigns a SLIC superpixel as road if ≥50% of its pixels are predicted as road (`compactness=5`). | Cleanly snaps noisy edges to real color/texture boundaries. |
| **Any Pixel (`any`)** | Marks a SLIC superpixel as road if any pixel inside it is predicted as road (`compactness=10`). | Maximizes recall; may slightly over-expand into shoulders. |
| **Height-Varying SLIC** | Allocates finer superpixels near the horizon (`0%–35%` image height) and coarser superpixels near the hood (`85%–100%`). | Matches perspective foreshortening of road geometry. |

Additional classical superpixel methods (**Felzenszwalb**, **Quickshift**, **LSC**, **SEEDS**, **CRS**) can be visually compared using `evaluation/superpixels/compare_superpixel_methods.py`.

---

## Stage 4 — Model Interpretability

To understand how the trained YOLOv8l-Seg network responds to Indian road textures, lane markings, and illumination changes, `visualization/visualize_yolov8_filters_feature_maps.py` attaches PyTorch forward hooks (`ActivationExtractor`) to inspect:

- First-layer RGB convolutional filters and deeper channel-averaged kernels
- Intermediate activation grids across backbone and neck layers
