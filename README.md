# ADAS for Indian Road Vehicle

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=white)](requirements.txt)
[![YOLOv8-Seg](https://img.shields.io/badge/Model-YOLOv8l--Seg-00FFFF.svg)](Model/RoadSeg/args.yaml)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Model-RoadSeg-FFD21E.svg)](huggingface/model/README.md)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Dataset-53.6k%20Frames-FF9D00.svg)](huggingface/dataset/README.md)
[![Wiki](https://img.shields.io/badge/Docs-Live%20GitHub%20Wiki-24292F.svg?logo=github)](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki)

**Real-time drivable road segmentation and safe-corridor perception tailored for unstructured Indian driving environments.**

Built on **YOLOv8l-Seg**, this project provides an end-to-end Advanced Driver Assistance Systems (ADAS) pipeline — covering SAM2-assisted dataset creation, Indian Driving Dataset (IDD) conversion, model training, multi-model vehicle-aware safe-area inference, SLIC superpixel boundary refinement, resolution/resource benchmarking, and CNN feature-map interpretability.

[Overview](#overview) • [Architecture](#architecture) • [Dataset](#dataset) • [Installation](#installation) • [Quickstart](#quickstart) • [Results](#results) • [Repository Structure](#repository-structure) • [Wiki & Model Hub](#wiki--model-hub) • [Citation](#citation)

---

## Demo Video

https://github.com/user-attachments/assets/c799c248-3dcf-4942-b0d6-d8d7b0c3a33e

- 🌐 **Interactive Demo Showcase (GitHub Pages)**: https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/ • **Repo Clip**: [`assets/portfolio/road_segmentation_full.mp4`](assets/portfolio/road_segmentation_full.mp4)
- 🎞️ **Paired Dataset Preview (Original | SAM2 Mask | Overlay)**: [`assets/portfolio/dataset_preview.mp4`](assets/portfolio/dataset_preview.mp4) • **Portfolio Manifest**: [`assets/portfolio/manifest.json`](assets/portfolio/manifest.json)

[![Dataset Preview — Click to watch HD video](assets/portfolio/dataset_preview.poster.webp)](https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/#demos)

---

## Overview

Indian roads present unique perception challenges for conventional ADAS models: unmarked or faded lanes, heterogeneous traffic (auto-rickshaws, two-wheelers, trucks, buses, pedestrians, animals), varied road surfaces, and severe weather/lighting transitions.

This repository addresses those challenges with:

- **Dedicated Road Instance Segmentation (`RoadSeg`)**: Fine-tuned **YOLOv8l-Seg** trained on 45,000+ annotated Indian road frames across highways, urban arteries, and rural roads.
- **Dual-Model Safe Drivable Corridor**: Combines the road segmentation model with a secondary object segmentation model (e.g., `yolo11x-seg.pt`) to subtract occupied obstacle zones from the drivable road mask.
- **Superpixel Boundary Refinement**: Evaluates SLIC (majority-pixel, any-pixel, height-varying), Felzenszwalb, Quickshift, LSC, SEEDS, and CRS superpixel algorithms to sharpen road edges.
- **Real-Time Resolution Optimization**: Benchmarked across image/video resolutions — achieving **0.8983 Mean IoU** and **95.21% accuracy** at **854×480** for real-time edge/GPU deployment.
- **Model Interpretability**: Tools to inspect YOLOv8 convolutional filters and layer activations.

---

## Architecture

```mermaid
flowchart LR
    A["Dashcam Video / Image Stream"] --> B["Pre-processing & Resize<br/>(e.g., 854×480 / 640px)"]
    B --> C["YOLOv8l-Seg<br/>Road Segmentation (RoadSeg)"]
    B --> D["Optional Object Model<br/>(e.g., YOLO11x-Seg)"]
    C --> E["Optional SLIC Superpixel<br/>Boundary Refinement"]
    E --> F["Safe Drivable Corridor<br/>(Road Mask − Obstacles)"]
    D --> F
    F --> G["Blended ADAS Overlay /<br/>Video Output & Telemetry"]
```

For a deeper architectural walkthrough, see [wiki/Architecture-and-Pipeline.md](wiki/Architecture-and-Pipeline.md).

---

## Dataset

The Indian road dataset consists of **40 real-world driving videos** auto-labeled and verified using our companion annotation ecosystem **[AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)** ([Docs](https://thippeswammy.github.io/AutoSegmentor/) • [`pip install autosegmentor`](https://pypi.org/project/autosegmentor/)), which combines a PyQt5 interactive UI with **Meta AI's SAM2** temporal mask propagation and **CoTracker3**. All **53,611 frames** (`1920×1080`, `30 FPS`) are packaged as two strictly frame-aligned MP4 containers (~6.2 GB total instead of >100 GB uncompressed):

| Artifact | Specs | Description |
| :--- | :--- | :--- |
| **`originalVideoDataset.mp4`** | `1920×1080`, `30 FPS`, `53,611` frames (`~5.5 GB`) | Forward-facing Indian dashcam RGB footage across highways, urban streets, and rural roads (sunny, cloudy, rainy, nighttime). |
| **`maskVideoDataset.mp4`** | `1920×1080`, `30 FPS`, `53,611` frames (`~722 MB`) | Frame-aligned binary white-on-black road masks generated and verified via **[AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)** (SAM2 mask propagation). |

- **Create Your Own Road Dataset**: Use **[AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)** (`python run_main.py --demo road` or drop your own dashcam video into `workspace/VideoInputs/`) to auto-label new driving videos with SAM2.
- **Ready-to-Train Conversion API**: [`data_processing/video_pair_to_yolo.py`](data_processing/video_pair_to_yolo.py) downloads the paired videos from Hugging Face (or reads them locally), decodes binary masks into normalized YOLO segmentation polygons, applies leakage-free temporal-block splitting (`80%` train / `10%` valid / `10%` test), and writes `data.yaml`.
- **External Format Support**: Converter included for **IDD 20k-II** (`data_processing/idd_converter/`).

See [data_processing/README.md](data_processing/README.md), [huggingface/dataset/README.md](huggingface/dataset/README.md), and the [Live Dataset Preparation Wiki](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Dataset-Preparation).

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle.git
cd ADAS-for-Indian-Road-Vehicle
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
```

> **Tip:** For GPU acceleration, install the CUDA-matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) before or alongside `requirements.txt`.

### 3. Download Model Only (or Dataset Too) from Hugging Face Hub

Users who only need inference can download **only the pretrained `best.pt` weights** without downloading the 6.2 GB video dataset:

```bash
# Model weights ONLY (lightweight, for inference)
python hub/hf_loader.py model \
  --repo-id Thippeswammy/adas-indian-road-yolov8l-seg \
  --output-dir weights

# Paired video dataset ONLY (for training / evaluation)
python hub/hf_loader.py dataset \
  --repo-id Thippeswammy/adas-indian-road-dataset \
  --output-dir dataset_videos
```

- **Hugging Face Model Hub**: [`Thippeswammy/adas-indian-road-yolov8l-seg`](https://huggingface.co/Thippeswammy/adas-indian-road-yolov8l-seg) ([Model Card](huggingface/model/README.md))
- **Hugging Face Dataset Hub**: [`Thippeswammy/adas-indian-road-dataset`](https://huggingface.co/datasets/Thippeswammy/adas-indian-road-dataset) ([Dataset Card](huggingface/dataset/README.md))

---

## Quickstart

### 1. Run Road Segmentation Inference (Directly from Hugging Face or Local Weights)

**One-command inference pulling ONLY the model from Hugging Face + side-by-side demo output:**

```bash
python inference/predict_video.py \
  --source path/to/road_video.mp4 \
  --hf-repo Thippeswammy/adas-indian-road-yolov8l-seg \
  --resolution 854 480 \
  --conf 0.75 \
  --side-by-side \
  --save outputs/demo_inference.mp4
```

**Dual-model ADAS safe-drivable-corridor mode (road + vehicles/obstacles):**

```bash
python inference/predict_video.py \
  --source path/to/road_video.mp4 \
  --road-model weights/best.pt \
  --object-model yolo11x-seg.pt \
  --resolution 854 480 \
  --conf 0.75 \
  --save outputs/adas_safe_area.mp4
```

### 2. Build a Train/Val/Test YOLO Dataset from the Paired Videos

```bash
# From local paired MP4 videos (or pass --hf-dataset-repo Thippeswammy/adas-indian-road-dataset)
python data_processing/video_pair_to_yolo.py \
  --original-video dataset_videos/originalVideoDataset.mp4 \
  --mask-video dataset_videos/maskVideoDataset.mp4 \
  --output-dir dataset/indian_road_yolo \
  --train-split 0.8 --val-split 0.1 --test-split 0.1 \
  --split-mode block \
  --stride 1
```

### 3. Train YOLOv8-Seg

```bash
# Train using the generated data.yaml
python training/train.py \
  --data dataset/indian_road_yolo/data.yaml \
  --model yolov8l-seg.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 32 \
  --device 0
```

*(You can also pass `--original-video` + `--mask-video` or `--hf-dataset-repo` directly to `training/train.py` to unpack and train in one step.)*

### 4. Inspect Model Filters & Feature Maps

```bash
python visualization/visualize_yolov8_filters_feature_maps.py \
  --model weights/best.pt \
  --image path/to/sample_road.jpg
```

---

## Results

### End-to-End Evaluation (854×480 Test Benchmark)

| Metric | Score |
| :--- | :---: |
| **Mean IoU (mIoU)** | **0.8983** |
| **Precision** | **0.9692** |
| **Recall** | **0.9501** |
| **Pixel Accuracy** | **95.21%** |

### YOLOv8l-Seg Validation Metrics (`Model/RoadSeg/results.csv`, 100 Epochs @ 640px)

| Validation Metric | Peak Score | Epoch |
| :--- | :---: | :---: |
| **Mask mAP@50** | **0.8389** | 63 |
| **Mask mAP@50–95** | **0.7221** | 32 |
| **Mask Precision** | **0.9979** | 63 |
| **Mask Recall** | **0.7518** | 63 |
| **Box mAP@50** | **0.8390** | 63 |
| **Box mAP@50–95** | **0.8248** | 63 |

### Training Curves & Validation Predictions

| Training & Validation Curves | Validation Batch Predictions |
| :---: | :---: |
| ![Training Results](Model/RoadSeg/results.png) | ![Validation Predictions](Model/RoadSeg/val_batch0_pred.jpg) |

### Demo Video & GitHub Pages Showcase

- 🌐 **Live GitHub Pages Site**: https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/ ([`docs/index.html`](docs/index.html))
- 🎬 **Repo Demo Clips**: [`assets/portfolio/road_segmentation_full.mp4`](assets/portfolio/road_segmentation_full.mp4) • [`assets/portfolio/dataset_preview.mp4`](assets/portfolio/dataset_preview.mp4)

---

## Repository Structure

```text
ADAS-for-Indian-Road-Vehicle/
├── README.md                        # Project overview & quickstart
├── CONTRIBUTING.md                  # Contribution guidelines
├── LICENSE                          # MIT License
├── requirements.txt                 # Python dependencies
├── configs/
│   └── road_dataset.example.yaml    # Example YOLO segmentation dataset config
├── hub/                             # Hugging Face Hub model-only & dataset download API/CLI
│   ├── README.md
│   └── hf_loader.py                 # download_model() & download_dataset()
├── training/                        # Model training pipeline
│   ├── README.md
│   └── train.py                     # CLI YOLOv8-Seg training script (supports HF & paired videos)
├── inference/                       # Real-time inference & ADAS pipeline
│   ├── README.md
│   ├── predict_video.py             # Unified single/dual-model + HF + side-by-side demo CLI
│   └── legacy/                      # Original experimental scripts & PyInstaller helper
├── data_processing/                 # Dataset creation, conversion & mask verification
│   ├── README.md
│   ├── video_pair_to_yolo.py        # Paired RGB+mask MP4 -> YOLO train/val/test + data.yaml API/CLI
│   ├── yolo_dataset_creator/        # Video/image -> augmented YOLO segmentation dataset
│   ├── idd_converter/               # IDD 20k-II polygon JSON -> YOLO format converter
│   └── mask_helpers/                # Mask overlay checker & polygon-to-mask converter
├── evaluation/                      # IoU, resolution, superpixel, ROC & resource benchmarks
│   ├── README.md
│   ├── resolution/                  # Multi-resolution IoU & FPS/memory scripts + plots
│   ├── superpixels/                 # SLIC/Felzenszwalb/Quickshift/LSC/SEEDS/CRS evaluation
│   ├── comparison/                  # Visual side-by-side comparison scripts
│   ├── roc.py                       # ROC curve generation
│   ├── confusion_matrix.py          # Confusion matrix visualization
│   └── monitor_system_usage.py      # CPU, RAM, and GPU telemetry monitor
├── visualization/                   # Model interpretability tools
│   ├── README.md
│   ├── visualize_yolov8_filters_feature_maps.py
│   └── visualize_yolov8_filters_feature_maps_2.py
├── utils/                           # General media & hardware utilities
│   ├── README.md
│   ├── video2images.py              # Parallel video frame extraction
│   ├── images2video.py              # Batch image-to-video rendering
│   ├── images_resize.py             # Multi-threaded image resizing
│   ├── image_copier.py              # Parallel dataset file copying
│   ├── image_overlay_processor.py   # Batch mask overlay rendering
│   ├── model_info.py                # YOLOv8 layer/parameter summary export
│   └── gpu_memory_utilization.py    # Real-time CUDA/OpenCL GPU memory logger
├── Model/RoadSeg/                   # Saved training logs, args.yaml, PR/F1 curves & plots
├── wiki/                            # Mirrored GitHub Wiki pages (live on GitHub Wiki tab)
└── huggingface/                     # Ready-to-publish Hugging Face Model & Dataset Cards
    ├── model/README.md              # HF Model Card (Thippeswammy/adas-indian-road-yolov8l-seg)
    └── dataset/README.md            # HF Dataset Card (Thippeswammy/adas-indian-road-dataset)
```

---

## Wiki & Model Hub

### Live GitHub Wiki

Full technical documentation is published on the **[Live GitHub Wiki](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki)** (with `_Sidebar.md` and `_Footer.md` rendered automatically across every page; source Markdown mirrored in [`wiki/`](wiki/Home.md)):

- **Wiki Home**: https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki
- **Quickstart & Download**: https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Quickstart-and-Download
- **Architecture & Pipeline**: https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Architecture-and-Pipeline
- **Dataset Preparation**: https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Dataset-Preparation
- **Training Guide**: https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Training-Guide
- **Inference & Deployment**: https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Inference-and-Deployment
- **Evaluation & Benchmarks**: https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Evaluation-and-Benchmarks
- **Publishing Checklist**: https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Publishing-Checklist

### Hugging Face Model & Dataset Cards

- **Model Card (Model-Only Download)**: [huggingface/model/README.md](huggingface/model/README.md) — Target repo `Thippeswammy/adas-indian-road-yolov8l-seg` with YAML frontmatter, `model-index` metrics, demo inference visuals, and `download_model()` quickstart.
- **Dataset Card (Paired Video Dataset)**: [huggingface/dataset/README.md](huggingface/dataset/README.md) — Target repo `Thippeswammy/adas-indian-road-dataset` documenting `originalVideoDataset.mp4` + `maskVideoDataset.mp4` (53,611 frames) and the YOLO conversion API.

---

## Contributing

Contributions, bug reports, and benchmark submissions on additional Indian road datasets are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

---

## Citation

If you use this repository or the trained `RoadSeg` weights in your research or ADAS project, please cite:

```bibtex
@software{thippeswamy2025adas_indian_road,
  author       = {Thippeswamy},
  title        = {ADAS for Indian Road Vehicle: YOLOv8-Seg Road Segmentation and Safe-Corridor Pipeline},
  year         = {2025},
  publisher    = {GitHub},
  url          = {https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle}
}
```

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

> **Note on Dependencies:** Ultralytics YOLO is distributed under AGPL-3.0 / Enterprise licensing. Verify dependency license terms before commercial deployment.

---

## Contact

- **Author**: Thippeswamy
- **Email**: [thippeswamy636408@gmail.com](mailto:thippeswamy636408@gmail.com)
- **GitHub**: [@thippeswammy](https://github.com/thippeswammy)
