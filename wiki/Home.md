# ADAS for Indian Road Vehicle — Project Wiki

Welcome to the technical documentation wiki for **ADAS for Indian Road Vehicle**, an open-source computer vision pipeline for real-time drivable road segmentation and safe-corridor perception on Indian roads.

---

## Live ADAS Inference Demo

https://github.com/user-attachments/assets/c799c248-3dcf-4942-b0d6-d8d7b0c3a33e

🌐 **Interactive Demo Showcase**: [GitHub Pages](https://thippeswammy.github.io/ADAS-for-Indian-Road-Vehicle/) • 🎞️ **Extended Demo & Manifest**: [`assets/portfolio/manifest.json`](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/blob/master/assets/portfolio/manifest.json) • 🤗 **Model & Dataset**: [HF Model](https://huggingface.co/Thippeswammy/adas-indian-road-yolov8l-seg) | [HF Dataset](https://huggingface.co/datasets/Thippeswammy/adas-indian-road-dataset)

---

## Why Indian Roads Require Dedicated Perception Models

Standard ADAS datasets (such as KITTI, Cityscapes, or BDD100K) assume well-marked lanes, predictable curbs, and homogeneous vehicle classes. Indian driving environments differ significantly:

1. **Unstructured Road Boundaries**: Faded or absent lane markings, uneven shoulders, gravel merges, and unpaved edges.
2. **Heterogeneous Traffic**: Two-wheelers, auto-rickshaws, buses, overloaded trucks, pedestrians, handcarts, and stray animals sharing the same corridor.
3. **Challenging Visual Conditions**: Intense glare, monsoon rain, dust, shadows under flyovers, and low-light nighttime roads.

This project addresses these challenges using a custom **YOLOv8l-Seg** road segmentation model (`RoadSeg`) trained on **53,611** Indian driving frames auto-labeled with our companion tool **[AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)** (SAM2 + CoTracker3 + PyQt5 UI), combined with optional multi-model obstacle subtraction and SLIC superpixel boundary refinement.

---

## Key Benchmark Highlights

| Benchmark | Metric | Result |
| :--- | :--- | :---: |
| **End-to-End Test (854×480)** | Mean IoU (mIoU) | **0.8983** |
| **End-to-End Test (854×480)** | Precision / Recall | **0.9692 / 0.9501** |
| **End-to-End Test (854×480)** | Pixel Accuracy | **95.21%** |
| **YOLOv8l-Seg Validation (640px)** | Peak Mask mAP@50 (Epoch 63) | **0.8389** |
| **YOLOv8l-Seg Validation (640px)** | Peak Mask mAP@50–95 (Epoch 32) | **0.7221** |

---

## Wiki Contents

| Page | What You'll Find |
| :--- | :--- |
| **[Quickstart & Download](Quickstart-and-Download)** | Installation, pretrained weight downloads, and runnable inference commands in under 5 minutes. |
| **[Architecture & Pipeline](Architecture-and-Pipeline)** | End-to-end system design, dual-model safe-area subtraction, superpixel refinement, and CNN interpretability. |
| **[Dataset Preparation](Dataset-Preparation)** | 40-video Indian road dataset stats, SAM2 annotation pipeline, YOLO format, offline augmentations, and IDD 20k-II conversion. |
| **[Training Guide](Training-Guide)** | Environment setup, exact `RoadSeg` hyperparameters, convergence analysis, and fine-tuning tips. |
| **[Inference & Deployment](Inference-and-Deployment)** | Running video/image/webcam inference, resolution tuning, ONNX/TensorRT export, and edge deployment notes. |
| **[Evaluation & Benchmarks](Evaluation-and-Benchmarks)** | Resolution vs. IoU/FPS trade-offs, superpixel ablation studies, ROC curves, and GPU telemetry. |
| **[Publishing Checklist](Publishing-Checklist)** | Step-by-step release instructions for pushing updates to GitHub, GitHub Wiki, and Hugging Face Hub. |
