---
language:
  - en
license: mit
task_categories:
  - image-segmentation
pretty_name: ADAS Indian Road Paired Video Segmentation Dataset
size_categories:
  - 10K<n<100K
tags:
  - adas
  - indian-roads
  - road-segmentation
  - instance-segmentation
  - autonomous-driving
  - video-dataset
  - sam2
  - yolov8-seg
  - computer-vision
---

# ADAS Indian Road Paired Video Segmentation Dataset

A large-scale, **53,611-frame** Full HD (`1920×1080`) Indian road segmentation dataset packaged as two strictly frame-aligned MP4 video containers for fast download and compact storage.

- **Dataset Repository**: `Thippeswammy/adas-indian-road-dataset`
- **Dataset Creation Tool**: [**AutoSegmentor**](https://github.com/thippeswammy/AutoSegmentor) ([Docs](https://thippeswammy.github.io/AutoSegmentor/) • [`pip install autosegmentor`](https://pypi.org/project/autosegmentor/))
- **Pretrained Model (Model-Only Download)**: [`Thippeswammy/adas-indian-road-yolov8l-seg`](https://huggingface.co/Thippeswammy/adas-indian-road-yolov8l-seg)
- **GitHub Repository (Conversion API & Training Code)**: [thippeswammy/ADAS-for-Indian-Road-Vehicle](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle)
- **Live GitHub Wiki**: [Dataset Preparation Guide](https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle/wiki/Dataset-Preparation)
- **License**: MIT

---

## Dataset Preview Video (Original Dashcam | SAM2 Road Mask | Aligned Overlay)

<video controls autoplay muted loop playsinline width="100%" poster="assets/dataset_poster.jpg">
  <source src="assets/dataset_preview.mp4" type="video/mp4">
  Your browser does not support embedded MP4 playback.
</video>

> Sample 8-second preview extracted directly from `originalVideoDataset.mp4` and `maskVideoDataset.mp4` demonstrating 1-to-1 frame synchronization across all **53,611** frames.

---

## Why Paired MP4 Containers?

Storing **53,611** uncompressed `1920×1080` RGB images + **53,611** binary road masks as 107,222 individual files exceeds 100 GB and slows down downloads and filesystem operations. Packaging the dataset as two frame-synchronized MP4 videos reduces the total footprint to **~6.2 GB** while preserving exact 1-to-1 frame correspondence:

| File | Resolution | FPS | Frame Count | Size | Content |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `originalVideoDataset.mp4` | `1920 × 1080` | `30.00` | `53,611` | `~5.5 GB` | Forward-facing Indian dashcam RGB driving footage (40 merged driving videos across highways, urban streets, and rural roads; sunny, cloudy, rainy, and nighttime scenes). |
| `maskVideoDataset.mp4` | `1920 × 1080` | `30.00` | `53,611` | `~722 MB` | Frame-aligned binary road segmentation masks (white `255` = `road`, black `0` = `background`), generated and verified with **[AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)** (SAM2 temporal mask propagation). |

---

## How This Dataset Was Created (`AutoSegmentor`)

All 53,611 masks in this dataset were annotated and verified using our open-source auto-labeling pipeline **[AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)** ([Documentation](https://thippeswammy.github.io/AutoSegmentor/) • [PyPI](https://pypi.org/project/autosegmentor/)):

- Combines a **PyQt5 interactive desktop UI** with **SAM2** temporal mask propagation and **CoTracker3** tracking to label long driving videos with minimal manual prompts.
- Want to create or extend this dataset with your own driving videos? Clone AutoSegmentor and run the bundled road segmentation workflow:
  ```bash
  git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
  cd AutoSegmentor
  python install.py
  python run_main.py --demo road
  ```
- Or install the core engine directly via `pip install autosegmentor`.

> **Need only the trained model for inference?** Download just `best.pt` from [`Thippeswammy/adas-indian-road-yolov8l-seg`](https://huggingface.co/Thippeswammy/adas-indian-road-yolov8l-seg) without downloading the 6.2 GB video dataset.

---

## Quickstart — Download & Convert to YOLO Train/Val/Test Format

The companion repository provides a ready-to-use Python API and CLI (`data_processing/video_pair_to_yolo.py`) that downloads both videos from Hugging Face Hub, extracts frame pairs, converts white-on-black masks into normalized YOLO segmentation polygons (`.txt`), performs leakage-free temporal block splitting (`train/` 80%, `valid/` 10%, `test/` 10%), and writes a ready-to-train `data.yaml`.

### 1. Clone Companion Repo & Install Dependencies

```bash
git clone https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle.git
cd ADAS-for-Indian-Road-Vehicle
pip install -r requirements.txt
```

### 2. One-Command Download + Convert (CLI)

```bash
# Full 53,611-frame YOLO dataset (80/10/10 temporal block split)
python data_processing/video_pair_to_yolo.py \
  --hf-dataset-repo Thippeswammy/adas-indian-road-dataset \
  --download-dir dataset_videos \
  --output-dir dataset/indian_road_yolo \
  --train-split 0.8 --val-split 0.1 --test-split 0.1 \
  --split-mode block \
  --stride 1
```

> **Tip for fast prototyping:** Pass `--stride 5 --resize 854 480` to extract ~10,722 frames at `854×480` in minutes, or `--save-masks` to also save binary PNG masks for pixel-level IoU / superpixel evaluation.

### 3. Python API Usage

```python
from data_processing.video_pair_to_yolo import build_from_hf, build_yolo_dataset_from_videos

# Option A: Download from Hugging Face Hub & convert automatically
summary = build_from_hf(
    dataset_repo="Thippeswammy/adas-indian-road-dataset",
    download_dir="dataset_videos",
    output_dir="dataset/indian_road_yolo",
    train_split=0.8,
    val_split=0.1,
    test_split=0.1,
    split_mode="block",   # prevents adjacent video frames from leaking across splits
    stride=1,
    resize=(854, 480),    # optional; omit for native 1920x1080
    save_masks=False,
)
print("Ready to train with:", summary.data_yaml)

# Option B: Convert already-downloaded local MP4 videos
summary = build_yolo_dataset_from_videos(
    original_video="dataset_videos/originalVideoDataset.mp4",
    mask_video="dataset_videos/maskVideoDataset.mp4",
    output_dir="dataset/indian_road_yolo",
)
```

### 4. Train YOLOv8-Seg Immediately

```bash
python training/train.py \
  --data dataset/indian_road_yolo/data.yaml \
  --model yolov8l-seg.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 32
```

---

## Generated Output Directory Layout

```text
dataset/indian_road_yolo/
├── data.yaml                # Ready for Ultralytics YOLO training/validation
├── dataset_summary.json     # Exact frame counts, split ratios, resolution & stride metadata
├── train/
│   ├── images/              # frame_000000.jpg ...
│   ├── labels/              # frame_000000.txt (YOLO normalized polygon format)
│   └── masks/               # (optional, when --save-masks is passed)
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### Mask Decoding Notes
Because `maskVideoDataset.mp4` uses H.264/MP4 compression, pixel values near mask boundaries can exhibit slight ringing around `0` or `255`. The official converter (`mask_to_yolo_polygons`) applies grayscale thresholding (`threshold=127`), optional morphological open/close cleanup (`morph_kernel=3`), minimum contour area filtering (`min_area_ratio=0.0005`), and Douglas-Peucker polygon simplification (`epsilon_ratio=0.0015`) to produce clean, compact YOLO segmentation labels.

---

## Recommended Split Strategy

Because frames originate from continuous driving videos at 30 FPS, **random frame-level splitting can cause near-identical consecutive frames to appear in both train and validation splits**. Use `--split-mode block` (the default in `video_pair_to_yolo.py`) to assign contiguous temporal blocks across train/valid/test while still covering diverse lighting and road environments in every split.

---

## Ethical & Privacy Notes

- Footage was recorded on public Indian roads from a forward-facing dashcam for academic ADAS perception research.
- Intended strictly for research, benchmarking, and educational development — not certified for safety-critical vehicle deployment without independent validation.

---

## Citation

```bibtex
@dataset{thippeswamy2025adas_indian_road_dataset,
  author       = {Thippeswamy},
  title        = {ADAS Indian Road Paired Video Segmentation Dataset},
  year         = {2025},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/Thippeswammy/adas-indian-road-dataset}}
}
```
