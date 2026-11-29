# Dataset Preparation

This guide documents the **paired-video storage format** (`originalVideoDataset.mp4` + `maskVideoDataset.mp4`) and the official Python API / CLI (`data_processing/video_pair_to_yolo.py`) for unpacking it into a ready-to-train Ultralytics YOLO segmentation dataset.

---

## Paired Video Dataset Specification

To keep downloads fast and storage compact (~6.2 GB instead of >100 GB of uncompressed Full HD images), all **53,611** verified Indian road frames and masks are stored as two strictly 1-to-1 frame-aligned MP4 videos:

| File | Resolution | FPS | Frames | Size | Format |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`originalVideoDataset.mp4`** | `1920 × 1080` | `30.00` | `53,611` | `~5.5 GB` | Forward-facing Indian dashcam RGB footage (40 merged driving sessions across highways, urban arteries, and rural roads in sunny, cloudy, rainy, and night lighting). |
| **`maskVideoDataset.mp4`** | `1920 × 1080` | `30.00` | `53,611` | `~722 MB` | Frame-aligned binary white-on-black road masks (`255` = `road`, `0` = `background`), created and verified using **[AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)** (SAM2 temporal mask propagation). |

- **Hugging Face Dataset Hub**: [`Thippeswammy/adas-indian-road-dataset`](https://huggingface.co/datasets/Thippeswammy/adas-indian-road-dataset)
- **Dataset Creation & Auto-Labeling Pipeline**: [**AutoSegmentor**](https://github.com/thippeswammy/AutoSegmentor) ([Docs](https://thippeswammy.github.io/AutoSegmentor/) • [`pip install autosegmentor`](https://pypi.org/project/autosegmentor/))
- **Class Schema (`RoadSeg`)**: Single class (`0: road`)

---

## Creating New Road Datasets with AutoSegmentor

This dataset was built using our companion open-source auto-labeling repository **[AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)**, which combines **Meta AI's SAM2** temporal mask propagation, **CoTracker3** keypoint tracking, a **PyQt5** interactive desktop GUI, and a **DatasetManager** export toolchain.

To annotate your own raw Indian road videos into aligned mask videos or YOLO datasets:

```bash
git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
cd AutoSegmentor
python install.py
python run_main.py --demo road   # or run `python run_main.py` on your own videos
```

See the [AutoSegmentor Documentation](https://thippeswammy.github.io/AutoSegmentor/) for full setup, keyboard controls, and architecture details.

---

## Official Video-to-YOLO Conversion API & CLI (`data_processing/video_pair_to_yolo.py`)

### CLI Usage — Local Paired Videos

```bash
python data_processing/video_pair_to_yolo.py \
  --original-video /path/to/originalVideoDataset.mp4 \
  --mask-video /path/to/maskVideoDataset.mp4 \
  --output-dir dataset/indian_road_yolo \
  --train-split 0.8 --val-split 0.1 --test-split 0.1 \
  --split-mode block \
  --stride 1
```

### CLI Usage — Auto-Download from Hugging Face + Convert

```bash
python data_processing/video_pair_to_yolo.py \
  --hf-dataset-repo Thippeswammy/adas-indian-road-dataset \
  --download-dir dataset_videos \
  --output-dir dataset/indian_road_yolo \
  --train-split 0.8 --val-split 0.1 --test-split 0.1 \
  --split-mode block \
  --stride 1
```

### Python API

```python
from data_processing.video_pair_to_yolo import (
    build_from_hf,
    build_yolo_dataset_from_videos,
    mask_to_yolo_polygons,
)

# 1. Convert local paired videos
summary = build_yolo_dataset_from_videos(
    original_video="/path/to/originalVideoDataset.mp4",
    mask_video="/path/to/maskVideoDataset.mp4",
    output_dir="dataset/indian_road_yolo",
    train_split=0.8,
    val_split=0.1,
    test_split=0.1,
    split_mode="block",    # prevents consecutive 30 FPS frames leaking across splits
    stride=1,              # set stride=5 for faster 10k-frame prototyping
    resize=(854, 480),     # optional; omit for native 1920x1080
    save_masks=False,      # set True to also export PNG masks for pixel-level IoU evaluation
)
print("Generated data.yaml:", summary.data_yaml)

# 2. Or download directly from Hugging Face Dataset Hub and unpack
summary = build_from_hf(
    dataset_repo="Thippeswammy/adas-indian-road-dataset",
    download_dir="dataset_videos",
    output_dir="dataset/indian_road_yolo",
)
```

### Key Conversion Options

| Option | Default | Purpose |
| :--- | :---: | :--- |
| `--split-mode` | `block` | `block` (20 contiguous temporal blocks — prevents 30 FPS frame leakage while keeping scene diversity), `sequential`, or `random`. |
| `--stride` | `1` | Extract every *N*-th frame (`1` = all 53,611 frames; `5` = ~10,722 frames). |
| `--max-frames` | `None` | Optional cap on extracted frames (handy for smoke tests). |
| `--resize W H` | Native | Optional resize during extraction (e.g., `854 480` or `640 640`). |
| `--mask-threshold` | `127` | Thresholds grayscale MP4 mask frames cleanly to eliminate compression ringing. |
| `--morph-kernel` | `3` | Morphological open/close cleanup before contour extraction (`0` disables). |
| `--save-masks` | `False` | Also saves binary PNG masks under `<split>/masks/` for pixel-level IoU/superpixel evaluation. |

---

## Generated YOLO Dataset Directory Layout

```text
dataset/indian_road_yolo/
├── data.yaml                # Ready to pass to `training/train.py --data ...`
├── dataset_summary.json     # Exact frame counts, split ratios & resolution metadata
├── train/
│   ├── images/              # frame_000000.jpg ...
│   ├── labels/              # frame_000000.txt (normalized polygon coordinates)
│   └── masks/               # (optional, when --save-masks is enabled)
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

---

## Additional Dataset Utilities

- **IDD 20k-II Converter**: `data_processing/idd_converter/idd_dataset_segmentation.py` converts multi-class IDD polygon JSONs to YOLO format.
- **Image/Mask Augmentation Creator**: `data_processing/yolo_dataset_creator/dataset_creator_from_images.py` builds augmented YOLO sets with Gaussian/average blur and Gaussian/salt-and-pepper noise.
- **Mask Quality Verification**:
  - `data_processing/mask_helpers/check_mask_file.py --image <img> --label <txt>`
  - `data_processing/mask_helpers/yolo_format_to_mask.py --images-dir ... --labels-dir ... --output-dir ...`
