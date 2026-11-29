# Hugging Face Hub Loaders (`hub/`)

Lightweight download utilities allowing users to fetch **only the model weights**, **only the paired video dataset**, or **both** directly from Hugging Face Hub.

## CLI Usage

### Download Only the Pretrained Model (`best.pt`)

```bash
python hub/hf_loader.py model \
  --repo-id Thippeswammy/adas-indian-road-yolov8l-seg \
  --output-dir weights
```

### Download Only the Paired Video Dataset (`originalVideoDataset.mp4` & `maskVideoDataset.mp4`)

```bash
python hub/hf_loader.py dataset \
  --repo-id Thippeswammy/adas-indian-road-dataset \
  --output-dir dataset_videos
```

### Download Both Model & Dataset

```bash
python hub/hf_loader.py all
```

## Python API

```python
from hub.hf_loader import download_model, download_dataset

# Model only (fast, lightweight)
weights_path = download_model(
    repo_id="Thippeswammy/adas-indian-road-yolov8l-seg",
    local_dir="weights",
)

# Dataset videos only (53,611 aligned 1920x1080 frames)
videos = download_dataset(
    repo_id="Thippeswammy/adas-indian-road-dataset",
    local_dir="dataset_videos",
)
```

To convert the downloaded paired videos directly into a ready-to-train YOLO segmentation dataset (`train/`, `valid/`, `test/` + `data.yaml`), see [`../data_processing/video_pair_to_yolo.py`](../data_processing/video_pair_to_yolo.py).
