# Data Processing (`data_processing/`)

Tools for constructing YOLO instance-segmentation datasets from paired RGB + mask MP4 videos (local or from Hugging Face Hub), annotated images, binary masks, and the Indian Driving Dataset (IDD 20k-II).

## Primary Paired-Video Dataset Converter (Recommended)

### `video_pair_to_yolo.py`
Converts the frame-aligned **53,611-frame (`1920×1080 @ 30 FPS`)** paired videos (`originalVideoDataset.mp4` + `maskVideoDataset.mp4`) directly into a ready-to-train Ultralytics YOLO segmentation dataset (`train/`, `valid/`, `test/` + `data.yaml`) with leakage-free temporal-block splitting:

```bash
# Convert local paired videos
python data_processing/video_pair_to_yolo.py \
  --original-video /path/to/originalVideoDataset.mp4 \
  --mask-video /path/to/maskVideoDataset.mp4 \
  --output-dir dataset/indian_road_yolo \
  --train-split 0.8 --val-split 0.1 --test-split 0.1 \
  --split-mode block \
  --stride 1

# Or download from Hugging Face Dataset Hub & convert in one step
python data_processing/video_pair_to_yolo.py \
  --hf-dataset-repo Thippeswammy/adas-indian-road-dataset \
  --output-dir dataset/indian_road_yolo \
  --stride 1
```

## Subpackages

### `yolo_dataset_creator/`
Builds train/valid/test YOLO segmentation folder structures and applies offline augmentations (Gaussian blur, average blur, Gaussian noise, salt-and-pepper noise, Albumentations transforms):
- `create_yolo_folders.py`: Generates `train/`, `valid/`, `test/` image/label directories and `data.yaml`.
- `dataset_creator_from_images.py`: Converts paired image + mask directories into normalized YOLO polygon `.txt` annotations with multi-threaded offline augmentations.
- `dataset_creator_from_video.py`: Extracts frames and segmentation labels directly from driving videos into YOLO format.

### `idd_converter/`
- `idd_dataset_segmentation.py`: Converts **IDD 20k-II** (`*_gtFine_polygons.json`) annotations into YOLO segmentation polygon `.txt` files and prints the resulting class-name-to-ID YAML mapping.

### `mask_helpers/`
- `yolo_format_to_mask.py`: Reconstructs binary/grayscale mask images from normalized YOLO polygon `.txt` files.
- `check_mask_file.py`: Visualizes a normalized YOLO polygon overlaid on its source image to verify annotation accuracy.

## Expected YOLO Dataset Layout

```text
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Each label `.txt` file follows the Ultralytics YOLO segmentation format:

```text
<class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
```

where all coordinates are normalized to `[0, 1]`.
