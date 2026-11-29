# Inference (`inference/`)

This package provides real-time drivable road segmentation and optional multi-model ADAS inference on videos, images, and live camera streams.

## Files

- [`predict_video.py`](predict_video.py): Unified, cross-platform CLI inference tool supporting:
  - **Model-only Hugging Face loading** (`--hf-repo Thippeswammy/adas-indian-road-yolov8l-seg`) or local weights (`--road-model`)
  - Single-model road segmentation and dual-model safe-drivable-corridor mode (`--object-model`) using vectorized obstacle subtraction
  - Optional SLIC superpixel boundary refinement (`--superpixel majority|any`)
  - Optional `--side-by-side` (`Input | ADAS Output`) and `--max-frames` flags for generating showcase demo videos
  - Video files, single images, directories of images, or webcam streams (`--source 0`)
- [`legacy/`](legacy/): Archived original experimental scripts preserved for reference:
  - `RoadSegment.py`: Original single-model video segmentation prototype
  - `RoadSegmentPresentTesting.py`: Kalman-filter stabilization & morphological smoothing experiment
  - `RoadSegmentWithMultiModel.py`: Dual-model (`RoadSeg` + `yolo11x-seg`) prototype
  - `RoadSegmentWithMultiModelMultiVideoSaver.py`: Multi-threaded multi-model video batch saver
  - `Road_segment_for_creating_exe_file.py`: Packaging helper for creating standalone Windows `.exe` builds (e.g., via PyInstaller)

## Usage Examples

### Video Inference (Single Model)

```bash
python inference/predict_video.py \
  --source sample_drive.mp4 \
  --road-model weights/best.pt \
  --resolution 854 480 \
  --conf 0.75 \
  --save outputs/road_segmented.mp4
```

### Dual-Model ADAS Safe-Area Inference

```bash
python inference/predict_video.py \
  --source sample_drive.mp4 \
  --road-model weights/best.pt \
  --object-model yolo11x-seg.pt \
  --resolution 854 480 \
  --conf 0.75 \
  --save outputs/safe_corridor.mp4
```

### Live Webcam Stream

```bash
python inference/predict_video.py --source 0 --road-model weights/best.pt --resolution 854 480
```

Press **`q`** in the preview window to exit early, or pass `--no-display` when running on a headless server.
