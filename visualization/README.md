# Model Interpretability & Visualization (`visualization/`)

Scripts for inspecting learned convolutional filters and intermediate feature-map activations inside trained YOLOv8-Seg checkpoints.

## Files

- [`visualize_yolov8_filters_feature_maps.py`](visualize_yolov8_filters_feature_maps.py): CLI script using PyTorch forward hooks (`ActivationExtractor`) to visualize RGB/channel-averaged convolutional kernels and layer feature maps as grids.
- [`visualize_yolov8_filters_feature_maps_2.py`](visualize_yolov8_filters_feature_maps_2.py): Alternative activation-saving script that resizes input images to a multiple of 32 and exports layer feature maps to disk.

## Usage

```bash
python visualization/visualize_yolov8_filters_feature_maps.py \
  --model weights/best.pt \
  --image path/to/sample_road.jpg
```
