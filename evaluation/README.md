# Evaluation & Benchmarking (`evaluation/`)

Comprehensive scripts for quantifying road segmentation quality (IoU, Precision, Recall, ROC, Confusion Matrix), optimizing inference resolution, evaluating superpixel post-processing, and profiling hardware utilization.

## Structure

### `resolution/` — Resolution vs. IoU & Resource Benchmarking
- `select_image_resolutions.py`: Samples a dataset directory and summarizes image resolution distributions.
- `images_iou_by_resolution.py` / `images_iou_by_resolution_usage.py`: Evaluates mask IoU (and CPU/RAM/GPU usage) across multiple image resolutions.
- `video_iou_by_resolution.py` / `video_iou_by_resolution_usage.py` / `video_iou_by_resolution_threaded.py`: Evaluates video segmentation IoU, FPS, and system load across resolutions.
- `analyze_resolution_performance.py` / `analyze_resolution_performance2.py`: Aggregates benchmark CSV/Excel logs to identify optimal speed-vs-accuracy operating points (e.g., `854×480` -> `0.8983` mIoU).
- `plots/data_analysis_plots[1-4].py`: Publication plots (line charts, bar charts, radar charts) comparing resolution trade-offs.

### `superpixels/` — Superpixel Boundary Refinement
- `compare_superpixel_methods.py`: CLI tool comparing 6 superpixel algorithms (**SLIC**, **Felzenszwalb**, **Quickshift**, **LSC**, **SEEDS**, **CRS**) on a road frame:
  ```bash
  python evaluation/superpixels/compare_superpixel_methods.py \
    --image path/to/road.jpg \
    --output outputs/superpixel_comparison.png
  ```
- `superpixel_segmentation_video_analysis.py`: Evaluates SLIC mask refinement modes (`any_one_pixel`, `majority_pixel`, and height-varying superpixel density) over video predictions.
- `analyze_superpixel_iou.py`: Summarizes IoU across superpixel strategies and `n_segments` values with heatmaps and bar plots.
- `plots/data_analysis_plots[1-5].py`: Extended visual analysis plots for superpixel ablation experiments.

### `comparison/` — Qualitative Visual Comparison
- `image_comparison1.py` / `image_comparison2.py`: Side-by-side and overlaid visual comparisons of ground-truth vs. model predictions.

### Top-Level Metric & Telemetry Modules
- `roc.py`: Computes and plots ROC curves and AUC for road segmentation predictions.
- `confusion_matrix.py`: Generates publication-ready confusion matrix heatmaps.
- `monitor_system_usage.py`: Tracks real-time CPU, RAM, and NVIDIA GPU (`pynvml`) utilization during evaluation runs.
