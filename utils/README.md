# General Utilities (`utils/`)

Reusable helper scripts for video/image conversion, batch file handling, model inspection, and hardware monitoring.

## Scripts

| File | Purpose |
| :--- | :--- |
| `video2images.py` | Parallel video-to-frame extraction using `ThreadPoolExecutor` with progress bars. |
| `images2video.py` | Renders ordered frame sequences into `.mp4` video files with optional resizing and batching. |
| `images_resize.py` | Multi-threaded batch image resizing utility. |
| `image_copier.py` | Multi-threaded dataset file copier with progress reporting. |
| `image_overlay_processor.py` | Batch-blends segmentation masks onto source RGB images for visual inspection. |
| `model_info.py` | Extracts YOLOv8 layer architecture and parameter counts into structured tables (`pandas`). |
| `gpu_memory_utilization.py` | Live GPU memory and system RAM monitoring helper (CUDA / OpenCL / `GPUtil` / `psutil`). |

> **Note:** Several utility scripts retain configurable input/output variables inside their `__main__` blocks; inspect the bottom of each script before running on local directories.
