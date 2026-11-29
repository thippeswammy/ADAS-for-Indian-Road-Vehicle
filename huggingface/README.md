# Hugging Face Hub Publishing Packages (`huggingface/`)

This directory holds ready-to-upload Hugging Face Hub cards for both the **Model** and **Dataset** repositories:

| Package | Target Hugging Face Repo | Purpose |
| :--- | :--- | :--- |
| [**Model Card**](model/README.md) | `Thippeswammy/adas-indian-road-yolov8l-seg` | Pretrained `YOLOv8l-Seg` (`best.pt`), training logs, diagnostic plots, and inference demo outputs (model-only download). |
| [**Dataset Card**](dataset/README.md) | `Thippeswammy/adas-indian-road-dataset` | Paired 53,611-frame 1080p Indian road videos (`originalVideoDataset.mp4` + `maskVideoDataset.mp4`) + YOLO conversion API. |

For exact upload commands (`hf repo create`, `hf upload`), see [`../wiki/Publishing-Checklist.md`](../wiki/Publishing-Checklist.md).
