# Quickstart & Download

Get **ADAS for Indian Road Vehicle** running locally in under 5 minutes — download **only the pretrained model weights** for fast inference, or download the **paired 53,611-frame video dataset** for training and benchmarking.

---

## 1. Clone the Repository & Install Dependencies

```bash
git clone https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle.git
cd ADAS-for-Indian-Road-Vehicle

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU Users:** Install a CUDA-matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) for real-time inference and training.

---

## 2. Download from Hugging Face Hub (Model Only vs. Dataset)

| Resource | Hugging Face Repository | Size | Who Needs It |
| :--- | :--- | :---: | :--- |
| **Model Weights Only (`best.pt`)** | `Thippeswammy/adas-indian-road-yolov8l-seg` | ~88 MB | Users running inference, demos, or fine-tuning |
| **Paired Video Dataset** (`originalVideoDataset.mp4` + `maskVideoDataset.mp4`) | `Thippeswammy/adas-indian-road-dataset` | ~6.2 GB | Users training, validating, or benchmarking from scratch |
| **Google Drive Mirror (`best.pt`)** | [Download from Google Drive](https://drive.google.com/file/d/1jWOH5aDEPbf-oOUqRSweqnsfHgOfhyfb/view?usp=sharing) | ~88 MB | Alternate weight download |
| **Full Inference Demo Video** | [Watch on Google Drive](https://drive.google.com/file/d/112LswURMs_aveyLxTfg6pWAl1nmTxpx8/view?usp=drive_link) | Online | Visual ADAS demo output |

### Download Only the Model Weights (CLI)

```bash
python hub/hf_loader.py model \
  --repo-id Thippeswammy/adas-indian-road-yolov8l-seg \
  --output-dir weights
```

### Download Only the Paired Video Dataset (CLI)

```bash
python hub/hf_loader.py dataset \
  --repo-id Thippeswammy/adas-indian-road-dataset \
  --output-dir dataset_videos
```

### Python API (`hub.hf_loader`)

```python
from hub.hf_loader import download_model, download_dataset

# Model-only download (no 6.2 GB dataset download)
weights_path = download_model("Thippeswammy/adas-indian-road-yolov8l-seg", local_dir="weights")

# Dataset videos only (originalVideoDataset.mp4 + maskVideoDataset.mp4)
videos = download_dataset("Thippeswammy/adas-indian-road-dataset", local_dir="dataset_videos")
```

---

## 3. Run Inference Directly from Hugging Face (Model-Only)

### Generate a Side-by-Side ADAS Inference Demo Clip

```bash
python inference/predict_video.py \
  --source path/to/dashcam.mp4 \
  --hf-repo Thippeswammy/adas-indian-road-yolov8l-seg \
  --resolution 854 480 \
  --conf 0.75 \
  --side-by-side \
  --save outputs/demo_inference.mp4
```

### Dual-Model ADAS Safe-Corridor Mode (Road + Vehicles/Pedestrians)

```bash
python inference/predict_video.py \
  --source path/to/dashcam.mp4 \
  --road-model weights/best.pt \
  --object-model yolo11x-seg.pt \
  --resolution 854 480 \
  --conf 0.75 \
  --save outputs/adas_safe_corridor.mp4
```

---

## 4. Unpack Paired Videos into a YOLO Train/Val/Test Dataset

```bash
python data_processing/video_pair_to_yolo.py \
  --hf-dataset-repo Thippeswammy/adas-indian-road-dataset \
  --download-dir dataset_videos \
  --output-dir dataset/indian_road_yolo \
  --train-split 0.8 --val-split 0.1 --test-split 0.1 \
  --split-mode block \
  --stride 1
```

Then train immediately:

```bash
python training/train.py --data dataset/indian_road_yolo/data.yaml --epochs 100 --imgsz 640 --batch 32
```

---

## Next Steps

- System architecture & superpixel refinement: **[Architecture & Pipeline](Architecture-and-Pipeline)**
- Paired video format & conversion API details: **[Dataset Preparation](Dataset-Preparation)**
- Training recipes & hyperparameters: **[Training Guide](Training-Guide)**
- Benchmarks & validation curves: **[Evaluation & Benchmarks](Evaluation-and-Benchmarks)**
