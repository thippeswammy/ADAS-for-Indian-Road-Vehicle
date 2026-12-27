# Publishing Checklist (GitHub, GitHub Wiki & Hugging Face Model + Dataset)

Follow this step-by-step release checklist to publish the code to **GitHub**, sync the **Live GitHub Wiki**, and publish **both the Model and Paired Video Dataset** to **Hugging Face Hub**.

---

## Step 1 — Push Code & Documentation to GitHub

1. Confirm no large weights (`*.pt`) or video files (`*.mp4`) are accidentally staged:
   ```bash
   git status
   ```
2. Commit and push to `origin/master`:
   ```bash
   git add .
   git commit -m "Restructure repo, add HF model/dataset loaders, paired-video YOLO API, and docs"
   git push origin master
   ```

---

## Step 2 — Sync Updates to the Live GitHub Wiki

GitHub Wikis live in `https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle.wiki.git` (with `_Sidebar.md` and `_Footer.md` automatically rendered on every page):

```bash
git clone https://github.com/thippeswammy/ADAS-for-Indian-Road-Vehicle.wiki.git /tmp/adas-wiki
cp wiki/*.md /tmp/adas-wiki/
cd /tmp/adas-wiki
git add *.md
git commit -m "Update ADAS Indian Road Vehicle Wiki documentation"
git push origin master
```

---

## Step 3 — Publish the Pretrained Model to Hugging Face Hub (Model-Only Repo)

1. Verify Hugging Face CLI authentication (`Thippeswammy`):
   ```bash
   hf auth whoami
   ```
2. Create the Model repository on Hugging Face:
   ```bash
   hf repo create Thippeswammy/adas-indian-road-yolov8l-seg --repo-type model
   ```
3. *(Optional)* Generate a crisp side-by-side inference demo clip to include on the Model Card:
   ```bash
   python inference/predict_video.py \
     --source /path/to/originalVideoDataset.mp4 \
     --road-model weights/best.pt \
     --resolution 854 480 \
     --side-by-side \
     --max-frames 300 \
     --no-display \
     --save outputs/demo_inference.mp4
   ```
4. Stage the Model Card, weights, training logs, diagnostic plots, and embedded demo video (`assets/portfolio/road_segmentation_full.mp4` + `assets/portfolio/road_segmentation_full.poster.webp`):
   ```bash
   mkdir -p /tmp/hf-roadseg-model/assets
   cp huggingface/model/README.md /tmp/hf-roadseg-model/README.md
   cp weights/best.pt /tmp/hf-roadseg-model/best.pt
   cp Model/RoadSeg/args.yaml /tmp/hf-roadseg-model/args.yaml
   cp Model/RoadSeg/results.csv /tmp/hf-roadseg-model/results.csv
   cp Model/RoadSeg/results.png \
      Model/RoadSeg/val_batch0_pred.jpg \
      Model/RoadSeg/MaskPR_curve.png \
      Model/RoadSeg/confusion_matrix_normalized.png \
      assets/portfolio/road_segmentation_full.mp4 \
      assets/portfolio/road_segmentation_full.poster.webp \
      /tmp/hf-roadseg-model/assets/
   ```
5. Upload the Model repository:
   ```bash
   hf upload Thippeswammy/adas-indian-road-yolov8l-seg /tmp/hf-roadseg-model . --repo-type model
   ```

---

## Step 4 — Publish the Paired Video Dataset to Hugging Face Hub (Dataset Repo)

1. Create the Dataset repository on Hugging Face:
   ```bash
   hf repo create Thippeswammy/adas-indian-road-dataset --repo-type dataset
   ```
2. Upload the Dataset Card, inline dataset preview video (`assets/portfolio/dataset_preview.mp4` + `assets/portfolio/dataset_preview.poster.webp`), and both frame-aligned MP4 videos (`originalVideoDataset.mp4` + `maskVideoDataset.mp4`):
   ```bash
   hf upload Thippeswammy/adas-indian-road-dataset huggingface/dataset/README.md README.md --repo-type dataset
   hf upload Thippeswammy/adas-indian-road-dataset assets/portfolio/dataset_preview.mp4 assets/portfolio/dataset_preview.mp4 --repo-type dataset
   hf upload Thippeswammy/adas-indian-road-dataset assets/portfolio/dataset_preview.poster.webp assets/portfolio/dataset_preview.poster.webp --repo-type dataset
   hf upload Thippeswammy/adas-indian-road-dataset /path/to/originalVideoDataset.mp4 originalVideoDataset.mp4 --repo-type dataset
   hf upload Thippeswammy/adas-indian-road-dataset /path/to/maskVideoDataset.mp4 maskVideoDataset.mp4 --repo-type dataset
   ```
   > **Tip:** Hugging Face `hf upload` automatically handles multi-GB files via Xet/LFS chunked resumable uploads.

---

## Step 5 — End-to-End Smoke Verification

After both Hugging Face repos are live, test both user paths cleanly:

```bash
# 1. Model-only download & inference test
python hub/hf_loader.py model --output-dir /tmp/test_weights

# 2. Dataset download + quick 100-frame YOLO conversion test
python data_processing/video_pair_to_yolo.py \
  --hf-dataset-repo Thippeswammy/adas-indian-road-dataset \
  --download-dir /tmp/test_videos \
  --output-dir /tmp/test_yolo \
  --max-frames 100
```
