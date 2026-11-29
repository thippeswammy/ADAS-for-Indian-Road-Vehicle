"""Train or fine-tune a YOLOv8-Seg model for Indian road instance segmentation.

Supports:
  - Standard training from an existing YOLO `data.yaml`
  - Auto-preparing a YOLO dataset from local paired videos (`originalVideoDataset.mp4` + `maskVideoDataset.mp4`)
  - Auto-downloading & preparing the dataset from Hugging Face Hub (`--hf-dataset-repo`)
  - Fine-tuning directly from the published Hugging Face `RoadSeg` model (`--hf-model-repo`)

Examples:
    # Train from an existing data.yaml
    python training/train.py --data dataset/indian_road_yolo/data.yaml --epochs 100 --imgsz 640 --batch 32

    # Build dataset from local paired videos and launch training automatically
    python training/train.py \
        --original-video /path/to/originalVideoDataset.mp4 \
        --mask-video /path/to/maskVideoDataset.mp4 \
        --dataset-out dataset/indian_road_yolo \
        --stride 1 \
        --epochs 100 --imgsz 640 --batch 32

    # Download dataset from Hugging Face Hub and fine-tune from Hugging Face RoadSeg weights
    python training/train.py \
        --hf-dataset-repo Thippeswammy/adas-indian-road-dataset \
        --hf-model-repo Thippeswammy/adas-indian-road-yolov8l-seg \
        --dataset-out dataset/indian_road_yolo \
        --stride 5 --epochs 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or fine-tune YOLOv8-Seg for Indian Road ADAS segmentation."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="configs/road_dataset.example.yaml",
        help="Path to YOLO dataset YAML file (ignored if --original-video/--mask-video or --hf-dataset-repo is provided).",
    )
    parser.add_argument(
        "--original-video",
        type=str,
        default=None,
        help="Optional path to local originalVideoDataset.mp4 to convert into a YOLO dataset before training.",
    )
    parser.add_argument(
        "--mask-video",
        type=str,
        default=None,
        help="Optional path to local maskVideoDataset.mp4 paired with --original-video.",
    )
    parser.add_argument(
        "--hf-dataset-repo",
        type=str,
        default=None,
        help="Optional Hugging Face dataset repo ID (e.g., Thippeswammy/adas-indian-road-dataset).",
    )
    parser.add_argument(
        "--dataset-out",
        type=str,
        default="dataset/indian_road_yolo",
        help="Output folder when generating a YOLO dataset from paired videos.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Frame stride when extracting from paired videos.")
    parser.add_argument(
        "--split-mode",
        type=str,
        default="block",
        choices=["block", "sequential", "random"],
        help="Train/val/test split strategy when extracting from paired videos.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8l-seg.pt",
        help="Pretrained YOLO segmentation checkpoint or model YAML (default: yolov8l-seg.pt).",
    )
    parser.add_argument(
        "--hf-model-repo",
        type=str,
        default=None,
        help="Optional Hugging Face model repo ID to initialize weights from (e.g., Thippeswammy/adas-indian-road-yolov8l-seg).",
    )
    parser.add_argument("--hf-model-filename", type=str, default="best.pt", help="Filename inside --hf-model-repo.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=32, help="Batch size.")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id(s) or 'cpu'.")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="Adam",
        choices=["SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp", "auto"],
        help="Optimizer to use (RoadSeg baseline used Adam).",
    )
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate factor.")
    parser.add_argument("--iou", type=float, default=0.8, help="IoU threshold for validation NMS.")
    parser.add_argument("--patience", type=int, default=100, help="Early stopping patience.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility.")
    parser.add_argument("--project", type=str, default="runs/segment", help="Output project directory.")
    parser.add_argument("--name", type=str, default="road_seg", help="Experiment run name.")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint.")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision.")
    return parser.parse_args()


def resolve_dataset_yaml(args: argparse.Namespace) -> Path:
    if args.hf_dataset_repo:
        from data_processing.video_pair_to_yolo import build_from_hf

        summary = build_from_hf(
            dataset_repo=args.hf_dataset_repo,
            output_dir=args.dataset_out,
            stride=args.stride,
            split_mode=args.split_mode,
        )
        return Path(summary.data_yaml)

    if args.original_video or args.mask_video:
        if not (args.original_video and args.mask_video):
            raise ValueError("Provide both --original-video and --mask-video together.")
        from data_processing.video_pair_to_yolo import build_yolo_dataset_from_videos

        summary = build_yolo_dataset_from_videos(
            original_video=args.original_video,
            mask_video=args.mask_video,
            output_dir=args.dataset_out,
            stride=args.stride,
            split_mode=args.split_mode,
        )
        return Path(summary.data_yaml)

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {data_path}. "
            "Provide --data <path/to/data.yaml>, --original-video + --mask-video, or --hf-dataset-repo."
        )
    return data_path


def resolve_model_weights(args: argparse.Namespace) -> str:
    if args.hf_model_repo:
        from hub.hf_loader import download_model

        ckpt = download_model(
            repo_id=args.hf_model_repo,
            filename=args.hf_model_filename,
            local_dir="weights",
        )
        print(f"Initializing training from Hugging Face checkpoint: {ckpt}")
        return str(ckpt)
    return args.model


def main() -> None:
    args = parse_args()

    data_path = resolve_dataset_yaml(args)
    model_weights = resolve_model_weights(args)

    model = YOLO(model_weights)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        iou=args.iou,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        amp=not args.no_amp,
        # Road-scene augmentations matching Model/RoadSeg/args.yaml
        hsv_h=0.015,
        hsv_s=0.1,
        hsv_v=0.1,
        translate=0.1,
        scale=0.5,
        fliplr=0.25,
        flipud=0.0,
        mosaic=0.04,
        mixup=0.0,
        erasing=0.4,
        auto_augment="randaugment",
        close_mosaic=10,
        project=args.project,
        name=args.name,
        resume=args.resume,
        save=True,
        val=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
