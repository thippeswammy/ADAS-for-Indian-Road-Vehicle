"""Convert paired RGB + binary mask MP4 videos into a ready-to-train YOLO segmentation dataset.

Designed for the paired Indian Road Video Dataset format:
  - ``originalVideoDataset.mp4`` (1920x1080 @ 30 FPS, 53,611 RGB frames)
  - ``maskVideoDataset.mp4`` (1920x1080 @ 30 FPS, 53,611 white-on-black road masks)

Can run from local video files OR download them automatically from Hugging Face Hub,
generating ``train/``, ``valid/``, and ``test/`` splits with ``images/``, YOLO polygon
``labels/``, optional binary ``masks/``, and a ready-to-use ``data.yaml``.

Python API example:
    from data_processing.video_pair_to_yolo import build_yolo_dataset_from_videos

    summary = build_yolo_dataset_from_videos(
        original_video="dataset_videos/originalVideoDataset.mp4",
        mask_video="dataset_videos/maskVideoDataset.mp4",
        output_dir="dataset/indian_road_yolo",
        train_split=0.8,
        val_split=0.1,
        test_split=0.1,
        stride=1,
        split_mode="block",
    )
    print(summary["data_yaml"])

CLI examples:
    # From local paired videos
    python data_processing/video_pair_to_yolo.py \
        --original-video /path/to/originalVideoDataset.mp4 \
        --mask-video /path/to/maskVideoDataset.mp4 \
        --output-dir dataset/indian_road_yolo \
        --train-split 0.8 --val-split 0.1 --test-split 0.1 \
        --stride 1 --split-mode block

    # Download from Hugging Face Dataset Hub and build YOLO dataset in one command
    python data_processing/video_pair_to_yolo.py \
        --hf-dataset-repo Thippeswammy/adas-indian-road-dataset \
        --download-dir dataset_videos \
        --output-dir dataset/indian_road_yolo \
        --stride 5
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm


@dataclass
class DatasetBuildSummary:
    output_dir: str
    data_yaml: str
    total_source_frames: int
    processed_frames: int
    written_frames: int
    skipped_empty_masks: int
    split_counts: Dict[str, int]
    split_mode: str
    stride: int
    resolution: Tuple[int, int]


def mask_to_yolo_polygons(
    mask_frame_bgr: np.ndarray,
    threshold: int = 127,
    min_area_ratio: float = 0.0005,
    epsilon_ratio: float = 0.0015,
    morph_kernel: int = 3,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Convert a BGR/grayscale mask video frame into normalized YOLO segmentation polygons.

    Args:
        mask_frame_bgr: Mask frame read via OpenCV (BGR or grayscale).
        threshold: Intensity threshold in [0, 255] to binarize road pixels (handles MP4 compression noise).
        min_area_ratio: Minimum contour area as a fraction of total image area.
        epsilon_ratio: Douglas-Peucker contour simplification factor relative to perimeter.
        morph_kernel: Odd kernel size for morphological open/close cleanup (0 disables).

    Returns:
        Tuple of ``(polygons, binary_mask)``, where each polygon is an ``(N, 2)`` float32
        array normalized to ``[0, 1]`` and ``binary_mask`` is a ``uint8`` ``{0, 255}`` image.
    """
    if mask_frame_bgr.ndim == 3:
        gray = cv2.cvtColor(mask_frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = mask_frame_bgr

    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    if morph_kernel and morph_kernel >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    height, width = binary.shape[:2]
    min_area = float(width * height) * min_area_ratio
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons: List[np.ndarray] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        if epsilon_ratio > 0:
            peri = cv2.arcLength(contour, True)
            contour = cv2.approxPolyDP(contour, epsilon_ratio * peri, True)
        pts = contour.reshape(-1, 2).astype(np.float32)
        if len(pts) < 3:
            continue
        pts[:, 0] = np.clip(pts[:, 0] / float(width), 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / float(height), 0.0, 1.0)
        polygons.append(pts)

    return polygons, binary


def _assign_splits(
    num_samples: int,
    train_split: float,
    val_split: float,
    test_split: float,
    split_mode: str = "block",
    seed: int = 42,
) -> List[str]:
    """Assign each sampled frame index to 'train', 'valid', or 'test'.

    - ``block`` (recommended for video): Assigns contiguous temporal blocks (multiple chunks
      across the video so all lighting/road scenes appear in train/val/test without adjacent
      frames leaking across splits).
    - ``sequential``: First ``train_split`` frames to train, next ``val_split`` to valid, rest to test.
    - ``random``: Shuffled random assignment using ``seed``.
    """
    total = train_split + val_split + test_split
    if not np.isclose(total, 1.0, atol=1e-4):
        raise ValueError(f"train_split + val_split + test_split must equal 1.0 (got {total:.4f}).")

    if num_samples == 0:
        return []

    if split_mode == "sequential":
        n_train = int(round(num_samples * train_split))
        n_val = int(round(num_samples * val_split))
        assignments = (
            ["train"] * n_train
            + ["valid"] * n_val
            + ["test"] * max(0, num_samples - n_train - n_val)
        )
        return assignments[:num_samples]

    if split_mode == "random":
        rng = random.Random(seed)
        indices = list(range(num_samples))
        rng.shuffle(indices)
        n_train = int(round(num_samples * train_split))
        n_val = int(round(num_samples * val_split))
        assignments = ["test"] * num_samples
        for idx in indices[:n_train]:
            assignments[idx] = "train"
        for idx in indices[n_train : n_train + n_val]:
            assignments[idx] = "valid"
        return assignments

    if split_mode == "block":
        # Divide video timeline into ~20 temporal blocks to avoid frame-to-frame leakage
        # while still sampling diverse scenes across train/valid/test.
        num_blocks = min(20, max(1, num_samples // 10))
        block_size = max(1, num_samples // num_blocks)
        assignments: List[str] = []
        for b in range(num_blocks):
            start = b * block_size
            end = num_samples if b == num_blocks - 1 else (b + 1) * block_size
            length = end - start
            n_tr = int(round(length * train_split))
            n_va = int(round(length * val_split))
            n_te = max(0, length - n_tr - n_va)
            assignments.extend(["train"] * n_tr + ["valid"] * n_va + ["test"] * n_te)
        return assignments[:num_samples]

    raise ValueError(f"Unsupported split_mode '{split_mode}'. Choose from 'block', 'sequential', 'random'.")


def build_yolo_dataset_from_videos(
    original_video: str | Path,
    mask_video: str | Path,
    output_dir: str | Path,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    split_mode: str = "block",
    stride: int = 1,
    max_frames: Optional[int] = None,
    resize: Optional[Tuple[int, int]] = None,
    mask_threshold: int = 127,
    min_area_ratio: float = 0.0005,
    epsilon_ratio: float = 0.0015,
    morph_kernel: int = 3,
    jpeg_quality: int = 95,
    class_id: int = 0,
    class_name: str = "road",
    keep_empty: bool = False,
    save_masks: bool = False,
    seed: int = 42,
    show_progress: bool = True,
) -> DatasetBuildSummary:
    """Extract aligned RGB + mask video pairs into a complete Ultralytics YOLO segmentation dataset.

    Creates ``train/``, ``valid/``, and ``test/`` directories (each containing ``images/``,
    ``labels/``, and optionally ``masks/``), writes ``data.yaml`` and ``dataset_summary.json``,
    and returns a ``DatasetBuildSummary``.
    """
    orig_path = Path(original_video)
    mask_path = Path(mask_video)
    out_root = Path(output_dir)

    if not orig_path.exists():
        raise FileNotFoundError(f"Original video not found: {orig_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask video not found: {mask_path}")
    if stride < 1:
        raise ValueError("stride must be >= 1.")

    cap_orig = cv2.VideoCapture(str(orig_path))
    cap_mask = cv2.VideoCapture(str(mask_path))
    if not cap_orig.isOpened():
        raise RuntimeError(f"Could not open original video: {orig_path}")
    if not cap_mask.isOpened():
        cap_orig.release()
        raise RuntimeError(f"Could not open mask video: {mask_path}")

    orig_count = int(cap_orig.get(cv2.CAP_PROP_FRAME_COUNT))
    mask_count = int(cap_mask.get(cv2.CAP_PROP_FRAME_COUNT))
    total_source_frames = min(orig_count, mask_count)

    src_w = int(cap_orig.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap_orig.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_res = (int(resize[0]), int(resize[1])) if resize else (src_w, src_h)

    sampled_indices = list(range(0, total_source_frames, stride))
    if max_frames is not None:
        sampled_indices = sampled_indices[:max_frames]

    split_assignments = _assign_splits(
        len(sampled_indices),
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        split_mode=split_mode,
        seed=seed,
    )
    index_to_split = dict(zip(sampled_indices, split_assignments))
    target_set = set(sampled_indices)
    last_target = sampled_indices[-1] if sampled_indices else -1

    # Prepare directories
    for split in ("train", "valid", "test"):
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "labels").mkdir(parents=True, exist_ok=True)
        if save_masks:
            (out_root / split / "masks").mkdir(parents=True, exist_ok=True)

    split_counts = {"train": 0, "valid": 0, "test": 0}
    processed_frames = 0
    written_frames = 0
    skipped_empty = 0

    pbar = tqdm(
        total=len(sampled_indices),
        desc="Building YOLO dataset",
        unit="frame",
        disable=not show_progress,
    )

    try:
        frame_idx = 0
        while frame_idx <= last_target:
            # Fast grab for skipped frames when stride > 1
            if frame_idx not in target_set:
                if not cap_orig.grab() or not cap_mask.grab():
                    break
                frame_idx += 1
                continue

            ret_o, orig_frame = cap_orig.read()
            ret_m, mask_frame = cap_mask.read()
            if not ret_o or not ret_m or orig_frame is None or mask_frame is None:
                break

            if resize:
                orig_frame = cv2.resize(orig_frame, out_res, interpolation=cv2.INTER_AREA)
                mask_frame = cv2.resize(mask_frame, out_res, interpolation=cv2.INTER_NEAREST)

            polygons, binary_mask = mask_to_yolo_polygons(
                mask_frame,
                threshold=mask_threshold,
                min_area_ratio=min_area_ratio,
                epsilon_ratio=epsilon_ratio,
                morph_kernel=morph_kernel,
            )

            processed_frames += 1
            pbar.update(1)

            if not polygons and not keep_empty:
                skipped_empty += 1
                frame_idx += 1
                continue

            split = index_to_split[frame_idx]
            stem = f"frame_{frame_idx:06d}"

            img_out = out_root / split / "images" / f"{stem}.jpg"
            lab_out = out_root / split / "labels" / f"{stem}.txt"

            cv2.imwrite(str(img_out), orig_frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            with open(lab_out, "w", encoding="utf-8") as lf:
                for poly in polygons:
                    coords_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly)
                    lf.write(f"{class_id} {coords_str}\n")

            if save_masks:
                mask_out = out_root / split / "masks" / f"{stem}.png"
                cv2.imwrite(str(mask_out), binary_mask)

            split_counts[split] += 1
            written_frames += 1
            frame_idx += 1
    finally:
        pbar.close()
        cap_orig.release()
        cap_mask.release()

    # Write Ultralytics data.yaml
    data_yaml_path = out_root / "data.yaml"
    yaml_payload = {
        "path": str(out_root.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": {class_id: class_name},
    }
    with open(data_yaml_path, "w", encoding="utf-8") as yf:
        yaml.safe_dump(yaml_payload, yf, sort_keys=False)

    summary = DatasetBuildSummary(
        output_dir=str(out_root.resolve()),
        data_yaml=str(data_yaml_path.resolve()),
        total_source_frames=total_source_frames,
        processed_frames=processed_frames,
        written_frames=written_frames,
        skipped_empty_masks=skipped_empty,
        split_counts=split_counts,
        split_mode=split_mode,
        stride=stride,
        resolution=out_res,
    )
    with open(out_root / "dataset_summary.json", "w", encoding="utf-8") as sf:
        json.dump(asdict(summary), sf, indent=2)

    return summary


def build_from_hf(
    dataset_repo: str = "Thippeswammy/adas-indian-road-dataset",
    download_dir: str | Path = "dataset_videos",
    output_dir: str | Path = "dataset/indian_road_yolo",
    revision: Optional[str] = None,
    **kwargs,
) -> DatasetBuildSummary:
    """Download the paired video dataset from Hugging Face Hub and convert it to YOLO format."""
    from hub.hf_loader import download_dataset

    videos = download_dataset(repo_id=dataset_repo, local_dir=download_dir, revision=revision)
    return build_yolo_dataset_from_videos(
        original_video=videos["originalVideoDataset.mp4"],
        mask_video=videos["maskVideoDataset.mp4"],
        output_dir=output_dir,
        **kwargs,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert paired original + mask MP4 videos (local or from Hugging Face) into a YOLO segmentation dataset."
    )
    parser.add_argument(
        "--original-video",
        type=str,
        default=None,
        help="Path to local originalVideoDataset.mp4 (omit if using --hf-dataset-repo).",
    )
    parser.add_argument(
        "--mask-video",
        type=str,
        default=None,
        help="Path to local maskVideoDataset.mp4 (omit if using --hf-dataset-repo).",
    )
    parser.add_argument(
        "--hf-dataset-repo",
        type=str,
        default=None,
        help="Hugging Face dataset repo ID to download paired videos from (e.g., Thippeswammy/adas-indian-road-dataset).",
    )
    parser.add_argument(
        "--download-dir",
        type=str,
        default="dataset_videos",
        help="Local cache folder for videos downloaded via --hf-dataset-repo.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Destination folder for the generated YOLO segmentation dataset and data.yaml.",
    )
    parser.add_argument("--train-split", type=float, default=0.8, help="Training split fraction (default: 0.8).")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction (default: 0.1).")
    parser.add_argument("--test-split", type=float, default=0.1, help="Test split fraction (default: 0.1).")
    parser.add_argument(
        "--split-mode",
        type=str,
        default="block",
        choices=["block", "sequential", "random"],
        help="How to split frames across train/val/test (default: block to prevent frame leakage).",
    )
    parser.add_argument("--stride", type=int, default=1, help="Take every Nth frame (default: 1 = all frames).")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on total sampled frames.")
    parser.add_argument(
        "--resize",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=None,
        help="Optional output resolution (e.g., --resize 854 480).",
    )
    parser.add_argument("--mask-threshold", type=int, default=127, help="Binary mask threshold [0-255].")
    parser.add_argument("--min-area-ratio", type=float, default=0.0005, help="Minimum contour area ratio.")
    parser.add_argument("--epsilon-ratio", type=float, default=0.0015, help="Polygon simplification ratio.")
    parser.add_argument("--morph-kernel", type=int, default=3, help="Morphological cleanup kernel size (0 = off).")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="Saved JPEG quality [1-100].")
    parser.add_argument("--keep-empty", action="store_true", help="Keep frames with empty road masks.")
    parser.add_argument("--save-masks", action="store_true", help="Also export binary PNG masks under masks/.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for random split mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    common_kwargs = dict(
        output_dir=args.output_dir,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
        split_mode=args.split_mode,
        stride=args.stride,
        max_frames=args.max_frames,
        resize=tuple(args.resize) if args.resize else None,
        mask_threshold=args.mask_threshold,
        min_area_ratio=args.min_area_ratio,
        epsilon_ratio=args.epsilon_ratio,
        morph_kernel=args.morph_kernel,
        jpeg_quality=args.jpeg_quality,
        keep_empty=args.keep_empty,
        save_masks=args.save_masks,
        seed=args.seed,
    )

    if args.hf_dataset_repo:
        summary = build_from_hf(
            dataset_repo=args.hf_dataset_repo,
            download_dir=args.download_dir,
            **common_kwargs,
        )
    else:
        if not args.original_video or not args.mask_video:
            raise ValueError(
                "Provide either --hf-dataset-repo OR both --original-video and --mask-video."
            )
        summary = build_yolo_dataset_from_videos(
            original_video=args.original_video,
            mask_video=args.mask_video,
            **common_kwargs,
        )

    print(json.dumps(asdict(summary), indent=2))


if __name__ == "__main__":
    main()
