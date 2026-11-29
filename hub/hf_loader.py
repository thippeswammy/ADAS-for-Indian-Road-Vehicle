"""Download ADAS Indian Road models and/or paired video datasets from Hugging Face Hub.

Supports downloading:
  - Model weights only (lightweight, for inference / fine-tuning)
  - Paired dataset videos only (`originalVideoDataset.mp4` + `maskVideoDataset.mp4`)
  - Both model weights and dataset videos

Examples:
    # Download ONLY the pretrained YOLOv8l-Seg road model
    python hub/hf_loader.py model --output-dir weights

    # Download ONLY the paired video dataset
    python hub/hf_loader.py dataset --output-dir dataset_videos

    # Download both model and dataset
    python hub/hf_loader.py all
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Optional

DEFAULT_MODEL_REPO = "Thippeswammy/adas-indian-road-yolov8l-seg"
DEFAULT_MODEL_FILENAME = "best.pt"

DEFAULT_DATASET_REPO = "Thippeswammy/adas-indian-road-dataset"
DEFAULT_DATASET_FILES = (
    "originalVideoDataset.mp4",
    "maskVideoDataset.mp4",
)


def _require_hf_hub():
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for Hugging Face downloads. "
            "Install it with: pip install huggingface_hub"
        ) from exc
    return hf_hub_download


def download_model(
    repo_id: str = DEFAULT_MODEL_REPO,
    filename: str = DEFAULT_MODEL_FILENAME,
    local_dir: str | Path = "weights",
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Path:
    """Download only the pretrained YOLO road segmentation weights from Hugging Face Hub.

    Args:
        repo_id: Hugging Face model repository ID (e.g., ``Thippeswammy/adas-indian-road-yolov8l-seg``).
        filename: Checkpoint filename inside the model repo (default: ``best.pt``).
        local_dir: Local folder where the downloaded checkpoint will be placed.
        revision: Optional Git branch, tag, or commit hash on Hugging Face Hub.
        token: Optional Hugging Face access token (needed only for private repos).

    Returns:
        Path to the downloaded local checkpoint file.
    """
    hf_hub_download = _require_hf_hub()
    target_dir = Path(local_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="model",
        local_dir=str(target_dir),
        revision=revision,
        token=token,
    )
    return Path(downloaded)


def download_dataset(
    repo_id: str = DEFAULT_DATASET_REPO,
    local_dir: str | Path = "dataset_videos",
    files: Optional[Iterable[str]] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Dict[str, Path]:
    """Download paired Indian road video dataset files from Hugging Face Hub.

    Args:
        repo_id: Hugging Face dataset repository ID (e.g., ``Thippeswammy/adas-indian-road-dataset``).
        local_dir: Local directory to save ``originalVideoDataset.mp4`` and ``maskVideoDataset.mp4``.
        files: Optional iterable of filenames to download (defaults to both paired videos).
        revision: Optional Git branch, tag, or commit hash on Hugging Face Hub.
        token: Optional Hugging Face access token (needed only for private repos).

    Returns:
        Dictionary mapping each downloaded filename to its local ``Path``.
    """
    hf_hub_download = _require_hf_hub()
    target_dir = Path(local_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    requested_files = tuple(files) if files is not None else DEFAULT_DATASET_FILES
    paths: Dict[str, Path] = {}
    for fname in requested_files:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            local_dir=str(target_dir),
            revision=revision,
            token=token,
        )
        paths[fname] = Path(downloaded)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ADAS Indian Road model weights and/or paired video dataset from Hugging Face Hub."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Model-only subcommand
    p_model = subparsers.add_parser("model", help="Download ONLY the pretrained model weights from Hugging Face.")
    p_model.add_argument("--repo-id", default=DEFAULT_MODEL_REPO, help="Hugging Face model repo ID.")
    p_model.add_argument("--filename", default=DEFAULT_MODEL_FILENAME, help="Checkpoint filename (default: best.pt).")
    p_model.add_argument("--output-dir", default="weights", help="Destination folder for weights.")
    p_model.add_argument("--revision", default=None, help="Optional HF branch/tag/commit.")

    # Dataset-only subcommand
    p_data = subparsers.add_parser("dataset", help="Download ONLY the paired video dataset from Hugging Face.")
    p_data.add_argument("--repo-id", default=DEFAULT_DATASET_REPO, help="Hugging Face dataset repo ID.")
    p_data.add_argument("--output-dir", default="dataset_videos", help="Destination folder for video files.")
    p_data.add_argument(
        "--files",
        nargs="+",
        default=list(DEFAULT_DATASET_FILES),
        help="Dataset filenames to download.",
    )
    p_data.add_argument("--revision", default=None, help="Optional HF branch/tag/commit.")

    # Download both
    p_all = subparsers.add_parser("all", help="Download both the pretrained model and paired video dataset.")
    p_all.add_argument("--model-repo", default=DEFAULT_MODEL_REPO, help="Hugging Face model repo ID.")
    p_all.add_argument("--model-filename", default=DEFAULT_MODEL_FILENAME, help="Model weights filename.")
    p_all.add_argument("--weights-dir", default="weights", help="Destination folder for weights.")
    p_all.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO, help="Hugging Face dataset repo ID.")
    p_all.add_argument("--dataset-dir", default="dataset_videos", help="Destination folder for dataset videos.")
    p_all.add_argument("--revision", default=None, help="Optional HF branch/tag/commit.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "model":
        path = download_model(
            repo_id=args.repo_id,
            filename=args.filename,
            local_dir=args.output_dir,
            revision=args.revision,
        )
        print(f"Model downloaded to: {path}")
    elif args.command == "dataset":
        paths = download_dataset(
            repo_id=args.repo_id,
            local_dir=args.output_dir,
            files=args.files,
            revision=args.revision,
        )
        for name, path in paths.items():
            print(f"Dataset file '{name}' downloaded to: {path}")
    elif args.command == "all":
        m_path = download_model(
            repo_id=args.model_repo,
            filename=args.model_filename,
            local_dir=args.weights_dir,
            revision=args.revision,
        )
        print(f"Model downloaded to: {m_path}")
        d_paths = download_dataset(
            repo_id=args.dataset_repo,
            local_dir=args.dataset_dir,
            revision=args.revision,
        )
        for name, path in d_paths.items():
            print(f"Dataset file '{name}' downloaded to: {path}")


if __name__ == "__main__":
    main()
