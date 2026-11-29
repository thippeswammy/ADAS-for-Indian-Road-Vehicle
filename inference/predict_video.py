"""Run real-time Indian road segmentation and optional multi-model ADAS inference.

Supports:
  - Loading local weights (`--road-model weights/best.pt`) OR downloading model-only
    weights automatically from Hugging Face Hub (`--hf-repo Thippeswammy/adas-indian-road-yolov8l-seg`)
  - Single-model drivable road segmentation (fine-tuned YOLOv8l-Seg)
  - Optional dual-model ADAS mode combining road segmentation with an object/vehicle
    segmentation model (e.g., yolo11x-seg.pt) to highlight the safe drivable corridor
  - Optional SLIC superpixel boundary refinement on the road mask
  - Optional `--side-by-side` demo rendering (Original | ADAS Overlay) for showcase clips
  - Video files, single images, image folders, or live webcam streams

Examples:
    # Run directly using the Hugging Face model (no dataset download needed)
    python inference/predict_video.py \
        --source path/to/road_video.mp4 \
        --hf-repo Thippeswammy/adas-indian-road-yolov8l-seg \
        --resolution 854 480 \
        --side-by-side \
        --save outputs/demo_inference.mp4

    # Run with local weights and dual-model safe-area subtraction
    python inference/predict_video.py \
        --source path/to/road_video.mp4 \
        --road-model weights/best.pt \
        --object-model yolo11x-seg.pt \
        --resolution 854 480 \
        --conf 0.75 \
        --save outputs/adas_safe_area.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np
from ultralytics import YOLO

# Ensure project root is importable when invoked as `python inference/predict_video.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Default COCO obstacle classes (person, bicycle, car, motorcycle, bus, truck)
DEFAULT_OBSTACLE_CLASSES = {0, 1, 2, 3, 5, 7}
ROAD_COLOR_BGR = (0, 255, 0)       # Bright green drivable road overlay
OBSTACLE_COLOR_BGR = (0, 0, 255)   # Red obstacle bounding boxes
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def refine_mask_slic(
    frame_bgr: np.ndarray,
    binary_mask: np.ndarray,
    method: str = "majority",
    n_segments: int = 500,
) -> np.ndarray:
    """Refine a binary road mask using SLIC superpixels."""
    from skimage.segmentation import slic

    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    compactness = 5 if method == "majority" else 10
    segments = slic(image_rgb, n_segments=n_segments, compactness=compactness, start_label=1)
    refined = np.zeros_like(binary_mask, dtype=np.uint8)

    for region_id in np.unique(segments):
        region = segments == region_id
        vals = binary_mask[region]
        if method == "any":
            if np.any(vals > 0):
                refined[region] = 1
        else:
            if np.mean(vals > 0) >= 0.5:
                refined[region] = 1
    return refined


def extract_road_mask(results, height: int, width: int) -> np.ndarray:
    """Rasterize predicted YOLO segmentation polygons into a binary road mask."""
    road_mask = np.zeros((height, width), dtype=np.uint8)
    for result in results:
        if result.masks is None:
            continue
        for polygon in result.masks.xy:
            if polygon.size == 0:
                continue
            pts = np.round(polygon).astype(np.int32).reshape((-1, 1, 2))
            pts[:, :, 0] = np.clip(pts[:, :, 0], 0, width - 1)
            pts[:, :, 1] = np.clip(pts[:, :, 1], 0, height - 1)
            cv2.fillPoly(road_mask, [pts], 1)
    return road_mask


def apply_safe_area_subtraction(
    road_mask: np.ndarray,
    obstacle_boxes: Iterable[Sequence[int]],
) -> np.ndarray:
    """Exclude detected obstacle bounding boxes from the drivable road mask (vectorized)."""
    safe_mask = road_mask.copy()
    h, w = safe_mask.shape
    for x1, y1, x2, y2 in obstacle_boxes:
        x1_c, x2_c = max(0, x1), min(w, x2)
        y1_c, y2_c = max(0, y1), min(h, y2)
        if x2_c > x1_c and y2_c > y1_c:
            safe_mask[y1_c:y2_c, x1_c:x2_c] = 0
    return safe_mask


def compose_side_by_side(original: np.ndarray, annotated: np.ndarray) -> np.ndarray:
    """Place original input and segmented ADAS output side-by-side with clean header labels."""
    left = original.copy()
    right = annotated.copy()
    for panel, label in ((left, "Input Dashcam Frame"), (right, "YOLOv8l-Seg ADAS Output")):
        cv2.rectangle(panel, (10, 10), (320, 44), (0, 0, 0), -1)
        cv2.putText(
            panel,
            label,
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return np.hstack([left, right])


def process_frame(
    frame: np.ndarray,
    road_model: YOLO,
    conf: float,
    alpha: float,
    object_model: Optional[YOLO] = None,
    obstacle_classes: set[int] = DEFAULT_OBSTACLE_CLASSES,
    superpixel_method: str = "none",
    superpixel_segments: int = 500,
    side_by_side: bool = False,
) -> np.ndarray:
    """Run segmentation on a single BGR frame and return the annotated output frame."""
    h, w = frame.shape[:2]
    road_results = road_model.predict(frame, conf=conf, verbose=False)
    road_mask = extract_road_mask(road_results, h, w)

    if superpixel_method != "none" and np.any(road_mask):
        road_mask = refine_mask_slic(
            frame,
            road_mask,
            method=superpixel_method,
            n_segments=superpixel_segments,
        )

    obstacle_boxes = []
    obstacle_labels = []
    if object_model is not None:
        obj_results = object_model.predict(frame, conf=conf, verbose=False)
        for result in obj_results:
            if result.boxes is None:
                continue
            names = result.names or {}
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id in obstacle_classes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    score = float(box.conf[0])
                    obstacle_boxes.append((x1, y1, x2, y2))
                    obstacle_labels.append((x1, y1, f"{names.get(cls_id, cls_id)} {score:.2f}"))

        road_mask = apply_safe_area_subtraction(road_mask, obstacle_boxes)

    overlay = frame.copy()
    overlay[road_mask > 0] = ROAD_COLOR_BGR
    blended = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)

    for (x1, y1, x2, y2), (_, _, label) in zip(obstacle_boxes, obstacle_labels):
        cv2.rectangle(blended, (x1, y1), (x2, y2), OBSTACLE_COLOR_BGR, 2)
        cv2.putText(
            blended,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            OBSTACLE_COLOR_BGR,
            2,
            cv2.LINE_AA,
        )

    if side_by_side:
        return compose_side_by_side(frame, blended)
    return blended


def run_on_images(
    image_paths: list[Path],
    road_model: YOLO,
    args: argparse.Namespace,
    object_model: Optional[YOLO],
) -> None:
    save_dir = Path(args.save) if args.save else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    paths = image_paths[: args.max_frames] if args.max_frames else image_paths
    for img_path in paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue
        if args.resolution:
            frame = cv2.resize(frame, tuple(args.resolution))

        output = process_frame(
            frame=frame,
            road_model=road_model,
            conf=args.conf,
            alpha=args.alpha,
            object_model=object_model,
            superpixel_method=args.superpixel,
            superpixel_segments=args.n_segments,
            side_by_side=args.side_by_side,
        )
        if save_dir:
            out_file = save_dir / img_path.name
            cv2.imwrite(str(out_file), output)
        if not args.no_display:
            cv2.imshow("ADAS Indian Road Segmentation", output)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


def run_on_video(
    source: str | int,
    road_model: YOLO,
    args: argparse.Namespace,
    object_model: Optional[YOLO],
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = args.resolution[0] if args.resolution else int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = args.resolution[1] if args.resolution else int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_width = width * 2 if args.side_by_side else width

    writer = None
    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(save_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (out_width, height),
        )

    frame_count = 0
    start_time = time.perf_counter()

    try:
        while cap.isOpened():
            if args.max_frames and frame_count >= args.max_frames:
                break
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if args.resolution:
                frame = cv2.resize(frame, (width, height))

            output = process_frame(
                frame=frame,
                road_model=road_model,
                conf=args.conf,
                alpha=args.alpha,
                object_model=object_model,
                superpixel_method=args.superpixel,
                superpixel_segments=args.n_segments,
                side_by_side=args.side_by_side,
            )
            frame_count += 1

            if writer is not None:
                writer.write(output)

            if not args.no_display:
                cv2.imshow("ADAS Indian Road Segmentation", output)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        elapsed = max(time.perf_counter() - start_time, 1e-6)
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames in {elapsed:.2f}s ({frame_count / elapsed:.2f} FPS).")


def resolve_road_model_path(args: argparse.Namespace) -> str:
    if args.hf_repo:
        from hub.hf_loader import download_model

        local_path = download_model(
            repo_id=args.hf_repo,
            filename=args.hf_filename,
            local_dir=args.hf_cache_dir,
        )
        print(f"Using Hugging Face checkpoint: {local_path}")
        return str(local_path)
    return args.road_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Indian Road ADAS segmentation inference on video, images, or webcam."
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to video file, image file, directory of images, or webcam index (e.g., 0).",
    )
    parser.add_argument(
        "--road-model",
        type=str,
        default="weights/best.pt",
        help="Local path to fine-tuned YOLOv8-Seg road segmentation weights (.pt).",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional Hugging Face model repo ID to download model weights only (e.g., Thippeswammy/adas-indian-road-yolov8l-seg).",
    )
    parser.add_argument(
        "--hf-filename",
        type=str,
        default="best.pt",
        help="Checkpoint filename inside --hf-repo (default: best.pt).",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=str,
        default="weights",
        help="Local directory to store weights downloaded via --hf-repo (default: weights).",
    )
    parser.add_argument(
        "--object-model",
        type=str,
        default=None,
        help="Optional secondary YOLO model (e.g., yolo11x-seg.pt) for vehicle/obstacle safe-area subtraction.",
    )
    parser.add_argument("--conf", type=float, default=0.75, help="Confidence threshold (default: 0.75).")
    parser.add_argument("--alpha", type=float, default=0.5, help="Overlay transparency in [0, 1] (default: 0.5).")
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=None,
        help="Optional inference resize resolution (e.g., --resolution 854 480).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device (e.g., 'cuda', '0', or 'cpu'). Defaults to auto.",
    )
    parser.add_argument(
        "--superpixel",
        type=str,
        default="none",
        choices=["none", "majority", "any"],
        help="Optional SLIC superpixel post-processing mode.",
    )
    parser.add_argument(
        "--n-segments",
        type=int,
        default=500,
        help="Number of SLIC superpixels when --superpixel is enabled (default: 500).",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="Render input frame and ADAS output side-by-side (useful for demo videos and model cards).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on number of frames/images to process (useful for generating short demo clips).",
    )
    parser.add_argument("--save", type=str, default=None, help="Output video path or directory for images.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window (headless mode).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    road_model_path = resolve_road_model_path(args)
    road_model = YOLO(road_model_path)
    if args.device:
        road_model.to(args.device)

    object_model = None
    if args.object_model:
        object_model = YOLO(args.object_model)
        if args.device:
            object_model.to(args.device)

    if args.source.isdigit():
        run_on_video(int(args.source), road_model, args, object_model)
        return

    source_path = Path(args.source)
    if not source_path.exists():
        raise FileNotFoundError(f"Input source not found: {source_path}")

    if source_path.is_dir():
        images = sorted(
            p for p in source_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        run_on_images(images, road_model, args, object_model)
    elif source_path.suffix.lower() in IMAGE_EXTENSIONS:
        run_on_images([source_path], road_model, args, object_model)
    else:
        run_on_video(str(source_path), road_model, args, object_model)


if __name__ == "__main__":
    main()
