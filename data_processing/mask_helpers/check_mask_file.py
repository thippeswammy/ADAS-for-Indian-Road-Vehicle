"""Visualize a YOLO segmentation polygon label overlaid on an image."""

import argparse
import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_polygons_from_label(label_path):
    polygons = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            coords = [float(x) for x in parts[1:]]
            polygons.append(np.array(coords, dtype=np.float32).reshape(-1, 2))
    return polygons


def check_mask(image_path, label_path, output_path=None):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")

    height, width = image.shape[:2]
    polygons = load_polygons_from_label(label_path)
    mask = np.zeros((height, width), dtype=np.uint8)

    for poly in polygons:
        pts = poly.copy()
        pts[:, 0] *= width
        pts[:, 1] *= height
        cv2.fillPoly(mask, [pts.astype(np.int32)], color=255)

    colored_mask = np.zeros_like(image)
    colored_mask[mask == 255] = [0, 0, 255]  # BGR red overlay
    overlay = cv2.addWeighted(image, 1.0, colored_mask, 0.5, 0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Image with Mask Overlay")
    axes[1].axis("off")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, bbox_inches="tight", dpi=150)
    else:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Overlay a YOLO polygon .txt label onto an image.")
    parser.add_argument("--image", required=True, help="Path to the input image.")
    parser.add_argument("--label", required=True, help="Path to the YOLO polygon .txt label file.")
    parser.add_argument("--output", default=None, help="Optional path to save the overlay figure.")
    args = parser.parse_args()
    check_mask(args.image, args.label, args.output)


if __name__ == "__main__":
    main()
