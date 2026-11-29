"""Save YOLOv8 convolutional filters and optional feature map activations to disk."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO


def resize_to_multiple_of_32(image):
    h, w = image.shape[:2]
    new_h = max(32, (h // 32) * 32)
    new_w = max(32, (w // 32) * 32)
    return cv2.resize(image, (new_w, new_h))


def main():
    parser = argparse.ArgumentParser(description="Export YOLOv8 convolutional filters and activations.")
    parser.add_argument("--model", type=str, default="weights/best.pt", help="Path to YOLOv8 .pt weights.")
    parser.add_argument("--image", type=str, required=True, help="Path to an input road image.")
    parser.add_argument("--out-dir", type=str, default="viz_output", help="Directory to save filters and feature maps.")
    parser.add_argument("--save-feature-maps", action="store_true", help="Also save per-channel activation maps.")
    args = parser.parse_args()

    yolo = YOLO(args.model)
    model = yolo.model.eval()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = resize_to_multiple_of_32(img)
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    layer_outputs = {}

    def get_activation(name):
        def hook(_module, _inp, output):
            layer_outputs[name] = output.detach().cpu()

        return hook

    for idx, layer in enumerate(model.model):
        if hasattr(layer, "conv"):
            layer.register_forward_hook(get_activation(f"layer_{idx}"))

    with torch.no_grad():
        _ = model(img_tensor)

    out_root = Path(args.out_dir)
    filters_dir = out_root / "filters"
    filters_dir.mkdir(parents=True, exist_ok=True)

    for idx, layer in enumerate(model.model):
        if hasattr(layer, "conv"):
            weights = layer.conv.weight.detach().cpu().numpy()
            out_ch, _in_ch, k_h, k_w = weights.shape

            layer_dir = filters_dir / f"layer_{idx}"
            layer_dir.mkdir(exist_ok=True)
            print(f"Layer {idx}: {out_ch} filters, size {k_h}x{k_w}")

            for f in range(out_ch):
                filt = weights[f, 0, :, :]
                filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-6)
                plt.imshow(filt, cmap="gray")
                plt.axis("off")
                plt.savefig(layer_dir / f"filter_{f}.png", bbox_inches="tight", pad_inches=0)
                plt.close()

    if args.save_feature_maps:
        fmaps_dir = out_root / "feature_maps"
        fmaps_dir.mkdir(parents=True, exist_ok=True)
        for name, fmap in layer_outputs.items():
            fmap = fmap.squeeze(0)
            layer_dir = fmaps_dir / name
            layer_dir.mkdir(exist_ok=True)
            print(f"Saving {fmap.shape[0]} channels from {name} -> {layer_dir}")
            for i in range(fmap.shape[0]):
                plt.imshow(fmap[i], cmap="viridis")
                plt.axis("off")
                plt.savefig(layer_dir / f"ch_{i}.png", bbox_inches="tight", pad_inches=0)
                plt.close()


if __name__ == "__main__":
    main()
