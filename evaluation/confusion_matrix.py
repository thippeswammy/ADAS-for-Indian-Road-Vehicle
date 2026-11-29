"""Plot raw and percentage pixel-level confusion matrices for road segmentation."""

import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def confusionMatrix(cm, output_dir="outputs/confusion_matrix", show=False):
    os.makedirs(output_dir, exist_ok=True)
    print("Confusion Matrix:\n", cm)

    fig1 = plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Road", "Background"],
        yticklabels=["Road", "Background"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix for YOLOv8-Segment (Pixel-Level)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    with open(os.path.join(output_dir, "confusion_matrix.pickle"), "wb") as f:
        pickle.dump(fig1, f)
    if show:
        plt.show()
    plt.close(fig1)

    cmp = cm / cm.sum(axis=1, keepdims=True) * 100
    fig2 = plt.figure(figsize=(8, 6))
    sns.heatmap(
        cmp,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        cbar=True,
        xticklabels=["Road", "Background"],
        yticklabels=["Road", "Background"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix for YOLOv8-Segment (Pixel-Level) in Percentages")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix_percentages.png"), dpi=300)
    with open(os.path.join(output_dir, "confusion_matrix_percentages.pickle"), "wb") as f:
        pickle.dump(fig2, f)
    if show:
        plt.show()
    plt.close(fig2)


def main():
    parser = argparse.ArgumentParser(description="Generate pixel-level confusion matrix heatmaps.")
    parser.add_argument(
        "--values",
        type=int,
        nargs=4,
        default=[57969198688, 5292245997, 1103695586, 72890590929],
        metavar=("TP", "FN", "FP", "TN"),
        help="Four confusion matrix entries: TP FN FP TN.",
    )
    parser.add_argument("--output-dir", default="outputs/confusion_matrix", help="Directory to save plots.")
    parser.add_argument("--show", action="store_true", help="Display plots interactively.")
    args = parser.parse_args()

    tp, fn, fp, tn = args.values
    cm = np.array([[tp, fn], [fp, tn]])
    confusionMatrix(cm, output_dir=args.output_dir, show=args.show)


if __name__ == "__main__":
    main()
