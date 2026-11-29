"""Convert Indian Driving Dataset (IDD 20k-II) polygon JSON files to YOLO segmentation format."""

import argparse
import json
import os

import cv2
import yaml


def convert_json_to_txt(json_file, output_txt_file, class_name_to_id):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    img_width = data["imgWidth"]
    img_height = data["imgHeight"]

    with open(output_txt_file, "w", encoding="utf-8") as out_file:
        for obj in data["objects"]:
            class_name = obj["label"]
            normalized_polygon = [
                (point[0] / img_width, point[1] / img_height)
                for point in obj["polygon"]
            ]
            if class_name not in class_name_to_id:
                class_name_to_id[class_name] = len(class_name_to_id)
            polygon_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in normalized_polygon)
            class_id = class_name_to_id[class_name]
            out_file.write(f"{class_id} {polygon_str}\n")


def convert_idd_dataset(source_img_dir, source_seg_dir, output_dir):
    class_name_to_id = {}
    for split in ("train", "valid", "test"):
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "labels"), exist_ok=True)

    count = 1
    for root, _, files in os.walk(source_img_dir):
        for filename in sorted(files):
            if not filename.lower().endswith(".jpg"):
                continue

            file_path = os.path.join(root, filename)
            rel_path = os.path.relpath(file_path, source_img_dir)
            parts = rel_path.split(os.sep)

            split_name = "valid"
            if parts[0] == "train":
                split_name = "train"
            elif parts[0] == "test":
                split_name = "test"

            json_rel = os.path.splitext(rel_path)[0]
            if json_rel.endswith("_leftImg8bit"):
                json_rel = json_rel[: -len("_leftImg8bit")]
            source_json = os.path.join(source_seg_dir, f"{json_rel}_gtFine_polygons.json")

            if os.path.exists(source_json):
                dest_img = os.path.join(output_dir, split_name, "images", f"File{count}.jpg")
                dest_lab = os.path.join(output_dir, split_name, "labels", f"File{count}.txt")
                img = cv2.imread(file_path)
                if img is not None:
                    cv2.imwrite(dest_img, img)
                    convert_json_to_txt(source_json, dest_lab, class_name_to_id)
                    count += 1

    id_to_name = {v: k for k, v in class_name_to_id.items()}
    yaml_data = {
        "path": os.path.abspath(output_dir),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(id_to_name),
        "names": id_to_name,
    }
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    print(f"Converted {count - 1} files. Saved dataset config to {yaml_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert IDD 20k-II polygon annotations to YOLO segmentation format.")
    parser.add_argument("--source-img-dir", required=True, help="Path to IDD Img directory (containing train/val/test).")
    parser.add_argument("--source-seg-dir", required=True, help="Path to IDD Seg directory containing *_gtFine_polygons.json.")
    parser.add_argument("--output-dir", required=True, help="Output directory for converted YOLO dataset.")
    args = parser.parse_args()
    convert_idd_dataset(args.source_img_dir, args.source_seg_dir, args.output_dir)


if __name__ == "__main__":
    main()
