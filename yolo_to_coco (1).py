"""
YOLO -> COCO dataset converter.

Just fill in the CONFIG section below and run:
    python yolo_to_coco.py

Expected YOLO layout (standard Ultralytics style):
    images_dir/
        img1.jpg
        img2.jpg
        ...
    labels_dir/
        img1.txt
        img2.txt
        ...

Each label .txt line: class_id x_center y_center width height  (all normalized 0-1)
If an image has no corresponding .txt file (or an empty one), it's treated as
having no annotations (still included in COCO "images", just with no boxes).

classes_file: a .txt/.names file with one class name per line (index = class_id),
              OR a YOLO data.yaml with a "names" field — both are supported.
"""

import os
import json
import glob
from PIL import Image

# ============ CONFIG — EDIT THESE PATHS ============
CONFIG = {
    # One or more splits. Add/remove entries as needed.
    "splits": {
        "train": {
            "images_dir": r"D:\Internship data\dataset1.yolov11\train\images",
            "labels_dir": r"D:\Internship data\dataset1.yolov11\train\labels",
            "output_json": r"D:\Internship data\dataset1.yolov11\coco\train\train_coco.json",
        },
        "valid": {
            "images_dir": r"D:\Internship data\dataset1.yolov11\valid\images",
            "labels_dir": r"D:\Internship data\dataset1.yolov11\valid\labels",
            "output_json": r"D:\Internship data\dataset1.yolov11\coco\valid\valid_coco.json",
        },
        "test": {
            "images_dir": r"D:\Internship data\dataset1.yolov11\test\images",
            "labels_dir": r"D:\Internship data\dataset1.yolov11\test\labels",
            "output_json": r"D:\Internship data\dataset1.yolov11\coco\test\test_coco.json",
        },
    },
    # Path to classes file: either a plain .txt/.names (one class per line)
    # or a YOLO data.yaml (must contain a "names" list or dict).
    "classes_file": r"D:\Internship data\dataset1.yolov11\data.yaml",
    # If True, category ids start at 1 (COCO convention). If False, start at 0.
    "category_id_start_at_1": True,
    # Image file extensions to look for inside images_dir
    "image_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"],
}
# =====================================================


def load_classes(classes_file):
    if classes_file.lower().endswith((".yaml", ".yml")):
        import yaml  # pip install pyyaml
        with open(classes_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data["names"]
        if isinstance(names, dict):
            # e.g. {0: 'normal', 1: 'Wax', ...}
            names = [names[k] for k in sorted(names, key=lambda x: int(x))]
        return list(names)
    else:
        with open(classes_file, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]


def find_images(images_dir, extensions):
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(images_dir, f"*{ext}")))
        files.extend(glob.glob(os.path.join(images_dir, f"*{ext.upper()}")))
    return sorted(set(files))


def convert_split(images_dir, labels_dir, output_json, categories, id_offset):
    images = []
    annotations = []
    ann_id = 1
    img_id = 1

    image_paths = find_images(images_dir, CONFIG["image_extensions"])
    if not image_paths:
        print(f"  WARNING: no images found in {images_dir}")

    for img_path in image_paths:
        fname = os.path.basename(img_path)
        stem = os.path.splitext(fname)[0]

        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except Exception as e:
            print(f"  Skipping unreadable image {fname}: {e}")
            continue

        images.append({
            "id": img_id,
            "file_name": fname,
            "width": width,
            "height": height,
        })

        label_path = os.path.join(labels_dir, stem + ".txt")
        if os.path.exists(label_path):
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    xc, yc, w, h = map(float, parts[1:5])

                    # YOLO normalized -> absolute pixel COCO box [x_min, y_min, w, h]
                    box_w = w * width
                    box_h = h * height
                    x_min = (xc * width) - (box_w / 2)
                    y_min = (yc * height) - (box_h / 2)

                    # clip to image bounds just in case
                    x_min = max(0, min(x_min, width))
                    y_min = max(0, min(y_min, height))
                    box_w = max(0, min(box_w, width - x_min))
                    box_h = max(0, min(box_h, height - y_min))

                    annotations.append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cls_id + id_offset,
                        "bbox": [x_min, y_min, box_w, box_h],
                        "area": box_w * box_h,
                        "iscrowd": 0,
                        "segmentation": [],
                    })
                    ann_id += 1
        # if no label file exists, image is kept with zero annotations

        img_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)

    print(f"  {len(images)} images, {len(annotations)} annotations -> {output_json}")


def main():
    class_names = load_classes(CONFIG["classes_file"])
    id_offset = 1 if CONFIG["category_id_start_at_1"] else 0

    categories = [
        {"id": i + id_offset, "name": name, "supercategory": "none"}
        for i, name in enumerate(class_names)
    ]

    print(f"Loaded {len(class_names)} classes: {class_names}")

    for split_name, paths in CONFIG["splits"].items():
        print(f"\nConverting split: {split_name}")
        convert_split(
            paths["images_dir"],
            paths["labels_dir"],
            paths["output_json"],
            categories,
            id_offset,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
