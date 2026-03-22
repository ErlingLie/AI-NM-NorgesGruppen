from pathlib import Path
import json
import shutil
from collections import defaultdict, Counter

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from ultralytics import YOLO


ROOT = Path.home() / "project"
RAW = ROOT / "data_raw"
IMAGES_DIR = RAW / "images"
ANN_PATH = RAW / "annotations.json"

WORKDIR = ROOT / "work"
YOLO_ROOT = WORKDIR / "ngd_yolo"
RUNS_DIR = Path( "runs")
SPLIT_DIR = WORKDIR / "split_meta"

YOLO_ROOT.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

VAL_SIZE = 0.15
SEED = 42

MODEL_NAME = "yolov8s.pt"
IMG_SIZE = 960
BATCH = 4
EPOCHS = 80
DEVICE = 0
WORKERS = 4


def build_split_and_yolo_dataset():
    with open(ANN_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    id_to_image = {img["id"]: img for img in images}
    cat_id_to_name = {cat["id"]: cat["name"] for cat in categories}

    image_to_classes = defaultdict(set)
    image_to_ann_count = Counter()
    anns_by_image = defaultdict(list)

    for ann in annotations:
        image_id = ann["image_id"]
        cat_id = ann["category_id"]
        image_to_classes[image_id].add(cat_id)
        image_to_ann_count[image_id] += 1
        anns_by_image[image_id].append(ann)

    all_image_ids = np.array(sorted(id_to_image.keys()))
    all_cat_ids = sorted(cat_id_to_name.keys())
    cat_id_to_col = {cat_id: i for i, cat_id in enumerate(all_cat_ids)}

    Y = np.zeros((len(all_image_ids), len(all_cat_ids)), dtype=np.int8)
    for row, image_id in enumerate(all_image_ids):
        for cat_id in image_to_classes.get(image_id, []):
            Y[row, cat_id_to_col[cat_id]] = 1

    msss = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=VAL_SIZE,
        random_state=SEED,
    )
    train_idx, val_idx = next(msss.split(all_image_ids, Y))
    train_set = set(all_image_ids[train_idx].tolist())
    val_set = set(all_image_ids[val_idx].tolist())

    class_to_images = defaultdict(set)
    for image_id, cls_set in image_to_classes.items():
        for c in cls_set:
            class_to_images[c].add(image_id)

    def compute_presence(image_ids):
        counts = Counter()
        for img_id in image_ids:
            for c in image_to_classes[img_id]:
                counts[c] += 1
        return counts

    train_presence = compute_presence(train_set)
    val_presence = compute_presence(val_set)

    repair_targets = [c for c in all_cat_ids if len(class_to_images[c]) > 1 and val_presence[c] == 0]

    for c in repair_targets:
        candidates = list(class_to_images[c] & train_set)
        if not candidates:
            continue

        def candidate_score(img_id):
            cls = image_to_classes[img_id]
            rare_penalty = sum(1 for k in cls if train_presence[k] <= 1)
            size_penalty = len(cls)
            ann_penalty = image_to_ann_count[img_id]
            return (rare_penalty, size_penalty, ann_penalty)

        candidates.sort(key=candidate_score)

        chosen = None
        for img_id in candidates:
            safe = True
            for k in image_to_classes[img_id]:
                if train_presence[k] <= 1:
                    safe = False
                    break
            if safe:
                chosen = img_id
                break

        if chosen is not None:
            train_set.remove(chosen)
            val_set.add(chosen)
            for k in image_to_classes[chosen]:
                train_presence[k] -= 1
                val_presence[k] += 1

    for p in [
        YOLO_ROOT / "images/train",
        YOLO_ROOT / "images/val",
        YOLO_ROOT / "labels/train",
        YOLO_ROOT / "labels/val",
    ]:
        p.mkdir(parents=True, exist_ok=True)

    def coco_to_yolo(box, w, h):
        x, y, bw, bh = box
        xc = x + bw / 2.0
        yc = y + bh / 2.0
        return xc / w, yc / h, bw / w, bh / h

    for image_id, img_info in id_to_image.items():
        file_name = img_info["file_name"]
        width = img_info["width"]
        height = img_info["height"]

        src_img = IMAGES_DIR / file_name
        if not src_img.exists():
            src_img = IMAGES_DIR / Path(file_name).name
        if not src_img.exists():
            raise FileNotFoundError(f"Missing image: {file_name}")

        split = "val" if image_id in val_set else "train"
        dst_img = YOLO_ROOT / "images" / split / Path(file_name).name
        shutil.copy2(src_img, dst_img)

        label_path = YOLO_ROOT / "labels" / split / f"{Path(file_name).stem}.txt"
        lines = []
        for ann in anns_by_image.get(image_id, []):
            cls = int(ann["category_id"])
            xc, yc, bw, bh = coco_to_yolo(ann["bbox"], width, height)
            xc = min(max(xc, 0.0), 1.0)
            yc = min(max(yc, 0.0), 1.0)
            bw = min(max(bw, 1e-6), 1.0)
            bh = min(max(bh, 1e-6), 1.0)
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    names = [""] * (max(all_cat_ids) + 1)
    for cat in categories:
        names[int(cat["id"])] = str(cat["name"]).replace('"', "'")

    yaml_path = YOLO_ROOT / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {YOLO_ROOT}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("names:\n")
        for i, name in enumerate(names):
            f.write(f'  {i}: "{name}"\n')

    with open(SPLIT_DIR / "train_image_ids.json", "w", encoding="utf-8") as f:
        json.dump(sorted(int(x) for x in train_set), f)
    with open(SPLIT_DIR / "val_image_ids.json", "w", encoding="utf-8") as f:
        json.dump(sorted(int(x) for x in val_set), f)

    print("dataset yaml:", yaml_path)
    print("train images:", len(list((YOLO_ROOT / "images/train").iterdir())))
    print("val images:", len(list((YOLO_ROOT / "images/val").iterdir())))
    return yaml_path


def main():
    yaml_path = build_split_and_yolo_dataset()

    model = YOLO(MODEL_NAME)
    model.train(
        data=str(yaml_path),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        pretrained=True,
        optimizer="AdamW",
        lr0=8e-4,
        lrf=1e-2,
        weight_decay=5e-4,
        warmup_epochs=2.0,
        cos_lr=True,
        amp=True,
        cache=False,
        patience=20,
        close_mosaic=10,
        mosaic=0.3,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.04,
        scale=0.15,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.008,
        hsv_s=0.25,
        hsv_v=0.15,
        plots=False,
        val=True,
        project=str(RUNS_DIR),
        name="yolov8s_960_gcp",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
