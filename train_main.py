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
YOLO_REPEAT_ROOT = WORKDIR / "ngd_yolo_repeat"
RUNS_DIR = WORKDIR / "runs"
SPLIT_DIR = WORKDIR / "split_meta"

YOLO_ROOT.mkdir(parents=True, exist_ok=True)
YOLO_REPEAT_ROOT.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

VAL_SIZE = 0.15
SEED = 42

MODEL_NAME = "yolov8m.pt"   # fallback to yolov8s.pt if memory gets tight
IMG_SIZE = 1200
BATCH = 4
EPOCHS = 120
DEVICE = 0
WORKERS = 4

USE_REPEAT_FACTOR = True
MAX_REPEAT = 3
RARE_FREQ_THRESH = 3


def build_split():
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

    return coco, id_to_image, anns_by_image, categories, train_set, val_set, image_to_classes


def write_yolo_dataset(base_root, coco, id_to_image, anns_by_image, categories, train_set, val_set):
    for p in [
        base_root / "images/train",
        base_root / "images/val",
        base_root / "labels/train",
        base_root / "labels/val",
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
        dst_img = base_root / "images" / split / Path(file_name).name
        shutil.copy2(src_img, dst_img)

        label_path = base_root / "labels" / split / f"{Path(file_name).stem}.txt"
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

    all_cat_ids = sorted(cat["id"] for cat in categories)
    names = [""] * (max(all_cat_ids) + 1)
    for cat in categories:
        names[int(cat["id"])] = str(cat["name"]).replace('"', "'")

    yaml_path = base_root / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {base_root}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("names:\n")
        for i, name in enumerate(names):
            f.write(f'  {i}: "{name}"\n')

    return yaml_path


def build_repeat_dataset(src_root, dst_root, train_set, image_to_classes):
    for p in [
        dst_root / "images/train",
        dst_root / "images/val",
        dst_root / "labels/train",
        dst_root / "labels/val",
    ]:
        p.mkdir(parents=True, exist_ok=True)

    # copy val exactly once
    for sub in ["images/val", "labels/val"]:
        for fp in (src_root / sub).iterdir():
            shutil.copy2(fp, dst_root / sub / fp.name)

    train_presence = Counter()
    for img_id in train_set:
        for c in image_to_classes[img_id]:
            train_presence[c] += 1

    def repeat_factor_for_image(img_id):
        rare_classes = [c for c in image_to_classes[img_id] if train_presence[c] <= RARE_FREQ_THRESH]
        if not rare_classes:
            return 1
        rarity = max((RARE_FREQ_THRESH + 1 - train_presence[c]) for c in rare_classes)
        return int(min(MAX_REPEAT, max(1, 1 + rarity)))

    for img_id in sorted(train_set):
        img_name = None
        for cand in (src_root / "images/train").iterdir():
            if cand.stem == f"img_{img_id:05d}" or cand.stem.endswith(f"{img_id:05d}"):
                img_name = cand.name
                break
        if img_name is None:
            # fallback: match by suffix stem number
            matches = [p for p in (src_root / "images/train").iterdir() if p.stem.split("_")[-1] == str(img_id).zfill(5)]
            if not matches:
                continue
            img_name = matches[0].name

        stem = Path(img_name).stem
        suffix = Path(img_name).suffix
        src_img = src_root / "images/train" / img_name
        src_lbl = src_root / "labels/train" / f"{stem}.txt"

        rep = repeat_factor_for_image(img_id)
        for k in range(rep):
            out_img_name = f"{stem}__rep{k}{suffix}"
            out_lbl_name = f"{stem}__rep{k}.txt"
            shutil.copy2(src_img, dst_root / "images/train" / out_img_name)
            shutil.copy2(src_lbl, dst_root / "labels/train" / out_lbl_name)

    shutil.copy2(src_root / "dataset.yaml", dst_root / "dataset.yaml")


def rewrite_yaml_path(yaml_path, new_root):
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    lines[0] = f"path: {new_root}"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    coco, id_to_image, anns_by_image, categories, train_set, val_set, image_to_classes = build_split()

    with open(SPLIT_DIR / "train_image_ids.json", "w", encoding="utf-8") as f:
        json.dump(sorted(int(x) for x in train_set), f)
    with open(SPLIT_DIR / "val_image_ids.json", "w", encoding="utf-8") as f:
        json.dump(sorted(int(x) for x in val_set), f)

    yaml_path = write_yolo_dataset(
        YOLO_ROOT, coco, id_to_image, anns_by_image, categories, train_set, val_set
    )

    train_yaml = yaml_path
    if USE_REPEAT_FACTOR:
        build_repeat_dataset(YOLO_ROOT, YOLO_REPEAT_ROOT, train_set, image_to_classes)
        rewrite_yaml_path(YOLO_REPEAT_ROOT / "dataset.yaml", YOLO_REPEAT_ROOT)
        train_yaml = YOLO_REPEAT_ROOT / "dataset.yaml"

    model = YOLO(MODEL_NAME)
    model.train(
        data=str(train_yaml),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        pretrained=True,
        optimizer="AdamW",
        lr0=6e-4,
        lrf=1e-2,
        weight_decay=5e-4,
        warmup_epochs=3.0,
        cos_lr=True,
        amp=True,
        cache=False,
        patience=25,
        close_mosaic=15,
        mosaic=0.4,
        mixup=0.02,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.05,
        scale=0.20,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.008,
        hsv_s=0.30,
        hsv_v=0.18,
        plots=False,
        val=True,
        project=str(RUNS_DIR),
        name="yolov8m_960_competitive",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
