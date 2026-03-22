#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms as T
from ultralytics import YOLO

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ----------------------------
# Config
# ----------------------------

@dataclass
class CFG:
    root: Path = Path.home() / "project"

    # training data
    raw_dir: Path = root / "data_raw"
    raw_images_dir: Path = raw_dir / "images"
    ann_path: Path = raw_dir / "annotations.json"

    # reference-image data
    ref_dir: Path = root / "ref_raw"
    ref_images_dir: Path = ref_dir / "images"      # recursive scan under here
    ref_metadata_path: Path = ref_dir / "metadata.json"

    # working dirs
    work_dir: Path = root / "work"
    detector_ds_dir: Path = work_dir / "detector_oneclass"
    classifier_ds_dir: Path = work_dir / "classifier_data"
    meta_dir: Path = work_dir / "meta"
    runs_dir: Path = work_dir / "runs"

    # split
    val_frac: float = 0.15
    seed: int = 42

    # detector
    detector_model: str = "yolov8l.pt"
    detector_imgsz: int = 1280
    detector_batch: int = 2
    detector_epochs: int = 80
    detector_workers: int = 4
    detector_device: int = 0

    # classifier
    cls_arch: str = "resnet18"
    cls_imgsz: int = 224
    cls_batch: int = 64
    cls_epochs: int = 18
    cls_lr: float = 3e-4
    cls_weight_decay: float = 1e-4
    cls_num_workers: int = 4

    # crop generation
    crop_pad_frac: float = 0.04
    min_crop_side: int = 12
    max_train_crops_per_class: int | None = 400

    # inference
    pred_conf: float = 0.08
    pred_iou: float = 0.50
    pred_max_det: int = 500
    proto_alpha: float = 0.70  # weight for reference prototype similarity

    @property
    def detector_yaml(self) -> Path:
        return self.detector_ds_dir / "dataset.yaml"

    @property
    def detector_ckpt(self) -> Path:
        return self.runs_dir / "detector" / "weights" / "best.pt"

    @property
    def cls_ckpt(self) -> Path:
        return self.runs_dir / "classifier_best.pt"

    @property
    def proto_path(self) -> Path:
        return self.runs_dir / "reference_bank.pt"


cfg = CFG()


# ----------------------------
# Small utils
# ----------------------------

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def ensure_clean_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: Path):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def norm_name(s: str) -> str:
    s = (s or "").upper().strip()
    s = s.replace("&", " OG ")
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_trailing_int(stem: str):
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else None


def clip_box_xywh(x, y, w, h, W, H):
    x1 = max(0, min(W - 1, x))
    y1 = max(0, min(H - 1, y))
    x2 = max(x1 + 1, min(W, x + w))
    y2 = max(y1 + 1, min(H, y + h))
    return x1, y1, x2 - x1, y2 - y1


def crop_with_pad(img: Image.Image, bbox, pad_frac=0.04, min_side=12):
    x, y, w, h = bbox
    W, H = img.size
    pad_x = max(2, int(w * pad_frac))
    pad_y = max(2, int(h * pad_frac))
    x1 = max(0, int(x - pad_x))
    y1 = max(0, int(y - pad_y))
    x2 = min(W, int(x + w + pad_x))
    y2 = min(H, int(y + h + pad_y))
    if (x2 - x1) < min_side or (y2 - y1) < min_side:
        return None
    return img.crop((x1, y1, x2, y2))


# ----------------------------
# Data loading and matching
# ----------------------------

def load_training_data():
    coco = load_json(cfg.ann_path)
    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    id_to_image = {int(x["id"]): x for x in images}
    anns_by_image = defaultdict(list)
    anns_by_cat = defaultdict(list)
    for ann in annotations:
        image_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
        anns_by_image[image_id].append(ann)
        anns_by_cat[cat_id].append(ann)

    cat_ids = sorted(int(c["id"]) for c in categories)
    assert cat_ids == list(range(len(cat_ids))), "Expected contiguous category IDs 0..N-1"

    return coco, id_to_image, anns_by_image, anns_by_cat, categories


def random_split_image_ids(id_to_image):
    image_ids = sorted(id_to_image.keys())
    rng = random.Random(cfg.seed)
    rng.shuffle(image_ids)
    n_val = max(1, int(round(len(image_ids) * cfg.val_frac)))
    val_ids = set(image_ids[:n_val])
    train_ids = set(image_ids[n_val:])
    return train_ids, val_ids


def load_reference_metadata():
    meta = load_json(cfg.ref_metadata_path)
    products = meta["products"]
    return meta, products


def build_cat_to_ref_code(categories, anns_by_cat, ref_products):
    # best-effort mapping:
    # 1) use category["product_code"] if present
    # 2) use annotation-level product_code majority vote if available
    # 3) exact normalized name match to metadata product_name
    code_to_prod = {str(p["product_code"]): p for p in ref_products}
    name_to_codes = defaultdict(list)
    for p in ref_products:
        name_to_codes[norm_name(p.get("product_name", ""))].append(str(p["product_code"]))

    cat_to_code = {}
    unmatched = []

    for cat in categories:
        cat_id = int(cat["id"])

        # A) direct category-level product_code
        if "product_code" in cat and str(cat["product_code"]) in code_to_prod:
            cat_to_code[cat_id] = str(cat["product_code"])
            continue

        # B) annotation-level majority vote if present in annotations.json
        ann_codes = [
            str(a.get("product_code", "")).strip()
            for a in anns_by_cat.get(cat_id, [])
            if str(a.get("product_code", "")).strip()
        ]
        if ann_codes:
            code, _ = Counter(ann_codes).most_common(1)[0]
            if code in code_to_prod:
                cat_to_code[cat_id] = code
                continue

        # C) exact normalized product-name match
        cands = name_to_codes.get(norm_name(cat.get("name", "")), [])
        if len(cands) == 1:
            cat_to_code[cat_id] = cands[0]
        else:
            unmatched.append({
                "category_id": cat_id,
                "category_name": cat.get("name", ""),
                "matched_product_code": None,
            })

    return cat_to_code, unmatched


def index_reference_images(ref_images_dir: Path, known_codes: set[str]):
    ref_index = defaultdict(list)

    search_root = ref_images_dir if ref_images_dir.exists() else cfg.ref_dir
    image_files = [p for p in search_root.rglob("*") if p.is_file() and is_image(p)]

    for p in image_files:
        found = None

        # Most robust: any directory or filename stem contains the product code
        for part in p.parts:
            if part in known_codes:
                found = part
                break

        if found is None:
            stem = p.stem
            for code in known_codes:
                if code in stem:
                    found = code
                    break

        if found is not None:
            ref_index[found].append(p)

    return ref_index


# ----------------------------
# Detector dataset
# ----------------------------

def write_detector_oneclass_dataset(id_to_image, anns_by_image, train_ids, val_ids):
    ensure_clean_dir(cfg.detector_ds_dir)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        ensure_dir(cfg.detector_ds_dir / sub)

    for image_id, img_info in id_to_image.items():
        file_name = img_info["file_name"]
        src = cfg.raw_images_dir / file_name
        if not src.exists():
            src = cfg.raw_images_dir / Path(file_name).name
        if not src.exists():
            raise FileNotFoundError(f"Missing image: {file_name}")

        split = "val" if image_id in val_ids else "train"
        dst_img = cfg.detector_ds_dir / "images" / split / Path(file_name).name
        shutil.copy2(src, dst_img)

        W = int(img_info["width"])
        H = int(img_info["height"])
        lines = []
        for ann in anns_by_image.get(image_id, []):
            x, y, w, h = ann["bbox"]
            x, y, w, h = clip_box_xywh(x, y, w, h, W, H)
            xc = (x + w / 2.0) / W
            yc = (y + h / 2.0) / H
            lines.append(f"0 {xc:.6f} {yc:.6f} {w / W:.6f} {h / H:.6f}")

        label_path = cfg.detector_ds_dir / "labels" / split / f"{Path(file_name).stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")

    cfg.detector_yaml.write_text(
        f"""path: {cfg.detector_ds_dir}
train: images/train
val: images/val
names:
  0: "product"
""",
        encoding="utf-8",
    )


# ----------------------------
# Classifier dataset
# ----------------------------

def write_classifier_dataset(id_to_image, anns_by_image, categories, train_ids, val_ids, cat_to_code, ref_index):
    ensure_clean_dir(cfg.classifier_ds_dir)

    shelf_train_root = cfg.classifier_ds_dir / "shelf_train"
    shelf_val_root = cfg.classifier_ds_dir / "shelf_val"
    ref_root = cfg.classifier_ds_dir / "reference_train"

    cat_ids = sorted(int(c["id"]) for c in categories)
    for cat_id in cat_ids:
        ensure_dir(shelf_train_root / f"{cat_id}")
        ensure_dir(shelf_val_root / f"{cat_id}")
        ensure_dir(ref_root / f"{cat_id}")

    # limit shelf train crops per class a bit to avoid extreme imbalance
    train_per_class = Counter()

    for image_id, img_info in id_to_image.items():
        split = "val" if image_id in val_ids else "train"
        file_name = img_info["file_name"]
        src = cfg.raw_images_dir / file_name
        if not src.exists():
            src = cfg.raw_images_dir / Path(file_name).name
        img = Image.open(src).convert("RGB")

        for j, ann in enumerate(anns_by_image.get(image_id, [])):
            cat_id = int(ann["category_id"])
            if split == "train" and cfg.max_train_crops_per_class is not None:
                if train_per_class[cat_id] >= cfg.max_train_crops_per_class:
                    continue

            crop = crop_with_pad(
                img,
                ann["bbox"],
                pad_frac=cfg.crop_pad_frac,
                min_side=cfg.min_crop_side,
            )
            if crop is None:
                continue

            out_name = f"img{image_id:05d}_ann{j:04d}.jpg"
            if split == "train":
                dst = shelf_train_root / f"{cat_id}" / out_name
                train_per_class[cat_id] += 1
            else:
                dst = shelf_val_root / f"{cat_id}" / out_name
            crop.save(dst, quality=95)

    # copy reference images into classifier train set where matched
    copied_ref = 0
    matched_classes = 0
    for cat_id, code in cat_to_code.items():
        imgs = ref_index.get(code, [])
        if imgs:
            matched_classes += 1
        for k, p in enumerate(imgs):
            dst = ref_root / f"{cat_id}" / f"ref_{k:03d}{p.suffix.lower()}"
            shutil.copy2(p, dst)
            copied_ref += 1

    info = {
        "matched_ref_classes": matched_classes,
        "copied_reference_images": copied_ref,
        "cat_to_ref_code": {str(k): v for k, v in cat_to_code.items()},
    }
    save_json(info, cfg.meta_dir / "reference_match_info.json")


# ----------------------------
# Torch datasets / model
# ----------------------------

class ClassFolderDataset(Dataset):
    def __init__(self, root: Path, transform=None):
        self.root = root
        self.transform = transform
        self.samples = []
        self.class_counts = Counter()

        if root.exists():
            for cls_dir in sorted(root.iterdir(), key=lambda p: int(p.name)):
                if not cls_dir.is_dir():
                    continue
                y = int(cls_dir.name)
                for p in cls_dir.iterdir():
                    if p.is_file() and is_image(p):
                        self.samples.append((p, y))
                        self.class_counts[y] += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y, str(path)


def make_transforms(imgsz=224):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    mean = weights.transforms().mean
    std = weights.transforms().std

    train_tf = T.Compose([
        T.RandomResizedCrop(imgsz, scale=(0.65, 1.0)),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12, hue=0.03),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

    eval_tf = T.Compose([
        T.Resize((imgsz, imgsz)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    return train_tf, eval_tf


class CropClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.fc = nn.Linear(base.fc.in_features, num_classes)
        self.feat_dim = base.fc.in_features

    def extract(self, x):
        feat = self.backbone(x).flatten(1)
        feat = F.normalize(feat, dim=1)
        return feat

    def forward(self, x, return_feat=False):
        feat_raw = self.backbone(x).flatten(1)
        logits = self.fc(feat_raw)
        if return_feat:
            return logits, F.normalize(feat_raw, dim=1)
        return logits


def make_loaders(num_classes):
    train_tf, eval_tf = make_transforms(cfg.cls_imgsz)

    ds_shelf_train = ClassFolderDataset(cfg.classifier_ds_dir / "shelf_train", transform=train_tf)
    ds_ref_train = ClassFolderDataset(cfg.classifier_ds_dir / "reference_train", transform=train_tf)
    ds_val = ClassFolderDataset(cfg.classifier_ds_dir / "shelf_val", transform=eval_tf)

    train_ds = ConcatDataset([ds_shelf_train, ds_ref_train])

    # build class-balanced sampler
    combined_labels = []
    for ds in [ds_shelf_train, ds_ref_train]:
        combined_labels.extend([y for _, y in ds.samples])

    freq = Counter(combined_labels)
    sample_weights = [1.0 / math.sqrt(max(1, freq[y])) for y in combined_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.cls_batch,
        sampler=sampler,
        num_workers=cfg.cls_num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        ds_val,
        batch_size=cfg.cls_batch,
        shuffle=False,
        num_workers=cfg.cls_num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader, eval_tf


# ----------------------------
# Training
# ----------------------------

def train_detector():
    model = YOLO(cfg.detector_model)
    model.train(
        data=str(cfg.detector_yaml),
        epochs=cfg.detector_epochs,
        imgsz=cfg.detector_imgsz,
        batch=cfg.detector_batch,
        device=cfg.detector_device,
        workers=cfg.detector_workers,
        pretrained=True,
        optimizer="AdamW",
        lr0=6e-4,
        lrf=1e-2,
        weight_decay=5e-4,
        warmup_epochs=3.0,
        cos_lr=True,
        amp=True,
        cache=False,
        patience=20,
        close_mosaic=10,
        mosaic=0.2,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.05,
        scale=0.15,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.008,
        hsv_s=0.25,
        hsv_v=0.16,
        plots=False,
        val=True,
        project=str(cfg.runs_dir),
        name="detector",
        exist_ok=True,
    )


@torch.no_grad()
def evaluate_classifier(model, loader, device):
    model.eval()
    n = 0
    correct1 = 0
    correct5 = 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        top1 = logits.argmax(1)
        correct1 += (top1 == y).sum().item()

        k = min(5, logits.shape[1])
        topk = logits.topk(k, dim=1).indices
        correct5 += topk.eq(y[:, None]).any(dim=1).sum().item()
        n += y.size(0)

    return {
        "acc1": correct1 / max(1, n),
        "acc5": correct5 / max(1, n),
    }


def train_classifier(num_classes: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CropClassifier(num_classes).to(device)
    train_loader, val_loader, _ = make_loaders(num_classes)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.cls_lr, weight_decay=cfg.cls_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.cls_epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc1 = -1.0
    for epoch in range(cfg.cls_epochs):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()

            running_loss += loss.item() * y.size(0)
            n_seen += y.size(0)

        sched.step()
        val_stats = evaluate_classifier(model, val_loader, device)
        train_loss = running_loss / max(1, n_seen)

        print(
            f"epoch {epoch+1:02d}/{cfg.cls_epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_acc1={val_stats['acc1']:.4f} | "
            f"val_acc5={val_stats['acc5']:.4f}"
        )

        if val_stats["acc1"] > best_acc1:
            best_acc1 = val_stats["acc1"]
            ensure_dir(cfg.cls_ckpt.parent)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "num_classes": num_classes,
                    "arch": cfg.cls_arch,
                    "imgsz": cfg.cls_imgsz,
                },
                cfg.cls_ckpt,
            )

    print(f"best classifier saved to {cfg.cls_ckpt}")


# ----------------------------
# Reference prototypes
# ----------------------------

@torch.no_grad()
def build_reference_prototypes(num_classes: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(cfg.cls_ckpt, map_location=device)
    model = CropClassifier(num_classes).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, eval_tf = make_transforms(cfg.cls_imgsz)

    ref_ds = ClassFolderDataset(cfg.classifier_ds_dir / "reference_train", transform=eval_tf)
    ref_loader = DataLoader(
        ref_ds, batch_size=cfg.cls_batch, shuffle=False, num_workers=cfg.cls_num_workers, pin_memory=True
    )

    sums = torch.zeros(num_classes, model.feat_dim, device=device)
    counts = torch.zeros(num_classes, device=device)

    for x, y, _ in ref_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        feats = model.extract(x)
        for i in range(y.size(0)):
            sums[y[i]] += feats[i]
            counts[y[i]] += 1

    mask = counts > 0
    protos = torch.zeros_like(sums)
    protos[mask] = F.normalize(sums[mask], dim=1)

    ensure_dir(cfg.proto_path.parent)
    torch.save(
        {
            "prototypes": protos.cpu(),
            "mask": mask.cpu(),
            "counts": counts.cpu(),
        },
        cfg.proto_path,
    )
    print(f"saved prototypes to {cfg.proto_path}")


# ----------------------------
# Inference
# ----------------------------

@torch.no_grad()
def classify_crop(crop: Image.Image, model, eval_tf, device, proto_pack=None):
    x = eval_tf(crop).unsqueeze(0).to(device)
    logits, feat = model(x, return_feat=True)
    logp = F.log_softmax(logits, dim=1)

    if proto_pack is not None:
        protos = proto_pack["prototypes"].to(device)
        mask = proto_pack["mask"].to(device)
        sims = feat @ protos.T
        sims[:, ~mask] = 0.0
        final = logp + cfg.proto_alpha * sims
    else:
        final = logp

    probs = F.softmax(final, dim=1)
    pred = int(probs.argmax(1).item())
    cls_prob = float(probs[0, pred].item())
    return pred, cls_prob


@torch.no_grad()
def predict_folder(input_dir: Path, output_json: Path, num_classes: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # detector
    detector = YOLO(str(cfg.detector_ckpt))

    # classifier
    cls_state = torch.load(cfg.cls_ckpt, map_location=device)
    model = CropClassifier(num_classes).to(device)
    model.load_state_dict(cls_state["model_state"])
    model.eval()

    _, eval_tf = make_transforms(cfg.cls_imgsz)

    proto_pack = None
    if cfg.proto_path.exists():
        proto_pack = torch.load(cfg.proto_path, map_location="cpu")

    preds = []
    image_paths = sorted([p for p in input_dir.iterdir() if p.is_file() and is_image(p)])

    for img_path in image_paths:
        image_id = extract_trailing_int(img_path.stem)
        if image_id is None:
            raise ValueError(f"Could not infer image_id from file name: {img_path.name}")

        pil_img = Image.open(img_path).convert("RGB")

        results = detector.predict(
            source=str(img_path),
            device=device,
            imgsz=cfg.detector_imgsz,
            conf=cfg.pred_conf,
            iou=cfg.pred_iou,
            max_det=cfg.pred_max_det,
            verbose=False,
        )

        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue

            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()

            for box, det_conf in zip(xyxy, confs):
                x1, y1, x2, y2 = map(float, box.tolist())
                bbox = [x1, y1, x2 - x1, y2 - y1]
                crop = crop_with_pad(pil_img, bbox, pad_frac=cfg.crop_pad_frac, min_side=cfg.min_crop_side)
                if crop is None:
                    continue

                pred_cls, cls_prob = classify_crop(crop, model, eval_tf, device, proto_pack)
                score = float(det_conf) * float(cls_prob)

                preds.append({
                    "image_id": int(image_id),
                    "category_id": int(pred_cls),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                    "score": round(score, 6),
                })

    ensure_dir(output_json.parent)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(preds, f)

    print(f"wrote {len(preds)} predictions to {output_json}")


# ----------------------------
# Prepare pipeline assets
# ----------------------------

def prepare():
    seed_everything(cfg.seed)
    ensure_dir(cfg.meta_dir)
    ensure_dir(cfg.runs_dir)

    coco, id_to_image, anns_by_image, anns_by_cat, categories = load_training_data()
    train_ids, val_ids = random_split_image_ids(id_to_image)

    save_json(sorted(train_ids), cfg.meta_dir / "train_ids.json")
    save_json(sorted(val_ids), cfg.meta_dir / "val_ids.json")

    meta, ref_products = load_reference_metadata()

    known_codes = {str(p["product_code"]) for p in ref_products}
    ref_index = index_reference_images(cfg.ref_images_dir, known_codes)

    cat_to_code, unmatched = build_cat_to_ref_code(categories, anns_by_cat, ref_products)
    save_json({str(k): v for k, v in cat_to_code.items()}, cfg.meta_dir / "cat_to_ref_code.json")
    save_json(unmatched, cfg.meta_dir / "unmatched_categories.json")

    # helpful diagnostics
    save_json(
        {
            "metadata_total_products": meta.get("total_products"),
            "metadata_products_with_images": meta.get("products_with_images"),
            "metadata_products_without_images": meta.get("products_without_images"),
            "indexed_codes_with_files": len(ref_index),
            "indexed_reference_images": int(sum(len(v) for v in ref_index.values())),
            "mapped_categories": len(cat_to_code),
            "unmatched_categories": len(unmatched),
        },
        cfg.meta_dir / "prepare_summary.json",
    )

    write_detector_oneclass_dataset(id_to_image, anns_by_image, train_ids, val_ids)
    write_classifier_dataset(id_to_image, anns_by_image, categories, train_ids, val_ids, cat_to_code, ref_index)

    print("prepare complete")


# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare")
    sub.add_parser("train_detector")
    sub.add_parser("train_classifier")
    sub.add_parser("build_prototypes")

    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--input", required=True, type=str)
    p_pred.add_argument("--output", required=True, type=str)

    sub.add_parser("all")

    args = parser.parse_args()
    seed_everything(cfg.seed)

    # num_classes comes from COCO categories
    coco, _, _, _, categories = load_training_data()
    num_classes = len(categories)

    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "train_detector":
        train_detector()
    elif args.cmd == "train_classifier":
        train_classifier(num_classes)
    elif args.cmd == "build_prototypes":
        build_reference_prototypes(num_classes)
    elif args.cmd == "predict":
        predict_folder(Path(args.input), Path(args.output), num_classes)
    elif args.cmd == "all":
        prepare()
        train_detector()
        train_classifier(num_classes)
        build_reference_prototypes(num_classes)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
