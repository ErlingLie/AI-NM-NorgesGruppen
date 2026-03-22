#!/usr/bin/env python3
# victory_pipeline.py

from pathlib import Path
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
import re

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

    # competition training data
    raw_dir: Path = root / "data_raw"
    raw_images_dir: Path = raw_dir / "images"
    ann_path: Path = raw_dir / "annotations.json"

    # reference-image data
    ref_dir: Path = root / "ref_raw"
    ref_images_dir: Path = ref_dir / "images"
    ref_metadata_path: Path = ref_dir / "metadata.json"

    # outputs
    work_dir: Path = root / "work_victory"
    detector_ds_dir: Path = work_dir / "detector_oneclass"
    classifier_ds_dir: Path = work_dir / "classifier_data"
    meta_dir: Path = work_dir / "meta"
    runs_dir: Path = work_dir / "runs"

    # split
    val_frac: float = 0.15
    seed: int = 42

    # detector
    detector_model: str = "yolov8m.pt"
    detector_imgsz: int = 1536
    detector_batch: int = 2
    detector_epochs: int = 90
    detector_workers: int = 4
    detector_device: int = 0

    # matched detector crops
    match_iou_thr: float = 0.70
    match_det_conf: float = 0.05
    max_det_per_image: int = 500

    # classifier
    cls_imgsz: int = 224
    cls_batch: int = 64
    cls_epochs: int = 24
    cls_lr: float = 3e-4
    cls_weight_decay: float = 1e-4
    cls_num_workers: int = 4

    # crop generation
    crop_pad_frac: float = 0.04
    min_crop_side: int = 12
    max_gt_train_crops_per_class: int | None = 500
    max_det_train_crops_per_class: int | None = 500

    # checkpoint paths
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
# Utils
# ----------------------------

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def ensure_clean_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: Path):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def clip_xywh(x, y, w, h, W, H):
    x1 = max(0.0, min(float(W - 1), float(x)))
    y1 = max(0.0, min(float(H - 1), float(y)))
    x2 = max(x1 + 1.0, min(float(W), float(x + w)))
    y2 = max(y1 + 1.0, min(float(H), float(y + h)))
    return x1, y1, x2 - x1, y2 - y1


def box_xywh_to_xyxy(box):
    x, y, w, h = box
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return inter / union


def crop_with_pad(img: Image.Image, bbox_xywh, pad_frac=0.04, min_side=12):
    x, y, w, h = bbox_xywh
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
# Data loading
# ----------------------------

def load_competition_data():
    coco = load_json(cfg.ann_path)
    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    id_to_image = {int(img["id"]): img for img in images}
    anns_by_image = defaultdict(list)
    anns_by_cat = defaultdict(list)

    for ann in annotations:
        ann = dict(ann)
        ann["image_id"] = int(ann["image_id"])
        ann["category_id"] = int(ann["category_id"])
        anns_by_image[ann["image_id"]].append(ann)
        anns_by_cat[ann["category_id"]].append(ann)

    cat_ids = sorted(int(c["id"]) for c in categories)
    assert cat_ids == list(range(len(cat_ids))), "Expected category ids 0..N-1"

    return coco, id_to_image, anns_by_image, anns_by_cat, categories


def split_image_ids(id_to_image):
    image_ids = sorted(id_to_image.keys())
    rng = random.Random(cfg.seed)
    rng.shuffle(image_ids)
    n_val = max(1, int(round(len(image_ids) * cfg.val_frac)))
    val_ids = set(image_ids[:n_val])
    train_ids = set(image_ids[n_val:])
    return train_ids, val_ids




def norm_name(s: str) -> str:
    s = (s or "").upper().strip()
    s = s.replace("&", " OG ")
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_cat_to_product_code(categories, anns_by_cat, ref_products):
    # 1) build lookup tables from metadata
    code_to_prod = {str(p["product_code"]): p for p in ref_products}
    name_to_codes = defaultdict(list)
    for p in ref_products:
        name_to_codes[norm_name(p.get("product_name", ""))].append(str(p["product_code"]))

    cat_to_code = {}
    unmatched = []

    for cat in categories:
        cat_id = int(cat["id"])

        # A) best case: category itself has product_code
        if "product_code" in cat and str(cat["product_code"]) in code_to_prod:
            cat_to_code[cat_id] = str(cat["product_code"])
            continue

        # B) fallback: annotation-level product_code exists
        codes = [str(a.get("product_code", "")).strip() for a in anns_by_cat.get(cat_id, []) if str(a.get("product_code", "")).strip()]
        if len(codes) > 0:
            # majority vote
            cnt = Counter(codes)
            code, _ = cnt.most_common(1)[0]
            if code in code_to_prod:
                cat_to_code[cat_id] = code
                continue

        # C) fallback: exact normalized name match to metadata product_name
        cands = name_to_codes.get(norm_name(cat.get("name", "")), [])
        if len(cands) == 1:
            cat_to_code[cat_id] = cands[0]
            continue

        unmatched.append({
            "category_id": cat_id,
            "category_name": cat.get("name", ""),
        })

    return cat_to_code, unmatched


def index_reference_images():
    meta = load_json(cfg.ref_metadata_path)
    products = meta["products"]
    valid_codes = {str(p["product_code"]) for p in products if p.get("has_images", False)}

    ref_index = defaultdict(list)

    for p in cfg.ref_images_dir.rglob("*"):
        if not p.is_file() or not is_image(p):
            continue

        matched = None

        # Most robust: any path part equals a product_code
        for part in p.parts:
            if part in valid_codes:
                matched = part
                break

        # fallback: stem contains product_code
        if matched is None:
            stem = p.stem
            for code in valid_codes:
                if code in stem:
                    matched = code
                    break

        if matched is not None:
            ref_index[matched].append(p)

    return meta, products, ref_index


# ----------------------------
# Detector dataset
# ----------------------------

def write_detector_dataset(id_to_image, anns_by_image, train_ids, val_ids):
    ensure_clean_dir(cfg.detector_ds_dir)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        ensure_dir(cfg.detector_ds_dir / sub)

    for image_id, img_info in id_to_image.items():
        file_name = img_info["file_name"]
        src = cfg.raw_images_dir / file_name
        if not src.exists():
            src = cfg.raw_images_dir / Path(file_name).name
        if not src.exists():
            raise FileNotFoundError(file_name)

        split = "val" if image_id in val_ids else "train"
        dst_img = cfg.detector_ds_dir / "images" / split / Path(file_name).name
        shutil.copy2(src, dst_img)

        W = int(img_info["width"])
        H = int(img_info["height"])
        lines = []
        for ann in anns_by_image.get(image_id, []):
            x, y, w, h = clip_xywh(*ann["bbox"], W, H)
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
# Classifier datasets
# ----------------------------

def make_classifier_roots():
    roots = {
        "shelf_train": cfg.classifier_ds_dir / "shelf_train",
        "shelf_val": cfg.classifier_ds_dir / "shelf_val",
        "detector_train": cfg.classifier_ds_dir / "detector_train",
        "reference_train": cfg.classifier_ds_dir / "reference_train",
    }
    ensure_clean_dir(cfg.classifier_ds_dir)
    coco, _, _, _, categories = load_competition_data()
    for root in roots.values():
        for cat in categories:
            ensure_dir(root / f"{int(cat['id'])}")
    return roots


def write_gt_classifier_crops(id_to_image, anns_by_image, train_ids, val_ids):
    roots = make_classifier_roots()
    per_class_train = Counter()

    for image_id, img_info in id_to_image.items():
        file_name = img_info["file_name"]
        src = cfg.raw_images_dir / file_name
        if not src.exists():
            src = cfg.raw_images_dir / Path(file_name).name
        img = Image.open(src).convert("RGB")

        split = "val" if image_id in val_ids else "train"

        for j, ann in enumerate(anns_by_image.get(image_id, [])):
            cat_id = int(ann["category_id"])

            if split == "train" and cfg.max_gt_train_crops_per_class is not None:
                if per_class_train[cat_id] >= cfg.max_gt_train_crops_per_class:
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
                dst = roots["shelf_train"] / f"{cat_id}" / out_name
                per_class_train[cat_id] += 1
            else:
                dst = roots["shelf_val"] / f"{cat_id}" / out_name
            crop.save(dst, quality=95)


def write_reference_classifier_crops(cat_to_code, ref_index):
    ref_root = cfg.classifier_ds_dir / "reference_train"
    copied = 0
    matched_classes = 0

    for cat_id, code in cat_to_code.items():
        imgs = ref_index.get(code, [])
        if imgs:
            matched_classes += 1
        for k, p in enumerate(imgs):
            dst = ref_root / f"{cat_id}" / f"ref_{k:03d}{p.suffix.lower()}"
            shutil.copy2(p, dst)
            copied += 1

    save_json(
        {
            "matched_ref_classes": matched_classes,
            "copied_reference_images": copied,
        },
        cfg.meta_dir / "reference_copy_summary.json",
    )


# ----------------------------
# Torch datasets
# ----------------------------

class FolderDataset(Dataset):
    def __init__(self, root: Path, transform=None):
        self.root = root
        self.transform = transform
        self.samples = []
        if root.exists():
            for cls_dir in sorted(root.iterdir(), key=lambda p: int(p.name)):
                if not cls_dir.is_dir():
                    continue
                y = int(cls_dir.name)
                for p in cls_dir.iterdir():
                    if p.is_file() and is_image(p):
                        self.samples.append((p, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y


def make_transforms():
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = T.Compose([
        T.RandomResizedCrop(cfg.cls_imgsz, scale=(0.65, 1.0)),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12, hue=0.03),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    eval_tf = T.Compose([
        T.Resize((cfg.cls_imgsz, cfg.cls_imgsz)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    return train_tf, eval_tf


class CropClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.fc = nn.Linear(base.fc.in_features, num_classes)
        self.feat_dim = base.fc.in_features

    def extract(self, x):
        feat = self.backbone(x).flatten(1)
        return F.normalize(feat, dim=1)

    def forward(self, x, return_feat=False):
        feat_raw = self.backbone(x).flatten(1)
        logits = self.fc(feat_raw)
        if return_feat:
            return logits, F.normalize(feat_raw, dim=1)
        return logits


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
def harvest_detector_crops(id_to_image, anns_by_image, train_ids):
    out_root = cfg.classifier_ds_dir / "detector_train"
    per_class = Counter()
    detector = YOLO(str(cfg.detector_ckpt))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    matched_saved = 0
    for image_id in sorted(train_ids):
        img_info = id_to_image[image_id]
        file_name = img_info["file_name"]
        src = cfg.raw_images_dir / file_name
        if not src.exists():
            src = cfg.raw_images_dir / Path(file_name).name
        pil_img = Image.open(src).convert("RGB")

        gt_anns = anns_by_image.get(image_id, [])
        gt_boxes = [box_xywh_to_xyxy(a["bbox"]) for a in gt_anns]
        gt_cls = [int(a["category_id"]) for a in gt_anns]

        results = detector.predict(
            source=str(src),
            device=device,
            imgsz=cfg.detector_imgsz,
            conf=cfg.match_det_conf,
            iou=0.50,
            max_det=cfg.max_det_per_image,
            verbose=False,
            half=(device == "cuda"),
        )
        if len(results) == 0:
            continue

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue

        pred_boxes = r.boxes.xyxy.float().cpu().numpy()

        for k, pb in enumerate(pred_boxes):
            best_iou = -1.0
            best_j = -1
            for j, gb in enumerate(gt_boxes):
                v = iou_xyxy(pb, gb)
                if v > best_iou:
                    best_iou = v
                    best_j = j

            if best_iou < cfg.match_iou_thr or best_j < 0:
                continue

            cat_id = gt_cls[best_j]
            if cfg.max_det_train_crops_per_class is not None:
                if per_class[cat_id] >= cfg.max_det_train_crops_per_class:
                    continue

            x1, y1, x2, y2 = [float(x) for x in pb.tolist()]
            crop = crop_with_pad(
                pil_img,
                [x1, y1, x2 - x1, y2 - y1],
                pad_frac=cfg.crop_pad_frac,
                min_side=cfg.min_crop_side,
            )
            if crop is None:
                continue

            dst = out_root / f"{cat_id}" / f"img{image_id:05d}_pred{k:04d}.jpg"
            crop.save(dst, quality=95)
            per_class[cat_id] += 1
            matched_saved += 1

    save_json(
        {
            "matched_detector_crops_saved": matched_saved,
            "per_class_counts": dict(per_class),
        },
        cfg.meta_dir / "detector_crop_summary.json",
    )


@torch.no_grad()
def eval_classifier(model, loader, device):
    model.eval()
    n = 0
    correct1 = 0
    correct5 = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        top1 = logits.argmax(1)
        correct1 += (top1 == y).sum().item()
        k = min(5, logits.shape[1])
        topk = logits.topk(k, dim=1).indices
        correct5 += topk.eq(y[:, None]).any(dim=1).sum().item()
        n += y.size(0)
    return correct1 / max(1, n), correct5 / max(1, n)


def train_classifier(num_classes):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_tf, eval_tf = make_transforms()

    ds_shelf = FolderDataset(cfg.classifier_ds_dir / "shelf_train", transform=train_tf)
    ds_det = FolderDataset(cfg.classifier_ds_dir / "detector_train", transform=train_tf)
    ds_ref = FolderDataset(cfg.classifier_ds_dir / "reference_train", transform=train_tf)
    ds_val = FolderDataset(cfg.classifier_ds_dir / "shelf_val", transform=eval_tf)

    train_ds = ConcatDataset([ds_shelf, ds_det, ds_ref])

    combined_labels = [y for _, y in ds_shelf.samples] + [y for _, y in ds_det.samples] + [y for _, y in ds_ref.samples]
    freq = Counter(combined_labels)
    weights = [1.0 / math.sqrt(max(1, freq[y])) for y in combined_labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.cls_batch,
        sampler=sampler,
        num_workers=cfg.cls_num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=cfg.cls_batch,
        shuffle=False,
        num_workers=cfg.cls_num_workers,
        pin_memory=True,
    )

    model = CropClassifier(num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.cls_lr, weight_decay=cfg.cls_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.cls_epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc1 = -1.0
    for epoch in range(cfg.cls_epochs):
        model.train()
        total_loss = 0.0
        n_seen = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()

            total_loss += loss.item() * y.size(0)
            n_seen += y.size(0)

        sched.step()
        acc1, acc5 = eval_classifier(model, val_loader, device)
        train_loss = total_loss / max(1, n_seen)
        print(f"epoch {epoch+1:02d}/{cfg.cls_epochs} train_loss={train_loss:.4f} val_acc1={acc1:.4f} val_acc5={acc5:.4f}")

        if acc1 > best_acc1:
            best_acc1 = acc1
            ensure_dir(cfg.cls_ckpt.parent)
            torch.save({"model_state": model.state_dict()}, cfg.cls_ckpt)

    print(f"saved classifier to {cfg.cls_ckpt}")


@torch.no_grad()
def build_reference_bank(num_classes):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(cfg.cls_ckpt, map_location=device)
    model = CropClassifier(num_classes).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()

    _, eval_tf = make_transforms()
    ds_ref = FolderDataset(cfg.classifier_ds_dir / "reference_train", transform=eval_tf)
    loader = DataLoader(ds_ref, batch_size=cfg.cls_batch, shuffle=False, num_workers=cfg.cls_num_workers, pin_memory=True)

    protos = torch.zeros(num_classes, model.feat_dim, device=device)
    counts = torch.zeros(num_classes, device=device)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        feats = model.extract(x)
        for i in range(y.size(0)):
            protos[y[i]] += feats[i]
            counts[y[i]] += 1

    mask = counts > 0
    protos[mask] = F.normalize(protos[mask], dim=1)

    ensure_dir(cfg.proto_path.parent)
    torch.save(
        {
            "prototypes": protos.cpu(),
            "mask": mask.cpu(),
            "counts": counts.cpu(),
        },
        cfg.proto_path,
    )
    print(f"saved reference bank to {cfg.proto_path}")


# ----------------------------
# Prepare
# ----------------------------

def prepare():
    seed_everything(cfg.seed)
    ensure_dir(cfg.meta_dir)
    ensure_dir(cfg.runs_dir)

    coco, id_to_image, anns_by_image, anns_by_cat, categories = load_competition_data()
    train_ids, val_ids = split_image_ids(id_to_image)

    meta, products, ref_index = index_reference_images()
    cat_to_code, unmatched = build_cat_to_product_code(categories, anns_by_cat, products)

    save_json(sorted(train_ids), cfg.meta_dir / "train_ids.json")
    save_json(sorted(val_ids), cfg.meta_dir / "val_ids.json")
    save_json({str(k): v for k, v in cat_to_code.items()}, cfg.meta_dir / "cat_to_product_code.json")
    # save_json({str) for k unmatched}, cfg.meta_dir / "product_code_unmatched.json")
    save_json(
        {
            "total_products": meta["total_products"],
            "products_with_images": meta["products_with_images"],
            "products_without_images": meta["products_without_images"],
            "indexed_reference_codes": len(ref_index),
            "indexed_reference_images": int(sum(len(v) for v in ref_index.values())),
        },
        cfg.meta_dir / "reference_summary.json",
    )

    write_detector_dataset(id_to_image, anns_by_image, train_ids, val_ids)
    write_gt_classifier_crops(id_to_image, anns_by_image, train_ids, val_ids)
    write_reference_classifier_crops(cat_to_code, ref_index)
    print("prepare done")


# ----------------------------
# Main
# ----------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare")
    sub.add_parser("train_detector")
    sub.add_parser("make_detector_crops")
    sub.add_parser("train_classifier")
    sub.add_parser("build_reference_bank")
    sub.add_parser("all")

    args = parser.parse_args()

    seed_everything(cfg.seed)
    _, _, _, _, categories = load_competition_data()
    num_classes = len(categories)

    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "train_detector":
        train_detector()
    elif args.cmd == "make_detector_crops":
        _, id_to_image, anns_by_image, _, _ = load_competition_data()
        train_ids = set(load_json(cfg.meta_dir / "train_ids.json"))
        harvest_detector_crops(id_to_image, anns_by_image, train_ids)
    elif args.cmd == "train_classifier":
        train_classifier(num_classes)
    elif args.cmd == "build_reference_bank":
        build_reference_bank(num_classes)
    elif args.cmd == "all":
        prepare()
        train_detector()
        _, id_to_image, anns_by_image, _, _ = load_competition_data()
        train_ids = set(load_json(cfg.meta_dir / "train_ids.json"))
        harvest_detector_crops(id_to_image, anns_by_image, train_ids)
        train_classifier(num_classes)
        build_reference_bank(num_classes)


if __name__ == "__main__":
    main()
