import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

import torch

# --- ADD THIS PATCH BEFORE IMPORTING YOLO ---
# This forces torch.load to behave like PyTorch < 2.6
_original_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms as T
from torchvision.ops import nms
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent

NUM_CLASSES = 356  # category_id 0..355 in your trained setup

DET_WEIGHTS = str(BASE_DIR / "detector.pt")
CLS_WEIGHTS = str(BASE_DIR / "classifier_state.pt")
REFERENCE_BANK = str(BASE_DIR / "reference_bank.pt")

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# Detector settings
DET_IMGSZ_FULL = 1280
DET_IMGSZ_TILE = 1280
DET_CONF = 0.10
DET_IOU = 0.50
DET_MAX_DET = 800

# Merge settings
MERGE_NMS_IOU = 0.35
AFTER_NMS_MAX = 100

# Classifier settings
CLS_IMGSZ = 224
CLS_BATCH = 64

# Crop settings
CROP_PAD_FRAC = 0.04
MIN_CROP_SIDE = 12

# Prototype and score blending
PROTO_ALPHA = 0.60
CLS_SCORE_GAMMA = 0.35


class CropClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        base = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.fc = nn.Linear(base.fc.in_features, num_classes)

    def forward(self, x, return_feat=False):
        feat_raw = self.backbone(x).flatten(1)
        logits = self.fc(feat_raw)
        if return_feat:
            feat = F.normalize(feat_raw, dim=1)
            return logits, feat
        return logits


def register_safe_globals():
    # Helps torch 2.6 + ultralytics 8.1.0 load .pt checkpoints more reliably
    try:
        from torch.nn import Sequential
        from ultralytics.nn.tasks import (
            BaseModel,
            ClassificationModel,
            DetectionModel,
            SegmentationModel,
        )
        from ultralytics.nn.modules import (
            Bottleneck,
            C2f,
            Concat,
            Conv,
            DFL,
            Detect,
            SPPF,
        )

        torch.serialization.add_safe_globals([
            Sequential,
            BaseModel,
            ClassificationModel,
            DetectionModel,
            SegmentationModel,
            Bottleneck,
            C2f,
            Concat,
            Conv,
            DFL,
            Detect,
            SPPF,
        ])
    except Exception:
        # If the current runtime doesn't need this, continue silently
        pass


def parse_image_id(path):
    m = re.search(r"(\d+)$", path.stem)
    if m is None:
        raise ValueError(f"Could not parse image_id from filename: {path.name}")
    return int(m.group(1))


def round1(x):
    return round(float(x), 1)


def clip_box_xyxy(x1, y1, x2, y2, W, H):
    x1 = max(0.0, min(float(W - 1), float(x1)))
    y1 = max(0.0, min(float(H - 1), float(y1)))
    x2 = max(x1 + 1.0, min(float(W), float(x2)))
    y2 = max(y1 + 1.0, min(float(H), float(y2)))
    return x1, y1, x2, y2


def build_classifier_transform():
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    return T.Compose([
        T.Resize((CLS_IMGSZ, CLS_IMGSZ), interpolation=Image.Resampling.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def crop_xyxy_with_pad(img, x1, y1, x2, y2, pad_frac, min_side):
    W, H = img.size
    bw = x2 - x1
    bh = y2 - y1

    pad_x = max(2.0, bw * pad_frac)
    pad_y = max(2.0, bh * pad_frac)

    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(W, int(x2 + pad_x))
    cy2 = min(H, int(y2 + pad_y))

    if (cx2 - cx1) < min_side or (cy2 - cy1) < min_side:
        return None

    return img.crop((cx1, cy1, cx2, cy2))


def make_tiles(W, H):
    # 4 overlapping tiles. For ~2000x1500 shelves, this gives a useful boost
    # in effective resolution without exploding runtime.
    tile_w = min(W, max((W + 1) // 2 + 200, 1200 if W >= 1200 else W))
    tile_h = min(H, max((H + 1) // 2 + 150, 900 if H >= 900 else H))

    x_starts = [0, max(0, W - tile_w)]
    y_starts = [0, max(0, H - tile_h)]

    tiles = []
    seen = set()
    for y0 in y_starts:
        for x0 in x_starts:
            x1 = int(x0)
            y1 = int(y0)
            x2 = int(min(W, x0 + tile_w))
            y2 = int(min(H, y0 + tile_h))
            key = (x1, y1, x2, y2)
            if key not in seen:
                seen.add(key)
                tiles.append(key)
    return tiles


def load_classifier(device):
    model = CropClassifier(NUM_CLASSES).to(device)
    state = torch.load(CLS_WEIGHTS, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_reference_bank(device):
    bank = torch.load(REFERENCE_BANK, map_location=device, weights_only=True)
    prototypes = bank["prototypes"].float().to(device)
    mask = bank["mask"].bool().to(device)
    prototypes = F.normalize(prototypes, dim=1)
    return prototypes, mask


def run_detector_on_source(detector, source, device, imgsz):
    results = detector.predict(
        source=source,
        device=device,
        imgsz=imgsz,
        conf=DET_CONF,
        iou=DET_IOU,
        max_det=DET_MAX_DET,
        verbose=False,
        half=(device == "cuda"),
    )
    if len(results) == 0:
        return None
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return None
    boxes = r.boxes.xyxy.float().cpu().numpy()
    scores = r.boxes.conf.float().cpu().numpy()
    return boxes, scores


def detect_full_plus_tiles(detector, pil_img, img_path, device):
    W, H = pil_img.size
    all_boxes = []
    all_scores = []

    # Full-image pass
    full_out = run_detector_on_source(detector, str(img_path), device, DET_IMGSZ_FULL)
    if full_out is not None:
        boxes, scores = full_out
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box.tolist()
            x1, y1, x2, y2 = clip_box_xyxy(x1, y1, x2, y2, W, H)
            all_boxes.append([x1, y1, x2, y2])
            all_scores.append(float(score))

    # 4 overlapping tiles
    np_img = np.array(pil_img)
    for x0, y0, x1, y1 in make_tiles(W, H):
        tile = np_img[y0:y1, x0:x1]
        tile_out = run_detector_on_source(detector, tile, device, DET_IMGSZ_TILE)
        if tile_out is None:
            continue

        boxes, scores = tile_out
        for box, score in zip(boxes, scores):
            bx1, by1, bx2, by2 = box.tolist()
            gx1 = bx1 + x0
            gy1 = by1 + y0
            gx2 = bx2 + x0
            gy2 = by2 + y0
            gx1, gy1, gx2, gy2 = clip_box_xyxy(gx1, gy1, gx2, gy2, W, H)
            all_boxes.append([gx1, gy1, gx2, gy2])
            all_scores.append(float(score)*0.92)

    if len(all_boxes) == 0:
        return [], []

    boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
    scores_t = torch.tensor(all_scores, dtype=torch.float32)

    keep = nms(boxes_t, scores_t, MERGE_NMS_IOU)
    if keep.numel() > AFTER_NMS_MAX:
        keep = keep[:AFTER_NMS_MAX]

    boxes_keep = boxes_t[keep].cpu().numpy().tolist()
    scores_keep = scores_t[keep].cpu().numpy().tolist()
    return boxes_keep, scores_keep


@torch.no_grad()
def classify_boxes(pil_img, boxes_xyxy, det_scores, classifier, transform, device, prototypes, proto_mask):
    predictions = []

    crops = []
    metas = []

    for box, det_score in zip(boxes_xyxy, det_scores):
        x1, y1, x2, y2 = [float(v) for v in box]
        crop = crop_xyxy_with_pad(
            pil_img,
            x1, y1, x2, y2,
            pad_frac=CROP_PAD_FRAC,
            min_side=MIN_CROP_SIDE,
        )
        if crop is None:
            continue
        crops.append(crop)
        metas.append((x1, y1, x2, y2, float(det_score)))

    if len(crops) == 0:
        return predictions

    for start in range(0, len(crops), CLS_BATCH):
        sub_crops = crops[start:start + CLS_BATCH]
        sub_meta = metas[start:start + CLS_BATCH]

        batch = torch.stack([transform(c) for c in sub_crops], dim=0).to(device, non_blocking=True)

        use_amp = (device == "cuda")
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits, feats = classifier(batch, return_feat=True)
            score_logits = F.log_softmax(logits, dim=1)

            if proto_mask.any():
                sims = feats @ prototypes.T
                sims[:, ~proto_mask] = 0.0
                score_logits = score_logits + PROTO_ALPHA * sims

            probs = F.softmax(score_logits, dim=1)
            cls_ids = probs.argmax(dim=1).tolist()
            cls_probs = probs.max(dim=1).values.float().cpu().tolist()

        for (x1, y1, x2, y2, det_score), cls_id, cls_prob in zip(sub_meta, cls_ids, cls_probs):
            width = x2 - x1
            height = y2 - y1

            final_score = float(det_score) * float(max(cls_prob, 1e-6) ** CLS_SCORE_GAMMA)

            predictions.append({
                "category_id": int(cls_id),
                "bbox": [round1(x1), round1(y1), round1(width), round1(height)],
                "score": round(final_score, 6),
            })

    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    register_safe_globals()

    input_dir = Path(args.input)
    output_path = Path(args.output)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    detector = YOLO(DET_WEIGHTS)
    classifier = load_classifier(device)
    prototypes, proto_mask = load_reference_bank(device)
    transform = build_classifier_transform()

    predictions = []

    image_paths = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )

    with torch.no_grad():
        for img_path in image_paths:
            image_id = parse_image_id(img_path)
            pil_img = Image.open(img_path).convert("RGB")

            boxes_xyxy, det_scores = detect_full_plus_tiles(detector, pil_img, img_path, device)
            per_image_preds = classify_boxes(
                pil_img,
                boxes_xyxy,
                det_scores,
                classifier,
                transform,
                device,
                prototypes,
                proto_mask,
            )

            for pred in per_image_preds:
                pred["image_id"] = int(image_id)
                predictions.append(pred)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f)


if __name__ == "__main__":
    main()
