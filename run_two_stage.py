import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms as T
from ultralytics import YOLO


# ----------------------------
# Constants
# ----------------------------

NUM_CLASSES = 356  # your training data used IDs 0..355
DET_WEIGHTS = "detector.pt"
CLS_WEIGHTS = "classifier_state.pt"
PROTO_FILE = "prototypes.npy"
PROTO_MASK_FILE = "prototype_mask.npy"

DET_IMGSZ = 1280
DET_CONF = 0.08
DET_IOU = 0.50
DET_MAX_DET = 450

CLS_IMGSZ = 224
CROP_PAD_FRAC = 0.04
MIN_CROP_SIDE = 12

# Blend classifier logits with reference-prototype similarity
PROTO_ALPHA = 0.60

# Score blending: keep detector ranking dominant, but still use classifier confidence
CLS_SCORE_GAMMA = 0.35

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


# ----------------------------
# Model
# ----------------------------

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


# ----------------------------
# Utils
# ----------------------------

def parse_image_id(path):
    m = re.search(r"(\d+)$", path.stem)
    if m is None:
        raise ValueError(f"Could not parse image_id from filename: {path.name}")
    return int(m.group(1))


def round1(x):
    return round(float(x), 1)


def build_classifier_transform():
    # Standard ImageNet normalization for torchvision ResNet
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


def load_classifier(device):
    model = CropClassifier(NUM_CLASSES).to(device)
    state = torch.load(CLS_WEIGHTS, map_location=device, weights_only=True)

    # supports either pure state_dict or {"model_state": ...}
    if "model_state" in state:
        state = state["model_state"]

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_prototypes(device):
    proto_path = Path(PROTO_FILE)
    mask_path = Path(PROTO_MASK_FILE)

    if not proto_path.exists() or not mask_path.exists():
        return None, None

    prototypes = torch.from_numpy(np.load(proto_path)).float().to(device)
    mask = torch.from_numpy(np.load(mask_path)).bool().to(device)

    prototypes = F.normalize(prototypes, dim=1)
    return prototypes, mask


@torch.no_grad()
def classify_crops(crops, classifier, transform, device, prototypes, proto_mask):
    if len(crops) == 0:
        return [], []

    batch = torch.stack([transform(c) for c in crops], dim=0).to(device, non_blocking=True)

    use_amp = (device == "cuda")
    with torch.cuda.amp.autocast(enabled=use_amp):
        logits, feats = classifier(batch, return_feat=True)
        score_logits = F.log_softmax(logits, dim=1)

        if prototypes is not None and proto_mask is not None:
            sims = feats @ prototypes.T
            sims[:, ~proto_mask] = 0.0
            score_logits = score_logits + PROTO_ALPHA * sims

        probs = F.softmax(score_logits, dim=1)
        cls_ids = probs.argmax(dim=1)
        cls_probs = probs.gather(1, cls_ids[:, None]).squeeze(1)

    return cls_ids.tolist(), cls_probs.float().cpu().tolist()


# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_path = Path(args.output)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    detector = YOLO(DET_WEIGHTS)
    classifier = load_classifier(device)
    transform = build_classifier_transform()
    prototypes, proto_mask = load_prototypes(device)

    predictions = []

    image_paths = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )

    for img_path in image_paths:
        image_id = parse_image_id(img_path)
        pil_img = Image.open(img_path).convert("RGB")

        results = detector.predict(
            source=str(img_path),
            device=device,
            imgsz=DET_IMGSZ,
            conf=DET_CONF,
            iou=DET_IOU,
            max_det=DET_MAX_DET,
            verbose=False,
            half=(device == "cuda"),
        )

        if len(results) == 0:
            continue

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue

        xyxy = r.boxes.xyxy.float().cpu().numpy()
        det_scores = r.boxes.conf.float().cpu().numpy()

        crops = []
        metas = []

        for box, det_score in zip(xyxy, det_scores):
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]

            if x2 <= x1 or y2 <= y1:
                continue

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

        cls_ids, cls_probs = classify_crops(
            crops,
            classifier,
            transform,
            device,
            prototypes,
            proto_mask,
        )

        for (x1, y1, x2, y2, det_score), cls_id, cls_prob in zip(metas, cls_ids, cls_probs):
            width = x2 - x1
            height = y2 - y1

            # Keep detection confidence dominant; avoid collapsing all scores
            final_score = float(det_score) * float(max(cls_prob, 1e-6) ** CLS_SCORE_GAMMA)

            predictions.append({
                "image_id": int(image_id),
                "category_id": int(cls_id),
                "bbox": [round1(x1), round1(y1), round1(width), round1(height)],
                "score": round(final_score, 6),
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f)


if __name__ == "__main__":
    main()
