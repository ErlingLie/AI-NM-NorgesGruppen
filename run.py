import argparse
import json
from pathlib import Path

import torch


# --- ADD THIS PATCH BEFORE IMPORTING YOLO ---
# This forces torch.load to behave like PyTorch < 2.6
_original_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load
# --------------------------------------------

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_path = Path(args.output)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    weights = Path("best.pt")
    if not weights.exists():
        raise FileNotFoundError("best.pt not found next to run.py")

    model = YOLO(str(weights))
    predictions = []

    image_paths = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for img_path in image_paths:
        image_id = int(img_path.stem.split("_")[-1])

        results = model.predict(
            source=str(img_path),
            device=device,
            imgsz=1200,
            conf=0.10,
            iou=0.50,
            max_det=500,
            verbose=False,
        )

        for r in results:
            if r.boxes is None:
                continue

            xyxy = r.boxes.xyxy
            confs = r.boxes.conf
            classes = r.boxes.cls

            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i].tolist()
                score = float(confs[i].item())
                cls_id = int(classes[i].item())

                predictions.append({
                    "image_id": image_id,
                    "category_id": cls_id,
                    "bbox": [
                        round(x1, 1),
                        round(y1, 1),
                        round(x2 - x1, 1),
                        round(y2 - y1, 1),
                    ],
                    "score": round(score, 4),
                })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f)


if __name__ == "__main__":
    main()
