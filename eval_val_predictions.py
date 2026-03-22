# eval_val_predictions.py
from pathlib import Path
import json
from collections import Counter

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path.home() / "project"
WORK = ROOT / "work_victory"

ANN_PATH = ROOT / "data_raw" / "annotations.json"
VAL_IDS_PATH = WORK / "meta" / "val_ids.json"
PRED_PATH = Path("/tmp/predictions_val.json")
VAL_GT_PATH = Path("/tmp/val_gt.json")


def main():
    with open(ANN_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)

    with open(VAL_IDS_PATH, "r", encoding="utf-8") as f:
        val_ids = set(json.load(f))

    with open(PRED_PATH, "r", encoding="utf-8") as f:
        preds = json.load(f)

    # Filter GT to validation split
    gt_images = [img for img in coco["images"] if int(img["id"]) in val_ids]
    gt_annotations = [ann for ann in coco["annotations"] if int(ann["image_id"]) in val_ids]

    # Filter predictions to validation split
    preds = [p for p in preds if int(p["image_id"]) in val_ids]

    val_gt = {
        "images": gt_images,
        "annotations": gt_annotations,
        "categories": coco["categories"],
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
    }

    with open(VAL_GT_PATH, "w", encoding="utf-8") as f:
        json.dump(val_gt, f)

    print("Validation images:", len(gt_images))
    print("Validation GT boxes:", len(gt_annotations))
    print("Validation predictions:", len(preds))

    gt_per_image = Counter(int(a["image_id"]) for a in gt_annotations)
    pred_per_image = Counter(int(p["image_id"]) for p in preds)

    print("Avg GT boxes/image:", round(sum(gt_per_image.values()) / max(1, len(gt_images)), 2))
    print("Avg pred boxes/image:", round(sum(pred_per_image.values()) / max(1, len(gt_images)), 2))

    empty_pred_images = sum(1 for img in gt_images if pred_per_image[int(img["id"])] == 0)
    print("Images with 0 predictions:", empty_pred_images)

    if len(preds) == 0:
        print("No predictions found, stopping.")
        return

    coco_gt = COCO(str(VAL_GT_PATH))
    coco_dt = coco_gt.loadRes(preds)

    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = sorted(val_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # Optional per-class AP50
    cat_id_to_name = {int(c["id"]): c["name"] for c in coco["categories"]}
    precisions = evaluator.eval["precision"]  # [TxRxKxAxM]
    cat_ids = evaluator.params.catIds

    print("\nTop / bottom classes by AP50:")
    rows = []
    for k, cat_id in enumerate(cat_ids):
        p = precisions[0, :, k, 0, -1]  # IoU=0.50, area=all, maxDets=last
        p = p[p > -1]
        ap50 = float(p.mean()) if p.size else float("nan")
        rows.append((ap50, int(cat_id), cat_id_to_name.get(int(cat_id), str(cat_id))))

    rows_valid = [r for r in rows if r[0] == r[0]]
    rows_valid.sort()

    print("\nWorst 10:")
    for ap50, cat_id, name in rows_valid[:10]:
        print(f"{cat_id:3d}  AP50={ap50:.4f}  {name}")

    print("\nBest 10:")
    for ap50, cat_id, name in rows_valid[-10:]:
        print(f"{cat_id:3d}  AP50={ap50:.4f}  {name}")


if __name__ == "__main__":
    main()
