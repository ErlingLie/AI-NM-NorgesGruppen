#!/usr/bin/env python3
# package_submission.py

from pathlib import Path
import argparse
import zipfile

import numpy as np
import torch


def load_state_dict_like(path: Path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "model_state" in obj:
        return obj["model_state"]
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", required=True, help="Path to YOLO detector .pt")
    parser.add_argument("--classifier", required=True, help="Path to classifier checkpoint (.pt)")
    parser.add_argument("--prototypes", required=True, help="Path to prototypes .npy")
    parser.add_argument("--prototype-mask", required=True, help="Path to prototype mask .npy")
    parser.add_argument("--runpy", required=True, help="Path to run.py")
    parser.add_argument("--outdir", required=True, help="Output submission directory")
    parser.add_argument("--zipname", default="submission.zip", help="Zip filename")
    parser.add_argument("--half-prototypes", action="store_true", help="Store prototypes as fp16")
    args = parser.parse_args()

    detector_path = Path(args.detector)
    classifier_path = Path(args.classifier)
    proto_path = Path(args.prototypes)
    proto_mask_path = Path(args.prototype_mask)
    runpy_path = Path(args.runpy)
    outdir = Path(args.outdir)

    outdir.mkdir(parents=True, exist_ok=True)

    # 1) detector.pt
    detector_out = outdir / "detector.pt"
    detector_out.write_bytes(detector_path.read_bytes())

    # 2) classifier_state.pt (pure state_dict only)
    classifier_state = load_state_dict_like(classifier_path)
    classifier_out = outdir / "classifier_state.pt"
    torch.save(classifier_state, classifier_out)

    # 3) reference_bank.pt (prototypes + mask in one file)
    prototypes = np.load(proto_path)
    proto_mask = np.load(proto_mask_path)

    prototypes_t = torch.from_numpy(prototypes)
    if args.half_prototypes:
        prototypes_t = prototypes_t.half()
    else:
        prototypes_t = prototypes_t.float()

    proto_mask_t = torch.from_numpy(proto_mask).bool()

    reference_bank_out = outdir / "reference_bank.pt"
    torch.save(
        {
            "prototypes": prototypes_t.contiguous(),
            "mask": proto_mask_t.contiguous(),
        },
        reference_bank_out,
    )

    # 4) run.py
    runpy_out = outdir / "run.py"
    runpy_out.write_text(runpy_path.read_text(encoding="utf-8"), encoding="utf-8")

    # 5) zip it with files at zip root
    zip_path = outdir.parent / args.zipname
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ["run.py", "detector.pt", "classifier_state.pt", "reference_bank.pt"]:
            zf.write(outdir / name, arcname=name)

    print(f"Wrote submission folder: {outdir}")
    print(f"Wrote zip: {zip_path}")

    print("\nContents:")
    for p in sorted(outdir.iterdir()):
        if p.is_file():
            print(f"  {p.name:20s} {p.stat().st_size / (1024 * 1024):8.2f} MB")

    total_weight_mb = sum(
        (outdir / x).stat().st_size for x in ["detector.pt", "classifier_state.pt", "reference_bank.pt"]
    ) / (1024 * 1024)
    print(f"\nTotal weight size: {total_weight_mb:.2f} MB")


if __name__ == "__main__":
    main()
