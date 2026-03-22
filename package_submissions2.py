#!/usr/bin/env python3
# package_submission.py

from pathlib import Path
import argparse
import zipfile

import torch


def load_classifier_state(path: Path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "model_state" in obj:
        return obj["model_state"]
    return obj


def load_reference_bank(path: Path):
    obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError("Reference bank .pt must contain a dict")

    if "prototypes" not in obj or "mask" not in obj:
        raise ValueError("Reference bank .pt must contain at least 'prototypes' and 'mask'")

    out = {
        "prototypes": obj["prototypes"],
        "mask": obj["mask"],
    }

    if "counts" in obj:
        out["counts"] = obj["counts"]

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", required=True, help="Path to YOLO detector .pt")
    parser.add_argument("--classifier", required=True, help="Path to classifier checkpoint (.pt)")
    parser.add_argument("--reference-bank", required=True, help="Path to prototype bank .pt")
    parser.add_argument("--runpy", required=True, help="Path to run.py")
    parser.add_argument("--outdir", required=True, help="Output submission directory")
    parser.add_argument("--zipname", default="submission.zip", help="Zip filename")
    parser.add_argument(
        "--half-prototypes",
        action="store_true",
        help="Store prototypes in fp16 inside reference_bank.pt",
    )
    args = parser.parse_args()

    detector_path = Path(args.detector)
    classifier_path = Path(args.classifier)
    reference_bank_path = Path(args.reference_bank)
    runpy_path = Path(args.runpy)
    outdir = Path(args.outdir)

    outdir.mkdir(parents=True, exist_ok=True)

    # 1) detector.pt
    detector_out = outdir / "detector.pt"
    detector_out.write_bytes(detector_path.read_bytes())

    # 2) classifier_state.pt (pure state_dict only)
    classifier_state = load_classifier_state(classifier_path)
    classifier_out = outdir / "classifier_state.pt"
    torch.save(classifier_state, classifier_out)

    # 3) reference_bank.pt (reuse your existing .pt)
    bank = load_reference_bank(reference_bank_path)

    prototypes = bank["prototypes"]
    mask = bank["mask"]
    counts = bank.get("counts", None)

    if not torch.is_tensor(prototypes):
        prototypes = torch.tensor(prototypes)
    if not torch.is_tensor(mask):
        mask = torch.tensor(mask)
    if counts is not None and not torch.is_tensor(counts):
        counts = torch.tensor(counts)

    prototypes = prototypes.contiguous()
    mask = mask.bool().contiguous()
    if counts is not None:
        counts = counts.contiguous()

    if args.half_prototypes:
        prototypes = prototypes.half()
    else:
        prototypes = prototypes.float()

    reference_bank_out = outdir / "reference_bank.pt"
    out_obj = {
        "prototypes": prototypes.cpu(),
        "mask": mask.cpu(),
    }
    if counts is not None:
        out_obj["counts"] = counts.cpu()

    torch.save(out_obj, reference_bank_out)

    # 4) run.py
    runpy_out = outdir / "run.py"
    runpy_out.write_text(runpy_path.read_text(encoding="utf-8"), encoding="utf-8")

    # 5) zip with files at root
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
        (outdir / x).stat().st_size
        for x in ["detector.pt", "classifier_state.pt", "reference_bank.pt"]
    ) / (1024 * 1024)
    print(f"\nTotal weight size: {total_weight_mb:.2f} MB")


if __name__ == "__main__":
    main()
