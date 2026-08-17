"""
Generate few-shot normal sample reference JSON.

Scans each category's train directory, collects normal ("good"/0-anomaly) image
paths, and randomly selects N samples per category according to --k_shot.

Usage:
    python generate_normal_ref_json.py --root /path/to/dataset --k_shot 1 --out data/few_shot_records/dataset_1shot_normal_samples.json

Examples:
    python generate_normal_ref_json.py --root /gpool/home/wangshaoxiong/dataset/mvtec --k_shot 1 --out data/few_shot_records/mvtec_1shot_normal_samples.json
    python generate_normal_ref_json.py --root /gpool/home/wangshaoxiong/dataset/visa   --k_shot 1 --out data/few_shot_records/visa_1shot_normal_samples.json
    python generate_normal_ref_json.py --root /gpool/home/wangshaoxiong/dataset/btad   --k_shot 3 --out data/few_shot_records/btad_3shot_normal_samples.json
"""

import argparse
import json
import os
import random
from pathlib import Path


def scan_category(cat_dir: str) -> dict[str, list[str]]:
    """
    Walk <cat>/train/<specie>/ directories, collect normal image paths.

    Normal species are: "good", "ok", or any subdir that is NOT a ground_truth
    anomaly type (bad/defect/fault).

    Returns:
        {
            "specie_name": [full_path, ...],
            ...
        }
    """
    train_dir = os.path.join(cat_dir, "train")
    if not os.path.isdir(train_dir):
        return {}

    result: dict[str, list[str]] = {}

    for specie in sorted(os.listdir(train_dir)):
        specie_dir = os.path.join(train_dir, specie)
        if not os.path.isdir(specie_dir):
            continue

        # Heuristic: "good", "ok" are normal; "bad", "defect", "fault" are abnormal
        specie_lower = specie.lower()
        if specie_lower in ("bad", "defect", "fault"):
            continue
        # If it's neither clearly normal nor clearly abnormal, treat as normal
        # (e.g. numeric species names in BTAD like "ko", "cut")

        images = []
        for fname in sorted(os.listdir(specie_dir)):
            fpath = os.path.join(specie_dir, fname)
            if not os.path.isfile(fpath):
                continue
            ext = Path(fname).suffix.lower()
            if ext not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                continue
            images.append(fpath)

        if images:
            result[specie] = images

    return result

shot=1
dataset='mpdd'

def main():
    parser = argparse.ArgumentParser(description="Generate few-shot normal reference JSON")
    parser.add_argument("--root", type=str, default=f"/gpool/home/wangshaoxiong/dataset/{dataset}")
    parser.add_argument("--k_shot", type=int, default=shot,
                        help="Number of normal samples to select per category (default: 1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--out", type=str, default=f"/gpool/home/wangshaoxiong/Repr/ARD-CLIP/data/few_shot_records/{dataset}_{shot}shot_normal_samples.json",
                        help="Output JSON path")
    args = parser.parse_args()

    random.seed(args.seed)
    root = Path(args.root)

    if not root.is_dir():
        print(f"ERROR: root directory does not exist: {args.root}")
        return

    output: dict[str, list[str]] = {}

    categories = sorted(d for d in root.iterdir() if d.is_dir())
    if not categories:
        print(f"ERROR: no category directories found in {args.root}")
        return

    for cat in categories:
        cat_name = cat.name
        cat_result = scan_category(str(cat))

        if not cat_result:
            print(f"WARNING: no train/normal samples found for {cat_name}")
            continue

        # Collect ALL normal images across all species for this category
        all_normal = []
        for specie, paths in cat_result.items():
            all_normal.extend(paths)

        # Select k_shot unique normal samples
        k = min(args.k_shot, len(all_normal))
        selected = random.sample(all_normal, k)

        output[cat_name] = selected
        print(f"{cat_name}: {len(all_normal)} normal images -> selected {len(selected)}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    print(f"\nSaved to {args.out}")
    print(f"Categories: {len(output)}")
    print(f"Total samples: {sum(len(v) for v in output.values())}")


if __name__ == "__main__":
    main()
