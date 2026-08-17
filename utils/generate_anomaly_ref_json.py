"""
Generate anomaly reference JSON for BTAD / MVTec / VisA / MPDD.

Scans each category's ground_truth/ directory, keeps masks whose anomaly
survives patch-level nearest-neighbor downsampling, randomly selects one,
and pairs it with the corresponding test image.

Handles three directory structures:
  1. Standard:  category/ground_truth/<type>/*.png  +  category/test/<type>/*.{bmp,jpg,png,...}
  2. Flat:      category/ground_truth/*.png         +  category/test/*.{bmp,jpg,png,...}
  3. Mixed:     type dirs may differ between ground_truth and test

Matching strategy for pairing mask ↔ image:
  - Exact stem match (ignoring extension)
  - Cross-extension fallback (.png mask ↔ .bmp/.jpg image and vice versa)
  - Numeric-prefix stripping (e.g. "0001_mask.png" ↔ "0001.jpg")

Output structure (per category):
    {
      "<category>": {
        "<type_or_flat>": [
          {"image": "<test image path>", "mask": "<gt mask path>"},
          ...
        ]
      }
    }

Usage:
    python generate_anomaly_ref_json.py --root /path/to/dataset --out data/few_shot_records/btad_anormal_samples.json

Examples:
    python generate_anomaly_ref_json.py --root /gpool/home/wangshaoxiong/dataset/btad --out data/few_shot_records/btad_anormal_samples.json
    python generate_anomaly_ref_json.py --root /gpool/home/wangshaoxiong/dataset/mvtec --out data/few_shot_records/mvtec_anormal_samples.json
    python generate_anomaly_ref_json.py --root /gpool/home/wangshaoxiong/dataset/visa   --out data/few_shot_records/visa_anormal_samples.json
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

# Extensions we recognize
MASK_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _has_anomaly_patch(mask_path: str, image_size: int, h_feat: int) -> bool:
    """Return whether the processed patch-level mask contains an anomaly.

    This mirrors the mask path used by ``build_anomaly_visual_memory``:
    resize to ``image_size`` with bilinear interpolation, convert to [0, 1],
    threshold at 0.5, then apply PyTorch's legacy nearest-neighbor sampling
    to an ``h_feat x h_feat`` grid.
    """
    resampling = getattr(Image, "Resampling", Image)
    with Image.open(mask_path) as mask_image:
        resized = mask_image.convert("L").resize(
            (image_size, image_size),
            resample=resampling.BILINEAR,
        )
        mask = np.asarray(resized, dtype=np.float32) / 255.0

    binary_mask = mask > 0.5

    # F.interpolate(..., mode="nearest") selects floor(i * input/output).
    indices = np.floor(
        np.arange(h_feat, dtype=np.float64) * image_size / h_feat
    ).astype(np.int64)
    patch_mask = binary_mask[np.ix_(indices, indices)]
    return bool(np.any(patch_mask))


def _stem(name: str) -> str:
    """Extract a clean stem from a filename, stripping common prefixes/suffixes."""
    base = Path(name).stem
    # Strip common mask suffixes: "0001_mask" -> "0001"
    base = re.sub(r'_mask$', '', base, flags=re.IGNORECASE)
    return base


def _find_pair_image(test_dir: str, mask_basename: str) -> str | None:
    """
    Given a mask filename, find the corresponding test image in test_dir.

    Strategy:
      1. Exact stem match (any extension)
      2. Stem-with-prefix match (strip _mask suffix)
      3. Numeric prefix match (e.g. "0001" matches "0001_*.ext")
    """
    target_stem = _stem(mask_basename)

    # Collect all candidate images
    if not os.path.isdir(test_dir):
        return None

    candidates = []
    for fname in sorted(os.listdir(test_dir)):
        fp = os.path.join(test_dir, fname)
        if not os.path.isfile(fp):
            continue
        if Path(fname).suffix.lower() not in IMG_EXTS:
            continue
        candidates.append(fname)

    # Strategy 1: exact stem match (cross-extension allowed)
    for fname in candidates:
        if _stem(fname) == target_stem:
            return os.path.join(test_dir, fname)

    # Strategy 2: numeric prefix match
    # Extract leading digits from target_stem
    num_match = re.match(r'^(\d+)', target_stem)
    if num_match:
        num_prefix = num_match.group(1)
        # Pad to same width as target
        width = len(num_prefix)
        for fname in candidates:
            cand_num = re.match(r'^(\d+)', _stem(fname))
            if cand_num and cand_num.group(1).zfill(width) == num_prefix.zfill(width):
                return os.path.join(test_dir, fname)

    # Strategy 3: substring match (target stem appears in candidate stem)
    for fname in candidates:
        if target_stem in _stem(fname) or _stem(fname) in target_stem:
            return os.path.join(test_dir, fname)

    return None


def scan_category(
    cat_dir: str,
    gt_dir: str,
    test_dir: str,
    rng: random.Random | None = None,
    image_size: int = 518,
    h_feat: int = 37,
) -> dict[str, list[dict]]:
    """
    For each anomaly type, randomly select a mask whose patch-level mask
    still contains an anomaly, and pair it with the corresponding test image.

    Handles:
      - Standard structure: ground_truth/<type>/*.png + test/<type>/*
      - Flat structure: ground_truth/*.png + test/<type>/* or test/*
    """
    result: dict[str, list[dict]] = {}
    if rng is None:
        rng = random.Random()

    # Check if ground_truth has sub-type directories
    if not os.path.isdir(gt_dir):
        return result

    gt_contents = os.listdir(gt_dir)
    subdirs = [d for d in gt_contents if os.path.isdir(os.path.join(gt_dir, d))]
    # Determine which are "type dirs" (not test/train/etc)
    type_dirs = sorted(
        d for d in subdirs if d.lower() not in ('test', 'train', 'all')
    )

    if type_dirs:
        # Standard structure: iterate over type subdirs
        anomaly_types = type_dirs
    else:
        # Flat structure: masks directly in ground_truth/
        anomaly_types = ["__flat__"]

    for atype in anomaly_types:
        if atype == "__flat__":
            # Flat: scan all masks in gt_dir, search test subdirs for matching images
            entries = []
            test_sub_dirs = []
            if os.path.isdir(test_dir):
                test_sub_dirs = [
                    os.path.join(test_dir, d)
                    for d in sorted(os.listdir(test_dir))
                    if os.path.isdir(os.path.join(test_dir, d))
                ]

            for fname in sorted(os.listdir(gt_dir)):
                fpath = os.path.join(gt_dir, fname)
                if not os.path.isfile(fpath):
                    continue
                if Path(fname).suffix.lower() not in MASK_EXTS:
                    continue
                if not _has_anomaly_patch(fpath, image_size, h_feat):
                    continue
                image_path = None
                for tdir in test_sub_dirs:
                    image_path = _find_pair_image(tdir, fname)
                    if image_path:
                        break
                if image_path:
                    entries.append((fpath, image_path))

            if not entries:
                continue

            selected_mask, selected_image = rng.choice(entries)
            result["__flat__"] = [{
                "image": selected_image,
                "mask": selected_mask,
            }]
            continue

        # Standard: ground_truth/<atype>/ + test/<atype>/ (or test/*/ for fallback)
        gt_type_dir = os.path.join(gt_dir, atype)
        test_type_dir = os.path.join(test_dir, atype)

        if not os.path.isdir(gt_type_dir):
            continue

        # Primary: look for test/<atype>/
        if os.path.isdir(test_type_dir):
            test_scan_dirs = [test_type_dir]
        else:
            # Fallback: try all test subdirs
            test_scan_dirs = []
            if os.path.isdir(test_dir):
                test_scan_dirs = [
                    os.path.join(test_dir, d)
                    for d in sorted(os.listdir(test_dir))
                    if os.path.isdir(os.path.join(test_dir, d))
                ]

        entries = []
        for fname in sorted(os.listdir(gt_type_dir)):
            fpath = os.path.join(gt_type_dir, fname)
            if not os.path.isfile(fpath):
                continue
            if Path(fname).suffix.lower() not in MASK_EXTS:
                continue
            if not _has_anomaly_patch(fpath, image_size, h_feat):
                continue
            for tdir in test_scan_dirs:
                image_path = _find_pair_image(tdir, fname)
                if image_path:
                    entries.append((fpath, image_path))
                    break

        if not entries:
            continue

        selected_mask, selected_image = rng.choice(entries)
        result[atype] = [{
            "image": selected_image,
            "mask": selected_mask,
        }]

    return result


def main():
    dataset = 'mpdd'
    parser = argparse.ArgumentParser(description="Generate anomaly reference JSON")
    parser.add_argument("--root", type=str, default=f"/gpool/home/wangshaoxiong/dataset/{dataset}")
    parser.add_argument("--out", type=str, default=f"/gpool/home/wangshaoxiong/Repr/ARD-CLIP/data/few_shot_records/{dataset}_anormal_samples.json",
                        help="Output JSON path")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print detailed scanning info")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducible sample selection")
    parser.add_argument("--image-size", type=int, default=518,
                        help="Mask resize size used during inference (default: 518)")
    parser.add_argument("--h-feat", type=int, default=37,
                        help="Patch feature grid size used during inference (default: 37)")
    args = parser.parse_args()
    if args.image_size <= 0:
        parser.error("--image-size must be greater than 0")
    if args.h_feat <= 0:
        parser.error("--h-feat must be greater than 0")
    rng = random.Random(args.seed)

    root = Path(args.root)
    if not root.is_dir():
        print(f"ERROR: root directory does not exist: {args.root}")
        return

    output: dict[str, dict] = {}

    categories = sorted(d for d in root.iterdir() if d.is_dir())
    if not categories:
        print(f"ERROR: no category directories found in {args.root}")
        return

    for cat in categories:
        cat_name = cat.name
        gt_dir = cat / "ground_truth"
        test_dir = cat / "test"

        if not gt_dir.is_dir() or not test_dir.is_dir():
            print(f"SKIP {cat_name}: missing ground_truth/ or test/")
            continue

        if args.verbose:
            print(f"\nScanning category: {cat_name}")
            print(f"  gt_dir={gt_dir}")
            print(f"  test_dir={test_dir}")

        cat_result = scan_category(
            str(cat),
            str(gt_dir),
            str(test_dir),
            rng,
            image_size=args.image_size,
            h_feat=args.h_feat,
        )
        if cat_result:
            output[cat_name] = cat_result
            if args.verbose:
                for atype, items in cat_result.items():
                    print(f"  [{atype}] -> {items[0]['mask']}")
        else:
            print(f"WARNING: no anomaly samples found for {cat_name}")

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to {output_path}")
    print(f"Categories: {len(output)}")
    for cat_name, types in output.items():
        print(f"  {cat_name}: {list(types.keys())}")


if __name__ == "__main__":
    main()
