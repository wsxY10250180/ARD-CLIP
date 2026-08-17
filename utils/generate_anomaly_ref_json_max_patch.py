"""Generate anomaly-reference JSON using the most visible anomaly sample.

For every category and anomaly type, this script pairs ground-truth masks
with their test images and selects the sample containing the largest number
of anomalous patches after the same mask resizing and nearest-neighbor
downsampling used by ``build_anomaly_visual_memory``.

The output format is identical to ``generate_anomaly_ref_json.py``::

    {
      "<category>": {
        "<anomaly_type>": [
          {"image": "<test image path>", "mask": "<mask path>"}
        ]
      }
    }

When multiple samples have the same maximum patch count, the first sample in
lexicographic path order is selected, making the result deterministic.

Example:
    python utils/generate_anomaly_ref_json_max_patch.py \
        --root /path/to/mvtec \
        --out data/few_shot_records/mvtec_anormal_max_patch_samples.json
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .generate_anomaly_ref_json import MASK_EXTS, _find_pair_image
except ImportError:
    # Support direct execution: python utils/generate_anomaly_ref_json_max_patch.py
    from generate_anomaly_ref_json import MASK_EXTS, _find_pair_image


def _count_anomaly_patches(mask_path: str, image_size: int, h_feat: int) -> int:
    """Count anomalous cells after converting a mask to the patch grid."""
    resampling = getattr(Image, "Resampling", Image)
    with Image.open(mask_path) as mask_image:
        resized = mask_image.convert("L").resize(
            (image_size, image_size),
            resample=resampling.BILINEAR,
        )
        mask = np.asarray(resized, dtype=np.float32) / 255.0

    binary_mask = mask > 0.5

    # This reproduces F.interpolate(..., mode="nearest") for square masks.
    indices = np.floor(
        np.arange(h_feat, dtype=np.float64) * image_size / h_feat
    ).astype(np.int64)
    patch_mask = binary_mask[np.ix_(indices, indices)]
    return int(np.count_nonzero(patch_mask))


def _select_max_patch_sample(
    mask_dir: str,
    test_scan_dirs: list[str],
    image_size: int,
    h_feat: int,
) -> tuple[dict[str, str] | None, int]:
    """Select the matched image/mask pair with the most anomalous patches."""
    best_sample = None
    best_patch_count = 0

    if not os.path.isdir(mask_dir):
        return best_sample, best_patch_count

    for fname in sorted(os.listdir(mask_dir)):
        mask_path = os.path.join(mask_dir, fname)
        if not os.path.isfile(mask_path):
            continue
        if Path(fname).suffix.lower() not in MASK_EXTS:
            continue

        image_path = None
        for test_scan_dir in test_scan_dirs:
            image_path = _find_pair_image(test_scan_dir, fname)
            if image_path:
                break
        if image_path is None:
            continue

        patch_count = _count_anomaly_patches(mask_path, image_size, h_feat)
        if patch_count <= best_patch_count:
            continue

        best_patch_count = patch_count
        best_sample = {
            "image": image_path,
            "mask": mask_path,
        }

    return best_sample, best_patch_count


def _test_subdirectories(test_dir: str) -> list[str]:
    """Return test subdirectories in deterministic order."""
    if not os.path.isdir(test_dir):
        return []
    return [
        os.path.join(test_dir, dirname)
        for dirname in sorted(os.listdir(test_dir))
        if os.path.isdir(os.path.join(test_dir, dirname))
    ]


def scan_category(
    gt_dir: str,
    test_dir: str,
    image_size: int = 518,
    h_feat: int = 37,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, int]]:
    """Select the maximum-anomaly-patch sample for each anomaly type."""
    result: dict[str, list[dict[str, str]]] = {}
    patch_counts: dict[str, int] = {}

    if not os.path.isdir(gt_dir):
        return result, patch_counts

    type_dirs = sorted(
        dirname
        for dirname in os.listdir(gt_dir)
        if os.path.isdir(os.path.join(gt_dir, dirname))
        and dirname.lower() not in ("test", "train", "all")
    )

    if not type_dirs:
        # Flat ground_truth layout: treat all masks as one reference group.
        test_scan_dirs = _test_subdirectories(test_dir)
        if not test_scan_dirs and os.path.isdir(test_dir):
            test_scan_dirs = [test_dir]

        sample, patch_count = _select_max_patch_sample(
            gt_dir,
            test_scan_dirs,
            image_size,
            h_feat,
        )
        if sample is not None:
            result["__flat__"] = [sample]
            patch_counts["__flat__"] = patch_count
        return result, patch_counts

    all_test_subdirs = _test_subdirectories(test_dir)
    for anomaly_type in type_dirs:
        mask_dir = os.path.join(gt_dir, anomaly_type)
        matching_test_dir = os.path.join(test_dir, anomaly_type)
        if os.path.isdir(matching_test_dir):
            test_scan_dirs = [matching_test_dir]
        else:
            # Mixed layout fallback: search all test subtype directories.
            test_scan_dirs = all_test_subdirs

        sample, patch_count = _select_max_patch_sample(
            mask_dir,
            test_scan_dirs,
            image_size,
            h_feat,
        )
        if sample is not None:
            result[anomaly_type] = [sample]
            patch_counts[anomaly_type] = patch_count

    return result, patch_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate anomaly reference JSON by selecting the sample with "
            "the most anomalous patches after downsampling"
        )
    )
    parser.add_argument("--root", default='/gpool/home/wangshaoxiong/dataset/mvtec')
    parser.add_argument("--out", default='../data/few_shot_records/mvtec_anormal_samples_max.json')
    parser.add_argument(
        "--image-size",
        type=int,
        default=518,
        help="Mask resize size used during inference (default: 518)",
    )
    parser.add_argument(
        "--h-feat",
        type=int,
        default=37,
        help="Patch feature grid size used during inference (default: 37)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print the selected sample and anomalous-patch count",
    )
    args = parser.parse_args()

    if args.image_size <= 0:
        parser.error("--image-size must be greater than 0")
    if args.h_feat <= 0:
        parser.error("--h-feat must be greater than 0")

    root = Path(args.root)
    if not root.is_dir():
        parser.error(f"dataset root does not exist: {root}")

    categories = sorted(path for path in root.iterdir() if path.is_dir())
    if not categories:
        parser.error(f"no category directories found in {root}")

    output: dict[str, dict[str, list[dict[str, str]]]] = {}
    selected_counts: dict[str, dict[str, int]] = {}

    for category in categories:
        gt_dir = category / "ground_truth"
        test_dir = category / "test"
        if not gt_dir.is_dir() or not test_dir.is_dir():
            print(f"SKIP {category.name}: missing ground_truth/ or test/")
            continue

        category_result, category_counts = scan_category(
            str(gt_dir),
            str(test_dir),
            image_size=args.image_size,
            h_feat=args.h_feat,
        )
        if not category_result:
            print(f"WARNING: no valid anomaly samples found for {category.name}")
            continue

        output[category.name] = category_result
        selected_counts[category.name] = category_counts

        if args.verbose:
            print(f"\n[{category.name}]")
            for anomaly_type, samples in category_result.items():
                sample = samples[0]
                patch_count = category_counts[anomaly_type]
                print(
                    f"  {anomaly_type}: patches={patch_count}, "
                    f"image={sample['image']}, mask={sample['mask']}"
                )

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2, ensure_ascii=False)

    print(f"\nSaved to {output_path}")
    print(f"Categories: {len(output)}")
    for category_name, type_to_samples in output.items():
        summary = ", ".join(
            f"{anomaly_type}={selected_counts[category_name][anomaly_type]}"
            for anomaly_type in type_to_samples
        )
        print(f"  {category_name}: {summary}")


if __name__ == "__main__":
    main()
