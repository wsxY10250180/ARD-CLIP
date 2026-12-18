#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert anomaly-detection dataset directory structure.

Original:
    <root>/<dataset>/<category>/Data/Images/Anomaly/xxxx.xxx
    <root>/<dataset>/<category>/Data/Images/Normal/xxxx.xxx

Target:
    <out_root>/<dataset>/<category>/test/bad/xxxx.xxx
    <out_root>/<dataset>/<category>/test/good/xxxx.xxx

Default mapping:
    Anomaly -> bad
    Normal  -> good

Examples:
    python convert_dataset_structure.py --src-root /data/raw --dst-root /data/converted

    # Convert in-place, target folders are created beside Data/
    python convert_dataset_structure.py --src-root /data/raw

    # Preview only
    python convert_dataset_structure.py --src-root /data/raw --dry-run

    # Use symlink instead of copy
    python convert_dataset_structure.py --src-root /data/raw --mode symlink
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
    ".webp", ".ppm", ".pgm", ".pnm"
}


def parse_label_map(items: List[str] | None) -> Dict[str, str]:
    """
    Parse label mapping like:
        --map Anomaly=bad --map Normal=good
    Matching is case-insensitive.
    """
    if not items:
        items = ["Anomaly=bad", "Normal=good"]

    label_map: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --map item: {item!r}. Expected format: SourceName=TargetName")
        src, dst = item.split("=", 1)
        src = src.strip()
        dst = dst.strip()
        if not src or not dst:
            raise ValueError(f"Invalid --map item: {item!r}. Source and target cannot be empty.")
        label_map[src.lower()] = dst
    return label_map


def is_image_file(path: Path, exts: set[str]) -> bool:
    return path.is_file() and path.suffix.lower() in exts


def iter_image_roots(src_root: Path) -> Iterable[Path]:
    """
    Find every Data/Images directory under src_root.
    Expected:
        dataset/category/Data/Images
    """
    for p in src_root.rglob("Data/Images"):
        if p.is_dir():
            yield p


def resolve_dataset_category(image_root: Path, src_root: Path) -> Tuple[str, str]:
    """
    image_root = src_root / dataset / category / Data / Images
    Return dataset, category.

    If src_root points directly to one dataset root, e.g.
        src_root / category / Data / Images
    then dataset is src_root.name.
    """
    rel = image_root.relative_to(src_root)
    parts = rel.parts

    if len(parts) >= 4 and parts[-2:] == ("Data", "Images"):
        prefix = parts[:-2]
        if len(prefix) >= 2:
            dataset = prefix[0]
            category = prefix[1]
            return dataset, category
        if len(prefix) == 1:
            dataset = src_root.name
            category = prefix[0]
            return dataset, category

    category = image_root.parents[1].name if len(image_root.parents) >= 2 else "unknown_category"
    dataset = image_root.parents[2].name if len(image_root.parents) >= 3 else src_root.name
    return dataset, category


def unique_dest_path(dest: Path) -> Path:
    """
    Avoid filename collision by appending _001, _002, ...
    """
    if not dest.exists():
        return dest

    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    idx = 1
    while True:
        candidate = parent / f"{stem}_{idx:03d}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def transfer_file(src: Path, dst: Path, mode: str, overwrite: bool, dry_run: bool) -> str:
    """
    Copy, move, symlink, or hardlink one file.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)

    final_dst = dst
    if final_dst.exists():
        if overwrite:
            if not dry_run:
                if final_dst.is_dir():
                    shutil.rmtree(final_dst)
                else:
                    final_dst.unlink()
        else:
            final_dst = unique_dest_path(final_dst)

    if dry_run:
        return f"dry_run:{mode}"

    if mode == "copy":
        shutil.copy2(src, final_dst)
    elif mode == "move":
        shutil.move(str(src), str(final_dst))
    elif mode == "symlink":
        if final_dst.exists() or final_dst.is_symlink():
            final_dst.unlink()
        os.symlink(src.resolve(), final_dst)
    elif mode == "hardlink":
        if final_dst.exists():
            final_dst.unlink()
        os.link(src, final_dst)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return mode


def convert(
    src_root: Path,
    dst_root: Path,
    label_map: Dict[str, str],
    exts: set[str],
    mode: str,
    overwrite: bool,
    dry_run: bool,
    manifest_path: Path | None,
) -> None:
    src_root = src_root.resolve()
    dst_root = dst_root.resolve()

    if not src_root.exists():
        raise FileNotFoundError(f"src_root does not exist: {src_root}")

    image_roots = list(iter_image_roots(src_root))
    if not image_roots:
        print(f"[WARN] No Data/Images directory found under: {src_root}")

    rows = []
    skipped = 0
    converted = 0

    for image_root in image_roots:
        dataset, category = resolve_dataset_category(image_root, src_root)

        for source_label_dir in sorted(image_root.iterdir()):
            if not source_label_dir.is_dir():
                continue

            source_label = source_label_dir.name
            target_label = label_map.get(source_label.lower())
            if target_label is None:
                skipped += 1
                print(f"[SKIP] Unknown label folder: {source_label_dir}")
                continue

            for src_file in sorted(source_label_dir.rglob("*")):
                if not is_image_file(src_file, exts):
                    continue

                rel_inside_label = src_file.relative_to(source_label_dir)
                dst_file = dst_root / dataset / category / "test" / target_label / rel_inside_label

                status = transfer_file(
                    src=src_file,
                    dst=dst_file,
                    mode=mode,
                    overwrite=overwrite,
                    dry_run=dry_run,
                )

                converted += 1
                rows.append({
                    "dataset": dataset,
                    "category": category,
                    "source_label": source_label,
                    "target_label": target_label,
                    "src_path": str(src_file),
                    "dst_path": str(dst_file),
                    "status": status,
                })

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "dataset", "category", "source_label", "target_label",
                    "src_path", "dst_path", "status",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    print("=" * 80)
    print("Conversion summary")
    print("=" * 80)
    print(f"src_root        : {src_root}")
    print(f"dst_root        : {dst_root}")
    print(f"mode            : {mode}")
    print(f"dry_run         : {dry_run}")
    print(f"overwrite       : {overwrite}")
    print(f"Data/Images dirs: {len(image_roots)}")
    print(f"converted files : {converted}")
    print(f"skipped folders : {skipped}")
    if manifest_path is not None:
        print(f"manifest        : {manifest_path.resolve()}")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert dataset/category/Data/Images/Anomaly(Normal) to dataset/category/test/bad(good)."
    )

    parser.add_argument(
        "--src-root",
        type=Path,
        required=True,
        help="Root containing dataset folders, or a single dataset root.",
    )
    parser.add_argument(
        "--dst-root",
        type=Path,
        default=None,
        help="Output root. Defaults to --src-root, i.e. convert in-place by creating test/ folders.",
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "move", "symlink", "hardlink"],
        default="copy",
        help="How to create target files. Default: copy.",
    )
    parser.add_argument(
        "--map",
        action="append",
        default=None,
        help="Label mapping. Can be repeated. Default: Anomaly=bad and Normal=good. Example: --map Anomaly=bad --map Normal=good",
    )
    parser.add_argument(
        "--exts",
        nargs="+",
        default=sorted(IMAGE_EXTS),
        help="Image extensions to include. Default includes common image formats.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing target files. If not set, collisions are renamed with _001, _002, ...",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print/record what would be done; do not copy/move/link files.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("convert_manifest.csv"),
        help="CSV manifest path. Use --manifest '' to disable.",
    )

    args = parser.parse_args()

    dst_root = args.dst_root if args.dst_root is not None else args.src_root
    label_map = parse_label_map(args.map)

    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.exts}

    manifest_path = args.manifest
    if str(manifest_path) == "":
        manifest_path = None

    convert(
        src_root=args.src_root,
        dst_root=dst_root,
        label_map=label_map,
        exts=exts,
        mode=args.mode,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        manifest_path=manifest_path,
    )


if __name__ == "__main__":
    main()
