"""Visualize anomaly maps produced from the original VisA directory layout.

``test.py`` stores every score map under ``scores_root`` using the source
image path relative to the dataset root.  For the original VisA dataset this
layout is typically::

    <class>/Data/Images/Anomaly/<name>.tiff

This script preserves that complete relative path when locating the source
image and maps the ``Images`` path component to ``Masks`` for the ground-truth
mask.  It therefore does not rely on a fixed path depth or on the converted
``<class>/test/bad`` VisA layout.

Example::

    python utils/visualizer_visa.py \
        --data-root /gpool/home/wangshaoxiong/dataset/visa \
        --scores-root /gpool/home/wangshaoxiong/Repr/ARD-CLIP/results/anomaly_maps/visa_shot1_maps/seed=111/visa \
        --output-root /gpool/home/wangshaoxiong/Repr/ARD-CLIP/results/anomaly_maps/visa_shot1_maps/seed=111/visa_vis
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
NORMAL_DIRECTORY_NAMES = {"good", "normal", "ok"}


def _find_stem_match(
    directory: Path,
    stem: str,
    *,
    allow_mask_suffix: bool = False,
) -> Path:
    """Find one supported image whose stem corresponds to ``stem``."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    candidates = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    exact_matches = [path for path in candidates if path.stem == stem]
    if exact_matches:
        return exact_matches[0]

    if allow_mask_suffix:
        suffix_matches = [
            path for path in candidates if path.stem.lower() == f"{stem}_mask".lower()
        ]
        if suffix_matches:
            return suffix_matches[0]

    expected = directory / f"{stem}.*"
    raise FileNotFoundError(f"No matching file found; expected: {expected}")


def _replace_path_component(path: Path, source: str, target: str) -> Path:
    """Replace one path component case-insensitively."""
    parts = list(path.parts)
    for index, part in enumerate(parts):
        if part.lower() == source.lower():
            parts[index] = target
            return Path(*parts)
    raise ValueError(
        f"Expected path component '{source}' in VisA relative path: {path}"
    )


def _score_maps(scores_root: Path) -> list[Path]:
    """Return TIFF score maps recursively in deterministic order."""
    return sorted(
        path
        for path in scores_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )


class VisaVisualizer:
    def __init__(self, output_root: str | Path, sigma: float = 4.0):
        self.output_root = Path(output_root)
        self.sigma = sigma
        self.output_root.mkdir(parents=True, exist_ok=True)

    def _resolve_paths(
        self,
        data_root: Path,
        scores_root: Path,
        score_path: Path,
    ) -> tuple[Path, Path, Path]:
        """Resolve image, mask, and output paths for one score map."""
        relative_score = score_path.relative_to(scores_root)
        relative_stem = relative_score.with_suffix("")

        image_base = data_root / relative_stem
        image_path = _find_stem_match(image_base.parent, image_base.name)

        relative_mask_stem = _replace_path_component(
            relative_stem,
            "Images",
            "Masks",
        )
        mask_base = data_root / relative_mask_stem
        mask_path = _find_stem_match(
            mask_base.parent,
            mask_base.name,
            allow_mask_suffix=True,
        )

        output_path = (self.output_root / relative_score).with_suffix(".png")
        return image_path, mask_path, output_path

    def _render(self, image_path: Path, score_path: Path, output_path: Path) -> bool:
        """Render one score-map overlay; return False for an all-invalid map."""
        with Image.open(score_path) as score_image:
            score = np.squeeze(np.asarray(score_image, dtype=np.float32))
        if score.ndim != 2:
            raise ValueError(
                f"Expected a 2D score map, got shape {score.shape}: {score_path}"
            )

        with Image.open(image_path) as source_image:
            image = np.asarray(source_image.convert("RGB"))

        if score.shape != image.shape[:2]:
            raise ValueError(
                "Score-map/image size mismatch: "
                f"score={score.shape}, image={image.shape[:2]}, "
                f"score_path={score_path}, image_path={image_path}"
            )

        score = gaussian_filter(score, sigma=self.sigma)
        finite = score[np.isfinite(score)]
        if finite.size == 0:
            print(f"SKIP non-finite score map: {score_path}")
            return False

        vmin = float(finite.min())
        vmax = float(np.percentile(finite, 99))
        if vmax <= vmin:
            vmax = vmin + 1e-6
        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

        height, width = image.shape[:2]
        dpi = 300
        figure, axis = plt.subplots(
            figsize=(width / dpi, height / dpi),
            dpi=dpi,
        )
        figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
        axis.set_axis_off()
        axis.imshow(image, interpolation="none")
        axis.imshow(
            score,
            cmap="jet",
            norm=norm,
            interpolation="none",
            alpha=0.8,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
        plt.close(figure)
        return True

    def plot(
        self,
        data_root: str | Path,
        scores_root: str | Path,
        *,
        skip_missing: bool = False,
    ) -> tuple[int, int]:
        """Render anomaly score maps and return ``(rendered, skipped)``."""
        data_root = Path(data_root).resolve()
        scores_root = Path(scores_root).resolve()

        if not data_root.is_dir():
            raise FileNotFoundError(f"VisA dataset root does not exist: {data_root}")
        if not scores_root.is_dir():
            raise FileNotFoundError(f"Score-map root does not exist: {scores_root}")

        score_paths = _score_maps(scores_root)
        if not score_paths:
            raise FileNotFoundError(f"No TIFF score maps found under: {scores_root}")

        rendered = 0
        skipped = 0
        for score_path in score_paths:
            relative_score = score_path.relative_to(scores_root)
            if any(
                part.lower() in NORMAL_DIRECTORY_NAMES
                for part in relative_score.parts[:-1]
            ):
                skipped += 1
                continue

            try:
                image_path, mask_path, output_path = self._resolve_paths(
                    data_root,
                    scores_root,
                    score_path,
                )
                # Resolving the mask verifies the original VisA Images/Masks mapping.
                _ = mask_path
                if self._render(image_path, score_path, output_path):
                    rendered += 1
                else:
                    skipped += 1
            except (FileNotFoundError, ValueError) as error:
                if not skip_missing:
                    raise
                skipped += 1
                print(f"SKIP {score_path}: {error}")

        return rendered, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize anomaly maps for the original VisA layout"
    )
    parser.add_argument(
        "--data-root",
        default="/gpool/home/wangshaoxiong/dataset/visa",
        help="Original VisA root containing <class>/Data/Images and Masks",
    )
    parser.add_argument(
        "--scores-root",
        default='/gpool/home/wangshaoxiong/Repr/ARD-CLIP/results/anomaly_maps/visa_shot1_baseline_map/seed=111/visa',
        help="Root containing TIFF anomaly score maps",
    )
    parser.add_argument(
        "--output-root",
        default='/gpool/home/wangshaoxiong/Repr/ARD-CLIP/results/anomaly_maps/visa_shot1_baseline_map/seed=111/visa_vis',
        help="Directory in which PNG overlays will be written",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=4.0,
        help="Gaussian smoothing sigma (default: 4.0)",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Warn and continue when an image or mask cannot be resolved",
    )
    args = parser.parse_args()

    if args.sigma < 0:
        parser.error("--sigma must be non-negative")

    visualizer = VisaVisualizer(args.output_root, sigma=args.sigma)
    rendered, skipped = visualizer.plot(
        args.data_root,
        args.scores_root,
        skip_missing=args.skip_missing,
    )
    print(f"Rendered: {rendered}")
    print(f"Skipped: {skipped}")
    print(f"Saved under: {Path(args.output_root).resolve()}")


if __name__ == "__main__":
    main()
