# ARD-CLIP

**Adaptive Relative Discrimination with CLIP for Training-Free Few-Shot Anomaly Detection**

ARD-CLIP is a training-free few-shot anomaly detection repository built on a frozen
CLIP `ViT-L/14@336px` backbone. It constructs visual memories from a small number
of target-domain reference images and combines multi-level patch matching with a
class-agnostic textual anomaly direction for image-level anomaly detection and
pixel-level anomaly localization.

The repository supports industrial anomaly detection benchmarks and a medical
anomaly detection benchmark through a shared MVTec-style metadata interface.

## Highlights

- **Training-free inference:** the CLIP backbone and all prompts remain frozen.
- **Few-shot normal memory:** supports reproducible 1-, 2-, and 4-shot references.
- **Mask-aware anomaly memory:** organizes anomaly references by category and defect type.
- **Multi-level CLIP features:** extracts visual tokens from configurable ViT layers.
- **Spatially regularized matching:** supports nearest-neighbor, KNN, sparsemax, radial,
  Euclidean, and polar matching variants.
- **Image and pixel evaluation:** reports AUROC, AP, maximum F1, and AUPRO metrics.
- **Anomaly-map export:** saves full-resolution float32 TIFF score maps for visualization.

## Repository Status

The current `test.py` entry point enables the training-free text--visual baseline:

- the visual branch compares query patches with the few-shot normal memory;
- the text branch scores query features using a normal-to-anomalous text residual;
- the anomaly reference memory is loaded and indexed by anomaly type;
- the abnormal-repulsion/ARD gating calls in `test.py` are currently commented out.

Consequently, results are determined by the active code in `test.py`. If you enable
an experimental ARD variant, record the corresponding code revision and parameters
when reporting results.

## Method Overview

```text
                                 +-------------------------+
normal references --------------> normal visual memory    |
                                 +------------+------------+
                                              |
query image -> frozen CLIP ViT -> multi-level patch tokens +-> sparse/radial matching
          |                                   |                      |
          |                                   |                      +-> visual map
          |                                   |
          |               normal/anomaly text prompts -> text residual -> text map
          |                                                                  |
          +------------------------ class token ------------------------------+
                                                                             |
                                                         score/map fusion <---+
```

The default model is OpenAI CLIP `ViT-L/14@336px`. Evaluation resizes images to
`518 x 518`; visual positional embeddings are interpolated and the resulting
`37 x 37` patch grid is used for localization.

## Supported Datasets

| Dataset | Identifier | Categories | Normal folder |
|---|---|---:|---|
| MVTec AD | `mvtec` | 15 | `good` |
| VisA | `visa` | 12 | defined by `split_csv/1cls.csv` |
| BTAD | `btad` | 3 | `ok` |
| MPDD | `mpdd` | 6 | `good` |
| BraTS conversion | `brats` | 1 (`brain`) | `good` |

Datasets are not included in this repository. Download them from their official
sources and comply with their respective licenses.

## Requirements

The code uses Python 3.10 syntax and CUDA-based evaluation. A CUDA-capable GPU is
required by the current `adeval` metric implementation.

Recommended setup:

```bash
conda create -n ardclip python=3.10 -y
conda activate ardclip

# Install a PyTorch/torchvision build compatible with your CUDA driver first.
pip install torch torchvision

# Core Python dependencies recorded by the project.
pip install -r r.txt

# Required by the visualization utilities.
pip install matplotlib scipy
```

The first run downloads `ViT-L-14-336px.pt` to `./clip_model/`. If the evaluation
machine has no Internet access, download the checkpoint in advance and place it at:

```text
ARD-CLIP/clip_model/ViT-L-14-336px.pt
```

## Dataset Preparation

### MVTec-style layout

MVTec AD, BTAD, MPDD, and the converted BraTS data are expected to follow this
layout:

```text
<dataset-root>/
├── meta.json
└── <category>/
    ├── train/
    │   └── good/                 # BTAD uses ok/
    ├── test/
    │   ├── good/                 # BTAD uses ok/
    │   └── <anomaly-type>/
    └── ground_truth/
        └── <anomaly-type>/
```

Each `meta.json` entry has the following format:

```json
{
  "train": {
    "bottle": [
      {
        "img_path": "bottle/train/good/000.png",
        "mask_path": "",
        "cls_name": "bottle",
        "specie_name": "good",
        "anomaly": 0
      }
    ]
  },
  "test": {
    "bottle": []
  }
}
```

Metadata generators are available in `data/generate_dataset_json/`:

```text
mvtec.py    visa.py    btad.py    mpdd.py    brats.py
```

These scripts currently contain dataset-root defaults in their `__main__` blocks.
Set the root to your local dataset path before running, for example:

```bash
python data/generate_dataset_json/mvtec.py
```

For VisA, `data/generate_dataset_json/visa.py` reads:

```text
<visa-root>/split_csv/1cls.csv
```

### Normal few-shot references

Generate a deterministic normal reference file:

```bash
python utils/generate_normal_ref_json.py \
  --root /path/to/mvtec \
  --k_shot 1 \
  --seed 42 \
  --out data/few_shot_records/mvtec_1shot_normal_samples.json
```

Normal reference JSON format:

```json
{
  "bottle": [
    "/absolute/path/to/mvtec/bottle/train/good/000.png"
  ]
}
```

The JSON files contain absolute paths. Regenerate or update them after moving a
dataset to another machine. The output directory must already exist.

If `--ref_json` is omitted, `test.py` can select normal training samples directly.
Use `--shuffle` and `--seed` to control that selection.

### Anomaly references

An anomaly reference must include both the image and its segmentation mask. Generate
one random valid reference for every category and anomaly type with:

```bash
python utils/generate_anomaly_ref_json.py \
  --root /path/to/mvtec \
  --out data/few_shot_records/mvtec_anormal_samples.json \
  --seed 42 \
  --verbose
```

Anomaly reference JSON format:

```json
{
  "bottle": {
    "broken_large": [
      {
        "image": "/absolute/path/to/bottle/test/broken_large/000.png",
        "mask": "/absolute/path/to/bottle/ground_truth/broken_large/000_mask.png"
      }
    ]
  }
}
```

The generator rejects masks whose anomaly disappears after conversion to the default
`37 x 37` feature grid. Reference-selection variants are also provided:

```bash
# Select the sample with the largest number of anomalous patches.
python utils/generate_anomaly_ref_json_max_patch.py \
  --root /path/to/mvtec \
  --out data/few_shot_records/mvtec_anormal_samples_max.json \
  --verbose

# Select the sample with the smallest positive number of anomalous patches.
python utils/generate_anomaly_ref_json_min_patch.py \
  --root /path/to/mvtec \
  --out data/few_shot_records/mvtec_anormal_samples_min.json \
  --verbose
```

Keep `--image-size` and `--h-feat` consistent with evaluation if you change the
default input resolution.

## Evaluation

Run a one-shot MVTec AD experiment:

```bash
python test.py \
  --dataset mvtec \
  --data_path /path/to/mvtec \
  --save_path ./results \
  --k_shot 1 \
  --ref_json data/few_shot_records/mvtec_1shot_normal_samples.json \
  --anomaly_ref_json data/few_shot_records/mvtec_anormal_samples.json \
  --match_strategy sparse_radial_knn \
  --spatial_penalty 0.01 \
  --seed 111 \
  --log_name mvtec_1shot
```

The SLURM example in `test_trainingfree.sh` can be adapted to another dataset or
cluster environment.

### Main arguments

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `mvtec` | Dataset identifier listed above |
| `--data_path` | project-specific path | Dataset root containing `meta.json` |
| `--image_size` | `518` | Evaluation resolution |
| `--k_shot` | `1` | Number of normal references per category |
| `--seed` | `111` | Random seed |
| `--ref_json` | MVTec 2-shot file | Reproducible normal reference paths |
| `--anomaly_ref_json` | MVTec anomaly file | Type-indexed masked anomaly references |
| `--text_features_list` | `24` | Visual layers used by the text-scoring branch |
| `--visual_features_list` | `6 12 18 24` | Visual layers used by the visual branch |
| `--res_features_list` | `24` | Additional extracted visual layers |
| `--match_strategy` | `sparse_radial_knn` | Patch matching strategy |
| `--spatial_penalty` | `0.01` | Spatial regularization strength |
| `--disable_anomaly_map_save` | off | Do not write TIFF anomaly maps |

`text_features_list` refers to **visual feature layers consumed by the text branch**;
it does not change the number of layers in CLIP's text encoder.

### Matching strategies

The strategy string follows:

```text
[sparse_]<spatial-penalty>_<K>nn
```

Examples:

```text
1nn
2nn
radial_3nn
sparse_radial_knn
polar_linear_2nn
```

When `knn` is used, the current default is five neighbors. Available spatial
penalties are:

```text
local, radial, radial_new, radial_margin, radial_laplace,
polar_linear, polar, radial_euc, euc_new
```

## Outputs and Metrics

The textual log is saved to:

```text
<save_path>/<log_name>.txt
```

Unless disabled, full-resolution float32 anomaly maps are saved to:

```text
<save_path>/anomaly_maps/<log_name>/seed=<seed>/<dataset>/...
```

The output directory mirrors every test image's path relative to the dataset root,
with the extension replaced by `.tiff`.

Reported metrics:

- image-level AUROC, AP, and maximum F1;
- pixel-level AUROC, AP, and maximum F1;
- pixel-level AUPRO.

## Visualization

`utils/visualizer.py` renders overlays for the MVTec-style directory layout. The
current script uses paths configured in its `__main__` block.

For the original VisA directory layout, use the command-line utility:

```bash
python utils/visualizer_visa.py \
  --data-root /path/to/visa \
  --scores-root results/anomaly_maps/visa_1shot/seed=111/visa \
  --output-root results/anomaly_maps/visa_1shot/seed=111/visa_vis \
  --sigma 4 \
  --skip-missing
```

## Project Structure

```text
ARD-CLIP/
├── clip_lib/                     # CLIP and modified ViT implementation
├── data/
│   ├── dataset.py                # Shared dataset loader
│   ├── few_shot_records/         # Reproducible reference selections
│   └── generate_dataset_json/    # Dataset metadata generators
├── models/
│   ├── clip.py                   # Frozen CLIP and text feature bank
│   ├── knn.py                    # Spatially regularized patch matching
│   └── prompt_ensemble.py        # Prompt templates and tokenization
├── utils/
│   ├── normal_memory.py          # Normal reference memory
│   ├── anomaly_memory.py         # Mask-aware anomaly memory
│   ├── metrics.py                # Image/pixel metrics
│   ├── generate_*_ref_json*.py   # Reference selection utilities
│   └── visualizer*.py            # Anomaly-map visualization
├── test.py                       # Main evaluation entry point
├── test_trainingfree.sh          # Example SLURM job
└── r.txt                         # Recorded Python dependencies
```

## Reproducibility Notes

- Always pass explicit normal and anomaly reference JSON files when comparing runs.
- Keep `--image_size`, feature layers, reference-selection settings, and matching
  strategy unchanged across experiments.
- An anomaly reference used to construct the memory is skipped when it appears in
  the test set, preventing direct self-comparison.
- The metric implementation transfers prediction and ground-truth arrays to CUDA.
- Existing JSON files contain machine-specific absolute paths and may need regeneration.

## Acknowledgements

This project uses OpenAI CLIP representations and builds on ideas from CLIP-based
anomaly detection and few-shot feature-memory methods. Please also cite the original
datasets and the upstream methods relevant to your experiments.

## Citation

If this repository is useful for your research, please cite the accompanying paper:

```text
ARD-CLIP: Adaptive Relative Discrimination with CLIP for Training-Free
Few-Shot Anomaly Detection.
```

Complete BibTeX information will be added after publication.
