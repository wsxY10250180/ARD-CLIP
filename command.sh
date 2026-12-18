#!/bin/bash
#SBATCH --job-name=wsx
#SBATCH --output=./log2.txt
#SBATCH --exclude=langchao01


DATASET='brats'

python utils/mine_qualitative_cases_dataroot_v3.py \
  --heatmap-root /gpool/home/wangshaoxiong/Repr/heatmap \
  --data-root /gpool/home/wangshaoxiong/dataset/${DATASET} \
  --ours ARDCLIP \
  --norm per_heatmap \
  --out-dir /gpool/home/wangshaoxiong/Repr/heatmap_brats

#python utils/convert_dataset_structure.py \
#  --src-root /gpool/home/wangshaoxiong/Repr/heatmap/adaptclip/visa \
#  --dst-root /gpool/home/wangshaoxiong/Repr/heatmap/adaptclip/visa_v2