#!/bin/bash
#SBATCH --job-name=wsx
#SBATCH --partition=mixed
#SBATCH --exclude=R750XA-3
#SBATCH --output=./log.txt

K_SHOT=1
SAVE_PATH="./results/"
DATASET='brats'

python test.py \
    --dataset   ${DATASET} \
    --data_path /gpool/home/wangshaoxiong/dataset/${DATASET} \
    --save_path ${SAVE_PATH} \
    --k_shot    ${K_SHOT} \
    --ref_json  ./data/few_shot_records/${DATASET}_${K_SHOT}shot_normal_samples.json \
    --anomaly_ref_json ./data/few_shot_records/${DATASET}_anormal_samples.json \
    --log_name ${DATASET}_shot${K_SHOT}_baseline_map
#    --disable_anomaly_map_save \
