#!/bin/bash
#SBATCH --job-name=wsx
#SBATCH --partition=mixed
#SBATCH --output=./results/enh_text.txt

python test.py \
      --dataset visa \
      --data_path /gpool/home/wangshaoxiong/dataset/visa \
      --ref_json ./data/few_shot_records/visa_1shot_normal_samples.json \
      --anomaly_ref_json ./data/few_shot_records/visa_anormal_samples.json

#python test.py \
#      --dataset mvtec \
#      --data_path /gpool/home/wangshaoxiong/dataset/mvtec \
#      --ref_json ./data/few_shot_records/mvtec_1shot_normal_samples.json \
#      --anomaly_ref_json ./data/few_shot_records/mvtec_anormal_samples.json

#python test.py \
#      --dataset btad \
#      --data_path /gpool/home/wangshaoxiong/dataset/BTAD \
#      --ref_json ./data/few_shot_records/btad_1shot_normal_samples.json \
#      --anomaly_ref_json ./data/few_shot_records/btad_anormal_samples.json