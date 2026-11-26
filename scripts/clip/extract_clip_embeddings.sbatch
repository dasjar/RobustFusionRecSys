#!/bin/bash
#SBATCH --job-name=clip_embed
#SBATCH --partition=qTRDGPU
#SBATCH --array=0-5%6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/clip_feature_extraction/openai_clip_vit_b32/%A_%a.out
#SBATCH --error=outputs/logs/clip_feature_extraction/openai_clip_vit_b32/%A_%a.err

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh

conda activate adaptive-fusion-rec

export TOKENIZERS_PARALLELISM=false

python scripts/clip/extract_clip_embeddings.py \
    --task-file configs/clip/clip_vit_b32_extraction_tasks.csv \
    --task-id $SLURM_ARRAY_TASK_ID \
    --image-manifest data/processed/final_benchmarks/image_manifests/all_product_images_status.csv \
    --output-root data/processed/final_benchmarks/clip_features/openai_clip_vit_b32 \
    --model-name openai/clip-vit-base-patch32 \
    --batch-size 64
