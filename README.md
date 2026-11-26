# RobustFusionRecSys

A controlled comparison of multimodal fusion strategies for
recommendation under clean and corrupted product content.

## Models

- Early Fusion
- Intermediate Fusion
- Late Fusion
- LightGCN
- VBPR
- MMGCN
- LATTICE

## Datasets

Amazon Reviews 2023:
- Baby Products
- Sports and Outdoors
- Clothing, Shoes and Jewelry

Download the datasets from:
https://amazon-reviews-2023.github.io/

## Installation

Python 3.11 or later.

pip install -r requirements.txt
pip install -e .

## Repository Structure

- `src/`: Model implementations, training, and evaluation.
- `scripts/data/`: Dataset construction and filtering.
- `scripts/clip/`: CLIP feature extraction.
- `scripts/benchmark/`: Clean and corruption experiments.
- `scripts/analysis/`: Results analysis.
- `configs/`: Experimental configurations.
- `figures/`: Final experimental figures.

## Experimental Protocol

- Frozen CLIP ViT-B/32 features.
- Temporal leave-two-out evaluation.
- Warm-start filtering.
- Image and text corruption at 5%, 10%, 15%, and 20%.
- Five experimental replicates.
- Recall@10, Recall@20, NDCG@10, and NDCG@20.
- Average performance retention (APR).

Late Fusion independently trains visual and textual
recommenders and averages their prediction scores.

Raw datasets, extracted embeddings, checkpoints,
and experimental logs are not distributed.
