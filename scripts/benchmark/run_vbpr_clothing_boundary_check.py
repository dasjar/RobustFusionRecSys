from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.recommendation_dataset import load_recommendation_data
from src.models.vbpr_original import VBPROriginal
from src.training.lightgcn_trainer import set_seed
from src.training.vbpr_trainer import train_vbpr


ROOT = Path(__file__).resolve().parents[1]

DATASET = "clothing_shoes_and_jewelry"

CONFIGS = [
    {
        "latent_dim": 10,
        "visual_dim": 10,
    },
    {
        "latent_dim": 20,
        "visual_dim": 20,
    },
    {
        "latent_dim": 40,
        "visual_dim": 40,
    },
]

LEARNING_RATE = 0.05
LAMBDA_THETA = 0.1

SEED = 42

BATCH_SIZE = 2048
MAX_EPOCHS = 300
PATIENCE = 25


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task-id",
        required=True,
        type=int,
    )

    args = parser.parse_args()

    if not 0 <= args.task_id < len(CONFIGS):
        raise ValueError(args.task_id)

    config = CONFIGS[
        args.task_id
    ]

    set_seed(SEED)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError(
            "CUDA required."
        )

    data = load_recommendation_data(
        project_root=ROOT,
        dataset=DATASET,
        save_mapping_files=False,
    )

    image_features = F.normalize(
        data.image_embeddings.to(
            device=device,
            dtype=torch.float32,
        ),
        p=2,
        dim=1,
    )

    model = VBPROriginal(
        n_users=data.n_users,
        n_items=data.n_items,
        visual_features=image_features,
        latent_dim=config[
            "latent_dim"
        ],
        visual_dim=config[
            "visual_dim"
        ],
    ).to(device)

    output_dir = (
        ROOT
        / "outputs/results/recommendation"
        / DATASET
        / "vbpr_boundary_check"
        / f"config_{args.task_id:03d}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = {
        "dataset":
            DATASET,

        "task_id":
            args.task_id,

        "seed":
            SEED,

        "latent_dim":
            config["latent_dim"],

        "visual_dim":
            config["visual_dim"],

        "learning_rate":
            LEARNING_RATE,

        "lambda_theta":
            LAMBDA_THETA,

        "lambda_E":
            0.0,

        "optimizer":
            "SGD",

        "batch_size":
            BATCH_SIZE,

        "max_epochs":
            MAX_EPOCHS,

        "patience":
            PATIENCE,

        "selection_metric":
            "validation_ndcg@20",

        "purpose":
            "epoch_budget_boundary_check",

        "test_evaluated":
            False,
    }

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    results = train_vbpr(
        model=model,
        data=data,
        output_dir=output_dir,
        seed=SEED,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        lambda_theta=LAMBDA_THETA,
        patience=PATIENCE,
    )

    print()
    print("=" * 90)
    print("BOUNDARY CHECK RESULT")
    print("=" * 90)

    print(
        json.dumps(
            results,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
