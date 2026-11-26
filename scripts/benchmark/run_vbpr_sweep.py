from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.recommendation_dataset import (
    load_recommendation_data,
)
from src.models.vbpr_original import (
    VBPROriginal,
)
from src.training.lightgcn_trainer import (
    set_seed,
)
from src.training.vbpr_trainer import (
    train_vbpr,
)


ROOT = Path(__file__).resolve().parents[1]

DIMENSIONS = [
    (10, 10),
    (20, 20),
    (40, 40),
]

LEARNING_RATES = [
    0.001,
    0.01,
    0.05,
]

LAMBDA_THETA = [
    0.1,
    1.0,
    10.0,
]

SEED = 42

BATCH_SIZE = 2048
MAX_EPOCHS = 150
PATIENCE = 15


def grid():
    return list(
        itertools.product(
            DIMENSIONS,
            LEARNING_RATES,
            LAMBDA_THETA,
        )
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--task-id",
        required=True,
        type=int,
    )

    args = parser.parse_args()

    configs = grid()

    if not (
        0
        <= args.task_id
        < len(configs)
    ):
        raise ValueError(
            args.task_id
        )

    (
        dimensions,
        learning_rate,
        lambda_theta,
    ) = configs[
        args.task_id
    ]

    (
        latent_dim,
        visual_dim,
    ) = dimensions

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
        dataset=args.dataset,
        save_mapping_files=False,
    )

    # Same frozen CLIP image representation
    # used throughout the benchmark.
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
        latent_dim=latent_dim,
        visual_dim=visual_dim,
    ).to(device)

    output_dir = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "vbpr_tuning"
        / f"config_{args.task_id:03d}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "dataset":
            args.dataset,

        "task_id":
            args.task_id,

        "seed":
            SEED,

        "latent_dim":
            latent_dim,

        "visual_dim":
            visual_dim,

        "learning_rate":
            learning_rate,

        "lambda_theta":
            lambda_theta,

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

        "visual_features":
            "frozen_CLIP_ViT-B-32",

        "selection_metric":
            "validation_ndcg@20",

        "test_evaluated":
            False,
    }

    with open(
        output_dir
        / "config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            config,
            f,
            indent=2,
        )

    print(
        json.dumps(
            config,
            indent=2,
        )
    )

    train_vbpr(
        model=model,
        data=data,
        output_dir=output_dir,
        seed=SEED,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=learning_rate,
        lambda_theta=lambda_theta,
        patience=PATIENCE,
    )


if __name__ == "__main__":
    main()
