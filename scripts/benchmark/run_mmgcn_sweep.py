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
from src.models.mmgcn_original import (
    MMGCNOriginal,
)
from src.training.mmgcn_trainer import (
    train_mmgcn,
)


ROOT = Path(__file__).resolve().parents[1]

LRS = [
    5e-5,
    1e-4,
    5e-4,
]

REGS = [
    1e-5,
    1e-4,
]

ID_DIM = 64
MODALITY_DIM = 256
BATCH_SIZE = 1024

MAX_EPOCHS = 300
PATIENCE = 20
SEED = 42


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "sports_and_outdoors",
            "clothing_shoes_and_jewelry",
        ],
    )

    parser.add_argument(
        "--task-id",
        required=True,
        type=int,
    )

    args = parser.parse_args()

    grid = list(
        itertools.product(
            LRS,
            REGS,
        )
    )

    if not 0 <= args.task_id < len(grid):
        raise ValueError(args.task_id)

    lr, reg = grid[
        args.task_id
    ]

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda")

    data = load_recommendation_data(
        project_root=ROOT,
        dataset=args.dataset,
        save_mapping_files=False,
    )

    image = F.normalize(
        data.image_embeddings.to(
            device=device,
            dtype=torch.float32,
        ),
        p=2,
        dim=1,
    )

    text = F.normalize(
        data.text_embeddings.to(
            device=device,
            dtype=torch.float32,
        ),
        p=2,
        dim=1,
    )

    model = MMGCNOriginal(
        n_users=data.n_users,
        n_items=data.n_items,
        image_features=image,
        text_features=text,
        train_items_by_user=
            data.train_items_by_user,
        id_dim=ID_DIM,
        modality_dim=MODALITY_DIM,
        reg_weight=reg,
    ).to(device)

    output_dir = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "mmgcn_tuning"
        / f"config_{args.task_id:02d}"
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

        "id_dim":
            ID_DIM,

        "modality_dim":
            MODALITY_DIM,

        "learning_rate":
            lr,

        "reg_weight":
            reg,

        "batch_size":
            BATCH_SIZE,

        "max_epochs":
            MAX_EPOCHS,

        "patience":
            PATIENCE,

        "aggregation":
            "mean",

        "combination":
            "concat",

        "gcn_blocks":
            3,

        "has_id":
            True,

        "modalities": [
            "image",
            "text",
        ],

        "fusion":
            "arithmetic_mean",

        "official_commit":
            "41b3bc3f16bdb4a173ca6f5cc97fe397cda360de",

        "selection_metric":
            "validation_ndcg@20",

        "test_evaluated":
            False,
    }

    with open(
        output_dir / "config.json",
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

    train_mmgcn(
        model=model,
        data=data,
        output_dir=output_dir,
        seed=SEED,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=lr,
        patience=PATIENCE,
    )


if __name__ == "__main__":
    main()
