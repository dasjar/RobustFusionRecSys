from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.recommendation_dataset import load_recommendation_data
from src.models.lattice_original import LATTICEOriginal
from src.training.lattice_trainer import train_lattice


ROOT = Path(__file__).resolve().parents[1]

CONFIGS = [
    {
        "lr": 5e-4,
        "reg": 1e-5,
        "lambda_coeff": 0.9,
    },
    {
        "lr": 1e-4,
        "reg": 1e-5,
        "lambda_coeff": 0.9,
    },
    {
        "lr": 5e-4,
        "reg": 1e-4,
        "lambda_coeff": 0.9,
    },
    {
        "lr": 5e-4,
        "reg": 1e-5,
        "lambda_coeff": 0.7,
    },
]

SEED = 42

EMBED_DIM = 64
FEAT_DIM = 64
TOPK = 10

UI_LAYERS = 2
ITEM_LAYERS = 1

BATCH_SIZE = 1024
MAX_EPOCHS = 200
PATIENCE = 10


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
        choices=[0, 1, 2, 3],
    )

    args = parser.parse_args()

    cfg = CONFIGS[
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

    model = LATTICEOriginal(
        n_users=data.n_users,
        n_items=data.n_items,
        image_features=image,
        text_features=text,
        train_items_by_user=
            data.train_items_by_user,
        embedding_dim=EMBED_DIM,
        feat_embed_dim=FEAT_DIM,
        topk=TOPK,
        lambda_coeff=
            cfg["lambda_coeff"],
        ui_layers=UI_LAYERS,
        item_layers=ITEM_LAYERS,
        knn_chunk_size=512,
    ).to(device)

    output_dir = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "lattice_tuning"
        / f"config_{args.task_id:02d}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = {
        "dataset":
            args.dataset,
        "task_id":
            args.task_id,
        "seed":
            SEED,
        "learning_rate":
            cfg["lr"],
        "reg_weight":
            cfg["reg"],
        "lambda_coeff":
            cfg["lambda_coeff"],
        "embedding_dim":
            EMBED_DIM,
        "feat_embed_dim":
            FEAT_DIM,
        "topk":
            TOPK,
        "ui_layers":
            UI_LAYERS,
        "item_layers":
            ITEM_LAYERS,
        "batch_size":
            BATCH_SIZE,
        "optimizer":
            "Adam",
        "cf_model":
            "LightGCN",
        "official_commit":
            "1b72fe7a74de28ce78e4ff4008bd05b9ea55c57b",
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

    train_lattice(
        model=model,
        data=data,
        output_dir=output_dir,
        seed=SEED,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=
            cfg["lr"],
        decay=
            cfg["reg"],
        patience=PATIENCE,
    )


if __name__ == "__main__":
    main()
