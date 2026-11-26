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

SEEDS = {
    1: 42,
    2: 43,
    3: 44,
    4: 45,
    5: 46,
}

BATCH_SIZE = 1024
MAX_EPOCHS = 200
PATIENCE = 10


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--replicate",
        required=True,
        type=int,
        choices=[1, 2, 3, 4, 5],
    )

    args = parser.parse_args()

    seed = SEEDS[args.replicate]

    with open(
        ROOT / "configs/lattice_frozen.json",
        "r",
        encoding="utf-8",
    ) as f:
        frozen = json.load(f)

    cfg = frozen["datasets"][args.dataset]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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
        train_items_by_user=data.train_items_by_user,
        embedding_dim=frozen["embedding_dim"],
        feat_embed_dim=frozen["feat_embed_dim"],
        topk=frozen["topk"],
        lambda_coeff=cfg["lambda_coeff"],
        ui_layers=frozen["ui_layers"],
        item_layers=frozen["item_layers"],
        knn_chunk_size=512,
    ).to(device)

    output_dir = (
        ROOT
        / "outputs/final_results"
        / "lattice"
        / "clean"
        / args.dataset
        / f"replicate_{args.replicate:02d}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = {
        "benchmark":
            "multimodal_fusion_noise_robustness",

        "dataset":
            args.dataset,

        "method":
            "LATTICE",

        "replicate":
            args.replicate,

        "model_seed":
            seed,

        "corruption_modality":
            "none",

        "corruption_pct":
            0,

        "learning_rate":
            cfg["learning_rate"],

        "reg_weight":
            cfg["reg_weight"],

        "lambda_coeff":
            cfg["lambda_coeff"],

        "embedding_dim":
            frozen["embedding_dim"],

        "feat_embed_dim":
            frozen["feat_embed_dim"],

        "topk":
            frozen["topk"],

        "ui_layers":
            frozen["ui_layers"],

        "item_layers":
            frozen["item_layers"],

        "official_commit":
            frozen["official_commit"],

        "selection_metric":
            "validation_ndcg@20",

        "test_evaluated":
            False
    }

    with open(
        output_dir / "run_config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    result = train_lattice(
        model=model,
        data=data,
        output_dir=output_dir,
        seed=seed,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=cfg["learning_rate"],
        decay=cfg["reg_weight"],
        patience=PATIENCE,
    )

    summary = {
        **metadata,

        "best_epoch":
            result["best_epoch"],

        "training_seconds":
            result["elapsed_seconds"],

        "recall@10":
            result["validation"]["recall@10"],

        "ndcg@10":
            result["validation"]["ndcg@10"],

        "recall@20":
            result["validation"]["recall@20"],

        "ndcg@20":
            result["validation"]["ndcg@20"],
    }

    with open(
        output_dir / "benchmark_result.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
