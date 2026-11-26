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

SEEDS = [42, 43, 44, 45, 46]

MAX_EPOCHS = 300
PATIENCE = 25
BATCH_SIZE = 2048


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

    seed = SEEDS[
        args.replicate - 1
    ]

    with open(
        ROOT / "configs/vbpr_frozen.json",
        "r",
        encoding="utf-8",
    ) as f:
        frozen = json.load(f)

    cfg = frozen[
        "datasets"
    ][args.dataset]

    set_seed(seed)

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
        latent_dim=cfg[
            "latent_dim"
        ],
        visual_dim=cfg[
            "visual_dim"
        ],
    ).to(device)

    output_dir = (
        ROOT
        / "outputs/final_results"
        / "vbpr"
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
            "VBPR",

        "replicate":
            args.replicate,

        "model_seed":
            seed,

        "corruption_modality":
            "none",

        "corruption_pct":
            0,

        "latent_dim":
            cfg["latent_dim"],

        "visual_dim":
            cfg["visual_dim"],

        "learning_rate":
            cfg["learning_rate"],

        "lambda_theta":
            cfg["lambda_theta"],

        "lambda_E":
            0.0,

        "optimizer":
            "SGD",

        "max_epochs":
            MAX_EPOCHS,

        "patience":
            PATIENCE,

        "batch_size":
            BATCH_SIZE,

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

    result = train_vbpr(
        model=model,
        data=data,
        output_dir=output_dir,
        seed=seed,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=cfg[
            "learning_rate"
        ],
        lambda_theta=cfg[
            "lambda_theta"
        ],
        patience=PATIENCE,
    )

    summary = {
        **metadata,
        "best_epoch":
            result["best_epoch"],

        "training_seconds":
            result[
                "elapsed_seconds"
            ],

        "recall@10":
            result[
                "validation"
            ]["recall@10"],

        "ndcg@10":
            result[
                "validation"
            ]["ndcg@10"],

        "recall@20":
            result[
                "validation"
            ]["recall@20"],

        "ndcg@20":
            result[
                "validation"
            ]["ndcg@20"],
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
