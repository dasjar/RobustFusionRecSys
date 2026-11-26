from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.recommendation_dataset import load_recommendation_data
from src.models.vbpr_original import VBPROriginal
from src.training.lightgcn_trainer import set_seed
from src.training.vbpr_trainer import train_vbpr


ROOT = Path(__file__).resolve().parents[1]

MODEL_SEEDS = {
    1: 42,
    2: 43,
    3: 44,
    4: 45,
    5: 46,
}

NOISE_LEVELS = [5, 10, 15, 20]

MAX_EPOCHS = 300
PATIENCE = 25
BATCH_SIZE = 2048


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_manifest_level(
    manifest_path: Path,
    noise_pct: int,
):
    with open(
        manifest_path,
        "r",
        encoding="utf-8",
    ) as f:
        manifest = json.load(f)

    if manifest["modality"] != "image":
        raise ValueError(
            "VBPR must use image corruption manifest."
        )

    if (
        manifest["corruption_type"]
        != "random_item_feature_replacement"
    ):
        raise ValueError(
            "Unexpected corruption type: "
            f"{manifest['corruption_type']}"
        )

    matches = [
        level
        for level in manifest["levels"]
        if int(level["noise_pct"])
        == noise_pct
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one level for "
            f"{noise_pct}%, got {len(matches)}."
        )

    return manifest, matches[0]


def corrupt_image_features(
    clean_features: torch.Tensor,
    level: dict,
) -> torch.Tensor:

    corrupted_indices = torch.as_tensor(
        level["corrupted_item_indices"],
        dtype=torch.long,
        device=clean_features.device,
    )

    replacement_indices = torch.as_tensor(
        level["replacement_item_indices"],
        dtype=torch.long,
        device=clean_features.device,
    )

    if (
        corrupted_indices.numel()
        != replacement_indices.numel()
    ):
        raise RuntimeError(
            "Corruption and replacement index "
            "counts do not match."
        )

    if (
        corrupted_indices.numel()
        != int(level["n_corrupted"])
    ):
        raise RuntimeError(
            "Manifest n_corrupted does not match "
            "index list length."
        )

    noisy = clean_features.clone()

    # Important:
    # replacements are always read from the CLEAN
    # feature matrix, never from the partially
    # corrupted matrix.
    noisy[corrupted_indices] = (
        clean_features[replacement_indices]
    )

    # Verify selected rows really equal their
    # prescribed replacement feature vectors.
    if corrupted_indices.numel() > 0:
        if not torch.equal(
            noisy[corrupted_indices],
            clean_features[replacement_indices],
        ):
            raise RuntimeError(
                "Feature replacement verification failed."
            )

    return noisy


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

    parser.add_argument(
        "--noise-pct",
        required=True,
        type=int,
        choices=NOISE_LEVELS,
    )

    args = parser.parse_args()

    model_seed = MODEL_SEEDS[
        args.replicate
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

    set_seed(model_seed)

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

    clean_image_features = (
        data.image_embeddings.to(
            device=device,
            dtype=torch.float32,
        )
    )

    manifest_path = (
        ROOT
        / "data/processed/final_benchmarks"
        / "corruption_manifests"
        / args.dataset
        / f"replicate_{args.replicate:02d}"
        / "image.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            manifest_path
        )

    manifest, level = load_manifest_level(
        manifest_path=manifest_path,
        noise_pct=args.noise_pct,
    )

    if int(manifest["n_items"]) != data.n_items:
        raise RuntimeError(
            f"Manifest has {manifest['n_items']} items "
            f"but loader has {data.n_items}."
        )

    if int(manifest["replicate"]) != args.replicate:
        raise RuntimeError(
            "Manifest replicate mismatch."
        )

    noisy_image_features = corrupt_image_features(
        clean_features=clean_image_features,
        level=level,
    )

    # Same preprocessing as clean VBPR:
    # frozen CLIP rows are L2 normalized before
    # being supplied to the model.
    noisy_image_features = F.normalize(
        noisy_image_features,
        p=2,
        dim=1,
    )

    model = VBPROriginal(
        n_users=data.n_users,
        n_items=data.n_items,
        visual_features=noisy_image_features,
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
        / "noise"
        / args.dataset
        / f"replicate_{args.replicate:02d}"
        / "image"
        / f"noise_{args.noise_pct:02d}"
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
            model_seed,

        "corruption_seed":
            int(
                manifest[
                    "base_corruption_seed"
                ]
            ),

        "effective_corruption_seed":
            int(
                manifest[
                    "effective_corruption_seed"
                ]
            ),

        "corruption_modality":
            "image",

        "corruption_pct":
            args.noise_pct,

        "corruption_type":
            manifest[
                "corruption_type"
            ],

        "n_corrupted":
            int(
                level["n_corrupted"]
            ),

        "manifest_path":
            str(manifest_path),

        "manifest_sha256":
            sha256_file(
                manifest_path
            ),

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

        "batch_size":
            BATCH_SIZE,

        "max_epochs":
            MAX_EPOCHS,

        "patience":
            PATIENCE,

        "selection_metric":
            "validation_ndcg@20",

        "test_evaluated":
            False,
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

    print(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    result = train_vbpr(
        model=model,
        data=data,
        output_dir=output_dir,
        seed=model_seed,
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

    print()
    print("=" * 80)
    print("FINAL RESULT")
    print("=" * 80)
    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
