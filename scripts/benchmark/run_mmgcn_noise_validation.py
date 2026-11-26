from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.recommendation_dataset import load_recommendation_data
from src.models.mmgcn_original import MMGCNOriginal
from src.training.mmgcn_trainer import train_mmgcn


ROOT = Path(__file__).resolve().parents[1]

MODEL_SEEDS = {
    1: 42,
    2: 43,
    3: 44,
    4: 45,
    5: 46,
}

NOISE_LEVELS = [5, 10, 15, 20]

BATCH_SIZE = 1024
MAX_EPOCHS = 300
PATIENCE = 20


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
    modality: str,
    noise_pct: int,
):
    with open(
        manifest_path,
        "r",
        encoding="utf-8",
    ) as f:
        manifest = json.load(f)

    if manifest["modality"] != modality:
        raise RuntimeError(
            f"Expected {modality} manifest, "
            f"got {manifest['modality']}"
        )

    matches = [
        level
        for level in manifest["levels"]
        if int(level["noise_pct"])
        == noise_pct
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {noise_pct}% level."
        )

    return manifest, matches[0]


def apply_replacement(
    clean_features: torch.Tensor,
    level: dict,
) -> torch.Tensor:

    idx = torch.as_tensor(
        level["corrupted_item_indices"],
        dtype=torch.long,
        device=clean_features.device,
    )

    rep = torch.as_tensor(
        level["replacement_item_indices"],
        dtype=torch.long,
        device=clean_features.device,
    )

    if idx.numel() != rep.numel():
        raise RuntimeError(
            "Corruption/replacement count mismatch."
        )

    if idx.numel() != int(level["n_corrupted"]):
        raise RuntimeError(
            "n_corrupted mismatch."
        )

    noisy = clean_features.clone()

    noisy[idx] = clean_features[rep]

    if idx.numel() > 0:
        if not torch.equal(
            noisy[idx],
            clean_features[rep],
        ):
            raise RuntimeError(
                "Replacement verification failed."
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
        "--modality",
        required=True,
        choices=["image", "text"],
    )

    parser.add_argument(
        "--noise-pct",
        required=True,
        type=int,
        choices=NOISE_LEVELS,
    )

    args = parser.parse_args()

    seed = MODEL_SEEDS[
        args.replicate
    ]

    with open(
        ROOT / "configs/mmgcn_frozen.json",
        "r",
        encoding="utf-8",
    ) as f:
        frozen = json.load(f)

    cfg = frozen[
        "datasets"
    ][args.dataset]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda")

    data = load_recommendation_data(
        project_root=ROOT,
        dataset=args.dataset,
        save_mapping_files=False,
    )

    clean_image = data.image_embeddings.to(
        device=device,
        dtype=torch.float32,
    )

    clean_text = data.text_embeddings.to(
        device=device,
        dtype=torch.float32,
    )

    manifest_path = (
        ROOT
        / "data/processed/final_benchmarks"
        / "corruption_manifests"
        / args.dataset
        / f"replicate_{args.replicate:02d}"
        / f"{args.modality}.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            manifest_path
        )

    manifest, level = load_manifest_level(
        manifest_path=manifest_path,
        modality=args.modality,
        noise_pct=args.noise_pct,
    )

    if int(manifest["n_items"]) != data.n_items:
        raise RuntimeError(
            "Manifest item count mismatch."
        )

    if int(manifest["replicate"]) != args.replicate:
        raise RuntimeError(
            "Manifest replicate mismatch."
        )

    if args.modality == "image":

        image = apply_replacement(
            clean_image,
            level,
        )

        text = clean_text.clone()

    else:

        image = clean_image.clone()

        text = apply_replacement(
            clean_text,
            level,
        )

    image = F.normalize(
        image,
        p=2,
        dim=1,
    )

    text = F.normalize(
        text,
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
        id_dim=frozen["id_dim"],
        modality_dim=
            frozen["modality_dim"],
        reg_weight=
            cfg["reg_weight"],
    ).to(device)

    output_dir = (
        ROOT
        / "outputs/final_results"
        / "mmgcn"
        / "noise"
        / args.dataset
        / f"replicate_{args.replicate:02d}"
        / args.modality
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
            "MMGCN",

        "replicate":
            args.replicate,

        "model_seed":
            seed,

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
            args.modality,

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

        "id_dim":
            frozen["id_dim"],

        "modality_dim":
            frozen["modality_dim"],

        "learning_rate":
            cfg["learning_rate"],

        "reg_weight":
            cfg["reg_weight"],

        "aggregation":
            frozen["aggregation"],

        "combination":
            frozen["combination"],

        "gcn_blocks":
            frozen["gcn_blocks"],

        "fusion":
            frozen["fusion"],

        "official_commit":
            frozen["official_commit"],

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

    result = train_mmgcn(
        model=model,
        data=data,
        output_dir=output_dir,
        seed=seed,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=
            cfg["learning_rate"],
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
