from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.recommendation_dataset import load_recommendation_data
from src.models.lattice_original import LATTICEOriginal
from src.training.lattice_trainer import train_lattice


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
MAX_EPOCHS = 200
PATIENCE = 10


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_level(path, modality, noise_pct):
    with open(path) as f:
        manifest = json.load(f)

    if manifest["modality"] != modality:
        raise RuntimeError("Manifest modality mismatch.")

    level = next(
        x for x in manifest["levels"]
        if int(x["noise_pct"]) == noise_pct
    )

    return manifest, level


def corrupt(features, level):

    idx = torch.tensor(
        level["corrupted_item_indices"],
        dtype=torch.long,
        device=features.device,
    )

    rep = torch.tensor(
        level["replacement_item_indices"],
        dtype=torch.long,
        device=features.device,
    )

    if len(idx) != int(level["n_corrupted"]):
        raise RuntimeError("Corruption count mismatch.")

    noisy = features.clone()

    noisy[idx] = features[rep]

    return noisy


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True)

    parser.add_argument(
        "--replicate",
        type=int,
        required=True,
        choices=[1,2,3,4,5],
    )

    parser.add_argument(
        "--modality",
        required=True,
        choices=["image", "text"],
    )

    parser.add_argument(
        "--noise-pct",
        type=int,
        required=True,
        choices=NOISE_LEVELS,
    )

    args = parser.parse_args()

    seed = MODEL_SEEDS[args.replicate]

    with open(
        ROOT / "configs/lattice_frozen.json"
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

    manifest, level = load_level(
        manifest_path,
        args.modality,
        args.noise_pct,
    )

    if int(manifest["n_items"]) != data.n_items:
        raise RuntimeError("Item count mismatch.")

    if args.modality == "image":
        image = corrupt(clean_image, level)
        text = clean_text.clone()
    else:
        image = clean_image.clone()
        text = corrupt(clean_text, level)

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
            "LATTICE",

        "replicate":
            args.replicate,

        "model_seed":
            seed,

        "corruption_seed":
            int(manifest["base_corruption_seed"]),

        "effective_corruption_seed":
            int(manifest["effective_corruption_seed"]),

        "corruption_modality":
            args.modality,

        "corruption_pct":
            args.noise_pct,

        "n_corrupted":
            int(level["n_corrupted"]),

        "manifest_sha256":
            sha256_file(manifest_path),

        "learning_rate":
            cfg["learning_rate"],

        "reg_weight":
            cfg["reg_weight"],

        "lambda_coeff":
            cfg["lambda_coeff"],

        "official_commit":
            frozen["official_commit"],

        "test_evaluated":
            False,
    }

    with open(
        output_dir / "run_config.json",
        "w",
    ) as f:
        json.dump(metadata, f, indent=2)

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
    ) as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
