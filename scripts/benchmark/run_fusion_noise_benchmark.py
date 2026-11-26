from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from src.benchmark.result_schema import save_final_result
from src.data.graph_utils import build_normalized_bipartite_graph
from src.data.recommendation_dataset import load_recommendation_data
from src.evaluation.full_ranking import evaluate_full_ranking
from src.models.cavlf_graph import CAVLFGraph
from src.models.fusion_strategies import ControlledFusionModel
from src.training.cavlf_graph_trainer import train_cavlf_graph
from src.training.fusion_trainer import train_fusion_model
from src.training.lightgcn_trainer import set_seed


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    ROOT / "configs/final_benchmark.json"
)

MANIFEST_ROOT = (
    ROOT
    / "data/processed/final_benchmarks/"
    "corruption_manifests"
)

SEMANTIC_K = 10
SEMANTIC_LAYERS = 1
CHUNK_SIZE = 1024

BATCH_SIZE = 2048
MAX_EPOCHS = 100
PATIENCE = 20


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "early_fusion",
            "separate_fusion",
            "late_fusion",
        ],
    )

    parser.add_argument(
        "--replicate",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--corruption-modality",
        required=True,
        choices=[
            "image",
            "text",
        ],
    )

    parser.add_argument(
        "--corruption-pct",
        required=True,
        type=int,
        choices=[
            5,
            10,
            15,
            20,
        ],
    )

    return parser.parse_args()


def sha256_file(path: Path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def get_replicate(
    benchmark,
    replicate_id,
):
    for entry in benchmark["replicates"]:
        if int(
            entry["replicate"]
        ) == replicate_id:
            return entry

    raise ValueError(
        f"Unknown replicate: {replicate_id}"
    )


def load_manifest_level(
    dataset,
    replicate,
    modality,
    corruption_pct,
):
    manifest_path = (
        MANIFEST_ROOT
        / dataset
        / f"replicate_{replicate:02d}"
        / f"{modality}.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            manifest_path
        )

    with open(
        manifest_path,
        "r",
        encoding="utf-8",
    ) as f:
        manifest = json.load(f)

    if manifest["dataset"] != dataset:
        raise RuntimeError(
            "Manifest dataset mismatch."
        )

    if manifest["modality"] != modality:
        raise RuntimeError(
            "Manifest modality mismatch."
        )

    level = None

    for candidate in manifest["levels"]:
        if int(
            candidate["noise_pct"]
        ) == corruption_pct:
            level = candidate
            break

    if level is None:
        raise RuntimeError(
            f"Noise level {corruption_pct} "
            f"not found in {manifest_path}"
        )

    return (
        manifest_path,
        manifest,
        level,
    )


def apply_corruption(
    features,
    indices,
    replacements,
):
    output = features.clone()

    if len(indices) == 0:
        return output

    idx = torch.as_tensor(
        indices,
        dtype=torch.long,
        device=features.device,
    )

    rep = torch.as_tensor(
        replacements,
        dtype=torch.long,
        device=features.device,
    )

    # Read from the original clean feature tensor,
    # not from progressively modified output.
    output[idx] = features[rep]

    return output


def build_topk_graph(
    features: torch.Tensor,
    k: int,
):
    features = F.normalize(
        features,
        p=2,
        dim=1,
    )

    n_items = features.shape[0]

    rows_all = []
    cols_all = []
    vals_all = []

    for start in range(
        0,
        n_items,
        CHUNK_SIZE,
    ):
        end = min(
            start + CHUNK_SIZE,
            n_items,
        )

        similarities = (
            features[start:end]
            @ features.T
        )

        local_idx = torch.arange(
            end - start,
            device=features.device,
        )

        global_idx = torch.arange(
            start,
            end,
            device=features.device,
        )

        similarities[
            local_idx,
            global_idx,
        ] = -float("inf")

        values, indices = torch.topk(
            similarities,
            k=k,
            dim=1,
            largest=True,
            sorted=False,
        )

        rows = (
            global_idx[:, None]
            .expand(-1, k)
            .reshape(-1)
            .cpu()
            .numpy()
        )

        rows_all.append(rows)

        cols_all.append(
            indices
            .reshape(-1)
            .cpu()
            .numpy()
        )

        vals_all.append(
            values
            .reshape(-1)
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    rows = np.concatenate(
        rows_all
    )

    cols = np.concatenate(
        cols_all
    )

    vals = np.concatenate(
        vals_all
    )

    adjacency = sp.coo_matrix(
        (
            vals,
            (
                rows,
                cols,
            ),
        ),
        shape=(
            n_items,
            n_items,
        ),
        dtype=np.float32,
    ).tocsr()

    adjacency = adjacency.maximum(
        adjacency.T
    )

    adjacency.eliminate_zeros()

    degree = np.asarray(
        adjacency.sum(axis=1)
    ).reshape(-1)

    inv_sqrt = np.zeros_like(
        degree,
        dtype=np.float32,
    )

    valid = degree > 0

    inv_sqrt[valid] = (
        1.0
        / np.sqrt(
            degree[valid]
        )
    )

    d = sp.diags(
        inv_sqrt
    )

    return (
        d
        @ adjacency
        @ d
    ).tocoo()


def scipy_to_torch_sparse(
    matrix,
    device,
):
    matrix = matrix.tocoo()

    indices = torch.tensor(
        np.vstack(
            [
                matrix.row,
                matrix.col,
            ]
        ),
        dtype=torch.long,
        device=device,
    )

    values = torch.tensor(
        matrix.data,
        dtype=torch.float32,
        device=device,
    )

    return torch.sparse_coo_tensor(
        indices=indices,
        values=values,
        size=matrix.shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()


def run_early_or_intermediate(
    args,
    data,
    user_item_graph,
    image,
    text,
    device,
    embedding_dim,
    n_layers,
    learning_rate,
    reg_weight,
    model_seed,
    run_dir,
):
    visual_graph = None
    text_graph = None
    fused_graph = None

    graph_start = time.time()

    if args.method == "early_fusion":

        image_normalized = F.normalize(
            image,
            p=2,
            dim=1,
        )

        text_normalized = F.normalize(
            text,
            p=2,
            dim=1,
        )

        fused_features = F.normalize(
            image_normalized
            + text_normalized,
            p=2,
            dim=1,
        )

        fused_graph = scipy_to_torch_sparse(
            build_topk_graph(
                fused_features,
                SEMANTIC_K,
            ),
            device,
        )

    else:

        visual_graph = scipy_to_torch_sparse(
            build_topk_graph(
                image,
                SEMANTIC_K,
            ),
            device,
        )

        text_graph = scipy_to_torch_sparse(
            build_topk_graph(
                text,
                SEMANTIC_K,
            ),
            device,
        )

    graph_seconds = (
        time.time()
        - graph_start
    )

    set_seed(
        model_seed
    )

    model = ControlledFusionModel(
        n_users=data.n_users,
        n_items=data.n_items,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        semantic_layers=SEMANTIC_LAYERS,
        strategy=args.method,
    ).to(device)

    results = train_fusion_model(
        model=model,
        user_item_graph=user_item_graph,
        visual_graph=visual_graph,
        text_graph=text_graph,
        fused_graph=fused_graph,
        data=data,
        output_dir=run_dir,
        seed=model_seed,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=learning_rate,
        reg_weight=reg_weight,
        patience=PATIENCE,
        eval_every=1,
        ks=(10, 20),
    )

    return {
        "metrics":
            results["validation"],

        "best_epoch":
            int(results["best_epoch"]),

        "training_seconds":
            float(
                results["elapsed_seconds"]
            ),

        "graph_build_seconds":
            float(graph_seconds),

        "extra":
            {},
    }


def run_true_late(
    args,
    data,
    user_item_graph,
    image,
    text,
    device,
    embedding_dim,
    n_layers,
    learning_rate,
    reg_weight,
    model_seed,
    run_dir,
):
    visual_seed = model_seed

    text_seed = (
        model_seed
        + 100000
    )

    graph_start = time.time()

    visual_graph = scipy_to_torch_sparse(
        build_topk_graph(
            image,
            SEMANTIC_K,
        ),
        device,
    )

    text_graph = scipy_to_torch_sparse(
        build_topk_graph(
            text,
            SEMANTIC_K,
        ),
        device,
    )

    graph_seconds = (
        time.time()
        - graph_start
    )

    # -------------------------
    # Visual recommender
    # -------------------------

    set_seed(
        visual_seed
    )

    visual_model = CAVLFGraph(
        n_users=data.n_users,
        n_items=data.n_items,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        semantic_layers=SEMANTIC_LAYERS,
    ).to(device)

    visual_result = train_cavlf_graph(
        model=visual_model,
        user_item_graph=user_item_graph,
        item_graph=visual_graph,
        data=data,
        output_dir=
            run_dir
            / "visual_branch",
        seed=visual_seed,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=learning_rate,
        reg_weight=reg_weight,
        patience=PATIENCE,
        eval_every=1,
        ks=(10, 20),
        evaluate_test=False,
    )

    # -------------------------
    # Text recommender
    # -------------------------

    set_seed(
        text_seed
    )

    text_model = CAVLFGraph(
        n_users=data.n_users,
        n_items=data.n_items,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        semantic_layers=SEMANTIC_LAYERS,
    ).to(device)

    text_result = train_cavlf_graph(
        model=text_model,
        user_item_graph=user_item_graph,
        item_graph=text_graph,
        data=data,
        output_dir=
            run_dir
            / "text_branch",
        seed=text_seed,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=learning_rate,
        reg_weight=reg_weight,
        patience=PATIENCE,
        eval_every=1,
        ks=(10, 20),
        evaluate_test=False,
    )

    # -------------------------
    # Score-level fusion
    # -------------------------

    visual_model.eval()
    text_model.eval()

    with torch.no_grad():

        (
            visual_users,
            visual_items,
        ) = visual_model.get_all_embeddings(
            user_item_graph=
                user_item_graph,
            item_graph=
                visual_graph,
        )

        (
            text_users,
            text_items,
        ) = text_model.get_all_embeddings(
            user_item_graph=
                user_item_graph,
            item_graph=
                text_graph,
        )

        scale = (
            1.0
            / math.sqrt(2.0)
        )

        late_users = torch.cat(
            [
                visual_users * scale,
                text_users * scale,
            ],
            dim=1,
        )

        late_items = torch.cat(
            [
                visual_items * scale,
                text_items * scale,
            ],
            dim=1,
        )

        metrics = evaluate_full_ranking(
            user_embeddings=
                late_users,
            item_embeddings=
                late_items,
            exclude_items_by_user=
                data.train_items_by_user,
            eval_user_idx=
                data.val_user_idx,
            eval_item_idx=
                data.val_item_idx,
            ks=(10, 20),
        )

        n_check = min(
            100,
            data.n_users,
            data.n_items,
        )

        explicit_scores = (
            0.5
            * (
                visual_users[:n_check]
                * visual_items[:n_check]
            ).sum(dim=1)
            +
            0.5
            * (
                text_users[:n_check]
                * text_items[:n_check]
            ).sum(dim=1)
        )

        concatenated_scores = (
            late_users[:n_check]
            * late_items[:n_check]
        ).sum(dim=1)

        max_score_error = float(
            (
                explicit_scores
                - concatenated_scores
            )
            .abs()
            .max()
            .item()
        )

    if max_score_error > 1e-5:
        raise RuntimeError(
            "Late fusion score "
            "verification failed: "
            f"{max_score_error}"
        )

    training_seconds = (
        float(
            visual_result[
                "elapsed_seconds"
            ]
        )
        +
        float(
            text_result[
                "elapsed_seconds"
            ]
        )
    )

    return {
        "metrics":
            metrics,

        "best_epoch":
            -1,

        "training_seconds":
            training_seconds,

        "graph_build_seconds":
            float(graph_seconds),

        "extra": {
            "visual_best_epoch":
                int(
                    visual_result[
                        "best_epoch"
                    ]
                ),

            "text_best_epoch":
                int(
                    text_result[
                        "best_epoch"
                    ]
                ),

            "visual_branch_seed":
                visual_seed,

            "text_branch_seed":
                text_seed,

            "visual_validation_ndcg@20":
                float(
                    visual_result[
                        "validation"
                    ][
                        "ndcg@20"
                    ]
                ),

            "text_validation_ndcg@20":
                float(
                    text_result[
                        "validation"
                    ][
                        "ndcg@20"
                    ]
                ),

            "score_equivalence_max_error":
                max_score_error,
        },
    }


def main():
    args = parse_args()

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        benchmark = json.load(f)

    replicate = get_replicate(
        benchmark,
        args.replicate,
    )

    model_seed = int(
        replicate["model_seed"]
    )

    corruption_seed = int(
        replicate["corruption_seed"]
    )

    (
        manifest_path,
        manifest,
        level,
    ) = load_manifest_level(
        dataset=args.dataset,
        replicate=args.replicate,
        modality=args.corruption_modality,
        corruption_pct=args.corruption_pct,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError(
            "CUDA is required."
        )

    data = load_recommendation_data(
        project_root=ROOT,
        dataset=args.dataset,
        save_mapping_files=False,
    )

    if int(
        manifest["n_items"]
    ) != int(
        data.n_items
    ):
        raise RuntimeError(
            "Manifest item count does not "
            "match dataset item count."
        )

    clean_image = (
        data.image_embeddings.to(
            device=device,
            dtype=torch.float32,
        )
    )

    clean_text = (
        data.text_embeddings.to(
            device=device,
            dtype=torch.float32,
        )
    )

    indices = np.asarray(
        level[
            "corrupted_item_indices"
        ],
        dtype=np.int64,
    )

    replacements = np.asarray(
        level[
            "replacement_item_indices"
        ],
        dtype=np.int64,
    )

    if len(indices) != int(
        level["n_corrupted"]
    ):
        raise RuntimeError(
            "Manifest corrupted item "
            "count mismatch."
        )

    image = clean_image.clone()
    text = clean_text.clone()

    if (
        args.corruption_modality
        == "image"
    ):
        image = apply_corruption(
            clean_image,
            indices,
            replacements,
        )

    elif (
        args.corruption_modality
        == "text"
    ):
        text = apply_corruption(
            clean_text,
            indices,
            replacements,
        )

    # Sanity checks.
    if len(indices) > 0:

        idx_tensor = torch.as_tensor(
            indices,
            dtype=torch.long,
            device=device,
        )

        rep_tensor = torch.as_tensor(
            replacements,
            dtype=torch.long,
            device=device,
        )

        if (
            args.corruption_modality
            == "image"
        ):
            max_replacement_error = float(
                (
                    image[idx_tensor]
                    - clean_image[rep_tensor]
                )
                .abs()
                .max()
                .item()
            )

            unchanged_modality_error = float(
                (
                    text
                    - clean_text
                )
                .abs()
                .max()
                .item()
            )

        else:
            max_replacement_error = float(
                (
                    text[idx_tensor]
                    - clean_text[rep_tensor]
                )
                .abs()
                .max()
                .item()
            )

            unchanged_modality_error = float(
                (
                    image
                    - clean_image
                )
                .abs()
                .max()
                .item()
            )

        if max_replacement_error > 1e-6:
            raise RuntimeError(
                "Corruption replacement "
                "verification failed."
            )

        if unchanged_modality_error > 0:
            raise RuntimeError(
                "Uncorrupted modality changed."
            )

    best_config_path = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "lightgcn_tuning_official"
        / "best_config.json"
    )

    with open(
        best_config_path,
        "r",
        encoding="utf-8",
    ) as f:
        best = json.load(f)

    embedding_dim = int(
        best["embedding_dim"]
    )

    n_layers = int(
        best["layers"]
    )

    learning_rate = float(
        best["learning_rate"]
    )

    reg_weight = float(
        best["reg_weight"]
    )

    user_item_graph = (
        build_normalized_bipartite_graph(
            n_users=data.n_users,
            n_items=data.n_items,
            user_idx=data.train_user_idx,
            item_idx=data.train_item_idx,
            device=device,
        )
    )

    condition_name = (
        f"{args.corruption_modality}_"
        f"{args.corruption_pct:02d}"
    )

    run_dir = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "benchmark_noise_validation"
        / args.method
        / condition_name
        / f"replicate_{args.replicate:02d}"
    )

    print("=" * 90)
    print("FROZEN FUSION NOISE BENCHMARK")
    print("=" * 90)
    print("Dataset:", args.dataset)
    print("Method:", args.method)
    print("Replicate:", args.replicate)
    print(
        "Corruption:",
        args.corruption_modality,
        args.corruption_pct,
    )
    print(
        "Corrupted items:",
        len(indices),
    )
    print(
        "Manifest:",
        manifest_path,
    )

    if args.method in {
        "early_fusion",
        "separate_fusion",
    }:

        outcome = (
            run_early_or_intermediate(
                args=args,
                data=data,
                user_item_graph=
                    user_item_graph,
                image=image,
                text=text,
                device=device,
                embedding_dim=
                    embedding_dim,
                n_layers=n_layers,
                learning_rate=
                    learning_rate,
                reg_weight=
                    reg_weight,
                model_seed=
                    model_seed,
                run_dir=run_dir,
            )
        )

    else:

        outcome = run_true_late(
            args=args,
            data=data,
            user_item_graph=
                user_item_graph,
            image=image,
            text=text,
            device=device,
            embedding_dim=
                embedding_dim,
            n_layers=n_layers,
            learning_rate=
                learning_rate,
            reg_weight=
                reg_weight,
            model_seed=
                model_seed,
            run_dir=run_dir,
        )

    metrics = outcome[
        "metrics"
    ]

    standardized = {
        "benchmark":
            benchmark[
                "benchmark_name"
            ],

        "dataset":
            args.dataset,

        "method":
            args.method,

        "replicate":
            args.replicate,

        "model_seed":
            model_seed,

        "corruption_seed":
            corruption_seed,

        "corruption_modality":
            args.corruption_modality,

        "corruption_pct":
            args.corruption_pct,

        "split":
            "validation",

        "recall@10":
            float(
                metrics["recall@10"]
            ),

        "ndcg@10":
            float(
                metrics["ndcg@10"]
            ),

        "recall@20":
            float(
                metrics["recall@20"]
            ),

        "ndcg@20":
            float(
                metrics["ndcg@20"]
            ),

        "best_epoch":
            int(
                outcome["best_epoch"]
            ),

        "training_seconds":
            float(
                outcome[
                    "training_seconds"
                ]
            ),

        "graph_build_seconds":
            float(
                outcome[
                    "graph_build_seconds"
                ]
            ),

        "git_commit":
            get_git_commit(),

        "slurm_job_id":
            str(
                os.environ.get(
                    "SLURM_JOB_ID",
                    "interactive",
                )
            ),

        "manifest_path":
            str(
                manifest_path.relative_to(
                    ROOT
                )
            ),

        "manifest_sha256":
            sha256_file(
                manifest_path
            ),

        "effective_corruption_seed":
            int(
                manifest[
                    "effective_corruption_seed"
                ]
            ),

        "n_corrupted_items":
            int(
                level["n_corrupted"]
            ),

        "n_items":
            int(
                data.n_items
            ),

        "embedding_dim":
            embedding_dim,

        "n_layers":
            n_layers,

        "semantic_layers":
            SEMANTIC_LAYERS,

        "semantic_k":
            SEMANTIC_K,

        "learning_rate":
            learning_rate,

        "reg_weight":
            reg_weight,

        "max_epochs":
            MAX_EPOCHS,

        "patience":
            PATIENCE,

        "test_evaluated":
            False,

        **outcome["extra"],
    }

    result_path = (
        ROOT
        / "outputs/final_results/runs"
        / args.dataset
        / args.method
        / condition_name
        / f"replicate_{args.replicate:02d}.json"
    )

    save_final_result(
        result_path,
        standardized,
    )

    with open(
        run_dir
        / "standardized_result.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            standardized,
            f,
            indent=2,
        )

    print()
    print("=" * 90)
    print("STANDARDIZED RESULT")
    print("=" * 90)
    print(
        json.dumps(
            standardized,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
