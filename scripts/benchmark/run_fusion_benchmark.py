from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from src.benchmark.result_schema import (
    save_final_result,
)
from src.data.graph_utils import (
    build_normalized_bipartite_graph,
)
from src.data.recommendation_dataset import (
    load_recommendation_data,
)
from src.models.fusion_strategies import (
    ControlledFusionModel,
)
from src.training.fusion_trainer import (
    train_fusion_model,
)
from src.training.lightgcn_trainer import (
    set_seed,
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    ROOT / "configs/final_benchmark.json"
)

K = 10
CHUNK_SIZE = 1024
SEMANTIC_LAYERS = 1

BATCH_SIZE = 2048
MAX_EPOCHS = 100
PATIENCE = 20


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--strategy",
        required=True,
        choices=[
            "early_fusion",
            "separate_fusion",
            "late_fusion",
        ],
    )

    parser.add_argument(
        "--replicate",
        type=int,
        required=True,
    )

    return parser.parse_args()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def topk_graph(
    features: torch.Tensor,
    k: int,
) -> sp.coo_matrix:

    features = F.normalize(
        features,
        p=2,
        dim=1,
    )

    n_items = (
        features.shape[0]
    )

    all_rows = []
    all_cols = []
    all_vals = []

    for start in range(
        0,
        n_items,
        CHUNK_SIZE,
    ):

        end = min(
            start + CHUNK_SIZE,
            n_items,
        )

        sim = (
            features[start:end]
            @ features.T
        )

        local_rows = torch.arange(
            end - start,
            device=features.device,
        )

        global_rows = torch.arange(
            start,
            end,
            device=features.device,
        )

        sim[
            local_rows,
            global_rows,
        ] = -float("inf")

        vals, inds = torch.topk(
            sim,
            k=k,
            dim=1,
        )

        rows = (
            global_rows[:, None]
            .expand(-1, k)
            .reshape(-1)
            .cpu()
            .numpy()
        )

        all_rows.append(rows)
        all_cols.append(
            inds.reshape(-1)
            .cpu()
            .numpy()
        )
        all_vals.append(
            vals.reshape(-1)
            .cpu()
            .numpy()
        )

    rows = np.concatenate(
        all_rows
    )

    cols = np.concatenate(
        all_cols
    )

    vals = np.concatenate(
        all_vals
    ).astype(np.float32)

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
    ).tocsr()

    adjacency = adjacency.maximum(
        adjacency.T
    )

    degree = np.asarray(
        adjacency.sum(axis=1)
    ).reshape(-1)

    inv_sqrt = np.zeros_like(
        degree,
        dtype=np.float32,
    )

    mask = degree > 0

    inv_sqrt[mask] = (
        1.0
        / np.sqrt(
            degree[mask]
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


def scipy_to_torch(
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
        indices,
        values,
        size=matrix.shape,
        device=device,
    ).coalesce()


def main():

    args = parse_args()

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        benchmark = json.load(f)

    replicate = next(
        x
        for x in benchmark[
            "replicates"
        ]
        if int(
            x["replicate"]
        ) == args.replicate
    )

    model_seed = int(
        replicate[
            "model_seed"
        ]
    )

    corruption_seed = int(
        replicate[
            "corruption_seed"
        ]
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
        best[
            "embedding_dim"
        ]
    )

    n_layers = int(
        best[
            "layers"
        ]
    )

    learning_rate = float(
        best[
            "learning_rate"
        ]
    )

    reg_weight = float(
        best[
            "reg_weight"
        ]
    )

    set_seed(
        model_seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError(
            "GPU required."
        )

    data = load_recommendation_data(
        project_root=ROOT,
        dataset=args.dataset,
        save_mapping_files=False,
    )

    image = data.image_embeddings.to(
        device=device,
        dtype=torch.float32,
    )

    text = data.text_embeddings.to(
        device=device,
        dtype=torch.float32,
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

    visual_graph = None
    text_graph = None
    fused_graph = None

    graph_start = time.time()

    if args.strategy == "early_fusion":

        fused_features = F.normalize(
            F.normalize(
                image,
                p=2,
                dim=1,
            )
            +
            F.normalize(
                text,
                p=2,
                dim=1,
            ),
            p=2,
            dim=1,
        )

        fused_graph = scipy_to_torch(
            topk_graph(
                fused_features,
                K,
            ),
            device,
        )

    else:

        visual_graph = scipy_to_torch(
            topk_graph(
                image,
                K,
            ),
            device,
        )

        text_graph = scipy_to_torch(
            topk_graph(
                text,
                K,
            ),
            device,
        )

    graph_seconds = (
        time.time()
        - graph_start
    )

    model = ControlledFusionModel(
        n_users=data.n_users,
        n_items=data.n_items,
        embedding_dim=
            embedding_dim,
        n_layers=
            n_layers,
        semantic_layers=
            SEMANTIC_LAYERS,
        strategy=
            args.strategy,
    ).to(device)

    run_dir = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "benchmark_validation"
        / args.strategy
        / f"replicate_{args.replicate:02d}"
    )

    results = train_fusion_model(
        model=model,
        user_item_graph=
            user_item_graph,
        visual_graph=
            visual_graph,
        text_graph=
            text_graph,
        fused_graph=
            fused_graph,
        data=data,
        output_dir=
            run_dir,
        seed=
            model_seed,
        epochs=
            MAX_EPOCHS,
        batch_size=
            BATCH_SIZE,
        learning_rate=
            learning_rate,
        reg_weight=
            reg_weight,
        patience=
            PATIENCE,
        eval_every=1,
        ks=(10, 20),
    )

    metrics = results[
        "validation"
    ]

    standardized = {
        "benchmark":
            benchmark[
                "benchmark_name"
            ],

        "dataset":
            args.dataset,

        "method":
            args.strategy,

        "replicate":
            args.replicate,

        "model_seed":
            model_seed,

        "corruption_seed":
            corruption_seed,

        "corruption_modality":
            "none",

        "corruption_pct":
            0,

        "split":
            "validation",

        "recall@10":
            float(
                metrics[
                    "recall@10"
                ]
            ),

        "ndcg@10":
            float(
                metrics[
                    "ndcg@10"
                ]
            ),

        "recall@20":
            float(
                metrics[
                    "recall@20"
                ]
            ),

        "ndcg@20":
            float(
                metrics[
                    "ndcg@20"
                ]
            ),

        "best_epoch":
            int(
                results[
                    "best_epoch"
                ]
            ),

        "training_seconds":
            float(
                results[
                    "elapsed_seconds"
                ]
            ),

        "graph_build_seconds":
            float(
                graph_seconds
            ),

        "git_commit":
            git_commit(),

        "slurm_job_id":
            os.environ.get(
                "SLURM_JOB_ID",
                "interactive",
            ),

        "embedding_dim":
            embedding_dim,

        "n_layers":
            n_layers,

        "semantic_layers":
            SEMANTIC_LAYERS,

        "semantic_k":
            K,

        "learning_rate":
            learning_rate,

        "reg_weight":
            reg_weight,

        "test_evaluated":
            False,
    }

    result_path = (
        ROOT
        / "outputs/final_results/runs"
        / args.dataset
        / args.strategy
        / f"replicate_{args.replicate:02d}.json"
    )

    save_final_result(
        result_path,
        standardized,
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
