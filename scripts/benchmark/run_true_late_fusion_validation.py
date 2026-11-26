from __future__ import annotations

import argparse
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
from src.training.cavlf_graph_trainer import train_cavlf_graph
from src.training.lightgcn_trainer import set_seed


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    ROOT / "configs/final_benchmark.json"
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
        "--replicate",
        required=True,
        type=int,
    )

    return parser.parse_args()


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


def build_topk_graph(
    features: torch.Tensor,
    k: int,
) -> sp.coo_matrix:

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

    normalized = (
        d
        @ adjacency
        @ d
    )

    return normalized.tocoo()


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


def get_replicate(
    benchmark,
    replicate_id,
):
    for entry in benchmark[
        "replicates"
    ]:
        if int(
            entry["replicate"]
        ) == replicate_id:
            return entry

    raise ValueError(
        f"Unknown replicate: "
        f"{replicate_id}"
    )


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
        replicate[
            "model_seed"
        ]
    )

    corruption_seed = int(
        replicate[
            "corruption_seed"
        ]
    )

    # Independent but deterministic branch seeds.
    visual_seed = model_seed

    text_seed = (
        model_seed
        + 100000
    )

    best_config_path = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "lightgcn_tuning_official"
        / "best_config.json"
    )

    if not best_config_path.exists():
        raise FileNotFoundError(
            best_config_path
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

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError(
            "CUDA is required."
        )

    print("=" * 90)
    print("TRUE LATE FUSION VALIDATION")
    print("=" * 90)
    print("Dataset:", args.dataset)
    print("Replicate:", args.replicate)
    print("Model seed:", model_seed)
    print("Visual branch seed:", visual_seed)
    print("Text branch seed:", text_seed)
    print("Device:", device)

    data = load_recommendation_data(
        project_root=ROOT,
        dataset=args.dataset,
        save_mapping_files=False,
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

    image = data.image_embeddings.to(
        device=device,
        dtype=torch.float32,
    )

    text = data.text_embeddings.to(
        device=device,
        dtype=torch.float32,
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

    graph_build_seconds = (
        time.time()
        - graph_start
    )

    base_output = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "benchmark_validation"
        / "late_fusion"
        / f"replicate_{args.replicate:02d}"
    )

    # ========================================================
    # VISUAL RECOMMENDER
    # ========================================================

    set_seed(
        visual_seed
    )

    visual_model = CAVLFGraph(
        n_users=data.n_users,
        n_items=data.n_items,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        semantic_layers=
            SEMANTIC_LAYERS,
    ).to(device)

    visual_result = train_cavlf_graph(
        model=visual_model,
        user_item_graph=
            user_item_graph,
        item_graph=
            visual_graph,
        data=data,
        output_dir=
            base_output
            / "visual_branch",
        seed=
            visual_seed,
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
        evaluate_test=False,
    )

    # ========================================================
    # TEXT RECOMMENDER
    # ========================================================

    set_seed(
        text_seed
    )

    text_model = CAVLFGraph(
        n_users=data.n_users,
        n_items=data.n_items,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        semantic_layers=
            SEMANTIC_LAYERS,
    ).to(device)

    text_result = train_cavlf_graph(
        model=text_model,
        user_item_graph=
            user_item_graph,
        item_graph=
            text_graph,
        data=data,
        output_dir=
            base_output
            / "text_branch",
        seed=
            text_seed,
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
        evaluate_test=False,
    )

    # ========================================================
    # TRUE LATE SCORE FUSION
    # ========================================================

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

        # We want:
        #
        # 0.5 * (u_v dot i_v)
        # +
        # 0.5 * (u_t dot i_t)
        #
        # Concatenating each branch after scaling by
        # 1/sqrt(2) gives exactly that score while
        # allowing use of the existing full-ranking
        # evaluator.

        scale = (
            1.0
            / math.sqrt(2.0)
        )

        late_user_embeddings = (
            torch.cat(
                [
                    visual_users
                    * scale,

                    text_users
                    * scale,
                ],
                dim=1,
            )
        )

        late_item_embeddings = (
            torch.cat(
                [
                    visual_items
                    * scale,

                    text_items
                    * scale,
                ],
                dim=1,
            )
        )

        late_metrics = (
            evaluate_full_ranking(
                user_embeddings=
                    late_user_embeddings,

                item_embeddings=
                    late_item_embeddings,

                exclude_items_by_user=
                    data.train_items_by_user,

                eval_user_idx=
                    data.val_user_idx,

                eval_item_idx=
                    data.val_item_idx,

                ks=(10, 20),
            )
        )

    # Verify algebra numerically for a small sample.
    with torch.no_grad():

        n_check = min(
            100,
            data.n_users,
            data.n_items,
        )

        uv = visual_users[
            :n_check
        ]

        ut = text_users[
            :n_check
        ]

        iv = visual_items[
            :n_check
        ]

        it = text_items[
            :n_check
        ]

        explicit = (
            0.5
            * (
                uv * iv
            ).sum(dim=1)
            +
            0.5
            * (
                ut * it
            ).sum(dim=1)
        )

        concatenated = (
            late_user_embeddings[
                :n_check
            ]
            *
            late_item_embeddings[
                :n_check
            ]
        ).sum(dim=1)

        max_score_error = float(
            (
                explicit
                - concatenated
            )
            .abs()
            .max()
            .item()
        )

    if max_score_error > 1e-5:
        raise RuntimeError(
            "Late fusion score "
            "equivalence check failed: "
            f"{max_score_error}"
        )

    total_training_seconds = (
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

    standardized = {
        "benchmark":
            benchmark[
                "benchmark_name"
            ],

        "dataset":
            args.dataset,

        "method":
            "late_fusion",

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
                late_metrics[
                    "recall@10"
                ]
            ),

        "ndcg@10":
            float(
                late_metrics[
                    "ndcg@10"
                ]
            ),

        "recall@20":
            float(
                late_metrics[
                    "recall@20"
                ]
            ),

        "ndcg@20":
            float(
                late_metrics[
                    "ndcg@20"
                ]
            ),

        # Late fusion has two independently
        # selected branch checkpoints.
        "best_epoch":
            -1,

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

        "training_seconds":
            total_training_seconds,

        "graph_build_seconds":
            float(
                graph_build_seconds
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

        "fusion_rule":
            "equal_average_of_independently_trained_visual_and_text_scores",

        "test_evaluated":
            False,
    }

    result_path = (
        ROOT
        / "outputs/final_results/runs"
        / args.dataset
        / "late_fusion"
        / f"replicate_{args.replicate:02d}.json"
    )

    save_final_result(
        result_path,
        standardized,
    )

    with open(
        base_output
        / "late_fusion_result.json",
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
    print("TRUE LATE FUSION RESULT")
    print("=" * 90)
    print(
        json.dumps(
            standardized,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
