from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from src.benchmark.result_schema import save_final_result
from src.data.graph_utils import build_normalized_bipartite_graph
from src.data.recommendation_dataset import load_recommendation_data
from src.models.lightgcn import LightGCN
from src.training.lightgcn_trainer import set_seed, train_lightgcn


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    ROOT / "configs/final_benchmark.json"
)

BATCH_SIZE = 2048
MAX_EPOCHS = 100
PATIENCE = 10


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
        ).strip()
    except Exception:
        return "unknown"


def main():
    args = parse_args()

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        benchmark = json.load(f)

    replicate_info = None

    for entry in benchmark["replicates"]:
        if int(entry["replicate"]) == args.replicate:
            replicate_info = entry
            break

    if replicate_info is None:
        raise ValueError(
            f"Unknown replicate {args.replicate}"
        )

    model_seed = int(
        replicate_info["model_seed"]
    )

    corruption_seed = int(
        replicate_info["corruption_seed"]
    )

    tuning_dir = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "lightgcn_tuning_official"
    )

    best_config_path = (
        tuning_dir / "best_config.json"
    )

    if not best_config_path.exists():
        raise FileNotFoundError(
            f"Missing tuning configuration: "
            f"{best_config_path}"
        )

    with open(
        best_config_path,
        "r",
        encoding="utf-8",
    ) as f:
        best_config = json.load(f)

    embedding_dim = int(
        best_config["embedding_dim"]
    )

    n_layers = int(
        best_config["layers"]
    )

    learning_rate = float(
        best_config["learning_rate"]
    )

    reg_weight = float(
        best_config["reg_weight"]
    )

    set_seed(model_seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError(
            "LightGCN benchmark requires CUDA."
        )

    data = load_recommendation_data(
        project_root=ROOT,
        dataset=args.dataset,
        save_mapping_files=False,
    )

    graph = build_normalized_bipartite_graph(
        n_users=data.n_users,
        n_items=data.n_items,
        user_idx=data.train_user_idx,
        item_idx=data.train_item_idx,
        device=device,
    )

    model = LightGCN(
        n_users=data.n_users,
        n_items=data.n_items,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
    ).to(device)

    run_dir = (
        ROOT
        / "outputs/results/recommendation"
        / args.dataset
        / "benchmark_validation"
        / "lightgcn"
        / f"replicate_{args.replicate:02d}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_config = {
        "benchmark":
            benchmark["benchmark_name"],

        "dataset":
            args.dataset,

        "method":
            "lightgcn",

        "replicate":
            args.replicate,

        "model_seed":
            model_seed,

        "corruption_seed":
            corruption_seed,

        "embedding_dim":
            embedding_dim,

        "n_layers":
            n_layers,

        "learning_rate":
            learning_rate,

        "reg_weight":
            reg_weight,

        "batch_size":
            BATCH_SIZE,

        "max_epochs":
            MAX_EPOCHS,

        "patience":
            PATIENCE,

        "selection_metric":
            "validation_ndcg@20",

        "evaluation_split":
            "validation",

        "test_evaluated":
            False,

        "sampling":
            "official_lightgcn_uniform_user",

        "reference_repository":
            "gusye1234/LightGCN-PyTorch",

        "reference_commit":
            "947ca2b3b1d2d3545b114145710cb06c4e57b3d2",
    }

    with open(
        run_dir / "run_config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            run_config,
            f,
            indent=2,
        )

    print("=" * 90)
    print("LIGHTGCN VALIDATION BENCHMARK")
    print("=" * 90)
    print(
        json.dumps(
            run_config,
            indent=2,
        )
    )

    start_time = time.time()

    results = train_lightgcn(
        model=model,
        normalized_graph=graph,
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
        evaluate_test=False,
    )

    elapsed = (
        time.time()
        - start_time
    )

    validation = results["validation"]

    git_commit = get_git_commit()

    slurm_job_id = os.environ.get(
        "SLURM_JOB_ID",
        "interactive",
    )

    standardized_result = {
        "benchmark":
            benchmark["benchmark_name"],

        "dataset":
            args.dataset,

        "method":
            "lightgcn",

        "replicate":
            args.replicate,

        "model_seed":
            model_seed,

        "corruption_seed":
            corruption_seed,

        # LightGCN is independent of image/text.
        "corruption_modality":
            "none",

        "corruption_pct":
            0,

        "split":
            "validation",

        "recall@10":
            float(
                validation["recall@10"]
            ),

        "ndcg@10":
            float(
                validation["ndcg@10"]
            ),

        "recall@20":
            float(
                validation["recall@20"]
            ),

        "ndcg@20":
            float(
                validation["ndcg@20"]
            ),

        "best_epoch":
            int(
                results["best_epoch"]
            ),

        "training_seconds":
            float(elapsed),

        "git_commit":
            git_commit,

        "slurm_job_id":
            str(slurm_job_id),

        "embedding_dim":
            embedding_dim,

        "n_layers":
            n_layers,

        "learning_rate":
            learning_rate,

        "reg_weight":
            reg_weight,

        "sampling":
            "official_lightgcn_uniform_user",
    }

    result_path = (
        ROOT
        / "outputs/final_results/runs"
        / args.dataset
        / "lightgcn"
        / f"replicate_{args.replicate:02d}.json"
    )

    save_final_result(
        result_path,
        standardized_result,
    )

    print()
    print("=" * 90)
    print("STANDARDIZED RESULT")
    print("=" * 90)

    print(
        json.dumps(
            standardized_result,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
