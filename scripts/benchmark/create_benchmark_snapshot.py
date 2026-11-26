from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.data.recommendation_dataset import load_recommendation_data


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/final_benchmark.json"
OUT = ROOT / "outputs/final_results/benchmark_snapshot.json"


def sha256(path: Path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def git_dirty():
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
        ).strip()

        return bool(status)

    except Exception:
        return None


def main():

    with open(CONFIG, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    datasets = {}

    for dataset in cfg["datasets"]:

        data = load_recommendation_data(
            project_root=ROOT,
            dataset=dataset,
            save_mapping_files=False,
        )

        datasets[dataset] = {
            "n_users": int(data.n_users),
            "n_items": int(data.n_items),
            "n_train": int(len(data.train_df)),
            "n_val": int(len(data.val_user_idx)),
            "n_test": int(len(data.test_user_idx)),
            "image_shape": list(data.image_embeddings.shape),
            "text_shape": list(data.text_embeddings.shape),
        }

    manifest_root = (
        ROOT
        / "data/processed/final_benchmarks/"
        "corruption_manifests"
    )

    manifest_hashes = {}

    for path in sorted(manifest_root.rglob("*.json")):
        manifest_hashes[
            str(path.relative_to(ROOT))
        ] = sha256(path)

    snapshot = {
        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "benchmark_config":
            str(CONFIG.relative_to(ROOT)),

        "benchmark_config_sha256":
            sha256(CONFIG),

        "git_commit":
            git_commit(),

        "git_dirty":
            git_dirty(),

        "python":
            platform.python_version(),

        "torch":
            torch.__version__,

        "cuda":
            torch.version.cuda,

        "numpy":
            np.__version__,

        "datasets":
            datasets,

        "n_corruption_manifests":
            len(manifest_hashes),

        "corruption_manifest_sha256":
            manifest_hashes,
    }

    OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUT,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            snapshot,
            f,
            indent=2,
        )

    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
