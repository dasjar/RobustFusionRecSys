from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json


REQUIRED_FIELDS = [
    "benchmark",
    "dataset",
    "method",
    "replicate",
    "model_seed",
    "corruption_seed",
    "corruption_modality",
    "corruption_pct",
    "split",
    "recall@10",
    "ndcg@10",
    "recall@20",
    "ndcg@20",
    "best_epoch",
    "training_seconds",
    "git_commit",
    "slurm_job_id",
]


def save_final_result(
    output_path: Path,
    result: dict,
):
    missing = [
        field
        for field in REQUIRED_FIELDS
        if field not in result
    ]

    if missing:
        raise ValueError(
            "Missing required result fields: "
            + ", ".join(missing)
        )

    result = dict(result)

    result[
        "recorded_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )
