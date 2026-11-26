from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULT_ROOT = (
    ROOT
    / "outputs/final_results/runs"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/final_results"
)


def main():

    files = sorted(
        RESULT_ROOT.rglob(
            "*.json"
        )
    )

    if not files:
        print(
            "No final run JSON files found."
        )
        return

    rows = []

    for path in files:

        with open(
            path,
            "r",
            encoding="utf-8",
        ) as f:
            row = json.load(f)

        row[
            "source_file"
        ] = str(
            path.relative_to(ROOT)
        )

        rows.append(row)

    df = pd.DataFrame(
        rows
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path = (
        OUTPUT_DIR
        / "all_results.csv"
    )

    df.to_csv(
        raw_path,
        index=False,
    )

    metric_columns = [
        "recall@10",
        "ndcg@10",
        "recall@20",
        "ndcg@20",
    ]

    group_columns = [
        "dataset",
        "method",
        "corruption_modality",
        "corruption_pct",
        "split",
    ]

    summary = (
        df.groupby(
            group_columns,
            dropna=False,
        )[
            metric_columns
        ]
        .agg(
            [
                "mean",
                "std",
                "count",
            ]
        )
        .reset_index()
    )

    summary.columns = [
        "_".join(
            [
                str(x)
                for x in col
                if str(x) != ""
            ]
        )
        if isinstance(
            col,
            tuple,
        )
        else col
        for col in summary.columns
    ]

    summary_path = (
        OUTPUT_DIR
        / "summary_mean_std.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        "Saved:",
        raw_path,
    )

    print(
        "Saved:",
        summary_path,
    )

    print()
    print(
        "Number of run records:",
        len(df),
    )


if __name__ == "__main__":
    main()
