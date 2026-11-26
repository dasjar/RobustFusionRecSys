from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "outputs/final_results/all_results.csv"
)

OUTPUT = (
    ROOT
    / "outputs/final_results/robustness"
)

METHODS = [
    "early_fusion",
    "separate_fusion",
    "late_fusion",
]

METRICS = [
    "recall@10",
    "ndcg@10",
    "recall@20",
    "ndcg@20",
]


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(INPUT)

    controlled = df[
        df["method"].isin(METHODS)
    ].copy()

    clean = controlled[
        controlled["corruption_pct"] == 0
    ].copy()

    noisy = controlled[
        controlled["corruption_pct"] > 0
    ].copy()

    # --------------------------------------------------------
    # Attach each noisy run to the clean run from the same
    # dataset, method, and replicate.
    # --------------------------------------------------------

    clean_columns = [
        "dataset",
        "method",
        "replicate",
        *METRICS,
    ]

    clean_ref = clean[
        clean_columns
    ].copy()

    clean_ref = clean_ref.rename(
        columns={
            metric:
                f"clean_{metric}"
            for metric in METRICS
        }
    )

    paired = noisy.merge(
        clean_ref,
        on=[
            "dataset",
            "method",
            "replicate",
        ],
        how="left",
        validate="many_to_one",
    )

    if paired[
        [
            f"clean_{metric}"
            for metric in METRICS
        ]
    ].isna().any().any():
        raise RuntimeError(
            "Some noisy runs could not be "
            "matched to their clean reference."
        )

    # --------------------------------------------------------
    # Retention and degradation
    # --------------------------------------------------------

    for metric in METRICS:

        clean_col = (
            f"clean_{metric}"
        )

        paired[
            f"{metric}_retention"
        ] = (
            paired[metric]
            / paired[clean_col]
        )

        paired[
            f"{metric}_drop_pct"
        ] = (
            100.0
            * (
                paired[clean_col]
                - paired[metric]
            )
            / paired[clean_col]
        )

    paired.to_csv(
        OUTPUT
        / "paired_noise_vs_clean.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Raw performance summary
    # --------------------------------------------------------

    group_cols = [
        "dataset",
        "method",
        "corruption_modality",
        "corruption_pct",
    ]

    summary_columns = []

    for metric in METRICS:
        summary_columns.extend(
            [
                metric,
                f"{metric}_retention",
                f"{metric}_drop_pct",
            ]
        )

    summary = (
        paired
        .groupby(
            group_cols
        )[
            summary_columns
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
                for x in column
                if str(x) != ""
            ]
        )
        if isinstance(
            column,
            tuple,
        )
        else column
        for column in summary.columns
    ]

    summary.to_csv(
        OUTPUT
        / "robustness_by_noise_level.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Average Performance Retention across 5/10/15/20%.
    #
    # Calculate within replicate first, then summarize
    # across replicates. This preserves paired structure.
    # --------------------------------------------------------

    retention_cols = [
        f"{metric}_retention"
        for metric in METRICS
    ]

    replicate_apr = (
        paired
        .groupby(
            [
                "dataset",
                "method",
                "corruption_modality",
                "replicate",
            ]
        )[
            retention_cols
        ]
        .mean()
        .reset_index()
    )

    replicate_apr = (
        replicate_apr.rename(
            columns={
                col:
                    col.replace(
                        "_retention",
                        "_APR",
                    )
                for col in retention_cols
            }
        )
    )

    replicate_apr.to_csv(
        OUTPUT
        / "average_performance_retention_by_replicate.csv",
        index=False,
    )

    apr_cols = [
        f"{metric}_APR"
        for metric in METRICS
    ]

    apr_summary = (
        replicate_apr
        .groupby(
            [
                "dataset",
                "method",
                "corruption_modality",
            ]
        )[
            apr_cols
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

    apr_summary.columns = [
        "_".join(
            [
                str(x)
                for x in column
                if str(x) != ""
            ]
        )
        if isinstance(
            column,
            tuple,
        )
        else column
        for column in apr_summary.columns
    ]

    apr_summary.to_csv(
        OUTPUT
        / "average_performance_retention_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Compact NDCG@20 robustness table for quick inspection
    # --------------------------------------------------------

    compact = summary[
        [
            "dataset",
            "method",
            "corruption_modality",
            "corruption_pct",
            "ndcg@20_mean",
            "ndcg@20_std",
            "ndcg@20_retention_mean",
            "ndcg@20_drop_pct_mean",
        ]
    ].copy()

    compact.to_csv(
        OUTPUT
        / "ndcg20_robustness_compact.csv",
        index=False,
    )

    print()
    print("=" * 100)
    print("NDCG@20 ROBUSTNESS")
    print("=" * 100)

    print(
        compact
        .sort_values(
            [
                "dataset",
                "corruption_modality",
                "corruption_pct",
                "ndcg@20_mean",
            ],
            ascending=[
                True,
                True,
                True,
                False,
            ],
        )
        .to_string(
            index=False
        )
    )

    print()
    print("=" * 100)
    print("AVERAGE PERFORMANCE RETENTION — NDCG@20")
    print("=" * 100)

    print(
        apr_summary[
            [
                "dataset",
                "method",
                "corruption_modality",
                "ndcg@20_APR_mean",
                "ndcg@20_APR_std",
            ]
        ]
        .sort_values(
            [
                "dataset",
                "corruption_modality",
                "ndcg@20_APR_mean",
            ],
            ascending=[
                True,
                True,
                False,
            ],
        )
        .to_string(
            index=False
        )
    )

    print()
    print("Saved robustness files to:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
