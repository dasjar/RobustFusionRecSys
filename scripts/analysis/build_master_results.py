from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs/final_results"
CONTROLLED = FINAL / "runs"
OUT = FINAL / "master_analysis"

OUT.mkdir(parents=True, exist_ok=True)

METRICS = [
    "recall@10",
    "ndcg@10",
    "recall@20",
    "ndcg@20",
]

DATASET_KEYS = [
    "baby_products",
    "sports_and_outdoors",
    "clothing_shoes_and_jewelry",
]

DATASET_NAMES = {
    "baby_products": "Baby Products",
    "sports_and_outdoors": "Sports and Outdoors",
    "clothing_shoes_and_jewelry": "Clothing, Shoes and Jewelry",
}

METHOD_NAMES = {
    "lightgcn": "LightGCN",
    "early_fusion": "Early Fusion",
    "separate_fusion": "Intermediate Fusion",
    "intermediate_fusion": "Intermediate Fusion",
    "late_fusion": "Late Fusion",
    "vbpr": "VBPR",
    "mmgcn": "MMGCN",
    "lattice": "LATTICE",
}

METHOD_ORDER = [
    "LightGCN",
    "Early Fusion",
    "Intermediate Fusion",
    "Late Fusion",
    "VBPR",
    "MMGCN",
    "LATTICE",
]


def canonical_dataset(x):
    if x is None:
        return None

    x = str(x).strip()
    return DATASET_NAMES.get(x, x)


def canonical_method(x):
    if x is None:
        return None

    key = (
        str(x)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    return METHOD_NAMES.get(
        key,
        str(x).strip(),
    )


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def metric_value(obj, metric):
    if metric in obj:
        return obj[metric]

    if (
        "validation" in obj
        and metric in obj["validation"]
    ):
        return obj["validation"][metric]

    return np.nan


def normalize_row(obj, source_file):

    dataset_key = obj.get("dataset")
    method_raw = obj.get(
        "method",
        obj.get("model"),
    )

    modality = obj.get(
        "corruption_modality",
        "none",
    )

    if modality is None:
        modality = "none"

    modality = str(modality).lower()

    pct = obj.get(
        "corruption_pct",
        obj.get("noise_pct", 0),
    )

    try:
        pct = int(pct)
    except Exception:
        pct = 0

    if pct == 0:
        modality = "none"

    condition = (
        "clean"
        if pct == 0
        else "corrupted"
    )

    row = {
        "dataset_key":
            dataset_key,

        "dataset":
            canonical_dataset(dataset_key),

        "method_key":
            method_raw,

        "method":
            canonical_method(method_raw),

        "replicate":
            obj.get("replicate"),

        "model_seed":
            obj.get(
                "model_seed",
                obj.get("seed"),
            ),

        "corruption_seed":
            obj.get("corruption_seed"),

        "effective_corruption_seed":
            obj.get(
                "effective_corruption_seed"
            ),

        "condition":
            condition,

        "corruption_modality":
            modality,

        "corruption_pct":
            pct,

        "split":
            obj.get(
                "split",
                "validation",
            ),

        "best_epoch":
            obj.get("best_epoch"),

        "training_seconds":
            obj.get(
                "training_seconds",
                obj.get("elapsed_seconds"),
            ),

        "source_file":
            str(source_file.relative_to(ROOT)),
    }

    for metric in METRICS:
        row[metric] = metric_value(
            obj,
            metric,
        )

    return row


rows = []


# ================================================================
# 1. CONTROLLED FUSION RUNS
#
# outputs/final_results/runs/
#
# Includes:
# LightGCN
# Early Fusion
# Intermediate Fusion ("separate_fusion")
# Late Fusion
# ================================================================

controlled_files = sorted(
    CONTROLLED.rglob("replicate_*.json")
)

for path in controlled_files:

    obj = load_json(path)

    method = canonical_method(
        obj.get("method")
    )

    if method not in {
        "LightGCN",
        "Early Fusion",
        "Intermediate Fusion",
        "Late Fusion",
    }:
        continue

    rows.append(
        normalize_row(
            obj,
            path,
        )
    )


# ================================================================
# 2. PUBLISHED BASELINES
#
# VBPR
# MMGCN
# LATTICE
#
# Each was saved as benchmark_result.json.
# ================================================================

published_files = sorted(
    FINAL.rglob("benchmark_result.json")
)

for path in published_files:

    if OUT in path.parents:
        continue

    obj = load_json(path)

    method = canonical_method(
        obj.get(
            "method",
            obj.get("model"),
        )
    )

    if method not in {
        "VBPR",
        "MMGCN",
        "LATTICE",
    }:
        continue

    rows.append(
        normalize_row(
            obj,
            path,
        )
    )


# ================================================================
# 3. MASTER RUN-LEVEL DATASET
# ================================================================

run_df = pd.DataFrame(rows)

if run_df.empty:
    raise RuntimeError(
        "No run-level results were found."
    )


# Basic duplicate protection.
duplicate_cols = [
    "dataset",
    "method",
    "replicate",
    "condition",
    "corruption_modality",
    "corruption_pct",
]

dupes = run_df.duplicated(
    duplicate_cols,
    keep=False,
)

if dupes.any():

    print("\nWARNING: DUPLICATE RUN IDENTITIES FOUND")

    print(
        run_df.loc[
            dupes,
            duplicate_cols + ["source_file"],
        ]
        .sort_values(duplicate_cols)
        .to_string(index=False)
    )

    raise RuntimeError(
        "Duplicate run identities detected."
    )


run_df["method"] = pd.Categorical(
    run_df["method"],
    categories=METHOD_ORDER,
    ordered=True,
)

run_df = (
    run_df
    .sort_values(
        [
            "dataset",
            "method",
            "condition",
            "corruption_modality",
            "corruption_pct",
            "replicate",
        ]
    )
    .reset_index(drop=True)
)

run_df["method"] = (
    run_df["method"].astype(str)
)

run_df.to_csv(
    OUT / "master_run_level_results.csv",
    index=False,
)


# ================================================================
# 4. CLEAN SUMMARY
# ================================================================

clean = run_df[
    run_df["condition"] == "clean"
].copy()

clean_summary_rows = []

for (
    dataset,
    method,
), g in clean.groupby(
    [
        "dataset",
        "method",
    ],
    sort=False,
):

    row = {
        "dataset": dataset,
        "method": method,
        "n_runs": len(g),
    }

    for metric in METRICS:

        vals = pd.to_numeric(
            g[metric],
            errors="coerce",
        ).dropna()

        row[f"{metric}_mean"] = vals.mean()

        row[f"{metric}_std"] = (
            vals.std(ddof=1)
            if len(vals) > 1
            else np.nan
        )

    clean_summary_rows.append(row)


clean_summary = pd.DataFrame(
    clean_summary_rows
)

clean_summary.to_csv(
    OUT / "master_clean_summary.csv",
    index=False,
)


# ================================================================
# 5. PAIRED CLEAN VS CORRUPTED RESULTS
#
# Exact pairing:
# dataset + method + replicate
# ================================================================

clean_for_merge = clean[
    [
        "dataset",
        "method",
        "replicate",
        "model_seed",
        *METRICS,
    ]
].copy()

clean_for_merge = clean_for_merge.rename(
    columns={
        metric: f"clean_{metric}"
        for metric in METRICS
    }
)

noisy = run_df[
    run_df["condition"] == "corrupted"
].copy()

paired = noisy.merge(
    clean_for_merge,
    on=[
        "dataset",
        "method",
        "replicate",
    ],
    how="left",
    validate="many_to_one",
    suffixes=("", "_clean"),
)

missing_clean = paired[
    paired["clean_ndcg@20"].isna()
]

if len(missing_clean):

    print(
        "\nERROR: noisy runs missing paired clean run:"
    )

    print(
        missing_clean[
            [
                "dataset",
                "method",
                "replicate",
                "corruption_modality",
                "corruption_pct",
            ]
        ].to_string(index=False)
    )

    raise RuntimeError(
        "Some corruption runs have no paired clean run."
    )


for metric in METRICS:

    paired[
        f"corrupted_{metric}"
    ] = paired[metric]

    paired[
        f"{metric}_retention"
    ] = (
        paired[f"corrupted_{metric}"]
        /
        paired[f"clean_{metric}"]
    )

    paired[
        f"{metric}_relative_drop"
    ] = (
        1.0
        -
        paired[f"{metric}_retention"]
    )

    paired[
        f"{metric}_drop_pct"
    ] = (
        100.0
        *
        paired[f"{metric}_relative_drop"]
    )


paired_cols = [
    "dataset",
    "method",
    "replicate",
    "model_seed",
    "corruption_modality",
    "corruption_pct",
]

for metric in METRICS:
    paired_cols.extend([
        f"clean_{metric}",
        f"corrupted_{metric}",
        f"{metric}_retention",
        f"{metric}_relative_drop",
        f"{metric}_drop_pct",
    ])


paired_out = paired[
    paired_cols
].copy()

paired_out = paired_out.sort_values(
    [
        "dataset",
        "method",
        "corruption_modality",
        "corruption_pct",
        "replicate",
    ]
)

paired_out.to_csv(
    OUT / "master_paired_noise_vs_clean.csv",
    index=False,
)


# ================================================================
# 6. NOISE-LEVEL SUMMARY
# ================================================================

noise_summary_rows = []

for (
    dataset,
    method,
    modality,
    pct,
), g in paired_out.groupby(
    [
        "dataset",
        "method",
        "corruption_modality",
        "corruption_pct",
    ],
    sort=False,
):

    row = {
        "dataset": dataset,
        "method": method,
        "corruption_modality": modality,
        "corruption_pct": int(pct),
        "n_runs": len(g),
    }

    for metric in METRICS:

        corrupt_vals = pd.to_numeric(
            g[f"corrupted_{metric}"],
            errors="coerce",
        ).dropna()

        retention_vals = pd.to_numeric(
            g[f"{metric}_retention"],
            errors="coerce",
        ).dropna()

        drop_vals = pd.to_numeric(
            g[f"{metric}_drop_pct"],
            errors="coerce",
        ).dropna()

        row[
            f"{metric}_mean"
        ] = corrupt_vals.mean()

        row[
            f"{metric}_std"
        ] = corrupt_vals.std(ddof=1)

        row[
            f"{metric}_retention_mean"
        ] = retention_vals.mean()

        row[
            f"{metric}_retention_std"
        ] = retention_vals.std(ddof=1)

        row[
            f"{metric}_drop_pct_mean"
        ] = drop_vals.mean()

        row[
            f"{metric}_drop_pct_std"
        ] = drop_vals.std(ddof=1)

    noise_summary_rows.append(row)


noise_summary = pd.DataFrame(
    noise_summary_rows
)

noise_summary.to_csv(
    OUT / "master_noise_summary.csv",
    index=False,
)


# ================================================================
# 7. APR PER REPLICATE
#
# APR = mean performance retention across
# 5%, 10%, 15%, 20% corruption.
# ================================================================

retention_cols = [
    f"{metric}_retention"
    for metric in METRICS
]

apr_rep = (
    paired_out
    .groupby(
        [
            "dataset",
            "method",
            "corruption_modality",
            "replicate",
        ],
        sort=False,
    )[retention_cols]
    .mean()
    .reset_index()
)

apr_rep = apr_rep.rename(
    columns={
        f"{metric}_retention":
            f"{metric}_APR"
        for metric in METRICS
    }
)

apr_rep.to_csv(
    OUT / "master_apr_by_replicate.csv",
    index=False,
)


# ================================================================
# 8. APR SUMMARY
# ================================================================

apr_summary_rows = []

for (
    dataset,
    method,
    modality,
), g in apr_rep.groupby(
    [
        "dataset",
        "method",
        "corruption_modality",
    ],
    sort=False,
):

    row = {
        "dataset": dataset,
        "method": method,
        "corruption_modality": modality,
        "n_replicates": len(g),
    }

    for metric in METRICS:

        col = f"{metric}_APR"

        vals = pd.to_numeric(
            g[col],
            errors="coerce",
        ).dropna()

        row[
            f"{metric}_APR_mean"
        ] = vals.mean()

        row[
            f"{metric}_APR_std"
        ] = (
            vals.std(ddof=1)
            if len(vals) > 1
            else np.nan
        )

    apr_summary_rows.append(row)


apr_summary = pd.DataFrame(
    apr_summary_rows
)

apr_summary.to_csv(
    OUT / "master_apr_summary.csv",
    index=False,
)


# ================================================================
# 9. COMPACT THESIS NDCG@20 OVERVIEW
# ================================================================

overview_rows = []

for _, crow in clean_summary.iterrows():

    dataset = crow["dataset"]
    method = crow["method"]

    row = {
        "dataset": dataset,
        "method": method,

        "clean_ndcg@20_mean":
            crow["ndcg@20_mean"],

        "clean_ndcg@20_std":
            crow["ndcg@20_std"],
    }

    for modality in [
        "image",
        "text",
    ]:

        match = apr_summary[
            (apr_summary["dataset"] == dataset)
            &
            (apr_summary["method"] == method)
            &
            (
                apr_summary["corruption_modality"]
                == modality
            )
        ]

        if len(match) == 1:

            r = match.iloc[0]

            row[
                f"{modality}_ndcg@20_APR_mean"
            ] = r[
                "ndcg@20_APR_mean"
            ]

            row[
                f"{modality}_ndcg@20_APR_std"
            ] = r[
                "ndcg@20_APR_std"
            ]

        else:

            row[
                f"{modality}_ndcg@20_APR_mean"
            ] = np.nan

            row[
                f"{modality}_ndcg@20_APR_std"
            ] = np.nan

    overview_rows.append(row)


overview = pd.DataFrame(
    overview_rows
)

overview.to_csv(
    OUT / "thesis_ndcg20_overview.csv",
    index=False,
)


# ================================================================
# 10. DATA INTEGRITY CHECKS
# ================================================================

expected_clean = {
    method: 15
    for method in METHOD_ORDER
}

expected_corrupt = {
    "Early Fusion": 120,
    "Intermediate Fusion": 120,
    "Late Fusion": 120,
    "VBPR": 60,
    "MMGCN": 120,
    "LATTICE": 120,
}

print()
print("=" * 100)
print("MASTER RESULTS BUILD COMPLETE")
print("=" * 100)

print(
    f"\nControlled JSON files scanned: "
    f"{len(controlled_files)}"
)

print(
    f"Published benchmark files scanned: "
    f"{len(published_files)}"
)

print(
    f"\nTOTAL RUN-LEVEL ROWS: "
    f"{len(run_df)}"
)

print(
    f"CLEAN ROWS: "
    f"{len(clean)}"
)

print(
    f"CORRUPTED ROWS: "
    f"{len(noisy)}"
)

print(
    f"PAIRED CORRUPTION ROWS: "
    f"{len(paired_out)}"
)

print()


# ---------------- Clean integrity ----------------

print("=" * 100)
print("CLEAN RUN COUNTS")
print("=" * 100)

clean_counts = (
    clean.groupby("method")
    .size()
)

for method in METHOD_ORDER:

    count = int(
        clean_counts.get(
            method,
            0,
        )
    )

    expected = expected_clean[method]

    status = (
        "OK"
        if count == expected
        else "CHECK"
    )

    print(
        f"{method:22s} "
        f"{count:3d} / {expected:3d} "
        f"{status}"
    )


# ---------------- Noise integrity ----------------

print()
print("=" * 100)
print("CORRUPTION RUN COUNTS")
print("=" * 100)

noise_counts = (
    noisy.groupby("method")
    .size()
)

for method, expected in expected_corrupt.items():

    count = int(
        noise_counts.get(
            method,
            0,
        )
    )

    status = (
        "OK"
        if count == expected
        else "CHECK"
    )

    print(
        f"{method:22s} "
        f"{count:3d} / {expected:3d} "
        f"{status}"
    )


# ---------------- Dataset/method clean table ----------------

print()
print("=" * 100)
print("CLEAN NDCG@20: MEAN ± SD")
print("=" * 100)

for dataset in DATASET_NAMES.values():

    print()
    print(dataset)

    g = clean_summary[
        clean_summary["dataset"]
        == dataset
    ]

    for method in METHOD_ORDER:

        x = g[
            g["method"] == method
        ]

        if len(x) != 1:
            print(
                f"  {method:22s}: MISSING"
            )
            continue

        r = x.iloc[0]

        print(
            f"  {method:22s}: "
            f"{r['ndcg@20_mean']:.6f} "
            f"± "
            f"{r['ndcg@20_std']:.6f}"
        )


# ---------------- APR table ----------------

print()
print("=" * 100)
print("NDCG@20 APR")
print("=" * 100)

for _, r in apr_summary.iterrows():

    print(
        f"{r['dataset']:30s} "
        f"{r['method']:22s} "
        f"{r['corruption_modality']:5s} "
        f"{r['ndcg@20_APR_mean']:.6f} "
        f"± "
        f"{r['ndcg@20_APR_std']:.6f}"
    )


# ---------------- File inventory ----------------

print()
print("=" * 100)
print("MASTER FILES")
print("=" * 100)

for path in sorted(
    OUT.glob("*.csv")
):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        n_rows = (
            sum(1 for _ in f)
            - 1
        )

    print(
        f"{path.name:45s} "
        f"{n_rows:5d} rows"
    )


# ---------------- Expected totals ----------------

expected_total = 765
expected_clean_total = 105
expected_noisy_total = 660
expected_paired = 660
expected_apr_rep = 165
expected_apr_summary = 33
expected_noise_summary = 132

checks = [
    (
        "Total run-level rows",
        len(run_df),
        expected_total,
    ),
    (
        "Clean rows",
        len(clean),
        expected_clean_total,
    ),
    (
        "Corrupted rows",
        len(noisy),
        expected_noisy_total,
    ),
    (
        "Paired rows",
        len(paired_out),
        expected_paired,
    ),
    (
        "APR replicate rows",
        len(apr_rep),
        expected_apr_rep,
    ),
    (
        "APR summary rows",
        len(apr_summary),
        expected_apr_summary,
    ),
    (
        "Noise summary rows",
        len(noise_summary),
        expected_noise_summary,
    ),
]

print()
print("=" * 100)
print("FINAL INTEGRITY CHECK")
print("=" * 100)

all_ok = True

for name, actual, expected in checks:

    ok = (
        actual == expected
    )

    all_ok &= ok

    print(
        f"{name:25s}: "
        f"{actual:4d} / {expected:4d} "
        f"{'OK' if ok else 'CHECK'}"
    )

print()

if not all_ok:

    raise RuntimeError(
        "Master analysis integrity check failed."
    )

print(
    "ALL MASTER ANALYSIS INTEGRITY CHECKS PASSED."
)

print()
print(
    "Saved under:"
)
print(OUT)
