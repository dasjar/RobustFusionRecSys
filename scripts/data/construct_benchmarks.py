import gzip
import json
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIG
# ============================================================

ROOT = Path("./data/raw")

DATASETS = {
    "Baby Products": {
        "reviews": ROOT / "Baby_Products" / "Baby_Products.jsonl.gz",
        "meta": ROOT / "Baby_Products" / "meta_Baby_Products.jsonl.gz",
    },
    "Sports and Outdoors": {
        "reviews": ROOT / "Sports_and_Outdoors" / "Sports_and_Outdoors.jsonl.gz",
        "meta": ROOT / "Sports_and_Outdoors" / "meta_Sports_and_Outdoors.jsonl.gz",
    },
    "Clothing, Shoes and Jewelry": {
        "reviews": (
            ROOT
            / "Clothing_Shoes_and_Jewelry"
            / "Clothing_Shoes_and_Jewelry.jsonl.gz"
        ),
        "meta": (
            ROOT
            / "Clothing_Shoes_and_Jewelry"
            / "meta_Clothing_Shoes_and_Jewelry.jsonl.gz"
        ),
    },
}

K_CORE = 5

TARGETS = {
    "Baby Products": {
        "max_users": 20_000,
        "max_items": 8_000,
    },
    "Sports and Outdoors": {
        "max_users": 35_000,
        "max_items": 18_000,
    },
    "Clothing, Shoes and Jewelry": {
        "max_users": 40_000,
        "max_items": 23_000,
    },
}

OUT_ROOT = Path(
    "./data/processed/final_benchmarks"
)
OUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def has_usable_text(meta):
    title = meta.get("title")
    features = meta.get("features")
    description = meta.get("description")

    title_ok = isinstance(title, str) and title.strip() != ""

    features_ok = (
        isinstance(features, list)
        and any(
            isinstance(x, str) and x.strip()
            for x in features
        )
    )

    description_ok = (
        isinstance(description, list)
        and any(
            isinstance(x, str) and x.strip()
            for x in description
        )
    )

    return title_ok or features_ok or description_ok


def has_usable_image(meta):
    images = meta.get("images")

    if not isinstance(images, list):
        return False

    for img in images:
        if not isinstance(img, dict):
            continue

        for key in ("hi_res", "large", "thumb"):
            url = img.get(key)

            if isinstance(url, str) and url.strip():
                return True

    return False


def load_metadata_eligibility(path):
    rows = []

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)

            item = x.get("parent_asin")

            if not item:
                continue

            rows.append(
                (
                    item,
                    has_usable_text(x),
                    has_usable_image(x),
                )
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "parent_asin",
            "text_ok",
            "image_ok",
        ],
    )

    df = (
        df.groupby(
            "parent_asin",
            as_index=False
        )
        .agg(
            text_ok=("text_ok", "max"),
            image_ok=("image_ok", "max"),
        )
    )

    df["multimodal_ok"] = (
        df["text_ok"] & df["image_ok"]
    )

    return df


def load_review_pairs(path):
    rows = []

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)

            user = x.get("user_id")
            item = x.get("parent_asin")
            timestamp = x.get("timestamp")

            if user is None or item is None:
                continue

            rows.append(
                (
                    user,
                    item,
                    timestamp,
                )
            )

    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "parent_asin",
            "timestamp",
        ],
    )


def iterative_k_core(df, k=5):
    df = df.copy()

    while True:
        n_before = len(df)

        # Keep users with at least k interactions
        user_counts = df["user_id"].value_counts()

        keep_users = user_counts[
            user_counts >= k
        ].index

        df = df[
            df["user_id"].isin(keep_users)
        ]

        # Keep items with at least k interactions
        item_counts = df["parent_asin"].value_counts()

        keep_items = item_counts[
            item_counts >= k
        ].index

        df = df[
            df["parent_asin"].isin(keep_items)
        ]

        if len(df) == n_before:
            break

    return df.reset_index(drop=True)


def build_controlled_subset(
    df,
    max_users,
    max_items,
    k=5,
):
    df = df.copy()

    # ========================================================
    # STEP 1: KEEP MOST INTERACTED ITEMS
    # ========================================================

    item_counts = (
        df.groupby("parent_asin")
        .size()
        .reset_index(name="count")
        .sort_values(
            ["count", "parent_asin"],
            ascending=[False, True],
        )
    )

    keep_items = set(
        item_counts
        .head(max_items)["parent_asin"]
    )

    df = df[
        df["parent_asin"].isin(keep_items)
    ].copy()

    # ========================================================
    # STEP 2: REMOVE USERS BELOW K AFTER ITEM FILTERING
    # ========================================================

    user_counts = df["user_id"].value_counts()

    keep_users = set(
        user_counts[
            user_counts >= k
        ].index
    )

    df = df[
        df["user_id"].isin(keep_users)
    ].copy()

    # ========================================================
    # STEP 3: KEEP MOST ACTIVE USERS
    # ========================================================

    user_counts = (
        df.groupby("user_id")
        .size()
        .reset_index(name="count")
        .sort_values(
            ["count", "user_id"],
            ascending=[False, True],
        )
    )

    keep_users = set(
        user_counts
        .head(max_users)["user_id"]
    )

    df = df[
        df["user_id"].isin(keep_users)
    ].copy()

    # ========================================================
    # STEP 4: FINAL ITERATIVE K-CORE
    # ========================================================

    df = iterative_k_core(
        df,
        k=k,
    )

    return df.reset_index(drop=True)


# ============================================================
# RUN ALL THREE DATASETS
# ============================================================

final_summary = []

for name, paths in DATASETS.items():

    print("\n" + "=" * 90)
    print(name)
    print("=" * 90)

    # --------------------------------------------------------
    # Load metadata eligibility
    # --------------------------------------------------------

    meta = load_metadata_eligibility(
        paths["meta"]
    )

    eligible_items = set(
        meta.loc[
            meta["multimodal_ok"],
            "parent_asin",
        ]
    )

    # --------------------------------------------------------
    # Load interactions
    # --------------------------------------------------------

    reviews = load_review_pairs(
        paths["reviews"]
    )

    # Keep latest record for repeated user-item pairs
    reviews = (
        reviews
        .sort_values("timestamp")
        .drop_duplicates(
            subset=[
                "user_id",
                "parent_asin",
            ],
            keep="last",
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Initial 5-core
    # --------------------------------------------------------

    reviews = iterative_k_core(
        reviews,
        k=K_CORE,
    )

    # --------------------------------------------------------
    # Keep multimodal eligible items
    # --------------------------------------------------------

    reviews = reviews[
        reviews["parent_asin"].isin(
            eligible_items
        )
    ].copy()

    # Re-apply 5-core
    reviews = iterative_k_core(
        reviews,
        k=K_CORE,
    )

    print("\nMultimodal pool:")
    print(
        f"Users:        "
        f"{reviews['user_id'].nunique():,}"
    )
    print(
        f"Items:        "
        f"{reviews['parent_asin'].nunique():,}"
    )
    print(
        f"Interactions: "
        f"{len(reviews):,}"
    )

    # --------------------------------------------------------
    # Controlled subset
    # --------------------------------------------------------

    target = TARGETS[name]

    subset = build_controlled_subset(
        reviews,
        max_users=target["max_users"],
        max_items=target["max_items"],
        k=K_CORE,
    )

    n_users = subset["user_id"].nunique()
    n_items = subset["parent_asin"].nunique()
    n_interactions = len(subset)

    density = (
        n_interactions
        / (n_users * n_items)
    )

    avg_user = (
        n_interactions / n_users
    )

    avg_item = (
        n_interactions / n_items
    )

    min_user_degree = (
        subset["user_id"]
        .value_counts()
        .min()
    )

    min_item_degree = (
        subset["parent_asin"]
        .value_counts()
        .min()
    )

    print("\nCONTROLLED FINAL SUBSET")
    print(
        f"Users:                  "
        f"{n_users:,}"
    )
    print(
        f"Items:                  "
        f"{n_items:,}"
    )
    print(
        f"Interactions:           "
        f"{n_interactions:,}"
    )
    print(
        f"Density:                "
        f"{density:.8f}"
    )
    print(
        f"Density (%):            "
        f"{100 * density:.6f}%"
    )
    print(
        f"Avg interactions/user:  "
        f"{avg_user:.2f}"
    )
    print(
        f"Avg interactions/item:  "
        f"{avg_item:.2f}"
    )
    print(
        f"Minimum user degree:    "
        f"{min_user_degree}"
    )
    print(
        f"Minimum item degree:    "
        f"{min_item_degree}"
    )

    # --------------------------------------------------------
    # Sanity checks
    # --------------------------------------------------------

    assert (
        min_user_degree >= K_CORE
    ), "User 5-core condition failed"

    assert (
        min_item_degree >= K_CORE
    ), "Item 5-core condition failed"

    # --------------------------------------------------------
    # SAVE AS GZIPPED CSV
    # No pyarrow required
    # --------------------------------------------------------

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace(",", "")
    )

    out_file = (
        OUT_ROOT
        / f"{safe_name}_interactions.csv.gz"
    )

    subset.to_csv(
        out_file,
        index=False,
        compression="gzip",
    )

    print(
        f"\nSaved interaction file:\n"
        f"{out_file}"
    )

    # --------------------------------------------------------
    # Also save simple ID lists
    # --------------------------------------------------------

    users_file = (
        OUT_ROOT
        / f"{safe_name}_users.csv"
    )

    items_file = (
        OUT_ROOT
        / f"{safe_name}_items.csv"
    )

    (
        subset[["user_id"]]
        .drop_duplicates()
        .sort_values("user_id")
        .to_csv(
            users_file,
            index=False,
        )
    )

    (
        subset[["parent_asin"]]
        .drop_duplicates()
        .sort_values("parent_asin")
        .to_csv(
            items_file,
            index=False,
        )
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    final_summary.append(
        {
            "Dataset": name,
            "Users": n_users,
            "Items": n_items,
            "Interactions": n_interactions,
            "Density": density,
            "Density (%)": 100 * density,
            "Avg/User": avg_user,
            "Avg/Item": avg_item,
            "Min User Degree": min_user_degree,
            "Min Item Degree": min_item_degree,
        }
    )

    # Free memory before next category
    del reviews
    del subset
    del meta
    del eligible_items


# ============================================================
# FINAL SUMMARY
# ============================================================

final_summary_df = pd.DataFrame(
    final_summary
)

print("\n" + "=" * 90)
print("FINAL CONTROLLED BENCHMARKS")
print("=" * 90)

display(final_summary_df)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_file = (
    OUT_ROOT
    / "benchmark_summary.csv"
)

final_summary_df.to_csv(
    summary_file,
    index=False,
)

print(
    f"\nSummary saved to:\n"
    f"{summary_file}"
)


# ============================================================
# LATEX READY ROWS
# ============================================================

print("\nLaTeX-ready rows:\n")

for _, r in final_summary_df.iterrows():

    print(
        f"{r['Dataset']} & "
        f"{int(r['Users']):,} & "
        f"{int(r['Items']):,} & "
        f"{int(r['Interactions']):,} & "
        f"{r['Density']:.6f} \\\\"
    )