import gzip
import json
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIG
# ============================================================

ROOT = Path("./data/raw")

DATASETS = {
    "Baby Products": ROOT / "Baby_Products" / "Baby_Products.jsonl.gz",
    "Sports and Outdoors": ROOT / "Sports_and_Outdoors" / "Sports_and_Outdoors.jsonl.gz",
    "Clothing, Shoes and Jewelry": (
        ROOT
        / "Clothing_Shoes_and_Jewelry"
        / "Clothing_Shoes_and_Jewelry.jsonl.gz"
    ),
}

K_CORE = 5


# ============================================================
# FUNCTIONS
# ============================================================

def load_interactions(path):
    """
    Read only the fields needed for dataset statistics.
    Keeping only user_id, parent_asin, and timestamp avoids loading
    unnecessary review text and other large fields into memory.
    """
    rows = []

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)

            user = x.get("user_id")
            item = x.get("parent_asin")
            timestamp = x.get("timestamp")

            if user is None or item is None:
                continue

            rows.append((user, item, timestamp))

    return pd.DataFrame(
        rows,
        columns=["user_id", "parent_asin", "timestamp"]
    )


def iterative_k_core(df, k=5):
    """
    Repeatedly remove users and items with fewer than k interactions
    until all remaining users and items satisfy the k-core condition.
    """
    df = df.copy()

    while True:
        n_before = len(df)

        user_counts = df["user_id"].value_counts()
        valid_users = user_counts[user_counts >= k].index
        df = df[df["user_id"].isin(valid_users)]

        item_counts = df["parent_asin"].value_counts()
        valid_items = item_counts[item_counts >= k].index
        df = df[df["parent_asin"].isin(valid_items)]

        if len(df) == n_before:
            break

    return df


def compute_stats(name, path):
    print("=" * 80)
    print(name)
    print(path)
    print("=" * 80)

    df = load_interactions(path)

    print(f"Raw records: {len(df):,}")
    print(f"Raw users:   {df['user_id'].nunique():,}")
    print(f"Raw items:   {df['parent_asin'].nunique():,}")

    # --------------------------------------------------------
    # Deduplicate repeated user-item interactions
    # Keep latest timestamp for each user-item pair
    # --------------------------------------------------------
    df = (
        df.sort_values("timestamp")
          .drop_duplicates(
              subset=["user_id", "parent_asin"],
              keep="last"
          )
          .reset_index(drop=True)
    )

    print(f"After user-item deduplication: {len(df):,}")

    # --------------------------------------------------------
    # Iterative 5-core
    # --------------------------------------------------------
    df = iterative_k_core(df, k=K_CORE)

    n_users = df["user_id"].nunique()
    n_items = df["parent_asin"].nunique()
    n_interactions = len(df)

    density = (
        n_interactions / (n_users * n_items)
        if n_users > 0 and n_items > 0
        else 0
    )

    print(f"\nFinal {K_CORE}-core statistics")
    print(f"Users:        {n_users:,}")
    print(f"Items:        {n_items:,}")
    print(f"Interactions: {n_interactions:,}")
    print(f"Density:      {density:.8f}")
    print(f"Density (%):  {100 * density:.6f}%")

    return {
        "Dataset": name,
        "Users": n_users,
        "Items": n_items,
        "Interactions": n_interactions,
        "Density": density,
        "Density (%)": 100 * density,
    }


# ============================================================
# RUN ALL THREE DATASETS
# ============================================================

results = []

for name, path in DATASETS.items():
    results.append(compute_stats(name, path))

stats = pd.DataFrame(results)

print("\n\nFINAL TABLE")
display(stats)

print("\nLaTeX-ready values:")
for _, r in stats.iterrows():
    print(
        f"{r['Dataset']} & "
        f"{int(r['Users']):,} & "
        f"{int(r['Items']):,} & "
        f"{int(r['Interactions']):,} & "
        f"{r['Density']:.6f} \\\\"
    )