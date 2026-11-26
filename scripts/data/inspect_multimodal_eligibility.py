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


# ============================================================
# HELPERS
# ============================================================

def has_usable_text(meta):
    """
    Usable text if at least one of title, features, description
    contains non-empty content.
    """
    title = meta.get("title")
    features = meta.get("features")
    description = meta.get("description")

    title_ok = isinstance(title, str) and title.strip() != ""

    features_ok = (
        isinstance(features, list)
        and any(isinstance(x, str) and x.strip() for x in features)
    )

    description_ok = (
        isinstance(description, list)
        and any(isinstance(x, str) and x.strip() for x in description)
    )

    return title_ok or features_ok or description_ok


def has_usable_image(meta):
    """
    Usable image if metadata contains at least one non-empty image URL
    from hi_res, large, or thumb.
    """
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
    """
    Returns one row per parent_asin with text/image eligibility.
    """
    rows = []

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)

            item = x.get("parent_asin")
            if not item:
                continue

            text_ok = has_usable_text(x)
            image_ok = has_usable_image(x)

            rows.append((item, text_ok, image_ok))

    df = pd.DataFrame(
        rows,
        columns=["parent_asin", "text_ok", "image_ok"]
    )

    # Metadata can theoretically contain repeated parent_asin records.
    # Collapse conservatively: item is eligible if any record has the modality.
    df = (
        df.groupby("parent_asin", as_index=False)
          .agg(
              text_ok=("text_ok", "max"),
              image_ok=("image_ok", "max")
          )
    )

    df["multimodal_ok"] = df["text_ok"] & df["image_ok"]

    return df


def load_review_pairs(path):
    """
    Load only the fields needed for user-item interactions.
    """
    rows = []

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)

            user = x.get("user_id")
            item = x.get("parent_asin")
            ts = x.get("timestamp")

            if user is None or item is None:
                continue

            rows.append((user, item, ts))

    return pd.DataFrame(
        rows,
        columns=["user_id", "parent_asin", "timestamp"]
    )


def iterative_k_core(df, k=5):
    df = df.copy()

    while True:
        n_before = len(df)

        user_counts = df["user_id"].value_counts()
        keep_users = user_counts[user_counts >= k].index
        df = df[df["user_id"].isin(keep_users)]

        item_counts = df["parent_asin"].value_counts()
        keep_items = item_counts[item_counts >= k].index
        df = df[df["parent_asin"].isin(keep_items)]

        if len(df) == n_before:
            break

    return df.reset_index(drop=True)


# ============================================================
# RUN
# ============================================================

summary = []

for name, paths in DATASETS.items():

    print("\n" + "=" * 90)
    print(name)
    print("=" * 90)

    # --------------------------------------------------------
    # Metadata eligibility
    # --------------------------------------------------------
    meta = load_metadata_eligibility(paths["meta"])

    n_meta = len(meta)
    n_text = int(meta["text_ok"].sum())
    n_image = int(meta["image_ok"].sum())
    n_both = int(meta["multimodal_ok"].sum())

    print("\nMETADATA")
    print(f"Unique metadata items:     {n_meta:,}")
    print(f"Items with usable text:    {n_text:,}  ({100*n_text/n_meta:.2f}%)")
    print(f"Items with usable image:   {n_image:,}  ({100*n_image/n_meta:.2f}%)")
    print(f"Items with BOTH:           {n_both:,}  ({100*n_both/n_meta:.2f}%)")

    # --------------------------------------------------------
    # Review interactions
    # --------------------------------------------------------
    reviews = load_review_pairs(paths["reviews"])

    reviews = (
        reviews.sort_values("timestamp")
               .drop_duplicates(
                   subset=["user_id", "parent_asin"],
                   keep="last"
               )
               .reset_index(drop=True)
    )

    # Initial 5-core
    core = iterative_k_core(reviews, k=K_CORE)

    core_users = core["user_id"].nunique()
    core_items = core["parent_asin"].nunique()
    core_interactions = len(core)

    print("\nINITIAL 5-CORE")
    print(f"Users:        {core_users:,}")
    print(f"Items:        {core_items:,}")
    print(f"Interactions: {core_interactions:,}")

    # --------------------------------------------------------
    # Restrict 5-core items to multimodal eligible items
    # --------------------------------------------------------
    eligible_items = set(
        meta.loc[meta["multimodal_ok"], "parent_asin"]
    )

    core_mm = core[
        core["parent_asin"].isin(eligible_items)
    ].copy()

    before_recore = len(core_mm)

    print("\nAFTER REQUIRING TEXT + IMAGE")
    print(f"Interactions before re-core: {before_recore:,}")
    print(f"Users before re-core:        {core_mm['user_id'].nunique():,}")
    print(f"Items before re-core:        {core_mm['parent_asin'].nunique():,}")

    # Re-apply 5-core because removing non-multimodal items
    # may cause users or items to fall below 5 interactions.
    final_mm = iterative_k_core(core_mm, k=K_CORE)

    n_users = final_mm["user_id"].nunique()
    n_items = final_mm["parent_asin"].nunique()
    n_interactions = len(final_mm)

    density = (
        n_interactions / (n_users * n_items)
        if n_users > 0 and n_items > 0
        else 0
    )

    print("\nFINAL MULTIMODAL 5-CORE")
    print(f"Users:        {n_users:,}")
    print(f"Items:        {n_items:,}")
    print(f"Interactions: {n_interactions:,}")
    print(f"Density:      {density:.8f}")
    print(f"Density (%):  {100*density:.6f}%")

    summary.append({
        "Dataset": name,
        "Metadata Items": n_meta,
        "Text Eligible": n_text,
        "Image Eligible": n_image,
        "Both Eligible": n_both,
        "Final Users": n_users,
        "Final Items": n_items,
        "Final Interactions": n_interactions,
        "Density": density,
    })


summary_df = pd.DataFrame(summary)

print("\n\n" + "=" * 90)
print("SUMMARY")
print("=" * 90)

display(summary_df)

print("\nLaTeX-ready multimodal 5-core values:")
for _, r in summary_df.iterrows():
    print(
        f"{r['Dataset']} & "
        f"{int(r['Final Users']):,} & "
        f"{int(r['Final Items']):,} & "
        f"{int(r['Final Interactions']):,} & "
        f"{r['Density']:.6f} \\\\"
    )