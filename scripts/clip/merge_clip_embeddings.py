
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F


parser = argparse.ArgumentParser()

parser.add_argument(
    "--output-root",
    required=True,
)

parser.add_argument(
    "--task-file",
    required=True,
)

parser.add_argument(
    "--model-name",
    default="openai/clip-vit-base-patch32",
)

args = parser.parse_args()


output_root = Path(
    args.output_root
)

task_df = pd.read_csv(
    args.task_file
)


datasets = (
    task_df[
        "dataset"
    ]
    .drop_duplicates()
    .tolist()
)


print("=" * 90)
print("MERGING CLIP EMBEDDINGS")
print("=" * 90)


for dataset in datasets:

    dataset_tasks = (
        task_df[
            task_df["dataset"]
            == dataset
        ]
        .sort_values(
            "part_idx"
        )
    )

    part_dir = (
        output_root
        / dataset
        / "parts"
    )

    final_dir = (
        output_root
        / dataset
        / "final"
    )

    final_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    image_parts = []
    text_parts = []
    item_parts = []


    for _, task in dataset_tasks.iterrows():

        part_idx = int(
            task["part_idx"]
        )

        n_parts = int(
            task["n_parts"]
        )

        part_tag = (
            f"part_{part_idx:03d}_"
            f"of_{n_parts:03d}"
        )


        image_file = (
            part_dir
            / (
                f"{part_tag}_"
                f"image_embeddings_"
                f"l2_normalized.pt"
            )
        )

        text_file = (
            part_dir
            / (
                f"{part_tag}_"
                f"text_embeddings_"
                f"l2_normalized.pt"
            )
        )

        item_file = (
            part_dir
            / (
                f"{part_tag}_"
                f"item_ids.csv"
            )
        )


        if not image_file.exists():
            raise FileNotFoundError(
                image_file
            )

        if not text_file.exists():
            raise FileNotFoundError(
                text_file
            )

        if not item_file.exists():
            raise FileNotFoundError(
                item_file
            )


        image_parts.append(
            torch.load(
                image_file,
                map_location="cpu"
            )
        )

        text_parts.append(
            torch.load(
                text_file,
                map_location="cpu"
            )
        )

        item_parts.append(
            pd.read_csv(
                item_file
            )
        )


    image_embeddings = torch.cat(
        image_parts,
        dim=0
    )

    text_embeddings = torch.cat(
        text_parts,
        dim=0
    )

    item_ids = pd.concat(
        item_parts,
        ignore_index=True
    )


    if image_embeddings.shape != text_embeddings.shape:

        raise RuntimeError(
            f"{dataset}: image/text "
            f"embedding shape mismatch."
        )

    if len(item_ids) != image_embeddings.shape[0]:

        raise RuntimeError(
            f"{dataset}: item ID and "
            f"embedding count mismatch."
        )

    if item_ids[
        "parent_asin"
    ].duplicated().any():

        raise RuntimeError(
            f"{dataset}: duplicate "
            f"item IDs detected."
        )


    # --------------------------------------------------------
    # FINAL NORMALIZATION CHECK
    # --------------------------------------------------------

    image_embeddings = F.normalize(
        image_embeddings.float(),
        p=2,
        dim=1,
    )

    text_embeddings = F.normalize(
        text_embeddings.float(),
        p=2,
        dim=1,
    )


    # --------------------------------------------------------
    # IMAGE-TEXT COSINE SIMILARITY
    # --------------------------------------------------------

    cosine_similarity = (
        image_embeddings
        * text_embeddings
    ).sum(
        dim=1
    )


    similarity_df = pd.DataFrame(
        {
            "parent_asin": (
                item_ids[
                    "parent_asin"
                ]
                .astype(str)
                .values
            ),
            "clip_image_text_cosine": (
                cosine_similarity
                .numpy()
            ),
        }
    )


    # --------------------------------------------------------
    # OUTPUT FILENAMES
    # --------------------------------------------------------

    image_output = (
        final_dir
        / "image_embeddings_l2_normalized.pt"
    )

    text_output = (
        final_dir
        / "text_embeddings_l2_normalized.pt"
    )

    item_output = (
        final_dir
        / "item_ids.csv"
    )

    similarity_output = (
        final_dir
        / "image_text_cosine_similarity.csv.gz"
    )

    metadata_output = (
        final_dir
        / "extraction_metadata.json"
    )


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    torch.save(
        image_embeddings,
        image_output
    )

    torch.save(
        text_embeddings,
        text_output
    )

    item_ids.to_csv(
        item_output,
        index=False
    )

    similarity_df.to_csv(
        similarity_output,
        index=False,
        compression="gzip"
    )


    metadata = {
        "dataset": dataset,
        "model_name": args.model_name,
        "number_of_items": int(
            image_embeddings.shape[0]
        ),
        "embedding_dimension": int(
            image_embeddings.shape[1]
        ),
        "image_embedding_file": (
            image_output.name
        ),
        "text_embedding_file": (
            text_output.name
        ),
        "item_id_file": (
            item_output.name
        ),
        "cosine_similarity_file": (
            similarity_output.name
        ),
        "embeddings_l2_normalized": True,
        "cosine_min": float(
            cosine_similarity.min()
        ),
        "cosine_max": float(
            cosine_similarity.max()
        ),
        "cosine_mean": float(
            cosine_similarity.mean()
        ),
        "cosine_std": float(
            cosine_similarity.std()
        ),
    }

    with open(
        metadata_output,
        "w"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2
        )


    print(
        f"\n{dataset}"
    )

    print(
        f"  Items: "
        f"{len(item_ids):,}"
    )

    print(
        f"  Embedding shape: "
        f"{tuple(image_embeddings.shape)}"
    )

    print(
        f"  Cosine mean: "
        f"{cosine_similarity.mean().item():.6f}"
    )

    print(
        f"  Cosine std:  "
        f"{cosine_similarity.std().item():.6f}"
    )

    print(
        f"  Final folder:\n"
        f"  {final_dir}"
    )


print("\n" + "=" * 90)
print("ALL DATASETS MERGED SUCCESSFULLY")
print("=" * 90)
