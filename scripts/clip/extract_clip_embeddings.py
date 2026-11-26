
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPProcessor,
)


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--task-file",
    required=True,
)

parser.add_argument(
    "--task-id",
    type=int,
    required=True,
)

parser.add_argument(
    "--image-manifest",
    required=True,
)

parser.add_argument(
    "--output-root",
    required=True,
)

parser.add_argument(
    "--model-name",
    default="openai/clip-vit-base-patch32",
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=64,
)

args = parser.parse_args()


# ============================================================
# DEVICE
# ============================================================

if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA GPU is required for CLIP extraction."
    )

device = torch.device(
    "cuda"
)

print("=" * 90)
print("CLIP FEATURE EXTRACTION")
print("=" * 90)

print(
    f"CUDA device: "
    f"{torch.cuda.get_device_name(0)}"
)

print(
    f"Model: "
    f"{args.model_name}"
)

print(
    f"Batch size: "
    f"{args.batch_size}"
)


# ============================================================
# LOAD TASK CONFIG
# ============================================================

task_df = pd.read_csv(
    args.task_file
)

task_row = task_df.loc[
    task_df["task_id"]
    == args.task_id
]

if len(task_row) != 1:

    raise RuntimeError(
        f"Could not uniquely resolve task "
        f"{args.task_id}."
    )

task_row = task_row.iloc[0]

dataset = str(
    task_row["dataset"]
)

part_idx = int(
    task_row["part_idx"]
)

n_parts = int(
    task_row["n_parts"]
)

clip_input_file = Path(
    task_row["clip_input_file"]
)

output_root = Path(
    args.output_root
)

part_dir = (
    output_root
    / dataset
    / "parts"
)

part_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD CLIP INPUTS
# ============================================================

clip_df = pd.read_csv(
    clip_input_file
)

required_columns = {
    "parent_asin",
    "product_text",
}

missing_columns = (
    required_columns
    - set(clip_df.columns)
)

if missing_columns:

    raise RuntimeError(
        f"Missing required CLIP input columns: "
        f"{missing_columns}"
    )


# ============================================================
# LOAD VERIFIED IMAGE MANIFEST
# ============================================================

image_df = pd.read_csv(
    args.image_manifest
)

image_df = image_df[
    image_df["dataset"]
    == dataset
].copy()

required_image_columns = {
    "parent_asin",
    "image_path",
    "filesystem_status",
}

missing_columns = (
    required_image_columns
    - set(image_df.columns)
)

if missing_columns:

    raise RuntimeError(
        f"Image manifest missing columns: "
        f"{missing_columns}"
    )

bad_images = image_df[
    image_df["filesystem_status"]
    != "valid"
]

if len(bad_images) > 0:

    raise RuntimeError(
        f"{len(bad_images)} invalid images "
        f"found for {dataset}."
    )


# ============================================================
# JOIN TEXT AND IMAGE RECORDS
# ============================================================

df = clip_df[
    [
        "parent_asin",
        "product_text",
    ]
].merge(
    image_df[
        [
            "parent_asin",
            "image_path",
        ]
    ],
    on="parent_asin",
    how="inner",
    validate="one_to_one",
)


if len(df) != len(clip_df):

    raise RuntimeError(
        f"CLIP/image join mismatch for {dataset}. "
        f"CLIP rows={len(clip_df)}, "
        f"joined rows={len(df)}."
    )


# ============================================================
# DETERMINISTIC ITEM ORDER
# ============================================================

df = (
    df
    .sort_values(
        "parent_asin"
    )
    .reset_index(
        drop=True
    )
)

n_total = len(
    df
)

start = (
    n_total
    * part_idx
    // n_parts
)

end = (
    n_total
    * (part_idx + 1)
    // n_parts
)

part_df = (
    df.iloc[
        start:end
    ]
    .copy()
    .reset_index(
        drop=True
    )
)

print(
    f"\nDataset: {dataset}"
)

print(
    f"Part: "
    f"{part_idx + 1}/{n_parts}"
)

print(
    f"Full dataset items: "
    f"{n_total:,}"
)

print(
    f"Part rows: "
    f"{start:,} to {end - 1:,}"
)

print(
    f"Items in this part: "
    f"{len(part_df):,}"
)


# ============================================================
# LOAD CLIP
# ============================================================

print(
    "\nLoading CLIP model..."
)

model = CLIPModel.from_pretrained(
    args.model_name
)

processor = CLIPProcessor.from_pretrained(
    args.model_name
)

model = model.to(
    device
)

model.eval()

print(
    "CLIP model loaded."
)


# ============================================================
# EXTRACTION
# ============================================================

all_image_embeddings = []
all_text_embeddings = []

n_items = len(
    part_df
)


for batch_start in range(
    0,
    n_items,
    args.batch_size,
):

    batch_end = min(
        batch_start
        + args.batch_size,
        n_items
    )

    batch_df = part_df.iloc[
        batch_start:batch_end
    ]

    images = []

    for image_path in batch_df[
        "image_path"
    ]:

        with Image.open(
            image_path
        ) as img:

            images.append(
                img.convert(
                    "RGB"
                ).copy()
            )

    texts = (
        batch_df[
            "product_text"
        ]
        .fillna("")
        .astype(str)
        .tolist()
    )


    # --------------------------------------------------------
    # PROCESS INPUTS
    # --------------------------------------------------------

    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )

    inputs = {
        key: value.to(
            device
        )
        for key, value
        in inputs.items()
    }


    # --------------------------------------------------------
    # CLIP FORWARD PASS
    # --------------------------------------------------------

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):

            outputs = model(
                **inputs
            )

            image_embeddings = (
                outputs.image_embeds
            )

            text_embeddings = (
                outputs.text_embeds
            )


    # --------------------------------------------------------
    # EXPLICIT L2 NORMALIZATION
    # --------------------------------------------------------

    image_embeddings = F.normalize(
        image_embeddings.float(),
        p=2,
        dim=-1,
    )

    text_embeddings = F.normalize(
        text_embeddings.float(),
        p=2,
        dim=-1,
    )


    all_image_embeddings.append(
        image_embeddings.cpu()
    )

    all_text_embeddings.append(
        text_embeddings.cpu()
    )


    print(
        f"Processed "
        f"{batch_end:,}/"
        f"{n_items:,}"
    )


# ============================================================
# CONCATENATE
# ============================================================

image_tensor = torch.cat(
    all_image_embeddings,
    dim=0
)

text_tensor = torch.cat(
    all_text_embeddings,
    dim=0
)


if image_tensor.shape[0] != n_items:

    raise RuntimeError(
        "Image embedding row count mismatch."
    )

if text_tensor.shape[0] != n_items:

    raise RuntimeError(
        "Text embedding row count mismatch."
    )

if image_tensor.shape != text_tensor.shape:

    raise RuntimeError(
        "Image and text embedding "
        "shapes do not match."
    )


# ============================================================
# SAVE PARTIAL EMBEDDINGS
# ============================================================

part_tag = (
    f"part_{part_idx:03d}_of_{n_parts:03d}"
)

image_output = (
    part_dir
    / (
        f"{part_tag}_"
        f"image_embeddings_"
        f"l2_normalized.pt"
    )
)

text_output = (
    part_dir
    / (
        f"{part_tag}_"
        f"text_embeddings_"
        f"l2_normalized.pt"
    )
)

item_output = (
    part_dir
    / (
        f"{part_tag}_"
        f"item_ids.csv"
    )
)

metadata_output = (
    part_dir
    / (
        f"{part_tag}_"
        f"metadata.json"
    )
)


torch.save(
    image_tensor,
    image_output
)

torch.save(
    text_tensor,
    text_output
)

part_df[
    [
        "parent_asin",
    ]
].to_csv(
    item_output,
    index=False
)


metadata = {
    "dataset": dataset,
    "model_name": args.model_name,
    "part_index": part_idx,
    "number_of_parts": n_parts,
    "start_index": start,
    "end_index_exclusive": end,
    "number_of_items": n_items,
    "embedding_shape": list(
        image_tensor.shape
    ),
    "embedding_dimension": int(
        image_tensor.shape[1]
    ),
    "batch_size": args.batch_size,
    "max_text_tokens": 77,
    "text_source": (
        "product title followed by "
        "product features"
    ),
    "image_embeddings_l2_normalized": True,
    "text_embeddings_l2_normalized": True,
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


# ============================================================
# SANITY CHECK NORMS
# ============================================================

image_norms = (
    image_tensor
    .norm(
        dim=1
    )
)

text_norms = (
    text_tensor
    .norm(
        dim=1
    )
)

print("\n" + "=" * 90)
print("PART EXTRACTION COMPLETE")
print("=" * 90)

print(
    f"Image tensor shape: "
    f"{tuple(image_tensor.shape)}"
)

print(
    f"Text tensor shape:  "
    f"{tuple(text_tensor.shape)}"
)

print(
    f"Image norm mean: "
    f"{image_norms.mean().item():.8f}"
)

print(
    f"Text norm mean:  "
    f"{text_norms.mean().item():.8f}"
)

print(
    f"\nSaved image embeddings:\n"
    f"{image_output}"
)

print(
    f"\nSaved text embeddings:\n"
    f"{text_output}"
)

print(
    f"\nSaved item IDs:\n"
    f"{item_output}"
)

print(
    f"\nSaved metadata:\n"
    f"{metadata_output}"
)
