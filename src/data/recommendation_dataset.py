from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


@dataclass
class RecommendationData:
    dataset: str

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame

    user_to_idx: Dict[str, int]
    item_to_idx: Dict[str, int]

    idx_to_user: List[str]
    idx_to_item: List[str]

    train_user_idx: np.ndarray
    train_item_idx: np.ndarray

    val_user_idx: np.ndarray
    val_item_idx: np.ndarray

    test_user_idx: np.ndarray
    test_item_idx: np.ndarray

    image_embeddings: torch.Tensor
    text_embeddings: torch.Tensor
    consistency_scores: torch.Tensor

    train_items_by_user: Dict[int, set]

    @property
    def n_users(self) -> int:
        return len(self.idx_to_user)

    @property
    def n_items(self) -> int:
        return len(self.idx_to_item)

    @property
    def n_train_interactions(self) -> int:
        return len(self.train_df)


DATASET_NAMES = {
    "baby": "baby_products",
    "baby_products": "baby_products",

    "sports": "sports_and_outdoors",
    "sports_and_outdoors": "sports_and_outdoors",

    "clothing": "clothing_shoes_and_jewelry",
    "clothing_shoes_and_jewelry": "clothing_shoes_and_jewelry",
}


def normalize_dataset_name(dataset: str) -> str:
    dataset = dataset.strip().lower()

    if dataset not in DATASET_NAMES:
        raise ValueError(
            f"Unknown dataset '{dataset}'. "
            f"Expected one of: {sorted(DATASET_NAMES)}"
        )

    return DATASET_NAMES[dataset]


def _read_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "user_id",
        "parent_asin",
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{path} is missing required columns: {missing}"
        )

    df = df.copy()

    df["user_id"] = (
        df["user_id"]
        .astype(str)
    )

    df["parent_asin"] = (
        df["parent_asin"]
        .astype(str)
    )

    return df


def _build_mappings(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[
    Dict[str, int],
    Dict[str, int],
    List[str],
    List[str],
]:
    all_users = sorted(
        set(train_df["user_id"])
        | set(val_df["user_id"])
        | set(test_df["user_id"])
    )

    all_items = sorted(
        set(train_df["parent_asin"])
        | set(val_df["parent_asin"])
        | set(test_df["parent_asin"])
    )

    user_to_idx = {
        user_id: idx
        for idx, user_id in enumerate(all_users)
    }

    item_to_idx = {
        parent_asin: idx
        for idx, parent_asin in enumerate(all_items)
    }

    return (
        user_to_idx,
        item_to_idx,
        all_users,
        all_items,
    )


def _map_ids(
    df: pd.DataFrame,
    user_to_idx: Dict[str, int],
    item_to_idx: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    user_idx = (
        df["user_id"]
        .map(user_to_idx)
        .to_numpy(dtype=np.int64)
    )

    item_idx = (
        df["parent_asin"]
        .map(item_to_idx)
        .to_numpy(dtype=np.int64)
    )

    if np.isnan(user_idx).any():
        raise RuntimeError(
            "Unmapped user IDs found."
        )

    if np.isnan(item_idx).any():
        raise RuntimeError(
            "Unmapped item IDs found."
        )

    return user_idx, item_idx


def _load_clip_features(
    clip_final_dir: Path,
    item_to_idx: Dict[str, int],
    n_items: int,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    item_ids_file = (
        clip_final_dir
        / "item_ids.csv"
    )

    image_file = (
        clip_final_dir
        / "image_embeddings_l2_normalized.pt"
    )

    text_file = (
        clip_final_dir
        / "text_embeddings_l2_normalized.pt"
    )

    consistency_file = (
        clip_final_dir
        / "calibrated_consistency_scores.csv.gz"
    )

    for path in [
        item_ids_file,
        image_file,
        text_file,
        consistency_file,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    clip_item_df = pd.read_csv(
        item_ids_file
    )

    clip_item_df["parent_asin"] = (
        clip_item_df["parent_asin"]
        .astype(str)
    )

    image_embeddings = torch.load(
        image_file,
        map_location="cpu",
    ).float()

    text_embeddings = torch.load(
        text_file,
        map_location="cpu",
    ).float()

    consistency_df = pd.read_csv(
        consistency_file
    )

    consistency_df["parent_asin"] = (
        consistency_df["parent_asin"]
        .astype(str)
    )

    consistency_lookup = dict(
        zip(
            consistency_df["parent_asin"],
            consistency_df["consistency_score"],
        )
    )

    if image_embeddings.shape != text_embeddings.shape:
        raise RuntimeError(
            "Image and text embedding shapes differ."
        )

    if len(clip_item_df) != image_embeddings.shape[0]:
        raise RuntimeError(
            "CLIP item IDs do not match embedding rows."
        )

    embedding_dim = image_embeddings.shape[1]

    aligned_image = torch.empty(
        (n_items, embedding_dim),
        dtype=torch.float32,
    )

    aligned_text = torch.empty(
        (n_items, embedding_dim),
        dtype=torch.float32,
    )

    aligned_consistency = torch.empty(
        n_items,
        dtype=torch.float32,
    )

    filled = torch.zeros(
        n_items,
        dtype=torch.bool,
    )

    for source_idx, parent_asin in enumerate(
        clip_item_df["parent_asin"]
    ):
        if parent_asin not in item_to_idx:
            continue

        target_idx = item_to_idx[
            parent_asin
        ]

        aligned_image[
            target_idx
        ] = image_embeddings[
            source_idx
        ]

        aligned_text[
            target_idx
        ] = text_embeddings[
            source_idx
        ]

        if parent_asin not in consistency_lookup:
            raise RuntimeError(
                f"Missing consistency score "
                f"for item {parent_asin}."
            )

        aligned_consistency[
            target_idx
        ] = float(
            consistency_lookup[
                parent_asin
            ]
        )

        filled[
            target_idx
        ] = True

    if not filled.all():
        missing_indices = (
            torch.where(~filled)[0]
            .tolist()
        )

        raise RuntimeError(
            f"{len(missing_indices)} items "
            f"do not have aligned CLIP features."
        )

    return (
        aligned_image,
        aligned_text,
        aligned_consistency,
    )


def _build_train_user_history(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
) -> Dict[int, set]:
    history: Dict[int, set] = {}

    for u, i in zip(
        user_idx,
        item_idx,
    ):
        u = int(u)
        i = int(i)

        if u not in history:
            history[u] = set()

        history[u].add(i)

    return history


def save_mappings(
    output_dir: Path,
    idx_to_user: List[str],
    idx_to_item: List[str],
) -> None:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    user_mapping_df = pd.DataFrame(
        {
            "user_idx": np.arange(
                len(idx_to_user)
            ),
            "user_id": idx_to_user,
        }
    )

    item_mapping_df = pd.DataFrame(
        {
            "item_idx": np.arange(
                len(idx_to_item)
            ),
            "parent_asin": idx_to_item,
        }
    )

    user_mapping_df.to_csv(
        output_dir
        / "user_mapping.csv",
        index=False,
    )

    item_mapping_df.to_csv(
        output_dir
        / "item_mapping.csv",
        index=False,
    )


def load_recommendation_data(
    project_root: str | Path,
    dataset: str,
    save_mapping_files: bool = True,
) -> RecommendationData:
    project_root = Path(
        project_root
    )

    dataset = normalize_dataset_name(
        dataset
    )

    benchmark_root = (
        project_root
        / "data"
        / "processed"
        / "final_benchmarks"
    )

    split_dir = (
        benchmark_root
        / "splits"
        / dataset
    )

    clip_final_dir = (
        benchmark_root
        / "clip_features"
        / "openai_clip_vit_b32"
        / dataset
        / "final"
    )

    train_df = _read_split(
        split_dir
        / "train.csv.gz"
    )

    val_df = _read_split(
        split_dir
        / "validation.csv.gz"
    )

    test_df = _read_split(
        split_dir
        / "test.csv.gz"
    )

    (
        user_to_idx,
        item_to_idx,
        idx_to_user,
        idx_to_item,
    ) = _build_mappings(
        train_df,
        val_df,
        test_df,
    )

    (
        train_user_idx,
        train_item_idx,
    ) = _map_ids(
        train_df,
        user_to_idx,
        item_to_idx,
    )

    (
        val_user_idx,
        val_item_idx,
    ) = _map_ids(
        val_df,
        user_to_idx,
        item_to_idx,
    )

    (
        test_user_idx,
        test_item_idx,
    ) = _map_ids(
        test_df,
        user_to_idx,
        item_to_idx,
    )

    (
        image_embeddings,
        text_embeddings,
        consistency_scores,
    ) = _load_clip_features(
        clip_final_dir=clip_final_dir,
        item_to_idx=item_to_idx,
        n_items=len(idx_to_item),
    )

    train_items_by_user = (
        _build_train_user_history(
            train_user_idx,
            train_item_idx,
        )
    )

    if save_mapping_files:
        mapping_dir = (
            benchmark_root
            / "recommendation_mappings"
            / dataset
        )

        save_mappings(
            mapping_dir,
            idx_to_user,
            idx_to_item,
        )

    return RecommendationData(
        dataset=dataset,

        train_df=train_df,
        val_df=val_df,
        test_df=test_df,

        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,

        idx_to_user=idx_to_user,
        idx_to_item=idx_to_item,

        train_user_idx=train_user_idx,
        train_item_idx=train_item_idx,

        val_user_idx=val_user_idx,
        val_item_idx=val_item_idx,

        test_user_idx=test_user_idx,
        test_item_idx=test_item_idx,

        image_embeddings=image_embeddings,
        text_embeddings=text_embeddings,
        consistency_scores=consistency_scores,

        train_items_by_user=train_items_by_user,
    )
