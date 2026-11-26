from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np


def recall_at_k(
    ranked_items: Iterable[int],
    relevant_items: set,
    k: int,
) -> float:
    ranked_items = list(
        ranked_items
    )[:k]

    if len(relevant_items) == 0:
        return 0.0

    hits = len(
        set(ranked_items)
        & relevant_items
    )

    return (
        hits
        / len(relevant_items)
    )


def ndcg_at_k(
    ranked_items: Iterable[int],
    relevant_items: set,
    k: int,
) -> float:
    ranked_items = list(
        ranked_items
    )[:k]

    if len(relevant_items) == 0:
        return 0.0

    dcg = 0.0

    for rank, item in enumerate(
        ranked_items,
        start=1,
    ):
        if item in relevant_items:
            dcg += (
                1.0
                / np.log2(
                    rank + 1
                )
            )

    ideal_hits = min(
        len(relevant_items),
        k,
    )

    idcg = sum(
        1.0
        / np.log2(
            rank + 1
        )
        for rank in range(
            1,
            ideal_hits + 1,
        )
    )

    if idcg == 0:
        return 0.0

    return (
        dcg
        / idcg
    )


def aggregate_metrics(
    ranked_items_by_user: Dict[int, List[int]],
    relevant_items_by_user: Dict[int, set],
    ks=(10, 20),
) -> Dict[str, float]:
    results = {}

    users = sorted(
        set(
            ranked_items_by_user
        )
        & set(
            relevant_items_by_user
        )
    )

    if not users:
        raise RuntimeError(
            "No users available for evaluation."
        )

    for k in ks:
        recalls = []
        ndcgs = []

        for user_idx in users:
            ranked = (
                ranked_items_by_user[
                    user_idx
                ]
            )

            relevant = (
                relevant_items_by_user[
                    user_idx
                ]
            )

            recalls.append(
                recall_at_k(
                    ranked,
                    relevant,
                    k,
                )
            )

            ndcgs.append(
                ndcg_at_k(
                    ranked,
                    relevant,
                    k,
                )
            )

        results[
            f"recall@{k}"
        ] = float(
            np.mean(
                recalls
            )
        )

        results[
            f"ndcg@{k}"
        ] = float(
            np.mean(
                ndcgs
            )
        )

    results[
        "n_eval_users"
    ] = len(users)

    return results
