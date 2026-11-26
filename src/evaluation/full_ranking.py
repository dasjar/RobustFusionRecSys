from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Optional

import numpy as np
import torch


def build_items_by_user(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
) -> Dict[int, set]:
    items_by_user = defaultdict(set)

    for u, i in zip(
        user_idx,
        item_idx,
    ):
        items_by_user[int(u)].add(
            int(i)
        )

    return dict(
        items_by_user
    )


def merge_user_histories(
    *histories: Dict[int, set],
) -> Dict[int, set]:
    merged = defaultdict(set)

    for history in histories:
        for user, items in history.items():
            merged[int(user)].update(
                int(item)
                for item in items
            )

    return dict(
        merged
    )


@torch.no_grad()
def evaluate_full_ranking(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    exclude_items_by_user: Dict[int, set],
    eval_user_idx: np.ndarray,
    eval_item_idx: np.ndarray,
    ks: Iterable[int] = (10, 20),
    user_batch_size: int = 512,
) -> Dict[str, float]:
    """
    Full-catalog ranking evaluation.

    Parameters
    ----------
    user_embeddings
        Final user representations.

    item_embeddings
        Final item representations.

    exclude_items_by_user
        Items that must be removed from each user's candidate set.

        For validation:
            training interactions only.

        For test:
            training + validation interactions.

    eval_user_idx
        Users to evaluate.

    eval_item_idx
        Relevant target items.

    ks
        Ranking cutoffs.
    """

    device = user_embeddings.device

    ks = sorted(
        set(
            int(k)
            for k in ks
        )
    )

    max_k = max(
        ks
    )

    relevant_items = build_items_by_user(
        eval_user_idx,
        eval_item_idx,
    )

    eval_users = np.array(
        sorted(
            relevant_items.keys()
        ),
        dtype=np.int64,
    )

    metric_values = {}

    for k in ks:
        metric_values[
            f"recall@{k}"
        ] = []

        metric_values[
            f"ndcg@{k}"
        ] = []

    item_embeddings_t = (
        item_embeddings.T
    )

    for start in range(
        0,
        len(eval_users),
        user_batch_size,
    ):
        batch_users_np = eval_users[
            start:
            start + user_batch_size
        ]

        batch_users = torch.tensor(
            batch_users_np,
            dtype=torch.long,
            device=device,
        )

        scores = (
            user_embeddings[
                batch_users
            ]
            @ item_embeddings_t
        )

        for local_row, user in enumerate(
            batch_users_np
        ):
            excluded_items = (
                exclude_items_by_user.get(
                    int(user),
                    set(),
                )
            )

            if excluded_items:
                excluded_tensor = torch.tensor(
                    list(
                        excluded_items
                    ),
                    dtype=torch.long,
                    device=device,
                )

                scores[
                    local_row,
                    excluded_tensor,
                ] = -torch.inf

        top_items = torch.topk(
            scores,
            k=max_k,
            dim=1,
        ).indices.cpu().numpy()

        for local_row, user in enumerate(
            batch_users_np
        ):
            targets = relevant_items[
                int(user)
            ]

            ranking = top_items[
                local_row
            ]

            for k in ks:
                topk = ranking[
                    :k
                ]

                hits = np.array(
                    [
                        1.0
                        if int(item) in targets
                        else 0.0
                        for item in topk
                    ],
                    dtype=np.float64,
                )

                recall = (
                    hits.sum()
                    / len(targets)
                )

                discounts = (
                    1.0
                    / np.log2(
                        np.arange(
                            2,
                            k + 2,
                        )
                    )
                )

                dcg = float(
                    (
                        hits
                        * discounts
                    ).sum()
                )

                ideal_hits = min(
                    len(targets),
                    k,
                )

                idcg = float(
                    discounts[
                        :ideal_hits
                    ].sum()
                )

                ndcg = (
                    dcg / idcg
                    if idcg > 0
                    else 0.0
                )

                metric_values[
                    f"recall@{k}"
                ].append(
                    recall
                )

                metric_values[
                    f"ndcg@{k}"
                ].append(
                    ndcg
                )

    results = {
        metric: float(
            np.mean(
                values
            )
        )
        for metric, values
        in metric_values.items()
    }

    results[
        "n_eval_users"
    ] = int(
        len(eval_users)
    )

    return results
