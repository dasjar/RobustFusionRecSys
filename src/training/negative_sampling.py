from __future__ import annotations

from typing import Dict

import numpy as np


class LightGCNOfficialSampler:
    """
    Sampling procedure matching the official LightGCN PyTorch implementation.

    For each training triple:

        1. sample a user uniformly
        2. sample one positive item uniformly from that user's positives
        3. sample one negative item uniformly from items not observed by user

    The number of sampled triples per epoch is typically equal to the number
    of observed training interactions.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        train_items_by_user: Dict[int, set],
        seed: int = 42,
    ):
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.train_items_by_user = train_items_by_user

        self.rng = np.random.default_rng(
            seed
        )

        self.eligible_users = np.array(
            sorted(
                user
                for user, items
                in train_items_by_user.items()
                if len(items) > 0
            ),
            dtype=np.int64,
        )

        if len(self.eligible_users) == 0:
            raise RuntimeError(
                "No users with training interactions were found."
            )

        self.positive_items = {
            int(user): np.array(
                sorted(items),
                dtype=np.int64,
            )
            for user, items
            in train_items_by_user.items()
            if len(items) > 0
        }


    def sample_epoch(
        self,
        n_samples: int,
    ):
        """
        Generate one epoch of LightGCN-style BPR triples.
        """

        sampled_users = self.rng.choice(
            self.eligible_users,
            size=int(n_samples),
            replace=True,
        )

        positive_items = np.empty(
            n_samples,
            dtype=np.int64,
        )

        negative_items = np.empty(
            n_samples,
            dtype=np.int64,
        )

        for row, user in enumerate(
            sampled_users
        ):
            user = int(user)

            positives = self.positive_items[
                user
            ]

            positive_items[
                row
            ] = int(
                positives[
                    self.rng.integers(
                        0,
                        len(positives),
                    )
                ]
            )

            positive_set = (
                self.train_items_by_user[
                    user
                ]
            )

            while True:
                negative = int(
                    self.rng.integers(
                        0,
                        self.n_items,
                    )
                )

                if negative not in positive_set:
                    negative_items[
                        row
                    ] = negative
                    break

        return (
            sampled_users.astype(
                np.int64,
                copy=False,
            ),
            positive_items,
            negative_items,
        )
