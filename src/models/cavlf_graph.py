from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.lightgcn import LightGCN


class CAVLFGraph(LightGCN):

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        semantic_layers: int = 1,
    ):

        super().__init__(
            n_users=n_users,
            n_items=n_items,
            embedding_dim=embedding_dim,
            n_layers=n_layers,
        )

        if semantic_layers < 1:
            raise ValueError(
                "semantic_layers must be >= 1."
            )

        self.semantic_layers = (
            semantic_layers
        )

    def propagate_semantic_graph(
        self,
        item_graph: torch.Tensor,
    ) -> torch.Tensor:

        h = self.item_embedding.weight

        propagated = []

        for _ in range(
            self.semantic_layers
        ):

            h = torch.sparse.mm(
                item_graph,
                h,
            )

            propagated.append(
                h
            )

        # Deliberately exclude layer 0.
        # This branch must represent semantic
        # graph information rather than duplicate
        # the raw item ID embedding.
        return torch.stack(
            propagated,
            dim=0,
        ).mean(
            dim=0
        )

    def get_all_embeddings(
        self,
        user_item_graph: torch.Tensor,
        item_graph: torch.Tensor,
    ):

        (
            users,
            collaborative_items,
        ) = self.propagate(
            user_item_graph
        )

        semantic_items = (
            self.propagate_semantic_graph(
                item_graph
            )
        )

        final_items = (
            collaborative_items
            + semantic_items
        ) / 2.0

        return users, final_items

    def get_all_embeddings_with_components(
        self,
        user_item_graph: torch.Tensor,
        item_graph: torch.Tensor,
    ):

        (
            users,
            collaborative_items,
        ) = self.propagate(
            user_item_graph
        )

        semantic_items = (
            self.propagate_semantic_graph(
                item_graph
            )
        )

        final_items = (
            collaborative_items
            + semantic_items
        ) / 2.0

        return {
            "user_embeddings":
                users,
            "collaborative_items":
                collaborative_items,
            "semantic_items":
                semantic_items,
            "final_items":
                final_items,
        }

    def bpr_loss(
        self,
        user_item_graph,
        item_graph,
        users,
        positive_items,
        negative_items,
        reg_weight,
    ):

        (
            all_users,
            all_items,
        ) = self.get_all_embeddings(
            user_item_graph,
            item_graph,
        )

        u = all_users[
            users
        ]

        pos = all_items[
            positive_items
        ]

        neg = all_items[
            negative_items
        ]

        positive_scores = (
            u * pos
        ).sum(dim=1)

        negative_scores = (
            u * neg
        ).sum(dim=1)

        ranking_loss = F.softplus(
            negative_scores
            - positive_scores
        ).mean()

        ego_u = self.user_embedding(
            users
        )

        ego_pos = self.item_embedding(
            positive_items
        )

        ego_neg = self.item_embedding(
            negative_items
        )

        batch_size = users.shape[0]

        reg_loss = (
            ego_u.norm(2).pow(2)
            + ego_pos.norm(2).pow(2)
            + ego_neg.norm(2).pow(2)
        ) / (
            2.0
            * batch_size
        )

        loss = (
            ranking_loss
            + reg_weight
            * reg_loss
        )

        return (
            loss,
            ranking_loss,
            reg_loss,
        )
