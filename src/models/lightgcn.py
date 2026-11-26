from __future__ import annotations

import torch
from torch import nn


class LightGCN(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
    ):
        super().__init__()

        self.n_users = n_users
        self.n_items = n_items

        self.embedding_dim = (
            embedding_dim
        )

        self.n_layers = (
            n_layers
        )

        self.user_embedding = nn.Embedding(
            n_users,
            embedding_dim,
        )

        self.item_embedding = nn.Embedding(
            n_items,
            embedding_dim,
        )

        self.reset_parameters()


    def reset_parameters(
        self
    ) -> None:
        nn.init.normal_(
            self.user_embedding.weight,
            std=0.1,
        )

        nn.init.normal_(
            self.item_embedding.weight,
            std=0.1,
        )


    def propagate(
        self,
        normalized_graph: torch.Tensor,
    ):
        user_initial = (
            self.user_embedding.weight
        )

        item_initial = (
            self.item_embedding.weight
        )

        all_embeddings = torch.cat(
            [
                user_initial,
                item_initial,
            ],
            dim=0,
        )

        layer_embeddings = [
            all_embeddings
        ]

        current = (
            all_embeddings
        )

        for _ in range(
            self.n_layers
        ):
            current = torch.sparse.mm(
                normalized_graph,
                current,
            )

            layer_embeddings.append(
                current
            )

        stacked = torch.stack(
            layer_embeddings,
            dim=1,
        )

        final_embeddings = (
            stacked.mean(
                dim=1
            )
        )

        final_user = (
            final_embeddings[
                :self.n_users
            ]
        )

        final_item = (
            final_embeddings[
                self.n_users:
            ]
        )

        return (
            final_user,
            final_item,
        )


    def score(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        user_vector = (
            user_embeddings[
                user_idx
            ]
        )

        item_vector = (
            item_embeddings[
                item_idx
            ]
        )

        return (
            user_vector
            * item_vector
        ).sum(
            dim=-1
        )


    def bpr_loss(
        self,
        user_idx: torch.Tensor,
        positive_item_idx: torch.Tensor,
        negative_item_idx: torch.Tensor,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
        reg_weight: float = 1e-4,
    ):
        positive_scores = self.score(
            user_idx,
            positive_item_idx,
            user_embeddings,
            item_embeddings,
        )

        negative_scores = self.score(
            user_idx,
            negative_item_idx,
            user_embeddings,
            item_embeddings,
        )

        ranking_loss = (
            -torch.nn.functional.logsigmoid(
                positive_scores
                - negative_scores
            )
            .mean()
        )

        user_initial = (
            self.user_embedding(
                user_idx
            )
        )

        positive_initial = (
            self.item_embedding(
                positive_item_idx
            )
        )

        negative_initial = (
            self.item_embedding(
                negative_item_idx
            )
        )

        reg_loss = (
            user_initial.pow(2).sum()
            + positive_initial.pow(2).sum()
            + negative_initial.pow(2).sum()
        ) / (
            2.0
            * user_idx.shape[0]
        )

        total_loss = (
            ranking_loss
            + reg_weight
            * reg_loss
        )

        return (
            total_loss,
            ranking_loss,
            reg_loss,
        )
