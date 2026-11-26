from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.lightgcn import LightGCN


class ControlledFusionModel(LightGCN):
    """
    Shared LightGCN backbone for controlled fusion experiments.

    Supported strategies:
        early_fusion
        separate_fusion
        late_fusion

    Collaborative backbone is identical across all strategies.
    Only the location of visual/text fusion changes.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        semantic_layers: int = 1,
        strategy: str = "early_fusion",
    ):
        super().__init__(
            n_users=n_users,
            n_items=n_items,
            embedding_dim=embedding_dim,
            n_layers=n_layers,
        )

        allowed = {
            "early_fusion",
            "separate_fusion",
            "late_fusion",
        }

        if strategy not in allowed:
            raise ValueError(
                f"Unknown strategy: {strategy}"
            )

        if semantic_layers < 1:
            raise ValueError(
                "semantic_layers must be >= 1."
            )

        self.strategy = strategy
        self.semantic_layers = semantic_layers


    def propagate_item_graph(
        self,
        graph: torch.Tensor,
    ) -> torch.Tensor:

        h = self.item_embedding.weight

        outputs = []

        for _ in range(
            self.semantic_layers
        ):
            h = torch.sparse.mm(
                graph,
                h,
            )

            outputs.append(h)

        return torch.stack(
            outputs,
            dim=0,
        ).mean(dim=0)


    def get_components(
        self,
        user_item_graph: torch.Tensor,
        visual_graph: torch.Tensor | None = None,
        text_graph: torch.Tensor | None = None,
        fused_graph: torch.Tensor | None = None,
    ):

        (
            users,
            collaborative_items,
        ) = self.propagate(
            user_item_graph
        )

        if self.strategy == "early_fusion":

            if fused_graph is None:
                raise ValueError(
                    "early_fusion requires fused_graph."
                )

            semantic_items = (
                self.propagate_item_graph(
                    fused_graph
                )
            )

            final_items = (
                collaborative_items
                + semantic_items
            ) / 2.0

            return {
                "users":
                    users,

                "collaborative_items":
                    collaborative_items,

                "semantic_items":
                    semantic_items,

                "final_items":
                    final_items,
            }

        if (
            visual_graph is None
            or text_graph is None
        ):
            raise ValueError(
                f"{self.strategy} requires "
                "visual_graph and text_graph."
            )

        visual_items = (
            self.propagate_item_graph(
                visual_graph
            )
        )

        text_items = (
            self.propagate_item_graph(
                text_graph
            )
        )

        if self.strategy == "separate_fusion":

            semantic_items = (
                visual_items
                + text_items
            ) / 2.0

            final_items = (
                collaborative_items
                + semantic_items
            ) / 2.0

            return {
                "users":
                    users,

                "collaborative_items":
                    collaborative_items,

                "visual_items":
                    visual_items,

                "text_items":
                    text_items,

                "semantic_items":
                    semantic_items,

                "final_items":
                    final_items,
            }

        # late_fusion keeps the two branches
        # separate until recommendation scoring.
        visual_final_items = (
            collaborative_items
            + visual_items
        ) / 2.0

        text_final_items = (
            collaborative_items
            + text_items
        ) / 2.0

        return {
            "users":
                users,

            "collaborative_items":
                collaborative_items,

            "visual_items":
                visual_items,

            "text_items":
                text_items,

            "visual_final_items":
                visual_final_items,

            "text_final_items":
                text_final_items,
        }


    def training_scores(
        self,
        user_item_graph,
        visual_graph,
        text_graph,
        fused_graph,
        users,
        items,
    ):

        components = self.get_components(
            user_item_graph=
                user_item_graph,
            visual_graph=
                visual_graph,
            text_graph=
                text_graph,
            fused_graph=
                fused_graph,
        )

        user_vectors = components[
            "users"
        ][users]

        if self.strategy != "late_fusion":

            item_vectors = components[
                "final_items"
            ][items]

            return (
                user_vectors
                * item_vectors
            ).sum(dim=1)

        visual_vectors = components[
            "visual_final_items"
        ][items]

        text_vectors = components[
            "text_final_items"
        ][items]

        visual_scores = (
            user_vectors
            * visual_vectors
        ).sum(dim=1)

        text_scores = (
            user_vectors
            * text_vectors
        ).sum(dim=1)

        return (
            visual_scores
            + text_scores
        ) / 2.0


    def bpr_loss_fusion(
        self,
        user_item_graph,
        visual_graph,
        text_graph,
        fused_graph,
        users,
        positive_items,
        negative_items,
        reg_weight,
    ):

        positive_scores = self.training_scores(
            user_item_graph,
            visual_graph,
            text_graph,
            fused_graph,
            users,
            positive_items,
        )

        negative_scores = self.training_scores(
            user_item_graph,
            visual_graph,
            text_graph,
            fused_graph,
            users,
            negative_items,
        )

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
            2.0 * batch_size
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
