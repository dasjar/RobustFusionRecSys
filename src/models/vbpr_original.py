from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class VBPROriginal(nn.Module):
    """
    He & McAuley, AAAI 2016 VBPR.

    score(u, i) =
        beta_i
        + gamma_u^T gamma_i
        + theta_u^T E f_i
        + beta_visual^T f_i

    Global and user biases are omitted because they cancel
    in pairwise BPR training and do not affect ranking.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        visual_features: torch.Tensor,
        latent_dim: int = 10,
        visual_dim: int = 10,
    ):
        super().__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.latent_dim = latent_dim
        self.visual_dim = visual_dim

        feature_dim = int(
            visual_features.shape[1]
        )

        self.register_buffer(
            "visual_features",
            visual_features,
        )

        # gamma_u
        self.user_latent = nn.Embedding(
            n_users,
            latent_dim,
        )

        # gamma_i
        self.item_latent = nn.Embedding(
            n_items,
            latent_dim,
        )

        # theta_u
        self.user_visual = nn.Embedding(
            n_users,
            visual_dim,
        )

        # beta_i
        self.item_bias = nn.Embedding(
            n_items,
            1,
        )

        # E
        self.visual_projection = nn.Linear(
            feature_dim,
            visual_dim,
            bias=False,
        )

        # beta'
        self.visual_bias = nn.Parameter(
            torch.zeros(
                feature_dim
            )
        )

        self.reset_parameters()


    def reset_parameters(self):

        nn.init.normal_(
            self.user_latent.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.normal_(
            self.item_latent.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.normal_(
            self.user_visual.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.zeros_(
            self.item_bias.weight
        )

        nn.init.normal_(
            self.visual_projection.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.zeros_(
            self.visual_bias
        )


    def projected_visual_items(
        self,
    ) -> torch.Tensor:

        return self.visual_projection(
            self.visual_features
        )


    def visual_bias_scores(
        self,
    ) -> torch.Tensor:

        return (
            self.visual_features
            @ self.visual_bias
        )


    def score(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
    ) -> torch.Tensor:

        gamma_u = self.user_latent(
            users
        )

        gamma_i = self.item_latent(
            items
        )

        theta_u = self.user_visual(
            users
        )

        features = self.visual_features[
            items
        ]

        projected = self.visual_projection(
            features
        )

        item_bias = (
            self.item_bias(
                items
            )
            .squeeze(-1)
        )

        visual_bias = (
            features
            @ self.visual_bias
        )

        collaborative = (
            gamma_u
            * gamma_i
        ).sum(dim=1)

        visual_interaction = (
            theta_u
            * projected
        ).sum(dim=1)

        return (
            item_bias
            + collaborative
            + visual_interaction
            + visual_bias
        )


    def bpr_loss(
        self,
        users: torch.Tensor,
        positive_items: torch.Tensor,
        negative_items: torch.Tensor,
        lambda_theta: float,
    ):

        positive_scores = self.score(
            users,
            positive_items,
        )

        negative_scores = self.score(
            users,
            negative_items,
        )

        ranking_loss = (
            -F.logsigmoid(
                positive_scores
                - negative_scores
            )
        ).mean()

        gamma_u = self.user_latent(
            users
        )

        theta_u = self.user_visual(
            users
        )

        gamma_pos = self.item_latent(
            positive_items
        )

        gamma_neg = self.item_latent(
            negative_items
        )

        bias_pos = self.item_bias(
            positive_items
        )

        bias_neg = self.item_bias(
            negative_items
        )

        batch_size = users.shape[0]

        # theta regularization.
        #
        # E is deliberately excluded:
        # lambda_E = 0 in the original VBPR setting.
        reg_loss = (
            gamma_u.pow(2).sum()
            + theta_u.pow(2).sum()
            + gamma_pos.pow(2).sum()
            + gamma_neg.pow(2).sum()
            + bias_pos.pow(2).sum()
            + bias_neg.pow(2).sum()
            + self.visual_bias.pow(2).sum()
        ) / (
            2.0 * batch_size
        )

        loss = (
            ranking_loss
            + lambda_theta
            * reg_loss
        )

        return (
            loss,
            ranking_loss,
            reg_loss,
        )


    def full_ranking_embeddings(
        self,
    ):
        """
        Construct augmented embeddings so existing
        full-ranking dot-product evaluator gives exactly:

        gamma_u^T gamma_i
        + theta_u^T E f_i
        + beta_i
        + beta'^T f_i
        """

        gamma_u = (
            self.user_latent.weight
        )

        theta_u = (
            self.user_visual.weight
        )

        gamma_i = (
            self.item_latent.weight
        )

        visual_i = (
            self.projected_visual_items()
        )

        item_bias = (
            self.item_bias.weight
        )

        visual_bias = (
            self.visual_bias_scores()
            .unsqueeze(1)
        )

        ones = torch.ones(
            (
                self.n_users,
                2,
            ),
            dtype=gamma_u.dtype,
            device=gamma_u.device,
        )

        user_embeddings = torch.cat(
            [
                gamma_u,
                theta_u,
                ones,
            ],
            dim=1,
        )

        item_embeddings = torch.cat(
            [
                gamma_i,
                visual_i,
                item_bias,
                visual_bias,
            ],
            dim=1,
        )

        return (
            user_embeddings,
            item_embeddings,
        )
