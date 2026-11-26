from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MeanGraphConv(nn.Module):
    """
    Modern PyTorch equivalent of the official MMGCN BaseModel
    with aggr='mean'.

    Official operation:
        X W -> neighbor mean aggregation
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty(in_dim, out_dim)
        )

        nn.init.xavier_normal_(self.weight)

    def forward(
        self,
        x: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> torch.Tensor:

        xw = x @ self.weight

        out = torch.zeros(
            xw.shape[0],
            xw.shape[1],
            dtype=xw.dtype,
            device=xw.device,
        )

        out.index_add_(
            0,
            dst,
            xw[src],
        )

        degree = torch.zeros(
            xw.shape[0],
            dtype=xw.dtype,
            device=xw.device,
        )

        degree.index_add_(
            0,
            dst,
            torch.ones(
                dst.shape[0],
                dtype=xw.dtype,
                device=xw.device,
            ),
        )

        out = out / degree.clamp_min(
            1.0
        ).unsqueeze(1)

        return out


class MMGCNBranch(nn.Module):
    """
    One modality-specific MMGCN branch.

    Preserves the effective forward path of the official
    MM19-MMGCN implementation:

      feature/user preference
      -> normalize
      -> graph conv
      -> ID pathway
      -> concatenation combination
      repeated for 3 blocks.
    """

    def __init__(
        self,
        features: torch.Tensor,
        n_users: int,
        id_dim: int = 64,
        modality_dim: int = 256,
    ):
        super().__init__()

        self.n_users = n_users
        self.id_dim = id_dim
        self.modality_dim = modality_dim

        self.register_buffer(
            "features",
            features,
        )

        feature_dim = int(
            features.shape[1]
        )

        # Modern equivalent of the official MLP used to
        # map raw modality features into a latent space.
        self.feature_projection = nn.Linear(
            feature_dim,
            modality_dim,
        )

        # Modality-specific user preference representation.
        self.preference = nn.Parameter(
            torch.empty(
                n_users,
                modality_dim,
            )
        )

        nn.init.xavier_normal_(
            self.preference
        )

        # Block 1
        self.conv1 = MeanGraphConv(
            modality_dim,
            modality_dim,
        )

        self.linear1 = nn.Linear(
            modality_dim,
            id_dim,
        )

        self.combine1 = nn.Linear(
            modality_dim + id_dim,
            id_dim,
        )

        # Block 2
        self.conv2 = MeanGraphConv(
            id_dim,
            id_dim,
        )

        self.linear2 = nn.Linear(
            id_dim,
            id_dim,
        )

        self.combine2 = nn.Linear(
            id_dim + id_dim,
            id_dim,
        )

        # Block 3
        self.conv3 = MeanGraphConv(
            id_dim,
            id_dim,
        )

        self.linear3 = nn.Linear(
            id_dim,
            id_dim,
        )

        self.combine3 = nn.Linear(
            id_dim + id_dim,
            id_dim,
        )

        for layer in [
            self.feature_projection,
            self.linear1,
            self.combine1,
            self.linear2,
            self.combine2,
            self.linear3,
            self.combine3,
        ]:
            nn.init.xavier_normal_(
                layer.weight
            )

    def forward(
        self,
        id_embedding: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> torch.Tensor:

        item_features = (
            self.feature_projection(
                self.features
            )
        )

        x = torch.cat(
            [
                self.preference,
                item_features,
            ],
            dim=0,
        )

        # Official code calls F.normalize(x).
        x = F.normalize(
            x,
            p=2,
            dim=1,
        )

        # -------- block 1 --------
        h = F.leaky_relu(
            self.conv1(
                x,
                src,
                dst,
            )
        )

        x_hat = (
            F.leaky_relu(
                self.linear1(x)
            )
            + id_embedding
        )

        x = F.leaky_relu(
            self.combine1(
                torch.cat(
                    [h, x_hat],
                    dim=1,
                )
            )
        )

        # -------- block 2 --------
        h = F.leaky_relu(
            self.conv2(
                x,
                src,
                dst,
            )
        )

        x_hat = (
            F.leaky_relu(
                self.linear2(x)
            )
            + id_embedding
        )

        x = F.leaky_relu(
            self.combine2(
                torch.cat(
                    [h, x_hat],
                    dim=1,
                )
            )
        )

        # -------- block 3 --------
        h = F.leaky_relu(
            self.conv3(
                x,
                src,
                dst,
            )
        )

        x_hat = (
            F.leaky_relu(
                self.linear3(x)
            )
            + id_embedding
        )

        x = F.leaky_relu(
            self.combine3(
                torch.cat(
                    [h, x_hat],
                    dim=1,
                )
            )
        )

        return x


class MMGCNOriginal(nn.Module):
    """
    Modern two-modality adaptation of official MMGCN
    (Wei et al., ACM MM 2019).

    Original:
        (visual + acoustic + textual) / 3

    Our available modalities:
        (visual + textual) / 2
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        train_items_by_user,
        id_dim: int = 64,
        modality_dim: int = 256,
        reg_weight: float = 1e-5,
    ):
        super().__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.id_dim = id_dim
        self.reg_weight = reg_weight

        # Official graph uses user IDs followed by
        # item IDs offset by n_users and explicitly
        # symmetrizes all edges.
        users = []
        items = []

        for u, item_list in (
            train_items_by_user.items()
        ):
            for i in item_list:
                users.append(int(u))
                items.append(
                    n_users + int(i)
                )

        forward_src = torch.tensor(
            users,
            dtype=torch.long,
        )

        forward_dst = torch.tensor(
            items,
            dtype=torch.long,
        )

        src = torch.cat(
            [
                forward_src,
                forward_dst,
            ],
            dim=0,
        )

        dst = torch.cat(
            [
                forward_dst,
                forward_src,
            ],
            dim=0,
        )

        self.register_buffer(
            "src",
            src,
        )

        self.register_buffer(
            "dst",
            dst,
        )

        self.id_embedding = nn.Parameter(
            torch.empty(
                n_users + n_items,
                id_dim,
            )
        )

        nn.init.xavier_normal_(
            self.id_embedding
        )

        self.image_branch = MMGCNBranch(
            features=image_features,
            n_users=n_users,
            id_dim=id_dim,
            modality_dim=modality_dim,
        )

        self.text_branch = MMGCNBranch(
            features=text_features,
            n_users=n_users,
            id_dim=id_dim,
            modality_dim=modality_dim,
        )

    def forward(
        self,
    ) -> torch.Tensor:

        image_rep = self.image_branch(
            self.id_embedding,
            self.src,
            self.dst,
        )

        text_rep = self.text_branch(
            self.id_embedding,
            self.src,
            self.dst,
        )

        # Two-modality analogue of the official
        # three-way arithmetic mean.
        representation = (
            image_rep
            + text_rep
        ) / 2.0

        return representation

    def embeddings(
        self,
    ):

        representation = self.forward()

        users = representation[
            :self.n_users
        ]

        items = representation[
            self.n_users:
        ]

        return users, items

    def bpr_loss(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ):

        representation = self.forward()

        user_rep = representation[
            users
        ]

        pos_rep = representation[
            self.n_users
            + positives
        ]

        neg_rep = representation[
            self.n_users
            + negatives
        ]

        pos_scores = (
            user_rep
            * pos_rep
        ).sum(dim=1)

        neg_scores = (
            user_rep
            * neg_rep
        ).sum(dim=1)

        ranking_loss = (
            -F.logsigmoid(
                pos_scores
                - neg_scores
            )
        ).mean()

        # Symmetric two-modality adaptation of the
        # regularization used by the original model.
        reg_embedding = (
            self.id_embedding[
                users
            ].pow(2).mean()
            +
            self.id_embedding[
                self.n_users + positives
            ].pow(2).mean()
            +
            self.id_embedding[
                self.n_users + negatives
            ].pow(2).mean()
            +
            self.image_branch.preference[
                users
            ].pow(2).mean()
            +
            self.text_branch.preference[
                users
            ].pow(2).mean()
        )

        reg_loss = (
            self.reg_weight
            * reg_embedding
        )

        return (
            ranking_loss
            + reg_loss,
            ranking_loss,
            reg_loss,
        )
