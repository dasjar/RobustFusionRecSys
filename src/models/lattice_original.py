from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def sparse_coalesce(
    indices: torch.Tensor,
    values: torch.Tensor,
    size,
):
    return torch.sparse_coo_tensor(
        indices,
        values,
        size=size,
        device=values.device,
        dtype=values.dtype,
    ).coalesce()


def exact_topk_cosine_sparse(
    x: torch.Tensor,
    topk: int,
    chunk_size: int = 512,
    differentiable_values: bool = True,
):
    """
    Exact Top-K cosine graph without materializing the full NxN
    similarity matrix.

    Indices are selected without gradient, matching the effective
    gradient behavior of torch.topk. Selected cosine values are
    recomputed with gradient when differentiable_values=True.

    Self similarity is intentionally retained because the official
    LATTICE implementation does not remove the diagonal.
    """

    x_norm = F.normalize(
        x,
        p=2,
        dim=1,
    )

    n = x_norm.shape[0]

    row_parts = []
    col_parts = []

    with torch.no_grad():

        detached = x_norm.detach()

        for start in range(
            0,
            n,
            chunk_size,
        ):

            end = min(
                start + chunk_size,
                n,
            )

            sim = (
                detached[start:end]
                @ detached.t()
            )

            _, idx = torch.topk(
                sim,
                k=topk,
                dim=1,
            )

            rows = torch.arange(
                start,
                end,
                device=x.device,
            ).unsqueeze(1).expand_as(idx)

            row_parts.append(
                rows.reshape(-1)
            )

            col_parts.append(
                idx.reshape(-1)
            )

    rows = torch.cat(row_parts)
    cols = torch.cat(col_parts)

    if differentiable_values:

        values = (
            x_norm[rows]
            * x_norm[cols]
        ).sum(dim=1)

    else:

        with torch.no_grad():
            values = (
                x_norm[rows]
                * x_norm[cols]
            ).sum(dim=1)

    indices = torch.stack(
        [rows, cols],
        dim=0,
    )

    return sparse_coalesce(
        indices,
        values,
        (n, n),
    )


def normalize_item_graph(
    adj: torch.Tensor,
):
    """
    Official LATTICE:
        D^{-1/2} A D^{-1/2}
    """

    adj = adj.coalesce()

    indices = adj.indices()
    values = adj.values()

    rows = indices[0]
    cols = indices[1]

    n = adj.shape[0]

    degree = torch.zeros(
        n,
        dtype=values.dtype,
        device=values.device,
    )

    degree.index_add_(
        0,
        rows,
        values,
    )

    inv_sqrt = torch.zeros_like(
        degree
    )

    positive = degree > 0

    inv_sqrt[positive] = (
        degree[positive]
        .pow(-0.5)
    )

    norm_values = (
        values
        * inv_sqrt[rows]
        * inv_sqrt[cols]
    )

    return sparse_coalesce(
        indices,
        norm_values,
        adj.shape,
    )


def weighted_sparse_sum(
    a: torch.Tensor,
    b: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
):
    a = a.coalesce()
    b = b.coalesce()

    indices = torch.cat(
        [
            a.indices(),
            b.indices(),
        ],
        dim=1,
    )

    values = torch.cat(
        [
            wa * a.values(),
            wb * b.values(),
        ],
        dim=0,
    )

    return sparse_coalesce(
        indices,
        values,
        a.shape,
    )


def build_ui_normalized_adj(
    n_users: int,
    n_items: int,
    train_items_by_user,
    device,
):
    """
    Reproduces the official norm_adj used by LATTICE:

        D^{-1}(A + I)

    Note: this is ROW normalization, not symmetric normalization.
    """

    rows = []
    cols = []

    for u, items in train_items_by_user.items():

        u = int(u)

        for i in items:

            i = int(i)
            item_node = n_users + i

            rows.append(u)
            cols.append(item_node)

            rows.append(item_node)
            cols.append(u)

    n_nodes = n_users + n_items

    # Official code adds identity before row normalization.
    self_nodes = list(
        range(n_nodes)
    )

    rows.extend(self_nodes)
    cols.extend(self_nodes)

    rows = torch.tensor(
        rows,
        dtype=torch.long,
        device=device,
    )

    cols = torch.tensor(
        cols,
        dtype=torch.long,
        device=device,
    )

    degree = torch.zeros(
        n_nodes,
        dtype=torch.float32,
        device=device,
    )

    degree.index_add_(
        0,
        rows,
        torch.ones(
            rows.shape[0],
            dtype=torch.float32,
            device=device,
        ),
    )

    values = (
        1.0
        / degree[rows]
        .clamp_min(1.0)
    )

    indices = torch.stack(
        [rows, cols],
        dim=0,
    )

    return sparse_coalesce(
        indices,
        values,
        (n_nodes, n_nodes),
    )


class LATTICEOriginal(nn.Module):
    """
    Faithful modern PyTorch adaptation of:

    Zhang et al., ACM MM 2021
    Mining Latent Structures for Multimedia Recommendation

    Official source commit:
    1b72fe7a74de28ce78e4ff4008bd05b9ea55c57b
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        train_items_by_user,
        embedding_dim: int = 64,
        feat_embed_dim: int = 64,
        topk: int = 10,
        lambda_coeff: float = 0.9,
        ui_layers: int = 2,
        item_layers: int = 1,
        knn_chunk_size: int = 512,
    ):
        super().__init__()

        self.n_users = n_users
        self.n_items = n_items

        self.embedding_dim = embedding_dim
        self.feat_embed_dim = feat_embed_dim

        self.topk = topk
        self.lambda_coeff = lambda_coeff

        self.ui_layers = ui_layers
        self.item_layers = item_layers

        self.knn_chunk_size = (
            knn_chunk_size
        )

        # ---------------------------------------
        # Collaborative embeddings
        # ---------------------------------------
        self.user_embedding = nn.Embedding(
            n_users,
            embedding_dim,
        )

        self.item_id_embedding = nn.Embedding(
            n_items,
            embedding_dim,
        )

        nn.init.xavier_uniform_(
            self.user_embedding.weight
        )

        nn.init.xavier_uniform_(
            self.item_id_embedding.weight
        )

        # ---------------------------------------
        # Official LATTICE keeps modality
        # embeddings trainable.
        # ---------------------------------------
        self.image_embedding = nn.Parameter(
            image_features.clone()
        )

        self.text_embedding = nn.Parameter(
            text_features.clone()
        )

        self.image_trs = nn.Linear(
            image_features.shape[1],
            feat_embed_dim,
        )

        self.text_trs = nn.Linear(
            text_features.shape[1],
            feat_embed_dim,
        )

        # Official initialization:
        # Parameter([0.5, 0.5]), followed by softmax.
        self.modal_weight = nn.Parameter(
            torch.tensor(
                [0.5, 0.5],
                dtype=torch.float32,
                device=image_features.device,
            )
        )

        # ---------------------------------------
        # User-item graph:
        # D^-1 (A + I)
        # ---------------------------------------
        ui_adj = build_ui_normalized_adj(
            n_users=n_users,
            n_items=n_items,
            train_items_by_user=
                train_items_by_user,
            device=image_features.device,
        )

        self.register_buffer(
            "ui_adj",
            ui_adj,
        )

        # ---------------------------------------
        # Original modality graphs are fixed
        # from initial input features.
        # ---------------------------------------
        with torch.no_grad():

            image_original = (
                exact_topk_cosine_sparse(
                    self.image_embedding.detach(),
                    topk=topk,
                    chunk_size=
                        knn_chunk_size,
                    differentiable_values=False,
                )
            )

            image_original = (
                normalize_item_graph(
                    image_original
                )
            )

            text_original = (
                exact_topk_cosine_sparse(
                    self.text_embedding.detach(),
                    topk=topk,
                    chunk_size=
                        knn_chunk_size,
                    differentiable_values=False,
                )
            )

            text_original = (
                normalize_item_graph(
                    text_original
                )
            )

        self.register_buffer(
            "image_original_adj",
            image_original,
        )

        self.register_buffer(
            "text_original_adj",
            text_original,
        )

        self.item_adj = None

    def build_item_graph(
        self,
    ):
        image_feats = self.image_trs(
            self.image_embedding
        )

        text_feats = self.text_trs(
            self.text_embedding
        )

        weight = torch.softmax(
            self.modal_weight,
            dim=0,
        )

        # Learned image graph
        image_adj = (
            exact_topk_cosine_sparse(
                image_feats,
                topk=self.topk,
                chunk_size=
                    self.knn_chunk_size,
                differentiable_values=True,
            )
        )

        # Learned text graph
        text_adj = (
            exact_topk_cosine_sparse(
                text_feats,
                topk=self.topk,
                chunk_size=
                    self.knn_chunk_size,
                differentiable_values=True,
            )
        )

        # Official code:
        # learned_adj = w_v*A_v + w_t*A_t
        # followed by D^-1/2 A D^-1/2
        learned_adj = weighted_sparse_sum(
            image_adj,
            text_adj,
            weight[0],
            weight[1],
        )

        learned_adj = (
            normalize_item_graph(
                learned_adj
            )
        )

        # Official original graph:
        # weighted sum of the already-normalized
        # fixed modality graphs.
        original_adj = weighted_sparse_sum(
            self.image_original_adj,
            self.text_original_adj,
            weight[0],
            weight[1],
        )

        # Skip connection.
        self.item_adj = weighted_sparse_sum(
            learned_adj,
            original_adj,
            torch.as_tensor(
                1.0 - self.lambda_coeff,
                dtype=weight.dtype,
                device=weight.device,
            ),
            torch.as_tensor(
                self.lambda_coeff,
                dtype=weight.dtype,
                device=weight.device,
            ),
        )

    def forward(
        self,
        build_item_graph: bool = False,
    ):

        if build_item_graph:

            self.build_item_graph()

        else:

            if self.item_adj is None:
                raise RuntimeError(
                    "Item graph has not yet been built."
                )

            # Mirrors official:
            # self.item_adj = self.item_adj.detach()
            self.item_adj = (
                self.item_adj.detach()
            )

        # ---------------------------------------
        # Item graph propagation
        # ---------------------------------------
        h = (
            self.item_id_embedding.weight
        )

        for _ in range(
            self.item_layers
        ):
            h = torch.sparse.mm(
                self.item_adj,
                h,
            )

        # ---------------------------------------
        # LightGCN collaborative backbone
        # ---------------------------------------
        ego = torch.cat(
            [
                self.user_embedding.weight,
                self.item_id_embedding.weight,
            ],
            dim=0,
        )

        all_embeddings = [ego]

        for _ in range(
            self.ui_layers
        ):

            ego = torch.sparse.mm(
                self.ui_adj,
                ego,
            )

            all_embeddings.append(
                ego
            )

        all_embeddings = (
            torch.stack(
                all_embeddings,
                dim=1,
            )
            .mean(dim=1)
        )

        user_g = all_embeddings[
            :self.n_users
        ]

        item_g = all_embeddings[
            self.n_users:
        ]

        # Official:
        # i_g_embeddings += normalize(h)
        item_g = (
            item_g
            + F.normalize(
                h,
                p=2,
                dim=1,
            )
        )

        return user_g, item_g
