from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


def build_normalized_bipartite_graph(
    n_users: int,
    n_items: int,
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    Build the symmetric normalized LightGCN adjacency matrix

        D^{-1/2} A D^{-1/2}

    using the training interactions only.
    """

    n_nodes = (
        n_users
        + n_items
    )

    user_nodes = (
        user_idx
    )

    item_nodes = (
        item_idx
        + n_users
    )

    rows = np.concatenate(
        [
            user_nodes,
            item_nodes,
        ]
    )

    cols = np.concatenate(
        [
            item_nodes,
            user_nodes,
        ]
    )

    values = np.ones(
        len(rows),
        dtype=np.float32,
    )

    adjacency = sp.coo_matrix(
        (
            values,
            (
                rows,
                cols,
            ),
        ),
        shape=(
            n_nodes,
            n_nodes,
        ),
        dtype=np.float32,
    )

    degree = np.asarray(
        adjacency.sum(
            axis=1
        )
    ).reshape(-1)

    degree_inv_sqrt = np.zeros_like(
        degree,
        dtype=np.float32,
    )

    nonzero = (
        degree > 0
    )

    degree_inv_sqrt[
        nonzero
    ] = np.power(
        degree[
            nonzero
        ],
        -0.5,
    )

    d_inv_sqrt = sp.diags(
        degree_inv_sqrt
    )

    normalized = (
        d_inv_sqrt
        @ adjacency
        @ d_inv_sqrt
    ).tocoo()

    indices = torch.tensor(
        np.vstack(
            [
                normalized.row,
                normalized.col,
            ]
        ),
        dtype=torch.long,
    )

    values = torch.tensor(
        normalized.data,
        dtype=torch.float32,
    )

    graph = torch.sparse_coo_tensor(
        indices,
        values,
        size=normalized.shape,
        dtype=torch.float32,
    )

    graph = (
        graph
        .coalesce()
        .to(device)
    )

    return graph
