from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.full_ranking import (
    evaluate_full_ranking,
)


def save_json(
    path: Path,
    obj,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            obj,
            f,
            indent=2,
        )


def train_lattice(
    model,
    data,
    output_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    decay: float,
    patience: int = 10,
):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = next(
        model.parameters()
    ).device

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # Exact official scheduler:
    # 0.96 ** (epoch / 50)
    scheduler = (
        torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch:
                0.96 ** (epoch / 50.0),
        )
    )

    train_users = [
        int(u)
        for u, items
        in data.train_items_by_user.items()
        if len(items) > 0
    ]

    positives = {
        int(u): [
            int(i)
            for i in items
        ]
        for u, items
        in data.train_items_by_user.items()
        if len(items) > 0
    }

    positive_sets = {
        u: set(items)
        for u, items
        in positives.items()
    }

    n_train = sum(
        len(items)
        for items in positives.values()
    )

    n_batches = (
        n_train // batch_size
        + 1
    )

    best_ndcg20 = -float("inf")
    best_epoch = -1
    stale = 0

    checkpoint = (
        output_dir
        / "best_model.pt"
    )

    history = []

    start_time = time.time()

    for epoch in range(
        1,
        epochs + 1,
    ):

        model.train()

        total_loss = 0.0
        total_rank = 0.0
        total_reg = 0.0

        # Official code rebuilds learned item graph
        # on first batch only.
        build_graph = True

        for _ in range(
            n_batches
        ):

            if batch_size <= len(
                train_users
            ):
                batch_users = (
                    random.sample(
                        train_users,
                        batch_size,
                    )
                )
            else:
                batch_users = [
                    random.choice(
                        train_users
                    )
                    for _ in range(
                        batch_size
                    )
                ]

            pos_items = []
            neg_items = []

            for u in batch_users:

                pos_items.append(
                    random.choice(
                        positives[u]
                    )
                )

                while True:

                    j = random.randrange(
                        data.n_items
                    )

                    if (
                        j
                        not in positive_sets[u]
                    ):
                        neg_items.append(j)
                        break

            users = torch.tensor(
                batch_users,
                dtype=torch.long,
                device=device,
            )

            pos = torch.tensor(
                pos_items,
                dtype=torch.long,
                device=device,
            )

            neg = torch.tensor(
                neg_items,
                dtype=torch.long,
                device=device,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            user_emb, item_emb = model(
                build_item_graph=
                    build_graph
            )

            build_graph = False

            u_e = user_emb[users]
            p_e = item_emb[pos]
            n_e = item_emb[neg]

            pos_scores = (
                u_e * p_e
            ).sum(dim=1)

            neg_scores = (
                u_e * n_e
            ).sum(dim=1)

            rank_loss = (
                -F.logsigmoid(
                    pos_scores
                    - neg_scores
                )
            ).mean()

            # Exact official BPR embedding regularizer.
            regularizer = (
                0.5
                * (
                    u_e.pow(2).sum()
                    + p_e.pow(2).sum()
                    + n_e.pow(2).sum()
                )
                / batch_size
            )

            reg_loss = (
                decay
                * regularizer
            )

            loss = (
                rank_loss
                + reg_loss
            )

            loss.backward()

            optimizer.step()

            total_loss += float(
                loss.item()
            )

            total_rank += float(
                rank_loss.item()
            )

            total_reg += float(
                reg_loss.item()
            )

        scheduler.step()

        # ----------------------------------
        # Common benchmark validation
        # ----------------------------------
        model.eval()

        with torch.no_grad():

            # Rebuild using current epoch's
            # current parameters.
            user_emb, item_emb = model(
                build_item_graph=True
            )

            metrics = (
                evaluate_full_ranking(
                    user_embeddings=
                        user_emb,

                    item_embeddings=
                        item_emb,

                    exclude_items_by_user=
                        data.train_items_by_user,

                    eval_user_idx=
                        data.val_user_idx,

                    eval_item_idx=
                        data.val_item_idx,

                    ks=(10, 20),
                )
            )

        record = {
            "epoch":
                epoch,

            "train_loss":
                total_loss
                / n_batches,

            "ranking_loss":
                total_rank
                / n_batches,

            "reg_loss":
                total_reg
                / n_batches,

            "learning_rate":
                optimizer.param_groups[
                    0
                ]["lr"],

            **{
                f"val_{k}": v
                for k, v
                in metrics.items()
            },
        }

        history.append(record)

        print(
            f"epoch={epoch:03d} | "
            f"loss={record['train_loss']:.6f} | "
            f"R10={metrics['recall@10']:.6f} | "
            f"N10={metrics['ndcg@10']:.6f} | "
            f"R20={metrics['recall@20']:.6f} | "
            f"N20={metrics['ndcg@20']:.6f} | "
            f"best={best_epoch}",
            flush=True,
        )

        if (
            metrics["ndcg@20"]
            > best_ndcg20
        ):

            best_ndcg20 = (
                metrics["ndcg@20"]
            )

            best_epoch = epoch
            stale = 0

            torch.save(
                {
                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "val_metrics":
                        metrics,
                },
                checkpoint,
            )

        else:

            stale += 1

        save_json(
            output_dir
            / "training_history.json",
            {
                "history":
                    history
            },
        )

        if stale >= patience:

            print(
                f"Early stopping "
                f"at epoch {epoch}.",
                flush=True,
            )

            break

    state = torch.load(
        checkpoint,
        map_location=device,
    )

    model.load_state_dict(
        state["model_state_dict"]
    )

    model.eval()

    with torch.no_grad():

        user_emb, item_emb = model(
            build_item_graph=True
        )

        final_metrics = (
            evaluate_full_ranking(
                user_embeddings=
                    user_emb,

                item_embeddings=
                    item_emb,

                exclude_items_by_user=
                    data.train_items_by_user,

                eval_user_idx=
                    data.val_user_idx,

                eval_item_idx=
                    data.val_item_idx,

                ks=(10, 20),
            )
        )

    result = {
        "model":
            "LATTICE",

        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "validation":
            final_metrics,

        "elapsed_seconds":
            time.time()
            - start_time,
    }

    save_json(
        output_dir
        / "final_results.json",
        result,
    )

    return result
