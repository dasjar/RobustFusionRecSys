from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.evaluation.full_ranking import evaluate_full_ranking


def save_json(path: Path, obj):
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


def build_training_edges(
    train_items_by_user,
):
    edges = []

    for u, items in train_items_by_user.items():
        for i in items:
            edges.append(
                (int(u), int(i))
            )

    return edges


def sample_negative(
    n_items,
    positives,
):
    while True:
        j = random.randrange(n_items)

        if j not in positives:
            return j


def train_mmgcn(
    model,
    data,
    output_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int = 20,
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

    edges = build_training_edges(
        data.train_items_by_user
    )

    positives_by_user = {
        int(u): set(
            int(i) for i in items
        )
        for u, items
        in data.train_items_by_user.items()
    }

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

        random.shuffle(edges)

        total = 0.0
        total_rank = 0.0
        total_reg = 0.0
        batches = 0

        for start in range(
            0,
            len(edges),
            batch_size,
        ):

            batch = edges[
                start:
                start + batch_size
            ]

            users_np = []
            pos_np = []
            neg_np = []

            for u, i in batch:

                users_np.append(u)
                pos_np.append(i)

                neg_np.append(
                    sample_negative(
                        data.n_items,
                        positives_by_user[u],
                    )
                )

            users = torch.tensor(
                users_np,
                dtype=torch.long,
                device=device,
            )

            positives = torch.tensor(
                pos_np,
                dtype=torch.long,
                device=device,
            )

            negatives = torch.tensor(
                neg_np,
                dtype=torch.long,
                device=device,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            (
                loss,
                rank_loss,
                reg_loss,
            ) = model.bpr_loss(
                users,
                positives,
                negatives,
            )

            loss.backward()

            optimizer.step()

            total += float(
                loss.item()
            )

            total_rank += float(
                rank_loss.item()
            )

            total_reg += float(
                reg_loss.item()
            )

            batches += 1

        # -------------------------------------
        # Validation only
        # -------------------------------------
        model.eval()

        with torch.no_grad():

            user_emb, item_emb = (
                model.embeddings()
            )

            metrics = evaluate_full_ranking(
                user_embeddings=user_emb,
                item_embeddings=item_emb,
                exclude_items_by_user=
                    data.train_items_by_user,
                eval_user_idx=
                    data.val_user_idx,
                eval_item_idx=
                    data.val_item_idx,
                ks=(10, 20),
            )

        record = {
            "epoch":
                epoch,

            "train_loss":
                total / batches,

            "ranking_loss":
                total_rank / batches,

            "reg_loss":
                total_reg / batches,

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
                metrics[
                    "ndcg@20"
                ]
            )

            best_epoch = epoch
            stale = 0

            torch.save(
                {
                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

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
                f"Early stopping at "
                f"epoch {epoch}.",
                flush=True,
            )
            break

    if not checkpoint.exists():
        raise RuntimeError(
            "MMGCN training finished without "
            "creating a best checkpoint."
        )

    state = torch.load(
        checkpoint,
        map_location=device,
    )

    model.load_state_dict(
        state["model_state_dict"]
    )

    # -------------------------------------
    # Re-evaluate best checkpoint on VALIDATION
    # -------------------------------------
    model.eval()

    with torch.no_grad():

        user_emb, item_emb = (
            model.embeddings()
        )

        final_metrics = (
            evaluate_full_ranking(
                user_embeddings=user_emb,
                item_embeddings=item_emb,
                exclude_items_by_user=
                    data.train_items_by_user,
                eval_user_idx=
                    data.val_user_idx,
                eval_item_idx=
                    data.val_item_idx,
                ks=(10, 20),
            )
        )

    elapsed = (
        time.time()
        - start_time
    )

    result = {
        "model":
            "MMGCN",

        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "validation":
            final_metrics,

        "elapsed_seconds":
            elapsed,
    }

    save_json(
        output_dir
        / "final_results.json",
        result,
    )

    return result
