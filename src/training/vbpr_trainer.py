from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.evaluation.full_ranking import (
    evaluate_full_ranking,
)
from src.training.lightgcn_trainer import (
    set_seed,
)
from src.training.negative_sampling import (
    LightGCNOfficialSampler,
)


def save_json(
    path: Path,
    payload,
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
            payload,
            f,
            indent=2,
        )


def train_vbpr(
    model,
    data,
    output_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    lambda_theta: float,
    patience: int = 15,
):

    set_seed(seed)

    device = next(
        model.parameters()
    ).device

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Original VBPR uses SGD rather than Adam.
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
    )

    sampler = LightGCNOfficialSampler(
        n_users=data.n_users,
        n_items=data.n_items,
        train_items_by_user=
            data.train_items_by_user,
        seed=seed,
    )

    n_samples = len(
        data.train_df
    )

    best_ndcg20 = -np.inf
    best_epoch = -1
    no_improvement = 0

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

        (
            users_np,
            positive_np,
            negative_np,
        ) = sampler.sample_epoch(
            n_samples=n_samples
        )

        permutation = np.random.permutation(
            n_samples
        )

        users_np = users_np[
            permutation
        ]

        positive_np = positive_np[
            permutation
        ]

        negative_np = negative_np[
            permutation
        ]

        total_loss = 0.0
        total_rank = 0.0
        total_reg = 0.0
        n_batches = 0

        for start in range(
            0,
            n_samples,
            batch_size,
        ):

            end = min(
                start + batch_size,
                n_samples,
            )

            users = torch.as_tensor(
                users_np[start:end],
                dtype=torch.long,
                device=device,
            )

            positives = torch.as_tensor(
                positive_np[start:end],
                dtype=torch.long,
                device=device,
            )

            negatives = torch.as_tensor(
                negative_np[start:end],
                dtype=torch.long,
                device=device,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            (
                loss,
                ranking_loss,
                reg_loss,
            ) = model.bpr_loss(
                users=users,
                positive_items=positives,
                negative_items=negatives,
                lambda_theta=lambda_theta,
            )

            loss.backward()
            optimizer.step()

            total_loss += float(
                loss.item()
            )

            total_rank += float(
                ranking_loss.item()
            )

            total_reg += float(
                reg_loss.item()
            )

            n_batches += 1

        model.eval()

        with torch.no_grad():

            (
                user_embeddings,
                item_embeddings,
            ) = (
                model
                .full_ranking_embeddings()
            )

            metrics = (
                evaluate_full_ranking(
                    user_embeddings=
                        user_embeddings,

                    item_embeddings=
                        item_embeddings,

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

            **{
                f"val_{k}": v
                for k, v
                in metrics.items()
            },
        }

        history.append(record)

        print(
            f"epoch={epoch:03d} | "
            f"loss="
            f"{record['train_loss']:.6f} | "
            f"R10="
            f"{metrics['recall@10']:.6f} | "
            f"N10="
            f"{metrics['ndcg@10']:.6f} | "
            f"R20="
            f"{metrics['recall@20']:.6f} | "
            f"N20="
            f"{metrics['ndcg@20']:.6f} | "
            f"best={best_epoch}"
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
            no_improvement = 0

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
            no_improvement += 1

        save_json(
            output_dir
            / "training_history.json",
            {
                "history":
                    history
            },
        )

        if (
            no_improvement
            >= patience
        ):
            print(
                f"Early stopping at "
                f"epoch {epoch}."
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

        (
            users,
            items,
        ) = (
            model
            .full_ranking_embeddings()
        )

        final_metrics = (
            evaluate_full_ranking(
                user_embeddings=users,
                item_embeddings=items,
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

    results = {
        "model":
            "VBPR",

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
        results,
    )

    return results
