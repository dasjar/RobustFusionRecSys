from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from src.evaluation.full_ranking import (
    build_items_by_user,
    evaluate_full_ranking,
    merge_user_histories,
)

from src.training.negative_sampling import (
    LightGCNOfficialSampler,
)


def set_seed(
    seed: int,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )


def save_json(
    path: Path,
    payload: Dict,
) -> None:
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


def train_lightgcn(
    model,
    normalized_graph,
    data,
    output_dir: Path,
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 2048,
    learning_rate: float = 1e-3,
    reg_weight: float = 1e-4,
    patience: int = 10,
    eval_every: int = 1,
    ks=(10, 20),
    evaluate_test: bool = False,
) -> Dict:

    set_seed(
        seed
    )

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

    sampler = LightGCNOfficialSampler(
        n_users=data.n_users,
        n_items=data.n_items,
        train_items_by_user=data.train_items_by_user,
        seed=seed,
    )

    n_train_samples = len(
        data.train_df
    )

    validation_items_by_user = (
        build_items_by_user(
            data.val_user_idx,
            data.val_item_idx,
        )
    )

    test_exclusion_history = (
        merge_user_histories(
            data.train_items_by_user,
            validation_items_by_user,
        )
    )

    best_val_ndcg = -np.inf
    best_epoch = -1

    epochs_without_improvement = 0

    history = []

    checkpoint_path = (
        output_dir
        / "best_model.pt"
    )

    start_time = time.time()

    for epoch in range(
        1,
        epochs + 1,
    ):

        model.train()

        (
            epoch_users,
            epoch_positive_items,
            epoch_negative_items,
        ) = sampler.sample_epoch(
            n_samples=n_train_samples
        )

        permutation = np.random.permutation(
            n_train_samples
        )

        epoch_users = epoch_users[
            permutation
        ]

        epoch_positive_items = (
            epoch_positive_items[
                permutation
            ]
        )

        epoch_negative_items = (
            epoch_negative_items[
                permutation
            ]
        )

        epoch_total_loss = 0.0
        epoch_ranking_loss = 0.0
        epoch_reg_loss = 0.0

        n_batches = 0

        for start in range(
            0,
            n_train_samples,
            batch_size,
        ):

            end = min(
                start + batch_size,
                n_train_samples,
            )

            users_np = epoch_users[
                start:end
            ]

            positive_np = (
                epoch_positive_items[
                    start:end
                ]
            )

            negative_np = (
                epoch_negative_items[
                    start:end
                ]
            )

            users = torch.tensor(
                users_np,
                dtype=torch.long,
                device=device,
            )

            positives = torch.tensor(
                positive_np,
                dtype=torch.long,
                device=device,
            )

            negatives = torch.tensor(
                negative_np,
                dtype=torch.long,
                device=device,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            (
                user_embeddings,
                item_embeddings,
            ) = model.propagate(
                normalized_graph
            )

            (
                loss,
                ranking_loss,
                reg_loss,
            ) = model.bpr_loss(
                user_idx=users,
                positive_item_idx=positives,
                negative_item_idx=negatives,
                user_embeddings=user_embeddings,
                item_embeddings=item_embeddings,
                reg_weight=reg_weight,
            )

            loss.backward()

            optimizer.step()

            epoch_total_loss += float(
                loss.item()
            )

            epoch_ranking_loss += float(
                ranking_loss.item()
            )

            epoch_reg_loss += float(
                reg_loss.item()
            )

            n_batches += 1

        record = {
            "epoch": epoch,

            "train_loss": (
                epoch_total_loss
                / n_batches
            ),

            "ranking_loss": (
                epoch_ranking_loss
                / n_batches
            ),

            "reg_loss": (
                epoch_reg_loss
                / n_batches
            ),

            "n_sampled_triples":
                n_train_samples,

            "sampling":
                "official_lightgcn_uniform_user",
        }

        should_evaluate = (
            epoch % eval_every
            == 0
        )

        if should_evaluate:

            model.eval()

            with torch.no_grad():

                (
                    user_embeddings,
                    item_embeddings,
                ) = model.propagate(
                    normalized_graph
                )

                val_metrics = (
                    evaluate_full_ranking(
                        user_embeddings=user_embeddings,
                        item_embeddings=item_embeddings,
                        exclude_items_by_user=data.train_items_by_user,
                        eval_user_idx=data.val_user_idx,
                        eval_item_idx=data.val_item_idx,
                        ks=ks,
                    )
                )

            for key, value in (
                val_metrics.items()
            ):
                record[
                    f"val_{key}"
                ] = value

            val_ndcg = (
                val_metrics[
                    "ndcg@20"
                ]
            )

            improved = (
                val_ndcg
                > best_val_ndcg
            )

            if improved:

                best_val_ndcg = (
                    val_ndcg
                )

                best_epoch = (
                    epoch
                )

                epochs_without_improvement = 0

                torch.save(
                    {
                        "epoch":
                            epoch,

                        "seed":
                            seed,

                        "sampling":
                            "official_lightgcn_uniform_user",

                        "batch_size":
                            batch_size,

                        "model_state_dict":
                            model.state_dict(),

                        "optimizer_state_dict":
                            optimizer.state_dict(),

                        "val_metrics":
                            val_metrics,
                    },
                    checkpoint_path,
                )

            else:

                epochs_without_improvement += 1

            print(
                f"Epoch {epoch:03d} | "
                f"loss={record['train_loss']:.6f} | "
                f"val_R@20="
                f"{val_metrics['recall@20']:.6f} | "
                f"val_N@20="
                f"{val_metrics['ndcg@20']:.6f} | "
                f"best_epoch={best_epoch}"
            )

        history.append(
            record
        )

        save_json(
            output_dir
            / "training_history.json",
            {
                "history":
                    history
            },
        )

        if (
            should_evaluate
            and
            epochs_without_improvement
            >= patience
        ):

            print(
                f"Early stopping at "
                f"epoch {epoch}."
            )

            break

    if not checkpoint_path.exists():
        raise RuntimeError(
            "No checkpoint was saved."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    with torch.no_grad():

        (
            user_embeddings,
            item_embeddings,
        ) = model.propagate(
            normalized_graph
        )

        final_val_metrics = (
            evaluate_full_ranking(
                user_embeddings=user_embeddings,
                item_embeddings=item_embeddings,
                exclude_items_by_user=data.train_items_by_user,
                eval_user_idx=data.val_user_idx,
                eval_item_idx=data.val_item_idx,
                ks=ks,
            )
        )

    elapsed_seconds = (
        time.time()
        - start_time
    )

    results = {
        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "best_validation_ndcg@20":
            best_val_ndcg,

        "validation":
            final_val_metrics,

        "elapsed_seconds":
            elapsed_seconds,

        "test_evaluated":
            bool(
                evaluate_test
            ),

        "sampling":
            "official_lightgcn_uniform_user",

        "batch_size":
            batch_size,
    }

    if evaluate_test:

        with torch.no_grad():

            test_metrics = (
                evaluate_full_ranking(
                    user_embeddings=user_embeddings,
                    item_embeddings=item_embeddings,
                    exclude_items_by_user=test_exclusion_history,
                    eval_user_idx=data.test_user_idx,
                    eval_item_idx=data.test_item_idx,
                    ks=ks,
                )
            )

        results[
            "test"
        ] = test_metrics

    save_json(
        output_dir
        / "final_results.json",
        results,
    )

    return results
