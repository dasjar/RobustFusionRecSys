from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.evaluation.full_ranking import evaluate_full_ranking
from src.training.lightgcn_trainer import set_seed
from src.training.negative_sampling import LightGCNOfficialSampler


def save_json(path: Path, payload):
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


def train_cavlf_graph(
    model,
    user_item_graph,
    item_graph,
    data,
    output_dir: Path,
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 2048,
    learning_rate: float = 1e-3,
    reg_weight: float = 1e-4,
    patience: int = 20,
    eval_every: int = 1,
    ks=(10, 20),
    evaluate_test: bool = False,
):

    set_seed(seed)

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

    best_val_ndcg20 = float("-inf")
    best_epoch = 0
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
            sampled_users,
            sampled_positive_items,
            sampled_negative_items,
        ) = sampler.sample_epoch(
            n_samples=n_train_samples
        )

        permutation = np.random.permutation(
            n_train_samples
        )

        sampled_users = sampled_users[
            permutation
        ]

        sampled_positive_items = (
            sampled_positive_items[
                permutation
            ]
        )

        sampled_negative_items = (
            sampled_negative_items[
                permutation
            ]
        )

        total_loss = 0.0
        total_ranking = 0.0
        total_reg = 0.0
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

            users = torch.as_tensor(
                sampled_users[start:end],
                dtype=torch.long,
                device=device,
            )

            positive_items = torch.as_tensor(
                sampled_positive_items[
                    start:end
                ],
                dtype=torch.long,
                device=device,
            )

            negative_items = torch.as_tensor(
                sampled_negative_items[
                    start:end
                ],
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
                user_item_graph=user_item_graph,
                item_graph=item_graph,
                users=users,
                positive_items=positive_items,
                negative_items=negative_items,
                reg_weight=reg_weight,
            )

            loss.backward()
            optimizer.step()

            total_loss += float(
                loss.item()
            )

            total_ranking += float(
                ranking_loss.item()
            )

            total_reg += float(
                reg_loss.item()
            )

            n_batches += 1

        record = {
            "epoch":
                epoch,
            "train_loss":
                total_loss / n_batches,
            "ranking_loss":
                total_ranking / n_batches,
            "reg_loss":
                total_reg / n_batches,
        }

        if epoch % eval_every == 0:

            model.eval()

            with torch.no_grad():

                (
                    user_embeddings,
                    item_embeddings,
                ) = model.get_all_embeddings(
                    user_item_graph=
                        user_item_graph,
                    item_graph=
                        item_graph,
                )

                val_metrics = evaluate_full_ranking(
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
                    ks=ks,
                )

                components = (
                    model
                    .get_all_embeddings_with_components(
                        user_item_graph=
                            user_item_graph,
                        item_graph=
                            item_graph,
                    )
                )

                collaborative_norm = (
                    components[
                        "collaborative_items"
                    ]
                    .norm(dim=1)
                    .mean()
                    .item()
                )

                semantic_norm = (
                    components[
                        "semantic_items"
                    ]
                    .norm(dim=1)
                    .mean()
                    .item()
                )

            record.update(
                {
                    f"val_{key}": value
                    for key, value
                    in val_metrics.items()
                }
            )

            record[
                "collaborative_mean_norm"
            ] = collaborative_norm

            record[
                "semantic_mean_norm"
            ] = semantic_norm

            record[
                "semantic_collaborative_ratio"
            ] = (
                semantic_norm
                / collaborative_norm
            )

            val_ndcg20 = val_metrics[
                "ndcg@20"
            ]

            if val_ndcg20 > best_val_ndcg20:

                best_val_ndcg20 = val_ndcg20
                best_epoch = epoch
                epochs_without_improvement = 0

                torch.save(
                    {
                        "epoch": epoch,
                        "seed": seed,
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
                f"epoch={epoch:03d} | "
                f"loss={record['train_loss']:.6f} | "
                f"R10={val_metrics['recall@10']:.6f} | "
                f"N10={val_metrics['ndcg@10']:.6f} | "
                f"R20={val_metrics['recall@20']:.6f} | "
                f"N20={val_metrics['ndcg@20']:.6f} | "
                f"sem/q="
                f"{record['semantic_collaborative_ratio']:.4f} | "
                f"best={best_epoch}"
            )

        history.append(record)

        save_json(
            output_dir
            / "training_history.json",
            {
                "history": history
            },
        )

        if (
            epoch % eval_every == 0
            and epochs_without_improvement
            >= patience
        ):
            print(
                f"Early stopping at epoch {epoch}."
            )
            break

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
        ) = model.get_all_embeddings(
            user_item_graph=user_item_graph,
            item_graph=item_graph,
        )

        val_metrics = evaluate_full_ranking(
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
            ks=ks,
        )

        components = (
            model
            .get_all_embeddings_with_components(
                user_item_graph=
                    user_item_graph,
                item_graph=
                    item_graph,
            )
        )

        collaborative_norm = (
            components[
                "collaborative_items"
            ]
            .norm(dim=1)
            .mean()
            .item()
        )

        semantic_norm = (
            components[
                "semantic_items"
            ]
            .norm(dim=1)
            .mean()
            .item()
        )

    results = {
        "model":
            "CAVLFGraph",
        "seed":
            seed,
        "best_epoch":
            best_epoch,
        "validation":
            val_metrics,
        "collaborative_mean_norm":
            collaborative_norm,
        "semantic_mean_norm":
            semantic_norm,
        "semantic_collaborative_ratio":
            semantic_norm
            / collaborative_norm,
        "test_evaluated":
            bool(
                evaluate_test
            ),
        "elapsed_seconds":
            time.time()
            - start_time,
    }

    save_json(
        output_dir
        / "final_results.json",
        results,
    )

    return results
