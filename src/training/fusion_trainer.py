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


def evaluate_model(
    model,
    user_item_graph,
    visual_graph,
    text_graph,
    fused_graph,
    data,
    ks=(10, 20),
):

    components = model.get_components(
        user_item_graph=
            user_item_graph,
        visual_graph=
            visual_graph,
        text_graph=
            text_graph,
        fused_graph=
            fused_graph,
    )

    users = components[
        "users"
    ]

    if model.strategy != "late_fusion":

        items = components[
            "final_items"
        ]

        return evaluate_full_ranking(
            user_embeddings=users,
            item_embeddings=items,
            exclude_items_by_user=
                data.train_items_by_user,
            eval_user_idx=
                data.val_user_idx,
            eval_item_idx=
                data.val_item_idx,
            ks=ks,
        )

    # Late score fusion cannot be represented by
    # one item embedding because ranking scores are
    # averaged after separate visual/text scoring.
    #
    # Since both branches share the same user vector,
    # averaging the two dot products is mathematically
    # equivalent to averaging the final item vectors.
    items = (
        components[
            "visual_final_items"
        ]
        +
        components[
            "text_final_items"
        ]
    ) / 2.0

    return evaluate_full_ranking(
        user_embeddings=users,
        item_embeddings=items,
        exclude_items_by_user=
            data.train_items_by_user,
        eval_user_idx=
            data.val_user_idx,
        eval_item_idx=
            data.val_item_idx,
        ks=ks,
    )


def train_fusion_model(
    model,
    user_item_graph,
    visual_graph,
    text_graph,
    fused_graph,
    data,
    output_dir: Path,
    seed: int,
    epochs: int = 100,
    batch_size: int = 2048,
    learning_rate: float = 1e-3,
    reg_weight: float = 1e-4,
    patience: int = 20,
    eval_every: int = 1,
    ks=(10, 20),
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
        train_items_by_user=
            data.train_items_by_user,
        seed=seed,
    )

    n_train_samples = len(
        data.train_df
    )

    best_val_ndcg20 = float(
        "-inf"
    )

    best_epoch = -1
    no_improvement = 0

    checkpoint_path = (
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
            sampled_users,
            sampled_positive_items,
            sampled_negative_items,
        ) = sampler.sample_epoch(
            n_samples=n_train_samples
        )

        permutation = np.random.permutation(
            n_train_samples
        )

        sampled_users = (
            sampled_users[
                permutation
            ]
        )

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

        epoch_loss = 0.0
        epoch_rank = 0.0
        epoch_reg = 0.0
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
                sampled_users[
                    start:end
                ],
                dtype=torch.long,
                device=device,
            )

            positive_items = (
                torch.as_tensor(
                    sampled_positive_items[
                        start:end
                    ],
                    dtype=torch.long,
                    device=device,
                )
            )

            negative_items = (
                torch.as_tensor(
                    sampled_negative_items[
                        start:end
                    ],
                    dtype=torch.long,
                    device=device,
                )
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            (
                loss,
                ranking_loss,
                reg_loss,
            ) = model.bpr_loss_fusion(
                user_item_graph=
                    user_item_graph,
                visual_graph=
                    visual_graph,
                text_graph=
                    text_graph,
                fused_graph=
                    fused_graph,
                users=users,
                positive_items=
                    positive_items,
                negative_items=
                    negative_items,
                reg_weight=
                    reg_weight,
            )

            loss.backward()
            optimizer.step()

            epoch_loss += float(
                loss.item()
            )

            epoch_rank += float(
                ranking_loss.item()
            )

            epoch_reg += float(
                reg_loss.item()
            )

            n_batches += 1

        record = {
            "epoch":
                epoch,

            "train_loss":
                epoch_loss
                / n_batches,

            "ranking_loss":
                epoch_rank
                / n_batches,

            "reg_loss":
                epoch_reg
                / n_batches,
        }

        if (
            epoch
            % eval_every
            == 0
        ):

            model.eval()

            with torch.no_grad():

                metrics = evaluate_model(
                    model=model,
                    user_item_graph=
                        user_item_graph,
                    visual_graph=
                        visual_graph,
                    text_graph=
                        text_graph,
                    fused_graph=
                        fused_graph,
                    data=data,
                    ks=ks,
                )

            record.update(
                {
                    f"val_{k}": v
                    for k, v
                    in metrics.items()
                }
            )

            value = metrics[
                "ndcg@20"
            ]

            if (
                value
                > best_val_ndcg20
            ):

                best_val_ndcg20 = value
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
                    checkpoint_path,
                )

            else:
                no_improvement += 1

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
            epoch % eval_every == 0
            and no_improvement
            >= patience
        ):
            print(
                f"Early stopping "
                f"at epoch {epoch}."
            )
            break

    if not checkpoint_path.exists():
        raise RuntimeError(
            "No best checkpoint saved."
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

        final_metrics = evaluate_model(
            model=model,
            user_item_graph=
                user_item_graph,
            visual_graph=
                visual_graph,
            text_graph=
                text_graph,
            fused_graph=
                fused_graph,
            data=data,
            ks=ks,
        )

    elapsed_seconds = (
        time.time()
        - start_time
    )

    results = {
        "model":
            "ControlledFusionModel",

        "strategy":
            model.strategy,

        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "validation":
            final_metrics,

        "elapsed_seconds":
            elapsed_seconds,
    }

    save_json(
        output_dir
        / "final_results.json",
        results,
    )

    return results
