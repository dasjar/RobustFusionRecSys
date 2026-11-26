from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data.recommendation_dataset import (
    load_recommendation_data,
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    ROOT / "configs/final_benchmark.json"
)

OUTPUT_ROOT = (
    ROOT
    / "data/processed/final_benchmarks/"
    "corruption_manifests"
)


def make_nested_manifest(
    n_items: int,
    corruption_seed: int,
):
    """
    Creates one random ordering of items.

    5% is a subset of 10%
    10% is a subset of 15%
    15% is a subset of 20%

    Replacement item assignments are also fixed
    once per seed so that a corrupted item keeps
    the same replacement at all larger noise levels.
    """

    rng = np.random.default_rng(
        corruption_seed
    )

    permutation = rng.permutation(
        n_items
    )

    replacements = rng.integers(
        low=0,
        high=n_items,
        size=n_items,
    )

    # Ensure an item is never replaced
    # by its own feature vector.
    same = (
        replacements
        == np.arange(n_items)
    )

    replacements[same] = (
        replacements[same] + 1
    ) % n_items

    return (
        permutation.astype(np.int64),
        replacements.astype(np.int64),
    )


def build_level(
    permutation,
    replacements,
    n_items,
    level_pct,
):
    if level_pct == 0:
        selected = np.empty(
            0,
            dtype=np.int64,
        )
    else:
        count = int(
            round(
                n_items
                * level_pct
                / 100.0
            )
        )

        selected = permutation[
            :count
        ]

    replacement = replacements[
        selected
    ]

    return {
        "noise_pct":
            int(level_pct),

        "n_corrupted":
            int(len(selected)),

        "corrupted_item_indices":
            selected.tolist(),

        "replacement_item_indices":
            replacement.tolist(),
    }


def verify_nested(levels):
    previous = set()

    for level in levels:

        current = set(
            level[
                "corrupted_item_indices"
            ]
        )

        if not previous.issubset(
            current
        ):
            raise RuntimeError(
                "Corruption sets are not nested."
            )

        previous = current


def main():

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        config = json.load(f)

    for dataset in config[
        "datasets"
    ]:

        print()
        print("=" * 72)
        print("DATASET:", dataset)
        print("=" * 72)

        data = load_recommendation_data(
            project_root=ROOT,
            dataset=dataset,
            save_mapping_files=False,
        )

        n_items = int(
            data.n_items
        )

        print(
            "Items:",
            n_items,
        )

        for replicate in config[
            "replicates"
        ]:

            corruption_seed = int(
                replicate[
                    "corruption_seed"
                ]
            )

            replicate_id = int(
                replicate[
                    "replicate"
                ]
            )

            for modality_offset, modality in enumerate(
                config[
                    "corruption_modalities"
                ]
            ):

                # Separate deterministic permutation
                # for image and text corruption.
                effective_seed = (
                    corruption_seed
                    + modality_offset * 100000
                )

                (
                    permutation,
                    replacements,
                ) = make_nested_manifest(
                    n_items=n_items,
                    corruption_seed=
                        effective_seed,
                )

                levels = []

                for noise_pct in config[
                    "noise_levels"
                ]:

                    levels.append(
                        build_level(
                            permutation=
                                permutation,

                            replacements=
                                replacements,

                            n_items=
                                n_items,

                            level_pct=
                                noise_pct,
                        )
                    )

                verify_nested(
                    levels
                )

                payload = {
                    "dataset":
                        dataset,

                    "n_items":
                        n_items,

                    "replicate":
                        replicate_id,

                    "base_corruption_seed":
                        corruption_seed,

                    "effective_corruption_seed":
                        effective_seed,

                    "modality":
                        modality,

                    "corruption_type":
                        config[
                            "corruption"
                        ][
                            "type"
                        ],

                    "nested_levels":
                        True,

                    "levels":
                        levels,
                }

                output_dir = (
                    OUTPUT_ROOT
                    / dataset
                    / f"replicate_{replicate_id:02d}"
                )

                output_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                output_path = (
                    output_dir
                    / f"{modality}.json"
                )

                with open(
                    output_path,
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(
                        payload,
                        f,
                        indent=2,
                    )

                counts = {
                    level["noise_pct"]:
                        level["n_corrupted"]
                    for level in levels
                }

                print(
                    f"rep={replicate_id} "
                    f"modality={modality} "
                    f"seed={effective_seed} "
                    f"counts={counts}"
                )

    print()
    print(
        "All corruption manifests created."
    )


if __name__ == "__main__":
    main()
