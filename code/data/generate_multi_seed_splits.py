"""Generate three independent stratified-split index files for paired
(data_seed, dino_seed) multi-seed runs.

This produces three JSON files with the same stratified layout but a different
per-class shuffle order, so each run sees a *different* 1K, 2K, ..., 64K subset
(100K is the full Tiny-ImageNet train set, so it is identical across the three
runs by construction).

Run once: `python data/generate_multi_seed_splits.py`
"""
import os

import numpy as np
from datasets import load_dataset

DATA_SEEDS = [42, 43, 44]
NUM_CLASSES = 200


def generate_one(seed: int, out_filename: str) -> None:
    print(f"--- seed={seed} -> {out_filename} ---")
    np.random.seed(seed)

    dataset = load_dataset("Maysee/tiny-imagenet")
    train_labels = np.array(dataset["train"]["label"])
    class_indices = {c: np.where(train_labels == c)[0] for c in range(NUM_CLASSES)}

    # Shuffle each class's indices independently.
    for c in range(NUM_CLASSES):
        np.random.shuffle(class_indices[c])

    # Interleave one image per class per round so that any prefix of size N
    # (N % num_classes == 0) is perfectly stratified.
    master_indices = []
    max_per_class = max(len(class_indices[c]) for c in range(NUM_CLASSES))
    for i in range(max_per_class):
        class_order = np.random.permutation(NUM_CLASSES)
        for c in class_order:
            if i < len(class_indices[c]):
                master_indices.append(int(class_indices[c][i]))

    import json
    with open(out_filename, "w") as f:
        json.dump(master_indices, f)
    print(f"  saved {len(master_indices)} indices")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for s in DATA_SEEDS:
        out = os.path.join(here, f"tiny_imagenet_shuffled_indices_seed{s}.json")
        generate_one(s, out)


if __name__ == "__main__":
    main()
