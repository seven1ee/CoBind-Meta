"""Build independent target-disjoint DTA and DTI few-shot tasks."""

import random

from utils.ProteinESM import normalize_sequence, sequence_hash


def _group_by_sequence(frame, dataset, embeddings):
    if len(frame) != len(dataset):
        raise ValueError("CSV/PyG sample count mismatch: {} vs {}".format(
            len(frame), len(dataset)))
    frame = frame.reset_index(drop=True).copy()
    frame["normalized_target_sequence"] = frame["target_sequence"].map(
        normalize_sequence)
    if (frame["normalized_target_sequence"] == "").any():
        raise ValueError("Dataset contains an empty normalized target sequence")
    grouped = {}
    for sequence, rows in frame.groupby("normalized_target_sequence", sort=True):
        key = sequence_hash(sequence)
        if key not in embeddings:
            raise KeyError("Missing ESM-2 embedding for target {}".format(key))
        protein_esm = embeddings[key].float().reshape(1, -1)
        samples = []
        for row_index in rows.index.tolist():
            sample = dataset[row_index]
            sample.protein_esm = protein_esm
            sample.csv_index = int(row_index)
            samples.append(sample)
        grouped[sequence] = samples
    return grouped


def _split_targets(targets, seed):
    targets = sorted(targets)
    random.Random(seed).shuffle(targets)
    train_size = int(len(targets) * 0.8)
    valid_size = (len(targets) - train_size) // 2
    return {
        "train": targets[:train_size],
        "valid": targets[train_size:train_size + valid_size],
        "test": targets[train_size + valid_size:],
    }


def _finalize(tasks, original_split):
    usable = {
        name: [target for target in targets if target in tasks]
        for name, targets in original_split.items()
    }
    excluded = {
        name: len(targets) - len(usable[name])
        for name, targets in original_split.items()
    }
    train, valid, test = (set(usable[name]) for name in ("train", "valid", "test"))
    if train & valid or train & test or valid & test:
        raise RuntimeError("Target leakage across train/valid/test splits")
    for target, task in tasks.items():
        support = {int(sample.csv_index) for sample in task["support"]}
        query = {int(sample.csv_index) for sample in task["query"]}
        if support & query:
            raise RuntimeError("Support/query overlap for target {}".format(target))
    return tasks, usable, excluded


def build_dta_tasks(frame, dataset, embeddings, support_size=10, seed=168,
                    min_query_size=20, train_query_size=20):
    grouped = _group_by_sequence(frame, dataset, embeddings)
    original = _split_targets(grouped, seed)
    rng = random.Random(seed + 1000)
    tasks = {}
    for target, samples in grouped.items():
        if len(samples) < support_size + min_query_size:
            continue
        indices = list(range(len(samples)))
        rng.shuffle(indices)
        support_indices = indices[:support_size]
        query_indices = indices[support_size:]
        policy = ("dynamic_capped" if target in original["train"]
                  else "dynamic_support_all_remaining")
        tasks[target] = {
            "support": [samples[index] for index in support_indices],
            "query": [samples[index] for index in query_indices],
            "pool": samples,
            "support_size": support_size,
            "query_size": train_query_size,
            "episode_policy": policy,
            "kind": "dta",
        }
    return _finalize(tasks, original)


def build_dti_tasks(frame, dataset, embeddings, shot=5,
                    query_per_class=10, seed=168,
                    train_query_per_class=10,
                    hop_negative_scope="train_only"):
    """Build DTI tasks with a configurable synthetic hop-negative scope.

    ZeroBind marks its network-derived negatives with
    ``binding_type == "created"``. By default they are training augmentation;
    ``hop_negative_scope="all"`` reproduces the earlier protocol that also
    allowed them in validation and test support/query pools.
    """
    if hop_negative_scope not in ("train_only", "all"):
        raise ValueError("Unknown hop_negative_scope: {}".format(
            hop_negative_scope))
    if "binding_type" not in frame.columns:
        raise ValueError(
            "DTI CSV must contain binding_type so hop negatives can be "
            "restricted to meta-training")
    grouped = _group_by_sequence(frame, dataset, embeddings)
    original = _split_targets(grouped, seed)
    split_for_target = {
        target: split_name
        for split_name, targets in original.items()
        for target in targets
    }
    aligned_frame = frame.reset_index(drop=True)
    hop_negative_indices = set(aligned_frame.index[
        aligned_frame["binding_type"].astype(str).str.strip().str.lower()
        == "created"
    ].tolist())
    invalid_hop_labels = aligned_frame.loc[
        sorted(hop_negative_indices), "dti_label"
    ].astype(int)
    if (invalid_hop_labels != 0).any():
        raise ValueError(
            "Rows with binding_type=created must be hop negative samples "
            "with dti_label=0")
    rng = random.Random(seed + 2000)
    tasks = {}
    required = shot + query_per_class
    removed_hop = {"valid": 0, "test": 0}
    for target, samples in grouped.items():
        split_name = split_for_target[target]
        if hop_negative_scope == "train_only" and split_name != "train":
            before = len(samples)
            samples = [
                sample for sample in samples
                if int(sample.csv_index) not in hop_negative_indices
            ]
            removed_hop[split_name] += before - len(samples)
        positive = [index for index, sample in enumerate(samples)
                    if int(sample.y.reshape(-1)[0].item()) == 1]
        negative = [index for index, sample in enumerate(samples)
                    if int(sample.y.reshape(-1)[0].item()) == 0]
        rng.shuffle(positive)
        rng.shuffle(negative)
        if len(positive) < required or len(negative) < required:
            continue
        support_indices = positive[:shot] + negative[:shot]
        positive_query = positive[shot:]
        negative_query = negative[shot:]
        policy = ("dynamic_balanced_capped" if split_name == "train"
                  else "dynamic_support_all_remaining")
        query_indices = positive_query + negative_query
        if set(support_indices) & set(query_indices):
            raise RuntimeError("DTI support/query overlap")
        tasks[target] = {
            "support": [samples[index] for index in support_indices],
            "query": [samples[index] for index in query_indices],
            "positive_pool": [samples[index] for index in positive],
            "negative_pool": [samples[index] for index in negative],
            "shot": shot,
            "query_per_class": train_query_per_class,
            "episode_policy": policy,
            "hop_negative_policy": (
                "all_splits" if hop_negative_scope == "all"
                else ("training_augmentation" if split_name == "train"
                      else "measured_only")),
            "kind": "dti",
        }
    hop_count_by_split = {
        split_name: sum(
            1 for target in original[split_name] for sample in grouped[target]
            if int(sample.csv_index) in hop_negative_indices)
        for split_name in ("train", "valid", "test")
    }
    if hop_negative_scope == "train_only":
        print(
            "DTI hop-negative policy: train keeps {} created rows; "
            "valid/test removed {}/{} before eligibility (total={})".format(
                hop_count_by_split["train"], removed_hop["valid"],
                removed_hop["test"], len(hop_negative_indices)))
    else:
        print(
            "DTI hop-negative policy: all splits keep created rows "
            "(train/valid/test={}/{}/{}; total={})".format(
                hop_count_by_split["train"], hop_count_by_split["valid"],
                hop_count_by_split["test"], len(hop_negative_indices)))
    return _finalize(tasks, original)
