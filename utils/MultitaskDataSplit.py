"""Build target-disjoint paired DTA/DTI and DTA-only few-shot tasks."""

import random

from utils.ProteinESM import sequence_hash


def _get_dti_label(sample):
    labels = sample.y.reshape(-1)
    if labels.numel() < 2:
        raise ValueError("Each sample must contain y=[affinity, dti_label]")
    label = int(labels[1].item())
    if label not in (0, 1):
        raise ValueError("dti_label must be 0 or 1, got {}".format(label))
    return label


def group_samples_by_target(data_csv, encoded_dataset, protein_embeddings):
    if len(data_csv) != len(encoded_dataset):
        raise ValueError(
            "CSV and graph dataset sample counts differ: {} vs {}".format(
                len(data_csv), len(encoded_dataset)
            )
        )

    data_csv = data_csv.reset_index(drop=True)
    target_data = {}

    for target, group_frame in data_csv.groupby("target_sequence", sort=True):
        key = sequence_hash(target)
        if key not in protein_embeddings:
            raise KeyError("No ESM-2 embedding for target SHA-256: {}".format(key))
        protein_esm = protein_embeddings[key].float().reshape(1, -1)

        samples = []
        for csv_index in group_frame.index.tolist():
            sample = encoded_dataset[csv_index]
            sample.protein_esm = protein_esm
            sample.csv_index = int(csv_index)
            samples.append(sample)

        target_data[target] = samples

    return target_data


def split_target_keys(target_data, seed=168, train_ratio=0.8):
    targets = sorted(target_data.keys())
    rng = random.Random(seed)
    rng.shuffle(targets)

    train_size = int(len(targets) * train_ratio)
    valid_size = (len(targets) - train_size) // 2
    train_targets = targets[:train_size]
    valid_targets = targets[train_size:train_size + valid_size]
    test_targets = targets[train_size + valid_size:]

    assert set(train_targets).isdisjoint(valid_targets)
    assert set(train_targets).isdisjoint(test_targets)
    assert set(valid_targets).isdisjoint(test_targets)
    return train_targets, valid_targets, test_targets


def _samples_at(samples, indices):
    return [samples[index] for index in indices]


def _assert_task_integrity(task, sample_count):
    support_indices = set(task["support_indices"])
    query_indices = set(task["query_indices"])
    if support_indices & query_indices:
        raise RuntimeError("A task contains samples in both support and query")
    if support_indices | query_indices != set(range(sample_count)):
        raise RuntimeError("Task support/query do not cover all target samples")

    dta_support = set(task["dta"]["support_indices"])
    dta_query = set(task["dta"]["query_indices"])
    if len(dta_support) != len(task["dta"]["nominal_support_indices"]):
        raise RuntimeError("DTA support contains samples outside nominal DTA support")
    if dta_support != set(task["dta"]["nominal_support_indices"]):
        raise RuntimeError("DTA support must equal nominal DTA support")
    if not dta_support.issubset(support_indices):
        raise RuntimeError("DTA support is not contained in support_union")
    if dta_query != query_indices:
        raise RuntimeError("DTA query must exclude every support sample")

    if task["paired"]:
        dti_support = set(task["dti"]["support_indices"])
        dti_query = set(task["dti"]["query_indices"])
        if not dti_support.issubset(support_indices):
            raise RuntimeError("DTI support is not contained in support_union")
        if not dti_query.issubset(query_indices):
            raise RuntimeError("DTI query is not contained in query_union")
        if dti_support & dti_query:
            raise RuntimeError("DTI support and query overlap")


def build_target_task(samples, dta_shot, dti_shot, dti_query_per_class, rng):
    sample_count = len(samples)
    if sample_count <= dta_shot:
        return None

    all_indices = list(range(sample_count))
    positive = [i for i, sample in enumerate(samples) if _get_dti_label(sample) == 1]
    negative = [i for i, sample in enumerate(samples) if _get_dti_label(sample) == 0]
    positive = positive.copy()
    negative = negative.copy()
    rng.shuffle(positive)
    rng.shuffle(negative)

    minimum_per_class = dti_shot + dti_query_per_class
    paired = len(positive) >= minimum_per_class and len(negative) >= minimum_per_class

    if paired:
        # Reserve balanced DTI query first. No support may use these samples.
        dti_query_indices = (
            positive[:dti_query_per_class]
            + negative[:dti_query_per_class]
        )
        reserved_query = set(dti_query_indices)
        available_positive = [i for i in positive if i not in reserved_query]
        available_negative = [i for i in negative if i not in reserved_query]
        dti_support_indices = (
            available_positive[:dti_shot]
            + available_negative[:dti_shot]
        )

        dta_candidates = [i for i in all_indices if i not in reserved_query]
        if len(dta_candidates) < dta_shot:
            paired = False

    if paired:
        nominal_dta_support = rng.sample(dta_candidates, dta_shot)

        # Keep DTA supervision strictly at dta_shot samples. DTI support may
        # overlap with it, but DTI-only support samples never receive an
        # affinity loss. The union is used only to keep all support samples out
        # of both query sets and prevent shared-encoder leakage.
        support_indices = sorted(set(nominal_dta_support) | set(dti_support_indices))
        query_indices = [i for i in all_indices if i not in set(support_indices)]

        if not query_indices or not set(dti_query_indices).issubset(query_indices):
            paired = False

    if not paired:
        shuffled = all_indices.copy()
        rng.shuffle(shuffled)
        nominal_dta_support = shuffled[:dta_shot]
        support_indices = sorted(nominal_dta_support)
        query_indices = [i for i in all_indices if i not in set(support_indices)]

        task = {
            "paired": False,
            "support_indices": support_indices,
            "query_indices": query_indices,
            "dta": {
                "nominal_support_indices": nominal_dta_support,
                "support_indices": nominal_dta_support,
                "query_indices": query_indices,
                "support": _samples_at(samples, nominal_dta_support),
                "query": _samples_at(samples, query_indices),
            },
            "dti": None,
        }
        _assert_task_integrity(task, sample_count)
        return task

    task = {
        "paired": True,
        "support_indices": support_indices,
        "query_indices": query_indices,
        "dta": {
            "nominal_support_indices": nominal_dta_support,
            "support_indices": nominal_dta_support,
            "query_indices": query_indices,
            "support": _samples_at(samples, nominal_dta_support),
            "query": _samples_at(samples, query_indices),
        },
        "dti": {
            "support_indices": dti_support_indices,
            "query_indices": dti_query_indices,
            "support": _samples_at(samples, dti_support_indices),
            "query": _samples_at(samples, dti_query_indices),
        },
    }
    _assert_task_integrity(task, sample_count)
    return task


def build_multitask_data(
    data_csv,
    encoded_dataset,
    protein_embeddings,
    dta_shot=10,
    dti_shot=3,
    dti_query_per_class=3,
    seed=168,
):
    target_data = group_samples_by_target(
        data_csv, encoded_dataset, protein_embeddings
    )
    original_train, original_valid, original_test = split_target_keys(
        target_data, seed=seed, train_ratio=0.8
    )
    split_mapping = {
        "train": original_train,
        "valid": original_valid,
        "test": original_test,
    }

    task_data = {}
    paired_targets = {"train": [], "valid": [], "test": []}
    dta_only_targets = {"train": [], "valid": [], "test": []}
    excluded_targets = {"train": [], "valid": [], "test": []}
    task_rng = random.Random(seed + 1000)

    for split_name, targets in split_mapping.items():
        for target in targets:
            task = build_target_task(
                samples=target_data[target],
                dta_shot=dta_shot,
                dti_shot=dti_shot,
                dti_query_per_class=dti_query_per_class,
                rng=task_rng,
            )
            if task is None:
                excluded_targets[split_name].append(target)
                continue

            task_data[target] = task
            if task["paired"]:
                paired_targets[split_name].append(target)
            else:
                dta_only_targets[split_name].append(target)

    print("\nOriginal target split:")
    print("Train:", len(original_train))
    print("Valid:", len(original_valid))
    print("Test:", len(original_test))

    print("\nPaired DTA-DTI tasks:")
    print("Train:", len(paired_targets["train"]))
    print("Valid:", len(paired_targets["valid"]))
    print("Test:", len(paired_targets["test"]))

    print("\nStored DTA-only tasks:")
    print("Train:", len(dta_only_targets["train"]))
    print("Valid:", len(dta_only_targets["valid"]))
    print("Test:", len(dta_only_targets["test"]))

    print("\nExcluded targets (not enough samples for DTA support/query):")
    print("Train:", len(excluded_targets["train"]))
    print("Valid:", len(excluded_targets["valid"]))
    print("Test:", len(excluded_targets["test"]))

    return (
        task_data,
        paired_targets["train"],
        paired_targets["valid"],
        paired_targets["test"],
        dta_only_targets,
    )
