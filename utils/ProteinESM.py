"""Load and validate offline ESM-2 protein embeddings."""

import hashlib
import os

import torch


def normalize_sequence(sequence):
    return "".join(str(sequence).split()).upper()


def sequence_hash(sequence):
    normalized = normalize_sequence(sequence)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_and_validate_esm_cache(cache_path, target_sequences, expected_dim=1280):
    if not os.path.isfile(cache_path):
        raise FileNotFoundError("ESM-2 cache does not exist: {}".format(cache_path))

    cache = torch.load(cache_path, map_location="cpu")
    if not isinstance(cache, dict):
        raise TypeError("ESM-2 cache must be a dictionary")

    required_keys = {"model_name", "embedding_dim", "sequence_to_embedding"}
    missing_keys = required_keys - set(cache.keys())
    if missing_keys:
        raise ValueError("ESM-2 cache is missing keys: {}".format(sorted(missing_keys)))

    embedding_dim = int(cache["embedding_dim"])
    if embedding_dim != expected_dim:
        raise ValueError(
            "Expected ESM embedding dimension {}, got {}".format(
                expected_dim, embedding_dim
            )
        )

    embeddings = cache["sequence_to_embedding"]
    if not isinstance(embeddings, dict) or not embeddings:
        raise ValueError("sequence_to_embedding must be a non-empty dictionary")

    normalized_targets = sorted({normalize_sequence(seq) for seq in target_sequences})
    if not normalized_targets or "" in normalized_targets:
        raise ValueError("Dataset contains an empty target_sequence")

    missing_targets = []
    for sequence in normalized_targets:
        key = sequence_hash(sequence)
        if key not in embeddings:
            missing_targets.append(sequence)

    if missing_targets:
        examples = [sequence_hash(seq) for seq in missing_targets[:5]]
        raise ValueError(
            "ESM-2 cache is missing {} of {} dataset targets. "
            "First missing SHA-256 values: {}".format(
                len(missing_targets), len(normalized_targets), examples
            )
        )

    invalid_embeddings = []
    non_finite_embeddings = []
    for sequence in normalized_targets:
        key = sequence_hash(sequence)
        value = embeddings[key]
        if not torch.is_tensor(value) or value.numel() != expected_dim:
            invalid_embeddings.append(key)
            continue
        value = value.detach().cpu().float().reshape(-1)
        if not torch.isfinite(value).all().item():
            non_finite_embeddings.append(key)
        embeddings[key] = value

    if invalid_embeddings:
        raise ValueError(
            "Found {} ESM embeddings with invalid type or dimension".format(
                len(invalid_embeddings)
            )
        )
    if non_finite_embeddings:
        raise ValueError(
            "Found {} ESM embeddings containing NaN or Inf".format(
                len(non_finite_embeddings)
            )
        )

    print("\nESM-2 cache integrity check passed")
    print("Cache: {}".format(cache_path))
    print("Model: {}".format(cache["model_name"]))
    print("Embedding dimension: {}".format(embedding_dim))
    print("Dataset unique targets: {}".format(len(normalized_targets)))
    print("Matched targets: {}/{}".format(len(normalized_targets), len(normalized_targets)))
    print("Cached proteins: {}".format(len(embeddings)))

    return cache
