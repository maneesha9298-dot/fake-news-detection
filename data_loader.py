"""Load and prepare the dataset."""
from collections import defaultdict
import zlib

import numpy as np
import pandas as pd
from . import config
from .preprocess import clean_text


def load_dataset(path=config.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    if config.LABEL_COLUMN not in df.columns:
        raise ValueError(f"CSV is missing required column: '{config.LABEL_COLUMN}'")

    present = [c for c in config.TEXT_COLUMNS if c in df.columns]
    if not present:
        raise ValueError(f"CSV needs at least one of these columns: {config.TEXT_COLUMNS}")

    df = df.dropna(subset=[config.LABEL_COLUMN]).copy()
    labels = pd.to_numeric(df[config.LABEL_COLUMN], errors="raise")
    invalid_labels = sorted(set(labels) - {0, 1})
    if invalid_labels:
        raise ValueError(f"Labels must be 0 (REAL) or 1 (FAKE); found: {invalid_labels}")
    df[config.LABEL_COLUMN] = labels.astype(int)
    df["content"] = df[present].fillna("").astype(str).agg(" ".join, axis=1)
    reuters_rows = int(df["content"].str.contains(r"\breuters\b", case=False, regex=True).sum())
    df["clean"] = df["content"].apply(clean_text)
    df = df[df["clean"].str.len() > 0].copy()

    label_counts = df.groupby("clean")[config.LABEL_COLUMN].nunique()
    conflicting = label_counts[label_counts > 1]
    if not conflicting.empty:
        raise ValueError(
            f"Found {len(conflicting)} identical cleaned article(s) with conflicting labels. "
            "Resolve these rows before training."
        )

    original_rows = len(df)
    df = df.drop_duplicates(subset="clean").reset_index(drop=True)
    df.attrs["exact_duplicates_removed"] = original_rows - len(df)
    df.attrs["reuters_articles_cleaned"] = reuters_rows
    return df


def near_duplicate_groups(texts, hamming_threshold=3):
    """Return conservative SimHash groups for highly similar word-trigram documents."""
    fingerprints = []
    mask = (1 << 64) - 1
    for text in texts:
        tokens = text.split()
        if len(tokens) < 3:
            fingerprints.append(None)
            continue
        shingles = np.fromiter(
            (((zlib.crc32(
                f"{tokens[i]}\0{tokens[i + 1]}\0{tokens[i + 2]}".encode("utf-8"),
                0x9E3779B9,
            ) << 32) |
              zlib.crc32(
                  f"{tokens[i]}\0{tokens[i + 1]}\0{tokens[i + 2]}".encode("utf-8")
              )) & mask
             for i in range(len(tokens) - 2)),
            dtype=np.uint64,
        )
        bits = np.unpackbits(shingles.view(np.uint8)).reshape(-1, 64)
        votes = bits.sum(axis=0)
        fingerprint = sum(
            1 << bit for bit, vote in enumerate(votes) if vote * 2 >= len(shingles)
        )
        fingerprints.append(fingerprint)

    parent = list(range(len(fingerprints)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    buckets = defaultdict(list)
    matched_pairs = set()
    for index, fingerprint in enumerate(fingerprints):
        if fingerprint is None:
            continue
        for band in range(4):
            key = (band, (fingerprint >> (band * 16)) & 0xFFFF)
            for candidate in buckets[key]:
                pair = (candidate, index)
                if pair in matched_pairs:
                    continue
                matched_pairs.add(pair)
                if bin(fingerprint ^ fingerprints[candidate]).count("1") <= hamming_threshold:
                    union(candidate, index)
            buckets[key].append(index)

    roots = {}
    group_ids = np.empty(len(fingerprints), dtype=int)
    for index in range(len(fingerprints)):
        root = find(index)
        roots.setdefault(root, len(roots))
        group_ids[index] = roots[root]

    group_sizes = np.bincount(group_ids) if len(group_ids) else np.array([], dtype=int)
    duplicate_group_count = int(np.count_nonzero(group_sizes > 1))
    return group_ids, len(matched_pairs), duplicate_group_count
