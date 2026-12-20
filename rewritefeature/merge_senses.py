"""Merge near-identical sense vectors so sibling senses stop competing."""

import json
import os
import shutil

import numpy as np

from build_synonyms import MODEL_NAME, set_can_swap
from vector_utils import (
    center_vector,
    compute_word_means,
    load_vector_store,
    normalize_vector,
    save_word_means,
    sense_entries,
)

# Merge when centered cosine similarity is at least this high.
MERGE_THRESHOLD = 0.50


def pair_similarity(vec_a, vec_b):
    # Rows are already unit length, so cosine == dot product.
    return float(np.dot(vec_a, vec_b))


def union_synonym_buckets(a, b, field="Synonyms"):
    # Combine grade buckets; keep first-seen order inside each grade.
    out = {}
    for src in (a, b):
        for grade, words in (src.get(field) or {}).items():
            out.setdefault(grade, [])
            for syn in words or []:
                if syn not in out[grade]:
                    out[grade].append(syn)
    return out


def union_neighbor_buckets(a, b):
    return union_synonym_buckets(a, b, field="NeighborSynonyms")


def find_best_merge_pair(entries, vectors):
    # Return (index_a, index_b, sim) for the highest-scoring mergeable pair,
    # or None if nothing qualifies. index_a is earlier in the list than index_b.
    best = None
    n = len(entries)
    for i in range(n):
        a = entries[i]
        if a.get("VectorRow") is None:
            continue
        syn_a = a["Synset"]
        if syn_a not in vectors:
            continue

        for j in range(i + 1, n):
            b = entries[j]
            if b.get("VectorRow") is None:
                continue
            if a.get("POS") != b.get("POS"):
                continue
            syn_b = b["Synset"]
            if syn_b not in vectors:
                continue
            # Two definition-only rows are too thin to fuse.
            if (
                a.get("VectorSource") == "definition"
                and b.get("VectorSource") == "definition"
            ):
                continue

            sim = pair_similarity(vectors[syn_a], vectors[syn_b])
            if sim < MERGE_THRESHOLD:
                continue

            if best is None or sim > best[2]:
                best = (i, j, sim)

    return best


def merge_word_senses(entries, vectors):
    # Keep merging the closest qualifying pair until none remain.
    merges = 0
    while True:
        pair = find_best_merge_pair(entries, vectors)
        if pair is None:
            break
        i, j, sim = pair
        a = entries[i]
        b = entries[j]
        syn_a = a["Synset"]
        syn_b = b["Synset"]

        # Combined direction, then back to unit length.
        vectors[syn_a] = normalize_vector(vectors[syn_a] + vectors[syn_b])
        del vectors[syn_b]

        a["Synonyms"] = union_synonym_buckets(a, b)
        a["NeighborSynonyms"] = union_neighbor_buckets(a, b)
        a["NumSentences"] = int(a.get("NumSentences") or 0) + int(
            b.get("NumSentences") or 0
        )
        if a.get("VectorSource") == "definition" and b.get("VectorSource") != "definition":
            a["VectorSource"] = b.get("VectorSource")

        # Track every synset folded into A (including any B already held).
        merged = list(a.get("Merged") or [])
        merged.append(syn_b)
        merged.extend(b.get("Merged") or [])
        a["Merged"] = merged

        print(f"merged {syn_b} into {syn_a} (sim {sim:.2f})")
        entries.pop(j)
        merges += 1

    for entry in entries:
        set_can_swap(entry, entries)
    return merges


def rebuild_matrix(table, vectors):
    # Pack remaining vectors into a new matrix and renumber VectorRow.
    rows = []
    row_words = []
    for word, word_data in table.items():
        for entry in sense_entries(word_data):
            synset = entry.get("Synset")
            if synset in vectors:
                entry["VectorRow"] = len(rows)
                rows.append(vectors[synset])
                row_words.append(word)
            else:
                entry["VectorRow"] = None
    if not rows:
        return np.zeros((0, 0), dtype=float), []
    return np.asarray(rows, dtype=float), row_words


def save_outputs(table, matrix):
    # Backup previous files, then overwrite the live ones (not the mean).
    if os.path.exists("synonyms.json"):
        shutil.copy2("synonyms.json", "synonyms.premerge.json")
    if os.path.exists("sense_vectors.npy"):
        shutil.copy2("sense_vectors.npy", "sense_vectors.premerge.npy")

    np.save("sense_vectors.npy", matrix)

    with open("synonyms.json", "w", encoding="utf-8") as handle:
        json.dump(table, handle, indent=2)
        handle.write("\n")

    meta = {
        "model": MODEL_NAME,
        "vector_dim": int(matrix.shape[1]) if matrix.ndim == 2 and matrix.size else 0,
        "num_rows": int(matrix.shape[0]) if matrix.ndim == 2 else 0,
        "centering": "per_word",
    }
    with open("vectors_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
        handle.write("\n")


def count_senses(table):
    return sum(len(sense_entries(word_data)) for word_data in table.values())


def main():
    table, matrix, _word_means = load_vector_store()

    # Working copy of each sense vector, keyed by synset name.
    vectors = {}
    for _word, word_data in table.items():
        for entry in sense_entries(word_data):
            row = entry.get("VectorRow")
            if row is None:
                continue
            vectors[entry["Synset"]] = np.asarray(matrix[int(row)], dtype=float).copy()

    senses_before = count_senses(table)
    total_merges = 0

    for word, word_data in table.items():
        total_merges += merge_word_senses(sense_entries(word_data), vectors)

    new_matrix, row_words = rebuild_matrix(table, vectors)
    if row_words:
        means = compute_word_means(new_matrix, row_words)
        centered = [
            center_vector(new_matrix[i], means[word])
            for i, word in enumerate(row_words)
        ]
        new_matrix = np.asarray(centered, dtype=np.float32)
        save_word_means(means, "word_means.npz")
    save_outputs(table, new_matrix)

    senses_after = count_senses(table)
    print(
        f"words {len(table)}, senses before {senses_before}, "
        f"senses after {senses_after}, merges {total_merges}"
    )


if __name__ == "__main__":
    main()
