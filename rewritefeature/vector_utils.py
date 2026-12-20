"""Shared helpers for sense vectors and per-word mean centering."""

import json

import numpy as np


def normalize_rows(M):
    # Divide each row by its length so every row has length 1.
    lengths = np.linalg.norm(M, axis=1, keepdims=True)
    # Guard against divide-by-zero: leave all-zero rows as zeros.
    safe_lengths = np.where(lengths == 0, 1.0, lengths)
    return M / safe_lengths


def normalize_vector(v):
    # Same idea for one vector: make its length 1.
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if length == 0:
        return v
    return v / length


def center_vector(v, mean):
    # Subtract the word's mean, then normalize.
    # Call with word_means[word] so runtime matches the build.
    return normalize_vector(np.asarray(v, dtype=float) - mean)


def embed_target(sentence, start, end, tokenizer, model):
    # Shared so swap-time vectors match the ones stored in sense_vectors.npy.
    # start/end are character offsets into `sentence` (not the full passage).
    # `model` is anything that returns .last_hidden_state (AutoModel, or
    # mlm_model.distilbert when only DistilBertForMaskedLM is loaded).
    import torch

    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
    )
    offsets = inputs.pop("offset_mapping")[0]
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state[0]

    # Keep tokens whose character span overlaps the target word.
    # Special tokens have offsets (0, 0), so e > s drops them.
    keep = [
        i
        for i, (s, e) in enumerate(offsets.tolist())
        if e > s and s < end and e > start
    ]
    if not keep:
        return None

    # Average subword pieces, then unit-normalize so dots are cosines.
    vec = hidden[keep].mean(dim=0)
    norm = vec.norm()
    if norm.item() == 0:
        return None
    vec = vec / norm
    return vec.detach().cpu().numpy()


def compute_word_means(matrix, row_words):
    # Average the raw sense rows that belong to each word.
    buckets = {}
    for i, word in enumerate(row_words):
        buckets.setdefault(word, []).append(i)

    means = {}
    for word, indexes in buckets.items():
        means[word] = np.asarray(matrix[indexes], dtype=float).mean(axis=0)
    return means


def save_word_means(means, path="word_means.npz"):
    # One array per word inside a single .npz file.
    np.savez(path, **{word: np.asarray(vec, dtype=np.float32) for word, vec in means.items()})


def load_word_means(path="word_means.npz"):
    # Reload the per-word means written by save_word_means.
    data = np.load(path)
    return {name: data[name] for name in data.files}


def load_vector_store(
    json_path="synonyms.json",
    matrix_path="sense_vectors.npy",
    means_path="word_means.npz",
):
    # Synonym table + centered matrix + per-word means.
    with open(json_path, encoding="utf-8") as handle:
        table = json.load(handle)
    matrix = np.load(matrix_path)
    word_means = load_word_means(means_path)
    return table, matrix, word_means


def sense_entries(word_data):
    # Word values are {"WordGrade": ..., "Senses": [...]} (or a bare list).
    if isinstance(word_data, list):
        return word_data
    if isinstance(word_data, dict):
        return word_data.get("Senses") or []
    return []


def has_synonyms(synonyms_field):
    # Synonyms is a grade -> list dict; non-empty means at least one synonym.
    if isinstance(synonyms_field, dict):
        return any(synonyms_field.values())
    return bool(synonyms_field)


def synonym_word_set(synonyms_field):
    # Flat set of all synonym strings across every grade bucket.
    if isinstance(synonyms_field, dict):
        words = set()
        for names in synonyms_field.values():
            words.update(names or [])
        return words
    return set(synonyms_field or [])


def synonym_word_list(synonyms_field):
    # Flat list of synonym strings (grade order, then list order).
    if isinstance(synonyms_field, dict):
        out = []
        for grade in sorted(synonyms_field, key=lambda g: int(g)):
            out.extend(synonyms_field[grade] or [])
        return out
    return list(synonyms_field or [])
