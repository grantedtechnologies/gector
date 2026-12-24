"""Sense-vector helpers for the runtime swap and the builder endpoints.

The table builder (GrantedReading rebuild_table/) never embeds locally: it calls
this service's /embed and /center, which use embed_target and center_vector
below. That keeps stored vectors and swap-time vectors from the same code.
"""

import numpy as np

# The one embedding model for stored sense vectors and runtime context vectors.
EMBEDDING_MODEL = "distilbert-base-uncased"
VECTOR_DIM = 768


def normalize_vector(v):
    # Make the vector length 1 (all-zero vectors stay zero).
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


def sense_entries(word_data):
    # Word values are {"WordGrade": ..., "Senses": [...]} (or a bare list).
    if isinstance(word_data, list):
        return word_data
    if isinstance(word_data, dict):
        return word_data.get("Senses") or []
    return []
