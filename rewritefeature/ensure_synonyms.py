"""Discover hard lemmas missing from synonyms.json and add them on demand.

swap.py calls ensure_table_for_passage so a new text reuses existing entries
and only builds what is missing (WordNet + SemCor/definition, then Ollama).
"""

from __future__ import annotations

import json
import os
import sys

import nltk
import numpy as np
from nltk.corpus import wordnet

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from build_synonyms import (
    BLOCKED_SYNSETS_FILE,
    BLOCKED_WORDS_FILE,
    MIN_SENTENCES,
    MIN_SWAP_SENTENCES,
    MODEL_NAME,
    apply_sense_blocks,
    build_entry,
    build_sense_vector,
    dedupe_extra_sentences,
    definition_sentences,
    filter_synsets_for_word,
    get_sense_sentences,
    load_line_set,
    set_can_swap,
)
from generate_sentences import generate_for_pairs
from reading_level.word_frequency import grade_for_word, get_default_table
from vector_utils import (
    center_vector,
    has_synonyms,
    load_vector_store,
    save_word_means,
    sense_entries,
    synonym_word_list,
)

POS_TO_WN = {
    "NOUN": ["n"],
    "VERB": ["v"],
    "ADJ": ["a", "s"],
    "ADV": ["r"],
}

WORDS_FILE = os.path.join(HERE, "words.txt")
SYNONYMS_FILE = os.path.join(HERE, "synonyms.json")
VECTORS_FILE = os.path.join(HERE, "sense_vectors.npy")
MEANS_FILE = os.path.join(HERE, "word_means.npz")
SEMCOR_FILE = os.path.join(HERE, "semcor_index.json")
EXTRA_FILE = os.path.join(HERE, "extra_sentences.json")
LOW_SENSES_FILE = os.path.join(HERE, "low_sentence_senses.txt")
META_FILE = os.path.join(HERE, "vectors_meta.json")


def discover_missing_lemmas(passage, target_grade, synonym_table, nlp, freq_table):
    # Same idea as swap candidates, but keep lemmas that are not in the table yet.
    missing = []
    seen = set()
    for token in nlp(passage):
        if token.pos_ not in POS_TO_WN or token.pos_ == "PROPN":
            continue
        lemma = token.lemma_.lower()
        if not lemma or lemma in seen or lemma in synonym_table:
            continue
        word_grade = grade_for_word(lemma, freq_table)
        if word_grade is None or word_grade <= target_grade:
            continue
        if not wordnet.synsets(lemma):
            continue
        seen.add(lemma)
        missing.append(lemma)
    return missing


def _append_words_txt(words):
    existing = set()
    if os.path.exists(WORDS_FILE):
        with open(WORDS_FILE, encoding="utf-8") as handle:
            for line in handle:
                word = line.strip().lower()
                if word:
                    existing.add(word)
    with open(WORDS_FILE, "a", encoding="utf-8") as handle:
        for word in words:
            if word in existing:
                continue
            handle.write(word + "\n")
            existing.add(word)


def _load_semcor_extra():
    try:
        with open(SEMCOR_FILE, encoding="utf-8") as handle:
            semcor_index = json.load(handle)
    except FileNotFoundError:
        semcor_index = {}
    try:
        with open(EXTRA_FILE, encoding="utf-8") as handle:
            extra = json.load(handle)
    except FileNotFoundError:
        extra = {}
    return semcor_index, dedupe_extra_sentences(extra)


def _save_store(table, matrix, word_means):
    np.save(VECTORS_FILE, np.asarray(matrix, dtype=np.float32))
    save_word_means(word_means, MEANS_FILE)
    with open(SYNONYMS_FILE, "w", encoding="utf-8") as handle:
        json.dump(table, handle, indent=2)
        handle.write("\n")
    meta = {
        "model": MODEL_NAME,
        "vector_dim": int(matrix.shape[1]) if matrix.ndim == 2 and matrix.size else 0,
        "num_rows": int(matrix.shape[0]) if matrix.ndim == 2 else 0,
        "centering": "per_word",
    }
    with open(META_FILE, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
        handle.write("\n")


def _build_raw_vectors_for_word(word, entries, synsets, semcor_index, extra, tokenizer, model):
    # Returns (updated entries, list of raw unit vectors, low_pairs).
    low = []
    raw_vectors = []
    needs_vectors = len(synsets) > 1 and any(
        has_synonyms(entry.get("Synonyms")) for entry in entries
    )

    for synset, entry in zip(synsets, entries):
        sentences = get_sense_sentences(synset, extra, semcor_index)
        extra_set = set(extra.get(synset.name(), []))
        if any(sentence in extra_set for sentence in sentences):
            source = "generated"
        elif sentences:
            source = "sentences"
        else:
            source = None

        if has_synonyms(entry.get("Synonyms")) and len(sentences) < MIN_SWAP_SENTENCES:
            low.append((word, synset.name()))
        if len(sentences) < MIN_SENTENCES:
            if (word, synset.name()) not in low:
                low.append((word, synset.name()))
            definition_sentence = definition_sentences(word, synset)
            if definition_sentence not in sentences:
                sentences = list(sentences) + [definition_sentence]
            if source is None:
                source = "definition"

        entry["NumSentences"] = len(sentences)
        entry["VectorRow"] = None
        entry["VectorSource"] = None

        if not needs_vectors:
            continue

        target_words = [word] + synonym_word_list(entry.get("Synonyms"))
        vector = build_sense_vector(sentences, target_words, tokenizer, model)
        if vector is None:
            continue
        entry["VectorSource"] = source
        # Temporary index; caller assigns final VectorRow after centering.
        entry["VectorRow"] = len(raw_vectors)
        raw_vectors.append(np.asarray(vector, dtype=float))

    return entries, raw_vectors, low


def _append_centered_word(matrix, word_means, word, entries, raw_vectors):
    # Append this word's centered rows onto the live matrix; set VectorRow.
    if not raw_vectors:
        for entry in entries:
            entry["VectorRow"] = None
        return matrix, word_means

    stacked = np.stack(raw_vectors, axis=0)
    mean = stacked.mean(axis=0)
    word_means = dict(word_means)
    word_means[word] = mean

    start = len(matrix)
    centered = np.asarray(
        [center_vector(row, mean) for row in stacked], dtype=np.float32
    )
    if len(matrix) == 0:
        matrix = centered
    else:
        matrix = np.vstack([matrix, centered])

    # Map senses that have a temporary VectorRow onto absolute rows.
    for entry in entries:
        local = entry.get("VectorRow")
        if local is None:
            continue
        entry["VectorRow"] = start + int(local)
    return matrix, word_means


def _refresh_word_in_matrix(
    table, matrix, word_means, word, semcor_index, extra, tokenizer, model
):
    # Rebuild one word's vectors in place (after Ollama added sentences).
    word_data = table[word]
    entries = sense_entries(word_data)
    synsets = []
    for entry in entries:
        try:
            synsets.append(wordnet.synset(entry["Synset"]))
        except Exception:
            synsets.append(None)

    # Collect old row indexes to overwrite / free.
    old_rows = sorted(
        {
            int(entry["VectorRow"])
            for entry in entries
            if entry.get("VectorRow") is not None
        }
    )

    # Rebuild using only real synsets paired with entries that still match.
    paired = [(e, s) for e, s in zip(entries, synsets) if s is not None]
    tmp_entries = [e for e, _ in paired]
    tmp_synsets = [s for _, s in paired]
    _, raw_vectors, _ = _build_raw_vectors_for_word(
        word, tmp_entries, tmp_synsets, semcor_index, extra, tokenizer, model
    )

    if not raw_vectors:
        for entry in entries:
            entry["VectorRow"] = None
        for entry in entries:
            set_can_swap(entry, entries)
        return matrix, word_means

    stacked = np.stack(raw_vectors, axis=0)
    mean = stacked.mean(axis=0)
    word_means = dict(word_means)
    word_means[word] = mean
    centered = np.asarray(
        [center_vector(row, mean) for row in stacked], dtype=np.float32
    )

    # Prefer overwriting old rows when counts match; otherwise append and clear old.
    if len(old_rows) == len(centered):
        for i, row_i in enumerate(old_rows):
            matrix[row_i] = centered[i]
        # tmp_entries already have local 0..n-1 — remap to old_rows.
        local = 0
        for entry in entries:
            if entry.get("VectorSource") is None and entry.get("VectorRow") is None:
                # may have been set by _build_raw_vectors on tmp_entries (same objects)
                pass
        # entries are the same objects as tmp_entries
        for entry in tmp_entries:
            local_i = entry.get("VectorRow")
            if local_i is None:
                continue
            # _build set VectorRow to local index among raw_vectors
            if isinstance(local_i, int) and local_i < len(old_rows):
                entry["VectorRow"] = old_rows[local_i]
        for entry in entries:
            set_can_swap(entry, entries)
        return matrix, word_means

    # Count changed: null old rows' ownership in JSON is enough; append new block.
    for entry in entries:
        entry["VectorRow"] = None
    start = len(matrix)
    matrix = np.vstack([matrix, centered]) if len(matrix) else centered
    for entry in tmp_entries:
        local_i = entry.get("VectorRow")
        if local_i is None:
            continue
        entry["VectorRow"] = start + int(local_i)
    for entry in entries:
        set_can_swap(entry, entries)
    return matrix, word_means


def add_words(new_words, *, use_ollama=True):
    # Incrementally merge new lemmas into the live synonym / vector store.
    new_words = [w.lower().strip() for w in new_words if w and str(w).strip()]
    new_words = list(dict.fromkeys(new_words))
    if not new_words:
        return []

    # All file paths are absolute, so this never changes the working directory
    # (safe to call from a threaded web server).
    nltk.download("wordnet", quiet=True)
    table, matrix, word_means = load_vector_store(
        SYNONYMS_FILE, VECTORS_FILE, MEANS_FILE
    )
    matrix = np.asarray(matrix, dtype=np.float32)
    word_means = dict(word_means)

    to_add = [w for w in new_words if w not in table]
    if not to_add:
        print("ensure_synonyms: all requested words already in table")
        return []

    print(
        "ensure_synonyms: building "
        f"{len(to_add)} new word(s): {', '.join(to_add)}"
    )
    # Wake the RunPod Qwen worker now while SemCor and DistilBERT load.
    if use_ollama:
        import runpod_llm

        runpod_llm.warm_up_async()
    _append_words_txt(to_add)

    semcor_index, extra = _load_semcor_extra()
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()

    freq_table = get_default_table()
    blocked_synsets = load_line_set(BLOCKED_SYNSETS_FILE)
    blocked_words = load_line_set(BLOCKED_WORDS_FILE)
    dropped_seen = set()
    blocked_log = []
    removed_log = []

    low_pairs = []
    added = []
    for word in to_add:
        synsets = filter_synsets_for_word(word, wordnet.synsets(word))
        if not synsets:
            print(f"  skip {word}: no WordNet synsets")
            continue
        entries = [
            build_entry(
                synset, word, freq_table, dropped_seen, blocked_words, removed_log
            )
            for synset in synsets
        ]
        entries, raw_vectors, low = _build_raw_vectors_for_word(
            word, entries, synsets, semcor_index, extra, tokenizer, model
        )
        low_pairs.extend(low)

        for entry in entries:
            apply_sense_blocks(word, entry, blocked_synsets, blocked_log)
        for entry in entries:
            set_can_swap(entry, entries)

        matrix, word_means = _append_centered_word(
            matrix, word_means, word, entries, raw_vectors
        )
        table[word] = {
            "WordGrade": grade_for_word(word, freq_table),
            "Senses": entries,
        }
        added.append(word)
        print(
            f"  added {word}: {len(entries)} sense(s), "
            f"{len(raw_vectors)} vector(s)"
        )

    if not added:
        return []

    _save_store(table, matrix, word_means)

    if low_pairs:
        with open(LOW_SENSES_FILE, "a", encoding="utf-8") as handle:
            for word, synset_name in low_pairs:
                handle.write(f"{word}\t{synset_name}\n")

    thin = []
    for word in added:
        for entry in sense_entries(table[word]):
            if not has_synonyms(entry.get("Synonyms")):
                continue
            if entry.get("NumSentences", 0) >= MIN_SWAP_SENTENCES:
                continue
            if entry.get("Synset"):
                thin.append((word, entry["Synset"]))

    if use_ollama and thin:
        print(f"ensure_synonyms: Ollama fill for {len(thin)} thin sense(s)")
        table, matrix, word_means = load_vector_store(
            SYNONYMS_FILE, VECTORS_FILE, MEANS_FILE
        )
        matrix = np.asarray(matrix, dtype=np.float32)
        word_means = dict(word_means)
        n_added = generate_for_pairs(
            thin, table=table, matrix=matrix, word_means=word_means
        )
        if n_added:
            semcor_index, extra = _load_semcor_extra()
            for word in sorted({w for w, _ in thin}):
                matrix, word_means = _refresh_word_in_matrix(
                    table,
                    matrix,
                    word_means,
                    word,
                    semcor_index,
                    extra,
                    tokenizer,
                    model,
                )
            _save_store(table, matrix, word_means)

    print(f"ensure_synonyms: done, added {len(added)} word(s)")
    return added


def ensure_table_for_passage(
    passage, target_grade, synonym_table, nlp, freq_table, *, use_ollama=True
):
    # Discover missing hard lemmas and fold them into the live store.
    nltk.download("wordnet", quiet=True)
    missing = discover_missing_lemmas(
        passage, target_grade, synonym_table, nlp, freq_table
    )
    if not missing:
        print("ensure_synonyms: no missing hard lemmas")
        return []
    print(
        "ensure_synonyms: "
        f"{len(missing)} hard lemma(s) not in table: {', '.join(missing)}"
    )
    return add_words(missing, use_ollama=use_ollama)
