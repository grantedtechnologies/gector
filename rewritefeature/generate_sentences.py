"""Generate example sentences for low-coverage senses via local Ollama."""

import concurrent.futures
import json
import os
import re
import statistics
import sys
import time

import nltk
import numpy as np
from nltk.corpus import wordnet

# Allow imports from this folder and the repo root.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import ollama_json
import runpod_llm
from build_synonyms import (
    MIN_SWAP_SENTENCES,
    MODEL_NAME,
    build_sense_vector,
    definition_sentences,
)
from vector_utils import (
    center_vector,
    has_synonyms,
    load_vector_store,
    sense_entries,
)

# How many LLM sentences we want per sense.
SENTENCES_PER_SENSE = 8
# Close sibling senses score similarly; only reject when another sense is clearly ahead.
MARGIN = 0.10
INPUT_FILE = os.path.join(HERE, "low_sentence_senses.txt")
OUTPUT_FILE = os.path.join(HERE, "extra_sentences.json")
REJECTED_FILE = os.path.join(HERE, "rejected_sentences.json")

# Map WordNet POS letters to plain English for the prompt.
POS_LABELS = {
    "n": "noun",
    "v": "verb",
    "a": "adjective",
    "s": "adjective",
    "r": "adverb",
}


def load_low_senses(path):
    # Each line is word<TAB>synset_name.
    pairs = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            word, synset_name = line.split("\t", 1)
            word = word.strip().lower()
            synset_name = synset_name.strip()
            if word and synset_name:
                pairs.append((word, synset_name))
    return pairs


def senses_needing_generation(low_pairs, table):
    # low_sentence_senses (thin coverage) plus synonym senses under MIN_SWAP_SENTENCES.
    pairs = []
    seen = set()
    for word, synset_name in low_pairs:
        key = (word, synset_name)
        if key in seen:
            continue
        seen.add(key)
        pairs.append(key)

    for word, word_data in table.items():
        for entry in sense_entries(word_data):
            if not has_synonyms(entry.get("Synonyms")):
                continue
            if entry.get("NumSentences", 0) >= MIN_SWAP_SENTENCES:
                continue
            synset_name = entry.get("Synset")
            if not synset_name:
                continue
            key = (word, synset_name)
            if key in seen:
                continue
            seen.add(key)
            pairs.append(key)
    return pairs


def load_json_dict(path):
    # Load a JSON object file, or start empty if missing.
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def save_json_dict(path, data):
    # Save after each sense so a crash does not lose progress.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def lemma_phrases(synset):
    # Synonyms for the prompt: underscores become spaces.
    phrases = []
    for lemma in synset.lemmas():
        phrases.append(lemma.name().replace("_", " "))
    return phrases


def sibling_definitions(word, synset):
    # Other senses of the same word — used as "meanings to avoid" in the prompt.
    return [
        other.definition()
        for other in wordnet.synsets(word)
        if other.name() != synset.name()
    ]


def build_prompt(word, synset):
    # Tell the model the exact sense, what to avoid, and ask for JSON.
    pos = POS_LABELS.get(synset.pos(), synset.pos())
    definition = synset.definition()
    examples = synset.examples()
    synonyms = lemma_phrases(synset)
    siblings = sibling_definitions(word, synset)

    example_block = "\n".join(f"- {ex}" for ex in examples) if examples else "(none)"
    synonym_block = ", ".join(synonyms) if synonyms else "(none)"

    # Build instructions line by line so the avoid-list is optional.
    instructions = [
        f"- Write {SENTENCES_PER_SENSE} different sentences.",
        f'- Use "{word}" ONLY with this meaning: "{definition}"',
    ]
    if siblings:
        instructions.append(
            f'Do NOT use "{word}" with any of these other meanings:'
        )
        instructions.extend(f"- {text}" for text in siblings)
    instructions.extend(
        [
            "- Every sentence must include other words that make this meaning clear (for example, places, objects, or actions linked to this meaning), so a reader could tell which meaning is used even if they had never heard it before.",
            f'- Every sentence must use the exact word "{word}" (it may be inflected, like -s, -ed, -ing).',
            f'- Use the word "{word}" exactly ONCE in each sentence. Do not repeat it.',
            "- Simple, everyday language a 2nd-5th grader could read. 8-15 words each.",
            "- Vary the situations; do not repeat the same sentence pattern.",
            "- Do not use any other meaning of the word.",
            '- Return ONLY JSON: {"sentences": ["...", "..."]}',
        ]
    )
    instruction_block = "\n".join(instructions)

    return f"""You write short example sentences for a children's reading tool.

Target word: {word}
Part of speech: {pos}
WordNet sense id: {synset.name()}
Definition: {definition}
WordNet examples:
{example_block}
Synonyms for this sense: {synonym_block}

Instructions:
{instruction_block}
"""


def call_llm_json(prompt):
    # JSON object: {"sentences": ["...", ...]}. Prefer RunPod Qwen when configured.
    system = "Return only valid JSON with a top-level 'sentences' array of strings."
    if runpod_llm.is_configured():
        return runpod_llm.generate_json(prompt, system=system)
    return ollama_json.generate_json(prompt, system=system)


# old version, kept for reference
def build_anchors(word, tokenizer, model):
    # One definition/example anchor vector per synset of this word.
    raw_anchors = {}
    for synset in wordnet.synsets(word):
        # definition_sentences returns one string; wrap it, then add WordNet examples.
        anchor_sentences = [definition_sentences(word, synset)] + list(synset.examples())
        # Target tokens: the surface word plus lemma names without underscores.
        target_words = [word]
        for lemma in synset.lemmas():
            name = lemma.name().replace("_", "").lower()
            if name and name not in target_words:
                target_words.append(name)
        vector = build_sense_vector(anchor_sentences, target_words, tokenizer, model)
        if vector is None:
            continue
        raw_anchors[synset.name()] = vector

    # Need at least one usable anchor.
    if not raw_anchors:
        return {}, None

    # Mean-center anchors for this word, then re-normalize each to length 1.
    names = list(raw_anchors.keys())
    matrix = np.array([raw_anchors[name] for name in names], dtype=float)
    mean = matrix.mean(axis=0)
    centered = {}
    for name, row in zip(names, matrix):
        vector = row - mean
        length = np.linalg.norm(vector)
        if length == 0:
            continue
        centered[name] = (vector / length).tolist()

    return centered, mean.tolist()


def definition_anchor(word, synset_name, word_mean, tokenizer, model):
    # Build a definition/example vector and center it with this word's mean.
    try:
        synset = wordnet.synset(synset_name)
    except Exception:
        return None
    anchor_sentences = [definition_sentences(word, synset)] + list(synset.examples())
    target_words = [word]
    for lemma in synset.lemmas():
        name = lemma.name().replace("_", "").lower()
        if name and name not in target_words:
            target_words.append(name)
    vector = build_sense_vector(anchor_sentences, target_words, tokenizer, model)
    if vector is None or word_mean is None:
        return None
    centered = center_vector(vector, word_mean)
    if np.linalg.norm(centered) == 0:
        return None
    return centered.tolist()


def build_anchors_from_vectors(word, entries, matrix, word_mean, tokenizer, model):
    # Prefer real sense rows from sense_vectors.npy; fall back to definitions.
    anchors = {}
    for entry in entries:
        synset_name = entry.get("Synset")
        if not synset_name:
            continue
        row = entry.get("VectorRow")
        source = entry.get("VectorSource")

        # Strong saved vector → use it directly (already centered + unit length).
        if row is not None and source != "definition":
            anchors[synset_name] = np.asarray(matrix[int(row)], dtype=float).tolist()
            continue

        # Weak / missing vector → definition fallback on this word's mean scale.
        fallback = definition_anchor(word, synset_name, word_mean, tokenizer, model)
        if fallback is not None:
            anchors[synset_name] = fallback

    return anchors


def merged_away_synsets(table):
    # Synsets folded into another sense — they no longer exist on their own.
    names = set()
    for word_data in table.values():
        for entry in sense_entries(word_data):
            for synset_name in entry.get("Merged") or []:
                names.add(synset_name)
    return names


def verify_sentence(sentence, word, own_synset, anchors, word_mean, tokenizer, model):
    # Score the sentence against every sense anchor; keep if own sense is close enough.
    # Close sibling senses (like road slope vs. river slope) score similarly, so we
    # only reject when another sense is clearly ahead, not just slightly ahead.
    empty = {
        "passed": False,
        "own_score": None,
        "best_match": None,
        "best_score": None,
    }
    vector = build_sense_vector([sentence], [word], tokenizer, model)
    if vector is None or anchors is None or word_mean is None or not anchors:
        return empty

    # Same per-word mean as the matrix / anchors, then unit length.
    centered = center_vector(vector, word_mean)
    if np.linalg.norm(centered) == 0:
        return empty

    # Dot product with every anchor.
    own_score = None
    best_name = None
    best_score = None
    for name, anchor in anchors.items():
        score = float(np.dot(centered, np.asarray(anchor, dtype=float)))
        if name == own_synset:
            own_score = score
        if best_score is None or score > best_score:
            best_score = score
            best_name = name

    # No anchor for our sense → cannot verify, so keep the sentence.
    if own_score is None:
        passed = True
    else:
        passed = own_score >= best_score - MARGIN

    return {
        "passed": passed,
        "own_score": own_score,
        "best_match": best_name,
        "best_score": best_score,
    }


def count_word_matches(sentence, word):
    # Count inflected occurrences of the target word (same pattern as before).
    return re.findall(rf"\b{re.escape(word)}\w*\b", sentence, re.IGNORECASE)


def filter_sentences(raw_sentences, word, synset_name, anchors, word_mean, tokenizer, model):
    # Exactly-once word check, then margin-based own-sense verification.
    skip_verify = not anchors or word_mean is None or len(anchors) <= 1

    kept = []
    rejected = []
    missing_count = 0
    multiple_count = 0
    wrong_sense_count = 0
    seen = set()

    for item in raw_sentences:
        sentence = str(item).strip()
        matches = count_word_matches(sentence, word) if sentence else []

        # Exactly once: 0 = missing, 2+ = repeated.
        if len(matches) == 0:
            missing_count += 1
            rejected.append(
                {
                    "sentence": sentence,
                    "reason": "missing_word",
                    "best_match": None,
                }
            )
            continue
        if len(matches) >= 2:
            multiple_count += 1
            rejected.append(
                {
                    "sentence": sentence,
                    "reason": "multiple_occurrences",
                    "best_match": None,
                }
            )
            continue

        # Drop exact duplicates quietly.
        if sentence in seen:
            continue
        seen.add(sentence)

        # One-sense words: keep anything that passed the count check.
        if skip_verify:
            kept.append(sentence)
            continue

        result = verify_sentence(
            sentence, word, synset_name, anchors, word_mean, tokenizer, model
        )
        if result["passed"]:
            kept.append(sentence)
        else:
            wrong_sense_count += 1
            own_score = result["own_score"]
            best_score = result["best_score"]
            rejected.append(
                {
                    "sentence": sentence,
                    "reason": "wrong_sense",
                    "best_match": result["best_match"],
                    "own_score": None if own_score is None else round(own_score, 3),
                    "best_score": None if best_score is None else round(best_score, 3),
                }
            )

    return kept, rejected, missing_count, multiple_count, wrong_sense_count


def merge_sentences(existing, new_sentences):
    # Append new sentences without duplicates, preserving order.
    seen = set(existing)
    merged = list(existing)
    added = 0
    for sentence in new_sentences:
        if sentence in seen:
            continue
        seen.add(sentence)
        merged.append(sentence)
        added += 1
    return merged, added


def load_embedding_model():
    # Load DistilBERT once for verification / recheck.
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def recheck_rejected():
    # Re-score old rejects with the margin rule — no LLM calls.
    nltk.download("wordnet", quiet=True)

    pairs = load_low_senses(INPUT_FILE)
    # Map synset -> surface word from the low-sentence list.
    synset_to_word = {synset_name: word for word, synset_name in pairs}

    rejected = load_json_dict(REJECTED_FILE)
    extra = load_json_dict(OUTPUT_FILE)
    if not rejected:
        print("no rejected sentences to recheck")
        return

    table, matrix, word_means = load_vector_store()
    gone = merged_away_synsets(table)
    tokenizer, model = load_embedding_model()
    anchor_cache = {}
    still_rejected = {}

    for synset_name, rows in rejected.items():
        if synset_name in gone:
            still_rejected[synset_name] = list(rows)
            print(f"{synset_name}: merged away; left unchanged ({len(rows)})")
            continue

        word = synset_to_word.get(synset_name)
        if not word:
            # Keep unknown synsets unchanged.
            still_rejected[synset_name] = list(rows)
            print(f"{synset_name}: no word mapping; left unchanged ({len(rows)})")
            continue

        word_mean = word_means.get(word)
        if word not in anchor_cache:
            entries = sense_entries(table.get(word, {}))
            anchor_cache[word] = build_anchors_from_vectors(
                word, entries, matrix, word_mean, tokenizer, model
            )
        anchors = anchor_cache[word]

        recovered = []
        remaining = []
        for row in rows:
            sentence = str(row.get("sentence", "")).strip()
            matches = count_word_matches(sentence, word) if sentence else []

            if len(matches) == 0:
                remaining.append(
                    {
                        "sentence": sentence,
                        "reason": "missing_word",
                        "best_match": None,
                    }
                )
                continue
            if len(matches) >= 2:
                remaining.append(
                    {
                        "sentence": sentence,
                        "reason": "multiple_occurrences",
                        "best_match": None,
                    }
                )
                continue

            # One-sense / no anchors: count check is enough.
            if not anchors or word_mean is None or len(anchors) <= 1:
                recovered.append(sentence)
                continue

            result = verify_sentence(
                sentence, word, synset_name, anchors, word_mean, tokenizer, model
            )
            if result["passed"]:
                recovered.append(sentence)
            else:
                own_score = result["own_score"]
                best_score = result["best_score"]
                remaining.append(
                    {
                        "sentence": sentence,
                        "reason": "wrong_sense",
                        "best_match": result["best_match"],
                        "own_score": None if own_score is None else round(own_score, 3),
                        "best_score": None if best_score is None else round(best_score, 3),
                    }
                )

        # Move recovered sentences into extras (no duplicates).
        already = list(extra.get(synset_name, []))
        merged, added = merge_sentences(already, recovered)
        extra[synset_name] = merged
        if remaining:
            still_rejected[synset_name] = remaining

        print(
            f"{synset_name}: recovered {added}, still rejected {len(remaining)}"
        )

    save_json_dict(OUTPUT_FILE, extra)
    save_json_dict(REJECTED_FILE, still_rejected)
    print("recheck complete")


def _call_with_retry(prompt):
    """Run one LLM JSON call with 1 retry; returns (data, error, elapsed_s)."""
    started = time.perf_counter()
    last_error = None
    for _attempt in range(2):
        try:
            data = call_llm_json(prompt)
            return data, None, time.perf_counter() - started
        except Exception as exc:
            last_error = exc
    return None, last_error, time.perf_counter() - started


def generate_for_pairs(pairs, table=None, matrix=None, word_means=None):
    # Programmatic entry: generate+verify sentences for (word, synset) pairs.
    # Returns how many sentences were newly added to extra_sentences.json.
    if not pairs:
        print("no senses need generation")
        return 0

    use_runpod = runpod_llm.is_configured()
    if not use_runpod and not ollama_json.ping():
        print(
            f"Ollama not reachable at {ollama_json.ollama_url()}; "
            "skipping sentence generation (definition/SemCor only)."
        )
        return 0

    nltk.download("wordnet", quiet=True)
    tokenizer, model = load_embedding_model()
    if table is None or matrix is None or word_means is None:
        table, matrix, word_means = load_vector_store()
    gone = merged_away_synsets(table)

    extra = load_json_dict(OUTPUT_FILE)
    rejected = load_json_dict(REJECTED_FILE)
    anchor_cache = {}

    processed = 0
    skipped = 0
    total_added = 0
    total_kept = 0
    total_missing = 0
    total_multiple = 0
    total_wrong = 0

    # Prepare all prompts and anchors up front so every LLM call can run in parallel.
    tasks = []
    for word, synset_name in pairs:
        if synset_name in gone:
            skipped += 1
            print(f"skip {synset_name}: merged into another sense")
            continue

        already = list(extra.get(synset_name, []))
        if len(already) >= SENTENCES_PER_SENSE:
            skipped += 1
            continue

        try:
            synset = wordnet.synset(synset_name)
        except Exception as exc:
            print(f"bad synset {synset_name}: {exc}")
            skipped += 1
            continue

        word_mean = word_means.get(word)
        if word not in anchor_cache:
            entries = sense_entries(table.get(word, {}))
            anchor_cache[word] = build_anchors_from_vectors(
                word, entries, matrix, word_mean, tokenizer, model
            )
        anchors = anchor_cache[word]
        prompt = build_prompt(word, synset)
        tasks.append((word, synset_name, already, anchors, word_mean, prompt))

    if not tasks:
        print(f"processed 0, skipped {skipped}, added 0 sentences")
        return 0

    concurrency = min(runpod_llm.DEFAULT_CONCURRENCY, len(tasks)) if use_runpod else 1
    backend_label = (
        f"RunPod Qwen (concurrency={concurrency})"
        if use_runpod
        else f"Ollama model: {ollama_json.ollama_model()}"
    )
    print(f"LLM backend: {backend_label} for {len(tasks)} sense(s)")

    wall_start = time.perf_counter()
    latencies = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_to_task = {
            pool.submit(_call_with_retry, task[5]): task for task in tasks
        }
        # Verify with DistilBERT and save on the main thread as each LLM call finishes.
        for future in concurrent.futures.as_completed(future_to_task):
            word, synset_name, already, anchors, word_mean, _prompt = future_to_task[future]
            data, last_error, elapsed_s = future.result()
            latencies.append(elapsed_s)

            if last_error is not None:
                print(f"failed {synset_name} ({elapsed_s:.2f}s): {last_error}")
                continue

            raw = data.get("sentences") if isinstance(data, dict) else None
            if not isinstance(raw, list):
                print(f"bad JSON for {synset_name} ({elapsed_s:.2f}s): missing sentences list")
                continue

            kept, rejected_rows, missing_n, multiple_n, wrong_n = filter_sentences(
                raw, word, synset_name, anchors, word_mean, tokenizer, model
            )
            rejected_n = missing_n + multiple_n + wrong_n
            total_kept += len(kept)
            total_missing += missing_n
            total_multiple += multiple_n
            total_wrong += wrong_n
            print(
                f"{synset_name} ({elapsed_s:.2f}s): kept {len(kept)}, rejected {rejected_n} "
                f"(missing {missing_n}, multiple {multiple_n}, wrong_sense {wrong_n})"
            )

            merged, added = merge_sentences(already, kept)
            extra[synset_name] = merged
            total_added += added
            processed += 1

            if rejected_rows:
                bucket = list(rejected.get(synset_name, []))
                bucket.extend(rejected_rows)
                rejected[synset_name] = bucket

            save_json_dict(OUTPUT_FILE, extra)
            save_json_dict(REJECTED_FILE, rejected)

    wall_s = time.perf_counter() - wall_start
    if latencies:
        print(
            f"LLM timing: wall={wall_s:.2f}s for {len(latencies)} call(s) "
            f"(min={min(latencies):.2f}s, median={statistics.median(latencies):.2f}s, "
            f"max={max(latencies):.2f}s)"
        )

    still_thin = [
        name for name, sentences in extra.items() if len(sentences) < 3
    ]
    print(
        f"processed {processed}, skipped {skipped}, "
        f"added {total_added} sentences, "
        f"kept {total_kept}, "
        f"rejected missing={total_missing} multiple={total_multiple} "
        f"wrong_sense={total_wrong}, "
        f"still under 3 sentences: {len(still_thin)}"
    )
    for name in still_thin:
        print(f"  thin: {name} ({len(extra.get(name, []))})")
    return total_added


def main():
    # CLI: generate for low_sentence_senses.txt + thin CanSwap senses.
    if not runpod_llm.is_configured() and not ollama_json.ping():
        print(f"Ollama is not reachable at {ollama_json.ollama_url()}")
        sys.exit(1)

    nltk.download("wordnet", quiet=True)
    table, matrix, word_means = load_vector_store()
    low_pairs = load_low_senses(INPUT_FILE)
    pairs = senses_needing_generation(low_pairs, table)
    generate_for_pairs(pairs, table=table, matrix=matrix, word_means=word_means)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "recheck":
        recheck_rejected()
    else:
        main()
