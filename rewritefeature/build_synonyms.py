"""Build synonyms.json from words.txt using WordNet + sense vectors.

Pipelines:
  python build_synonyms.py semcor  -> scan SemCor once, save semcor_index.json
  python build_synonyms.py         -> build synonyms.json with vectors
"""

import json
import os
import re
import sys

import nltk
from nltk.corpus import semcor, wordnet
from nltk.tree import Tree

import numpy as np

# Repo root so we can import reading_level.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from reading_level.word_frequency import grade_for_word, get_default_table
from vector_utils import (
    center_vector,
    compute_word_means,
    embed_target,
    has_synonyms,
    save_word_means,
    sense_entries,
    synonym_word_list,
)

# Embedding model used for sense vectors (loaded once per table build).
MODEL_NAME = "distilbert-base-uncased"
# If a sense has fewer real sentences than this, add a definition fallback.
MIN_SENTENCES = 3
# Synonym-bearing senses need at least this many sentences before CanSwap.
MIN_SWAP_SENTENCES = 5
# Definition substrings that auto-block a sense's synonyms (case-insensitive).
AUTO_BLOCK_TERMS = (
    "sexual",
    "intercourse",
    "drug",
    "narcotic",
    "mating",
    "mate with",
)
BLOCKED_SYNSETS_FILE = os.path.join(HERE, "blocked_synsets.txt")
BLOCKED_WORDS_FILE = os.path.join(HERE, "blocked_words.txt")


def dedupe_extra_sentences(extra):
    # Drop case-insensitive duplicate sentences within each synset.
    cleaned = {}
    for synset_name, sentences in extra.items():
        seen = set()
        unique = []
        for sentence in sentences:
            key = str(sentence).strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append(sentence)
        cleaned[synset_name] = unique
    return cleaned


def write_vectors_txt(table, matrix, word_means, path="sense_vectors.txt", meta=None):
    # Write a readable text dump so humans can open the vectors without NumPy.
    lines = []
    lines.append("# sense_vectors.txt — human-readable dump of sense_vectors.npy")
    lines.append(f"# shape: {matrix.shape[0]} rows x {matrix.shape[1]} dims")
    lines.append(f"# dtype: {matrix.dtype}")
    if meta:
        lines.append(f"# model: {meta.get('model')}")
        lines.append(f"# centering: {meta.get('centering')}")
    lines.append("# values rounded to 6 decimals for reading; .npy stays full precision")
    lines.append("")

    # Map each matrix row back to its word / synset label.
    by_row = {}
    for word, word_data in table.items():
        for entry in sense_entries(word_data):
            row = entry.get("VectorRow")
            if row is None:
                continue
            by_row[int(row)] = {
                "word": word,
                "synset": entry.get("Synset"),
                "pos": entry.get("POS"),
                "source": entry.get("VectorSource"),
                "definition": entry.get("Definition"),
            }

    # One mean vector per word.
    lines.append("## word_means")
    for word in sorted(word_means):
        mean = np.asarray(word_means[word])
        lines.append(f"### word={word}")
        lines.append(" ".join(f"{x:.6f}" for x in mean.tolist()))
        lines.append("")

    # One block per sense row.
    lines.append("## sense_vectors")
    for i in range(matrix.shape[0]):
        info = by_row.get(i, {})
        lines.append(
            "### row={i} word={word} synset={synset} pos={pos} source={source}".format(
                i=i,
                word=info.get("word", "?"),
                synset=info.get("synset", f"row_{i}"),
                pos=info.get("pos", "?"),
                source=info.get("source", "?"),
            )
        )
        definition = info.get("definition") or ""
        if definition:
            lines.append(f"# definition: {definition}")
        lines.append(" ".join(f"{x:.6f}" for x in matrix[i].tolist()))
        lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
        handle.write("\n")


def load_words(path):
    # Read one word per line: strip, lowercase, skip blanks and duplicates.
    words = []
    seen = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            word = line.strip().lower()
            if not word or word in seen:
                continue
            seen.add(word)
            words.append(word)
    return words


def load_line_set(path):
    # One item per line; skip blanks and # comments.
    items = set()
    try:
        handle = open(path, encoding="utf-8")
    except FileNotFoundError:
        return items
    with handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            items.add(line.lower())
    return items


def filter_synsets_for_word(word, synsets):
    # Keep only real lemmas of this word; drop named-entity instances.
    kept = []
    for synset in synsets:
        lemma_names = [lemma.name().lower() for lemma in synset.lemmas()]
        if word not in lemma_names:
            print(f"dropped (not a lemma): {word} {synset.name()}")
            continue
        if synset.instance_hypernyms():
            print(f"dropped (instance): {word} {synset.name()}")
            continue
        kept.append(synset)
    return kept


def scrub_blocked_synonyms(graded, blocked_words, removed_log):
    # Drop banned synonym strings from a grade -> list dict.
    cleaned = {}
    for grade, names in graded.items():
        kept = []
        for name in names:
            if name.lower() in blocked_words:
                removed_log.append(name)
                continue
            kept.append(name)
        if kept:
            cleaned[grade] = kept
    return cleaned


def apply_sense_blocks(word, entry, blocked_synsets, blocked_log):
    # Empty synonyms for listed / auto-blocked senses; keep the vector.
    synset_name = entry.get("Synset") or ""
    definition = (entry.get("Definition") or "").lower()
    reason = None
    if synset_name.lower() in blocked_synsets:
        reason = "blocked_synsets.txt"
    else:
        for term in AUTO_BLOCK_TERMS:
            if term in definition:
                reason = f"definition contains '{term}'"
                print(
                    f"auto-blocked: {word} {synset_name} {entry.get('Definition')}"
                )
                break
    if reason is None:
        return
    entry["Synonyms"] = {}
    entry["NeighborSynonyms"] = {}
    entry["Blocked"] = True
    blocked_log.append((word, synset_name, reason))


def print_safety_report(blocked_log, removed_log):
    print("SAFETY REPORT")
    if blocked_log:
        print("  blocked senses:")
        for word, synset_name, reason in blocked_log:
            print(f"    {word}  {synset_name}  ({reason})")
    else:
        print("  blocked senses: none")
    if removed_log:
        # Unique removed synonyms, stable order.
        seen = set()
        unique = []
        for name in removed_log:
            if name in seen:
                continue
            seen.add(name)
            unique.append(name)
        print("  removed synonyms:")
        for name in unique:
            print(f"    {name}")
    else:
        print("  removed synonyms: none")


def lemma_names_for_synset(synset, input_word, skip=None):
    # Collect lemma names with the filters from the spec (flat list).
    synonyms = []
    seen = set(skip or ())
    seen.add(input_word)
    for lemma in synset.lemmas():
        name = lemma.name()
        # Drop multi-word lemmas and proper nouns.
        if "_" in name or name[:1].isupper():
            continue
        name = name.lower()
        # Drop the input word itself and duplicates; keep first-seen order.
        if name in seen:
            continue
        seen.add(name)
        synonyms.append(name)
    return synonyms


def neighbor_lemma_names(synset, input_word, own_names):
    # Verbs: one-level hypernyms. Adjectives: similar_tos. Nouns: none.
    pos = synset.pos()
    if pos == "v":
        extras = synset.hypernyms()
    elif pos in ("a", "s"):
        extras = synset.similar_tos()
    else:
        extras = []
    names = []
    skip = set(own_names)
    skip.add(input_word)
    for extra in extras:
        for name in lemma_names_for_synset(extra, input_word, skip=skip):
            skip.add(name)
            names.append(name)
    return names


def bucket_synonyms_by_grade(names, table, dropped_seen):
    # Grade each synonym; drop OOV words; return grade-string -> list dict.
    buckets = {}
    for name in names:
        grade = grade_for_word(name, table)
        if grade is None:
            if name not in dropped_seen:
                print(f"dropped (no freq): {name}")
                dropped_seen.add(name)
            continue
        buckets.setdefault(grade, []).append(name)
    return {str(grade): buckets[grade] for grade in sorted(buckets)}


def get_sense_sentences(synset, extra, semcor_index, max_count=20):
    """Combine your own sentences, WordNet examples, and SemCor, without duplicates."""
    candidates = (extra.get(synset.name(), [])
                  + synset.examples()
                  + semcor_index.get(synset.name(), []))
    seen, out = set(), []
    for s in candidates:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:max_count]


def build_semcor_index(max_per_sense=20):
    """Map each WordNet synset name to example sentences from SemCor."""
    index = {}
    for sent in semcor.tagged_sents(tag="sem"):
        words, senses = [], []
        for chunk in sent:
            if isinstance(chunk, Tree):          # a sense-tagged chunk
                words.extend(chunk.leaves())
                label = chunk.label()
                if hasattr(label, "synset"):     # some labels are plain strings, not Lemmas
                    senses.append(label.synset().name())
            else:                                # untagged words (punctuation, etc.)
                words.extend(chunk)
        text = " ".join(words)
        for name in senses:
            bucket = index.setdefault(name, [])
            if len(bucket) < max_per_sense:
                bucket.append(text)
    return index


def build_sense_vector(sentences, target_words, tokenizer, model):
    """Average the target word's contextual vector across a sense's sentences.
    Returns a list of floats, or None if the word wasn't found in any sentence."""
    vectors = []

    for sentence in sentences:
        # Find the target word in the sentence. Tries each candidate in order
        # and allows endings like -s / -ed / -ing ("bank" matches "banks").
        match = None
        for word in target_words:
            match = re.search(rf"\b{re.escape(word)}\w*\b", sentence, re.IGNORECASE)
            if match:
                break
        if not match:
            print(f"target not found, skipping: {sentence!r}")
            continue
        start, end = match.span()

        # Same embed path as swap.py so stored and runtime vectors match.
        vec = embed_target(sentence, start, end, tokenizer, model)
        if vec is None:
            continue
        vectors.append(vec)

    if not vectors:
        return None

    # Average across sentences and renormalize to length 1.
    avg = np.mean(np.stack(vectors), axis=0)
    length = np.linalg.norm(avg)
    if length == 0:
        return None
    return (avg / length).tolist()


def definition_sentences(word, synset):
    # One plain definition sentence when SemCor / generated examples are scarce.
    pos = synset.pos()
    definition = synset.definition()
    if pos == "n":
        return f"A {word} is {definition}."
    if pos == "v":
        return f"To {word} means to {definition}."
    return f"{word.capitalize()} means {definition}."


def build_entry(
    synset, input_word, freq_table, dropped_seen, blocked_words, removed_log
):
    # One object per synset. VectorRow indexes into sense_vectors.npy later.
    own_names = lemma_names_for_synset(synset, input_word)
    graded = bucket_synonyms_by_grade(own_names, freq_table, dropped_seen)
    graded = scrub_blocked_synonyms(graded, blocked_words, removed_log)
    neighbor_names = neighbor_lemma_names(synset, input_word, own_names)
    neighbors = bucket_synonyms_by_grade(neighbor_names, freq_table, dropped_seen)
    neighbors = scrub_blocked_synonyms(neighbors, blocked_words, removed_log)
    return {
        "VectorRow": None,
        "VectorSource": None,
        "Synset": synset.name(),
        "POS": synset.pos(),
        "Definition": synset.definition(),
        "Synonyms": graded,
        "NeighborSynonyms": neighbors,
        "NumSentences": 0,
        "CanSwap": False,
    }


def print_neighbor_report(table):
    # Which extra lemmas came from a hypernym / similar_to, not the synset itself.
    print("NEIGHBOR REPORT")
    any_added = False
    for word, word_data in table.items():
        for entry in sense_entries(word_data):
            names = synonym_word_list(entry.get("NeighborSynonyms"))
            if not names:
                continue
            any_added = True
            print(f"  {word}  {entry.get('Synset')}: {', '.join(names)}")
    if not any_added:
        print("  none")


def set_can_swap(entry, entries):
    # Sole POS sense needs no WSD, so it does not need a thick sentence set.
    pos = entry.get("POS")
    sole_for_pos = sum(1 for other in entries if other.get("POS") == pos) == 1
    enough = (
        entry.get("NumSentences", 0) >= MIN_SWAP_SENTENCES or sole_for_pos
    )
    entry["CanSwap"] = (
        has_synonyms(entry.get("Synonyms"))
        and not entry.get("Blocked", False)
        and enough
    )


def print_cannot_swap_report(table):
    # Senses that have synonyms but cannot swap yet (thin or blocked).
    cannot = []
    with_synonyms = 0
    can_swap = 0
    for word, word_data in table.items():
        for entry in sense_entries(word_data):
            if not has_synonyms(entry.get("Synonyms")):
                continue
            with_synonyms += 1
            if entry.get("CanSwap"):
                can_swap += 1
                continue
            cannot.append(
                (
                    word,
                    entry.get("Synset"),
                    entry.get("NumSentences", 0),
                )
            )
    if cannot:
        print("CANNOT SWAP")
        for word, synset_name, count in cannot:
            print(f"  {word}  {synset_name}  NumSentences={count}")
    else:
        print("CANNOT SWAP: none")
    print(f"{can_swap} of {with_synonyms} swappable senses can swap")


def print_grade_report(table):
    # Per-word dump of WordGrade and each sense's graded synonyms.
    print("GRADE REPORT")
    for word, word_data in table.items():
        word_grade = (
            word_data.get("WordGrade") if isinstance(word_data, dict) else None
        )
        parts = []
        for entry in sense_entries(word_data):
            synset_name = entry.get("Synset")
            synonyms = entry.get("Synonyms") or {}
            if not has_synonyms(synonyms):
                parts.append(f"{synset_name}: {{}}")
                continue
            buckets = []
            for grade in sorted(synonyms, key=lambda g: int(g)):
                buckets.append(f"{grade}:{synonyms[grade]}")
            parts.append(f"{synset_name}: " + " ".join(buckets))
        print(f"  {word} ({word_grade}) -> " + " | ".join(parts))


def validate_synonyms_table(table, num_rows):
    # Check required keys and that VectorRow indexes stay in range.
    required = (
        "VectorRow",
        "VectorSource",
        "Synset",
        "POS",
        "Definition",
        "Synonyms",
        "NeighborSynonyms",
        "NumSentences",
        "CanSwap",
    )
    problems = []
    for word, word_data in table.items():
        if not isinstance(word_data, dict) or "Senses" not in word_data:
            problems.append(f"{word}: missing word-level Senses wrapper")
        if not isinstance(word_data, dict) or "WordGrade" not in word_data:
            problems.append(f"{word}: missing word-level WordGrade")
        for entry in sense_entries(word_data):
            synset_name = entry.get("Synset", "?")
            for key in required:
                if key not in entry:
                    problems.append(f"{word}/{synset_name}: missing key {key}")
            row = entry.get("VectorRow")
            if row is not None and (not isinstance(row, int) or row < 0 or row >= num_rows):
                problems.append(
                    f"{word}/{synset_name}: VectorRow {row} out of range "
                    f"(num_rows={num_rows})"
                )
    if problems:
        print("VALIDATION FAILED")
        for problem in problems:
            print(f"  {problem}")
    else:
        print("VALIDATION OK")


def build_semcor_cache():
    # Pipeline 1: scan SemCor once and save the index for later builds.

    # Step 1: make sure SemCor and WordNet data are available.
    nltk.download("semcor", quiet=True)
    nltk.download("wordnet", quiet=True)

    # Step 2: build the synset -> sentences map.
    index = build_semcor_index()

    # Step 3: save it so pipeline 2 can load it without rescanning.
    with open("semcor_index.json", "w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2)
        handle.write("\n")

    # Step 4: report how many synsets got at least one sentence.
    with_sentences = sum(1 for sentences in index.values() if sentences)
    print(f"semcor cache: {with_sentences} synsets with at least one sentence")


def build_table():
    # Pipeline 2: build synonyms.json with synonyms and sense vectors.

    # Step 1: make sure WordNet data is available.
    nltk.download("wordnet", quiet=True)

    # Step 2: load the word list.
    words = load_words("words.txt")

    # Step 3: load the SemCor cache (must run pipeline 1 first).
    try:
        with open("semcor_index.json", encoding="utf-8") as handle:
            semcor_index = json.load(handle)
    except FileNotFoundError:
        print("semcor_index.json not found. Run: python build_synonyms.py semcor")
        return

    # Step 4: load optional extra sentences, or start empty.
    try:
        with open("extra_sentences.json", encoding="utf-8") as handle:
            extra = json.load(handle)
    except FileNotFoundError:
        extra = {}
    # Drop case-insensitive duplicates within each synset.
    extra = dedupe_extra_sentences(extra)

    # Step 5: load the embedding model once, before the word loop.
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()

    result = {}
    skipped = 0
    total_synsets = 0
    words_with_vectors = 0
    low_sentence_senses = []
    # How many vectors came from each sentence source.
    source_counts = {"sentences": 0, "generated": 0, "definition": 0}
    # Rows will become sense_vectors.npy after per-word mean-centering.
    vector_rows = []
    # Which surface word owns each row (same order as vector_rows).
    row_words = []
    # Frequency table for grade buckets; track OOV drops once each.
    freq_table = get_default_table()
    dropped_seen = set()
    blocked_synsets = load_line_set(BLOCKED_SYNSETS_FILE)
    blocked_words = load_line_set(BLOCKED_WORDS_FILE)
    blocked_log = []
    removed_log = []

    # Step 6: build entries (and vectors when a word is ambiguous).
    for word in words:
        # 6a. Look up WordNet senses; drop non-lemmas and named instances.
        synsets = filter_synsets_for_word(word, wordnet.synsets(word))
        if not synsets:
            print(f"no synsets: {word}")
            skipped += 1
            continue

        # 6b. One entry per synset (graded, OOV-dropped, banned synonyms scrubbed).
        entries = [
            build_entry(
                synset,
                word,
                freq_table,
                dropped_seen,
                blocked_words,
                removed_log,
            )
            for synset in synsets
        ]
        total_synsets += len(entries)

        # 6c. Only compute vectors when the word is ambiguous and has synonyms.
        needs_vectors = (
            len(synsets) > 1
            and any(has_synonyms(entry["Synonyms"]) for entry in entries)
        )

        # 6d. Build a vector for every entry of this word when needed.
        if needs_vectors:
            words_with_vectors += 1
            for synset, entry in zip(synsets, entries):
                # Gather SemCor / WordNet / LLM-extra sentences (unchanged helper).
                sentences = get_sense_sentences(synset, extra, semcor_index)
                extra_set = set(extra.get(synset.name(), []))
                # Tag where the examples came from before any definition pad.
                if any(sentence in extra_set for sentence in sentences):
                    source = "generated"
                elif sentences:
                    source = "sentences"
                else:
                    source = None

                # Queue senses that still need more real LLM examples later.
                needs_more = len(sentences) < MIN_SENTENCES
                needs_swap = (
                    has_synonyms(entry["Synonyms"])
                    and len(sentences) < MIN_SWAP_SENTENCES
                )
                if needs_more or needs_swap:
                    low_sentence_senses.append((word, synset.name()))

                # Pad with a definition sentence when examples are scarce.
                if len(sentences) < MIN_SENTENCES:
                    definition_sentence = definition_sentences(word, synset)
                    if definition_sentence not in sentences:
                        sentences = list(sentences) + [definition_sentence]
                    # Only mark "definition" when nothing else was available.
                    if source is None:
                        source = "definition"

                target_words = [word] + synonym_word_list(entry["Synonyms"])
                vector = build_sense_vector(
                    sentences, target_words, tokenizer, model
                )
                # Store the row index in JSON; the floats go into vector_rows.
                if vector is not None:
                    entry["VectorRow"] = len(vector_rows)
                    entry["VectorSource"] = source
                    # How many deduped sentences went into building this vector.
                    entry["NumSentences"] = len(sentences)
                    vector_rows.append(vector)
                    row_words.append(word)
                    if source in source_counts:
                        source_counts[source] += 1
                else:
                    entry["NumSentences"] = 0

        # 6e. Block unsafe senses after vectors are assigned (keep the row).
        for entry in entries:
            apply_sense_blocks(word, entry, blocked_synsets, blocked_log)
            set_can_swap(entry, entries)

        result[word] = {
            "WordGrade": grade_for_word(word, freq_table),
            "Senses": entries,
        }

    # Step 7: per-word mean-center sense vectors and save the NumPy files.
    matrix_shape = None
    if not vector_rows:
        print("no sense vectors built; skipping sense_vectors.npy / word_means.npz")
    else:
        M = np.array(vector_rows, dtype=np.float32)
        # One mean per word from that word's raw (unit) sense vectors only.
        word_means = compute_word_means(M, row_words)

        # Note when a word has exactly two vectored senses (they become opposites).
        counts = {}
        for word in row_words:
            counts[word] = counts.get(word, 0) + 1
        for word, count in sorted(counts.items()):
            if count == 2:
                print(
                    f"word {word} has 2 senses, centered vectors are opposites"
                )

        # Center each row with its own word mean, then renormalize.
        centered_rows = []
        for i, word in enumerate(row_words):
            centered_rows.append(center_vector(M[i], word_means[word]))
        M_centered = np.asarray(centered_rows, dtype=np.float32)

        np.save("sense_vectors.npy", M_centered.astype(np.float32))
        save_word_means(word_means, "word_means.npz")
        matrix_shape = M_centered.shape

        # Step 8: small metadata file so a later model change is easy to spot.
        meta = {
            "model": MODEL_NAME,
            "vector_dim": int(M_centered.shape[1]),
            "num_rows": int(M_centered.shape[0]),
            "centering": "per_word",
        }
        with open("vectors_meta.json", "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
            handle.write("\n")

        # Also write a plain-text dump for human review in an editor.
        write_vectors_txt(result, M_centered, word_means, meta=meta)

    # Step 9: write the synonym table (small now that vectors are out).
    with open("synonyms.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    # Step 10: write senses that need more example sentences later.
    # Each line is word<TAB>synset so the generator knows the surface word.
    with open("low_sentence_senses.txt", "w", encoding="utf-8") as handle:
        for word, synset_name in low_sentence_senses:
            handle.write(f"{word}\t{synset_name}\n")

    # Step 11: short summary, including matrix shape and file sizes.
    vectors_kb = (
        os.path.getsize("sense_vectors.npy") / 1024
        if os.path.exists("sense_vectors.npy")
        else 0.0
    )
    synonyms_kb = os.path.getsize("synonyms.json") / 1024
    print(
        f"processed {len(words)} words, "
        f"skipped {skipped}, "
        f"wrote {total_synsets} synsets, "
        f"vectored {words_with_vectors} words, "
        f"sources sentences={source_counts['sentences']} "
        f"generated={source_counts['generated']} "
        f"definition={source_counts['definition']}, "
        f"low-sentence senses {len(low_sentence_senses)}, "
        f"model {MODEL_NAME}, "
        f"matrix shape {matrix_shape}, "
        f"sense_vectors.npy {vectors_kb:.1f} KB, "
        f"synonyms.json {synonyms_kb:.1f} KB"
    )

    # Step 12: synonym-bearing senses that are not ready to swap.
    print_cannot_swap_report(result)

    # Step 13: grade buckets per word / sense.
    print_grade_report(result)

    # Step 14: hypernym / similar_to extras (not used for CanSwap).
    print_neighbor_report(result)

    # Step 15: blocked senses and scrubbed synonyms.
    print_safety_report(blocked_log, removed_log)

    # Step 16: sanity-check the saved table against the matrix size.
    num_rows = int(matrix_shape[0]) if matrix_shape else 0
    validate_synonyms_table(result, num_rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "semcor":
        build_semcor_cache()
    else:
        build_table()
