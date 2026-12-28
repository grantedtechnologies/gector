"""Lower a passage toward a target grade by swapping hard words for easier synonyms.

Reads word documents from Cosmos only; the table is built offline by
GrantedReading rebuild_table/.

Usage:
  python swap.py sampletext.txt 3
  python swap.py sampletext.txt 3 --debug
"""

import argparse
import difflib
import json
import os
import sys

import numpy as np
import spacy
import torch
import torch.nn.functional as F
from lemminflect import getInflection
from transformers import AutoModel, AutoTokenizer, DistilBertForMaskedLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

from wordtable import cosmos_words
from wordtable.lexicon import POS_TO_WN, discover_missing_lemmas
from wordtable.vectors import (
    EMBEDDING_MODEL,
    VECTOR_DIM,
    center_vector,
    embed_target,
    sense_entries,
)
from wordtable.domain_nouns import is_domain_noun
from reading_level.score import (
    Band,
    LEXILE_COEF_SENTENCE_LENGTH,
    LEXILE_COEF_WORD_FREQ,
    LEXILE_INTERCEPT,
    grade_to_lexile,
    planning_score,
    target_band,
)
from reading_level.sentences import mean_sentence_length
from reading_level.word_frequency import (
    grade_for_word,
    get_default_table,
)
from grammar_repair import repair_grammar

# --- constants ---
MARGIN = 0.10  # top sense must beat 2nd sense by this much, or merge only if all CanSwap
MIN_FIT = -2.25  # accepted as-is
MIN_FIT_GRAY = -3.5  # -3.5 <= fit < -2.25 = provisional: only kept if a grammar repair fixes it (grammar near-misses like "at morning" / "an baby"; meaning errors like "attended" won't be changed by repair and get reverted). Exception: lower_passage pass 3 keeps them unconfirmed when the passage is still above band.
MIN_FIT_PASS2 = 0.0  # pass 2 only allows swaps that sound at least as natural as the original; no gray zone
MIN_FIT_NEIGHBOR = 0.0  # hypernym / similar_to lemmas must sound at least as natural as the original
MIN_FIT_PHRASE = -1.0  # default phrase floor; override with PHRASE_MIN_FIT
# Light verbs are too vague to stand in as neighbor replacements.
BLOCKED_NEIGHBORS = {
    "be", "have", "do", "get", "go", "make", "take", "give", "put", "set",
}
SOURCE_RANK = {"synonym": 0, "phrase": 1, "neighbor": 2}
MIN_IMPACT = 0.15  # 0.3 blocked good swaps like selected -> chose (0.226); 0.15 still blocks no-gain swaps.
FIT_TIE = 0.5  # among full fixes, grades only break ties within this of the best fit
# Swap stop band is tighter than score.py's ±0.5 display band — aim nearer the target center.
SWAP_BAND_HALF_WIDTH = 0.25
PROTECTED_WORDS = set()  # words never to swap (e.g. vocab being taught)
# Domain nouns skipped by find_candidates this run: {"word", "lemma", "category"}.
PROTECTED_DOMAIN_NOUNS = []
# Words the swapper wanted but that are not in the Cosmos table this passage.
MISSES = []


def clear_misses():
    MISSES.clear()


def collected_misses():
    # One miss per lemma for the whole passage.
    unique = []
    seen = set()
    for miss in MISSES:
        lemma = miss["lemma"]
        if lemma in seen:
            continue
        seen.add(lemma)
        unique.append(miss)
    return unique


def _note_miss(lemma, pos, sentence, reason="not_in_table"):
    MISSES.append(
        {"lemma": lemma, "pos": pos, "sentence": sentence, "reason": reason}
    )


def _unique_protected_domain_nouns():
    # find_candidates can see the same word on more than one pass.
    seen = set()
    unique = []
    for item in PROTECTED_DOMAIN_NOUNS:
        key = (item["word"].lower(), item["category"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique
# direction="raise": prefer synonyms only 1-2 grades harder than the original word,
# and never pick one more than RAISE_MAX_OVER_TARGET grades above the target.
RAISE_PREFERRED_GAP = (1, 2)
RAISE_MAX_OVER_TARGET = 1

# Same model the offline builder embeds with, so sense vectors are comparable.
MODEL_NAME = EMBEDDING_MODEL
# Penn tags that are already base forms — use the synonym as-is if inflection fails.
BASE_TAGS = {"NN", "VB", "JJ", "RB"}
VOWELS = set("aeiouAEIOU")

# --- load once ---
nlp = spacy.load("en_core_web_sm")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# One model: .distilbert for embeddings, full model for masked-LM fit scores.
mlm_model = DistilBertForMaskedLM.from_pretrained(MODEL_NAME)
mlm_model.eval()

# Empty until a caller loads a passage's words from Cosmos
# (leveler.py per request, or use_cosmos_words below for command-line runs).
synonym_table, sense_matrix, word_means = {}, np.zeros((0, VECTOR_DIM), dtype=np.float32), {}
freq_table = get_default_table()

# Experiment counters. Selection logic is unchanged; these only record what B saw.
PHRASE_CANDIDATES_CONSIDERED = 0
PHRASE_CANDIDATES_REJECTED = {}
PHRASE_CANDIDATES_APPLIED = 0


def reset_phrase_stats():
    global PHRASE_CANDIDATES_CONSIDERED, PHRASE_CANDIDATES_APPLIED
    PHRASE_CANDIDATES_CONSIDERED = 0
    PHRASE_CANDIDATES_APPLIED = 0
    PHRASE_CANDIDATES_REJECTED.clear()


def _note_phrase_reject(reason):
    PHRASE_CANDIDATES_REJECTED[reason] = PHRASE_CANDIDATES_REJECTED.get(reason, 0) + 1


def use_cosmos_words(passage, target_grade):
    """Read the passage's hard words from Cosmos into this module's table.

    Read-only: words Cosmos doesn't have are returned as missing, never built.
    """
    global synonym_table, sense_matrix, word_means
    lemmas = discover_missing_lemmas(passage, target_grade, {}, nlp, freq_table)
    docs, missing = cosmos_words.fetch_words(lemmas)
    synonym_table, sense_matrix, word_means = cosmos_words.documents_to_store(docs)
    # Misses are queued once after the passage finishes (record_misses).
    return [doc["word"] for doc in docs], missing


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def reject(candidate, reason, **extra):
    # Shared shape so every rejection is easy to log the same way.
    out = {
        "id": candidate["id"],
        "word": candidate["word"],
        "sentence": candidate.get("sentence"),
        "status": "rejected",
        "reason": reason,
    }
    out.update(extra)
    return out


def append_miss(lemma):
    # Track lemmas missing from the word table so we know what to add later.
    path = os.path.join(HERE, "miss_log.txt")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(lemma + "\n")


def is_phrasal_verb_piece(token):
    # Phrasal verbs ("fired up") change meaning when only one piece is swapped.
    if token.dep_ == "prt":
        return True
    if token.pos_ == "VERB" and any(child.dep_ == "prt" for child in token.children):
        return True
    return False


def article_matching(next_word, like=None):
    # "an" before a vowel sound letter; keep the original article's capitalization.
    if not next_word or not next_word[0].isalpha():
        return like
    article = "an" if next_word[0] in VOWELS else "a"
    if like and like[:1].isupper():
        article = article.capitalize()
    return article


def apply_leading_article(text, word_start, new_word):
    # If the token before this slot is a/an, rewrite it to match `new_word`.
    i = word_start - 1
    while i >= 0 and text[i].isspace():
        i -= 1
    if i < 0:
        return text, word_start
    end_prev = i + 1
    while i >= 0 and not text[i].isspace():
        i -= 1
    start_prev = i + 1
    prev = text[start_prev:end_prev]
    if prev.lower() not in ("a", "an"):
        return text, word_start
    article = article_matching(new_word, prev)
    if article is None or article == prev:
        return text, word_start
    text = text[:start_prev] + article + text[end_prev:]
    return text, word_start + (len(article) - (end_prev - start_prev))


def masked_logprob(sentence, start, end, word, tokenizer, model):
    # Score how natural `word` is in this slot: mask its wordpieces, average
    # their log-probs under the MLM. start/end are offsets into `sentence`.
    text = sentence[:start] + word + sentence[end:]
    text, new_start = apply_leading_article(text, start, word)
    new_end = new_start + len(word)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
    )
    offsets = inputs.pop("offset_mapping")[0]
    input_ids = inputs["input_ids"][0].clone()
    attention_mask = inputs["attention_mask"]

    keep = [
        i
        for i, (s, e) in enumerate(offsets.tolist())
        if e > s and s < new_end and e > new_start
    ]
    if not keep:
        return None

    masked = input_ids.clone()
    for i in keep:
        masked[i] = tokenizer.mask_token_id

    with torch.no_grad():
        logits = model(input_ids=masked.unsqueeze(0), attention_mask=attention_mask).logits[0]

    # Average piece log-probs so multi-piece words aren't unfairly penalized.
    total = 0.0
    for i in keep:
        log_probs = F.log_softmax(logits[i], dim=-1)
        total += log_probs[input_ids[i]].item()
    return total / len(keep)


def inflect_synonym(syn, tag):
    # Match tense/number, but only keep forms that exist in the frequency table.
    # lemminflect may list a rare form first (quitted); pick the most common.
    forms = list(getInflection(syn, tag=tag) or [])
    if tag in BASE_TAGS and syn not in forms:
        forms.append(syn)
    known = [form for form in forms if freq_table.contains(form)]
    if not known:
        return None
    return max(known, key=freq_table.logfreq)


# ---------------------------------------------------------------------------
# FUNCTION 1
# ---------------------------------------------------------------------------

def find_candidates(passage, target_grade, pass_number=1, id_start=0, direction="lower"):
    # Pass 1: words harder than the target. Pass 2: already at/below target (but not grade 0).
    # direction="raise": words easier than the target (one pass).
    doc = nlp(passage)
    candidates = []
    next_id = id_start

    for sent_index, sent in enumerate(doc.sents):
        for token in sent:
            if token.pos_ not in POS_TO_WN:
                continue
            # Proper nouns are names — swapping them would change who/what.
            if token.pos_ == "PROPN":
                continue
            if is_phrasal_verb_piece(token):
                continue

            lemma = token.lemma_.lower()
            if lemma in PROTECTED_WORDS:
                continue
            # Domain nouns (kelp, lobster, ...) are the topic, not a hard word to replace.
            is_domain, category = is_domain_noun(token, target_grade)
            if is_domain:
                PROTECTED_DOMAIN_NOUNS.append(
                    {"word": token.text, "lemma": lemma, "category": category}
                )
                continue
            word_grade = grade_for_word(lemma, freq_table)
            # None means unknown frequency — don't treat as a safe swap target.
            if word_grade is None:
                continue
            if direction == "raise":
                if not (0 < word_grade < target_grade):
                    continue
            elif pass_number == 1:
                if word_grade <= target_grade:
                    continue
            else:
                if not (0 < word_grade <= target_grade):
                    continue
            # Not a domain noun or proper noun (those already continued above).
            if lemma not in synonym_table:
                _note_miss(lemma, token.pos_, sent.text, "not_in_table")
                continue

            candidates.append(
                {
                    "id": next_id,
                    "pass": pass_number,
                    "sent_index": sent_index,
                    "sentence": sent.text,
                    "sent_start": sent.start_char,
                    "start": token.idx,
                    "end": token.idx + len(token.text),
                    "word": token.text,
                    "lemma": lemma,
                    "pos": token.pos_,
                    "tag": token.tag_,
                    "wn_pos": list(POS_TO_WN[token.pos_]),
                    "word_grade": word_grade,
                    "has_dobj": any(child.dep_ == "dobj" for child in token.children),
                }
            )
            next_id += 1

    return candidates


# ---------------------------------------------------------------------------
# FUNCTION 2 helpers + evaluate_candidate
# ---------------------------------------------------------------------------

def synonym_word_grades(sense, field="Synonyms"):
    # Flatten grade buckets to word -> lowest grade seen.
    out = {}
    for grade_key, words in (sense.get(field) or {}).items():
        grade = int(grade_key)
        for syn in words or []:
            if syn not in out or grade < out[syn]:
                out[syn] = grade
    return out


def intersect_grade_maps(maps):
    # Keep only words that appear in every map; take the lowest grade.
    if not maps:
        return {}
    shared = set(maps[0])
    for mapping in maps[1:]:
        shared &= set(mapping)
    buckets = {}
    for syn in shared:
        grade = min(mapping[syn] for mapping in maps)
        buckets.setdefault(str(grade), []).append(syn)
    return buckets


def intersect_senses(senses):
    # Keep only synonyms / neighbors that appear in EVERY merged sense.
    names = [s.get("Synset") or "?" for s in senses]
    return {
        "Synset": "+".join(names),
        "Synonyms": intersect_grade_maps(
            [synonym_word_grades(s, "Synonyms") for s in senses]
        ),
        "NeighborSynonyms": intersect_grade_maps(
            [synonym_word_grades(s, "NeighborSynonyms") for s in senses]
        ),
        "CanSwap": True,
        "Blocked": False,
        "PhraseSynonyms": _union_phrases(senses),
        "PhraseStatus": _merged_phrase_status(senses),
    }


def _union_phrases(senses):
    # Keep a phrase only when every merged sense lists it, so an ambiguous
    # cluster does not pick up a phrase that fits only one meaning.
    maps = []
    for sense in senses:
        items = {}
        for grade_key, rows in (sense.get("PhraseSynonyms") or {}).items():
            for row in rows or []:
                if isinstance(row, dict) and row.get("phrase"):
                    items[row["phrase"]] = (str(grade_key), row)
        maps.append(items)
    if not maps:
        return {}
    shared = set(maps[0])
    for mapping in maps[1:]:
        shared &= set(mapping)
    buckets = {}
    for phrase in shared:
        grade, row = maps[0][phrase]
        buckets.setdefault(grade, []).append(row)
    return buckets


def _merged_phrase_status(senses):
    statuses = {(s.get("PhraseStatus") or "").strip().lower() for s in senses}
    if statuses == {"live"}:
        return "live"
    if "live" in statuses or "built" in statuses:
        return "built"
    return ""


def pick_sense(candidate, entry):
    # One sense, or intersect nearby CanSwap senses when the top two are close.
    senses = [
        s
        for s in sense_entries(entry)
        if s.get("POS") in candidate["wn_pos"]
    ]
    if not senses:
        return None, 0.0, "no_pos_sense"

    if len(senses) == 1:
        return senses[0], 1.0, None

    lemma = candidate["lemma"]
    if lemma not in word_means:
        return None, 0.0, "no_vectors"

    rel_start = candidate["start"] - candidate["sent_start"]
    rel_end = candidate["end"] - candidate["sent_start"]
    raw = embed_target(
        candidate["sentence"],
        rel_start,
        rel_end,
        tokenizer,
        mlm_model.distilbert,
    )
    if raw is None:
        return None, 0.0, "embed_failed"

    query = center_vector(raw, word_means[lemma])

    scored = []
    for sense in senses:
        row = sense.get("VectorRow")
        if row is None or row < 0 or row >= len(sense_matrix):
            continue
        score = float(np.dot(query, sense_matrix[row]))
        scored.append((score, sense))

    if not scored:
        return None, 0.0, "no_vectors"

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_sense = scored[0]
    second = scored[1][0] if len(scored) > 1 else -1.0
    confidence = top_score - second
    needed = MARGIN
    # Config E: an uncommon sense needs a clearer win than the usual MARGIN.
    if _flag("SENSE_PRIOR", False):
        common = _most_common_synset(lemma, top_sense.get("POS"))
        if common and top_sense.get("Synset") != common:
            needed = 2 * MARGIN
    if confidence >= needed:
        return top_sense, confidence, None

    # An uncommon sense that missed the 2x MARGIN prior must not come back
    # through the usual merge path. dish -> bag is this case: margin 0.145
    # beats MARGIN 0.10, but not 2 x MARGIN, and the cluster is only that
    # one uncommon sense.
    if needed > MARGIN:
        return None, confidence, "low_confidence"

    # Ambiguous: merge only if every nearby sense is swap-eligible.
    cluster = [sense for score, sense in scored if score >= top_score - MARGIN]
    if cluster and all(
        s.get("CanSwap") and not s.get("Blocked") for s in cluster
    ):
        return intersect_senses(cluster), confidence, None
    return None, confidence, "low_confidence"


def pick_best_synonym(fitted, target_grade):
    # Same selection as before: full fixes by fit, else largest impact.
    full_fixes = [row for row in fitted if row["syn_grade"] <= target_grade]
    if full_fixes:
        # Naturalness beats grade precision (used a map > applied a map).
        best_fit = max(row["fit"] for row in full_fixes)
        tied = [row for row in full_fixes if row["fit"] >= best_fit - FIT_TIE]
        # Source wins first (synonym > phrase > neighbor), then grade closeness.
        tied.sort(key=lambda row: (
            SOURCE_RANK.get(row.get("source"), 9),
            abs(row["syn_grade"] - target_grade),
            -row["fit"],
            row.get("synonym") or "",
        ))
        chosen = tied[0]
        chosen["full_fix"] = True
        return chosen
    fitted.sort(key=lambda row: (row["impact"], row["fit"], row.get("synonym") or ""), reverse=True)
    chosen = fitted[0]
    chosen["full_fix"] = False
    return chosen


def pick_harder_synonym(fitted, word_grade):
    # direction="raise": prefer 1-2 grades above the original, then the most natural fit.
    low, high = RAISE_PREFERRED_GAP
    preferred = [row for row in fitted if low <= row["syn_grade"] - word_grade <= high]
    pool = preferred or fitted
    best_fit = max(row["fit"] for row in pool)
    tied = [row for row in pool if row["fit"] >= best_fit - FIT_TIE]
    tied.sort(key=lambda row: (row["syn_grade"] - word_grade, -row["fit"], row.get("synonym") or ""))
    chosen = tied[0]
    chosen["full_fix"] = bool(preferred)
    return chosen


def _flag(name, default=False):
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes")


def use_phrases():
    return _flag("USE_PHRASES", False)


def phrase_min_fit():
    # Sweep setting: how weak a phrase fit may be before phrase_poor_fit.
    raw = (os.getenv("PHRASE_MIN_FIT") or "").strip()
    if not raw:
        return MIN_FIT_PHRASE
    return float(raw)


def min_grade_gap():
    # Default 1 keeps the old rule: replacement grade must be strictly easier.
    # MIN_GRADE_GAP=2 means the replacement must be at least 2 grades easier.
    raw = (os.getenv("MIN_GRADE_GAP") or "").strip()
    if not raw:
        return 1
    return max(1, int(raw))


def _easier_enough(grade, word_grade):
    if word_grade is None:
        return False
    return (word_grade - grade) >= min_grade_gap()


def _sense_has_phrases(sense):
    return phrases_allowed(sense) and any((sense.get("PhraseSynonyms") or {}).values())


def _most_common_synset(lemma, pos):
    # WordNet lists the most common sense first for that POS.
    try:
        from nltk.corpus import wordnet

        # Satellite adjectives ("s") share the adjective list in WordNet.
        lookup = "a" if pos == "s" else pos
        synsets = wordnet.synsets(lemma, pos=lookup)
    except Exception:
        return None
    return synsets[0].name() if synsets else None


def phrases_allowed(sense):
    # Production uses only reviewed "live" phrases. The experiment may also
    # use "built" phrases when ALLOW_UNREVIEWED_PHRASES is on.
    status = (sense.get("PhraseStatus") or "").strip().lower()
    if status == "live":
        return True
    return status == "built" and _flag("ALLOW_UNREVIEWED_PHRASES", False)


def inflect_phrase(phrase, head, tag):
    # Inflect only the head word; the rest of the phrase stays as written.
    inflected_head = inflect_synonym(head, tag)
    if inflected_head is None:
        return None
    parts = phrase.split()
    replaced = False
    out = []
    for part in parts:
        bare = part.lower().strip(".,;:!?")
        if not replaced and bare == head.lower():
            out.append(inflected_head)
            replaced = True
        else:
            out.append(part)
    return " ".join(out) if replaced else None


def phrase_impact(phrase, original):
    words = [w for w in phrase.split() if w]
    if not words:
        return None
    average = sum(freq_table.logfreq(w) for w in words) / len(words)
    return average - freq_table.logfreq(original)


def phrase_head_pos_ok(sentence, start, end, inflected, head, original_pos):
    # Substitute the phrase, parse, and require the head to keep the original POS.
    new_text = sentence[:start] + inflected + sentence[end:]
    doc = nlp(new_text)
    head_l = (head or "").lower()
    for tok in doc:
        if tok.idx < start or tok.idx >= start + len(inflected):
            continue
        if tok.lemma_.lower() == head_l or tok.text.lower() == head_l:
            return tok.pos_ == original_pos
    return False


def phrase_candidates(sense, candidate, target_grade):
    # Easier phrases for this sense, skipping intransitive phrases after a verb with an object.
    if not use_phrases() or not phrases_allowed(sense):
        return []
    word_grade = candidate.get("word_grade")
    rows = []
    for grade_key, items in (sense.get("PhraseSynonyms") or {}).items():
        grade = int(grade_key)
        if not _easier_enough(grade, word_grade):
            continue
        for item in items or []:
            if not isinstance(item, dict):
                continue
            if candidate.get("has_dobj") and not item.get("transitive_ok"):
                continue
            phrase = (item.get("phrase") or "").strip()
            head = (item.get("head") or "").strip()
            if phrase and head:
                rows.append((phrase, head, grade))
    return rows


def choose_synonym(sense, candidate, target_grade, min_fit=MIN_FIT, allow_gray=False, direction="lower"):
    # Priority when lowering: true synonyms, then phrases, then neighbor words.
    # direction="raise": harder synonyms only (phrases are a lowering tool).
    global PHRASE_CANDIDATES_CONSIDERED, PHRASE_CANDIDATES_APPLIED
    word_grade = candidate.get("word_grade")
    raise_level = direction == "raise"
    easier = []
    seen = set()
    sources = (("synonym", "Synonyms"),) if raise_level else (
        ("synonym", "Synonyms"),
        ("neighbor", "NeighborSynonyms"),
    )
    for source, field in sources:
        for grade_key, words in (sense.get(field) or {}).items():
            grade = int(grade_key)
            if word_grade is None:
                continue
            if raise_level:
                if grade <= word_grade or grade > target_grade + RAISE_MAX_OVER_TARGET:
                    continue
            elif not _easier_enough(grade, word_grade):
                continue
            for syn in words or []:
                if syn in seen:
                    continue
                if source == "neighbor" and syn.lower() in BLOCKED_NEIGHBORS:
                    continue
                seen.add(syn)
                easier.append((syn, grade, source))

    phrases = [] if raise_level else phrase_candidates(sense, candidate, target_grade)
    PHRASE_CANDIDATES_CONSIDERED += len(phrases)
    if not easier and not phrases:
        return None, "no_harder_synonym" if raise_level else "no_easier_synonym", []

    rel_start = candidate["start"] - candidate["sent_start"]
    rel_end = candidate["end"] - candidate["sent_start"]
    sentence = candidate["sentence"]
    original = candidate["word"]

    orig_lp = masked_logprob(
        sentence, rel_start, rel_end, original, tokenizer, mlm_model
    )
    if orig_lp is None:
        return None, "poor_fit", []

    orig_lf = freq_table.logfreq(original)
    tried = []
    phrase_pos_fail = False
    phrase_fit_fail = False

    def _score_pool(pool, phrase_mode=False):
        nonlocal phrase_pos_fail, phrase_fit_fail
        clean, gray = [], []
        for item in pool:
            if phrase_mode:
                phrase, head, grade = item
                inflected = inflect_phrase(phrase, head, candidate["tag"])
                source = "phrase"
                base = phrase
            else:
                syn, grade, source = item
                inflected = inflect_synonym(syn, candidate["tag"])
                base = syn
            if inflected is None:
                continue
            if phrase_mode and not phrase_head_pos_ok(
                sentence, rel_start, rel_end, inflected, head, candidate.get("pos")
            ):
                phrase_pos_fail = True
                tried.append({
                    "synonym": inflected, "base": base, "syn_grade": grade,
                    "fit": None, "impact": None, "source": "phrase",
                    "reject": "pos_mismatch",
                })
                _note_phrase_reject("pos_mismatch")
                continue
            syn_lp = masked_logprob(
                sentence, rel_start, rel_end, inflected, tokenizer, mlm_model
            )
            if syn_lp is None:
                continue
            fit = syn_lp - orig_lp
            impact = phrase_impact(inflected, original) if phrase_mode else (
                freq_table.logfreq(inflected) - orig_lf
            )
            if impact is None:
                continue
            row = {
                "synonym": inflected,
                "base": base,
                "syn_grade": grade,
                "fit": fit,
                "impact": impact,
                "source": source,
                "token_delta": max(0, _token_count(inflected) - 1),
            }
            tried.append(row)
            if raise_level:
                if impact > -MIN_IMPACT:
                    continue
            elif impact < MIN_IMPACT:
                continue
            if source == "phrase":
                # Phrases use PHRASE_MIN_FIT; pass 2 still uses the stricter min_fit.
                fit_floor = max(min_fit, phrase_min_fit())
            elif source == "neighbor":
                fit_floor = max(min_fit, MIN_FIT_NEIGHBOR)
            else:
                fit_floor = min_fit
            if fit >= fit_floor:
                clean.append(row)
            elif allow_gray and not raise_level and source != "phrase" and fit >= MIN_FIT_GRAY:
                gray.append(row)
            elif phrase_mode:
                phrase_fit_fail = True
                _note_phrase_reject("phrase_poor_fit")
        return clean, gray

    # Try true synonyms first. Phrases only if no synonym passed. Neighbors last.
    synonym_pool = [row for row in easier if row[2] == "synonym"]
    neighbor_pool = [row for row in easier if row[2] == "neighbor"]
    clean, gray = _score_pool(synonym_pool)
    if not clean and not (allow_gray and gray) and phrases:
        clean, gray = _score_pool(phrases, phrase_mode=True)
    if not clean and not (allow_gray and gray) and neighbor_pool:
        clean, gray = _score_pool(neighbor_pool)

    if clean:
        if raise_level:
            chosen = pick_harder_synonym(clean, word_grade)
        else:
            chosen = pick_best_synonym(clean, target_grade)
        chosen["provisional"] = False
        if chosen.get("source") == "phrase":
            PHRASE_CANDIDATES_APPLIED += 1
        return chosen, None, tried

    if allow_gray and gray:
        # Best fit in the gray zone; GECToR must later confirm it.
        gray.sort(key=lambda row: (row["fit"], row.get("synonym") or ""), reverse=True)
        chosen = gray[0]
        chosen["full_fix"] = chosen["syn_grade"] <= target_grade
        chosen["provisional"] = True
        return chosen, None, tried

    if phrase_fit_fail:
        return None, "phrase_poor_fit", tried
    if phrase_pos_fail:
        return None, "pos_mismatch", tried
    return None, "poor_fit", tried


def evaluate_candidate(candidate, target_grade, min_fit=MIN_FIT, allow_gray=False, direction="lower"):
    # Run the full accept/reject pipeline for one hard word (easy word for direction="raise").
    pass_number = candidate.get("pass", 1)
    lemma = candidate["lemma"]
    entry = synonym_table.get(lemma)
    if entry is None:
        # Collected here and written once after the passage finishes.
        _note_miss(
            lemma,
            candidate.get("pos"),
            candidate.get("sentence"),
            "not_in_table",
        )
        append_miss(lemma)
        return reject(candidate, "not_in_table", **{"pass": pass_number})

    sense, confidence, sense_reason = pick_sense(candidate, entry)
    if sense_reason == "low_confidence":
        return reject(candidate, "low_confidence", **{"pass": pass_number})
    if sense is None:
        return reject(
            candidate, sense_reason or "low_confidence", **{"pass": pass_number}
        )

    if sense.get("Blocked"):
        return reject(
            candidate,
            "cannot_swap",
            sense=sense.get("Synset"),
            **{"pass": pass_number},
        )
    # A sense with phrases can still swap even if it has no synonyms or thin
    # sentences. Blocked senses were already rejected above. Low-confidence
    # sense picking is unchanged.
    phrase_ready = use_phrases() and _sense_has_phrases(sense)
    if not sense.get("CanSwap") and not phrase_ready:
        entries = sense_entries(entry)
        pos = sense.get("POS")
        sole = sum(1 for other in entries if other.get("POS") == pos) == 1
        enough = sense.get("NumSentences", 0) >= 5 or sole
        has_replacement = bool(sense.get("Synonyms")) and any((sense.get("Synonyms") or {}).values())
        reason = "too_few_sentences" if not enough else "no_synonyms"
        if enough and has_replacement:
            reason = "cannot_swap"
        return reject(
            candidate,
            reason,
            sense=sense.get("Synset"),
            **{"pass": pass_number},
        )

    chosen, syn_reason, tried = choose_synonym(
        sense, candidate, target_grade, min_fit=min_fit, allow_gray=allow_gray,
        direction=direction,
    )
    extra = {
        "sentence": candidate["sentence"],
        "sense": sense.get("Synset"),
        "tried": tried,
        "pass": pass_number,
    }
    if chosen is None:
        return reject(candidate, syn_reason, **extra)

    return {
        "id": candidate["id"],
        "pass": pass_number,
        "word": candidate["word"],
        "sentence": candidate["sentence"],
        "start": candidate["start"],
        "end": candidate["end"],
        "sent_start": candidate["sent_start"],
        "sent_index": candidate["sent_index"],
        "tag": candidate["tag"],
        "lemma": candidate["lemma"],
        "sense": sense.get("Synset"),
        "confidence": confidence,
        "synonym": chosen["synonym"],
        "syn_grade": chosen["syn_grade"],
        "fit": chosen["fit"],
        "impact": chosen["impact"],
        "full_fix": chosen["full_fix"],
        "source": chosen["source"],
        "token_delta": chosen.get("token_delta") or 0,
        "provisional": chosen["provisional"],
        "tried": tried,
        "status": "ok",
    }


# ---------------------------------------------------------------------------
# FUNCTION 3
# ---------------------------------------------------------------------------

def rank_swaps(evaluated, direction="lower"):
    # Clean swaps first (by impact), then provisional gray-zone swaps (by impact).
    # direction="raise": impact is negative, so the most negative goes first.
    # Token position breaks remaining ties so repeated runs pick the same swap.
    ok = [item for item in evaluated if item.get("status") == "ok"]
    sign = 1 if direction == "raise" else -1
    ok.sort(key=lambda item: (
        item.get("provisional", False),
        sign * item["impact"],
        item.get("start") or 0,
    ))
    return ok


# ---------------------------------------------------------------------------
# FUNCTION 4 + 5
# ---------------------------------------------------------------------------

def _shift_swap_to_sentence(swap):
    # apply_swaps indexes from the start of the string it is given.
    shifted = dict(swap)
    sent_start = swap["sent_start"]
    shifted["start"] = swap["start"] - sent_start
    shifted["end"] = swap["end"] - sent_start
    shifted.pop("repair_edits", None)
    shifted.pop("repaired_sentence", None)
    return shifted


def _build_swapped_sentence(swap):
    # Original sentence with only this word swapped (plus a/an).
    sentence = swap["sentence"]
    local = _shift_swap_to_sentence(swap)
    return apply_swaps(sentence, [local])


def _swap_token_index(doc, char_start):
    for tok in doc:
        if tok.idx <= char_start < tok.idx + max(len(tok.text), 1):
            return tok.i
        if tok.idx == char_start:
            return tok.i
    return None


def _repair_edits_are_local(before, after, swap_char_start, synonym):
    # True iff every GECToR edit is within 2 tokens of the swap and is DET/ADP
    # or the swapped word's own inflection.
    bdoc = nlp(before)
    adoc = nlp(after)
    swap_i = _swap_token_index(bdoc, swap_char_start)
    if swap_i is None:
        return False, 0
    syn_lower = synonym.lower()
    btoks = [tok.text for tok in bdoc]
    atoks = [tok.text for tok in adoc]
    matcher = difflib.SequenceMatcher(a=btoks, b=atoks, autojunk=False)

    def near(index):
        return abs(index - swap_i) <= 2

    def allowed_before_token(tok):
        if tok.i == swap_i:
            return True
        return tok.pos_ in ("DET", "ADP")

    def allowed_after_token(tok):
        if tok.pos_ in ("DET", "ADP"):
            return True
        if tok.text.lower() == syn_lower:
            return True
        return tok.lemma_.lower() == synonym.lower()

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            if not near(i1) and not near(i1 - 1):
                return False, 0
            if any(not allowed_after_token(tok) for tok in adoc[j1:j2]):
                return False, 0
            continue
        if tag == "delete":
            if any(not near(tok.i) or not allowed_before_token(tok) for tok in bdoc[i1:i2]):
                return False, 0
            continue
        # replace
        if any(not near(tok.i) or not allowed_before_token(tok) for tok in bdoc[i1:i2]):
            return False, 0
        if any(not allowed_after_token(tok) for tok in adoc[j1:j2]):
            return False, 0

    return True, sum(1 for tok in adoc if not tok.is_space) - sum(
        1 for tok in bdoc if not tok.is_space
    )


def _char_edits_from_tokens(before, after):
    # Character spans in `before` that turn it into `after`.
    bdoc = nlp(before)
    adoc = nlp(after)
    btoks = [tok.text for tok in bdoc]
    atoks = [tok.text for tok in adoc]
    matcher = difflib.SequenceMatcher(a=btoks, b=atoks, autojunk=False)
    edits = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i1 < len(bdoc):
            start = bdoc[i1].idx
        else:
            start = len(before)
        if i2 > i1:
            last = bdoc[i2 - 1]
            end = last.idx + len(last.text)
        else:
            end = start
        new = "".join(tok.text_with_ws for tok in adoc[j1:j2])
        if tag == "insert":
            new = new.rstrip() if j2 == len(adoc) else new
        edits.append((start, end, new))
    return edits


def confirm_provisional(swap):
    # Gray-zone swap: keep only if GECToR makes a tight, local grammar fix
    # that brings fit up to MIN_FIT.
    swapped_sent = _build_swapped_sentence(swap)
    rel_start = swap["start"] - swap["sent_start"]
    syn = swap["synonym"]
    if swap["word"][:1].isupper():
        syn = syn[:1].upper() + syn[1:]
    _, syn_start = apply_leading_article(swapped_sent, rel_start, syn)

    repaired = repair_grammar(swapped_sent)
    gray = {
        "fit_before": swap["fit"],
        "repaired_sentence": repaired,
        "fit_after": None,
        "kept": False,
        "reason": None,
    }
    swap["gray"] = gray

    if repaired == swapped_sent:
        gray["reason"] = "gray_zone_not_repaired"
        return False

    ok_local, token_delta = _repair_edits_are_local(
        swapped_sent, repaired, syn_start, syn
    )
    if not ok_local:
        gray["reason"] = "repair_too_broad"
        return False

    orig_rel_start = swap["start"] - swap["sent_start"]
    orig_rel_end = swap["end"] - swap["sent_start"]
    orig_lp = masked_logprob(
        swap["sentence"], orig_rel_start, orig_rel_end, swap["word"], tokenizer, mlm_model
    )
    rep_doc = nlp(repaired)
    target = None
    for tok in rep_doc:
        if tok.text.lower() == syn.lower() or tok.lemma_.lower() == swap["lemma"]:
            if target is None or abs(tok.idx - syn_start) < abs(target.idx - syn_start):
                target = tok
    if orig_lp is None or target is None:
        gray["reason"] = "repair_failed_fit"
        return False
    syn_lp = masked_logprob(
        repaired, target.idx, target.idx + len(target.text), target.text, tokenizer, mlm_model
    )
    if syn_lp is None:
        gray["reason"] = "repair_failed_fit"
        return False
    fit_after = syn_lp - orig_lp
    gray["fit_after"] = fit_after
    if fit_after < MIN_FIT:
        gray["reason"] = "repair_failed_fit"
        return False

    sent_start = swap["sent_start"]
    # Map sentence-local edits onto the original passage. The swap itself is
    # already applied via start/end; extra DET/ADP/inflection edits ride along.
    local_edits = _char_edits_from_tokens(swapped_sent, repaired)
    delta = len(syn) - (swap["end"] - swap["start"])
    passage_edits = []
    for start, end, new in local_edits:
        # Spans after the synonym shift by the swap's length change.
        orig_start = start
        orig_end = end
        if start >= syn_start + len(syn):
            orig_start = start - delta
            orig_end = end - delta
        elif start >= syn_start:
            # Repair rewrote the synonym; bake the new form into the swap.
            swap["synonym"] = target.text
            continue
        passage_edits.append(
            {
                "start": sent_start + orig_start,
                "end": sent_start + orig_end,
                "new": new,
            }
        )
    swap["repair_edits"] = passage_edits
    swap["repair_token_delta"] = token_delta
    swap["repaired_sentence"] = repaired
    swap["fit"] = fit_after
    gray["kept"] = True
    gray["reason"] = "kept"
    return True


def apply_swaps(passage, swaps):
    # Patch the original string at exact token spans (right to left). Joining
    # tok.whitespace_ can drop a space; slicing leaves every unpatched char.
    doc = nlp(passage)
    rebuilt = "".join(tok.text + tok.whitespace_ for tok in doc)
    if rebuilt != passage:
        raise ValueError("spaCy token round-trip does not match the passage")

    by_start = {item["start"]: item for item in swaps}
    replacements = []
    for i, tok in enumerate(doc):
        item = by_start.get(tok.idx)
        if item is None or tok.idx + len(tok.text) != item["end"]:
            continue
        original = item.get("word")
        if original and tok.text != original:
            continue
        word = item["synonym"]
        if tok.text[:1].isupper():
            word = word[:1].upper() + word[1:]
        replacements.append((tok.idx, tok.idx + len(tok.text), word))
        # Only retune a/an immediately before this swapped word.
        if i == 0 or doc[i - 1].text.lower() not in ("a", "an"):
            continue
        prev = doc[i - 1]
        article = article_matching(word, prev.text)
        if article and article != prev.text:
            replacements.append((prev.idx, prev.idx + len(prev.text), article))

    for item in swaps:
        for edit in item.get("repair_edits") or []:
            replacements.append((edit["start"], edit["end"], edit["new"]))

    replacements.sort(key=lambda row: row[0], reverse=True)
    text = passage
    for start, end, new in replacements:
        text = text[:start] + new + text[end:]

    expected_delta = sum(
        (item.get("repair_token_delta") or 0) + (item.get("token_delta") or 0)
        for item in swaps
    )
    actual_delta = _token_count(text) - _token_count(passage)
    if actual_delta != expected_delta:
        raise ValueError(
            f"word count changed by {actual_delta}, expected {expected_delta} "
            "from confirmed repair edits"
        )
    return text


def _token_count(text):
    return sum(1 for tok in nlp(text) if not tok.is_space)


def apply_swap(text, swap):
    # One-swap wrapper around the token rebuild.
    return apply_swaps(text, [swap])


def swap_target_band(target_grade):
    # Same label as score.py, but ±0.25 so apply_until_in_band centers harder.
    full = target_band(target_grade)
    return Band(
        label=full.label,
        display=full.display,
        low=full.center - SWAP_BAND_HALF_WIDTH,
        high=full.center + SWAP_BAND_HALF_WIDTH,
    )


def score_passage(text, target_grade, mean_sl):
    # Shared Lexile→grade formula. Phrases add words, so with USE_PHRASES the
    # sentence length is measured on this text instead of the frozen length.
    band = swap_target_band(target_grade)
    if use_phrases():
        mean_sl = mean_sentence_length(text)
    # Swap stop rule follows USE_DOMAIN_ADJUSTED_SCORE. Raw score stays in estimate_grade.
    score = planning_score(text, target_grade, mean_sl=mean_sl)
    mean_lf = score.mean_log_word_freq
    # Lexile is linear in mean_lf at fixed SL; invert band edges to lf bounds.
    lex_lo = grade_to_lexile(band.low)
    lex_hi = grade_to_lexile(band.high)
    denom = LEXILE_COEF_WORD_FREQ
    if denom == 0:
        lf_lo = lf_hi = mean_lf
    else:
        base = LEXILE_INTERCEPT + LEXILE_COEF_SENTENCE_LENGTH * mean_sl
        lf_at_lo = (lex_lo - base) / denom
        lf_at_hi = (lex_hi - base) / denom
        lf_lo, lf_hi = sorted((lf_at_lo, lf_at_hi))
    return {
        "estimated_grade": score.estimated_grade,
        "predicted_lexile": score.predicted_lexile,
        "mean_log_word_freq": mean_lf,
        "mean_sentence_length": score.mean_sentence_length,
        "target_band": band.display,
        "target_low": band.low,
        "target_high": band.high,
        "lf_low": round(lf_lo, 3),
        "lf_high": round(lf_hi, 3),
        "in_band": lf_lo <= mean_lf <= lf_hi,
        "below_target": score.estimated_grade < band.low,
        "above_target": score.estimated_grade > band.high,
    }


def apply_until_in_band(passage, ranked, target_grade, mean_sl, stop_at_band=True, direction="lower"):
    # Add swaps until the passage is in band; undo the last one if we overshoot.
    # stop_at_band=False (headroom test): apply every accepted swap, no stop rule.
    # direction="raise": overshooting means going ABOVE the band.
    overshoot = "above_target" if direction == "raise" else "below_target"
    before = score_passage(passage, target_grade, mean_sl)
    chosen = []
    after = before

    for swap in ranked:
        if swap.get("provisional"):
            if not confirm_provisional(swap):
                swap["status"] = "rejected"
                swap["reason"] = swap["gray"]["reason"]
                continue

        trial = chosen + [swap]
        new_text = apply_swaps(passage, trial)

        report = score_passage(new_text, target_grade, mean_sl)
        if stop_at_band and report[overshoot]:
            # This swap overshot the band — keep the previous set and stop.
            break

        chosen = trial
        after = report
        # Track score after this swap so headroom logs show diminishing returns.
        swap["grade_after"] = report["estimated_grade"]
        swap["lf_after"] = report["mean_log_word_freq"]
        if stop_at_band and report["in_band"]:
            break

    new_passage = apply_swaps(passage, chosen)
    return new_passage, chosen, before, after


# ---------------------------------------------------------------------------
# FUNCTION 6
# ---------------------------------------------------------------------------

def describe_band(report):
    # One sentence so the log file does not dump raw flags.
    grade = report["estimated_grade"]
    band = report["target_band"]
    lo, hi = report["target_low"], report["target_high"]
    span = f"{band} ({lo:g}–{hi:g})"
    lf = report.get("mean_log_word_freq")
    extra = f", mean_log_freq={lf}" if lf is not None else ""
    if report.get("in_band"):
        return f"estimated grade {grade} — inside {span}{extra}"
    if report.get("below_target"):
        return f"estimated grade {grade} — easier than {span} (oversimplified){extra}"
    return f"estimated grade {grade} — still harder than {span}{extra}"


def reason_blurb(reason):
    # Plain-English reject reasons for the txt log.
    return {
        "not_in_table": "this lemma is not in the Cosmos word table, so we have no senses or replacements yet",
        "no_pos_sense": "the table has this word, but no sense matches the part of speech used here",
        "no_word_mean": "we could not center this word's vector (no stored mean)",
        "embed_failed": "we could not embed this word in its sentence",
        "no_vectors": "matching senses exist, but none have a usable stored vector",
        "low_confidence": "the top meaning did not beat the runner-up by enough (MARGIN), so we refused to guess",
        "cannot_swap": "this sense is blocked",
        "no_synonyms": "this sense has no synonyms or phrases",
        "too_few_sentences": "this sense does not have enough example sentences to swap",
        "no_easier_synonym": "the chosen sense has no synonym easier than this word's own grade",
        "poor_fit": "easier synonyms existed, but none passed MIN_FIT / MIN_IMPACT in this sentence",
        "gray_zone_not_repaired": "fit was in the gray zone, but grammar repair did not change the sentence",
        "repair_too_broad": "grammar repair edited tokens too far from the swap, or changed more than DET/ADP/inflection",
        "repair_failed_fit": "grammar repair ran, but the repaired sentence still scored below MIN_FIT",
    }.get(reason, reason)


def _gray_log_lines(item, indent="   "):
    # Fit before/after repair, repaired sentence, kept or reverted.
    gray = item["gray"]
    fit_after = gray.get("fit_after")
    after_txt = f"{fit_after:.3f}" if isinstance(fit_after, (int, float)) else "n/a"
    verdict = "kept" if gray.get("kept") else f"reverted ({gray.get('reason')})"
    return [
        f"{indent}gray fit before: {gray['fit_before']:.3f}   "
        f"fit after repair: {after_txt}   {verdict}",
        f"{indent}repaired sentence: {gray.get('repaired_sentence', '')}",
    ]


def _pass_summary_line(pass_info):
    # One line: counts plus score before/after this pass, or why it was skipped.
    n = pass_info["pass"]
    if pass_info.get("skipped"):
        return f"Pass {n}: skipped ({pass_info['skipped']})"
    x = pass_info["before"]["estimated_grade"]
    y = pass_info["after"]["estimated_grade"]
    return (
        f"Pass {n}: {pass_info['applied']} applied, "
        f"{pass_info['rejected']} rejected, score {x} -> {y}"
    )


def log_swaps(
    applied,
    evaluated,
    before,
    after,
    pass_summaries,
    filename="swap_log.txt",
    headroom=False,
):
    # Write a readable txt report; also print a short table in the same swap order.
    swapped = sorted(applied, key=lambda item: item["confidence"], reverse=True)
    applied_ids = {item["id"] for item in applied}
    rejected = [item for item in evaluated if item.get("status") == "rejected"]
    unused = [
        item
        for item in evaluated
        if item.get("status") == "ok" and item["id"] not in applied_ids
    ]

    lines = []
    lines.append("SWAP LOG")
    lines.append("========")
    lines.append("")
    if headroom:
        # Headroom test: apply all safe swaps; measure word-only grade drop.
        lines.append(
            "HEADROOM TEST: no stop rule. Sentence length frozen, "
            "so this shows the word effect only."
        )
        lines.append("")
    lines.append("This run tried to lower the passage by swapping hard words")
    lines.append("for easier synonyms from the Cosmos word table. It stops when the")
    lines.append("whole-passage score is in the target band, or when the next")
    lines.append("swap would make the text too easy.")
    lines.append("")
    lines.append(f"Before: {describe_band(before)}")
    lines.append(f"After:  {describe_band(after)}")
    lines.append("")
    for info in pass_summaries:
        lines.append(_pass_summary_line(info))
    gray_items = [item for item in evaluated if item.get("gray")]
    gray_kept = sum(1 for item in gray_items if item["gray"].get("kept"))
    gray_reverted = len(gray_items) - gray_kept
    lines.append(
        f"Gray zone: {len(gray_items)} tried, {gray_kept} kept, {gray_reverted} reverted"
    )
    lines.append("")

    if before.get("in_band"):
        lines.append("The original was already in band, so extra swaps were not needed.")
    elif after.get("in_band"):
        lines.append("The applied swaps brought the passage into the target band.")
    elif after.get("below_target"):
        lines.append("The last trial swap went too easy; that one was undone.")
    elif not swapped:
        lines.append("No swaps were applied, so the passage score did not move.")
        lines.append("See rejected candidates below — that is usually why.")
    else:
        lines.append(
            "We applied some swaps but the passage is still above the band."
        )
        lines.append(
            "Either we ran out of safe swaps, or the next one would overshoot."
        )
    lines.append("")

    lines.append("SWAPS APPLIED")
    lines.append("-------------")
    lines.append("Sorted by confidence: how clearly we knew WHICH MEANING of")
    lines.append("the original word was in play (top sense minus second sense).")
    lines.append("impact = log-frequency(synonym) - log-frequency(original);")
    lines.append("higher usually means the replacement is more common / easier.")
    lines.append("fit = masked-LM log-prob of the synonym minus the original;")
    lines.append("near 0 or positive means it still sounds natural in context.")
    lines.append("")
    if not swapped:
        lines.append("  (none)")
        lines.append("")
    else:
        for i, item in enumerate(swapped, start=1):
            lines.append(f"{i}. {item['word']!r}  ->  {item['synonym']!r}")
            lines.append(f"   sentence: {item.get('sentence', '')}")
            lines.append(f"   meaning (WordNet synset): {item['sense']}")
            lines.append(
                f"   pass: {item.get('pass')}   "
                f"confidence: {item['confidence']:.3f}   "
                f"impact: {item['impact']:.3f}   "
                f"fit: {item['fit']:.3f}   "
                f"synonym grade: {item['syn_grade']}   "
                f"full_fix: {item.get('full_fix')}   "
                f"source: {item.get('source')}   "
                f"provisional: {item.get('provisional')}"
            )
            # Per-swap score after acceptance (useful in headroom / diminishing returns).
            if "grade_after" in item and "lf_after" in item:
                lines.append(
                    f"   grade after: {item['grade_after']}  "
                    f"mean_log_freq after: {item['lf_after']}"
                )
            if item.get("gray"):
                lines.extend(_gray_log_lines(item))
            lines.append("")

    if unused:
        lines.append("ACCEPTED BUT NOT APPLIED")
        lines.append("------------------------")
        lines.append("These passed every check, but apply_until_in_band did not")
        lines.append("use them (we hit the band, or a later swap would have")
        lines.append("gone below the band).")
        lines.append("")
        for item in unused:
            lines.append(
                f"  {item['word']!r} -> {item['synonym']!r}  "
                f"in: {item.get('sentence', '')}"
            )
            lines.append(
                f"    (sense {item['sense']}, impact {item['impact']:.3f})"
            )
        lines.append("")

    lines.append("REJECTED CANDIDATES")
    lines.append("-------------------")
    if not rejected:
        lines.append("  (none)")
        lines.append("")
    else:
        for item in rejected:
            lines.append(
                f"  [pass {item.get('pass')}] {item['word']!r}  "
                f"in: {item.get('sentence') or ''}"
            )
            lines.append(f"    {item['reason']}: {reason_blurb(item['reason'])}")
            if item.get("sense"):
                lines.append(f"    sense: {item['sense']}")
            if item.get("gray"):
                for gray_line in _gray_log_lines(item, indent="    "):
                    lines.append(gray_line)
            tried = item.get("tried") or []
            if tried:
                for row in tried:
                    lines.append(
                        f"    tried {row['synonym']!r} "
                        f"(grade {row['syn_grade']}, fit {row['fit']:.2f}, "
                        f"{row.get('source', 'synonym')})"
                    )
            else:
                lines.append("    tried: (none — stopped before synonym scoring)")
            lines.append("")

    path = os.path.join(HERE, filename)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")

    print("\nSwaps (by confidence):")
    print(f"{'word':<16} {'synonym':<16} {'sense':<28} {'conf':>6} {'impact':>7} {'fit':>7}")
    for item in swapped:
        print(
            f"{item['word']:<16} {item['synonym']:<16} {item['sense']:<28} "
            f"{item['confidence']:6.3f} {item['impact']:7.3f} {item['fit']:7.3f}"
        )
    print(f"\nWrote {path}")
    return path


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def remap_swaps_onto_passage(passage, swaps):
    # Find each original word left-to-right so pass-2 offsets still work after
    # pass 1 dropped gray-zone swaps (lengths can differ).
    doc = nlp(passage)
    tokens = list(doc)
    cursor = 0
    remapped = []
    for swap in sorted(swaps, key=lambda item: item["start"]):
        for j in range(cursor, len(tokens)):
            if tokens[j].text != swap["word"]:
                continue
            item = dict(swap)
            item["start"] = tokens[j].idx
            item["end"] = tokens[j].idx + len(tokens[j].text)
            item["sent_start"] = tokens[j].sent.start_char
            item["sentence"] = tokens[j].sent.text
            remapped.append(item)
            cursor = j + 1
            break
    return remapped


def write_adjusted_passages(with_gray, without_gray, filename="adjestedpassage.txt"):
    # Side-by-side final text: clean swaps only vs clean + kept gray-zone swaps.
    path = os.path.join(HERE, filename)
    lines = [
        "WITHOUT GRAY ZONE SWAPS",
        "-----------------------",
        without_gray,
        "",
        "WITH GRAY ZONE SWAPS",
        "--------------------",
        with_gray,
        "",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"Wrote {path}")
    return path


def synonym_attested_in_sense(item):
    """True if the synonym is actually used with this meaning (WordNet/SemCor count > 0).

    Guards borderline swaps: "blue ribbon" -> "blue palm" shares the award
    sense on paper, but nobody uses "palm" that way (count 0), while
    "ambition" -> "dream" does (count 4). Neighbor synonyms (not in the same
    synset) are never attested here, so they are excluded too.
    """
    from nltk.corpus import wordnet

    try:
        synset = wordnet.synset(item["sense"])
    except Exception:
        return False
    target = item["synonym"].lower().replace(" ", "_")
    return any(
        lemma.name().lower() == target and lemma.count() > 0
        for lemma in synset.lemmas()
    )


def lower_passage(passage, target_grade, stop_at_band=True):
    # Pass 1: words above the target. Pass 2: remaining in-band words if still high.
    # stop_at_band=False (headroom): apply all accepted swaps; always run pass 2.
    PROTECTED_DOMAIN_NOUNS.clear()
    mean_sl = mean_sentence_length(passage)

    candidates_1 = find_candidates(passage, target_grade, pass_number=1)
    evaluated_1 = [
        evaluate_candidate(c, target_grade, min_fit=MIN_FIT, allow_gray=True)
        for c in candidates_1
    ]
    ranked_1 = rank_swaps(evaluated_1)
    new_passage, applied_1, before, after = apply_until_in_band(
        passage, ranked_1, target_grade, mean_sl, stop_at_band=stop_at_band
    )
    # Same pass-1 swaps minus gray-zone ones (for the side-by-side text file).
    clean_1 = [item for item in applied_1 if not item.get("provisional")]
    without_gray = apply_swaps(passage, clean_1)
    pass_summaries = [
        {
            "pass": 1,
            "applied": len(applied_1),
            "rejected": sum(1 for item in evaluated_1 if item.get("status") == "rejected"),
            "before": before,
            "after": after,
        }
    ]

    candidates_2 = []
    evaluated_2 = []
    applied_2 = []
    # Headroom always runs pass 2; normal mode skips if already in/below band.
    if stop_at_band and after.get("in_band"):
        pass_summaries.append({"pass": 2, "skipped": "pass 1 already in band"})
    elif stop_at_band and after.get("below_target"):
        pass_summaries.append({"pass": 2, "skipped": "pass 1 went below the band"})
    else:
        candidates_2 = find_candidates(
            new_passage, target_grade, pass_number=2, id_start=len(candidates_1)
        )
        evaluated_2 = [
            evaluate_candidate(
                c, target_grade, min_fit=MIN_FIT_PASS2, allow_gray=False
            )
            for c in candidates_2
        ]
        ranked_2 = rank_swaps(evaluated_2)
        mid = after
        new_passage, applied_2, _, after = apply_until_in_band(
            new_passage, ranked_2, target_grade, mean_sl, stop_at_band=stop_at_band
        )
        clean_2 = [item for item in applied_2 if not item.get("provisional")]
        without_gray = apply_swaps(
            without_gray, remap_swaps_onto_passage(without_gray, clean_2)
        )
        pass_summaries.append(
            {
                "pass": 2,
                "applied": len(applied_2),
                "rejected": sum(
                    1 for item in evaluated_2 if item.get("status") == "rejected"
                ),
                "before": mid,
                "after": after,
            }
        )

    # Pass 3: still above band after every confirmed swap -> accept borderline
    # (gray-zone) swaps even though GECToR didn't "confirm" them. The fit floor
    # (MIN_FIT_GRAY), sense and impact checks still apply; only runs when stuck high.
    candidates_3 = []
    evaluated_3 = []
    applied_3 = []
    if stop_at_band and not after.get("in_band") and not after.get("below_target"):
        candidates_3 = find_candidates(
            new_passage,
            target_grade,
            pass_number=1,
            id_start=len(candidates_1) + len(candidates_2),
        )
        evaluated_3 = [
            evaluate_candidate(c, target_grade, min_fit=MIN_FIT, allow_gray=True)
            for c in candidates_3
        ]
        borderline = [
            item for item in evaluated_3
            if item.get("provisional") and synonym_attested_in_sense(item)
        ]
        for item in borderline:
            item["provisional"] = False
            item["borderline"] = True
        mid = after
        new_passage, applied_3, _, after = apply_until_in_band(
            new_passage, rank_swaps(borderline), target_grade, mean_sl, stop_at_band=True
        )
        pass_summaries.append(
            {
                "pass": 3,
                "applied": len(applied_3),
                "borderline_candidates": len(borderline),
                "before": mid,
                "after": after,
            }
        )

    return {
        "candidates": candidates_1 + candidates_2 + candidates_3,
        "evaluated": evaluated_1 + evaluated_2 + evaluated_3,
        "applied": applied_1 + applied_2 + applied_3,
        "new_passage": new_passage,
        "without_gray": without_gray,
        "before": before,
        "after": after,
        "pass_summaries": pass_summaries,
        "protected_domain_nouns": _unique_protected_domain_nouns(),
        "misses": collected_misses(),
    }


def raise_passage(passage, target_grade, stop_at_band=True):
    # direction="raise": one pass over easier-than-target words, swapping in
    # harder synonyms (same strict fit floor, no gray zone) until in band.
    PROTECTED_DOMAIN_NOUNS.clear()
    mean_sl = mean_sentence_length(passage)
    candidates = find_candidates(passage, target_grade, direction="raise")
    evaluated = [
        evaluate_candidate(c, target_grade, min_fit=MIN_FIT, allow_gray=False, direction="raise")
        for c in candidates
    ]
    ranked = rank_swaps(evaluated, direction="raise")
    new_passage, applied, before, after = apply_until_in_band(
        passage, ranked, target_grade, mean_sl, stop_at_band=stop_at_band, direction="raise"
    )
    return {
        "candidates": candidates,
        "evaluated": evaluated,
        "applied": applied,
        "new_passage": new_passage,
        "without_gray": new_passage,
        "before": before,
        "after": after,
        "pass_summaries": [
            {
                "pass": "raise",
                "applied": len(applied),
                "rejected": sum(1 for item in evaluated if item.get("status") == "rejected"),
                "before": before,
                "after": after,
            }
        ],
        "protected_domain_nouns": _unique_protected_domain_nouns(),
        "misses": collected_misses(),
    }


def check_embedding_parity():
    # Confirm DistilBertForMaskedLM.distilbert matches standalone AutoModel.
    sentence = "The computer sat on the table."
    start, end = sentence.index("computer"), sentence.index("computer") + len("computer")

    auto = AutoModel.from_pretrained(MODEL_NAME)
    auto.eval()
    v_auto = embed_target(sentence, start, end, tokenizer, auto)
    v_mlm = embed_target(sentence, start, end, tokenizer, mlm_model.distilbert)
    del auto

    if v_auto is None or v_mlm is None or not np.allclose(v_auto, v_mlm, atol=1e-5):
        raise SystemExit("embedding check FAILED")
    print("embedding check OK")


def main():
    parser = argparse.ArgumentParser(description="Lower passage reading level via synonym swaps.")
    parser.add_argument("passage_file", help="Path to the passage text file")
    parser.add_argument("target_grade", type=int, help="Target grade level")
    parser.add_argument("--debug", action="store_true", help="Write candidates.json and evaluated.json")
    parser.add_argument(
        "--headroom",
        action="store_true",
        help="Apply all accepted swaps with no stop rule; write headroom_* outputs",
    )
    args = parser.parse_args()

    check_embedding_parity()

    path = args.passage_file
    if not os.path.isabs(path):
        # Allow paths relative to cwd or to rewritefeature/.
        alt = os.path.join(HERE, path)
        path = path if os.path.exists(path) else alt

    with open(path, encoding="utf-8") as handle:
        passage = handle.read().strip()

    from dotenv import load_dotenv

    load_dotenv(os.path.join(ROOT, ".env"))
    found, missing = use_cosmos_words(passage, args.target_grade)
    print(f"Cosmos: {len(found)} hard word(s) found; not in Cosmos: {missing or 'none'}")

    # Headroom = max word-only drop (no band stop); default path unchanged.
    clear_misses()
    result = lower_passage(
        passage, args.target_grade, stop_at_band=not args.headroom
    )
    try:
        from wordtable.new_words_queue import record_misses

        record_misses(result.get("misses") or collected_misses())
    except Exception as exc:
        print(f"new-words queue skipped: {exc}")
    log_name = "swap_headroom_log.txt" if args.headroom else "swap_log.txt"
    passage_name = "headroom_passage.txt" if args.headroom else "adjestedpassage.txt"
    log_swaps(
        result["applied"],
        result["evaluated"],
        result["before"],
        result["after"],
        result["pass_summaries"],
        filename=log_name,
        headroom=args.headroom,
    )
    write_adjusted_passages(
        result["new_passage"], result["without_gray"], filename=passage_name
    )

    if args.debug:
        with open(os.path.join(HERE, "candidates.json"), "w", encoding="utf-8") as handle:
            json.dump(result["candidates"], handle, indent=2)
        with open(os.path.join(HERE, "evaluated.json"), "w", encoding="utf-8") as handle:
            json.dump(result["evaluated"], handle, indent=2)

    before, after = result["before"], result["after"]
    print(
        f"\nbefore score: {before['estimated_grade']} "
        f"(band {before['target_band']} {before['target_low']:g}–{before['target_high']:g}, "
        f"in_band={before['in_band']}, mean_log_freq={before['mean_log_word_freq']})"
    )
    print(
        f"after score:  {after['estimated_grade']} "
        f"(band {after['target_band']} {after['target_low']:g}–{after['target_high']:g}, "
        f"in_band={after['in_band']}, mean_log_freq={after['mean_log_word_freq']})"
    )
    print("\n--- new passage ---")
    print(result["new_passage"])


if __name__ == "__main__":
    main()
