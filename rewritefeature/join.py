"""Sentence joining: the raise-the-level partner of split.py.

Three rule-based patterns for neighbouring sentences:
  1. Second sentence starts with But / So / Yet -> join with a comma:
       "It rained all day. But we kept going."  ->  "It rained all day, but we kept going."
  2. Second sentence starts with a pronoun that matches the first sentence's
     subject in number -> join with "and" and drop the repeated subject:
       "Maya grabbed her bag. She ran to the bus."  ->  "Maya grabbed her bag and ran to the bus."
  3. Undo a split recorded in split_records.json (split.py's own edits).
Pairs that need a meaning-based connector (because, when, although) or a
rebuild (appositives) go to the LLM joiner (join_llm.py).

Every join is re-parsed (one sentence, ROOT verb with a subject), capped at
MAX_JOINED_WORDS, may not create "and ... and" chains, and must pass the same
flow rule as split.py (no failing flow metric gets worse).
"""

import json
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nltk.corpus import wordnet

from reading_level.flow import flow_metrics, split_allowed
from reading_level.score import estimate_grade
from split import nlp, sentence_swap, verify_with_second_opinion

SPLIT_RECORDS_FILE = os.path.join(HERE, "split_records.json")
MAX_SPLIT_RECORDS = 1000
# Starting guess: longest sentence a join may create (words, not counting punctuation).
MAX_JOINED_WORDS = 28
CONNECTOR_STARTS = {"but", "so", "yet"}
COORDINATORS = {"and", "but", "so", "yet", "or"}
# Pattern 2 pronouns and the subject number they must match. "it" is left out:
# it is too often a dummy subject ("It was raining.") to safely merge.
PRONOUN_NUMBER = {"he": "Sing", "she": "Sing", "they": "Plur"}
PERSON_PRONOUNS = {"he", "she", "him", "her"}
QUOTES = ('"', "\u201c", "\u201d")

_records_lock = threading.Lock()


# ---------------------------------------------------------------------------
# 1. SMALL HELPERS
# ---------------------------------------------------------------------------

def _is_dialogue(text):
    return any(q in text for q in QUOTES)


def _word_count(text):
    return sum(1 for t in nlp(text) if not t.is_punct and not t.is_space)


def _root(span):
    for token in span:
        if token.dep_ == "ROOT":
            return token
    return None


def _subject(span):
    root = _root(span)
    if root is None:
        return None
    for child in root.children:
        if child.dep_ in ("nsubj", "nsubjpass"):
            return child
    return None


def _number(token):
    """'Sing', 'Plur' or None for a subject token."""
    if any(child.dep_ == "conj" for child in token.children):
        return "Plur"  # "Liam and Maya"
    number = token.morph.get("Number")
    return number[0] if number else None


# Entity types that are definitely not people; any other name counts as a
# possible person (the small model often leaves names like "Leo" untagged).
NOT_PERSON_ENTS = {"GPE", "LOC", "ORG", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART", "NORP", "DATE", "TIME"}


def _is_person(token):
    """Names (not tagged as places/orgs), or nouns WordNet files under noun.person ("girl", "coach")."""
    if token.ent_type_ == "PERSON":
        return True
    if token.pos_ == "PROPN":
        return token.ent_type_ not in NOT_PERSON_ENTS
    if token.pos_ == "NOUN":
        # Most common sense only: "bag" has a rare noun.person sense.
        senses = wordnet.synsets(token.lemma_, pos="n")
        return bool(senses) and senses[0].lexname() == "noun.person"
    return False


def _coordinator_count(text):
    return sum(1 for t in nlp(text) if t.dep_ == "cc" and t.lower_ in COORDINATORS)


# ---------------------------------------------------------------------------
# 2. RULE PATTERNS (return the joined sentence, or None)
# ---------------------------------------------------------------------------

def join_connector_start(s1, s2):
    """Pattern 1: "A. But B." -> "A, but B." """
    first = s2[0]
    if first.lower_ not in CONNECTOR_STARTS:
        return None
    rest = s2.text.strip()[len(first.text):].lstrip(" ,")
    if not rest:
        return None
    return f"{s1.text.strip()[:-1]}, {first.lower_} {rest}"


def join_shared_subject(s1, s2):
    """Pattern 2: "Maya ran. She smiled." -> "Maya ran and smiled." """
    first = s2[0]
    expected = PRONOUN_NUMBER.get(first.lower_)
    if expected is None:
        return None
    root2 = _root(s2)
    if root2 is None or first.dep_ not in ("nsubj", "nsubjpass") or first.head != root2:
        return None
    # "She, however, ..." keeps its own sentence.
    if len(s2) < 2 or s2[1].is_punct:
        return None

    subj1 = _subject(s1)
    if subj1 is None:
        return None
    subject_tokens = {subj1.i} | {c.i for c in subj1.children if c.dep_ in ("conj", "compound", "flat")}
    if subj1.pos_ == "PRON":
        if subj1.lower_ != first.lower_:
            return None
    else:
        if _number(subj1) != expected:
            return None
        if first.lower_ in ("he", "she") and not _is_person(subj1):
            return None

    # Another possible referent in sentence 1 ("Maya smiled at Leo. He waved.")
    # means the pronoun might not be the subject: leave the pair alone.
    for token in s1:
        # The subject itself, or a possessive like "her bag" (usually the subject's).
        if token.i in subject_tokens or token.dep_ == "poss":
            continue
        if first.lower_ in ("he", "she"):
            if token.lower_ in PERSON_PRONOUNS or (token.pos_ in ("PROPN", "NOUN") and _is_person(token)):
                return None
        elif token.lower_ in ("they", "them") or (
            token.pos_ in ("PROPN", "NOUN") and _number(token) == "Plur"
        ):
            return None

    rest = s2.text.strip()[len(first.text):].lstrip()
    return f"{s1.text.strip()[:-1]} and {rest}"


# ---------------------------------------------------------------------------
# 3. SPLIT RECORDS (pattern 3)
# ---------------------------------------------------------------------------

def load_split_records():
    try:
        with open(SPLIT_RECORDS_FILE, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return []


def record_splits(splits):
    """Remember split.py's edits so a later raise can put the sentence back."""
    if not splits:
        return
    with _records_lock:
        records = load_split_records()
        for item in splits:
            records.append(
                {"original": item["original"], "new_sentences": list(item["new_sentences"])}
            )
        records = records[-MAX_SPLIT_RECORDS:]
        tmp = SPLIT_RECORDS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(records, handle, ensure_ascii=False)
        os.replace(tmp, SPLIT_RECORDS_FILE)


# ---------------------------------------------------------------------------
# 4. CHECKS SHARED BY EVERY JOIN
# ---------------------------------------------------------------------------

def check_joined_sentence(joined, *, check_length=True):
    """(True, None) if the new sentence is safe, else (False, reason)."""
    if len(list(nlp(joined).sents)) != 1:
        return False, "parses as more than one sentence"
    ok, note = verify_with_second_opinion(joined)
    if not ok:
        return False, f"failed verify: {note}"
    if check_length and _word_count(joined) > MAX_JOINED_WORDS:
        return False, f"longer than {MAX_JOINED_WORDS} words"
    if _coordinator_count(joined) > 1:
        return False, "would chain connectors (and ... and)"
    return True, None


def try_join(current, start, end, joined, ceiling_grade, *, check_length=True):
    """Apply one join to `current` if it passes every check.

    Returns (new_passage, None) or (None, reason).
    """
    ok, reason = check_joined_sentence(joined, check_length=check_length)
    if not ok:
        return None, reason
    candidate = sentence_swap(current, [(start, end, joined)])
    allowed, why = split_allowed(flow_metrics(current), flow_metrics(candidate))
    if not allowed:
        return None, f"blocked by flow: {why}"
    grade = estimate_grade(candidate).estimated_grade
    if grade > ceiling_grade:
        return None, f"would overshoot ({grade} > {ceiling_grade})"
    return candidate, None


# ---------------------------------------------------------------------------
# 5. JOIN PIPELINE
# ---------------------------------------------------------------------------

def _pairs(text):
    """Neighbouring sentence pairs (spaCy spans), shortest combined first."""
    sents = [s for s in nlp(text).sents if s.text.strip()]
    pairs = list(zip(sents, sents[1:]))
    pairs.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
    return pairs


def _joinable(s1, s2):
    t1, t2 = s1.text.strip(), s2.text.strip()
    if _is_dialogue(t1) or _is_dialogue(t2):
        return False
    # Only plain statements: "Did it work? Yes." stays as two sentences.
    return t1.endswith(".")


def join_pipeline(passage, stop_grade, ceiling_grade, llm_joiner=None):
    """Join sentences one at a time until the grade reaches stop_grade.

    A join is skipped if it fails a check or pushes the passage above
    ceiling_grade. llm_joiner(pairs) -> {(s1, s2): joined_or_None} handles
    pairs the rules can't.
    """
    current = passage
    joins = []
    skipped = []

    def reached():
        return estimate_grade(current).estimated_grade >= stop_grade

    # Pattern 3 first: undoing our own split restores the original wording.
    for record in load_split_records():
        if reached():
            break
        pieces = " ".join(record["new_sentences"])
        start = current.find(pieces)
        if start < 0:
            continue
        new, reason = try_join(
            current, start, start + len(pieces), record["original"], ceiling_grade,
            check_length=False,
        )
        if new is None:
            skipped.append({"sentences": record["new_sentences"], "reason": reason})
            continue
        current = new
        joins.append({"kind": "undo_split", "sentences": record["new_sentences"], "joined": record["original"]})

    # Patterns 1 + 2, re-reading the passage after every accepted join.
    tried = set()
    changed = True
    while changed and not reached():
        changed = False
        for s1, s2 in _pairs(current):
            key = (s1.text.strip(), s2.text.strip())
            if key in tried:
                continue
            tried.add(key)
            if not _joinable(s1, s2):
                continue
            for kind, rule in (("connector", join_connector_start), ("shared_subject", join_shared_subject)):
                joined = rule(s1, s2)
                if joined is None:
                    continue
                new, reason = try_join(current, s1.start_char, s2.end_char, joined, ceiling_grade)
                if new is None:
                    skipped.append({"sentences": list(key), "kind": kind, "reason": reason})
                    break
                current = new
                joins.append({"kind": kind, "sentences": list(key), "joined": joined})
                changed = True
                break
            if changed:
                break

    # Everything else that might join needs a meaning-based connector: ask the LLM.
    if llm_joiner is not None and not reached():
        pairs = [
            (s1.text.strip(), s2.text.strip())
            for s1, s2 in _pairs(current)
            if _joinable(s1, s2)
            and _word_count(s1.text) + _word_count(s2.text) <= MAX_JOINED_WORDS
            # But/So/Yet pairs belong to pattern 1; if that was blocked, so is this.
            and s2[0].lower_ not in CONNECTOR_STARTS
        ]
        answers = llm_joiner(pairs)
        for (t1, t2), joined in answers.items():
            if reached():
                break
            if not joined:
                continue
            start = current.find(t1)
            second = current.find(t2, start + len(t1)) if start >= 0 else -1
            # The two sentences must still sit next to each other.
            if start < 0 or second < 0 or current[start + len(t1):second].strip():
                continue
            new, reason = try_join(current, start, second + len(t2), joined, ceiling_grade)
            if new is None:
                skipped.append({"sentences": [t1, t2], "kind": "llm", "reason": reason})
                continue
            current = new
            joins.append({"kind": "llm", "sentences": [t1, t2], "joined": joined})

    return {
        "new_passage": current,
        "joins": joins,
        "skipped": skipped,
    }
