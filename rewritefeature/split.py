"""Sentence splitting (v1): split long compound sentences into two shorter ones.

Example:
  "The trail was steep, and the sun was hot."
  -> "The trail was steep. And the sun was hot."

Usage:
  python split.py idealtext.txt
  python split.py idealtext.txt 3                  # optional target grade adds a band check
  python split.py idealtext.txt 3 --target-sl 10   # stop once mean sentence length <= 10
"""

import argparse
import os
import sys

import spacy

# Let Python find the reading_level folder one level up.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from reading_level.flow import flow_metrics, flow_problems, split_allowed
from reading_level.score import estimate_grade, in_band, target_band
from reading_level.sentences import mean_sentence_length

# Words that can join two full sentences.
CONNECTORS = {"and", "but", "so", "yet", "or"}
MIN_PIECE_WORDS = 5   # each new sentence must have at least 5 words
MAX_SPLITS = 2        # max splits per original sentence

# spaCy's small English model (sentence boundaries and parse trees).
# Used for everything; the medium model below is only a second opinion.
nlp = spacy.load("en_core_web_sm")

# Medium model, loaded only the first time verify fails with the small one.
_md_nlp = None
_md_missing = False


# ---------------------------------------------------------------------------
# 1. FIND SPLIT POINT
# ---------------------------------------------------------------------------

def find_split_point(sent):
    """Look for a connector word (and/but/so/yet/or) joining two full clauses.

    Returns a dictionary with the split info, or None if no valid split exists.
    """
    for token in sent:
        # Step 1: find a coordinating conjunction like "and" or "but".
        if token.dep_ != "cc":
            continue
        if token.text.lower() not in CONNECTORS:
            continue

        # Step 2: find the next non-punctuation sibling to the right
        # (a token that shares the same parent/head in the syntax tree).
        sibling = None
        for child in token.head.children:
            if child.i > token.i and not child.is_punct:
                sibling = child
                break

        if sibling is None:
            continue

        # Step 3: that sibling must be a conjoined verb (or helper verb)
        # with its OWN subject. This skips:
        #   - noun lists ("water and snacks")
        #   - shared-subject verbs ("grabbed her map and started climbing")
        if sibling.dep_ != "conj":
            continue
        if sibling.pos_ not in ("VERB", "AUX"):
            continue

        has_subject = False
        for child in sibling.children:
            if child.dep_ in ("nsubj", "nsubjpass"):
                has_subject = True
                break
        if not has_subject:
            continue

        # Step 4: find the full span of clause 2 in the sentence.
        clause2_start = sibling.left_edge.i
        clause2_end = sibling.right_edge.i

        # Nothing should sit between the connector and the start of clause 2.
        if clause2_start != token.i + 1:
            continue

        # Only punctuation (like a period) is allowed after clause 2 ends.
        for t in sent:
            if t.i > clause2_end and not t.is_punct:
                clause2_start = None
                break
        if clause2_start is None:
            continue

        return {
            "cc": token,
            "conj_verb": sibling,
            "clause2_start": clause2_start,
            "clause2_end": clause2_end,
        }

    return None


# ---------------------------------------------------------------------------
# 2. SPLITTABLE CHECK
# ---------------------------------------------------------------------------

def _check_splitable(sent):
    """Return (True, None) if we can split this sentence, else (False, reason)."""
    # Don't split dialogue (sentences with quotation marks).
    for quote in ('"', "\u201c", "\u201d"):
        if quote in sent.text:
            return False, "dialogue"

    point = find_split_point(sent)
    if point is None:
        return False, "no split point"

    # Count words (ignoring punctuation) in each half.
    cc_index = point["cc"].i
    c1_words = 0
    c2_words = 1  # start at 1 for the connector word itself

    for t in sent:
        if t.is_punct:
            continue
        if t.i < cc_index:
            c1_words += 1
        elif point["clause2_start"] <= t.i <= point["clause2_end"]:
            c2_words += 1

    if c1_words < MIN_PIECE_WORDS or c2_words < MIN_PIECE_WORDS:
        return False, "piece too short"

    return True, None


def splitable_sentence(sent):
    # sentence-level checks only; passage-level readability checks will live in split_pipeline later.
    ok, _ = _check_splitable(sent)
    return ok


# ---------------------------------------------------------------------------
# 3. LIST ALL SPLITTABLE SENTENCES
# ---------------------------------------------------------------------------

def splitable_sentences(doc):
    """Return every sentence in `doc` that passes splitable_sentence."""
    result = []
    for sent in doc.sents:
        if splitable_sentence(sent):
            result.append(sent)
    return result


# ---------------------------------------------------------------------------
# 4. FLATTEN TREE
# ---------------------------------------------------------------------------

def flatten_tree(token, keep, warnings=None):
    """Turn a syntax subtree back into a string, keeping only token indexes in `keep`.

    Walks the tree in order: left children -> this token -> right children.
    If the tree order ever disagrees with the original word order, we fall back
    to the original word order and log a warning.
    """
    visited = []

    def inorder_traversal(node):
        for child in node.lefts:
            inorder_traversal(child)
        if node.i in keep:
            visited.append(node)
        for child in node.rights:
            inorder_traversal(child)

    inorder_traversal(token)

    # Join using text_with_ws so original spaces stay exact.
    tree_text = "".join(t.text_with_ws for t in visited)

    # Safety check: compare against tokens sorted by their position in the sentence.
    sorted_tokens = sorted(visited, key=lambda t: t.i)
    sorted_text = "".join(t.text_with_ws for t in sorted_tokens)

    if tree_text != sorted_text:
        msg = f"flatten fallback: {sorted_text.strip()!r}"
        print(f"WARNING: {msg}")
        if warnings is not None:
            warnings.append(msg)
        return sorted_text
    if tree_text[:4] == "and ":
        tree_text = tree_text[4:]
    return tree_text


# ---------------------------------------------------------------------------
# 5. SPLIT SENTENCE
# ---------------------------------------------------------------------------

def split_sentence(sent, warnings=None):
    """Split one sentence into [clause1, clause2] strings."""
    point = find_split_point(sent)
    if point is None:
        return None

    cc = point["cc"]

    # Clause 1 = everything before the connector, minus a trailing comma.
    c1_tokens = [t for t in sent if t.i < cc.i]
    if c1_tokens and c1_tokens[-1].text == ",":
        c1_tokens.pop()
    keep_c1 = {t.i for t in c1_tokens}

    # Clause 2 = the connector word + everything in clause 2's span.
    keep_c2 = {cc.i}
    for t in sent:
        if point["clause2_start"] <= t.i <= point["clause2_end"]:
            keep_c2.add(t.i)

    clause1 = flatten_tree(sent.root, keep_c1, warnings=warnings)
    clause2 = flatten_tree(sent.root, keep_c2, warnings=warnings)
    return [clause1, clause2]


# ---------------------------------------------------------------------------
# 6. CLEAN UP
# ---------------------------------------------------------------------------

def clean_up(clause1, clause2, original_sentence):
    """Fix punctuation on clause 1 and capitalize only the connector on clause 2."""
    # Clause 1: remove trailing spaces/commas and end with a period.
    c1 = clause1.strip().rstrip(",").strip()
    if not c1.endswith("."):
        c1 = c1 + "."

    # Clause 2: capitalize ONLY the very first letter (the connector).
    c2 = clause2.strip()
    if c2:
        c2 = c2[0].upper() + c2[1:]

    # Keep the original sentence's ending mark (. ? !), or use "." if none.
    orig = original_sentence.strip()
    if orig and orig[-1] in ".?!":
        end_mark = orig[-1]
    else:
        end_mark = "."

    if c2 and c2[-1] in ".?!":
        c2 = c2[:-1] + end_mark
    else:
        c2 = c2 + end_mark

    return [c1, c2]


# ---------------------------------------------------------------------------
# 7. VERIFY
# ---------------------------------------------------------------------------

def _find_root(doc):
    for token in doc:
        if token.dep_ == "ROOT":
            return token
    return None


def verify(sentence_text, model=None):
    """Re-parse a new sentence and make sure it has a real verb + subject.

    `model` defaults to the small model; the medium model reuses this same rule.
    """
    doc = (model or nlp)(sentence_text)
    root = _find_root(doc)

    if root is None:
        return False
    if root.pos_ not in ("VERB", "AUX"):
        return False

    for child in root.children:
        # csubj / csubjpass cover gerund subjects like "Helping her move out was a gift".
        if child.dep_ in ("nsubj", "nsubjpass", "csubj", "csubjpass"):
            return True

    return False


def _get_md_model():
    """Load en_core_web_md the first time it's needed. Returns None if not installed."""
    global _md_nlp, _md_missing
    if _md_nlp is None and not _md_missing:
        try:
            _md_nlp = spacy.load("en_core_web_md")
        except OSError:
            _md_missing = True
            print("en_core_web_md not installed; skipping second-opinion verify.")
            print("Install it with: python -m spacy download en_core_web_md")
    return _md_nlp


def verify_with_second_opinion(sentence_text):
    """Verify with the small model; if it fails, ask the medium model.

    The small model sometimes misparses real sentences (e.g. "The air smelled
    of pine." -> ROOT='air'). The rule itself is never loosened.

    Returns (ok, note). note is "verified by md model" when md rescued it,
    or a description of the small model's ROOT when both failed.
    """
    if verify(sentence_text):
        return True, None

    md = _get_md_model()
    if md is not None and verify(sentence_text, model=md):
        return True, "verified by md model"

    root = _find_root(nlp(sentence_text))
    if root is None:
        return False, "no ROOT"
    return False, f"ROOT='{root.text}' ({root.pos_})"


# ---------------------------------------------------------------------------
# 8. SENTENCE SWAP
# ---------------------------------------------------------------------------
def sentence_swap(passage, replacements):
    """Patch (start_char, end_char, new_text) edits into the passage right-to-left.

    Working right-to-left means earlier character positions don't shift.
    """
    out = passage
    for start, end, new_text in sorted(replacements, key=lambda r: r[0], reverse=True):
        out = out[:start] + new_text + out[end:]
    return out


# ---------------------------------------------------------------------------
# 9. SPLIT PIPELINE
# ---------------------------------------------------------------------------

def split_into_pieces(original_text, warnings):
    """Split one sentence into pieces, re-splitting up to MAX_SPLITS times.

    Returns (pieces, connectors_used, reason, notes). If no split worked,
    pieces is just [original_text] and reason says why. notes lists things
    like "verified by md model".
    """
    pieces = [original_text]
    split_count = 0
    connectors_used = []
    reason = None
    notes = []

    while split_count < MAX_SPLITS:
        did_split = False
        next_pieces = []

        for piece in pieces:
            if split_count >= MAX_SPLITS:
                next_pieces.append(piece)
                continue

            # Re-parse this piece on its own. It can parse differently than it
            # did inside the full passage, so it may no longer look splittable.
            piece_sents = list(nlp(piece).sents)
            if len(piece_sents) != 1 or not splitable_sentence(piece_sents[0]):
                if split_count == 0:
                    reason = "reparse mismatch"
                next_pieces.append(piece)
                continue

            psent = piece_sents[0]
            point = find_split_point(psent)
            raw = split_sentence(psent, warnings=warnings)
            if raw is None:
                next_pieces.append(piece)
                continue

            c1, c2 = clean_up(raw[0], raw[1], piece)

            # Both halves must parse as real sentences. Record which piece
            # failed and its ROOT so misparses are easy to spot in the log.
            failure = None
            piece_notes = []
            for number, text in ((1, c1), (2, c2)):
                ok, note = verify_with_second_opinion(text)
                if not ok:
                    failure = f"failed verify: piece {number}, {note}"
                    break
                if note:
                    piece_notes.append(f"{note}: {text!r}")

            if failure:
                if split_count == 0:
                    reason = failure
                next_pieces.append(piece)
                continue

            notes.extend(piece_notes)
            next_pieces.append(c1)
            next_pieces.append(c2)
            connectors_used.append(point["cc"].text.lower())
            split_count += 1
            did_split = True

        pieces = next_pieces
        if not did_split:
            break

    if split_count == 0:
        return pieces, connectors_used, reason or "failed verify", notes
    return pieces, connectors_used, None, notes


def _word_count(sent):
    return sum(1 for t in sent if not t.is_punct and not t.is_space)


def split_pipeline(passage, target_sl=None):
    """Try splits ONE AT A TIME (longest sentence first), keeping each only if
    it doesn't hurt the passage's flow. Stops early once mean sentence length
    reaches target_sl (if given).
    """
    doc = nlp(passage)

    replacements = []   # accepted (start_char, end_char, new_text) edits
    splits = []
    skipped = []
    warnings = []
    stop_reason = None

    # Sentences that fail the sentence-level checks are logged and never tried.
    candidates = []
    for sent in doc.sents:
        ok, reason = _check_splitable(sent)
        if ok:
            candidates.append(sent)
        else:
            skipped.append({"sentence": sent.text.strip(), "reason": reason})

    # Longest sentences first: they gain the most from splitting.
    candidates.sort(key=_word_count, reverse=True)

    current = passage
    for sent in candidates:
        original_text = sent.text.strip()

        # Passage-level stop rule, like apply_until_in_band in swap.py.
        if target_sl is not None and mean_sentence_length(current) <= target_sl:
            stop_reason = "stopped: reached target_sl"
            skipped.append({"sentence": original_text, "reason": stop_reason})
            continue

        pieces, connectors_used, reason, notes = split_into_pieces(original_text, warnings)
        if reason:
            skipped.append({"sentence": original_text, "reason": reason})
            continue

        # Build the passage WITH this one split, then compare flow before/after.
        edit = (sent.start_char, sent.end_char, " ".join(pieces))
        candidate = sentence_swap(passage, replacements + [edit])

        # TODO (me): at most one sentence-initial 'And' per passage
        allowed, why = split_allowed(flow_metrics(current), flow_metrics(candidate))
        if not allowed:
            skipped.append(
                {"sentence": original_text, "reason": f"blocked by flow: {why}"}
            )
            continue

        replacements.append(edit)
        current = candidate
        splits.append(
            {
                "original": original_text,
                "new_sentences": pieces,
                "connectors": connectors_used,
                "notes": notes,
            }
        )

    return {
        "new_passage": current,
        "splits": splits,
        "skipped": skipped,
        "warnings": warnings,
        "stop_reason": stop_reason,
    }


# ---------------------------------------------------------------------------
# 10. LOGGING
# ---------------------------------------------------------------------------

def score_lines(before, after, band=None):
    """Before/after reading-level lines, shared by the log file and the printout."""
    lines = [
        f"{'':<22}{'before':>10}{'after':>10}",
        f"{'estimated grade':<22}{before.estimated_grade:>10}{after.estimated_grade:>10}",
        f"{'predicted Lexile':<22}{before.predicted_lexile:>10}{after.predicted_lexile:>10}",
        f"{'mean sentence length':<22}{before.mean_sentence_length:>10}{after.mean_sentence_length:>10}",
        f"{'mean word frequency':<22}{before.mean_log_word_freq:>10}{after.mean_log_word_freq:>10}",
        f"{'sentences':<22}{before.sentence_count:>10}{after.sentence_count:>10}",
    ]
    if band is not None:
        lines.append(
            f"{'in ' + band.display + ' band':<22}"
            f"{str(in_band(before, band)):>10}{str(in_band(after, band)):>10}"
        )
    return lines


def flow_lines(flow_before, flow_after):
    """Before/after table of every flow metric, plus each side's problems."""
    lines = [f"{'':<22}{'before':>10}{'after':>10}"]
    for name in flow_before:
        lines.append(f"{name:<22}{flow_before[name]:>10}{flow_after[name]:>10}")

    for label, metrics in (("before", flow_before), ("after", flow_after)):
        problems = flow_problems(metrics)
        lines.append("")
        lines.append(f"Problems {label}: " + ("(none)" if not problems else ""))
        for problem in problems:
            lines.append(f"  {problem}")
    return lines


def text_logging(
    result, before, after, flow_before, flow_after, band=None, filename="split_log.txt"
):
    """Write a plain-text log of the score change, flow, every split, and every skip."""
    lines = [
        "SPLIT LOG",
        "=========",
        "",
    ]
    lines.extend(score_lines(before, after, band))
    lines.extend(["", "FLOW METRICS", "------------"])
    lines.extend(flow_lines(flow_before, flow_after))
    lines.extend([
        "",
        f"Sentences split:             {len(result['splits'])}",
        f"Sentences skipped:           {len(result['skipped'])}",
    ])
    if result.get("stop_reason"):
        lines.append(result["stop_reason"])
    lines.extend([
        "",
        "SPLITS APPLIED",
        "--------------",
    ])

    if not result["splits"]:
        lines.append("  (none)")
        lines.append("")
    else:
        for i, item in enumerate(result["splits"], start=1):
            conns = ", ".join(item["connectors"])
            lines.append(f"{i}. connector: {conns}")
            lines.append(f"   original: {item['original']}")
            lines.append(f"   new:      {' '.join(item['new_sentences'])}")
            for note in item.get("notes", []):
                lines.append(f"   note:     {note}")
            lines.append("")

    lines.append("SKIPPED SENTENCES")
    lines.append("-----------------")
    if not result["skipped"]:
        lines.append("  (none)")
        lines.append("")
    else:
        for item in result["skipped"]:
            lines.append(f"  - [{item['reason']}] {item['sentence']}")
        lines.append("")

    # Flatten fallbacks are not skips (the split still happened), so they get
    # their own section.
    # Flow and score should count sentences/words identically (both use
    # reading_level.sentences). If they ever drift apart, say so loudly.
    warnings = list(result["warnings"])
    for label, flow, score in (
        ("before", flow_before, before),
        ("after", flow_after, after),
    ):
        if abs(flow["mean_length"] - score.mean_sentence_length) > 0.01:
            warnings.append(
                f"WARNING: mean sentence length mismatch ({label}): "
                f"flow={flow['mean_length']} score={score.mean_sentence_length}"
            )

    lines.append("WARNINGS")
    lines.append("--------")
    if not warnings:
        lines.append("  (none)")
    else:
        for warning in warnings:
            lines.append(f"  - {warning}")
    lines.append("")

    path = os.path.join(HERE, filename)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")
    print(f"Wrote {path}")
    return path


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Split compound sentences joined by coordinating conjunctions."
    )
    parser.add_argument("passage_file", help="Path to the passage text file")
    parser.add_argument(
        "target_grade",
        nargs="?",
        default=None,
        help="Optional target grade; adds an in-band check to the score report",
    )
    parser.add_argument(
        "--target-sl",
        type=float,
        default=None,
        help="Stop splitting once mean sentence length is at or below this",
    )
    args = parser.parse_args()

    # Allow paths relative to either the current folder or rewritefeature/.
    path = args.passage_file
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(HERE, path)

    with open(path, encoding="utf-8") as handle:
        passage = handle.read().strip()

    # The target grade does not change what gets split (target_sl does);
    # it only adds a band check to the report.
    band = target_band(args.target_grade) if args.target_grade else None

    result = split_pipeline(passage, target_sl=args.target_sl)

    # Score with the same formula as score.py (sentence length is NOT frozen here,
    # since shorter sentences are the whole point of splitting).
    before = estimate_grade(passage)
    after = estimate_grade(result["new_passage"])
    flow_before = flow_metrics(passage)
    flow_after = flow_metrics(result["new_passage"])

    text_logging(result, before, after, flow_before, flow_after, band)

    out_path = os.path.join(HERE, "splitpassage.txt")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(result["new_passage"] + "\n")
    print(f"Wrote {out_path}")

    print()
    for line in score_lines(before, after, band):
        print(line)
    print("\n--- new passage ---")
    print(result["new_passage"])


if __name__ == "__main__":
    main()
