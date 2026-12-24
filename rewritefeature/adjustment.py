"""Orchestrator: run every adjustment step in order (split, then swap).

Reads word documents from Cosmos only; the table is built offline by
GrantedReading rebuild_table/.

Usage:
  python adjustment.py idealtext 7              # ".txt" is optional
  python adjustment.py idealtext.txt 3

Writes adjustment_log.txt and adjustedpassage_final.txt. It never touches
split_log.txt, swap_log.txt, or adjestedpassage.txt (those belong to the
standalone split.py / swap.py runs).
"""

import argparse
import os
import sys
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import swap
from swap import lower_passage
from split import split_pipeline
from join import join_pipeline
from join_llm import llm_joiner
from swap import raise_passage
from granted_shared.domain_nouns import protected_domain_nouns
from reading_level.score import (
    LEXILE_COEF_SENTENCE_LENGTH,
    LEXILE_COEF_WORD_FREQ,
    estimate_grade,
    estimate_grade_adjusted,
    grade_to_lexile,
    planning_score,
    target_band,
)


def _summary(score):
    """The numbers we report for one version of the passage."""
    return {
        "grade": score.estimated_grade,
        "lexile": score.predicted_lexile,
        "mean_sl": score.mean_sentence_length,
        "mean_lf": score.mean_log_word_freq,
    }


# ---------------------------------------------------------------------------
# FUNCTION 1: HEADROOM
# ---------------------------------------------------------------------------

def estimate_headroom(passage, target_grade):
    """How far can each method lower the ORIGINAL passage on its own, all-out?"""
    # Headroom uses the planning score (adjusted when USE_DOMAIN_ADJUSTED_SCORE).
    before = _summary(planning_score(passage, target_grade))

    # Split max: no length stop, but still gated by flow metrics, so this is
    # the most splitting we are ALLOWED to do.
    split_result = split_pipeline(passage, target_sl=None)
    split_after = _summary(planning_score(split_result["new_passage"], target_grade))

    # Swap max: apply every accepted swap, no band stop rule.
    swap_result = lower_passage(passage, target_grade, stop_at_band=False)
    swap_after = _summary(planning_score(swap_result["new_passage"], target_grade))

    return {
        "before": before,
        "split": {
            "after": split_after,
            "max_drop": round(before["lexile"] - split_after["lexile"], 1),
        },
        "swap": {
            "after": swap_after,
            "max_drop": round(before["lexile"] - swap_after["lexile"], 1),
        },
    }


# ---------------------------------------------------------------------------
# FUNCTION 2: PLAN
# ---------------------------------------------------------------------------

def plan_targets(passage, target_grade, headroom):
    """Decide how much Lexile drop each method should provide."""
    # TODO: replace the proportional split with per-grade median sentence
    # length / word frequency from the calibration passages.
    # plan_targets reads headroom, which was scored with planning_score.
    current = headroom["before"]
    center = target_band(target_grade).center
    needed_drop = current["lexile"] - grade_to_lexile(center)

    # A method can't help if its max drop is zero or negative.
    split_max = max(0.0, headroom["split"]["max_drop"])
    swap_max = max(0.0, headroom["swap"]["max_drop"])
    total_max = split_max + swap_max

    # Share the needed drop in proportion to each method's max. If one max
    # is 0, its fraction is 0 and the other method gets all of it.
    # Each share is capped at that method's max.
    if total_max > 0 and needed_drop > 0:
        split_share = min(needed_drop * split_max / total_max, split_max)
        swap_share = min(needed_drop * swap_max / total_max, swap_max)
    else:
        split_share = 0.0
        swap_share = 0.0

    # Turn the split share into a mean sentence length goal.
    # Lexile = ... + C * mean_sl, so dropping X Lexile means mean_sl falls by X / C.
    target_sl = current["mean_sl"] - split_share / LEXILE_COEF_SENTENCE_LENGTH

    # Same idea for word frequency (log only; swap.py finds its own stopping point).
    # B is negative, so a Lexile drop means mean_lf goes UP (more common words).
    target_lf = current["mean_lf"] - swap_share / LEXILE_COEF_WORD_FREQ

    shortfall = 0.0
    if total_max < needed_drop:
        shortfall = needed_drop - total_max

    return {
        "needed_drop": round(needed_drop, 1),
        "split_share": round(split_share, 1),
        "swap_share": round(swap_share, 1),
        "target_sl": round(target_sl, 2),
        "target_lf": round(target_lf, 3),
        "shortfall": round(shortfall, 1),
    }


# ---------------------------------------------------------------------------
# FUNCTION 3: RAISE (below band)
# ---------------------------------------------------------------------------

# The algorithmic raise (joins + harder swaps) goes at most about this many
# grades above where the passage started.
RAISE_MAX_GRADES = 2.0


def raise_work_grade(original_grade, band):
    """Grade the raise actually aims for: the band centre, but at most +2 grades."""
    raise_to = min(band.center, original_grade + RAISE_MAX_GRADES)
    return max(1, int(round(raise_to)))


def raise_level(passage, target_grade, result, use_llm=True):
    """Make a too-easy passage harder: join sentences first, then harder swaps."""
    band = result["band"]
    # Raise planning follows the same score the rest of the adjuster uses.
    planning_original = planning_score(passage, target_grade)
    work_grade = raise_work_grade(planning_original.estimated_grade, band)
    work_band = target_band(work_grade)
    result["direction"] = "raise"
    result["raise_target_grade"] = work_grade

    # 1. Joins (undo our own splits, rule patterns, then LLM), stopping in the working band.
    join_result = join_pipeline(
        passage,
        stop_grade=work_band.low,
        ceiling_grade=work_band.high,
        llm_joiner=llm_joiner if use_llm else None,
    )
    joined = join_result["new_passage"]
    result["after_join"] = estimate_grade(joined)
    result["joins"] = len(join_result["joins"])
    result["join_details"] = join_result["joins"]
    result["join_skipped"] = join_result["skipped"]

    # 2. Harder synonyms with the normal stop rule; sentence length frozen post-join.
    swap_result = raise_passage(joined, work_grade)
    final_passage = swap_result["new_passage"]
    result["swaps"] = len(swap_result["applied"])
    result["applied"] = swap_result["applied"]

    final = estimate_grade(final_passage)
    result["after_swap"] = final
    result["final_adjusted"] = estimate_grade_adjusted(final_passage, target_grade)
    result["final_passage"] = final_passage
    result["protected_domain_nouns"] = protected_domain_nouns(final_passage, target_grade)
    position = _band_status(planning_score(final_passage, target_grade), band)
    if position == "in":
        result["status"] = "raised into band"
    elif work_band.high < band.low:
        result["status"] = f"raised partially (capped at +{RAISE_MAX_GRADES:g} grades)"
    else:
        result["status"] = "still below band (closest achievable)"
    result["misses"] = swap.collected_misses()
    return result


# ---------------------------------------------------------------------------
# FUNCTION 4: ADJUST
# ---------------------------------------------------------------------------

def undo_splits_below_band(text, splits, band):
    """Undo splits (latest first) while splitting alone has pushed the passage below band.

    In a short passage one split can move the grade ~2 points, jumping right
    over the band. Swaps move it in much smaller steps, so they finish the job.
    """
    kept = list(splits)
    undone = []
    while kept and planning_score(text, band.center).estimated_grade < band.low:
        split = kept.pop()
        pieces = " ".join(split["new_sentences"])
        if pieces not in text:
            break
        text = text.replace(pieces, split["original"], 1)
        undone.append(split)
    return text, kept, undone


def _band_status(score, band):
    if score.estimated_grade < band.low:
        return "below"
    if score.estimated_grade > band.high:
        return "above"
    return "in"


def adjust_passage(passage, target_grade, use_llm=True):
    """Run the full pipeline: initial checks, plan, split, swap, final score.

    Too-easy passages go the other way: join sentences, then harder swaps.
    Uses whatever words the caller loaded into swap's table from Cosmos;
    missing words are never built here.
    """
    band = target_band(target_grade)

    # Collect table misses during swap; the caller queues them after the result is ready.
    swap.clear_misses()

    original = estimate_grade(passage)
    original_adjusted = estimate_grade_adjusted(passage, target_grade)
    result = {
        "band": band,
        "original": original,
        "original_adjusted": original_adjusted,
        "headroom": None,
        "plan": None,
        "after_split": None,
        "after_swap": None,
        "final_passage": passage,
        "direction": "lower",
        "splits": 0,
        "swaps": 0,
        "protected_domain_nouns": protected_domain_nouns(passage, target_grade),
    }

    # Nothing to do if it's already right; too-easy text takes the raise path.
    # Final/start status uses the planning score; teachers still see the raw grade.
    position = _band_status(planning_score(passage, target_grade), band)
    if position == "in":
        result["status"] = "already in band"
        result["final_adjusted"] = original_adjusted
        result["misses"] = swap.collected_misses()
        return result
    if position == "below":
        return raise_level(passage, target_grade, result, use_llm=use_llm)

    # 1. How much can each method do, and how should we share the work?
    headroom = estimate_headroom(passage, target_grade)
    plan = plan_targets(passage, target_grade, headroom)
    result["headroom"] = headroom
    result["plan"] = plan

    # 2. Split first, stopping at the planned mean sentence length.
    split_result = split_pipeline(passage, target_sl=plan["target_sl"])
    split_passage, kept, undone = undo_splits_below_band(
        split_result["new_passage"], split_result["splits"], band
    )
    result["after_split"] = estimate_grade(split_passage)
    result["splits"] = len(kept)
    result["split_details"] = kept
    result["splits_undone"] = undone

    # 3. Swap with the NORMAL stop rule.
    # swap.py freezes sentence length at the post-split value, so it
    # automatically covers whatever drop the splits didn't.
    swap_result = lower_passage(split_passage, target_grade)
    final_passage = swap_result["new_passage"]
    result["swaps"] = len(swap_result["applied"])
    result["applied"] = swap_result["applied"]

    # 4. Final score and status.
    # Raw grade is stored for teachers. Status uses the planning score.
    final = estimate_grade(final_passage)
    result["after_swap"] = final
    result["final_adjusted"] = estimate_grade_adjusted(final_passage, target_grade)
    result["final_passage"] = final_passage
    result["protected_domain_nouns"] = protected_domain_nouns(final_passage, target_grade)
    result["status"] = {
        "in": "in band",
        "above": "still above band (closest achievable)",
        "below": "below band",
    }[_band_status(planning_score(final_passage, target_grade), band)]
    result["misses"] = swap.collected_misses()

    # TODO: GECToR repair and perplexity check go here.
    return result


# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

def _result_lines(result):
    """RESULT table: original / after split / after swap."""
    band = result["band"]
    columns = [("original", result["original"])]
    if result["after_split"] is not None:
        columns.append(("after split", result["after_split"]))
    if result["after_swap"] is not None:
        columns.append(("after swap", result["after_swap"]))

    header = f"{'':<12}" + "".join(f"{name:>14}" for name, _ in columns)
    rows = [
        ("grade", lambda s: s.estimated_grade),
        ("Lexile", lambda s: s.predicted_lexile),
        ("mean_sl", lambda s: s.mean_sentence_length),
        ("mean_lf", lambda s: s.mean_log_word_freq),
        ("in band", lambda s: _band_status(s, band) == "in"),
    ]
    lines = [header]
    for label, get in rows:
        lines.append(f"{label:<12}" + "".join(f"{str(get(s)):>14}" for _, s in columns))
    return lines


def write_log(result, filename="adjustment_log.txt"):
    band = result["band"]
    original = result["original"]
    lines = [
        "ADJUSTMENT LOG",
        "==============",
        "",
        f"Target: {band.display} ({band.low:g}–{band.high:g})",
        f"Initial score: grade {original.estimated_grade}, "
        f"Lexile {original.predicted_lexile}",
        # Adjusted score is internal until the worksheet glossary exists. Teachers see the raw score.
        f"Raw grade before/after: {original.estimated_grade} / "
        f"{(result['after_swap'] or original).estimated_grade}",
        f"Adjusted grade before/after: "
        f"{(result.get('original_adjusted') or original).estimated_grade} / "
        f"{(result.get('final_adjusted') or result.get('original_adjusted') or original).estimated_grade}",
        "Protected domain nouns: "
        + (
            ", ".join(
                f"{item['word']} ({item['category']})"
                for item in (result.get("protected_domain_nouns") or [])
            )
            or "(none)"
        ),
        "",
    ]

    headroom = result["headroom"]
    if headroom is not None:
        lines.extend([
            "HEADROOM (each method all-out on the original passage)",
            "------------------------------------------------------",
            f"{'':<12}{'split max':>14}{'swap max':>14}",
        ])
        split_after = headroom["split"]["after"]
        swap_after = headroom["swap"]["after"]
        for key, label in (
            ("grade", "grade"),
            ("lexile", "Lexile"),
            ("mean_sl", "mean_sl"),
            ("mean_lf", "mean_lf"),
        ):
            lines.append(f"{label:<12}{split_after[key]:>14}{swap_after[key]:>14}")
        lines.append(
            f"{'Lexile drop':<12}{headroom['split']['max_drop']:>14}"
            f"{headroom['swap']['max_drop']:>14}"
        )
        lines.append("")

    plan = result["plan"]
    if plan is not None:
        lines.extend([
            "PLAN",
            "----",
            f"needed drop:  {plan['needed_drop']} Lexile",
            f"split share:  {plan['split_share']} Lexile",
            f"swap share:   {plan['swap_share']} Lexile",
            f"target_sl:    {plan['target_sl']}",
            f"target_lf:    {plan['target_lf']}  (log only)",
            f"shortfall:    {plan['shortfall']} Lexile",
            "",
        ])

    lines.extend(["RESULT", "------"])
    lines.extend(_result_lines(result))
    lines.extend([
        "",
        f"Splits applied: {result['splits']}",
        f"Swaps applied:  {result['swaps']}",
        f"Final status:   {result['status']}",
    ])

    path = os.path.join(HERE, filename)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"Wrote {path}")
    return path

# GECToR (endpoint.py) runs as a Python 3.7 helper in the same container,
# listening on localhost only. Set GECTOR_URL to point somewhere else (e.g. the
# old public Railway URL when running this service on a laptop).
GECTOR_URL = os.getenv("GECTOR_URL", "http://127.0.0.1:8001/fix_grammar")


def grammar_fix(passage):
    url = GECTOR_URL
    data = {
        "text": passage
    }
    # Needed only when GECTOR_URL points at the service's public /grammar route.
    key = (os.getenv("ADJUST_API_KEY") or "").strip()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    response = requests.post(url, json=data, headers=headers, timeout=60)
    response.raise_for_status()
    return response.json()["corrected_text"]
# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def find_passage_file(name):
    """Find the passage file, so `idealtext`, `idealtext.txt`, or a full path all work.

    Looks in the current folder first, then in rewritefeature/, trying the
    name as given and then with ".txt" added.
    """
    candidates = [name, name + ".txt"]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
        if not os.path.isabs(candidate):
            in_here = os.path.join(HERE, candidate)
            if os.path.isfile(in_here):
                return in_here
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Lower a passage's reading level: split sentences, then swap words."
    )
    parser.add_argument(
        "passage_file",
        help="Passage file, e.g. idealtext or idealtext.txt (.txt is optional)",
    )
    parser.add_argument("target_grade", type=int, help="Target grade level")
    args = parser.parse_args()

    path = find_passage_file(args.passage_file)
    if path is None:
        print(f"Could not find a passage file named {args.passage_file!r}", file=sys.stderr)
        sys.exit(1)

    with open(path, encoding="utf-8") as handle:
        passage = handle.read().strip()

    from dotenv import load_dotenv

    load_dotenv(os.path.join(REPO_ROOT, ".env"))
    found, missing = swap.use_cosmos_words(passage, args.target_grade)
    print(f"Cosmos: {len(found)} hard word(s) found; not in Cosmos: {missing or 'none'}")
    result = adjust_passage(passage, args.target_grade)
    try:
        from granted_shared.new_words_queue import record_misses

        record_misses(result.get("misses") or [])
    except Exception as exc:
        print(f"new-words queue skipped: {exc}")
    result["final_passage"] = grammar_fix(result["final_passage"])
    write_log(result)
    out_path = os.path.join(HERE, "adjustedpassage_final.txt")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(result["final_passage"] + "\n")
    print(f"Wrote {out_path}")

    print()
    for line in _result_lines(result):
        print(line)
    print(f"\nstatus: {result['status']}")
    print("\n--- final passage ---")
    print(result["final_passage"])


if __name__ == "__main__":
    main()
