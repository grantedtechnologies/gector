"""Rewrite pipeline for the /adjust service, backed by the Cosmos synonym store.

adjust(draft, reading_level, protected_terms)   the whole pipeline for one
    draft: pull hard words from Cosmos, split + swap (adjustment.adjust_passage),
    then GECToR grammar repair. Called by service.py.

Older word-swap-only helpers (from when this lived in GrantedReading):
  prepare_words(draft, reading_level)   pulls the draft's hard words from Cosmos.
  swap_passage(text, reading_level, protected_terms)   swaps hard words for
      easier synonyms using the words Cosmos has.

The runtime only READS words from Cosmos. Words Cosmos doesn't have are skipped;
the table is built offline by GrantedReading rebuild_table/.

Everything fails soft: if the heavy libraries (torch/spaCy) aren't installed
or Cosmos is down, these return the text unchanged and log why. The heavy
models load once per process (about 10s the first time).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
REWRITE_DIR = os.path.join(HERE, "rewritefeature")

_load_lock = threading.Lock()
# swap.py keeps its word table in module globals: one swap at a time.
_swap_lock = threading.Lock()
_state: dict = {}
# Cosmos word documents already fetched by this process.
_docs: dict[str, dict] = {}


def _log(event, **fields):
    """One JSON log line; run_id ties it to the /generate run in llm_pipeline."""
    logger.info(json.dumps({"stage": f"leveler.{event}", **fields}, default=str))


def _ms(started) -> int:
    return int((time.perf_counter() - started) * 1000)


def enabled() -> bool:
    if (os.getenv("LEVELER_ENABLED") or "true").strip().lower() in ("0", "false", "no"):
        return False
    try:
        from ai_fixtures import mock_ai_enabled

        # Mock/e2e runs must never write fixture words into the real Cosmos store.
        return not mock_ai_enabled()
    except Exception:
        return True


def _load():
    """Import swap.py (spaCy + DistilBERT) once. Returns the module or None."""
    if "swap" in _state or "error" in _state:
        return _state.get("swap")
    with _load_lock:
        if "swap" in _state or "error" in _state:
            return _state.get("swap")
        try:
            if REWRITE_DIR not in sys.path:
                sys.path.insert(0, REWRITE_DIR)
            started = time.perf_counter()
            import adjustment
            import join
            import swap
            from wordtable import cosmos_words, lexicon

            # Preload WordNet corpus + Cosmos client now so the first /adjust
            # request doesn't pay for parsing WordNet or opening the TLS pool.
            lexicon.wordnet.ensure_loaded()
            try:
                cosmos_words.get_container()
            except Exception as exc:
                logger.warning("leveler: Cosmos warm-up skipped: %s", exc)

            _state["adjustment"] = adjustment
            _state["join"] = join
            _state["cosmos"] = cosmos_words
            _state["lexicon"] = lexicon
            _state["swap"] = swap
            _log("models_loaded", ms=_ms(started))
        except Exception as exc:
            _state["error"] = exc
            logger.warning("leveler: unavailable, word swaps disabled: %s", exc)
    return _state.get("swap")


def preload_async() -> None:
    """Load models in the background (called on class pick)."""
    if not enabled():
        return
    threading.Thread(target=_load, daemon=True).start()


def _target_grade(reading_level) -> int:
    from reading_level import score as rl_score

    return int(round(rl_score.target_band(reading_level).center))


def _has_usable_synonym(lexicon, freq_table, lemma, word_grade, target_grade, direction):
    """True if WordNet has at least one single-word synonym in the target grade range.

    Checked locally before reading Cosmos so we skip words swap.py would
    immediately reject.
    """
    for synset in lexicon.wordnet.synsets(lemma):
        for name in synset.lemma_names():
            syn = name.lower()
            if syn == lemma or "_" in syn or "-" in syn:
                continue
            syn_grade = lexicon.grade_for_word(syn, freq_table)
            if syn_grade is None:
                continue
            if direction == "raise":
                if word_grade < syn_grade <= target_grade + 1:
                    return True
            else:
                if syn_grade <= target_grade and (word_grade is None or syn_grade < word_grade):
                    return True
    return False


def _hard_lemmas(sw, passage, grade):
    # Every hard lemma that actually has an easier synonym in WordNet.
    lexicon = _state["lexicon"]
    raw = lexicon.discover_missing_lemmas(passage, grade, {}, sw.nlp, sw.freq_table)
    # Phrases can replace a word that has no easier WordNet synonym, so fetch
    # every hard lemma when USE_PHRASES is on.
    if getattr(sw, "use_phrases", lambda: False)():
        return raw
    return [
        w for w in raw
        if _has_usable_synonym(
            lexicon, sw.freq_table, w, lexicon.grade_for_word(w, sw.freq_table), grade, "lower"
        )
    ]


# Raise path: at most this many easy words per passage get fetched/built.
MAX_EASY_LEMMAS = 20


def _easy_lemmas(sw, passage, grade):
    """Words below the target that a harder synonym could replace (raise path)."""
    lexicon = _state["lexicon"]
    lemmas, seen = [], set()
    for token in sw.nlp(passage):
        if token.pos_ not in lexicon.POS_TO_WN or token.pos_ == "PROPN":
            continue
        lemma = token.lemma_.lower()
        if not lemma or lemma in seen:
            continue
        seen.add(lemma)
        word_grade = lexicon.grade_for_word(lemma, sw.freq_table)
        # Same range swap.find_candidates(direction="raise") uses.
        if word_grade is None or not (0 < word_grade < grade):
            continue
        if not _has_usable_synonym(lexicon, sw.freq_table, lemma, word_grade, grade, "raise"):
            continue
        lemmas.append(lemma)
        if len(lemmas) >= MAX_EASY_LEMMAS:
            break
    return lemmas


def _fetch(lemmas, run_id=None):
    """Point-read lemmas we haven't cached yet from Cosmos. Returns (found, missing)."""
    wanted = [w for w in lemmas if w not in _docs]
    if not wanted:
        return 0, []
    started = time.perf_counter()
    found, missing = _state["cosmos"].fetch_words(wanted)
    for doc in found:
        _docs[doc["word"]] = doc
    _log(
        "cosmos_fetch",
        run_id=run_id,
        ms=_ms(started),
        asked=wanted,
        found=[doc["word"] for doc in found],
        missing=missing,
        already_cached=[w for w in lemmas if w not in wanted],
    )
    return len(found), missing


def prepare_words(passage: str, reading_level, run_id=None) -> dict:
    """Pull the passage's hard words from Cosmos (read-only)."""
    if not enabled():
        return {"skipped": "disabled"}
    started = time.perf_counter()
    try:
        sw = _load()
        if sw is None:
            return {"skipped": "unavailable"}
        load_ms = _ms(started)
        grade = _target_grade(reading_level)
        phase_started = time.perf_counter()
        lemmas = _hard_lemmas(sw, passage, grade)
        lemmas_ms = _ms(phase_started)
        from_cosmos, missing = _fetch(lemmas, run_id)
        # Misses are queued after a full adjust, not during this prefetch.
        stats = {
            "target_grade": grade,
            "hard_words": len(lemmas),
            "from_cosmos": from_cosmos,
            "words_missing": missing,
            "ms": _ms(started),
        }
        _log(
            "prepare_words",
            run_id=run_id,
            load_ms=load_ms,
            find_hard_words_ms=lemmas_ms,
            hard_lemmas=lemmas,
            **stats,
        )
        return stats
    except Exception as exc:
        logger.exception("leveler.prepare_words failed")
        return {"error": str(exc), "ms": _ms(started)}


def _swap_detail(swap):
    """What one applied swap did, for the logs."""
    return {
        "word": swap.get("word"),
        "synonym": swap.get("synonym"),
        "lemma": swap.get("lemma"),
        "sense": swap.get("sense"),
        "sense_confidence": swap.get("confidence"),
        "synonym_grade": swap.get("syn_grade"),
        "fit": swap.get("fit"),
        "impact": swap.get("impact"),
        "pass": swap.get("pass"),
        "provisional": swap.get("provisional"),
        "sentence": swap.get("sentence"),
    }


def swap_passage(passage: str, reading_level, protected_terms=None, run_id=None) -> tuple[str, dict]:
    """Swap hard words for easier synonyms. Returns (text, stats); never raises."""
    if not enabled():
        return passage, {"skipped": "disabled"}
    started = time.perf_counter()
    timings = {}
    try:
        sw = _load()
        if sw is None:
            return passage, {"skipped": "unavailable"}
        grade = _target_grade(reading_level)
        # The rewrite can add new hard words: fetch those from Cosmos.
        phase_started = time.perf_counter()
        lemmas = _hard_lemmas(sw, passage, grade)
        timings["find_hard_words_ms"] = _ms(phase_started)
        phase_started = time.perf_counter()
        _found, missing = _fetch(lemmas, run_id)
        timings["cosmos_fetch_ms"] = _ms(phase_started)
        # Misses are queued after the passage finishes.
        available = [w for w in lemmas if w in _docs]

        lock_started = time.perf_counter()
        with _swap_lock:
            timings["lock_wait_ms"] = _ms(lock_started)
            mean_sl = sw.mean_sentence_length(passage)
            before = sw.score_passage(passage, grade, mean_sl)
            stats = {
                "target_grade": grade,
                "grade_before": round(before["estimated_grade"], 2),
                "words_available": len(available),
                "words_not_ready": [w for w in lemmas if w not in _docs],
            }
            if before["in_band"] or before["below_target"]:
                stats["skipped"] = "already in band" if before["in_band"] else "below band"
                stats["ms"] = _ms(started)
                _log("swap", run_id=run_id, hard_lemmas=lemmas, **timings, **stats)
                return passage, stats
            if not available:
                stats["skipped"] = "no hard words in Cosmos yet"
                stats["ms"] = _ms(started)
                _log("swap", run_id=run_id, hard_lemmas=lemmas, **timings, **stats)
                return passage, stats

            # Point swap.py at just the words this passage needs, from Cosmos.
            docs = [_docs[w] for w in available]
            table, matrix, word_means = _state["cosmos"].documents_to_store(docs)
            sw.synonym_table, sw.sense_matrix, sw.word_means = table, matrix, word_means
            # swap.py compares lemmas, so protect both "running" and "run".
            protected = set()
            for term in protected_terms or []:
                term = str(term).lower().strip()
                if not term:
                    continue
                protected.add(term)
                protected.update(tok.lemma_.lower() for tok in sw.nlp(term))
            sw.PROTECTED_WORDS = protected
            phase_started = time.perf_counter()
            try:
                sw.clear_misses()
                result = sw.lower_passage(passage, grade)
            finally:
                sw.PROTECTED_WORDS = set()
            timings["lower_passage_ms"] = _ms(phase_started)

        new_text = result["new_passage"]
        evaluated = result.get("evaluated") or []
        stats.update(
            {
                "swaps": len(result["applied"]),
                "grade_after": round(result["after"]["estimated_grade"], 2),
                "applied": [f"{s['word']}->{s['synonym']}" for s in result["applied"]],
                "ms": _ms(started),
            }
        )
        try:
            from wordtable.new_words_queue import record_misses_in_background

            record_misses_in_background(result.get("misses") or sw.collected_misses())
        except Exception:
            logger.warning("leveler.swap_passage: new-words queue skipped")
        _log(
            "swap",
            run_id=run_id,
            hard_lemmas=lemmas,
            protected=sorted(protected),
            candidates=len(result.get("candidates") or []),
            rejected=[
                {"word": e.get("word"), "reason": e.get("reason")}
                for e in evaluated
                if e.get("status") == "rejected"
            ],
            applied_detail=[_swap_detail(s) for s in result["applied"]],
            passes=[
                {
                    **{k: v for k, v in p.items() if k not in ("before", "after")},
                    "grade_before": (p.get("before") or {}).get("estimated_grade"),
                    "grade_after": (p.get("after") or {}).get("estimated_grade"),
                }
                for p in result.get("pass_summaries") or []
            ],
            **timings,
            **stats,
        )
        return new_text, stats
    except Exception as exc:
        logger.exception("leveler.swap_passage failed; keeping text unchanged")
        return passage, {"error": str(exc), "ms": _ms(started), **timings}


def _score_summary(score):
    return {
        "grade": round(score.estimated_grade, 2),
        "lexile": score.predicted_lexile,
        "mean_sl": score.mean_sentence_length,
        "mean_lf": score.mean_log_word_freq,
    }


def _word_set(text):
    return {w.lower() for w in text.split() if any(ch.isalnum() for ch in w)}


def _grammar_fix_targeted(sw, adjustment, adjusted, result):
    """Run GECToR ONLY on sentences with breaks (splits/joins) or gray/borderline swaps.

    Untouched sentences and normal safe-swap sentences are never sent to GECToR.
    Returns (fixed_passage, status_str, checked_sentence_count).
    """
    targets = []
    for sp in result.get("split_details") or []:
        targets.extend(s.strip() for s in (sp.get("new_sentences") or []) if s.strip())
    for jn in result.get("join_details") or []:
        if jn.get("joined"):
            targets.append(jn["joined"].strip())
    for item in result.get("applied") or []:
        if item.get("provisional") or item.get("borderline"):
            if item.get("sentence"):
                targets.append(item["sentence"].strip())

    if not targets:
        return adjusted, "skipped: no breaks or borderline swaps", 0

    target_sets = [_word_set(t) for t in targets]
    replacements = []
    for sent in sw.nlp(adjusted).sents:
        s_text = sent.text.strip()
        if not s_text:
            continue
        matched = s_text in targets
        if not matched:
            s_words = _word_set(s_text)
            if s_words:
                for t_words in target_sets:
                    if t_words and len(s_words & t_words) / max(len(s_words), len(t_words)) >= 0.75:
                        matched = True
                        break
        if matched:
            fixed = adjustment.grammar_fix(s_text) or s_text
            if fixed != s_text:
                # Preserve exact leading/trailing whitespace of the spaCy span.
                lead = sent.text[: len(sent.text) - len(sent.text.lstrip())]
                trail = sent.text[len(sent.text.rstrip()) :]
                replacements.append((sent.start_char, sent.end_char, f"{lead}{fixed}{trail}"))

    if not replacements:
        return adjusted, "no changes", len(targets)

    out = adjusted
    for start, end, new_text in sorted(replacements, key=lambda r: r[0], reverse=True):
        out = out[:start] + new_text + out[end:]
    return out, "changed", len(targets)


def adjust(passage: str, reading_level, protected_terms=None, run_id=None) -> tuple[str, dict]:
    """Whole pipeline for one draft: split + swap, then grammar repair. Never raises."""
    started = time.perf_counter()
    timings = {}
    try:
        phase_started = time.perf_counter()
        sw = _load()
        timings["load_ms"] = _ms(phase_started)
        if sw is None:
            return passage, {"error": f"pipeline unavailable: {_state.get('error')}"}
        adjustment = _state["adjustment"]
        grade = _target_grade(reading_level)

        # Check band first: if already in band, return immediately (no Cosmos/Qwen).
        # Teachers see the raw score. Planning uses the adjusted score when enabled.
        original_score = adjustment.estimate_grade(passage)
        original_adjusted = adjustment.estimate_grade_adjusted(passage, grade)
        start_grade = adjustment.planning_score(passage, grade).estimated_grade
        band = adjustment.target_band(grade)
        protected_nouns = adjustment.protected_domain_nouns(passage, grade)
        if band.low <= start_grade <= band.high:
            summary = _score_summary(original_score)
            stats = {
                "status": "already in band",
                "direction": "none",
                "target_grade": grade,
                "raise_target_grade": None,
                "band": band.display,
                "original": summary,
                "after_split": None,
                "after_join": None,
                "after_swap": None,
                "final": summary,
                "original_adjusted": _score_summary(original_adjusted),
                "final_adjusted": _score_summary(original_adjusted),
                "protected_domain_nouns": protected_nouns,
                "splits": 0,
                "joins": 0,
                "swaps": 0,
                "applied": [],
                "grammar": "skipped: already in band",
                "hard_words": 0,
                "words_available": 0,
                "ms": _ms(started),
                **timings,
            }
            _log("adjust", run_id=run_id, **stats)
            return passage, stats

        # Too hard -> hard words to swap down. Too easy -> easy words to swap up,
        # plus rule joins. Either way only words already in Cosmos are used.
        too_easy = start_grade < band.low
        phase_started = time.perf_counter()
        if too_easy:
            lemmas = _easy_lemmas(sw, passage, adjustment.raise_work_grade(start_grade, band))
        else:
            lemmas = _hard_lemmas(sw, passage, grade)
        timings["find_words_ms"] = _ms(phase_started)
        phase_started = time.perf_counter()
        _found, missing = _fetch(lemmas, run_id)
        timings["cosmos_fetch_ms"] = _ms(phase_started)
        # Table misses are collected during swap and queued after the result is ready.

        # swap.py compares lemmas, so protect both "running" and "run".
        protected = set()
        for term in protected_terms or []:
            term = str(term).lower().strip()
            if term:
                protected.add(term)
                protected.update(tok.lemma_.lower() for tok in sw.nlp(term))

        available = [w for w in lemmas if w in _docs]
        lock_started = time.perf_counter()
        with _swap_lock:
            timings["lock_wait_ms"] = _ms(lock_started)
            # Point swap.py at just the words this passage needs, from Cosmos.
            docs = [_docs[w] for w in available]
            if docs:
                table, matrix, word_means = _state["cosmos"].documents_to_store(docs)
                sw.synonym_table, sw.sense_matrix, sw.word_means = table, matrix, word_means
            else:
                sw.synonym_table, sw.word_means = {}, {}
            sw.PROTECTED_WORDS = protected
            phase_started = time.perf_counter()
            try:
                result = adjustment.adjust_passage(passage, grade, use_llm=not too_easy)
            finally:
                sw.PROTECTED_WORDS = set()
                timings["split_swap_ms"] = _ms(phase_started)

        # Remember our splits so a later raise can undo them (join.py pattern 3).
        try:
            _state["join"].record_splits(result.get("split_details"))
        except Exception:
            logger.exception("leveler.adjust: could not record splits")

        adjusted = result["final_passage"]
        final_text = adjusted
        grammar = "skipped: text unchanged"
        grammar_sentences_checked = 0
        # GECToR only repairs sentences with breaks or gray/borderline swaps.
        if adjusted.strip() != passage.strip():
            phase_started = time.perf_counter()
            try:
                final_text, grammar, grammar_sentences_checked = _grammar_fix_targeted(
                    sw, adjustment, adjusted, result
                )
            except Exception as exc:
                logger.exception("leveler.adjust: grammar repair failed; keeping split/swap text")
                grammar = f"failed: {exc}"
            timings["grammar_ms"] = _ms(phase_started)

        final_score = adjustment.estimate_grade(final_text)
        final_adjusted = adjustment.estimate_grade_adjusted(final_text, grade)
        stats = {
            "status": result.get("status"),
            "direction": result.get("direction"),
            "target_grade": grade,
            "raise_target_grade": result.get("raise_target_grade"),
            "band": result["band"].display,
            "original": _score_summary(result["original"]),
            "after_split": _score_summary(result["after_split"]) if result.get("after_split") else None,
            "after_join": _score_summary(result["after_join"]) if result.get("after_join") else None,
            "after_swap": _score_summary(result["after_swap"]) if result.get("after_swap") else None,
            "final": _score_summary(final_score),
            # Adjusted score is internal until the worksheet glossary exists. Teachers see the raw score.
            "original_adjusted": _score_summary(
                result.get("original_adjusted") or adjustment.estimate_grade_adjusted(passage, grade)
            ),
            "final_adjusted": _score_summary(final_adjusted),
            "protected_domain_nouns": adjustment.protected_domain_nouns(final_text, grade),
            "splits": result.get("splits", 0),
            "joins": result.get("joins", 0),
            "swaps": result["swaps"],
            "applied": [f"{s['word']}->{s['synonym']}" for s in result.get("applied") or []],
            "grammar": grammar,
            "grammar_sentences_checked": grammar_sentences_checked,
            "text_before_grammar": adjusted,
            "hard_words": len(lemmas),
            "lemmas": lemmas,
            "words_available": len(available),
            "words_missing": missing,
            "split_details": result.get("split_details"),
            "join_details": result.get("join_details"),
            "join_skipped": result.get("join_skipped"),
            "ms": _ms(started),
            **timings,
        }
        _log(
            "adjust",
            run_id=run_id,
            words_not_ready=[w for w in lemmas if w not in _docs],
            protected=sorted(protected),
            plan=result.get("plan"),
            applied_detail=[_swap_detail(s) for s in result.get("applied") or []],
            text_before=passage,
            text_after_split_swap=adjusted,
            text_final=final_text,
            **stats,
        )
        # Queue after the result is ready so a slow Redis/Cosmos write cannot delay the teacher.
        try:
            from wordtable.new_words_queue import record_misses_in_background

            record_misses_in_background(result.get("misses") or sw.collected_misses())
        except Exception:
            logger.warning("leveler.adjust: new-words queue skipped")
        return final_text, stats
    except Exception as exc:
        logger.exception("leveler.adjust failed; keeping text unchanged")
        return passage, {"error": str(exc), "ms": _ms(started), **timings}
