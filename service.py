"""Rewrite microservice: one API call runs the whole adjustment pipeline.

POST /adjust   {"text": draft, "reading_level": "5", "protected_terms": [...], "run_id": "..."}
    -> {"text": adjusted passage, "stats": {...}, "run_id": "..."}
    Pipeline (leveler.adjust): Cosmos word vectors -> split -> swap -> GECToR grammar repair.
POST /warmup   load models + connect to Cosmos (fire-and-forget, 202).
GET  /health   liveness + whether the models are loaded.

Used by the GrantedReading table builder so stored vectors and grades come
from the same code the swaps use at request time:
POST /embed        {"items": [{"sentence", "start", "end"}]} -> {"vectors": [...]}
POST /center       {"groups": [{"vectors": [...], "mean": optional}]} -> {"groups": [{"mean", "centered"}]}
POST /word_grades  {"words": [...]} -> {"grades": {word: grade or null}}
POST /fit          {"items": [{"sentence", "start", "end", "replacement"}]} -> {"fits": [...]}

Used by the GrantedReading app for all reading-level scoring:
POST /score            {"texts": [...], "target_grade": optional} -> {"scores": [...]}
POST /band             {"grade": "5", "widen": optional} -> {"label", "display", "low", "high", "center"}
POST /vocab            {"grade": 5.0, "limit": optional} -> {"words": [...]}
POST /lexile_to_grade  {"lexiles": [...]} -> {"grades": [...]}
POST /sentences        {"texts": [...]} -> {"sentences": [[...], ...]}
Errors are 400 with "error_type": "invalid_grade" (bad grade) or
"reading_level" (scoring couldn't run; "reason" says why).

GECToR itself (endpoint.py) runs next to this app as a Python 3.7 helper on
localhost; see the Dockerfile. If ADJUST_API_KEY is set, callers must send
"Authorization: Bearer <key>".
"""

import hmac
import logging
import os
import threading
import time
import uuid

import requests

from dotenv import load_dotenv
from flask import Flask, jsonify, request

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
# The Azure SDK logs every Cosmos HTTP request/response at INFO; keep it quiet.
logging.getLogger("azure").setLevel(logging.WARNING)
logger = logging.getLogger("service")

import leveler  # noqa: E402  (after logging setup so its import-time logs show)
from wordtable.vectors import EMBEDDING_MODEL, VECTOR_DIM  # noqa: E402

API_KEY = (os.getenv("ADJUST_API_KEY") or "").strip()
# endpoint.py (GECToR) inside the same container; never exposed publicly.
INTERNAL_GECTOR_URL = "http://127.0.0.1:8001/fix_grammar"

app = Flask(__name__)

# Start loading spaCy/DistilBERT now so the first /adjust doesn't pay for it.
leveler.preload_async()


def _reconcile_new_words():
    """Background startup: rebuild Redis from Cosmos. Cosmos wins every disagreement."""
    try:
        from wordtable.new_words_queue import reconcile_redis_from_cosmos

        reconcile_redis_from_cosmos()
    except Exception as exc:
        logger.warning("new-words Redis reconcile skipped: %s", exc)


threading.Thread(target=_reconcile_new_words, daemon=True).start()


def _authorized() -> bool:
    if not API_KEY:
        return True
    header = request.headers.get("Authorization", "")
    return hmac.compare_digest(header, f"Bearer {API_KEY}")


BOOT_TIME = int(time.time())


@app.get("/health")
def health():
    return jsonify({
        "ok": True,
        "models_loaded": "swap" in leveler._state,
        "boot_time": BOOT_TIME,
        "embedding_model": EMBEDDING_MODEL,
        "vector_dim": VECTOR_DIM,
    })


@app.post("/warmup")
def warmup():
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    leveler.preload_async()
    return jsonify({"status": "accepted"}), 202


@app.post("/grammar")
def grammar():
    """GECToR alone: forwards to endpoint.py's handle_batch (localhost:8001).

    Same request/response shape as the internal /fix_grammar, so a local
    pipeline can set GECTOR_URL to this route and use the real model.
    """
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    started = time.perf_counter()
    try:
        response = requests.post(INTERNAL_GECTOR_URL, json={"text": text}, timeout=60)
        response.raise_for_status()
        corrected = response.json()["corrected_text"]
    except Exception as exc:
        logger.exception("grammar: GECToR call failed")
        return jsonify({"error": f"grammar model unavailable: {exc}"}), 502
    return jsonify({
        "corrected_text": corrected,
        "changed": corrected != text,
        "ms": int((time.perf_counter() - started) * 1000),
    })


# Per-request caps so one call can't tie up the single worker.
MAX_EMBED_ITEMS = 256
MAX_CENTER_GROUPS = 1000
MAX_WORDS = 5000
MAX_TEXTS = 100
MAX_VOCAB = 2000


def _list_field(body, name, limit):
    """Return body[name] if it is a non-empty list within the limit, else None."""
    value = body.get(name)
    if not isinstance(value, list) or not value or len(value) > limit:
        return None
    return value


@app.post("/embed")
def embed():
    """Contextual DistilBERT vector for a target word in each sentence.

    Runs the same embed_target, tokenizer and model swap.py uses, so the
    builder's stored sense vectors match runtime vectors exactly.
    start/end are character offsets of the word inside its sentence.
    A vector is null when the word's span has no tokens.
    """
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    items = _list_field(body, "items", MAX_EMBED_ITEMS)
    if items is None:
        return jsonify({"error": f"items must be a list of 1-{MAX_EMBED_ITEMS}"}), 400
    sw = leveler._load()
    if sw is None:
        return jsonify({"error": "models unavailable"}), 503
    from wordtable.vectors import embed_target

    vectors = []
    for i, item in enumerate(items):
        try:
            sentence, start, end = str(item["sentence"]), int(item["start"]), int(item["end"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": f"items[{i}] needs sentence, start, end"}), 400
        vec = embed_target(sentence, start, end, sw.tokenizer, sw.mlm_model.distilbert)
        vectors.append(None if vec is None else [float(x) for x in vec])
    return jsonify({"model": EMBEDDING_MODEL, "dim": VECTOR_DIM, "vectors": vectors})


@app.post("/center")
def center():
    """Per-word mean centering, the same center_vector swap.py applies at runtime.

    Each group is one word's vectors. Without "mean", the group's own mean is
    used (how the builder makes a word's mean); it is returned with the rows.
    """
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    groups = _list_field(body, "groups", MAX_CENTER_GROUPS)
    if groups is None:
        return jsonify({"error": f"groups must be a list of 1-{MAX_CENTER_GROUPS}"}), 400
    import numpy as np
    from wordtable.vectors import center_vector

    out = []
    for i, group in enumerate(groups):
        try:
            rows = np.asarray(group["vectors"], dtype=float)
            mean = group.get("mean")
            mean = rows.mean(axis=0) if mean is None else np.asarray(mean, dtype=float)
            if rows.ndim != 2 or not len(rows) or mean.shape != rows.shape[1:]:
                raise ValueError
        except (KeyError, TypeError, ValueError, AttributeError):
            return jsonify({"error": f"groups[{i}] needs vectors (and an optional mean) of one size"}), 400
        out.append({
            "mean": mean.tolist(),
            "centered": [center_vector(row, mean).tolist() for row in rows],
        })
    return jsonify({"groups": out})


@app.post("/word_grades")
def word_grades():
    """Grade for each word from the word-frequency table (null if unknown)."""
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    words = _list_field(body, "words", MAX_WORDS)
    if words is None:
        return jsonify({"error": f"words must be a list of 1-{MAX_WORDS}"}), 400
    from reading_level.word_frequency import get_default_table, grade_for_word

    table = get_default_table()
    return jsonify({"grades": {str(w): grade_for_word(str(w), table) for w in words}})


@app.post("/fit")
def fit():
    """Masked-LM fit of a replacement in the same slot the swapper scores.

    fit = logprob(replacement) - logprob(original). Used by the phrase builder
    so stored phrases meet the same MIN_FIT floor as runtime swaps.
    """
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    items = _list_field(body, "items", MAX_EMBED_ITEMS)
    if items is None:
        return jsonify({"error": f"items must be a list of 1-{MAX_EMBED_ITEMS}"}), 400
    sw = leveler._load()
    if sw is None:
        return jsonify({"error": "models unavailable"}), 503
    fits = []
    for i, item in enumerate(items):
        try:
            sentence = str(item["sentence"])
            start, end = int(item["start"]), int(item["end"])
            replacement = str(item["replacement"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": f"items[{i}] needs sentence, start, end, replacement"}), 400
        original = sentence[start:end]
        orig_lp = sw.masked_logprob(sentence, start, end, original, sw.tokenizer, sw.mlm_model)
        new_lp = sw.masked_logprob(sentence, start, end, replacement, sw.tokenizer, sw.mlm_model)
        if orig_lp is None or new_lp is None:
            fits.append(None)
        else:
            fits.append(new_lp - orig_lp)
    return jsonify({"fits": fits})


@app.post("/score")
def score():
    """Reading-level score per text.

    Without target_grade: the plain score (estimated_grade, lexile, ...).
    With target_grade: the full analyze_passage report (band, hard/easy words, ...).
    """
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    texts = _list_field(body, "texts", MAX_TEXTS)
    if texts is None:
        return jsonify({"error": f"texts must be a list of 1-{MAX_TEXTS}"}), 400
    from dataclasses import asdict

    from reading_level import ReadingLevelError
    from reading_level import score as rl_score

    target = body.get("target_grade")
    try:
        if target in (None, ""):
            scores = [asdict(rl_score.estimate_grade(str(t))) for t in texts]
        else:
            scores = [rl_score.report_as_json(rl_score.analyze_passage(str(t), target)) for t in texts]
    except ReadingLevelError as exc:
        return _reading_level_error(exc)
    except ValueError as exc:
        return _invalid_grade(exc)
    return jsonify({"scores": scores})


def _invalid_grade(exc):
    return jsonify({"error": str(exc), "error_type": "invalid_grade"}), 400


def _reading_level_error(exc):
    return jsonify({
        "error": str(exc), "error_type": "reading_level", "reason": getattr(exc, "reason", None),
    }), 400


@app.post("/band")
def band():
    """Target band for a grade ("K", "5", "grade_5", 5). Optional widen adds +/- tolerance."""
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    from reading_level import score as rl_score

    try:
        result = rl_score.target_band(body.get("grade"))
        if body.get("widen") is not None:
            result = rl_score.widen(result, float(body["widen"]))
    except (TypeError, ValueError) as exc:
        return _invalid_grade(exc)
    return jsonify({
        "label": result.label, "display": result.display,
        "low": result.low, "high": result.high, "center": result.center,
    })


@app.post("/vocab")
def vocab():
    """Words that sit at a grade (numeric, e.g. a band center), for prompts."""
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    try:
        grade = float(body.get("grade"))
        limit = body.get("limit")
        limit = None if limit is None else int(limit)
        if limit is not None and not 0 < limit <= MAX_VOCAB:
            raise ValueError(f"limit must be 1-{MAX_VOCAB}")
    except (TypeError, ValueError) as exc:
        return _invalid_grade(exc)
    from reading_level import ReadingLevelError
    from reading_level.word_frequency import vocab_for_level

    try:
        return jsonify({"words": vocab_for_level(grade, limit=limit)})
    except ReadingLevelError as exc:
        return _reading_level_error(exc)


@app.post("/lexile_to_grade")
def lexile_to_grade():
    """Grade (0-12) for each Lexile number."""
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    lexiles = _list_field(body, "lexiles", MAX_WORDS)
    if lexiles is None:
        return jsonify({"error": f"lexiles must be a list of 1-{MAX_WORDS}"}), 400
    from reading_level import score as rl_score

    try:
        grades = [rl_score.lexile_to_grade(float(x)) for x in lexiles]
    except (TypeError, ValueError):
        return jsonify({"error": "lexiles must be numbers"}), 400
    return jsonify({"grades": grades})


@app.post("/sentences")
def sentences():
    """Split each text into sentences the same way scoring counts them."""
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    texts = _list_field(body, "texts", MAX_TEXTS)
    if texts is None:
        return jsonify({"error": f"texts must be a list of 1-{MAX_TEXTS}"}), 400
    from reading_level.sentences import split_sentences

    return jsonify({"sentences": [split_sentences(str(t)) for t in texts]})


@app.post("/adjust")
def adjust():
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    reading_level = body.get("reading_level")
    if not text or reading_level in (None, ""):
        return jsonify({"error": "text and reading_level are required"}), 400
    protected = [str(t) for t in body.get("protected_terms") or [] if str(t).strip()]
    run_id = str(body.get("run_id") or uuid.uuid4().hex[:8])

    started = time.perf_counter()
    new_text, stats = leveler.adjust(text, reading_level, protected, run_id=run_id)
    logger.info(
        "adjust run_id=%s ms=%s status=%s",
        run_id, int((time.perf_counter() - started) * 1000), stats.get("status") or stats.get("error"),
    )
    return jsonify({"text": new_text, "stats": stats, "run_id": run_id})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
