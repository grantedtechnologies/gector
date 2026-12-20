"""Rewrite microservice: one API call runs the whole adjustment pipeline.

POST /adjust   {"text": draft, "reading_level": "5", "protected_terms": [...], "run_id": "..."}
    -> {"text": adjusted passage, "stats": {...}, "run_id": "..."}
    Pipeline (leveler.adjust): Cosmos word vectors -> split -> swap -> GECToR grammar repair.
POST /warmup   load models + wake the RunPod Qwen worker (fire-and-forget, 202).
GET  /health   liveness + whether the models are loaded.

GECToR itself (endpoint.py) runs next to this app as a Python 3.7 helper on
localhost; see the Dockerfile. If ADJUST_API_KEY is set, callers must send
"Authorization: Bearer <key>".
"""

import hmac
import logging
import os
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

API_KEY = (os.getenv("ADJUST_API_KEY") or "").strip()
# endpoint.py (GECToR) inside the same container; never exposed publicly.
INTERNAL_GECTOR_URL = "http://127.0.0.1:8001/fix_grammar"

app = Flask(__name__)

# Start loading spaCy/DistilBERT now so the first /adjust doesn't pay for it.
leveler.preload_async()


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
