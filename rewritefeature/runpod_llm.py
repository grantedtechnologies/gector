"""RunPod Serverless vLLM client for Qwen3-8B.

Used by the LLM sentence joins (join_llm.py). When current_env is
"development", is_configured() is False and the joins are skipped.

Reads from .env:
  runpods_llm_api_key   (or RUNPOD_LLM_API_KEY)
  runpods_llm_endpoint  (or RUNPOD_LLM_ENDPOINT) — e.g. https://api.runpod.ai/v2/<id>/runsync
  RUNPOD_LLM_CONCURRENCY — max in-flight requests (default 32)
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter

load_dotenv()

logger = logging.getLogger(__name__)

API_KEY = (
    os.getenv("runpods_llm_api_key")
    or os.getenv("runpods-llm-api-key")
    or os.getenv("RUNPOD_LLM_API_KEY")
    or os.getenv("runpod-api-key")
    or ""
).strip()

_RAW_ENDPOINT = (
    os.getenv("runpods_llm_endpoint")
    or os.getenv("runpods-llm-endpoint")
    or os.getenv("RUNPOD_LLM_ENDPOINT")
    or ""
).strip().rstrip("/")

# Accept either a full URL (.../v2/<id>/runsync or .../v2/<id>) or a bare id.
if _RAW_ENDPOINT.startswith("http"):
    if _RAW_ENDPOINT.endswith(("/runsync", "/run")):
        BASE_URL = _RAW_ENDPOINT.rsplit("/", 1)[0]
    else:
        BASE_URL = _RAW_ENDPOINT
elif _RAW_ENDPOINT:
    BASE_URL = f"https://api.runpod.ai/v2/{_RAW_ENDPOINT}"
else:
    BASE_URL = ""

DEFAULT_CONCURRENCY = max(1, int(os.getenv("RUNPOD_LLM_CONCURRENCY", "32")))
HTTP_TIMEOUT_S = 120
TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"})
TRANSIENT_HTTP = frozenset({408, 425, 429, 500, 502, 503, 504})

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

# Shared session with a big connection pool so 32+ threads reuse TLS sockets.
_session = requests.Session()
_adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64)
_session.mount("https://", _adapter)
_session.mount("http://", _adapter)

_warmup_started = False
_warmup_lock = threading.Lock()


def is_configured() -> bool:
    env = (os.getenv("current_env") or os.getenv("CURRENT_ENV") or "").strip().lower()
    if env == "development":
        return False
    return bool(API_KEY and BASE_URL)


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


def _request_with_retry(method: str, url: str, *, timeout: float = HTTP_TIMEOUT_S, **kwargs):
    last_resp = None
    for attempt in range(5):
        resp = _session.request(method, url, timeout=timeout, **kwargs)
        last_resp = resp
        if resp.status_code not in TRANSIENT_HTTP:
            return resp
        if attempt + 1 >= 5:
            break
        time.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.3))
    assert last_resp is not None
    return last_resp


def _extract_text(output) -> str:
    """Pull the assistant text out of RunPod vLLM's output payload."""
    if isinstance(output, list) and output:
        return _extract_text(output[0])
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        choices = output.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"]
                tokens = first.get("tokens")
                if isinstance(tokens, list) and tokens:
                    return "".join(str(t) for t in tokens)
                if isinstance(first.get("text"), str):
                    return first["text"]
        if isinstance(output.get("text"), str):
            return output["text"]
    raise ValueError(f"Unexpected RunPod LLM output shape: {str(output)[:300]}")


def _parse_json_object(raw_text: str) -> dict:
    """Strip any <think> tags or markdown fences and parse the JSON object."""
    text = _THINK_RE.sub("", raw_text or "").strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: grab the outermost {...} slice if the model added prose.
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError(f"RunPod LLM returned non-object JSON: {type(data)}")
    return data


def _poll_job(job_id: str, deadline: float) -> dict:
    poll_sleep = 0.25
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError(f"RunPod LLM job {job_id} timed out")
        time.sleep(min(poll_sleep, max(0.0, remaining)))
        poll_sleep = min(poll_sleep * 1.4, 1.5)
        resp = _request_with_retry(
            "GET",
            f"{BASE_URL}/status/{job_id}",
            headers=_headers(),
            timeout=min(30.0, max(5.0, remaining)),
        )
        data = resp.json()
        if data.get("status") in TERMINAL_STATUSES:
            return data


def generate_json(prompt: str, system: str | None = None, timeout: int = 180) -> dict:
    """Send one chat-completion job to RunPod vLLM and return a JSON dict."""
    if not is_configured():
        raise RuntimeError("runpods_llm_api_key or runpods_llm_endpoint is missing from .env")

    # /no_think disables Qwen3's <think> chain-of-thought so latency stays low
    # and the token budget goes straight to the JSON sentences.
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": f"{prompt}\n/no_think"})

    body = {
        "input": {
            "messages": messages,
            "sampling_params": {
                "temperature": 0.4,
                "max_tokens": 512,
            },
        }
    }

    started = time.perf_counter()
    deadline = started + timeout
    resp = _request_with_retry(
        "POST",
        f"{BASE_URL}/runsync",
        headers=_headers(),
        json=body,
        timeout=min(HTTP_TIMEOUT_S, timeout),
    )
    if resp.status_code >= 400:
        _log_job(started, status=f"HTTP {resp.status_code}", prompt=prompt)
        raise RuntimeError(f"RunPod LLM HTTP {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    status = data.get("status")
    polled = False
    if status not in TERMINAL_STATUSES:
        job_id = data.get("id")
        if not job_id:
            raise RuntimeError(f"RunPod LLM returned non-terminal status without id: {data}")
        polled = True
        data = _poll_job(job_id, deadline)
        status = data.get("status")

    if status != "COMPLETED":
        _log_job(started, data=data, status=status, polled=polled, prompt=prompt)
        raise RuntimeError(f"RunPod LLM status={status}: {str(data.get('error') or data)[:300]}")

    text = _extract_text(data.get("output"))
    _log_job(started, data=data, status=status, polled=polled, prompt=prompt, output=text)
    return _parse_json_object(text)


def _log_job(started, *, status, prompt, data=None, polled=False, output=None):
    """One JSON line per Qwen job. delay_ms = RunPod queue + cold start, exec_ms = GPU time."""
    data = data or {}
    logger.info(
        json.dumps(
            {
                "stage": "runpod_llm.job",
                "job_id": data.get("id"),
                "status": status,
                "total_ms": int((time.perf_counter() - started) * 1000),
                "delay_ms": data.get("delayTime"),
                "exec_ms": data.get("executionTime"),
                "polled": polled,
                "prompt_head": prompt[:160],
                "output": _THINK_RE.sub("", output or "").strip() or None,
            },
            default=str,
        )
    )


def warm_up() -> None:
    """Submit one tiny throwaway job so RunPod wakes a Qwen worker early.

    Fire-and-forget: never raises into the caller.
    """
    if not is_configured():
        return
    try:
        body = {
            "input": {
                "messages": [{"role": "user", "content": "ok /no_think"}],
                "sampling_params": {"max_tokens": 1, "temperature": 0.0},
            }
        }
        resp = _session.post(
            f"{BASE_URL}/run",
            headers=_headers(),
            json=body,
            timeout=15,
        )
        if resp.status_code < 400:
            job_id = (resp.json() or {}).get("id")
            print(f"[runpod_llm] warm-up sent job_id={job_id}")
        else:
            print(f"[runpod_llm] warm-up HTTP {resp.status_code}")
    except Exception as exc:
        print(f"[runpod_llm] warm-up failed (non-fatal): {exc}")


def warm_up_async() -> None:
    """Start warm_up() once per process in a background daemon thread."""
    global _warmup_started
    if not is_configured():
        return
    with _warmup_lock:
        if _warmup_started:
            return
        _warmup_started = True
    threading.Thread(target=warm_up, daemon=True).start()
