"""Tiny Ollama JSON helper for rewritefeature (local, no Foundry)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def ollama_url() -> str:
    return (os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")


def ollama_model() -> str:
    return (os.getenv("OLLAMA_MODEL") or "llama3.2").strip()


def generate_json(prompt: str, system: str | None = None, timeout: int = 180) -> dict:
    # Local chat call with format=json so the model returns a JSON object.
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": ollama_model(),
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.4},
        "messages": messages,
    }
    request = urllib.request.Request(
        f"{ollama_url()}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Ollama not reachable at {ollama_url()} ({exc}). "
            "Start Ollama or set OLLAMA_URL."
        ) from exc

    content = (payload.get("message") or {}).get("content") or ""
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError(f"Ollama returned non-object JSON: {type(data)}")
    return data


def ping() -> bool:
    # True if the local daemon answers.
    try:
        with urllib.request.urlopen(f"{ollama_url()}/api/tags", timeout=3) as response:
            response.read()
        return True
    except Exception:
        return False
