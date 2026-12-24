"""Queue of words the swapper met that are not in the main Cosmos words container.

The scheduled rebuild reads this queue, builds the missing words, then calls
finalize_new_word() once each word is complete in the main container.

RULES:
1. Cosmos newWords is the source of truth. Redis is only a fast cache /
   counter. If they disagree, Cosmos wins.
2. The request path NEVER deletes anything. Only the rebuild job
   deletes, and only after the full word is confirmed in the main
   container.
3. Queue failures must never fail or slow a teacher's request.

Env (exact names; values are never logged):
  cosmos_container2
  REDIS_URL, or REDIS_HOST / REDIS_PORT / REDIS_USERNAME / REDIS_PASSWORD
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone

from azure.cosmos.exceptions import CosmosResourceExistsError, CosmosResourceNotFoundError

from wordtable import cosmos_words

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 2
MAX_EXAMPLES = 3
MAX_EXAMPLE_CHARS = 200
REDIS_KEY = "new_words:pending"

# Tests inject fakes here. Runtime leaves these as None and connects lazily.
_main_container = None
_new_container = None
_redis = None


def configure(main_container=None, new_container=None, redis_client=None):
    """Point the queue at test fakes, or reset with all-None."""
    global _main_container, _new_container, _redis
    _main_container = main_container
    _new_container = new_container
    _redis = redis_client


def _now():
    return datetime.now(timezone.utc).isoformat()


def _clip_example(sentence):
    text = " ".join(str(sentence or "").split())
    return text[:MAX_EXAMPLE_CHARS]


def get_main_container():
    """Main words container (partition key /word)."""
    if _main_container is not None:
        return _main_container
    return cosmos_words.get_container()


def get_new_container():
    """newWords container. Live partition key is /content; we store the lemma there."""
    global _new_container
    if _new_container is not None:
        return _new_container
    from azure.cosmos import CosmosClient

    uri = cosmos_words._env("cosmos_uri")
    key = cosmos_words._env("cosmos_key")
    database = cosmos_words._env("cosmos_database_name")
    container = (os.getenv("cosmos_container2") or "").strip()
    if not (uri and key and database and container):
        raise RuntimeError("cosmos newWords settings are incomplete")
    client = CosmosClient(
        uri,
        credential=key,
        connection_timeout=TIMEOUT_SECONDS,
        timeout=TIMEOUT_SECONDS,
    )
    _new_container = client.get_database_client(database).get_container_client(container)
    return _new_container


def get_redis():
    """Redis client. Prefer REDIS_URL; otherwise host/port/user/password."""
    global _redis
    if _redis is not None:
        return _redis
    import redis

    url = (os.getenv("REDIS_URL") or "").strip()
    common = {
        "socket_timeout": TIMEOUT_SECONDS,
        "socket_connect_timeout": TIMEOUT_SECONDS,
        "decode_responses": True,
    }
    if url:
        # rediss:// means TLS. redis-py also turns TLS on from that scheme.
        _redis = redis.from_url(url, **common)
        return _redis

    host = (os.getenv("REDIS_HOST") or "").strip()
    if not host:
        raise RuntimeError("REDIS_URL or REDIS_HOST must be set")
    port = int((os.getenv("REDIS_PORT") or "6379").strip() or "6379")
    username = (os.getenv("REDIS_USERNAME") or "").strip() or None
    password = (os.getenv("REDIS_PASSWORD") or "").strip() or None
    # Azure Cache for Redis and similar hosts expect TLS on 6380.
    use_tls = port == 6380
    _redis = redis.Redis(
        host=host,
        port=port,
        username=username,
        password=password,
        ssl=use_tls,
        **common,
    )
    return _redis


def _in_main_container(lemma):
    try:
        get_main_container().read_item(item=lemma, partition_key=lemma)
        return True
    except CosmosResourceNotFoundError:
        return False


def _read_new_word(lemma):
    # Partition key /content holds the lemma.
    try:
        return get_new_container().read_item(item=lemma, partition_key=lemma)
    except CosmosResourceNotFoundError:
        return None


def _create_new_word(miss):
    lemma = miss["lemma"]
    sentence = _clip_example(miss.get("sentence"))
    now = _now()
    doc = {
        "id": lemma,
        "lemma": lemma,
        "content": lemma,  # Cosmos partition key /content
        "pos": [miss["pos"]] if miss.get("pos") else [],
        "count": 1,
        "status": "pending",
        "first_seen": now,
        "last_seen": now,
        "examples": [sentence] if sentence else [],
        "reasons": [miss["reason"]] if miss.get("reason") else [],
    }
    get_new_container().create_item(doc)


def _patch_new_word(lemma, miss, existing):
    """Atomic count bump so two requests cannot overwrite each other."""
    ops = [
        {"op": "incr", "path": "/count", "value": 1},
        {"op": "set", "path": "/last_seen", "value": _now()},
    ]
    examples = list(existing.get("examples") or [])
    sentence = _clip_example(miss.get("sentence"))
    # Privacy: keep at most 3 examples, 200 characters each.
    if sentence and len(examples) < MAX_EXAMPLES and sentence not in examples:
        ops.append({"op": "add", "path": "/examples/-", "value": sentence})
    pos = miss.get("pos")
    if pos and pos not in (existing.get("pos") or []):
        ops.append({"op": "add", "path": "/pos/-", "value": pos})
    reason = miss.get("reason")
    if reason and reason not in (existing.get("reasons") or []):
        ops.append({"op": "add", "path": "/reasons/-", "value": reason})
    get_new_container().patch_item(
        item=lemma, partition_key=lemma, patch_operations=ops
    )


def _write_cosmos(miss):
    """Create or patch one newWords doc. Raises on Cosmos failure."""
    lemma = miss["lemma"]
    existing = _read_new_word(lemma)
    if existing is None:
        try:
            _create_new_word(miss)
            return
        except CosmosResourceExistsError:
            existing = _read_new_word(lemma) or {"examples": [], "pos": [], "reasons": []}
    _patch_new_word(lemma, miss, existing)


def _unique_misses(misses):
    """One entry per lemma. Later repeats in the same passage do not bump twice."""
    unique = []
    seen = set()
    for miss in misses or []:
        lemma = str(miss.get("lemma") or "").lower().strip()
        if not lemma or lemma in seen:
            continue
        seen.add(lemma)
        unique.append(
            {
                "lemma": lemma,
                "pos": miss.get("pos"),
                "sentence": miss.get("sentence"),
                "reason": miss.get("reason") or "not_in_table",
            }
        )
    return unique


def record_misses(misses):
    """Record every miss from one passage. Never raises.

    Cosmos first, Redis second. If Cosmos fails, Redis is left alone.
    """
    try:
        for miss in _unique_misses(misses):
            lemma = miss["lemma"]
            try:
                # Built since we last looked: do not queue it again.
                if _in_main_container(lemma):
                    continue
                _write_cosmos(miss)
            except Exception:
                logger.error("new_words_queue: Cosmos write failed for %s", lemma)
                continue
            try:
                get_redis().zincrby(REDIS_KEY, 1, lemma)
            except Exception:
                logger.warning("new_words_queue: Redis increment failed for %s", lemma)
    except Exception:
        logger.exception("new_words_queue: record_misses failed")


def record_misses_in_background(misses):
    """Run record_misses after the passage result is ready, off the request path."""
    if not misses:
        return
    thread = threading.Thread(
        target=record_misses, args=(list(misses),), daemon=True
    )
    thread.start()
    return thread


def reconcile_redis_from_cosmos():
    """Rebuild the Redis pending set from Cosmos. Cosmos wins every disagreement."""
    docs = list(
        get_new_container().query_items(
            query="SELECT * FROM c WHERE c.status = @status",
            parameters=[{"name": "@status", "value": "pending"}],
            enable_cross_partition_query=True,
        )
    )
    pending = {}
    for doc in docs:
        lemma = (doc.get("lemma") or doc.get("id") or "").lower().strip()
        if lemma:
            pending[lemma] = int(doc.get("count") or 0)

    client = get_redis()
    current = set(client.zrange(REDIS_KEY, 0, -1) or [])
    for lemma, count in pending.items():
        client.zadd(REDIS_KEY, {lemma: count})
    for lemma in current:
        if lemma not in pending:
            client.zrem(REDIS_KEY, lemma)
    return pending


def _word_is_complete(doc):
    """Complete = at least one sense, and every non-blocked sense has a vector."""
    senses = doc.get("Senses") or []
    if not senses:
        return False
    for sense in senses:
        if sense.get("Blocked"):
            continue
        if sense.get("Vector") is None:
            return False
    return True


def finalize_new_word(lemma) -> bool:
    """Rebuild job only: drop a queue entry after the main word is complete.

    Never call this from a request. Safe to run twice.
    """
    lemma = str(lemma or "").lower().strip()
    if not lemma:
        return False
    try:
        doc = get_main_container().read_item(item=lemma, partition_key=lemma)
    except CosmosResourceNotFoundError:
        return False
    except Exception:
        logger.error("new_words_queue: could not read main word %s", lemma)
        return False

    if not _word_is_complete(doc):
        return False

    # Delete Cosmos first, then Redis. A leftover Redis member is fixed by reconcile.
    try:
        get_new_container().delete_item(item=lemma, partition_key=lemma)  # /content == lemma
    except CosmosResourceNotFoundError:
        pass
    except Exception:
        logger.error("new_words_queue: could not delete newWords doc %s", lemma)
        return False

    try:
        get_redis().zrem(REDIS_KEY, lemma)
    except Exception:
        logger.warning("new_words_queue: Redis ZREM failed for %s", lemma)
    return True
