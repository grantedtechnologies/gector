"""LLM joiner for sentence pairs the join.py rules can't handle.

Joins that need a meaning-based connector (because, when, although...) or a
rebuild (appositives: "Maya, who is my sister, loves art.") go to the RunPod
Qwen worker with strict constraints: only those two sentences, no new facts,
exactly one connector. Every answer is checked here before join.py's usual
parse / length / flow checks run on it.
"""

import concurrent.futures
import logging
import re
from collections import Counter

from granted_shared import runpod_llm

logger = logging.getLogger(__name__)

CONNECTORS = {
    "because", "when", "although", "though", "while", "after", "before",
    "since", "until", "who", "which", "where",
}
# Words the model may add besides the connector (relative-clause glue).
ALLOWED_NEW = {"who", "which", "that", "where"}
# Words the model may drop: the repeated subject or an article.
DROPPABLE = {"he", "she", "it", "they", "we", "i", "you", "the", "a", "an", "this", "there", "then", "also"}
MAX_DROPPED = 2
MAX_PAIRS = 4
TIMEOUT_S = 15        # per Qwen call (join, then judge)
TOTAL_TIMEOUT_S = 30  # whole LLM step; the request never waits longer than this

SYSTEM = (
    "You join two neighbouring sentences from a children's reading passage into ONE sentence. "
    "You never add facts, details, adjectives or opinions. Answer with JSON only."
)

PROMPT = """Sentence A: {a}
Sentence B: {b}

Join these into ONE sentence ONLY if the relationship between them is already stated or
completely obvious from the two sentences, using exactly ONE of these connectors:
because, when, although, while, after, before, since, until, who, which, where.
Rules:
- Use only the words of A and B plus that one connector (and "that" if needed).
- You may drop one repeated subject or pronoun. Do not drop anything else.
- Do not add any new words, facts, or details. Keep the same tense.
- Never invent a reason (because/since) or a timing (when/while/after) that the text does not
  already make clear. "It ate the beans. Maya was sad." must NOT become "It ate the beans
  because Maya was sad." If you would be guessing, do not join.
If they are not closely related, or would need more than one connector, do not join them.

Return {{"join": true, "connector": "<connector>", "sentence": "<joined sentence>"}}
or {{"join": false}}"""

JUDGE_SYSTEM = "You check edits to a children's reading passage. Be strict. Answer with JSON only."

JUDGE_PROMPT = """Original: {a} {b}
Edited: {joined}

Does the edited sentence say anything the original does not? This includes a cause, reason,
timing, or contrast the original never stated (for example, claiming one thing happened
because of or at the same time as the other, when the original only listed them).

Return {{"faithful": true}} if the edited sentence means exactly the same as the original,
or {{"faithful": false, "problem": "<short reason>"}}"""

_WORD = re.compile(r"[a-z]+(?:['’][a-z]+)?")


def _words(text):
    return Counter(_WORD.findall(text.lower()))


def check_llm_join(a, b, joined, connector):
    """(True, None) if the answer only re-arranges A + B around one connector."""
    connector = (connector or "").lower().strip()
    if connector not in CONNECTORS:
        return False, f"connector {connector!r} not allowed"
    before = _words(a) + _words(b)
    after = _words(joined)
    added = after - before
    dropped = before - after
    if added.get(connector, 0) != 1:
        return False, "connector not added exactly once"
    extra = [w for w in added if w != connector and w not in ALLOWED_NEW]
    if extra:
        return False, f"new words: {extra}"
    if sum(added[w] for w in CONNECTORS if w in added) > 1:
        return False, "more than one connector"
    # A dropped word is fine if it's a pronoun/article or a repeat that still
    # appears once ("Maya is my sister. Maya loves art." -> "Maya, who ...").
    lost = [w for w in dropped if w not in DROPPABLE and after.get(w, 0) == 0]
    if sum(dropped.values()) > MAX_DROPPED or lost:
        return False, f"dropped words: {dict(dropped)}"
    return True, None


def _ask(a, b):
    data = runpod_llm.generate_json(PROMPT.format(a=a, b=b), system=SYSTEM, timeout=TIMEOUT_S)
    if not data.get("join"):
        return None, "model declined"
    joined = (data.get("sentence") or "").strip()
    ok, reason = check_llm_join(a, b, joined, data.get("connector"))
    if not ok:
        return None, reason
    # Word checks can't see an invented cause/timing, so a second call judges meaning.
    verdict = runpod_llm.generate_json(
        JUDGE_PROMPT.format(a=a, b=b, joined=joined), system=JUDGE_SYSTEM, timeout=TIMEOUT_S
    )
    if verdict.get("faithful") is not True:
        return None, f"judge: {verdict.get('problem') or 'not faithful'}"
    return joined, None


def llm_joiner(pairs):
    """Ask about up to MAX_PAIRS non-overlapping pairs at once. Never raises.

    Returns {(a, b): joined_sentence_or_None}.
    """
    if not runpod_llm.is_configured() or not pairs:
        return {}
    chosen, used = [], set()
    for a, b in pairs:
        if a in used or b in used:
            continue
        chosen.append((a, b))
        used.update((a, b))
        if len(chosen) >= MAX_PAIRS:
            break

    answers = {}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(chosen))
    futures = {pool.submit(_ask, a, b): (a, b) for a, b in chosen}
    done, _late = concurrent.futures.wait(futures, timeout=TOTAL_TIMEOUT_S)
    # Late pairs are simply not joined; their threads finish on their own.
    pool.shutdown(wait=False)
    for future, pair in futures.items():
        if future not in done:
            joined, reason = None, "timed out"
        else:
            try:
                joined, reason = future.result()
            except Exception as exc:
                joined, reason = None, f"llm error: {exc}"
        answers[pair] = joined
        logger.info("join_llm %s -> %s (%s)", pair, joined, reason or "ok")
    return answers
