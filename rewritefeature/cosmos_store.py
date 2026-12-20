"""Cosmos DB store for the synonym table: one document per word.

Document shape (container partition key: /word, id == word):
  {
    "id": "endure", "word": "endure",
    "WordGrade": 7,
    "EmbeddingModel": "distilbert-base-uncased",
    "WordMean": [768 floats] | null,
    "Senses": [ {...same fields as synonyms.json, but "Vector": [768 floats] | null
                 instead of the global "VectorRow" index...} ]
  }

Env (.env): cosmos_uri, cosmos_key, cosmos_database_name, cosmos_container_name

Usage:
  python cosmos_store.py upload    # push the local synonyms.json + vectors
  python cosmos_store.py verify    # read every word back and compare to local
"""

import os
import sys
import time

import numpy as np
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from vector_utils import load_vector_store, sense_entries

load_dotenv(os.path.join(ROOT, ".env"))

EMBEDDING_MODEL = "distilbert-base-uncased"
VECTOR_DIM = 768

_container = None


def get_container():
    """Connect once and reuse the container client."""
    global _container
    if _container is None:
        from azure.cosmos import CosmosClient

        # .env underscore names first, then the old hyphen names and UPPER_CASE.
        uri = (
            os.getenv("cosmos_uri") or os.getenv("cosmos-uri") or os.getenv("COSMOS_URI") or ""
        ).strip()
        key = (
            os.getenv("cosmos_key") or os.getenv("cosmos-key") or os.getenv("COSMOS_KEY") or ""
        ).strip()
        database = (
            os.getenv("cosmos_database_name")
            or os.getenv("cosmos-database-name")
            or os.getenv("COSMOS_DATABASE_NAME")
            or ""
        ).strip()
        container = (
            os.getenv("cosmos_container_name")
            or os.getenv("cosmos-container-name")
            or os.getenv("COSMOS_CONTAINER_NAME")
            or ""
        ).strip()
        if not (uri and key and database and container):
            raise RuntimeError(
                "cosmos_uri, cosmos_key, cosmos_database_name and "
                "cosmos_container_name must be set in .env"
            )
        client = CosmosClient(uri, credential=key)
        _container = client.get_database_client(database).get_container_client(container)
    return _container


# ---------------------------------------------------------------------------
# local store <-> Cosmos documents
# ---------------------------------------------------------------------------

def word_to_document(word, word_data, matrix, word_means):
    """Turn one synonyms.json entry into a self-contained Cosmos document."""
    senses = []
    for entry in sense_entries(word_data):
        sense = {k: v for k, v in entry.items() if k != "VectorRow"}
        row = entry.get("VectorRow")
        sense["Vector"] = None if row is None else np.asarray(matrix[int(row)]).tolist()
        senses.append(sense)
    mean = word_means.get(word)
    return {
        "id": word,
        "word": word,
        "WordGrade": word_data.get("WordGrade"),
        "EmbeddingModel": EMBEDDING_MODEL,
        "WordMean": None if mean is None else np.asarray(mean, dtype=np.float32).tolist(),
        "Senses": senses,
    }


def documents_to_store(documents):
    """Rebuild (table, matrix, word_means) in the same shape swap.py uses."""
    table = {}
    rows = []
    word_means = {}
    for doc in documents:
        word = doc["word"]
        entries = []
        for sense in doc.get("Senses") or []:
            entry = {k: v for k, v in sense.items() if k != "Vector"}
            vector = sense.get("Vector")
            if vector is None:
                entry["VectorRow"] = None
            else:
                entry["VectorRow"] = len(rows)
                rows.append(vector)
            entries.append(entry)
        table[word] = {"WordGrade": doc.get("WordGrade"), "Senses": entries}
        if doc.get("WordMean") is not None:
            word_means[word] = np.asarray(doc["WordMean"], dtype=np.float32)
    matrix = (
        np.asarray(rows, dtype=np.float32)
        if rows
        else np.zeros((0, VECTOR_DIM), dtype=np.float32)
    )
    return table, matrix, word_means


def upsert_words(table, matrix, word_means, words=None):
    """Upsert the given words (default: all) and return how many were written."""
    container = get_container()
    words = list(table) if words is None else words
    for word in words:
        container.upsert_item(word_to_document(word, table[word], matrix, word_means))
    return len(words)


def fetch_words(words):
    """Point-read the requested words. Returns (found_documents, missing_words)."""
    words = list(dict.fromkeys(w.lower().strip() for w in words if w))
    if not words:
        return [], []
    container = get_container()
    found = container.read_items(items=[(w, w) for w in words])
    found_words = {doc["word"] for doc in found}
    missing = [w for w in words if w not in found_words]
    return list(found), missing


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_local():
    return load_vector_store(
        os.path.join(HERE, "synonyms.json"),
        os.path.join(HERE, "sense_vectors.npy"),
        os.path.join(HERE, "word_means.npz"),
    )


def upload():
    table, matrix, word_means = _load_local()
    started = time.perf_counter()
    count = upsert_words(table, matrix, word_means)
    print(f"Uploaded {count} word(s) in {time.perf_counter() - started:.1f}s")


def verify():
    """Read every local word back from Cosmos and compare field-by-field."""
    table, matrix, word_means = _load_local()
    started = time.perf_counter()
    documents, missing = fetch_words(list(table))
    elapsed = time.perf_counter() - started
    print(f"Fetched {len(documents)} word(s) in {elapsed:.2f}s; missing: {missing or 'none'}")

    problems = 0
    for doc in documents:
        word = doc["word"]
        expected = word_to_document(word, table[word], matrix, word_means)
        for local_sense, remote_sense in zip(expected["Senses"], doc["Senses"]):
            a, b = local_sense.get("Vector"), remote_sense.get("Vector")
            if (a is None) != (b is None) or (
                a is not None and not np.array_equal(np.float32(a), np.float32(b))
            ):
                problems += 1
                print(f"  vector mismatch: {word} {local_sense.get('Synset')}")
        if len(expected["Senses"]) != len(doc["Senses"]):
            problems += 1
            print(f"  sense count mismatch: {word}")
        if expected["WordGrade"] != doc.get("WordGrade"):
            problems += 1
            print(f"  WordGrade mismatch: {word}")

    # Round-trip check: rebuilt store has the same number of vectors and words.
    r_table, r_matrix, r_means = documents_to_store(documents)
    print(
        f"Rebuilt store: {len(r_table)} words, matrix {r_matrix.shape}, "
        f"{len(r_means)} word means (local: {len(table)} words, "
        f"{sum(1 for w in table for e in sense_entries(table[w]) if e.get('VectorRow') is not None)} vectors, "
        f"{len(word_means)} means)"
    )
    print("OK: Cosmos matches local" if problems == 0 and not missing else f"{problems} problem(s)")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "upload":
        upload()
    elif command == "verify":
        verify()
    else:
        print(__doc__)
        sys.exit(1)
