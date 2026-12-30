"""Cosmos DB word documents for the synonym table: one document per word.

Read side only (fetch_words, documents_to_store). GrantedReading's offline
builder (rebuild_table/cosmos_store.py) writes these documents; if the shape
below changes, change both.

Document shape (container partition key: /word, id == word):
  {
    "id": "endure", "word": "endure",
    "WordGrade": 7,
    "EmbeddingModel": "distilbert-base-uncased",
    "WordMean": [768 floats] | null,
    "Senses": [ {...same fields as synonyms.json, but "Vector": [768 floats] | null
                 instead of the global "VectorRow" index...} ]
  }

Env: cosmos_uri, cosmos_database_name, cosmos_container_name
(hyphenated and UPPER_CASE spellings also work). Auth is Entra service
principal via DefaultAzureCredential (AZURE_TENANT_ID, AZURE_CLIENT_ID,
AZURE_CLIENT_SECRET). Callers load their .env first.
"""

import os

import numpy as np

from wordtable.vectors import VECTOR_DIM

_container = None
_credential = None
# Same account the rest of the stack uses. cosmos_uri can override it.
DEFAULT_COSMOS_URI = "https://wordobjects.documents.azure.com:443/"


def get_credential():
    """Entra credential for the GrantedReading-Railway app registration."""
    global _credential
    if _credential is None:
        from azure.identity import DefaultAzureCredential

        _credential = DefaultAzureCredential()
    return _credential


def get_client(**kwargs):
    """Cosmos client authenticated with the service principal, not the master key."""
    from azure.cosmos import CosmosClient

    uri = _env("cosmos_uri") or DEFAULT_COSMOS_URI
    return CosmosClient(uri, credential=get_credential(), **kwargs)


def _env(name):
    # .env underscore names first, then the old hyphen names and UPPER_CASE.
    return (
        os.getenv(name) or os.getenv(name.replace("_", "-")) or os.getenv(name.upper()) or ""
    ).strip()


def get_container():
    """Connect once and reuse the container client."""
    global _container
    if _container is None:
        database, container = _env("cosmos_database_name"), _env("cosmos_container_name")
        if not (database and container):
            raise RuntimeError(
                "cosmos_database_name and cosmos_container_name must be set "
                "in the environment"
            )
        client = get_client()
        _container = client.get_database_client(database).get_container_client(container)
    return _container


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
