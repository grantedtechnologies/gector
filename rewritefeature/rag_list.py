"""List (and optionally download) every file in the RAG blob container.

Reads the container name from RAG_CONTAINER and the connection string from
AZURE_STORAGE_CONNECTION_STRING, both in the project's .env file.

Usage (from the project root or rewritefeature/):
  python rag_list.py                      # list files
  python rag_list.py --download rag_files # also copy them into rag_files/
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)

# Load .env from the project root so both scripts and the app see the same values.
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))


def get_container_client():
    """Build a client for the RAG container. Exits with a clear message if config is missing."""
    conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    container = os.environ.get("RAG_CONTAINER")

    if not conn_str:
        sys.exit("Missing AZURE_STORAGE_CONNECTION_STRING in .env")
    if not container:
        sys.exit(
            "Missing RAG_CONTAINER in .env. Add a line like:\n"
            "  RAG_CONTAINER=ragdata"
        )

    service = BlobServiceClient.from_connection_string(conn_str)
    return service.get_container_client(container)


def list_files(container_client):
    """Return (name, size_bytes, last_modified) for every blob in the container."""
    return [
        (blob.name, blob.size, blob.last_modified)
        for blob in container_client.list_blobs()
    ]


def download_all(container_client, target_dir):
    """Copy every blob into target_dir, keeping any folder layout in the names."""
    os.makedirs(target_dir, exist_ok=True)
    count = 0
    for blob in container_client.list_blobs():
        local_path = os.path.join(target_dir, blob.name)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        data = container_client.download_blob(blob.name).readall()
        with open(local_path, "wb") as handle:
            handle.write(data)
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="List files in the RAG blob container.")
    parser.add_argument(
        "--download",
        metavar="DIR",
        help="Also download every file into this folder",
    )
    args = parser.parse_args()

    container = get_container_client()
    try:
        files = list_files(container)
    except Exception as exc:  # show a short error, not the full traceback
        sys.exit(f"Could not list blobs: {type(exc).__name__}: {exc}")

    print(f"Container: {os.environ['RAG_CONTAINER']}")
    print(f"Files: {len(files)}")
    print()
    print(f"{'name':<60}{'bytes':>12}  last modified")
    for name, size, modified in files:
        print(f"{name:<60}{size:>12}  {modified:%Y-%m-%d %H:%M}")

    if args.download:
        count = download_all(container, args.download)
        print(f"\nDownloaded {count} file(s) to {args.download}")


if __name__ == "__main__":
    main()
