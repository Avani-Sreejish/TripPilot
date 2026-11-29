"""Ingest visa / travel-policy documents into ChromaDB.

Usage:
    python ingest.py data/visa_docs/            # ingest (idempotent upsert)
    python ingest.py data/visa_docs/ --reset    # wipe the collection first
    python ingest.py --query "Do Indians need a visa for Japan?" --country japan
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from app.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", default=str(settings.docs_dir))
    parser.add_argument("--reset", action="store_true", help="delete the existing vector store first")
    parser.add_argument("--query", help="run a test retrieval instead of ingesting")
    parser.add_argument("--country", default="")
    args = parser.parse_args()

    if args.reset and settings.chroma_dir.exists():
        shutil.rmtree(settings.chroma_dir)
        print(f"Deleted {settings.chroma_dir}")

    from app.rag.store import get_store

    store = get_store()
    if args.query:
        for i, p in enumerate(store.search(args.query, country=args.country or None), start=1):
            print(f"[{i}] {p.score:.3f}  {p.citation()}\n    {p.text[:200].replace(chr(10), ' ')}...\n")
        return

    directory = Path(args.directory)
    if not directory.is_dir():
        raise SystemExit(f"Not a directory: {directory}")
    n = store.ingest_directory(directory)
    print(f"Ingested {n} chunks from {directory} -> {settings.chroma_dir} (collection now has {store.count()})")


if __name__ == "__main__":
    main()
