"""CLI: build (or rebuild) the FAISS index from documents in a folder.

Usage:
    python scripts/ingest.py --data_dir data/raw
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sentence_transformers import SentenceTransformer  # noqa: E402

from app.config import settings  # noqa: E402
from app.services.ingestion import process_folder  # noqa: E402
from app.services.vector_store import VectorStore  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=settings.data_dir)
    parser.add_argument("--index_dir", default=settings.index_dir)
    args = parser.parse_args()

    image_out_dir = os.path.join(args.index_dir, "images")
    print(f"[ingest] scanning {args.data_dir} ...")
    chunks = process_folder(args.data_dir, image_out_dir)
    print(f"[ingest] extracted {len(chunks)} chunks")

    if not chunks:
        print("[ingest] no chunks found. Add PDFs/images to data_dir and re-run.")
        return

    print(f"[ingest] loading embedding model {settings.embedding_model} ...")
    embedder = SentenceTransformer(settings.embedding_model)
    embeddings = embedder.encode(
        [c.text for c in chunks], convert_to_numpy=True, show_progress_bar=True
    ).astype("float32")

    store = VectorStore(dim=embeddings.shape[1])
    store.add(embeddings, chunks)
    store.save(args.index_dir)
    print(f"[ingest] saved index with {len(chunks)} vectors to {args.index_dir}")


if __name__ == "__main__":
    main()
