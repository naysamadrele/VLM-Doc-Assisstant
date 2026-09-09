"""RAG pipeline: embed the query, retrieve top-k chunks from the vector
store, assemble context, and call the VLM for a grounded answer."""

import os
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.models.vlm import get_vlm_client
from app.services.vector_store import VectorStore


class RAGPipeline:
    def __init__(self):
        self.embedder = SentenceTransformer(settings.embedding_model)
        self.vlm = get_vlm_client()
        self.store: VectorStore | None = None
        if os.path.exists(os.path.join(settings.index_dir, "index.faiss")):
            self.store = VectorStore.load(settings.index_dir)

    def is_ready(self) -> bool:
        return self.store is not None and self.store.index.ntotal > 0

    def embed_text(self, text: str) -> np.ndarray:
        return self.embedder.encode([text], convert_to_numpy=True)[0].astype("float32")

    def query(self, question: str, top_k: int | None = None) -> dict:
        if not self.is_ready():
            return {
                "answer": "No documents have been ingested yet. Run scripts/ingest.py first.",
                "sources": [],
            }

        k = top_k or settings.top_k
        query_vec = self.embed_text(question)
        results = self.store.search(query_vec, k)

        context_text = "\n---\n".join(
            f"[Source: {chunk.source}, page {chunk.page}]\n{chunk.text}"
            for chunk, _score in results
        )
        image_paths: List[str] = [
            chunk.image_path for chunk, _ in results if chunk.image_path
        ]

        answer = self.vlm.answer(question, context_text, image_paths)

        return {
            "answer": answer,
            "sources": [
                {
                    "source": chunk.source,
                    "page": chunk.page,
                    "score": round(score, 4),
                    "text_preview": chunk.text[:200],
                }
                for chunk, score in results
            ],
        }
