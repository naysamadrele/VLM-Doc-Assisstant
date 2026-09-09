"""Thin FAISS wrapper: store embeddings + parallel metadata, persist to disk,
and support top-k similarity search. Swappable for Pinecone/Weaviate/pgvector
in production (see README) without changing the RAG pipeline's interface."""

import os
import pickle
from typing import List, Tuple

import faiss
import numpy as np

from app.services.ingestion import Chunk

INDEX_FILE = "index.faiss"
META_FILE = "meta.pkl"


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # cosine sim via normalized vectors
        self.metadata: List[Chunk] = []

    def add(self, embeddings: np.ndarray, chunks: List[Chunk]) -> None:
        assert embeddings.shape[0] == len(chunks)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.metadata.extend(chunks)

    def search(self, query_embedding: np.ndarray, k: int) -> List[Tuple[Chunk, float]]:
        query_embedding = query_embedding.reshape(1, -1).astype("float32")
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.metadata[idx], float(score)))
        return results

    def save(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(out_dir, INDEX_FILE))
        with open(os.path.join(out_dir, META_FILE), "wb") as f:
            pickle.dump(self.metadata, f)

    @classmethod
    def load(cls, in_dir: str) -> "VectorStore":
        index = faiss.read_index(os.path.join(in_dir, INDEX_FILE))
        with open(os.path.join(in_dir, META_FILE), "rb") as f:
            metadata = pickle.load(f)
        store = cls(dim=index.d)
        store.index = index
        store.metadata = metadata
        return store
