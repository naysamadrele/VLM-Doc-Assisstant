from fastapi import APIRouter
from pydantic import BaseModel

from app.services.rag import RAGPipeline

router = APIRouter()

# Loaded once at import time; FAISS index + embedder are held in memory.
pipeline = RAGPipeline()


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list


@router.get("/health")
def health():
    return {"status": "ok", "index_ready": pipeline.is_ready()}


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    result = pipeline.query(request.question, request.top_k)
    return QueryResponse(**result)
