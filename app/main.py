from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from app.api.routes import router

app = FastAPI(
    title="VLM Document & Image Search Assistant",
    description="Multimodal RAG over PDFs/images using a Vision-Language Model.",
    version="0.1.0",
)

app.include_router(router)

# Exposes /metrics for Prometheus scraping (see monitoring/prometheus.yml)
Instrumentator().instrument(app).expose(app)
