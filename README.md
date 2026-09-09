# VLM Document & Image Search Assistant

A multimodal RAG system: ingest PDFs/images, embed text + images, retrieve
relevant context for a user query, and generate grounded answers using a
Vision-Language Model (Claude 3.5 Sonnet vision by default, or a local
Qwen2-VL model). Ships with infra-as-code (Terraform), containerization
(Docker), CI/CD (GitHub Actions), and basic observability (Prometheus).

## Architecture

```
User Query ──▶ FastAPI /query ──▶ Embed query (text/image)
                                        │
                                        ▼
                                FAISS vector search (top-k)
                                        │
                                        ▼
                         Retrieved text chunks + images
                                        │
                                        ▼
                        VLM (Claude Vision / local Qwen2-VL)
                                        │
                                        ▼
                              Grounded natural-language answer
```

## Local setup (VS Code)

1. **Clone / open the folder in VS Code.**
2. **Create a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # on Windows: .venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment:**
   ```bash
   cp .env.example .env
   # edit .env and add your ANTHROPIC_API_KEY (or set VLM_PROVIDER=local_hf)
   ```
5. **Add documents to ingest:** drop PDFs/images into `data/raw/`.
6. **Build the index:**
   ```bash
   python scripts/ingest.py --data_dir data/raw
   ```
7. **Run the API:**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
8. **Query it:**
   ```bash
   curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the total in the invoice?"}'
   ```
9. **Run tests:**
   ```bash
   pytest
   ```

## Running with Docker

```bash
docker compose -f infra/docker/docker-compose.yml up --build
```
This brings up the API, Prometheus, and Grafana.

## Infra (Terraform)

`infra/terraform/` provisions the AWS resources this service would run on
in production: an S3 bucket for artifacts, an ECR repo, and an ECS Fargate
service. This is separate from local dev — apply it only if you actually
want cloud resources (it will incur cost).

```bash
cd infra/terraform
terraform init
terraform plan -var="project_name=vlm-doc-assistant"
terraform apply
```

## Evaluation

```bash
python scripts/evaluate.py --qa_file data/eval_qa.json
```
Reports retrieval hit-rate and answer keyword-overlap score, so you can
report before/after numbers on your resume.

## Resume bullet

> Built a multimodal RAG assistant (CLIP embeddings + Claude Vision) for
> document/image QA; provisioned infra with Terraform, containerized with
> Docker, and automated build/test/deploy with GitHub Actions to AWS ECS.
