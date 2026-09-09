# VLM Document & Image Search Assistant

![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![Terraform](https://img.shields.io/badge/Terraform-AWS-844FBA)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A multimodal RAG system: ingest PDFs/images, embed text + images, retrieve
relevant context for a user query, and generate grounded answers using a
Vision-Language Model (Claude Vision by default, or a local Qwen2-VL model).
Includes infra-as-code (Terraform), containerization (Docker), CI/CD
(GitHub Actions), and basic observability (Prometheus).

## Why this project

Most RAG demos only handle text. This one treats documents as genuinely
multimodal — pulling embedded figures/tables out of PDFs alongside text, so
the VLM can answer questions that require actually *looking* at an image
(a chart, a scanned form, a screenshot), not just reading extracted text.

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

## Tech stack

| Layer | Tool |
|---|---|
| API | FastAPI, Uvicorn |
| Embeddings | Sentence-Transformers (CLIP) |
| Vector store | FAISS |
| VLM | Anthropic Claude Vision API / local Qwen2-VL (HuggingFace) |
| Document parsing | PyMuPDF |
| Containerization | Docker, Docker Compose |
| Infra-as-code | Terraform (AWS: S3, ECR, ECS Fargate, IAM, CloudWatch) |
| CI/CD | GitHub Actions |
| Observability | Prometheus, Grafana |

## Local setup

1. **Clone the repo:**
   ```bash
   git clone https://github.com/<your-username>/vlm-doc-assistant.git
   cd vlm-doc-assistant
   ```
2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   # source .venv/bin/activate  # macOS/Linux
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment:**
   ```bash
   copy .env.example .env      # Windows: copy | macOS/Linux: cp
   ```
   Add your `ANTHROPIC_API_KEY` in `.env`.
5. **Add documents to ingest:** drop PDFs/images into `data/raw/`.
6. **Build the index:**
   ```bash
   python scripts/ingest.py --data_dir data/raw
   ```
7. **Run the API:**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
8. **Try it:** open `http://localhost:8000/docs` for the interactive Swagger UI, or:
   ```bash
   curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d "{\"question\": \"What is the total in the invoice?\"}"
   ```
9. **Run tests:**
   ```bash
   pytest
   ```

## Running with Docker

```bash
docker compose -f infra/docker/docker-compose.yml up --build
```
Brings up the API, Prometheus (`:9090`), and Grafana (`:3000`).

## Infrastructure (Terraform)

`infra/terraform/` provisions the AWS resources this service would run on
in production: an S3 bucket for index artifacts, an ECR repo, and an ECS
Fargate service with IAM roles and CloudWatch logging.

```bash
cd infra/terraform
terraform init
terraform plan -var="project_name=vlm-doc-assistant"
terraform apply
```
> This creates real AWS resources and will incur cost — `terraform plan`
> alone is enough to demonstrate the setup without deploying anything.

## CI/CD

`.github/workflows/ci-cd.yml` runs on every push to `main`:
1. Install dependencies and run `pytest`
2. Build and push the Docker image to ECR
3. `terraform plan` against the infra (apply is commented out by default)

## Evaluation

```bash
python scripts/evaluate.py --qa_file data/eval_qa.json
```
Reports retrieval hit-rate and answer keyword-overlap score against a small
labeled QA set, so results are measurable rather than anecdotal.

## Roadmap

- [ ] LoRA fine-tune a local VLM on a narrow domain (invoices, UI screenshots)
- [ ] Swap FAISS for pgvector/Pinecone for multi-user persistence
- [ ] Add a lightweight React/Streamlit front end

## License

MIT

## Resume bullet

> Built a multimodal RAG assistant (CLIP embeddings + Claude Vision) for
> document/image QA; provisioned infra with Terraform, containerized with
> Docker, and automated build/test/deploy with GitHub Actions to AWS ECS.
