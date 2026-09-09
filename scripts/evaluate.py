"""Evaluate the RAG pipeline against a small labeled QA set.

Expected qa_file format (JSON list):
[
  {"question": "What is the invoice total?", "expected_keywords": ["total", "$"]}
]

Usage:
    python scripts/evaluate.py --qa_file data/eval_qa.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.rag import RAGPipeline  # noqa: E402


def keyword_overlap_score(answer: str, keywords: list) -> float:
    if not keywords:
        return 0.0
    answer_lower = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return hits / len(keywords)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_file", required=True)
    args = parser.parse_args()

    with open(args.qa_file) as f:
        qa_pairs = json.load(f)

    pipeline = RAGPipeline()
    if not pipeline.is_ready():
        print("Index is empty. Run scripts/ingest.py first.")
        return

    scores = []
    retrieval_hits = 0
    for item in qa_pairs:
        result = pipeline.query(item["question"])
        score = keyword_overlap_score(result["answer"], item.get("expected_keywords", []))
        scores.append(score)
        if result["sources"]:
            retrieval_hits += 1
        print(f"Q: {item['question']}")
        print(f"A: {result['answer'][:200]}")
        print(f"keyword_overlap: {score:.2f}\n")

    avg_score = sum(scores) / len(scores) if scores else 0.0
    hit_rate = retrieval_hits / len(qa_pairs) if qa_pairs else 0.0
    print("=== Summary ===")
    print(f"Questions evaluated: {len(qa_pairs)}")
    print(f"Retrieval hit-rate: {hit_rate:.2%}")
    print(f"Avg keyword-overlap score: {avg_score:.2%}")


if __name__ == "__main__":
    main()
