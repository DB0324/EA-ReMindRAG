from __future__ import annotations

import argparse
import json
import time

from repro.core.experiment_engine import ExperimentEngine
from repro.baselines import bm25_rank
from repro.state import atomic_json


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)

    parser.add_argument(
        "--split",
        choices=["pilot", "main", "main_independent"],
        default="pilot"
    )

    parser.add_argument(
        "--method",
        choices=["LLM", "BM25", "Dense", "FullContext", "all"],
        default="all"
    )

    parser.add_argument("--limit", type=int)
    parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    engine = ExperimentEngine(
        args.config,
        args.split
    )

    methods = (
        ["LLM", "BM25", "Dense", "FullContext"]
        if args.method == "all"
        else [args.method]
    )

    rows = engine.rows[:args.limit]

    for method in methods:

        out = (
            engine.base / "baselines"
            / method / f"k{args.top_k}"
        )

        out.mkdir(parents=True, exist_ok=True)

        for index, row in enumerate(rows, 1):

            target = out / (
                engine.graph_key(row) + ".json"
            )

            if target.exists():
                print("Skipping completed:", target.name)
                continue

            print(
                f"[{method}] {index}/{len(rows)}",
                flush=True
            )

            question = row["question"]

            started = time.monotonic()

            # Traditional baselines do not require a KG.
            chunks = [
                {
                    "id": str(i),
                    "title": title,
                    "text": title + "\n" + "\n".join(sentences)
                }
                for i, (title, sentences)
                in enumerate(row["context"])
            ]

            # Compute document embeddings only for Dense RAG.
            if method == "Dense":

                vectors = engine.emb.encode([
                    "search_document: " + c["text"]
                    for c in chunks
                ])

                for chunk, vector in zip(chunks, vectors):
                    chunk["embedding"] = vector.tolist()

            graph = {"chunks": chunks}

            if method == "LLM":

                evidence = []

            elif method == "BM25":

                evidence = bm25_rank(
                    question,
                    graph["chunks"],
                    k=args.top_k
                )

            elif method == "Dense":

                q = engine.emb.query(question)

                evidence = sorted(
                    graph["chunks"],
                    key=lambda c: float(
                        q @ c["embedding"]
                    ),
                    reverse=True
                )[:args.top_k]

            else:

                evidence = graph["chunks"]

            retrieval_ms = (
                time.monotonic() - started
            ) * 1000

            if method == "LLM":

                answer = engine.adapter.complete(
                    [
                        {
                            "role": "system",
                            "content": "Answer concisely. Return only the short answer."
                        },
                        {
                            "role": "user",
                            "content": question
                        }
                    ],
                    stage="baseline_llm",
                    max_tokens=256
                )

            else:

                answer = engine.answer(
                    question,
                    {"chunks": evidence}
                )

            record = {
                "id": row["_id"],
                "method": method,
                "question": question,
                "answer": answer.text,
                "ground_truth": row["answer"],
                "status": "ok",
                "top_k": args.top_k,
                "retrieved_chunks": [
                    c["title"] for c in evidence
                ],
                "retrieval_latency_ms": retrieval_ms,
                "traversal_calls": 0,
                "traversal_tokens": 0,
                "query_total_tokens": (
                    answer.usage or {}
                ).get("total_tokens"),
                "latency_ms": (
                    time.monotonic() - started
                ) * 1000
            }

            atomic_json(target, record)

            print(json.dumps(record, indent=2))

    print("\nBaseline execution completed.")


if __name__ == "__main__":
    main()
