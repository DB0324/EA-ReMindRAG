from __future__ import annotations

import argparse
import json

from pathlib import Path
from statistics import mean

from repro.config import load_config, config_hash
from repro.scripts.compare import exact_match, f1_score
from repro.state import atomic_json


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="pilot",
                    choices=["pilot", "main", "main_independent"])
    ap.add_argument("--round", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["_root"])

    rows = json.loads(
        (root / "artifacts/data/prepared"
         / f"{args.split}.json").read_text()
    )

    base = (
        root / "artifacts/memory_experiments_v1"
        / config_hash(cfg) / args.split
    )

    def load_records(folder):
        records = {}
        for path in folder.glob("*.json"):
            r = json.loads(path.read_text())
            records[r["id"]] = r
        return records

    rag = load_records(
        base / "results" / f"R{args.round}"
    )

    dense = load_records(
        base / "baselines/Dense/k5"
    )

    cold = load_records(
        base / "results/R0"
    )

    analysis = []

    for row in rows:

        eid = row["_id"]

        if eid not in rag or eid not in dense:
            continue

        r = rag[eid]
        d = dense[eid]

        supporting = {
            title for title, index
            in row["supporting_facts"]
        }

        rag_titles = {
            c["title"]
            for c in r["retrieved_chunks"]
        }

        dense_titles = set(
            d["retrieved_chunks"]
        )

        rag_recall = (
            len(supporting & rag_titles)
            / len(supporting)
            if supporting else 0
        )

        dense_recall = (
            len(supporting & dense_titles)
            / len(supporting)
            if supporting else 0
        )

        em = exact_match(
            r["answer"], row["answer"]
        )

        if em == 1:
            failure = "correct"

        elif rag_recall < 1:
            failure = "missing_supporting_documents"

        else:
            failure = "answer_generation_or_evidence_quality"

        record = {
            "id": eid,
            "question": row["question"],
            "ground_truth": row["answer"],
            "question_type": row.get("type"),
            "supporting_documents": sorted(supporting),
            "rag_answer": r["answer"],
            "dense_answer": d["answer"],
            "rag_em": em,
            "rag_f1": f1_score(
                r["answer"], row["answer"]
            ),
            "dense_em": exact_match(
                d["answer"], row["answer"]
            ),
            "rag_retrieved": sorted(rag_titles),
            "dense_retrieved": sorted(dense_titles),
            "rag_support_recall": rag_recall,
            "dense_support_recall": dense_recall,
            "missing_documents": sorted(
                supporting - rag_titles
            ),
            "seed_nodes": r["seed_nodes"],
            "stop_reason": r["stop_reason"],
            "traversal_calls": r["traversal_calls"],
            "replayed_edges": r["replayed_edges"],
            "cold_tokens": cold.get(eid, {}).get(
                "query_total_tokens"
            ),
            "memory_tokens": r["query_total_tokens"],
            "failure_type": failure
        }

        analysis.append(record)

        print("\n" + "=" * 65)
        print("Question:", record["question"])
        print("Ground truth:", record["ground_truth"])
        print("ReMindRAG:", record["rag_answer"])
        print("Dense RAG:", record["dense_answer"])
        print("Required documents:", sorted(supporting))
        print("RAG retrieved:", sorted(rag_titles))
        print("Missing documents:",
              record["missing_documents"])
        print("RAG support recall:", rag_recall)
        print("Dense support recall:", dense_recall)
        print("Stop reason:", r["stop_reason"])
        print("Failure type:", failure)

    if not analysis:
        raise RuntimeError("No matching results")

    summary = {
        "samples": len(analysis),

        "rag_document_recall": mean(
            r["rag_support_recall"]
            for r in analysis
        ),

        "dense_document_recall": mean(
            r["dense_support_recall"]
            for r in analysis
        ),

        "rag_all_supporting_docs_retrieved": sum(
            r["rag_support_recall"] == 1
            for r in analysis
        ),

        "correct_answers": sum(
            r["failure_type"] == "correct"
            for r in analysis
        ),

        "retrieval_failures": sum(
            r["failure_type"]
            == "missing_supporting_documents"
            for r in analysis
        ),

        "answer_generation_failures": sum(
            r["failure_type"]
            == "answer_generation_or_evidence_quality"
            for r in analysis
        ),

        "premature_stop_candidates": sum(
            r["rag_support_recall"] < 1
            and r["stop_reason"] == "evidence_sufficient"
            for r in analysis
        ),

        "questions_with_memory_replay": sum(
            r["replayed_edges"] > 0
            for r in analysis
        )
    }

    out = base / "analysis"

    atomic_json(
        out / "failure_details.json",
        analysis
    )

    atomic_json(
        out / "failure_summary.json",
        summary
    )

    print("\n===== FAILURE ANALYSIS SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("\nSaved to:", out)


if __name__ == "__main__":
    main()
