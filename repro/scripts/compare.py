from __future__ import annotations

import argparse
import csv
import json
import re
import string

from collections import Counter
from pathlib import Path
from statistics import mean

from repro.config import load_config, config_hash
from repro.state import atomic_json


def normalize(text):

    text = str(text).lower()

    text = "".join(
        c for c in text
        if c not in string.punctuation
    )

    text = re.sub(
        r"\b(a|an|the)\b", " ", text
    )

    return " ".join(text.split())


def exact_match(prediction, truth):

    return float(
        normalize(prediction) == normalize(truth)
    )


def f1_score(prediction, truth):

    pred = normalize(prediction).split()
    gold = normalize(truth).split()

    special = {"yes", "no", "noanswer"}

    p = " ".join(pred)
    g = " ".join(gold)

    if p != g and (
        p in special or g in special
    ):
        return 0.0

    if not pred or not gold:
        return float(pred == gold)

    common = Counter(pred) & Counter(gold)
    same = sum(common.values())

    if same == 0:
        return 0.0

    precision = same / len(pred)
    recall = same / len(gold)

    return (
        2 * precision * recall
        / (precision + recall)
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--config", required=True)

    ap.add_argument(
        "--split",
        choices=["pilot", "main", "main_independent"],
        default="pilot"
    )

    ap.add_argument(
        "--rounds", type=int, default=3
    )

    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["_root"])

    base = (
        root
        / "artifacts/memory_experiments_v1"
        / config_hash(cfg)
        / args.split
    )

    dataset = json.loads(
        (
            root / "artifacts/data/prepared"
            / f"{args.split}.json"
        ).read_text()
    )

    expected_ids = {
        r["_id"] for r in dataset
    }

    rounds = {}

    for rnd in range(args.rounds + 1):

        files = sorted(
            (base / "results" / f"R{rnd}")
            .glob("*.json")
        )

        records = [
            json.loads(p.read_text())
            for p in files
        ]

        rounds[rnd] = {
            r["id"]: r for r in records
            if r.get("status") == "ok"
        }

    common_ids = expected_ids.copy()

    for records in rounds.values():
        common_ids &= set(records)

    if not common_ids:
        raise RuntimeError(
            "No common completed examples"
        )

    print("Expected examples:", len(expected_ids))
    print("Common evaluated examples:", len(common_ids))

    if common_ids != expected_ids:
        print(
            "WARNING: Incomplete dataset. "
            "Comparison uses common completed examples."
        )

    summary = []
    individual = []

    cumulative_training_tokens = 0

    for rnd, records in rounds.items():

        results = [
            records[eid]
            for eid in sorted(common_ids)
        ]

        for r in results:

            individual.append({
                "id": r["id"],
                "round": rnd,
                "answer": r["answer"],
                "ground_truth": r["ground_truth"],
                "em": exact_match(
                    r["answer"], r["ground_truth"]
                ),
                "f1": f1_score(
                    r["answer"], r["ground_truth"]
                ),
                "traversal_tokens": r["traversal_tokens"],
                "total_tokens": r["query_total_tokens"],
                "latency_ms": r["latency_ms"],
                "replayed_edges": r["replayed_edges"]
            })

        training_records = []

        if rnd > 0:

            paths = (
                base / "checkpoints"
            ).glob(
                f"*/R{rnd}/training_record.json"
            )

            for path in paths:

                record = json.loads(path.read_text())

                if record["id"] in common_ids:
                    training_records.append(record)

        training_tokens = sum(
            r["total_tokens"]
            for r in training_records
        )

        cumulative_training_tokens += training_tokens

        row = {
            "round": rnd,
            "samples": len(results),

            "em_percent": 100 * mean(
                exact_match(
                    r["answer"],
                    r["ground_truth"]
                )
                for r in results
            ),

            "f1_percent": 100 * mean(
                f1_score(
                    r["answer"],
                    r["ground_truth"]
                )
                for r in results
            ),

            "avg_traversal_calls": mean(
                r["traversal_calls"]
                for r in results
            ),

            "avg_traversal_tokens": mean(
                r["traversal_tokens"]
                for r in results
            ),

            "avg_answer_tokens": mean(
                r["answer_tokens"]
                for r in results
            ),

            "avg_total_tokens": mean(
                r["query_total_tokens"]
                for r in results
            ),

            "avg_latency_ms": mean(
                r["latency_ms"]
                for r in results
            ),

            "avg_replayed_edges": mean(
                r["replayed_edges"]
                for r in results
            ),

            "positive_updates": sum(
                r["positive_updates"]
                for r in training_records
            ),

            "negative_updates": sum(
                r["negative_updates"]
                for r in training_records
            ),

            "training_tokens": training_tokens,

            "cumulative_training_tokens":
                cumulative_training_tokens,

            "all_checkpoints_unchanged": all(
                r["checkpoint_unchanged"]
                for r in results
            )
        }

        summary.append(row)

    cold = summary[0]

    for row in summary:

        for name, field in [
            (
                "traversal_token_reduction_pct",
                "avg_traversal_tokens"
            ),
            (
                "total_token_reduction_pct",
                "avg_total_tokens"
            ),
            (
                "latency_reduction_pct",
                "avg_latency_ms"
            )
        ]:

            baseline = cold[field]

            row[name] = (
                100 * (baseline - row[field])
                / baseline
                if baseline else None
            )

    out = base / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    atomic_json(
        out / "summary.json", summary
    )

    atomic_json(
        out / "individual_results.json",
        individual
    )

    for filename, rows in [
        ("summary.csv", summary),
        ("individual_results.csv", individual)
    ]:

        with (out / filename).open(
            "w", newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

    print("\n===== COMPARISON =====")

    for row in summary:
        print(json.dumps(row, indent=2))

    print("\nSaved results:", out)


if __name__ == "__main__":
    main()
