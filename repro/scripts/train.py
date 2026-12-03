from __future__ import annotations

import argparse
import json

from repro.core.experiment_engine import (
    ExperimentEngine
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config", required=True
    )

    parser.add_argument(
        "--split",
        choices=["pilot", "main", "main_independent"],
        default="pilot"
    )

    parser.add_argument(
        "--round", type=int, required=True
    )

    parser.add_argument(
        "--limit", type=int
    )

    args = parser.parse_args()

    if args.round < 1:
        parser.error("--round must be >= 1")

    engine = ExperimentEngine(
        args.config,
        args.split
    )

    rows = engine.rows[:args.limit]

    completed = 0
    skipped = 0

    for index, row in enumerate(rows, 1):

        print(
            f"\n[{index}/{len(rows)}] "
            f"Training R{args.round}: {row['_id']}",
            flush=True
        )

        target = engine.graph_path(
            row, args.round
        )

        if target.exists():

            engine.load_graph(
                row, args.round
            )

            skipped += 1
            print("Checkpoint already complete.")
            continue

        result = engine.train_one(
            row, args.round
        )

        print(json.dumps(result, indent=2))

        completed += 1

    print("\n===== TRAINING SUMMARY =====")
    print("Round:", args.round)
    print("Completed:", completed)
    print("Skipped:", skipped)


if __name__ == "__main__":
    main()
