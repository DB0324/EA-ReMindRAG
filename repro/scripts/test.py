from __future__ import annotations

import argparse
import json

from repro.state import atomic_json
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

    if args.round < 0:
        parser.error("--round must be >= 0")

    engine = ExperimentEngine(
        args.config,
        args.split
    )

    rows = engine.rows[:args.limit]

    out = (
        engine.base
        / "results"
        / f"R{args.round}"
    )

    out.mkdir(parents=True, exist_ok=True)

    for index, row in enumerate(rows, 1):

        print(
            f"\n[{index}/{len(rows)}] "
            f"Testing R{args.round}: {row['_id']}",
            flush=True
        )

        path = (
            out / f"{engine.graph_key(row)}.json"
        )

        if path.exists():
            print("Result already exists. Skipping.")
            continue

        result = engine.test_one(
            row,
            args.round
        )

        atomic_json(path, result)

        print(json.dumps(result, indent=2))

    print("\n===== TESTING COMPLETE =====")
    print("Round:", args.round)
    print("Results directory:", out)


if __name__ == "__main__":
    main()
