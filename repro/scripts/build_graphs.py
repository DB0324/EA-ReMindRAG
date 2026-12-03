from __future__ import annotations

import argparse
import json
import hashlib
import time
from pathlib import Path

from repro.config import load_config, config_hash
from repro.adapter import OpenAIAdapter
from repro.state import MemorySnapshot, atomic_json
from repro.core.embeddings import EmbeddingModel
from repro.core.kg_extractor import KGExtractor
from repro.core.graph_builder import build_graph


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--config", required=True)

    ap.add_argument(
        "--split",
        choices=["pilot", "main", "main_independent"],
        default="pilot"
    )

    ap.add_argument("--limit", type=int)

    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["_root"])

    rows = json.loads(
        (
            root / "artifacts/data/prepared"
            / f"{args.split}.json"
        ).read_text()
    )

    if args.limit is not None:
        rows = rows[:args.limit]

    base = root / "artifacts/graphs"
    base.mkdir(parents=True, exist_ok=True)

    emb = EmbeddingModel(
        cfg["embedding"]["name"],
        cfg["embedding"]["device"]
    )

    assert emb.backend == "nomic"

    adapter = OpenAIAdapter(
        cfg["model"],
        cfg["experiment"]["retries"]
    )

    stats = {
        "built": 0,
        "skipped": 0,
        "failed": 0,
        "total_tokens": 0,
        "llm_calls": 0
    }

    started = time.monotonic()

    for index, row in enumerate(rows, 1):

        key = hashlib.sha256(
            (row["_id"] + config_hash(cfg)).encode()
        ).hexdigest()[:16]

        target = base / key / "pristine"
        manifest = target / "manifest.json"

        if manifest.exists():

            metadata = json.loads(
                manifest.read_text()
            )

            if (
                metadata.get("status") == "complete"
                and metadata.get("schema_version") == 3
                and (target / "graph.json").exists()
                and (target / "memory.json").exists()
            ):
                stats["skipped"] += 1
                print(f"[{index}/{len(rows)}] Skipped {key}")
                continue

            raise RuntimeError(
                f"Incompatible existing graph: {target}"
            )

        print(
            f"\n[{index}/{len(rows)}] Building "
            f"{row['_id']}",
            flush=True
        )

        extractor = KGExtractor(adapter)
        example_started = time.monotonic()

        try:

            graph = build_graph(
                row,
                embedder=emb,
                synonym_threshold=cfg["rag"][
                    "synonym_threshold"
                ],
                extractor=extractor
            )

            graph.update({
                "graph_key": key,
                "config_hash": config_hash(cfg)
            })

            target.mkdir(
                parents=True,
                exist_ok=True
            )

            atomic_json(
                target / "graph.json",
                graph
            )

            MemorySnapshot(target).commit({
                "edges": {},
                "events": []
            })

            cost = extractor.statistics()

            elapsed = (
                time.monotonic() - example_started
            )

            metadata = {
                "status": "complete",
                "schema_version": 3,
                "graph_key": key,
                "example_id": row["_id"],
                "config_hash": config_hash(cfg),
                "node_count": len(graph["nodes"]),
                "edge_count": len(graph["edges"]),
                "chunk_count": len(graph["chunks"]),
                "embedding_backend": emb.backend,
                "embedding_dimension": emb.dimension,
                "extraction_statistics": cost,
                "elapsed_seconds": elapsed
            }

            atomic_json(manifest, metadata)

            stats["built"] += 1

            stats["total_tokens"] += cost[
                "total_tokens"
            ]

            stats["llm_calls"] += cost["calls"]

            print(json.dumps(metadata, indent=2))

        except Exception as error:

            stats["failed"] += 1

            print(
                f"Graph construction failed: {error}",
                flush=True
            )

            raise

    stats["elapsed_seconds"] = (
        time.monotonic() - started
    )

    print("\n===== BUILD SUMMARY =====")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
