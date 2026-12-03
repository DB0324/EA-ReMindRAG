from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import tempfile
from pathlib import Path

import numpy as np

from transformers import AutoTokenizer

from ReMindRag import ReMindRag
from ReMindRag.llms.ollama_api import OllamaAgent
from ReMindRag.embeddings.hg_sentence_transformers import HgEmbedding
from ReMindRag.chunking import NaiveChunker

from repro.state import atomic_json
from repro.scripts.compare import exact_match, f1_score


ROOT = Path(__file__).resolve().parents[2]

MODEL = "remindrag-qwen14b:latest"

EMBEDDING = "nomic-ai/nomic-embed-text-v2-moe"

BASE = ROOT / "artifacts/official_experiments_v1"


def json_safe(value):

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]

    if isinstance(value, Path):
        return str(value)

    if value is None or isinstance(
        value, (str, int, float, bool)
    ):
        return value

    return str(value)


def directory_checksum(path):

    digest = hashlib.sha256()

    for file in sorted(path.rglob("*")):

        if file.is_file():

            digest.update(
                str(file.relative_to(path)).encode()
            )

            with file.open("rb") as f:

                for block in iter(
                    lambda: f.read(1024 * 1024), b""
                ):
                    digest.update(block)

    return digest.hexdigest()


def initialize_rag(path):

    agents = {
        name: OllamaAgent(
            model_name=MODEL,
            max_tokens=4096 if name == "chunk" else 2048
        )
        for name in ["chunk", "kg", "generate"]
    }

    embedding = HgEmbedding(
        EMBEDDING,
        cache_dir=None,
        device="cpu"
    )

    chunker = NaiveChunker(
        EMBEDDING,
        None,
        max_token_length=750,
        context_sentence=0
    )

    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING
    )

    rag = ReMindRag(
        logger_level=10,
        chunk_agent=agents["chunk"],
        kg_agent=agents["kg"],
        generate_agent=agents["generate"],
        embedding=embedding,
        chunker=chunker,
        tokenizer=tokenizer,
        database_description="Database title: wiki",
        chunk_summary_threshold=350,
        synonym_threshold=0.7,
        edge_weight_coefficient=0.1,
        strong_connection_threshold=0.5,
        save_dir=str(path),
        log_path=str(path / "diagnostic.log")
    )

    return rag, agents


def statistics(agents):

    result = {
        name: agent.statistics()
        for name, agent in agents.items()
    }

    result["total_tokens"] = sum(
        agent.total_tokens
        for agent in agents.values()
    )

    result["total_calls"] = sum(
        agent.calls
        for agent in agents.values()
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["build", "train", "test"],
        required=True
    )

    parser.add_argument(
        "--split",
        choices=["pilot", "main", "main_independent"],
        default="pilot"
    )

    parser.add_argument(
        "--round",
        type=int,
        default=0
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.round < 0:
        parser.error("Round cannot be negative")

    if args.mode == "train" and args.round < 1:
        parser.error("Training requires --round >= 1")

    if args.mode == "build" and args.round != 0:
        parser.error("Build requires round 0")

    rows = json.loads(
        (
            ROOT / "artifacts/data/prepared"
            / f"{args.split}.json"
        ).read_text()
    )

    if not 0 <= args.index < len(rows):
        parser.error("Invalid dataset index")

    row = rows[args.index]

    example = BASE / args.split / row["_id"]

    example.mkdir(parents=True, exist_ok=True)

    checkpoint = example / f"R{args.round}"

    started = time.monotonic()

    if args.mode == "build":

        if checkpoint.exists():
            raise FileExistsError(checkpoint)

        checkpoint.mkdir()

        rag, agents = initialize_rag(checkpoint)

        for index, (title, sentences) in enumerate(
            row["context"], 1
        ):

            print(
                f"Loading document "
                f"{index}/{len(row['context'])}: "
                f"{title}",
                flush=True
            )

            content = (
                title + "\n" + "\n".join(sentences)
            )

            rag.load_content(content, "en")

        record = {
            "id": row["_id"],
            "mode": "build",
            "round": 0,
            "status": "complete",
            "documents": len(row["context"]),
            "statistics": statistics(agents),
            "elapsed_seconds": (
                time.monotonic() - started
            )
        }

        atomic_json(
            checkpoint / "build_record.json",
            record
        )

    elif args.mode == "train":

        parent = example / f"R{args.round - 1}"

        if not parent.exists():
            raise FileNotFoundError(parent)

        if checkpoint.exists():
            raise FileExistsError(checkpoint)

        marker = (
            "build_record.json"
            if args.round == 1
            else "training_record.json"
        )

        if not (parent / marker).exists():
            raise RuntimeError("Incomplete parent checkpoint")

        before = directory_checksum(parent)

        shutil.copytree(parent, checkpoint)

        for name in [
            "build_record.json",
            "training_record.json"
        ]:
            (checkpoint / name).unlink(missing_ok=True)

        rag, agents = initialize_rag(checkpoint)

        answer, chunks, edges = rag.generate_response(
            user_input=row["question"],
            chat_history=[],
            do_update=True,
            force_do_rag=True,
            search_key_nums=2,
            max_jumps=10,
            max_split_question_num=1
        )

        after = directory_checksum(parent)

        assert before == after

        record = {
            "id": row["_id"],
            "mode": "train",
            "round": args.round,
            "status": "complete",
            "question": row["question"],
            "answer": answer,
            "chunks": json_safe(chunks),
            "edges": json_safe(edges),
            "parent_unchanged": before == after,
            "statistics": statistics(agents),
            "elapsed_seconds": (
                time.monotonic() - started
            )
        }

        atomic_json(
            checkpoint / "training_record.json",
            record
        )

    else:

        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

        marker = (
            "build_record.json"
            if args.round == 0
            else "training_record.json"
        )

        if not (checkpoint / marker).exists():
            raise RuntimeError("Incomplete checkpoint")

        before = directory_checksum(checkpoint)

        # Use a disposable database copy for testing.
        temp = Path(
            tempfile.mkdtemp(
                prefix=f"test_R{args.round}_",
                dir=example
            )
        )

        working = temp / "database"

        shutil.copytree(checkpoint, working)

        rag, agents = initialize_rag(working)

        answer, chunks, edges = rag.generate_response(
            user_input=row["question"],
            chat_history=[],
            do_update=False,
            force_do_rag=True,
            search_key_nums=2,
            max_jumps=10,
            max_split_question_num=1
        )

        after = directory_checksum(checkpoint)

        assert before == after

        record = {
            "id": row["_id"],
            "mode": "test",
            "round": args.round,
            "status": "complete",
            "question": row["question"],
            "answer": answer,
            "ground_truth": row["answer"],
            "em": exact_match(answer, row["answer"]),
            "f1": f1_score(answer, row["answer"]),
            "chunks": json_safe(chunks),
            "edges": json_safe(edges),
            "checkpoint_unchanged": before == after,
            "statistics": statistics(agents),
            "elapsed_seconds": (
                time.monotonic() - started
            )
        }

        atomic_json(
            example / f"test_R{args.round}.json",
            record
        )

        print("Disposable test database:", temp)

    print("\n===== EXPERIMENT RESULT =====")
    print(json.dumps(json_safe(record), indent=2))

    print("\nSaved under:", example)


if __name__ == "__main__":
    main()
