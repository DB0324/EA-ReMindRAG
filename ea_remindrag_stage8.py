from __future__ import annotations

import argparse
import json
import fcntl
import subprocess
import sys
import time

from pathlib import Path
from statistics import mean
from math import comb

import ea_remindrag_stage1 as s1
import ea_remindrag_stage2 as s2
import ea_remindrag_stage3 as s3
import ea_remindrag_stage6 as s6
import phase5_punishment_ablation as ab
import phase4_pipeline as p4

ROOT = Path.cwd().resolve()

EA = ROOT / "artifacts/ea_remindrag"

OUT = EA / "stage8_combined_v1"

STAGE7 = EA / "stage7_confidence_v1"

STAGE2 = EA / "stage2_soft_rank_v1"

SOURCE = (
    ROOT / "artifacts/official_experiments_v1"
    / "main_independent"
)

DATA = (
    ROOT / "artifacts/data/prepared"
    / "main_independent.json"
)

CONFIG = ROOT / "repro/configs/hotpot.yaml"

ARMS = [
    "dense3",
    "dense5",
    "graph3",
    "graph_memory_r1",
    "graph_memory_original_r2",
    "graph_memory_projection_r2"
]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def checkpoint(ident, arm):

    if arm == "r1":
        return SOURCE / ident / "R1/chroma_data"

    return (
        STAGE7 / arm / "main_independent"
        / ident / "R2/chroma_data"
    )


def training_record(ident, arm):

    folder = (
        STAGE7 / arm / "main_independent"
        / ident
    )

    path = folder / "R2/training_record.json"

    require(
        ab.valid(path, ident, "train"),
        f"Invalid training checkpoint: {path}"
    )

    return s1.read(path)


def prepare(limit):

    rows = s1.read(DATA)

    manifest = s1.read(STAGE7 / "manifest.json")

    completed = s1.read(STAGE7 / "predictions.json")

    order = manifest["order"][:limit]

    require(
        1 <= limit <= 8 and len(order) == limit,
        "Use 1 to 8 completed Stage 7 questions"
    )

    records = {
        (r["index"], r["arm"])
        for r in completed
    }

    for i in order:

        ident = rows[i]["_id"]

        require(
            ab.fingerprint(SOURCE / ident / "R1")
            == manifest["parents"][ident],
            f"Original R1 changed: Q{i}"
        )

        for arm in ("original", "projection"):

            require(
                (i, arm) in records,
                f"Missing Stage 7 result: Q{i} {arm}"
            )

            training_record(ident, arm)

        for arm in ("r1", "original", "projection"):

            source = checkpoint(ident, arm)

            require(
                (source / "chroma.sqlite3").exists(),
                f"Missing database: {source}"
            )

        f = s1.read(
            STAGE2 / "records" / ident / "features.json"
        )

        require(
            f["id"] == ident,
            "Dense feature identity mismatch"
        )

        require(
            s2.dbhash(checkpoint(ident, "r1"))
            == f["checkpoint"],
            "R1 feature checkpoint mismatch"
        )

    print(
        f"Verified {len(order)} questions "
        "and original/projection checkpoints."
    )

    return rows, order


def scan_bridges(ident, arm, docs, query_vector):

    source = checkpoint(ident, arm)

    fingerprint = s2.dbhash(source)

    path = (
        OUT / "records" / ident
        / f"bridges_{arm}.json"
    )

    if path.exists():

        result = s1.read(path)

        require(
            result["checkpoint"] == fingerprint,
            "Checkpoint changed after bridge scan"
        )

    else:

        started = time.monotonic()

        proc = subprocess.run(
            [
                sys.executable,
                str(Path(s6.__file__).resolve()),
                "--worker",
                str(source)
            ],
            input=json.dumps({
                "docs": docs,
                "q": query_vector.tolist()
            }),
            text=True,
            capture_output=True,
            cwd=ROOT
        )

        require(
            proc.returncode == 0,
            "Bridge scan failed:\n"
            + proc.stderr[-4000:]
            + proc.stdout[-2000:]
        )

        result = json.loads(
            proc.stdout.splitlines()[-1]
        )

        result.update({
            "checkpoint": fingerprint,
            "scan_ms":
                (time.monotonic() - started) * 1000
        })

        require(
            s2.dbhash(source) == fingerprint,
            "Source database was modified"
        )

        s1.save(path, result)

    pairs = {
        (a, b): (g, w)
        for a, b, g, w in result["pairs"]
    }

    return pairs, result


def evaluate(model, row, evidence):

    from repro.scripts.compare import (
        exact_match,
        f1_score
    )

    question = row["question"]

    prompt = (
        "Question: " + question
        + "\n\nEvidence:\n"
        + (evidence or "(none)")
        + "\n\nReturn the JSON object:"
    )

    key = s1.digest([s3.SYSTEM, prompt])

    folder = OUT / "records" / row["_id"]

    path = folder / f"answer_{key}.json"

    if path.exists():

        answer_record = s1.read(path)

    else:

        started = time.monotonic()

        result = model.complete(
            [
                {
                    "role": "system",
                    "content": s3.SYSTEM
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            stage="ea_stage8_answer",
            max_tokens=512
        )

        parsed = s3.parse(result.text)

        answer = (
            parsed["answer"].strip() or "Unknown"
            if parsed else "Unknown"
        )

        tokens = (result.usage or {}).get(
            "total_tokens"
        )

        require(
            isinstance(tokens, int) and tokens > 0,
            "Missing inference token count"
        )

        answer_record = {
            "answer": answer,
            "tokens": tokens,
            "invalid_json": int(parsed is None),
            "answer_ms":
                (time.monotonic() - started) * 1000
        }

        s1.save(path, answer_record)

    answer = answer_record["answer"]
    gold = row["answer"]

    key = s1.digest([
        question, answer, gold, s1.JUDGE
    ])

    judge_path = folder / f"judge_{key}.json"

    if judge_path.exists():

        evaluation = s1.read(judge_path)

    else:

        judge = model.complete(
            [{
                "role": "user",
                "content": s1.JUDGE.format(
                    question=question,
                    gold=gold,
                    extracted=answer
                )
            }],
            stage="ea_stage8_judge",
            max_tokens=256
        )

        semantic = p4.binary(judge.text)

        require(
            semantic is not None,
            "Invalid semantic judgment"
        )

        evaluation = {
            "semantic": semantic,
            "em": float(exact_match(answer, gold)),
            "f1": float(f1_score(answer, gold))
        }

        s1.save(judge_path, evaluation)

    return {**answer_record, **evaluation}


def setup_cost(ident, arm):

    if arm in ("dense3", "dense5"):
        return 0, 0, 0

    build = s1.read(
        SOURCE / ident / "R0/build_record.json"
    )["statistics"]["total_tokens"]

    r1 = s1.read(
        SOURCE / ident / "R1/training_record.json"
    )["statistics"]["total_tokens"]

    if arm == "graph3":
        return build, 0, 0

    if arm == "graph_memory_r1":
        return build, r1, 0

    kind = (
        "projection"
        if arm == "graph_memory_projection_r2"
        else "original"
    )

    r2 = training_record(
        ident, kind
    )["statistics"]["total_tokens"]

    return build, r1, r2


def run(limit, do_evaluate):

    from repro.config import load_config
    from repro.core.embeddings import EmbeddingModel
    from repro.adapter import OpenAIAdapter

    rows, order = prepare(limit)

    OUT.mkdir(parents=True, exist_ok=True)

    lock = (OUT / ".lock").open("a")

    fcntl.flock(
        lock, fcntl.LOCK_EX | fcntl.LOCK_NB
    )

    cfg = load_config(str(CONFIG))

    source_files = [
        Path(__file__).resolve(),
        Path(s1.__file__).resolve(),
        Path(s2.__file__).resolve(),
        Path(s3.__file__).resolve(),
        Path(s6.__file__).resolve(),
        Path(p4.__file__).resolve(),
        Path(ab.__file__).resolve(),
        DATA,
        CONFIG,
        STAGE7 / "manifest.json",
        STAGE7 / "predictions.json",
        ROOT / "repro/adapter.py",
        ROOT / "repro/core/embeddings.py"
    ]

    # Freeze all eight inputs, even during smoke test.
    _, full_order = prepare(8)

    manifest = {
        "sources": {
            str(p): s1.sha(p)
            for p in source_files
        },
        "order": full_order,
        "arms": ARMS,
        "gamma": s6.GAMMA,
        "beta": s6.BETA,
        "checkpoints": {
            rows[i]["_id"]: {
                arm: s2.dbhash(
                    checkpoint(rows[i]["_id"], arm)
                )
                for arm in (
                    "r1", "original", "projection"
                )
            }
            for i in full_order
        },
        "dense_features": {
            rows[i]["_id"]: s1.sha(
                STAGE2 / "records"
                / rows[i]["_id"] / "features.json"
            )
            for i in full_order
        }
    }

    mf = OUT / "manifest.json"

    if mf.exists():
        require(
            s1.read(mf) == manifest,
            "Frozen inputs changed; use new version"
        )
    else:
        s1.save(mf, manifest)

    emb = EmbeddingModel(
        cfg["embedding"]["name"],
        cfg["embedding"]["device"]
    )

    require(
        emb.backend == "nomic",
        "Real Nomic embeddings required"
    )

    model = (
        OpenAIAdapter(
            cfg["model"],
            cfg["experiment"]["retries"]
        )
        if do_evaluate else None
    )

    records = []
    audits = []

    for pos, i in enumerate(order, 1):

        row = rows[i]
        ident = row["_id"]
        docs = s1.docs_for(row)
        titles = list(docs)

        f = s1.read(
            STAGE2 / "records" / ident
            / "features.json"
        )

        require(
            set(f["dense"]) == set(titles),
            "Dense feature document mismatch"
        )

        # Preserve the original Stage 6 memory encoding.
        q = emb.encode(row["question"])

        pairs = {}
        scans = {}

        for arm in ("r1", "original", "projection"):

            pairs[arm], scans[arm] = scan_bridges(
                ident, arm, docs, q
            )

        # Memory training must not alter graph topology.
        topology = {
            arm: {
                key: g
                for key, (g, w) in value.items()
            }
            for arm, value in pairs.items()
        }

        require(
            topology["r1"]
            == topology["original"]
            == topology["projection"],
            "Graph bridge topology changed"
        )

        choices = {
            "dense3": ("dense3", "r1"),
            "dense5": ("dense5", "r1"),
            "graph3": ("graph3", "r1"),
            "graph_memory_r1":
                ("graph_memory3", "r1"),
            "graph_memory_original_r2":
                ("graph_memory3", "original"),
            "graph_memory_projection_r2":
                ("graph_memory3", "projection")
        }

        picks = {}

        gold = {
            title
            for title, _ in row["supporting_facts"]
        }

        require(bool(gold), "Missing supporting facts")

        for arm in ARMS:

            ranker, memory = choices[arm]

            chosen = s6.select(
                titles,
                f["dense"],
                f["memory"],
                pairs[memory],
                docs,
                ranker
            )

            evidence, included = s1.pack(
                chosen, docs
            )

            picks[arm] = included

            build, r1, r2 = setup_cost(
                ident, arm
            )

            result = {
                "index": i,
                "id": ident,
                "arm": arm,
                "titles": included,
                "recall":
                    len(gold & set(included))
                    / len(gold),
                "complete":
                    int(gold <= set(included)),
                "docs": len(included),
                "context_chars": len(evidence),
                "build_tokens": build,
                "r1_training_tokens": r1,
                "r2_training_tokens": r2
            }

            if do_evaluate:

                result.update(
                    evaluate(model, row, evidence)
                )

            records.append(result)

        original = "graph_memory_original_r2"
        corrected = "graph_memory_projection_r2"

        audits.append({
            "index": i,
            "id": ident,
            "changed_bridge_scores": sum(
                abs(
                    pairs["original"][k][1]
                    - pairs["projection"][k][1]
                ) > 1e-8
                for k in pairs["original"]
            ),
            "projection_changed_document_set": int(
                set(picks[original])
                != set(picks[corrected])
            ),
            "projection_changed_document_order": int(
                picks[original] != picks[corrected]
            ),
            "original_titles":
                " | ".join(picks[original]),
            "projection_titles":
                " | ".join(picks[corrected]),
            "original_unmapped_chunks":
                scans["original"]["unmapped_chunks"],
            "projection_unmapped_chunks":
                scans["projection"]["unmapped_chunks"]
        })

        print(
            f"{pos}/{limit} Q{i}: "
            f"original={picks[original]} "
            f"projection={picks[corrected]}",
            flush=True
        )

    summary = []

    for arm in ARMS:

        group = [
            r for r in records
            if r["arm"] == arm
        ]

        m = lambda key: mean(
            r[key] for r in group
        )

        result = {
            "arm": arm,
            "n": len(group),
            "support_recall_pct": 100 * m("recall"),
            "complete_support_pct": 100 * m("complete"),
            "avg_docs": m("docs"),
            "avg_context_chars": m("context_chars"),
            "total_build_tokens": sum(
                r["build_tokens"] for r in group
            ),
            "total_training_tokens": sum(
                r["r1_training_tokens"]
                + r["r2_training_tokens"]
                for r in group
            )
        }

        if do_evaluate:

            result.update({
                "semantic_pct": 100 * m("semantic"),
                "em_pct": 100 * m("em"),
                "f1_pct": 100 * m("f1"),
                "avg_inference_tokens": m("tokens"),
                "invalid_json_calls": sum(
                    r["invalid_json"] for r in group
                )
            })

        summary.append(result)

    by = {
        (r["index"], r["arm"]): r
        for r in records
    }

    comparisons = []

    candidate = "graph_memory_projection_r2"

    for reference in ARMS[:-1]:

        x = [by[i, reference] for i in order]
        y = [by[i, candidate] for i in order]

        result = {
            "reference": reference,
            "candidate": candidate,
            "recall_delta_pp": 100 * mean(
                b["recall"] - a["recall"]
                for a, b in zip(x, y)
            ),
            "complete_delta_pp": 100 * mean(
                b["complete"] - a["complete"]
                for a, b in zip(x, y)
            )
        }

        if do_evaluate:

            up = sum(
                b["semantic"] > a["semantic"]
                for a, b in zip(x, y)
            )

            down = sum(
                b["semantic"] < a["semantic"]
                for a, b in zip(x, y)
            )

            n = up + down

            p = min(
                1.0,
                2 * sum(
                    comb(n, k)
                    for k in range(
                        min(up, down) + 1
                    )
                ) / 2**n
            ) if n else 1.0

            result.update({
                "improved": up,
                "worsened": down,
                "semantic_delta_pp":
                    100 * (up - down) / limit,
                "p_exact": p,
                "inference_token_reduction_pct":
                    100 * (
                        1 - sum(r["tokens"] for r in y)
                        / sum(r["tokens"] for r in x)
                    )
            })

        comparisons.append(result)

    if do_evaluate:
        p4.holm(comparisons)

    prefix = (
        "evaluation"
        if do_evaluate else "retrieval"
    )

    p4.write_csv(
        OUT / f"{prefix}_summary.csv",
        summary
    )

    p4.write_csv(
        OUT / f"{prefix}_paired.csv",
        comparisons
    )

    p4.write_csv(
        OUT / "bridge_audit.csv",
        audits
    )

    s1.save(
        OUT / f"{prefix}_records.json",
        records
    )

    print("\n===== STAGE 8 SUMMARY =====")
    print((OUT / f"{prefix}_summary.csv").read_text())

    print("\n===== PAIRED COMPARISON =====")
    print((OUT / f"{prefix}_paired.csv").read_text())

    print(
        "Projection changed selected documents:",
        sum(
            r["projection_changed_document_set"]
            for r in audits
        )
    )

    print("STAGE 8 COMPLETE")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=8
    )

    parser.add_argument(
        "--verify-only", action="store_true"
    )

    parser.add_argument(
        "--evaluate", action="store_true"
    )

    args = parser.parse_args()

    s6.tests()
    ab.unit_test()

    if args.verify_only:

        prepare(args.limit)

        print("VERIFICATION COMPLETE")

    else:

        run(args.limit, args.evaluate)


if __name__ == "__main__":

    main()
