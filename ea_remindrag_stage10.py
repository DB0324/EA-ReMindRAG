from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

from pathlib import Path
from statistics import mean

import numpy as np

import ea_remindrag_stage1 as s1
import ea_remindrag_stage2 as s2
import ea_remindrag_stage3 as s3
import ea_remindrag_stage6 as s6
import ea_remindrag_stage8 as s8

import phase4_pipeline as p4
import phase5_punishment_ablation as ab


ROOT = Path.cwd().resolve()

OUT = ROOT / (
    "artifacts/ea_remindrag/stage10_final_v1"
)

PREPARED = ROOT / "artifacts/data/prepared"

RAW = ROOT / (
    "artifacts/data/raw/hotpot_dev_distractor_v1.json"
)

SPLIT = "ea_final100"

DATA = PREPARED / f"{SPLIT}.json"

CONFIG = ROOT / "repro/configs/hotpot.yaml"

N = 100
SEED = 70123

ARMS = (
    "dense3",
    "dense5",
    "full_context",
    "graph3",
    "remindrag_r2",
    "graph_memory_original",
    "ea_remindrag"
)


def require(ok, message):

    if not ok:
        raise RuntimeError(message)


def prepare():

    excluded = set()

    previous_files = []

    for path in sorted(PREPARED.glob("*.json")):

        if path == DATA:
            continue

        rows = s1.read(path)

        if not isinstance(rows, list):
            continue

        if not all(
            isinstance(r, dict) and "_id" in r
            for r in rows
        ):
            continue

        excluded.update(
            r["_id"] for r in rows
        )

        previous_files.append(path)

    raw = s1.read(RAW)

    pool = [
        row for row in raw
        if row["_id"] not in excluded
    ]

    require(
        len(pool) >= N,
        "Insufficient fresh questions"
    )

    require(
        len(pool) == len({
            r["_id"] for r in pool
        }),
        "Duplicate raw dataset IDs"
    )

    selected = random.Random(SEED).sample(
        sorted(pool, key=lambda r: r["_id"]),
        N
    )

    ids = {r["_id"] for r in selected}

    require(
        len(ids) == N and not (ids & excluded),
        "Dataset overlap detected"
    )

    if DATA.exists():

        require(
            s1.read(DATA) == selected,
            "Existing final dataset differs"
        )

    else:

        s1.save(DATA, selected)

    sources = [
        Path(__file__).resolve(),
        Path(s1.__file__).resolve(),
        Path(s2.__file__).resolve(),
        Path(s3.__file__).resolve(),
        Path(s6.__file__).resolve(),
        Path(s8.__file__).resolve(),
        Path(ab.__file__).resolve(),
        Path(p4.__file__).resolve(),
        DATA,
        RAW,
        CONFIG,
        ROOT / "repro/adapter.py",
        ROOT / "repro/core/embeddings.py",
        ROOT / "repro/scripts/official_experiment.py"
    ]

    sources += previous_files

    sources += sorted(
        (
            ROOT /
            "references/ReMindRAG_local/ReMindRag"
        ).rglob("*.py")
    )

    manifest = {
        "split": SPLIT,
        "n": N,
        "seed": SEED,
        "gamma": s6.GAMMA,
        "beta": s6.BETA,
        "character_budget": s1.CHAR_BUDGET,
        "arms": list(ARMS),
        "selected_ids": [r["_id"] for r in selected],
        "excluded_count": len(excluded),
        "source_hashes": {
            str(p): s1.sha(p)
            for p in sources
        },
        "protocol":
            "Fresh sample; same-question R1/R2 "
            "memory training; frozen evaluation."
    }

    mf = OUT / "manifest.json"

    if mf.exists():

        require(
            s1.read(mf) == manifest,
            "Frozen inputs changed; do not mix versions"
        )

    else:

        s1.save(mf, manifest)

    print(
        f"Fresh questions: {len(selected)}",
        flush=True
    )

    print(
        f"Excluded previous IDs: {len(excluded)}",
        flush=True
    )

    print("Dataset overlap: 0", flush=True)

    return selected


def worker(index, arm, mode, rnd, ident):

    from repro.scripts import official_experiment as runner

    # Extend accepted split choices only in this process.

    original_add_argument = (
        argparse.ArgumentParser.add_argument
    )

    def extended(self, *args, **kwargs):

        if (
            "--split" in args
            and kwargs.get("choices") is not None
        ):

            kwargs["choices"] = list(dict.fromkeys([
                *kwargs["choices"],
                SPLIT
            ]))

        return original_add_argument(
            self, *args, **kwargs
        )

    argparse.ArgumentParser.add_argument = extended

    try:

        base = OUT / arm

        runner.BASE = base

        if rnd == 2 and mode == "train":

            ab.SPLIT = SPLIT

            ab.worker(
                ROOT,
                arm,
                base,
                index,
                mode,
                ident
            )

        else:

            sys.argv = [
                str(runner.__file__),
                "--mode", mode,
                "--split", SPLIT,
                "--index", str(index),
                "--round", str(rnd)
            ]

            runner.main()

    finally:

        argparse.ArgumentParser.add_argument = (
            original_add_argument
        )


def folder_for(ident, arm):

    return OUT / arm / SPLIT / ident


def marker_for(ident, arm, mode, rnd):

    folder = folder_for(ident, arm)

    if mode == "test":

        return folder / f"test_R{rnd}.json"

    name = (
        "build_record.json"
        if mode == "build"
        else "training_record.json"
    )

    return folder / f"R{rnd}" / name


def valid_marker(path, ident, mode, rnd):

    if not path.is_file():
        return False

    try:

        d = s1.read(path)

        require(
            d["status"] == "complete"
            and d["id"] == ident
            and d["mode"] == mode
            and d["round"] == rnd,
            "Invalid checkpoint marker"
        )

        require(
            isinstance(
                d["statistics"]["total_tokens"], int
            ),
            "Missing token statistics"
        )

        if mode == "train":

            require(
                d["parent_unchanged"] is True,
                "Parent checkpoint changed"
            )

        if mode == "test":

            require(
                d["checkpoint_unchanged"] is True,
                "Test checkpoint changed"
            )

        else:

            require(
                (
                    path.parent /
                    "chroma_data/chroma.sqlite3"
                ).is_file(),
                "Missing database"
            )

        return True

    except (
        KeyError,
        TypeError,
        RuntimeError,
        ValueError,
        OSError
    ):

        return False


def operation(index, ident, arm, mode, rnd):

    marker = marker_for(
        ident, arm, mode, rnd
    )

    folder = folder_for(ident, arm)

    audit = folder / (
        f"{mode}_R{rnd}_punishment_audit.json"
    )

    needs_audit = (
        mode == "train" and rnd == 2
    )

    complete = (
        valid_marker(marker, ident, mode, rnd)
        and (
            not needs_audit or audit.exists()
        )
    )

    if complete:

        print(
            f"SKIP Q{index}: {arm} {mode} R{rnd}",
            flush=True
        )

        return s1.read(marker)

    require(
        shutil.disk_usage(OUT).free
        >= 20 * 1024**3,
        "Less than 20 GiB free disk space"
    )

    if mode == "test":

        stale = marker

    else:

        stale = marker.parent

    if stale.exists():

        if marker.exists():

            raise RuntimeError(
                "Invalid completed marker; inspect: "
                + str(marker)
            )

        stale.rename(
            stale.with_name(
                stale.name
                + "_incomplete_"
                + str(time.time_ns())
            )
        )

    log = OUT / "logs" / (
        f"q{index:03d}_{arm}_{mode}_R{rnd}.log"
    )

    print(
        f"Q{index}: {arm} {mode} R{rnd}",
        flush=True
    )

    ab.run_logged(
        [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            str(index),
            arm,
            mode,
            str(rnd),
            ident
        ],
        ROOT,
        os.environ.copy(),
        log
    )

    require(
        valid_marker(marker, ident, mode, rnd),
        f"Operation incomplete: {log}"
    )

    if needs_audit:

        require(
            audit.exists(),
            f"Missing punishment audit: {log}"
        )

    return s1.read(marker)


def initialize_checkpoints(index, row):

    ident = row["_id"]

    build = operation(
        index, ident, "original", "build", 0
    )

    r1 = operation(
        index, ident, "original", "train", 1
    )

    original = folder_for(ident, "original")
    projection = folder_for(ident, "projection")

    source = original / "R1"
    target = projection / "R1"

    parent_hash = ab.fingerprint(source)

    projection.mkdir(
        parents=True, exist_ok=True
    )

    if not target.exists():

        tmp = projection / "R1.copying"

        if tmp.exists():

            tmp.rename(
                tmp.with_name(
                    tmp.name + str(time.time_ns())
                )
            )

        shutil.copytree(source, tmp)

        tmp.rename(target)

    require(
        ab.fingerprint(target) == parent_hash,
        "R1 branch copy mismatch"
    )

    r2_original = operation(
        index, ident, "original", "train", 2
    )

    r2_projection = operation(
        index, ident, "projection", "train", 2
    )

    require(
        ab.fingerprint(source) == parent_hash,
        "Original R1 changed"
    )

    require(
        ab.fingerprint(target) == parent_hash,
        "Projection R1 changed"
    )

    return {
        "build_tokens":
            build["statistics"]["total_tokens"],
        "r1_tokens":
            r1["statistics"]["total_tokens"],
        "original_tokens":
            r2_original["statistics"]["total_tokens"],
        "projection_tokens":
            r2_projection["statistics"]["total_tokens"]
    }


def scan(source, docs, query, cache):

    before = s2.dbhash(source)

    key = s1.digest([
        before,
        docs,
        query.tolist()
    ])

    if cache.exists():

        result = s1.read(cache)

        require(
            result["key"] == key,
            "Bridge cache mismatch"
        )

    else:

        start = time.monotonic()

        proc = subprocess.run(
            [
                sys.executable,
                str(Path(s6.__file__).resolve()),
                "--worker",
                str(source)
            ],
            input=json.dumps({
                "docs": docs,
                "q": query.tolist()
            }),
            text=True,
            capture_output=True,
            cwd=ROOT
        )

        require(
            proc.returncode == 0,
            "Bridge scan failed:\n"
            + proc.stderr[-4000:]
            + proc.stdout[-1000:]
        )

        result = json.loads(
            proc.stdout.splitlines()[-1]
        )

        result["key"] = key

        result["scan_ms"] = (
            time.monotonic() - start
        ) * 1000

        s1.save(cache, result)

    require(
        s2.dbhash(source) == before,
        "Database changed during scan"
    )

    return {
        (a, b): (g, w)
        for a, b, g, w in result["pairs"]
    }, result


def official_evaluation(model, row, record):

    from repro.scripts.compare import (
        exact_match,
        f1_score
    )

    question = row["question"]
    gold = row["answer"]
    prediction = record["answer"]

    cache = (
        OUT / "official_judge_cache"
        / (
            s1.digest([
                question,
                gold,
                prediction,
                s1.EXTRACT,
                s1.JUDGE
            ]) + ".json"
        )
    )

    if cache.exists():

        result = s1.read(cache)

    else:

        extracted = model.complete(
            [{
                "role": "user",
                "content": s1.EXTRACT.format(
                    question=question,
                    prediction=prediction
                )
            }],
            stage="final_extract",
            max_tokens=256
        ).text.strip()

        judged = model.complete(
            [{
                "role": "user",
                "content": s1.JUDGE.format(
                    question=question,
                    gold=gold,
                    extracted=extracted
                )
            }],
            stage="final_judge",
            max_tokens=256
        )

        semantic = p4.binary(judged.text)

        require(
            semantic is not None,
            "Invalid semantic judge output"
        )

        result = {
            "answer": extracted,
            "semantic": semantic,
            "em": float(
                exact_match(extracted, gold)
            ),
            "f1": float(
                f1_score(extracted, gold)
            )
        }

        s1.save(cache, result)

    return {
        **result,
        "tokens":
            record["statistics"]["total_tokens"],
        "invalid_json": 0,
        "raw_answer": prediction
    }


def official_documents(record, docs):

    selected = []

    for item in record["chunks"]:

        texts = (
            list(item.values())
            if isinstance(item, dict)
            else [item]
        )

        for text in texts:

            title = s1.map_chunk(text, docs)

            if title is not None:

                selected.append(title)

    return list(dict.fromkeys(selected))


def process(index, row, emb, model):

    ident = row["_id"]

    folder = OUT / "records" / ident

    result_path = folder / "completed.json"

    if result_path.exists():

        cached = s1.read(result_path)

        require(
            cached["id"] == ident
            and cached["index"] == index
            and {
                r["arm"] for r in cached["records"]
            } == set(ARMS),
            "Invalid cached benchmark result"
        )

        for source, fingerprint in (
            cached["checkpoint_hashes"].items()
        ):

            require(
                s2.dbhash(Path(source)) == fingerprint,
                "Completed checkpoint changed"
            )

        print(
            f"SKIP completed Q{index}",
            flush=True
        )

        return cached["records"], cached["audit"]

    docs = s1.docs_for(row)
    titles = list(docs)

    gold = {
        t for t, _ in row["supporting_facts"]
    }

    require(
        bool(gold) and gold <= set(titles),
        "Invalid supporting documents"
    )

    costs = initialize_checkpoints(index, row)

    start = time.monotonic()

    dense_q = emb.query(row["question"])

    vectors = emb.encode([
        "search_document: " + docs[t]
        for t in titles
    ])

    dense = dict(zip(
        titles,
        map(float, vectors @ dense_q)
    ))

    dense_ms = (
        time.monotonic() - start
    ) * 1000

    memory_q = np.asarray(
        emb.encode(row["question"])
    ).reshape(-1)

    pairs = {}
    scans = {}
    checkpoint_hashes = {}

    for arm in ("original", "projection"):

        source = (
            folder_for(ident, arm)
            / "R2/chroma_data"
        )

        pairs[arm], scans[arm] = scan(
            source,
            docs,
            memory_q,
            folder / f"bridges_{arm}.json"
        )

        checkpoint_hashes[str(source)] = (
            s2.dbhash(source)
        )

    require(
        {
            k: g
            for k, (g, w)
            in pairs["original"].items()
        }
        ==
        {
            k: g
            for k, (g, w)
            in pairs["projection"].items()
        },
        "Graph topology mismatch"
    )

    official = operation(
        index,
        ident,
        "original",
        "test",
        2
    )

    require(
        official["question"] == row["question"]
        and official["ground_truth"] == row["answer"],
        "Official prediction identity mismatch"
    )

    records = []
    selections = {}

    for arm in ARMS:

        start = time.monotonic()

        if arm == "full_context":

            chosen = titles

        elif arm == "remindrag_r2":

            chosen = official_documents(
                official, docs
            )

        else:

            ranker = {
                "dense3": "dense3",
                "dense5": "dense5",
                "graph3": "graph3",
                "graph_memory_original":
                    "graph_memory3",
                "ea_remindrag":
                    "graph_memory3"
            }[arm]

            branch = (
                "projection"
                if arm == "ea_remindrag"
                else "original"
            )

            chosen = s6.select(
                titles,
                dense,
                {},
                pairs[branch],
                docs,
                ranker
            )

        ranking_ms = (
            time.monotonic() - start
        ) * 1000

        if arm == "remindrag_r2":

            included = chosen

            result = official_evaluation(
                model, row, official
            )

        else:

            evidence, included = s1.pack(
                chosen, docs
            )

            result = s8.evaluate(
                model, row, evidence
            )

        selections[arm] = included

        build = 0
        training = 0

        if arm in (
            "graph3",
            "remindrag_r2",
            "graph_memory_original",
            "ea_remindrag"
        ):

            build = costs["build_tokens"]

        if arm in (
            "remindrag_r2",
            "graph_memory_original"
        ):

            training = (
                costs["r1_tokens"]
                + costs["original_tokens"]
            )

        if arm == "ea_remindrag":

            training = (
                costs["r1_tokens"]
                + costs["projection_tokens"]
            )

        records.append({
            "index": index,
            "id": ident,
            "arm": arm,
            "gold_answer": row["answer"],
            "titles": included,
            "docs": len(included),
            "recall":
                len(gold & set(included)) / len(gold),
            "complete":
                int(gold <= set(included)),
            "build_tokens": build,
            "training_tokens": training,
            "dense_ms_cached": dense_ms,
            "ranking_ms": ranking_ms,
            **result
        })

    audit = {
        "index": index,
        "id": ident,
        "changed_bridge_scores": sum(
            abs(
                pairs["original"][key][1]
                - pairs["projection"][key][1]
            ) > 1e-8
            for key in pairs["original"]
        ),
        "memory_changed_documents": int(
            set(selections["graph3"])
            != set(selections["ea_remindrag"])
        ),
        "projection_changed_documents": int(
            set(selections["graph_memory_original"])
            != set(selections["ea_remindrag"])
        ),
        "unmapped_original_chunks":
            scans["original"]["unmapped_chunks"],
        "unmapped_projection_chunks":
            scans["projection"]["unmapped_chunks"],
        "original_scan_ms":
            scans["original"]["scan_ms"],
        "projection_scan_ms":
            scans["projection"]["scan_ms"],
        **costs
    }

    for source, fingerprint in (
        checkpoint_hashes.items()
    ):

        require(
            s2.dbhash(Path(source)) == fingerprint,
            "Final checkpoint integrity failure"
        )

    s1.save(result_path, {
        "index": index,
        "id": ident,
        "records": records,
        "audit": audit,
        "checkpoint_hashes": checkpoint_hashes
    })

    return records, audit


def summarize(records, audits, limit):

    summary = []

    for arm in ARMS:

        group = [
            r for r in records
            if r["arm"] == arm
        ]

        require(
            len(group) == limit,
            "Incomplete method results"
        )

        m = lambda key: mean(
            r[key] for r in group
        )

        summary.append({
            "arm": arm,
            "n": len(group),
            "correct": sum(
                r["semantic"] for r in group
            ),
            "semantic_pct": 100 * m("semantic"),
            "em_pct": 100 * m("em"),
            "f1_pct": 100 * m("f1"),
            "support_recall_pct":
                100 * m("recall"),
            "complete_support_pct":
                100 * m("complete"),
            "avg_docs": m("docs"),
            "avg_inference_tokens": m("tokens"),
            "total_inference_tokens": sum(
                r["tokens"] for r in group
            ),
            "total_build_tokens": sum(
                r["build_tokens"] for r in group
            ),
            "total_training_tokens": sum(
                r["training_tokens"] for r in group
            ),
            "invalid_json_calls": sum(
                r["invalid_json"] for r in group
            )
        })

    by = {
        (r["index"], r["arm"]): r
        for r in records
    }

    rng = np.random.default_rng(70123)

    draws = rng.integers(
        0, limit, size=(10000, limit)
    )

    paired = []

    for ref in ARMS[:-1]:

        x = [by[i, ref] for i in range(limit)]

        y = [
            by[i, "ea_remindrag"]
            for i in range(limit)
        ]

        a = np.array([
            r["semantic"] for r in x
        ])

        b = np.array([
            r["semantic"] for r in y
        ])

        improved, worsened, p = p4.mcnemar(a, b)

        delta = 100 * (b - a)

        lo, hi = np.quantile(
            delta[draws].mean(axis=1),
            [.025, .975]
        )

        old_tokens = sum(
            r["tokens"] for r in x
        )

        new_tokens = sum(
            r["tokens"] for r in y
        )

        savings = old_tokens - new_tokens

        old_setup = sum(
            r["build_tokens"] + r["training_tokens"]
            for r in x
        )

        new_setup = sum(
            r["build_tokens"] + r["training_tokens"]
            for r in y
        )

        additional_setup = new_setup - old_setup

        break_even = (
            math.ceil(
                max(0, additional_setup) / savings
            )
            if savings > 0
            else None
        )

        paired.append({
            "reference": ref,
            "candidate": "ea_remindrag",
            "n": limit,
            "improved": improved,
            "worsened": worsened,
            "semantic_delta_pp":
                float(delta.mean()),
            "ci95_low_pp": float(lo),
            "ci95_high_pp": float(hi),
            "p_exact": p,
            "recall_delta_pp": 100 * mean(
                v["recall"] - u["recall"]
                for u, v in zip(x, y)
            ),
            "complete_delta_pp": 100 * mean(
                v["complete"] - u["complete"]
                for u, v in zip(x, y)
            ),
            "inference_token_reduction_pct":
                100 * (1 - new_tokens / old_tokens),
            "additional_setup_tokens":
                additional_setup,
            "tokens_saved_per_pass": savings,
            "break_even_passes": break_even
        })

    p4.holm(paired)

    # Keep smoke-test and final result files separate.

    result_dir = OUT / f"results_n{limit}"

    p4.write_csv(
        result_dir / "summary.csv",
        summary
    )

    p4.write_csv(
        result_dir / "paired_comparison.csv",
        paired
    )

    p4.write_csv(
        result_dir / "bridge_audit.csv",
        audits
    )

    p4.write_csv(
        result_dir / "per_question.csv",
        records
    )

    s1.save(
        result_dir / "predictions.json",
        records
    )

    print("\n===== FINAL BENCHMARK SUMMARY =====")

    print(
        (result_dir / "summary.csv").read_text()
    )

    print("\n===== PAIRED STATISTICAL COMPARISON =====")

    print(
        (
            result_dir /
            "paired_comparison.csv"
        ).read_text()
    )

    print(
        "Projection changed retrieval:",
        sum(
            r["projection_changed_documents"]
            for r in audits
        ),
        "/", limit
    )

    print("Results directory:", result_dir)

    print("STAGE 10 COMPLETE")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=N
    )

    parser.add_argument(
        "--prepare-only", action="store_true"
    )

    parser.add_argument(
        "--worker", nargs=5,
        help=argparse.SUPPRESS
    )

    args = parser.parse_args()

    if args.worker:

        index, arm, mode, rnd, ident = args.worker

        worker(
            int(index),
            arm,
            mode,
            int(rnd),
            ident
        )

        return

    require(
        1 <= args.limit <= N,
        "Limit must be 1 to 100"
    )

    s6.tests()
    ab.unit_test()

    require(
        s6.GAMMA == .05
        and s6.BETA == .15,
        "Frozen ranking parameters changed"
    )

    OUT.mkdir(parents=True, exist_ok=True)

    lock = (OUT / ".lock").open("a")

    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )

    rows = prepare()

    if args.prepare_only:

        print("PREPARE COMPLETE — no LLM calls")

        return

    from repro.config import load_config
    from repro.adapter import OpenAIAdapter
    from repro.core.embeddings import EmbeddingModel

    cfg = load_config(str(CONFIG))

    emb = EmbeddingModel(
        cfg["embedding"]["name"],
        cfg["embedding"]["device"]
    )

    require(
        emb.backend == "nomic",
        "Real Nomic embeddings required"
    )

    model = OpenAIAdapter(
        cfg["model"],
        cfg["experiment"]["retries"]
    )

    s8.OUT = OUT / "answer_cache"

    records = []
    audits = []

    for index, row in enumerate(
        rows[:args.limit]
    ):

        result, audit = process(
            index, row, emb, model
        )

        records.extend(result)
        audits.append(audit)

        s1.save(
            OUT / "partial_predictions.json",
            records
        )

        print(
            f"PROGRESS: {index + 1}/{args.limit}",
            flush=True
        )

    summarize(records, audits, args.limit)


if __name__ == "__main__":

    main()
