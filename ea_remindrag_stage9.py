from __future__ import annotations

import argparse
import csv
import fcntl
import json
import re
import subprocess
import sys

from pathlib import Path
from statistics import mean
from math import comb

import numpy as np

import ea_remindrag_stage1 as s1
import ea_remindrag_stage2 as s2
import ea_remindrag_stage6 as s6
import ea_remindrag_stage8 as s8
import phase4_pipeline as p4

from repro.config import load_config
from repro.adapter import OpenAIAdapter
from repro.core.embeddings import EmbeddingModel

ROOT = Path.cwd().resolve()

OUT = (
    ROOT / "artifacts/ea_remindrag"
    / "stage9_generalization_v1"
)

TYPES = (
    "original",
    "paraphrase",
    "related",
    "unrelated"
)

ARMS = (
    "dense3",
    "dense5",
    "graph3",
    "graph_memory_original",
    "graph_memory_projection"
)

PROMPT = """
Create three evaluation questions from the supplied corpus.

1. paraphrase:
Rewrite the original question substantially.
Preserve its exact information need, answer and
supporting document titles.

2. related:
First select TWO DISTINCT document titles.
At least one must be an original supporting document.

Find a fact in the first document and a different
fact in the second document.

Construct a new question that requires BOTH facts.

Acceptable question types include:
- Comparing birth years or birthplaces.
- Comparing professions or nationalities.
- Comparing publication or release dates.
- Comparing awards or achievements.
- Connecting two people through a shared entity.

Neither document alone should answer the question.

The answer must differ from the original answer.

The supports array MUST contain at least TWO
distinct document titles with exact quotations.

Before returning JSON, verify that both documents
are necessary and both quotations are present.

A single-document related question is INVALID.

3. unrelated:
Create an answerable question about a different
topic using only documents outside the original
question's supporting documents.
It must not require the original answer.

All questions must be answerable using the corpus.
Do not introduce external knowledge.

For related and unrelated questions, provide
exact supporting quotations from each listed
supporting document.

Return only this JSON structure:

{
  "paraphrase": {
    "question": "..."
  },
  "related": {
    "question": "...",
    "answer": "...",
    "supports": [
      {"title": "...", "quote": "..."}
    ]
  },
  "unrelated": {
    "question": "...",
    "answer": "...",
    "supports": [
      {"title": "...", "quote": "..."}
    ]
  }
}
"""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def norm(text):
    return " ".join(
        re.findall(
            r"[a-z0-9]+",
            str(text).lower()
        )
    )


def make_model():

    cfg = load_config(str(s8.CONFIG))

    return OpenAIAdapter(
        cfg["model"],
        cfg["experiment"]["retries"]
    )


def parse_json(text):

    text = text.strip()

    if text.startswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
            flags=re.I
        )
        text = re.sub(
            r"\s*```$",
            "",
            text
        )

    return json.loads(text)


def source_support(row):

    return sorted({
        title
        for title, _ in row["supporting_facts"]
    })


def validate(test, row, docs):

    kind = test["type"]
    question = test["question"]
    answer = test["answer"]
    gold = set(test["support_titles"])
    original_gold = set(source_support(row))

    require(
        isinstance(question, str)
        and len(norm(question)) >= 8,
        "Invalid question"
    )

    require(
        isinstance(answer, str)
        and bool(norm(answer)),
        "Invalid answer"
    )

    require(
        bool(gold) and gold <= set(docs),
        "Unknown supporting document"
    )

    if kind != "original":

        require(
            norm(question) != norm(row["question"]),
            "Question is unchanged"
        )

    if kind == "paraphrase":

        require(
            answer == row["answer"],
            "Paraphrase changed answer"
        )

        require(
            gold == original_gold,
            "Paraphrase changed supporting documents"
        )

    if kind == "related":

        require(
            len(gold) >= 2,
            "Related question is not multi-document"
        )

        require(
            bool(gold & original_gold),
            "Related question has no shared evidence"
        )

        require(
            norm(answer) != norm(row["answer"]),
            "Related question retained original answer"
        )

    if kind == "unrelated":

        require(
            not (gold & original_gold),
            "Unrelated question overlaps gold documents"
        )

        require(
            norm(answer) != norm(row["answer"]),
            "Unrelated question retained original answer"
        )

    if kind in ("related", "unrelated"):

        quoted = set()

        for item in test["supports"]:

            title = item["title"]
            quote = norm(item["quote"])

            require(
                title in docs
                and len(quote) >= 12
                and quote in norm(docs[title]),
                f"Invalid evidence quotation: {title}"
            )

            quoted.add(title)

        require(
            quoted == gold,
            "Evidence title mismatch"
        )


def original_test(row, index):

    return {
        "index": index,
        "id": row["_id"],
        "type": "original",
        "question": row["question"],
        "answer": row["answer"],
        "support_titles": source_support(row),
        "supports": [],
        "approved": True
    }


def generate_one(model, row, index):

    docs = s1.docs_for(row)

    payload = {
        "original_question": row["question"],
        "original_answer": row["answer"],
        "original_support_titles": source_support(row),
        "corpus": docs
    }

    failure = ""

    anchors = source_support(row)

    require(bool(anchors), "Missing original supports")

    for attempt in range(4):

        anchor = anchors[attempt % len(anchors)]

        payload["mandatory_related_document"] = anchor

        payload["mandatory_related_document_text"] = docs[anchor]

        payload["allowed_second_documents"] = [
            title for title in docs
            if title != anchor
        ]

        payload["related_question_instruction"] = (
            "The related question MUST use the document "
            + repr(anchor)
            + " as one of its supporting documents. "
            "Copy its exact title into the supports array. "
            "Choose a second distinct document from "
            "allowed_second_documents. Both documents "
            "must be necessary to answer the question."
        )

        print(
            f"Q{index}: mandatory anchor = {anchor}",
            flush=True
        )

        response = model.complete(
            [
                {
                    "role": "system",
                    "content": PROMPT
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        payload,
                        ensure_ascii=False
                    )
                    + "\nCorrect these validation issues "
                    + "if any:\n" + failure
                }
            ],
            stage="ea_stage9_question_generation",
            max_tokens=2048
        )

        usage = (response.usage or {}).get(
            "total_tokens"
        )

        require(
            isinstance(usage, int),
            "Missing generation token usage"
        )

        with (OUT / "generation_usage.jsonl").open("a") as f:
            f.write(json.dumps({
                "index": index,
                "attempt": attempt + 1,
                "tokens": usage
            }) + "\n")

        try:

            raw = parse_json(response.text)

            tests = []

            for kind in TYPES[1:]:

                item = raw[kind]

                if kind == "paraphrase":

                    answer = row["answer"]
                    supports = []
                    titles = source_support(row)

                else:

                    answer = item["answer"]
                    supports = item["supports"]

                    titles = sorted({
                        x["title"] for x in supports
                    })

                test = {
                    "index": index,
                    "id": row["_id"],
                    "type": kind,
                    "question": item["question"],
                    "answer": answer,
                    "support_titles": titles,
                    "supports": supports,
                    "approved": False
                }

                validate(test, row, docs)

                tests.append(test)

            require(
                len({
                    norm(t["question"])
                    for t in tests
                }) == 3,
                "Duplicate generated questions"
            )

            return tests

        except (
            ValueError,
            KeyError,
            TypeError,
            RuntimeError
        ) as exc:

            failure = str(exc)

            print(
                f"Q{index} generation attempt "
                f"{attempt + 1}: {failure}",
                flush=True
            )

    raise RuntimeError(
        f"Question generation failed for Q{index}: "
        + failure
    )


def generate(limit):

    rows, order = s8.prepare(limit)

    model = make_model()

    tests = []

    for pos, index in enumerate(order, 1):

        row = rows[index]

        path = (
            OUT / "candidates"
            / f"q{index:03d}.json"
        )

        if path.exists():

            generated = s1.read(path)

        else:

            generated = generate_one(
                model, row, index
            )

            s1.save(path, generated)

        tests.append(original_test(row, index))
        tests.extend(generated)

        print(
            f"{pos}/{limit} Q{index}: "
            f"{len(generated)} new questions",
            flush=True
        )

    target = OUT / "test_questions.json"

    # Preserve manually reviewed questions.
    if target.exists():

        previous = {
            (t["index"], t["type"]): t
            for t in s1.read(target)
        }

        tests = [
            previous.get(
                (t["index"], t["type"]), t
            )
            for t in tests
        ]

    s1.save(target, tests)

    p4.write_csv(
        OUT / "review_questions.csv",
        [{
            **t,
            "support_titles":
                " | ".join(t["support_titles"]),
            "supports":
                json.dumps(
                    t["supports"],
                    ensure_ascii=False
                )
        } for t in tests]
    )

    print(
        f"\nGenerated {len(tests)} evaluation items."
    )

    print(
        "Manual review required:",
        OUT / "test_questions.json"
    )


def review():

    tests = s1.read(
        OUT / "test_questions.json"
    )

    rows = s1.read(s8.DATA)

    for test in tests:

        if test["approved"]:
            continue

        row = rows[test["index"]]

        docs = s1.docs_for(row)

        print("\n" + "=" * 70)
        print("Index:", test["index"])
        print("Type:", test["type"])
        print("Original:", row["question"])
        print("Original answer:", row["answer"])
        print("New question:", test["question"])
        print("Expected answer:", test["answer"])
        print("Supporting titles:", test["support_titles"])

        for title in test["support_titles"]:

            print("\nDOCUMENT:", title)
            print(docs[title])

        for item in test["supports"]:

            print("\nQUOTATION:", item["quote"])

        choice = input(
            "\nApprove [y], reject [n], "
            "leave pending [s], quit [q]: "
        ).strip().lower()

        if choice == "q":
            break

        if choice == "y":

            validate(test, row, docs)

            test["approved"] = True
            test["rejected"] = False

        elif choice == "n":

            test["approved"] = False
            test["rejected"] = True

        s1.save(
            OUT / "test_questions.json",
            tests
        )

    print("\nApproved questions by type:")

    for kind in TYPES:

        print(
            kind,
            sum(
                t["approved"]
                for t in tests
                if t["type"] == kind
            )
        )


def scan_bridges(source, docs, q, cache):

    fingerprint = s2.dbhash(source)

    key = s1.digest([
        fingerprint, docs, q.tolist()
    ])

    if cache.exists():

        result = s1.read(cache)

        require(
            result["key"] == key,
            "Stale bridge cache"
        )

    else:

        proc = subprocess.run(
            [
                sys.executable,
                str(Path(s6.__file__).resolve()),
                "--worker",
                str(source)
            ],
            input=json.dumps({
                "docs": docs,
                "q": q.tolist()
            }),
            text=True,
            capture_output=True,
            cwd=ROOT
        )

        require(
            proc.returncode == 0,
            proc.stderr[-4000:]
        )

        result = json.loads(
            proc.stdout.splitlines()[-1]
        )

        result["key"] = key

        s1.save(cache, result)

    require(
        s2.dbhash(source) == fingerprint,
        "Frozen checkpoint changed"
    )

    return {
        (a, b): (g, w)
        for a, b, g, w in result["pairs"]
    }


def evaluate(limit):

    rows, order = s8.prepare(limit)

    tests = [
        t for t in s1.read(
            OUT / "test_questions.json"
        )
        if t["index"] in order
        and t["approved"]
    ]

    require(
        bool(tests),
        "No approved test questions"
    )

    keys = [
        (t["index"], t["type"])
        for t in tests
    ]

    require(
        len(set(keys)) == len(keys),
        "Duplicate evaluation item"
    )

    for t in tests:

        row = rows[t["index"]]

        validate(t, row, s1.docs_for(row))

    checkpoints = {}

    for i in order:

        ident = rows[i]["_id"]

        checkpoints[ident] = {
            arm: s2.dbhash(
                s8.checkpoint(ident, arm)
            )
            for arm in ("original", "projection")
        }

    manifest = {
        "questions": tests,
        "checkpoints": checkpoints,
        "arms": list(ARMS),
        "gamma": s6.GAMMA,
        "beta": s6.BETA,
        "sources": {
            str(p): s1.sha(p)
            for p in [
                Path(__file__).resolve(),
                Path(s1.__file__).resolve(),
                Path(s2.__file__).resolve(),
                Path(s6.__file__).resolve(),
                Path(s8.__file__).resolve(),
                ROOT / "repro/adapter.py",
                ROOT / "repro/core/embeddings.py",
                s8.CONFIG
            ]
        }
    }

    mf = OUT / "evaluation_manifest.json"

    if mf.exists():

        require(
            s1.read(mf) == manifest,
            "Frozen evaluation inputs changed"
        )

    else:

        s1.save(mf, manifest)

    cfg = load_config(str(s8.CONFIG))

    emb = EmbeddingModel(
        cfg["embedding"]["name"],
        cfg["embedding"]["device"]
    )

    require(
        emb.backend == "nomic",
        "Real Nomic embeddings required"
    )

    model = make_model()

    # Isolate answer caches from Stage 8.
    s8.OUT = OUT / "answer_cache"

    records = []
    audits = []

    doc_cache = {}

    for pos, test in enumerate(tests, 1):

        i = test["index"]
        row = rows[i]
        ident = row["_id"]

        docs = s1.docs_for(row)
        titles = list(docs)

        folder = (
            OUT / "records" / ident / test["type"]
        )

        if ident not in doc_cache:

            vectors = emb.encode([
                "search_document: " + docs[t]
                for t in titles
            ])

            doc_cache[ident] = np.asarray(vectors)

        # Recompute scores for every new question.
        dense_q = np.asarray(
            emb.encode(
                "search_query: " + test["question"]
            )
        ).reshape(-1)

        dense = {
            title: float(
                dense_q @ doc_cache[ident][j]
            )
            for j, title in enumerate(titles)
        }

        # Match Stage 6/8 raw-query memory encoding.
        memory_q = np.asarray(
            emb.encode(test["question"])
        ).reshape(-1)

        pairs = {}

        for arm in ("original", "projection"):

            source = s8.checkpoint(ident, arm)

            require(
                s2.dbhash(source)
                == checkpoints[ident][arm],
                "Source checkpoint changed"
            )

            pairs[arm] = scan_bridges(
                source,
                docs,
                memory_q,
                folder / f"bridges_{arm}.json"
            )

        require(
            {
                k: g
                for k, (g, w) in pairs["original"].items()
            }
            ==
            {
                k: g
                for k, (g, w) in pairs["projection"].items()
            },
            "Graph topology mismatch"
        )

        choices = {
            "dense3": ("dense3", "original"),
            "dense5": ("dense5", "original"),
            "graph3": ("graph3", "original"),
            "graph_memory_original":
                ("graph_memory3", "original"),
            "graph_memory_projection":
                ("graph_memory3", "projection")
        }

        picks = {}

        gold = set(test["support_titles"])

        eval_row = dict(row)

        eval_row["question"] = test["question"]
        eval_row["answer"] = test["answer"]

        # Include question type in answer-cache ID.
        eval_row["_id"] = (
            ident + "_" + test["type"]
        )

        for arm in ARMS:

            ranker, memory = choices[arm]

            chosen = s6.select(
                titles,
                dense,
                {},
                pairs[memory],
                docs,
                ranker
            )

            evidence, included = s1.pack(
                chosen, docs
            )

            picks[arm] = included

            result = s8.evaluate(
                model,
                eval_row,
                evidence
            )

            records.append({
                "index": i,
                "id": ident,
                "type": test["type"],
                "arm": arm,
                "question": test["question"],
                "gold_answer": test["answer"],
                "titles": included,
                "recall":
                    len(gold & set(included))
                    / len(gold),
                "complete":
                    int(gold <= set(included)),
                "docs": len(included),
                **result
            })

        audits.append({
            "index": i,
            "type": test["type"],
            "changed_bridge_scores": sum(
                abs(
                    pairs["original"][k][1]
                    - pairs["projection"][k][1]
                ) > 1e-8
                for k in pairs["original"]
            ),
            "memory_changed_documents": int(
                set(picks["graph3"])
                != set(
                    picks["graph_memory_projection"]
                )
            ),
            "projection_changed_documents": int(
                set(picks["graph_memory_original"])
                != set(
                    picks["graph_memory_projection"]
                )
            )
        })

        s1.save(
            OUT / "partial_predictions.json",
            records
        )

        print(
            f"{pos}/{len(tests)} "
            f"Q{i} {test['type']} completed",
            flush=True
        )

    summary = []
    comparisons = []

    for kind in TYPES:

        subset = [
            r for r in records
            if r["type"] == kind
        ]

        if not subset:
            continue

        for arm in ARMS:

            group = [
                r for r in subset
                if r["arm"] == arm
            ]

            m = lambda key: mean(
                r[key] for r in group
            )

            summary.append({
                "type": kind,
                "arm": arm,
                "n": len(group),
                "semantic_pct": 100 * m("semantic"),
                "em_pct": 100 * m("em"),
                "f1_pct": 100 * m("f1"),
                "support_recall_pct":
                    100 * m("recall"),
                "complete_support_pct":
                    100 * m("complete"),
                "avg_docs": m("docs"),
                "avg_inference_tokens": m("tokens"),
                "invalid_json_calls": sum(
                    r["invalid_json"] for r in group
                )
            })

        by = {
            (r["index"], r["arm"]): r
            for r in subset
        }

        indices = sorted({
            r["index"] for r in subset
        })

        candidate = "graph_memory_projection"

        for reference in ARMS[:-1]:

            x = [
                by[i, reference]
                for i in indices
            ]

            y = [
                by[i, candidate]
                for i in indices
            ]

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

            comparisons.append({
                "type": kind,
                "reference": reference,
                "candidate": candidate,
                "n": len(indices),
                "improved": up,
                "worsened": down,
                "semantic_delta_pp":
                    100 * (up - down) / len(indices),
                "recall_delta_pp":
                    100 * mean(
                        b["recall"] - a["recall"]
                        for a, b in zip(x, y)
                    ),
                "complete_delta_pp":
                    100 * mean(
                        b["complete"] - a["complete"]
                        for a, b in zip(x, y)
                    ),
                "p_exact": p,
                "token_reduction_pct":
                    100 * (
                        1 - sum(
                            r["tokens"] for r in y
                        ) / sum(
                            r["tokens"] for r in x
                        )
                    )
            })

    p4.holm(comparisons)

    for ident, hashes in checkpoints.items():

        for arm, expected in hashes.items():

            require(
                s2.dbhash(
                    s8.checkpoint(ident, arm)
                ) == expected,
                "Final checkpoint checksum failed"
            )

    p4.write_csv(
        OUT / "summary.csv",
        summary
    )

    p4.write_csv(
        OUT / "paired_comparison.csv",
        comparisons
    )

    p4.write_csv(
        OUT / "generalization_audit.csv",
        audits
    )

    s1.save(
        OUT / "predictions.json",
        records
    )

    print("\n===== GENERALIZATION RESULTS =====")
    print((OUT / "summary.csv").read_text())

    print("\n===== PAIRED COMPARISON =====")
    print((OUT / "paired_comparison.csv").read_text())

    print("\nAll checkpoint checksums unchanged.")
    print("STAGE 9 COMPLETE")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=8
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--generate", action="store_true"
    )

    group.add_argument(
        "--review", action="store_true"
    )

    group.add_argument(
        "--evaluate", action="store_true"
    )

    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    lock = (OUT / ".lock").open("a")

    fcntl.flock(
        lock, fcntl.LOCK_EX | fcntl.LOCK_NB
    )

    s6.tests()

    if args.generate:
        generate(args.limit)

    elif args.review:
        review()

    elif args.evaluate:
        evaluate(args.limit)


if __name__ == "__main__":
    main()
