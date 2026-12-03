import json
import numpy as np
from pathlib import Path

from ReMindRag.llms.ollama_api import OllamaAgent
from repro.scripts.compare import exact_match, f1_score

BASE = Path(
    "artifacts/memory_experiments_v1/"
    "adb2dcabbcfc2ae55d2bd17199d0c610031a7c2cb6af24a061877f37d65763c5"
    "/main_independent/baselines"
)

OUT = Path("artifacts/baseline_evaluation/main_independent")
OUT.mkdir(parents=True, exist_ok=True)

agent = OllamaAgent(
    max_tokens=256,
    log_path="artifacts/logs/main_baseline_evaluation.jsonl"
)

records = []
cache = {}

for method in ["LLM", "BM25", "Dense", "FullContext"]:

    files = sorted((BASE / method / "k5").glob("*.json"))

    assert len(files) == 100, (
        f"{method}: Expected 100 files, found {len(files)}"
    )

    for path in files:

        d = json.loads(path.read_text())

        assert d["status"] == "ok"

        question = d["question"]
        prediction = d["answer"]
        gold = d["ground_truth"]

        key = (question, prediction, gold)

        if key not in cache:

            extraction_prompt = f"""
Extract only the answer to the question from
the original response.

Do not add new information or correct the answer.
Return only the shortest answer contained in
the original response.

Question: {question}
Original response: {prediction}
Answer:
"""

            extracted = agent.generate_response(
                "",
                [{
                    "role": "user",
                    "content": extraction_prompt
                }]
            ).strip()

            judge_prompt = f"""
Determine whether the predicted answer and
ground truth answer are semantically equivalent.

Question: {question}
Ground truth: {gold}
Predicted answer: {extracted}

Output only True or False.
"""

            judgment = agent.generate_response(
                "",
                [{
                    "role": "user",
                    "content": judge_prompt
                }]
            ).strip()

            normalized = judgment.lower().rstrip(".")

            semantic = (
                1 if normalized == "true"
                else 0 if normalized == "false"
                else None
            )

            cache[key] = (
                extracted, judgment, semantic
            )

        extracted, judgment, semantic = cache[key]

        records.append({
            "id": d["id"],
            "method": method,
            "question": question,
            "ground_truth": gold,
            "raw_answer": prediction,
            "extracted_answer": extracted,
            "raw_em": exact_match(prediction, gold),
            "raw_f1": f1_score(prediction, gold),
            "extracted_em": exact_match(extracted, gold),
            "extracted_f1": f1_score(extracted, gold),
            "judge_output": judgment,
            "semantic_correct": semantic,
            "tokens": d["query_total_tokens"],
            "retrieved_chunks": d["retrieved_chunks"]
        })

        print(
            method,
            "| Extracted:", extracted,
            "| Gold:", gold,
            "| Semantic:", judgment,
            flush=True
        )

assert len(records) == 400

summary = []

print("\n===== FAIR BASELINE EVALUATION =====")

print(
    f"{'Method':<14}"
    f"{'Raw EM':>9}"
    f"{'Raw F1':>9}"
    f"{'Ext EM':>9}"
    f"{'Ext F1':>9}"
    f"{'Semantic':>11}"
    f"{'Tokens':>12}"
    f"{'Invalid':>9}"
)

for method in ["LLM", "BM25", "Dense", "FullContext"]:

    group = [
        d for d in records
        if d["method"] == method
    ]

    valid = [
        d["semantic_correct"] for d in group
        if d["semantic_correct"] is not None
    ]

    result = {
        "method": method,
        "n": len(group),
        "raw_em": float(np.mean([
            d["raw_em"] for d in group
        ]) * 100),
        "raw_f1": float(np.mean([
            d["raw_f1"] for d in group
        ]) * 100),
        "extracted_em": float(np.mean([
            d["extracted_em"] for d in group
        ]) * 100),
        "extracted_f1": float(np.mean([
            d["extracted_f1"] for d in group
        ]) * 100),
        "semantic_accuracy": (
            float(np.mean(valid)*100)
            if valid else None
        ),
        "avg_tokens": float(np.mean([
            d["tokens"] for d in group
        ])),
        "invalid": len(group)-len(valid)
    }

    summary.append(result)

    sem = result["semantic_accuracy"]
    sem_text = f"{sem:.2f}" if sem is not None else "N/A"

    print(
        f"{method:<14}"
        f"{result['raw_em']:>9.2f}"
        f"{result['raw_f1']:>9.2f}"
        f"{result['extracted_em']:>9.2f}"
        f"{result['extracted_f1']:>9.2f}"
        f"{sem_text:>11}"
        f"{result['avg_tokens']:>12.2f}"
        f"{result['invalid']:>9}"
    )

(OUT / "predictions.json").write_text(
    json.dumps(records, indent=2)
)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

(OUT / "evaluation_statistics.json").write_text(
    json.dumps(agent.statistics(), indent=2)
)

print("\nEvaluation overhead:", agent.statistics())
print("Saved:", OUT)
print("BASELINE EVALUATION: COMPLETED")
