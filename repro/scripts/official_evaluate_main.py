import json
import csv
import numpy as np
from pathlib import Path

from ReMindRag.llms.ollama_api import OllamaAgent
from repro.scripts.compare import exact_match, f1_score

BASE = Path("artifacts/official_experiments_v1/main_independent")

rows = json.loads(
    Path("artifacts/data/prepared/main_independent.json").read_text()
)

agent = OllamaAgent(
    max_tokens=256,
    log_path="artifacts/logs/official_main_evaluation.jsonl"
)

cache = {}
records = []

print("Starting official main evaluation...", flush=True)

for index, row in enumerate(rows):

    for rnd in range(2):

        path = BASE / row["_id"] / f"test_R{rnd}.json"

        if not path.exists():
            print("Missing:", path)
            continue

        d = json.loads(path.read_text())

        question = row["question"]
        gold = row["answer"]
        prediction = d["answer"]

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
                extracted,
                judgment,
                semantic
            )

        extracted, judgment, semantic = cache[key]

        records.append({
            "index": index,
            "id": row["_id"],
            "round": rnd,
            "question": question,
            "ground_truth": gold,
            "raw_answer": prediction,
            "extracted_answer": extracted,
            "raw_em": d["em"],
            "raw_f1": d["f1"],
            "extracted_em": exact_match(extracted, gold),
            "extracted_f1": f1_score(extracted, gold),
            "judge_output": judgment,
            "semantic_correct": semantic,
            "inference_tokens": d["statistics"]["total_tokens"]
        })

        print(
            f"Q{index} R{rnd}: "
            f"Extracted={extracted!r} | "
            f"Gold={gold!r} | "
            f"Semantic={judgment}",
            flush=True
        )

print("\n===== OFFICIAL EVALUATION RESULTS =====")

print(
    f"{'Round':<7}"
    f"{'N':>5}"
    f"{'Raw EM':>10}"
    f"{'Raw F1':>10}"
    f"{'Ext EM':>10}"
    f"{'Ext F1':>10}"
    f"{'Semantic':>12}"
    f"{'Invalid':>9}"
)

summary = []

for rnd in range(2):

    subset = [
        d for d in records
        if d["round"] == rnd
    ]

    if not subset:
        continue

    valid = [
        d["semantic_correct"]
        for d in subset
        if d["semantic_correct"] is not None
    ]

    result = {
        "round": rnd,
        "n": len(subset),
        "raw_em": float(np.mean([
            d["raw_em"] for d in subset
        ]) * 100),
        "raw_f1": float(np.mean([
            d["raw_f1"] for d in subset
        ]) * 100),
        "extracted_em": float(np.mean([
            d["extracted_em"] for d in subset
        ]) * 100),
        "extracted_f1": float(np.mean([
            d["extracted_f1"] for d in subset
        ]) * 100),
        "semantic_accuracy": (
            float(np.mean(valid) * 100)
            if valid else None
        ),
        "invalid_judgments": len(subset) - len(valid)
    }

    summary.append(result)

    sem = result["semantic_accuracy"]

    sem_text = (
        f"{sem:.2f}" if sem is not None
        else "N/A"
    )

    print(
        f"R{rnd:<6}"
        f"{result['n']:>5}"
        f"{result['raw_em']:>10.2f}"
        f"{result['raw_f1']:>10.2f}"
        f"{result['extracted_em']:>10.2f}"
        f"{result['extracted_f1']:>10.2f}"
        f"{sem_text:>12}"
        f"{result['invalid_judgments']:>9}"
    )

assert len(records) == 200, (
    f"Expected 200 predictions, got {len(records)}"
)

out = BASE / "evaluation"
out.mkdir(exist_ok=True)

(out / "predictions.json").write_text(
    json.dumps(records, indent=2)
)

(out / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

with (out / "summary.csv").open("w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(summary[0])
    )

    writer.writeheader()
    writer.writerows(summary)

stats = agent.statistics()

(out / "evaluation_statistics.json").write_text(
    json.dumps(stats, indent=2)
)

print("\nEvaluation overhead:", stats)
print("Unique predictions evaluated:", len(cache))
print("Saved evaluation:", out)
print("OFFICIAL EVALUATION: COMPLETED")
