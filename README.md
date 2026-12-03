# ReMindRAG × HotpotQA reproduction

This repository is an instrumented ReMindRAG reproduction for open weight models served through an OpenAI compatible endpoint (Ollama, vLLM, or another local server). It keeps the paper's graph and memory representation while making each experiment arm independently measurable.

## What is implemented

- Entity, anchor, and chunk nodes; entity to anchor relations; anchor to chunk connections; and the contextual anchor backbone used by the upstream implementation.
- 768 dimensional normalized embeddings. By default the harness uses a deterministic 768 dimensional fallback so graph building works offline and does not download a model implicitly. Set `REMINDRAG_USE_LOCAL_EMBEDDING=1` to load the configured Nomic model through `sentence-transformers`.
- Semantic seed selection, bounded graph traversal, memory replay, and the paper's positive and negative edge update equations.
- Independent LLM-only, BM25, dense, full-context, cold graph, and memory graph arms.
- Atomic graph branches, idempotent resume keys, separate dry-run output directories, token and latency logging, and EM/F1 scoring that excludes dry-run and failed records.

The upstream reference used for the integration is `kilgrims/ReMindRAG` commit `9c083f379e237da7a560ce5ab5fb70b0294bfb00`.

## Quick start

```bash
cd /home/student/Dhara-Mtech/My_Projects/ReMindRAG
source .venv/bin/activate
pip install pyyaml openai numpy
PYTHONPATH=. python -m repro.scripts.prepare_data --config repro/configs/hotpot.yaml
PYTHONPATH=. python -m repro.scripts.build_graphs --config repro/configs/hotpot.yaml --split pilot
PYTHONPATH=. python -m repro.scripts.run_experiment --config repro/configs/hotpot.yaml --split pilot --arm Cold --dry-run
PYTHONPATH=. python -m repro.scripts.score --config repro/configs/hotpot.yaml --split pilot
PYTHONPATH=. python -m repro.scripts.report --config repro/configs/hotpot.yaml --split pilot
```

For real generation, start Ollama or vLLM and run without `--dry-run`. Set `model.provider: ollama` when using Ollama. The adapter does not send vLLM-only reasoning fields to Ollama.

```bash
PYTHONPATH=. python -m repro.scripts.run_experiment --config repro/configs/hotpot.yaml --split pilot --arm Memory --rounds 3 --resume
```

Build pristine graphs once per config. Every run copies its own branch under `artifacts/graphs/<graph_key>/branches/`; memory updates never modify `pristine/`. Use a new run directory for each arm and model configuration.

## EA-ReMindRAG Research Extension

This project presents a methodological reproduction and empirical
extension of ReMindRAG using local open-weight models.

### Research Contributions

- Local-model reproduction of ReMindRAG.
- Analysis of directional memory reinforcement.
- Projection-based negative reinforcement correction.
- Complementary graph-aware document retrieval.
- Ablation, generalization and sensitivity experiments.
- Accuracy-efficiency trade-off analysis.

### Models and Dataset

- LLM: Qwen3-14B through Ollama
- Embedding: nomic-embed-text-v2-moe
- Dataset: HotpotQA

### Final Independent Benchmark

Evaluated on 99 of 100 independently sampled questions.

| Method | Semantic Accuracy | Average Inference Tokens |
|---|---:|---:|
| Dense3 | 56.57% | 618.61 |
| Dense5 | 58.59% | 883.17 |
| Full Context | 53.54% | 1645.80 |
| Graph3 | 58.59% | 616.77 |
| ReMindRAG R2 | 70.71% | 9024.63 |
| Graph Memory Original | 59.60% | 614.95 |
| EA-ReMindRAG | 59.60% | 616.35 |

EA-ReMindRAG reduces recorded inference token consumption by
93.17% relative to reproduced ReMindRAG, with an observed
accuracy reduction of 11.11 percentage points.

No statistically significant accuracy superiority was established.

### Experimental Results

Final results, paired statistical comparisons, bridge audits
and sensitivity analyses are available in results/final_n99/.

### Upstream Reference

Original ReMindRAG implementation:
https://github.com/kilgrims/ReMindRAG

The upstream implementation is not redistributed in this repository.
Local reference setup and modification instructions are required
to reproduce the complete pipeline.

### Limitations

- One question was excluded following repeated extraction failures.
- Implementation robustness patches were introduced during evaluation.
- Semantic evaluation uses the same local language model.
- Failed generation attempts are excluded from recorded token totals.
- Graph construction and memory training incur substantial setup costs.

### Project Status

Experimental evaluation completed.
Research manuscript under preparation.

