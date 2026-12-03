# StructVQA Factory — Parametric AEC Visual Benchmark Pipeline

**Innodata AI Hackathon 2026 · Track 2 (Visual Problem & Model Evaluation)**

`structvqa-factory` is a repeatable, Docker-ready Python pipeline that programmatically generates **visually grounded Architecture, Engineering, and Construction (AEC) reasoning tasks** from formal scene graphs, verifies every artifact through **5 offline validation gates + 20-mutant mutation testing**, and benchmarks multimodal Vision-Language Models (VLMs) with automated failure-mode classification.

## Key Highlights

- **Zero Hallucinated Ground Truth:** Every image and answer is derived deterministically from `scene_graph.json` and independently re-verified.
- **4 Distinct Visual Families · 13 Reasoning Subtypes:** `architectural_floorplan`, `rebar_section`, `scurve_chart`, and `challan_audit`.
- **5-Gate Validation + 100% Mutation Kill Rate:** `20/20` (`100.0%`) deliberately corrupted mutants killed across all 4 families.
- **Interactive Offline Explorer:** Self-contained HTML inspector at `reports/benchmark_explorer.html`.

## Live Benchmark Snapshot (24 Validated Tasks)

| Model | Overall | Avg Latency | Architectural Floorplan | Challan Audit | Rebar Section | Scurve Chart | Easy | Medium | Hard | Failure Taxonomy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `blind:gemini-3.1-flash-lite` | **12.5%** (3/24) | 30010 ms | 0.0% | 16.7% | 16.7% | 16.7% | 25.0% | 12.5% | 0.0% | `CROSS_PANEL_ARITHMETIC_ERROR` (7), `CHART_GRID_READING_ERROR` (5), `SPATIAL_GRAPH_ERROR` (3), `VISUAL_COUNTING_ERROR` (3), `SPEC_RULE_GROUNDING_ERROR` (3) |
| `gemini:gemini-3.1-flash-lite` | **91.7%** (22/24) | 10106 ms | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% | 87.5% | 87.5% | `SPATIAL_GRAPH_ERROR` (2) |
| `gemini:gemini-3.5-flash-lite` | **79.2%** (19/24) | 2548 ms | 50.0% | 66.7% | 100.0% | 100.0% | 100.0% | 62.5% | 75.0% | `SPATIAL_GRAPH_ERROR` (3), `CROSS_PANEL_ARITHMETIC_ERROR` (2) |

## Quick Start (Local Python 3.11+)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate & validate 24 fresh tasks with any seed
PYTHONPATH=src python -m structvqa generate --seed 100 --count 24 --out outputs

# 2. Run offline validation, repeatability & 20-mutant test suite
PYTHONPATH=src pytest -v tests/

# 3. Build offline interactive HTML explorer
PYTHONPATH=src python -m structvqa report --out outputs --report reports/benchmark_explorer.html
```

## Standardized Docker Execution (Offline)

```bash
docker build -t structvqa-factory .
docker run --rm structvqa-factory
docker run --rm structvqa-factory pytest -v tests/
```
