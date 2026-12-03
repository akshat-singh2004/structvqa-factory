from __future__ import annotations
import json
from pathlib import Path

FENCE = chr(96) * 3


def _fmt_table_rows(summary: dict, families: list[str]) -> str:
    rows = []
    for m in summary.get("models_evaluated", []):
        st = summary["summary_by_model"][m]
        fam_vals = " | ".join(
            f"{st['by_family'].get(f, {}).get('accuracy_pct', 0.0):.1f}%"
            for f in families
        )
        diff_vals = " | ".join(
            f"{st['by_difficulty'].get(d, {}).get('accuracy_pct', 0.0):.1f}%"
            for d in ("easy", "medium", "hard")
        )
        fails = ", ".join(f"`{k}` ({v})" for k, v in st.get("failure_taxonomy", {}).items()) or "None"
        rows.append(
            f"| `{m}` | **{st['accuracy_pct']:.1f}%** ({st['correct']}/{st['total']}) | {st['avg_latency_ms']:.0f} ms | {fam_vals} | {diff_vals} | {fails} |"
        )
    return "\n".join(rows)


def generate_docs() -> None:
    manifest = json.loads(Path("outputs/manifest.json").read_text(encoding="utf-8"))
    summary = json.loads(Path("outputs/eval_summary.json").read_text(encoding="utf-8"))
    results = json.loads(Path("outputs/eval_results.json").read_text(encoding="utf-8"))
    mut = json.loads(Path("validation_evidence/mutation_report.json").read_text(encoding="utf-8"))

    families = sorted({m["family"] for m in manifest})
    fam_headers = " | ".join(f.replace("_", " ").title() for f in families)
    fam_sep = " | ".join(":---:" for _ in families)
    table_rows = _fmt_table_rows(summary, families)
    models_list_md = ", ".join(f"`{m}`" for m in summary.get("models_evaluated", []))

    vision_failures = [
        r for r in results
        if not r["correct"] and not r["model"].startswith("blind")
    ]
    fail_lines = [
        f"- **`{f['task_id']}`** (`{f['difficulty']}`, `{f['model']}`): Ground Truth = `{f['ground_truth']}`, Predicted = `{f['extracted_answer']}`, Failure Type = `{f['failure_type']}`."
        for f in vision_failures[:10]
    ]
    fail_block = "\n".join(fail_lines) if fail_lines else "- No vision failures recorded in this batch."

    readme = (
        f"# StructVQA Factory — Parametric AEC Visual Benchmark Pipeline\n\n"
        f"**Innodata AI Hackathon 2026 · Track 2 (Visual Problem & Model Evaluation)**\n\n"
        f"`structvqa-factory` is a repeatable, Docker-ready Python pipeline that programmatically generates "
        f"**visually grounded Architecture, Engineering, and Construction (AEC) reasoning tasks** from formal scene graphs, "
        f"verifies every artifact through **5 offline validation gates + 20-mutant mutation testing**, and benchmarks "
        f"multimodal Vision-Language Models (VLMs) with automated failure-mode classification.\n\n"
        f"## Key Highlights\n\n"
        f"- **Zero Hallucinated Ground Truth:** Every image and answer is derived deterministically from `scene_graph.json` and independently re-verified.\n"
        f"- **4 Distinct Visual Families · 13 Reasoning Subtypes:** `architectural_floorplan`, `rebar_section`, `scurve_chart`, and `challan_audit`.\n"
        f"- **5-Gate Validation + 100% Mutation Kill Rate:** `{mut['killed']}/{mut['total_mutants']}` (`{mut['kill_rate_pct']}%`) deliberately corrupted mutants killed across all 4 families.\n"
        f"- **Interactive Offline Explorer:** Self-contained HTML inspector at `reports/benchmark_explorer.html`.\n\n"
        f"## Live Benchmark Snapshot ({len(manifest)} Validated Tasks)\n\n"
        f"| Model | Overall | Avg Latency | {fam_headers} | Easy | Medium | Hard | Failure Taxonomy |\n"
        f"| :--- | :---: | :---: | {fam_sep} | :---: | :---: | :---: | :--- |\n"
        f"{table_rows}\n\n"
        f"## Quick Start (Local Python 3.11+)\n\n"
        f"{FENCE}bash\n"
        f"python -m venv .venv\n"
        f"source .venv/bin/activate\n"
        f"pip install -r requirements.txt\n\n"
        f"# 1. Generate & validate 24 fresh tasks with any seed\n"
        f"PYTHONPATH=src python -m structvqa generate --seed 100 --count 24 --out outputs\n\n"
        f"# 2. Run offline validation, repeatability & 20-mutant test suite\n"
        f"PYTHONPATH=src pytest -v tests/\n\n"
        f"# 3. Build offline interactive HTML explorer\n"
        f"PYTHONPATH=src python -m structvqa report --out outputs --report reports/benchmark_explorer.html\n"
        f"{FENCE}\n\n"
        f"## Standardized Docker Execution (Offline)\n\n"
        f"{FENCE}bash\n"
        f"docker build -t structvqa-factory .\n"
        f"docker run --rm structvqa-factory\n"
        f"docker run --rm structvqa-factory pytest -v tests/\n"
        f"{FENCE}\n"
    )

    tech = (
        f"# Technical Explanation — StructVQA Factory\n\n"
        f"## 1. Problem Motivation & Practical Impact\n\n"
        f"AEC governance relies on verifying floorplans, rebar cross-sections, schedule S-curves, and weighbridge challans before releasing construction escrow payouts. "
        f"Frontier VLMs frequently shortcut wall topology, miscount bars, or drop multi-step arithmetic. **StructVQA Factory** decouples parametric scene synthesis from rendering and symbolic verification to evaluate these exact failure modes without static dataset leakage.\n\n"
        f"## 2. System Architecture & Visual Grounding\n\n"
        f"1. **Scene-Graph-First Synthesis:** Seeded generators construct a Pydantic `SceneGraph`, render a high-DPI `matplotlib` diagram, and compute ground truth via an independent symbolic solver (`solve_by_family`).\n"
        f"2. **100% Self-Contained Visual Rules:** Every required threshold and constant (minimum clear width, clear cover, pi = 3.1416, concrete density 2400 kg/m^3, CPWD Clause 42 penalty) is printed inside the image title block.\n"
        f"3. **Resilient Multi-Provider Runner:** Supports exponential backoff, incremental JSON checkpointing, and additive evaluation across Gemini, Blind Text-Only baselines, AWS Bedrock, OpenAI, OpenRouter, NVIDIA NIM, and Groq.\n\n"
        f"## 3. Validation Gates & Mutation Testing Evidence\n\n"
        f"- **5 Offline Gates:** `image_artifact`, `legibility_no_overlap`, `visual_grounding`, `no_prompt_leakage`, and `programmatic_ground_truth`.\n"
        f"- **Mutation Suite (`validation_evidence/mutation_report.json`):** `{mut['killed']}/{mut['total_mutants']}` (`{mut['kill_rate_pct']}%`) killed across all `{mut['families_tested']}` families.\n"
        f"- **Coverage:** 39 family x subtype x difficulty combinations verified offline in `tests/test_mutations.py`.\n\n"
        f"## 4. Model Evaluation Findings ({len(manifest)} Tasks)\n\n"
        f"| Model | Overall | Avg Latency | {fam_headers} | Easy | Medium | Hard | Failure Taxonomy |\n"
        f"| :--- | :---: | :---: | {fam_sep} | :---: | :---: | :---: | :--- |\n"
        f"{table_rows}\n\n"
        f"### Concrete Vision Failure Cases\n\n"
        f"{fail_block}\n\n"
        f"## 5. Declared Tools & Models\n\n"
        f"- **Stack:** Python 3.11, Matplotlib (`Agg`), Pillow, Pydantic v2, Pytest, Docker (`python:3.11-slim`).\n"
        f"- **Models Evaluated:** {models_list_md}.\n"
        f"- **Development Tools:** AI coding assistants (Gemini / Antigravity IDE) were used for scaffolding, test automation, and documentation; all generators, solvers, mutation tests, and evaluations were executed and verified locally.\n"
    )

    Path("README.md").write_text(readme, encoding="utf-8")
    Path("TECHNICAL_EXPLANATION.md").write_text(tech, encoding="utf-8")
    print("[GENERATED] README.md and TECHNICAL_EXPLANATION.md synced to live eval_summary.json")


if __name__ == "__main__":
    generate_docs()
