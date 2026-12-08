from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st
import streamlit.components.v1 as components

from structvqa.generators.registry import FAMILY_REGISTRY, solve_by_family
from structvqa.validators.gates import validate_task

st.set_page_config(
    page_title="StructVQA Factory — Live Visual Task Generator",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
      .gate-pass {
        border: 1px solid #1f5135; background: #0f2419; color: #7ef2b1;
        padding: 0.55rem 0.8rem; border-radius: 6px; margin-bottom: 0.45rem;
        font-family: monospace; font-size: 0.85rem;
      }
      .gate-fail {
        border: 1px solid #6b1d1d; background: #261010; color: #ff8a8a;
        padding: 0.55rem 0.8rem; border-radius: 6px; margin-bottom: 0.45rem;
        font-family: monospace; font-size: 0.85rem;
      }
      .mono-box {
        border: 1px solid #262c36; background: #11151c;
        padding: 0.9rem 1rem; border-radius: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def generate_live_sample(family: str, subtype: str, difficulty: str, seed: int) -> dict:
    _, gen_fn, _ = FAMILY_REGISTRY[family]
    with tempfile.TemporaryDirectory() as tmp:
        task_dir = Path(tmp) / f"live_{family}_{subtype}_s{seed}"
        task, scene = gen_fn(seed, task_dir, subtype, difficulty)
        gates = validate_task(task, scene)
        gt_recomputed, trace = solve_by_family(scene, subtype)
        img_bytes = Path(task.image_path).read_bytes()

    task_dict = task.model_dump()
    scene_dict = scene.model_dump()
    prompt_text = (
        task_dict.get("question")
        or task_dict.get("prompt")
        or task_dict.get("query")
        or "See task.json for full prompt specification."
    )
    return {
        "task_id": task.task_id,
        "family": task.family,
        "subtype": task.subtype,
        "difficulty": task.difficulty,
        "seed": task.seed,
        "ground_truth": str(task.ground_truth),
        "recomputed_gt": str(gt_recomputed),
        "answer_type": str(task.answer_type),
        "prompt": str(prompt_text),
        "trace": list(trace),
        "gates": [{"gate": g.gate, "passed": g.passed, "detail": g.detail} for g in gates],
        "all_passed": all(g.passed for g in gates),
        "img_bytes": img_bytes,
        "task_json": json.dumps(task_dict, indent=2),
        "scene_json": json.dumps(scene_dict, indent=2),
    }


st.title("StructVQA Factory")
st.caption(
    "Quadillar ConTech • Innodata AI Hackathon 2026 (Track 2: Visual Task Factory) • "
    "Seeded Parametric Scene Graphs + Independent Symbolic/BFS Solvers + 5 Offline Validation Gates"
)

tab_live, tab_explorer, tab_verify = st.tabs(
    ["Live Task Factory", "Benchmark Explorer (VLM Eval)", "Offline Verification & Mutants"]
)

# ---------------- TAB 1: LIVE TASK FACTORY ----------------
with tab_live:
    if "live_seed" not in st.session_state:
        st.session_state["live_seed"] = 2026

    c1, c2, c3, c4, c5 = st.columns([2.2, 2.6, 1.3, 1.4, 1.2])
    families = list(FAMILY_REGISTRY.keys())
    with c1:
        family = st.selectbox("Audit Family", families, index=0)
    subtypes = FAMILY_REGISTRY[family][0]
    with c2:
        subtype = st.selectbox("Task Variant / Subtype", subtypes, index=0)
    with c3:
        difficulty = st.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
    with c4:
        seed = st.number_input("Seed", min_value=0, max_value=999999, value=int(st.session_state["live_seed"]), step=1)
        st.session_state["live_seed"] = int(seed)
    with c5:
        st.write("")
        st.write("")
        if st.button("Random Seed", use_container_width=True):
            st.session_state["live_seed"] = random.randint(1000, 99999)
            st.rerun()

    sample = generate_live_sample(family, subtype, difficulty, int(st.session_state["live_seed"]))

    left, right = st.columns([1.45, 1.0], gap="large")
    with left:
        st.image(sample["img_bytes"], caption=f"{sample['task_id']}  |  seed={sample['seed']}  |  {sample['difficulty']}", use_container_width=True)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Rendered PNG",
                data=sample["img_bytes"],
                file_name=f"{sample['task_id']}.png",
                mime="image/png",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download Task + Ground Truth JSON",
                data=sample["task_json"],
                file_name=f"{sample['task_id']}.json",
                mime="application/json",
                use_container_width=True,
            )

    with right:
        st.subheader("Generated Prompt")
        st.markdown(f"<div class='mono-box'>{sample['prompt']}</div>", unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Ground Truth", sample["ground_truth"])
        m2.metric("Answer Type", sample["answer_type"])
        passed_cnt = sum(1 for g in sample["gates"] if g["passed"])
        m3.metric("Validation Gates", f"{passed_cnt}/{len(sample['gates'])} PASS")

        st.subheader("5 Automated Validation Gates")
        for g in sample["gates"]:
            css = "gate-pass" if g["passed"] else "gate-fail"
            badge = "PASS" if g["passed"] else "FAIL"
            st.markdown(f"<div class='{css}'>[{badge}] <b>{g['gate']}</b> — {g['detail']}</div>", unsafe_allow_html=True)

        with st.expander("Independent Symbolic / BFS Solver Trace", expanded=True):
            if sample["trace"]:
                for idx, step in enumerate(sample["trace"], 1):
                    st.markdown(f"**{idx}.** {step}")
            else:
                st.write(f"Recomputed Ground Truth: `{sample['recomputed_gt']}`")

        with st.expander("Inspect Scene Graph JSON (Single Source of Truth)"):
            st.code(sample["scene_json"], language="json")

        with st.expander("Inspect Task Specification JSON"):
            st.code(sample["task_json"], language="json")

    st.divider()
    if st.button("Verify Seed Determinism Live (Generate Same Seed Twice & Compare)"):
        s_a = generate_live_sample(family, subtype, difficulty, int(st.session_state["live_seed"]))
        s_b = generate_live_sample(family, subtype, difficulty, int(st.session_state["live_seed"]))
        gt_match = s_a["ground_truth"] == s_b["ground_truth"]
        scene_match = s_a["scene_json"] == s_b["scene_json"]
        if gt_match and scene_match:
            st.success(
                f"Deterministic match confirmed for seed={s_a['seed']}: identical SceneGraph JSON and Ground Truth ({s_a['ground_truth']})."
            )
        else:
            st.error("Determinism mismatch detected!")

# ---------------- TAB 2: BENCHMARK EXPLORER ----------------
with tab_explorer:
    eval_summary_path = ROOT / "outputs" / "eval_summary.json"
    if eval_summary_path.exists():
        st.subheader("Published 24-Task VLM Evaluation Summary")
        summary_data = json.loads(eval_summary_path.read_text(encoding="utf-8"))
        if isinstance(summary_data, dict):
            cols = st.columns(min(4, max(1, len(summary_data))))
            for idx, (model_name, stats) in enumerate(summary_data.items()):
                if isinstance(stats, dict) and "accuracy" in stats:
                    acc = stats["accuracy"]
                    acc_str = f"{acc * 100:.1f}%" if acc <= 1.0 else f"{acc:.1f}%"
                    cols[idx % len(cols)].metric(model_name, acc_str, f"{stats.get('correct', '?')}/{stats.get('total', '?')}")
        with st.expander("Raw eval_summary.json"):
            st.json(summary_data)

    html_path = ROOT / "reports" / "benchmark_explorer.html"
    if html_path.exists():
        st.subheader("Interactive Benchmark Explorer")
        components.html(html_path.read_text(encoding="utf-8"), height=960, scrolling=True)
    else:
        st.info("reports/benchmark_explorer.html not found in this deployment.")

# ---------------- TAB 3: OFFLINE VERIFICATION & MUTANTS ----------------
with tab_verify:
    st.subheader("Offline Docker Verification & 20-Mutant Regression Suite")
    c_left, c_right = st.columns(2)
    mut_path = ROOT / "validation_evidence" / "mutation_report.json"
    pytest_path = ROOT / "validation_evidence" / "pytest_log.txt"

    with c_left:
        st.markdown("#### Mutation Kill Report")
        if mut_path.exists():
            st.json(json.loads(mut_path.read_text(encoding="utf-8")))
        else:
            st.info("validation_evidence/mutation_report.json not found.")

    with c_right:
        st.markdown("#### Offline Pytest Log (`docker run --network none`)")
        if pytest_path.exists():
            st.code(pytest_path.read_text(encoding="utf-8"), language="text")
        else:
            st.info("validation_evidence/pytest_log.txt not found.")
