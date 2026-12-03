from __future__ import annotations
from pathlib import Path

from structvqa.__main__ import run_generate
from structvqa.eval.grader import grade_prediction
from structvqa.eval.report import build_html_report
from structvqa.eval.runner import run_evaluation
from structvqa.schemas import VisualTask


def test_grader_normalization_and_failure_taxonomy():
    task = VisualTask(
        task_id="t1",
        family="challan_audit",
        subtype="escrow_hold_inr",
        seed=1,
        difficulty="medium",
        image_path="x.png",
        question="Q",
        answer_type="integer",
        ground_truth="19500",
        tolerance=0.0,
    )
    ok, ext, ftype = grade_prediction(task, "Step 1...\nFINAL_ANSWER: INR 19,500")
    assert ok and ext == "19500" and ftype is None

    ok2, ext2, ftype2 = grade_prediction(task, "FINAL_ANSWER: 15000")
    assert not ok2 and ext2 == "15000" and ftype2 == "CROSS_PANEL_ARITHMETIC_ERROR"


def test_offline_eval_and_html_report_generation(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    assert run_generate(seed=300, count=8, out_root=out_dir) == 0
    records, summary = run_evaluation(
        out_dir, ["mock:perfect", "blind:mock-random"], delay_sec=0.0
    )
    assert len(records) == 16
    assert summary["summary_by_model"]["mock:perfect"]["accuracy_pct"] == 100.0
    assert summary["summary_by_model"]["blind:mock-random"]["accuracy_pct"] < 50.0

    html_path = build_html_report(out_dir, tmp_path / "explorer.html")
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "StructVQA Factory" in content
    assert "data:image/png;base64," in content
