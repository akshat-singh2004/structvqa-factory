from __future__ import annotations
import base64
import html
import json
from pathlib import Path
from typing import Any, Dict, List


def _img_data_uri(img_path: Path) -> str:
    if not img_path.exists():
        return ""
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html_report(
    out_root: Path,
    report_path: Path,
    mutation_report_path: Path = Path("validation_evidence/mutation_report.json"),
    embed_images: bool = True,
) -> Path:
    manifest_path = out_root / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Missing {manifest_path}. Run `python -m structvqa generate` first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    eval_results_path = out_root / "eval_results.json"
    eval_summary_path = out_root / "eval_summary.json"
    eval_results: List[Dict[str, Any]] = (
        json.loads(eval_results_path.read_text(encoding="utf-8"))
        if eval_results_path.exists()
        else []
    )
    eval_summary: Dict[str, Any] = (
        json.loads(eval_summary_path.read_text(encoding="utf-8"))
        if eval_summary_path.exists()
        else {"models_evaluated": [], "summary_by_model": {}}
    )
    mutation_data: Dict[str, Any] = (
        json.loads(mutation_report_path.read_text(encoding="utf-8"))
        if mutation_report_path.exists()
        else {}
    )

    eval_by_task: Dict[str, List[Dict[str, Any]]] = {}
    for rec in eval_results:
        eval_by_task.setdefault(rec["task_id"], []).append(rec)

    enriched_tasks: List[Dict[str, Any]] = []
    passed_gates_count = 0
    for item in manifest:
        tdir = Path(item["dir"])
        task = json.loads((tdir / "task.json").read_text(encoding="utf-8"))
        val = json.loads((tdir / "validation.json").read_text(encoding="utf-8"))
        if val.get("passed"):
            passed_gates_count += 1
        img_file = Path(task["image_path"])
        enriched_tasks.append(
            {
                "task": task,
                "validation": val,
                "img_src": _img_data_uri(img_file) if embed_images else str(img_file),
                "evals": eval_by_task.get(task["task_id"], []),
            }
        )

    families = sorted({e["task"]["family"] for e in enriched_tasks})
    models = eval_summary.get("models_evaluated", [])
    summary_by_model = eval_summary.get("summary_by_model", {})

    # Build Model Summary Table Rows
    model_rows_html = []
    for m in models:
        st = summary_by_model[m]
        fam_cells = "".join(
            f"<td>{st['by_family'].get(f, {}).get('accuracy_pct', 0.0):.1f}%</td>"
            for f in families
        )
        diff_cells = "".join(
            f"<td>{st['by_difficulty'].get(d, {}).get('accuracy_pct', 0.0):.1f}%</td>"
            for d in ("easy", "medium", "hard")
        )
        fail_str = ", ".join(f"{k}: {v}" for k, v in st.get("failure_taxonomy", {}).items()) or "None"
        model_rows_html.append(
            f"<tr><td><strong>{html.escape(m)}</strong></td>"
            f"<td><strong>{st['accuracy_pct']:.1f}%</strong> ({st['correct']}/{st['total']})</td>"
            f"{fam_cells}{diff_cells}"
            f"<td class='mono small'>{html.escape(fail_str)}</td></tr>"
        )

    # Build Task Cards
    cards_html = []
    for entry in enriched_tasks:
        t = entry["task"]
        v = entry["validation"]
        evs = entry["evals"]
        gate_badges = "".join(
            f"<span class='badge {'pass' if g['passed'] else 'fail'}'>{html.escape(g['gate'])}</span>"
            for g in v.get("gates", [])
        )
        steps_li = "".join(f"<li>{html.escape(s)}</li>" for s in t.get("reasoning_steps", []))
        eval_rows = ""
        if evs:
            ev_items = []
            for r in evs:
                cls = "pass" if r["correct"] else "fail"
                ft = f" · {r['failure_type']}" if r.get("failure_type") else ""
                ev_items.append(
                    f"<div class='eval-row {cls}'>"
                    f"<span class='mono'>{html.escape(r['model'])}</span>"
                    f"<span>Pred: <strong>{html.escape(r.get('extracted_answer') or 'ERR')}</strong>{html.escape(ft)}</span>"
                    f"</div>"
                )
            eval_rows = f"<div class='eval-box'>{''.join(ev_items)}</div>"

        has_failure = any(not r["correct"] for r in evs)
        cards_html.append(
            f"<article class='card' data-family='{html.escape(t['family'])}' data-difficulty='{html.escape(t['difficulty'])}' data-has-fail='{'true' if has_failure else 'false'}'>"
            f"<div class='card-head'>"
            f"<span class='mono tid'>{html.escape(t['task_id'])}</span>"
            f"<span class='pill'>{html.escape(t['family'])}</span>"
            f"<span class='pill diff-{html.escape(t['difficulty'])}'>{html.escape(t['difficulty']).upper()}</span>"
            f"</div>"
            f"<img src='{entry['img_src']}' alt='{html.escape(t['task_id'])}' loading='lazy'/>"
            f"<p class='question'>{html.escape(t['question'])}</p>"
            f"<div class='gt-bar'>Ground Truth: <strong class='mono'>{html.escape(t['ground_truth'])}</strong> <span class='muted'>({html.escape(t['answer_type'])})</span></div>"
            f"<div class='gates'>{gate_badges}</div>"
            f"{eval_rows}"
            f"<details><summary>Deterministic Proof Steps</summary><ol>{steps_li}</ol></details>"
            f"</article>"
        )

    mut_badge = (
        f"{mutation_data.get('killed', 0)}/{mutation_data.get('total_mutants', 0)} ({mutation_data.get('kill_rate_pct', 0)}%)"
        if mutation_data
        else "Run pytest"
    )
    fam_options = "".join(f"<option value='{html.escape(f)}'>{html.escape(f)}</option>" for f in families)
    fam_headers = "".join(f"<th>{html.escape(f.replace('_', ' ').title())}</th>" for f in families)

    eval_section = (
        f"""
        <section class="panel">
          <h2>Multi-Model VLM Evaluation & Failure Taxonomy</h2>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th><th>Overall</th>{fam_headers}<th>Easy</th><th>Medium</th><th>Hard</th><th>Failure Taxonomy</th>
                </tr>
              </thead>
              <tbody>{''.join(model_rows_html)}</tbody>
            </table>
          </div>
        </section>
        """
        if models
        else "<section class='panel'><p class='muted'>No model evaluations recorded yet. Run <code>python -m structvqa eval --models blind:gemini-2.5-flash,gemini:gemini-2.5-flash</code> to populate model accuracy and failure analytics.</p></section>"
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>StructVQA Factory — Visual Benchmark Explorer</title>
<style>
  :root {{ --bg:#0b0f17; --card:#111827; --border:#1f2937; --text:#f3f4f6; --muted:#9ca3af; --accent:#38bdf8; --ok:#10b981; --bad:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  header {{ padding:24px 32px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:16px; }}
  h1 {{ margin:0; font-size:20px; letter-spacing:-0.02em; }}
  h2 {{ margin:0 0 14px; font-size:15px; color:#e5e7eb; letter-spacing:0.01em; }}
  main {{ max-width:1440px; margin:0 auto; padding:24px 32px 64px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .kpi .label {{ font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }}
  .kpi .val {{ font-size:24px; font-weight:700; margin-top:6px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:24px; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ padding:10px 12px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:12px; margin-bottom:18px; align-items:center; }}
  select, button {{ background:#1f2937; color:var(--text); border:1px solid #374151; border-radius:8px; padding:8px 12px; font-size:13px; cursor:pointer; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(420px,1fr)); gap:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; display:flex; flex-direction:column; gap:10px; }}
  .card-head {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
  .tid {{ font-size:12px; color:var(--accent); margin-right:auto; }}
  .pill {{ font-size:11px; padding:2px 8px; border-radius:999px; background:#1f2937; color:#d1d5db; }}
  .diff-easy {{ color:#34d399; }} .diff-medium {{ color:#fbbf24; }} .diff-hard {{ color:#f87171; }}
  .card img {{ width:100%; border-radius:8px; border:1px solid var(--border); background:#fff; }}
  .question {{ margin:0; font-size:13px; color:#e5e7eb; }}
  .gt-bar {{ font-size:13px; padding:8px 10px; background:#0f172a; border:1px solid var(--border); border-radius:8px; }}
  .gates {{ display:flex; flex-wrap:wrap; gap:6px; }}
  .badge {{ font-size:10px; padding:2px 7px; border-radius:4px; font-family:ui-monospace,monospace; }}
  .badge.pass {{ background:rgba(16,185,129,.15); color:#34d399; border:1px solid rgba(16,185,129,.35); }}
  .badge.fail {{ background:rgba(239,68,68,.15); color:#f87171; border:1px solid rgba(239,68,68,.35); }}
  .eval-box {{ display:flex; flex-direction:column; gap:6px; }}
  .eval-row {{ display:flex; justify-content:space-between; gap:8px; font-size:12px; padding:6px 10px; border-radius:6px; }}
  .eval-row.pass {{ background:rgba(16,185,129,.12); border:1px solid rgba(16,185,129,.3); }}
  .eval-row.fail {{ background:rgba(239,68,68,.12); border:1px solid rgba(239,68,68,.3); }}
  details {{ font-size:12px; color:var(--muted); }}
  summary {{ cursor:pointer; color:#cbd5e1; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
  .small {{ font-size:11px; }}
  .muted {{ color:var(--muted); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>StructVQA Factory — Parametric AEC Visual Benchmark Explorer</h1>
    <div class="muted small">Deterministic scene-graph rendering · 5-gate offline validation · Multi-model VLM failure diagnostics</div>
  </div>
  <div class="mono small muted">4 Families · 13 Reasoning Subtypes</div>
</header>
<main>
  <section class="kpis">
    <div class="kpi"><div class="label">Generated Tasks</div><div class="val">{len(enriched_tasks)}</div></div>
    <div class="kpi"><div class="label">5-Gate Validation Pass</div><div class="val" style="color:var(--ok)">{passed_gates_count}/{len(enriched_tasks)}</div></div>
    <div class="kpi"><div class="label">Mutation Kill Rate</div><div class="val" style="color:var(--accent)">{html.escape(mut_badge)}</div></div>
    <div class="kpi"><div class="label">Models Benchmarked</div><div class="val">{len(models)}</div></div>
  </section>
  {eval_section}
  <section>
    <div class="controls">
      <select id="famFilter"><option value="all">All Families ({len(families)})</option>{fam_options}</select>
      <select id="diffFilter"><option value="all">All Difficulties</option><option value="easy">Easy</option><option value="medium">Medium</option><option value="hard">Hard</option></select>
      <select id="failFilter"><option value="all">All Tasks</option><option value="true">VLM Failure Cases Only</option></select>
      <span id="countLabel" class="muted small"></span>
    </div>
    <div class="grid" id="cardGrid">{''.join(cards_html)}</div>
  </section>
</main>
<script>
const fam = document.getElementById('famFilter');
const diff = document.getElementById('diffFilter');
const fail = document.getElementById('failFilter');
const cards = [...document.querySelectorAll('.card')];
const lbl = document.getElementById('countLabel');
function apply() {{
  let shown = 0;
  for (const c of cards) {{
    const okF = fam.value === 'all' || c.dataset.family === fam.value;
    const okD = diff.value === 'all' || c.dataset.difficulty === diff.value;
    const okE = fail.value === 'all' || c.dataset.hasFail === 'true';
    const vis = okF && okD && okE;
    c.style.display = vis ? 'flex' : 'none';
    if (vis) shown++;
  }}
  lbl.textContent = `Showing ${{shown}} of ${{cards.length}} tasks`;
}}
fam.onchange = diff.onchange = fail.onchange = apply;
apply();
</script>
</body>
</html>
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(page, encoding="utf-8")
    return report_path
