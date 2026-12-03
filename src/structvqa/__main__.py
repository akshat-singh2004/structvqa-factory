from __future__ import annotations
import argparse
import json
from pathlib import Path

from structvqa.eval.report import build_html_report
from structvqa.eval.runner import run_evaluation
from structvqa.generators.registry import FAMILY_REGISTRY
from structvqa.schemas import Difficulty, ValidationReport
from structvqa.validators.gates import validate_task

DIFFICULTIES: list[Difficulty] = ["easy", "medium", "hard"]


def run_generate(seed: int, count: int, out_root: Path, family_filter: str = "all") -> int:
    out_root.mkdir(parents=True, exist_ok=True)
    families = list(FAMILY_REGISTRY.keys()) if family_filter == "all" else [family_filter]
    for fam in families:
        if fam not in FAMILY_REGISTRY:
            raise SystemExit(f"Unknown family '{fam}'. Choose from: all, {', '.join(FAMILY_REGISTRY.keys())}")

    passed_total = 0
    manifest = []
    family_counters = {fam: 0 for fam in families}

    for i in range(count):
        fam = families[i % len(families)]
        subtypes, gen_fn, _ = FAMILY_REGISTRY[fam]
        sub_idx = family_counters[fam]
        family_counters[fam] += 1

        subtype = subtypes[sub_idx % len(subtypes)]
        difficulty = DIFFICULTIES[sub_idx % len(DIFFICULTIES)]
        cur_seed = seed + i

        task_dir = out_root / f"task_{i+1:03d}_{fam}_{subtype}_s{cur_seed}"
        task, scene = gen_fn(cur_seed, task_dir, subtype, difficulty)
        gates = validate_task(task, scene)
        ok = all(g.passed for g in gates)
        report = ValidationReport(task_id=task.task_id, passed=ok, gates=gates)

        (task_dir / "task.json").write_text(task.model_dump_json(indent=2), encoding="utf-8")
        (task_dir / "scene_graph.json").write_text(scene.model_dump_json(indent=2), encoding="utf-8")
        (task_dir / "validation.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

        if ok:
            passed_total += 1
        manifest.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "subtype": task.subtype,
                "difficulty": task.difficulty,
                "seed": task.seed,
                "ground_truth": task.ground_truth,
                "answer_type": task.answer_type,
                "validated": ok,
                "dir": str(task_dir),
            }
        )
        print(f"[{'PASS' if ok else 'FAIL'}] {task.task_id} ({difficulty}) -> GT: {task.ground_truth}")
        if not ok:
            for g in gates:
                if not g.passed:
                    print(f"       FAILED GATE [{g.gate}]: {g.detail}")

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nGenerated {count} tasks across {len(families)} family(ies) | Passed all 5 gates: {passed_total}/{count}")
    return 0 if passed_total == count else 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="structvqa", description="StructVQA Visual Task Factory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate and validate synthetic visual tasks")
    g.add_argument("--seed", type=int, default=100)
    g.add_argument("--count", type=int, default=24)
    g.add_argument("--family", type=str, default="all")
    g.add_argument("--out", type=Path, default=Path("outputs"))

    ev = sub.add_parser("eval", help="Benchmark VLMs (and optional blind baseline) on generated tasks")
    ev.add_argument("--out", type=Path, default=Path("outputs"))
    ev.add_argument("--models", type=str, default="blind:mock-random,mock:noisy-vlm")
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--delay", type=float, default=1.0, help="Delay between live API calls (seconds)")
    ev.add_argument("--report", type=Path, default=Path("reports/benchmark_explorer.html"))

    rep = sub.add_parser("report", help="Build self-contained HTML Benchmark Explorer")
    rep.add_argument("--out", type=Path, default=Path("outputs"))
    rep.add_argument("--report", type=Path, default=Path("reports/benchmark_explorer.html"))

    sub.add_parser("demo-run", help="Run full offline repeatable generation + mock eval + HTML report")

    args = parser.parse_args()
    if args.cmd == "generate":
        return run_generate(args.seed, args.count, args.out, args.family)
    if args.cmd == "eval":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        run_evaluation(args.out, models, limit=args.limit, delay_sec=args.delay)
        out_html = build_html_report(args.out, args.report)
        print(f"\n[REPORT] Built interactive explorer -> {out_html}")
        return 0
    if args.cmd == "report":
        out_html = build_html_report(args.out, args.report)
        print(f"[REPORT] Built interactive explorer -> {out_html}")
        return 0

    rc = run_generate(100, 24, Path("outputs"), "all")
    if rc == 0:
        run_evaluation(Path("outputs"), ["blind:mock-random", "mock:noisy-vlm"], delay_sec=0.0)
        out_html = build_html_report(Path("outputs"), Path("reports/benchmark_explorer.html"))
        print(f"[REPORT] Built interactive explorer -> {out_html}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
