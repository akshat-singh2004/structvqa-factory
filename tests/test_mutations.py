from __future__ import annotations
import copy
import json
from pathlib import Path

from structvqa.generators.registry import FAMILY_REGISTRY
from structvqa.validators.gates import validate_task


def test_all_families_and_subtypes_pass_all_gates(tmp_path: Path):
    """Every single family x subtype x difficulty must pass all 5 validation gates."""
    seed = 200
    checked = 0
    for fam, (subtypes, gen_fn, _) in FAMILY_REGISTRY.items():
        for subtype in subtypes:
            for diff in ("easy", "medium", "hard"):
                seed += 1
                task, scene = gen_fn(seed, tmp_path / f"{fam}_{subtype}_{diff}", subtype, diff)
                gates = validate_task(task, scene)
                assert all(g.passed for g in gates), f"{fam}/{subtype}/{diff} failed: {gates}"
                checked += 1
    assert checked == 39  # 13 subtypes x 3 difficulties


def test_seed_repeatability_and_structural_variation(tmp_path: Path):
    """Same seed reproduces identical ground truth; distinct seeds vary meaningfully."""
    for fam, (subtypes, gen_fn, _) in FAMILY_REGISTRY.items():
        subtype = subtypes[0]
        t1, s1 = gen_fn(901, tmp_path / f"{fam}_run1", subtype, "medium")
        t2, s2 = gen_fn(901, tmp_path / f"{fam}_run2", subtype, "medium")
        assert t1.ground_truth == t2.ground_truth
        assert t1.question == t2.question
        assert s1.primitives == s2.primitives

        # Across 6 distinct seeds, ground truths must show real variation (>1 unique value)
        gts = set()
        for k in range(6):
            tk, _ = gen_fn(1000 + k * 7, tmp_path / f"{fam}_var_{k}", subtype, "medium")
            gts.add(tk.ground_truth)
        assert len(gts) >= 2, f"Family {fam} lacked meaningful variation across seeds: {gts}"


def test_mutation_suite_across_all_families(tmp_path: Path):
    """Inject 5 distinct defect classes per family (20 mutants total) -> require 100% kill rate."""
    results = {}
    total_mutants = 0
    killed_mutants = 0

    for idx, (fam, (subtypes, gen_fn, _)) in enumerate(FAMILY_REGISTRY.items()):
        base_task, base_scene = gen_fn(700 + idx, tmp_path / f"mut_{fam}", subtypes[0], "medium")
        assert all(g.passed for g in validate_task(base_task, base_scene))

        fam_kills = {}

        # Mutant 1: Corrupted ground truth
        m1 = copy.deepcopy(base_task)
        m1.ground_truth = "999999" if base_task.answer_type != "string" else "INVALID_ENTITY_XYZ"
        g1 = {g.gate: g.passed for g in validate_task(m1, base_scene)}
        assert not g1["programmatic_ground_truth"], f"{fam} M1 survived"
        fam_kills["corrupted_ground_truth"] = True

        # Mutant 2: Overlapping / illegible labels
        m2 = copy.deepcopy(base_scene)
        m2.rendered_text_boxes[1].x0 = m2.rendered_text_boxes[0].x0
        m2.rendered_text_boxes[1].y0 = m2.rendered_text_boxes[0].y0
        m2.rendered_text_boxes[1].x1 = m2.rendered_text_boxes[0].x1
        m2.rendered_text_boxes[1].y1 = m2.rendered_text_boxes[0].y1
        g2 = {g.gate: g.passed for g in validate_task(base_task, m2)}
        assert not g2["legibility_no_overlap"], f"{fam} M2 survived"
        fam_kills["overlapping_labels"] = True

        # Mutant 3: Missing visual grounding
        m3 = copy.deepcopy(base_scene)
        m3.rendered_text_boxes = []
        g3 = {g.gate: g.passed for g in validate_task(base_task, m3)}
        assert not g3["visual_grounding"], f"{fam} M3 survived"
        fam_kills["missing_visual_grounding"] = True

        # Mutant 4: Prompt answer leakage
        m4 = copy.deepcopy(base_task)
        m4.question = f"{m4.question} (Hint: exact value is {m4.ground_truth})"
        g4 = {g.gate: g.passed for g in validate_task(m4, base_scene)}
        assert not g4["no_prompt_leakage"], f"{fam} M4 survived"
        fam_kills["prompt_answer_leakage"] = True

        # Mutant 5: Missing image artifact
        m5 = copy.deepcopy(base_task)
        m5.image_path = str(tmp_path / "missing_artifact.png")
        g5 = {g.gate: g.passed for g in validate_task(m5, base_scene)}
        assert not g5["image_artifact"], f"{fam} M5 survived"
        fam_kills["missing_image_artifact"] = True

        results[fam] = fam_kills
        total_mutants += len(fam_kills)
        killed_mutants += sum(fam_kills.values())

    evidence_dir = Path("validation_evidence")
    evidence_dir.mkdir(exist_ok=True)
    (evidence_dir / "mutation_report.json").write_text(
        json.dumps(
            {
                "families_tested": len(FAMILY_REGISTRY),
                "total_mutants": total_mutants,
                "killed": killed_mutants,
                "kill_rate_pct": round(100.0 * killed_mutants / total_mutants, 2),
                "by_family": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    assert killed_mutants == total_mutants == 20
