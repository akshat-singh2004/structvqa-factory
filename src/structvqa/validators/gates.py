from __future__ import annotations
import re
from pathlib import Path
from typing import List

from PIL import Image

from structvqa.generators.registry import solve_by_family
from structvqa.schemas import GateResult, SceneGraph, TextBox, VisualTask


def _boxes_overlap(a: TextBox, b: TextBox, pad: float = 0.02) -> bool:
    return not (
        a.x1 - pad <= b.x0
        or b.x1 - pad <= a.x0
        or a.y1 - pad <= b.y0
        or b.y1 - pad <= a.y0
    )


def validate_task(task: VisualTask, scene: SceneGraph) -> List[GateResult]:
    results: List[GateResult] = []

    # Gate 1: Image artifact existence & resolution legibility
    img_file = Path(task.image_path)
    if not img_file.exists():
        results.append(GateResult(gate="image_artifact", passed=False, detail="Rendered PNG missing"))
    else:
        with Image.open(img_file) as im:
            w, h = im.size
        ok = w >= 800 and h >= 600
        results.append(
            GateResult(
                gate="image_artifact",
                passed=ok,
                detail=f"PNG resolution {w}x{h} ({'OK' if ok else 'below 800x600 minimum'})",
            )
        )

    # Gate 2: Text bounding-box collision & minimum font legibility
    collisions: List[str] = []
    min_font_ok = all(tb.font_size >= 7.0 for tb in scene.rendered_text_boxes)
    boxes = scene.rendered_text_boxes
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _boxes_overlap(boxes[i], boxes[j]):
                collisions.append(f"'{boxes[i].label}' <-> '{boxes[j].label}'")
    legible = min_font_ok and len(collisions) == 0
    results.append(
        GateResult(
            gate="legibility_no_overlap",
            passed=legible,
            detail="Zero text collisions; all fonts >= 7.0pt"
            if legible
            else f"Collisions={collisions[:3]}, min_font_ok={min_font_ok}",
        )
    )

    # Gate 3: Strict visual grounding (every required visual primitive rendered in image)
    rendered_blob = " | ".join(tb.label for tb in boxes).lower()
    missing_prims = [
        p for p in task.required_visual_primitives if p.lower() not in rendered_blob
    ]
    results.append(
        GateResult(
            gate="visual_grounding",
            passed=len(missing_prims) == 0,
            detail="All required visual primitives verified in rendered labels"
            if not missing_prims
            else f"Missing rendered primitives: {missing_prims}",
        )
    )

    # Gate 4: Prompt answer-leakage guard (word-boundary check)
    gt_clean = task.ground_truth.strip().lower()
    q_clean = task.question.strip().lower()
    leaked = False
    if len(gt_clean) >= 2:
        leaked = bool(re.search(rf"(?<![a-z0-9]){re.escape(gt_clean)}(?![a-z0-9])", q_clean))
    results.append(
        GateResult(
            gate="no_prompt_leakage",
            passed=not leaked,
            detail="Question does not leak ground truth"
            if not leaked
            else f"Ground truth '{task.ground_truth}' leaked inside question text",
        )
    )

    # Gate 5: Independent programmatic ground-truth re-verification across all families
    try:
        recomputed, _ = solve_by_family(scene, task.subtype)
        if task.answer_type == "number":
            match = abs(float(recomputed) - float(task.ground_truth)) <= max(task.tolerance, 1e-6)
        else:
            match = recomputed.strip().lower() == task.ground_truth.strip().lower()
        results.append(
            GateResult(
                gate="programmatic_ground_truth",
                passed=match,
                detail=f"Re-solver matched exact ground truth ({recomputed})"
                if match
                else f"Mismatch: task={task.ground_truth}, solver={recomputed}",
            )
        )
    except Exception as exc:
        results.append(GateResult(gate="programmatic_ground_truth", passed=False, detail=str(exc)))

    return results
