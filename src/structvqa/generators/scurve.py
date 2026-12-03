from __future__ import annotations
import random
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from structvqa.schemas import Difficulty, SceneGraph, TextBox, VisualTask

SCURVE_SUBTYPES = [
    "max_slippage_month",
    "variance_at_month",
    "threshold_crossing_month",
]


def solve_scurve_task(scene: SceneGraph, subtype: str) -> Tuple[str, List[str]]:
    p = scene.primitives
    months: List[str] = p["months"]
    planned: List[int] = p["planned_pct"]
    actual: List[int] = p["actual_pct"]

    if subtype == "max_slippage_month":
        gaps = [pl - ac for pl, ac in zip(planned, actual)]
        idx = gaps.index(max(gaps))
        return months[idx], [
            f"Compute Planned - Actual for each month: {dict(zip(months, gaps))}",
            f"Strict maximum slippage occurs at {months[idx]} ({gaps[idx]} percentage points)",
        ]

    if subtype == "variance_at_month":
        target_m = p["query_month"]
        idx = months.index(target_m)
        diff = planned[idx] - actual[idx]
        return str(diff), [
            f"Read Planned ({planned[idx]}%) and Actual ({actual[idx]}%) at {target_m}",
            f"Compute variance: {planned[idx]} - {actual[idx]} = {diff}",
        ]

    if subtype == "threshold_crossing_month":
        gate = int(scene.title_block_rules["milestone_gate_pct"])
        for m, ac in zip(months, actual):
            if ac >= gate:
                return m, [
                    f"Locate horizontal Milestone Release Gate line at {gate}%",
                    f"First month where Actual curve reaches or exceeds {gate}% is {m} ({ac}%)",
                ]
        raise ValueError("Actual curve never crossed milestone gate")

    raise ValueError(f"Unknown scurve subtype: {subtype}")


def generate_scurve_task(
    seed: int,
    out_dir: Path,
    subtype: str | None = None,
    difficulty: Difficulty = "medium",
) -> Tuple[VisualTask, SceneGraph]:
    rng = random.Random(seed)
    chosen_subtype = subtype or SCURVE_SUBTYPES[seed % len(SCURVE_SUBTYPES)]

    n_months = 6 if difficulty == "easy" else (8 if difficulty == "medium" else 10)
    months = [f"M{i+1}" for i in range(n_months)]

    # Build monotonic S-curve in exact multiples of 5%
    planned: List[int] = []
    cur = 10
    for i in range(n_months):
        if i == 0:
            planned.append(10)
        elif i == n_months - 1:
            planned.append(100)
        else:
            frac = i / (n_months - 1)
            target = int(round((10 + 90 * (frac ** 0.9)) / 5.0) * 5)
            cur = max(cur + 5, min(95, target))
            planned.append(cur)

    # Guarantee unique strict max-slippage month strictly inside M2..M(n-1)
    peak_idx = rng.randrange(1, n_months - 1)
    actual: List[int] = []
    prev_ac = 0
    for i in range(n_months):
        if i == 0:
            gap = 5
        elif i == peak_idx:
            gap = 25
        else:
            gap = rng.choice([5, 10, 15])
        val = max(prev_ac + 5, min(planned[i] - 5, planned[i] - gap))
        # Re-enforce strict peak at peak_idx
        if i == peak_idx:
            val = max(prev_ac, planned[i] - 25)
        elif planned[i] - val >= 25:
            val = planned[i] - 15
        val = max(5, min(95, int(round(val / 5.0) * 5)))
        if i > 0 and val < actual[-1]:
            val = actual[-1]
        actual.append(val)
        prev_ac = val

    # Ensure strict unique maximum slippage at one interior month
    gaps = [pl - ac for pl, ac in zip(planned, actual)]
    max_gap = max(gaps)
    if gaps.count(max_gap) > 1 or gaps.index(max_gap) in (0, n_months - 1):
        # Boost planned at peak_idx cleanly by +5 or lower actual at peak_idx by -5 while keeping monotonic
        if actual[peak_idx] - 5 >= actual[peak_idx - 1]:
            actual[peak_idx] -= 5
        else:
            planned[peak_idx] = min(100, planned[peak_idx] + 5)

    # Choose milestone gate crossed strictly at an interior month (M2..M(n-1))
    cross_idx = rng.randrange(2, n_months - 1)
    if actual[cross_idx] <= actual[cross_idx - 1]:
        actual[cross_idx] = min(95, actual[cross_idx - 1] + 5)
        for j in range(cross_idx + 1, n_months):
            actual[j] = max(actual[j], actual[j - 1])
    gate_pct = actual[cross_idx]

    query_idx = rng.randrange(1, n_months - 1)
    query_month = months[query_idx]

    dwg_code = f"SCH-SC-{seed:04d}"
    task_id = f"f3_scurve_{chosen_subtype}_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_dir / "image.png"

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 11.0)
    ax.set_aspect("equal")
    ax.axis("off")

    text_boxes: List[TextBox] = []

    def add_text(
        x: float,
        y: float,
        text: str,
        fontsize: float = 8.2,
        weight: str = "bold",
        color: str = "#0F172A",
        ha: str = "center",
        va: str = "center",
    ):
        ax.text(x, y, text, fontsize=fontsize, fontweight=weight, color=color, ha=ha, va=va, zorder=6)
        char_w = 0.095 * (fontsize / 8.0)
        lines = text.split("\n")
        box_w = max(len(ln) for ln in lines) * char_w
        box_h = len(lines) * 0.24 * (fontsize / 8.0)
        x0 = x - box_w / 2 if ha == "center" else (x if ha == "left" else x - box_w)
        y0 = y - box_h / 2 if va == "center" else (y if va == "bottom" else y - box_h)
        text_boxes.append(
            TextBox(
                label=text.replace("\n", " "),
                x0=round(x0, 3),
                y0=round(y0, 3),
                x1=round(x0 + box_w, 3),
                y1=round(y0 + box_h, 3),
                font_size=fontsize,
            )
        )

    # Plot rectangle in normalized coordinates
    px0, py0, pw, ph = 2.3, 2.8, 11.6, 6.2
    ax.add_patch(patches.Rectangle((px0, py0), pw, ph, linewidth=1.4, edgecolor="#334155", facecolor="#FFFFFF", zorder=1))

    # Horizontal gridlines every 5% (labeled every 20%)
    for pct in range(0, 105, 5):
        yy = py0 + (pct / 100.0) * ph
        is_major = pct % 20 == 0
        ax.plot([px0, px0 + pw], [yy, yy], color="#CBD5E1" if is_major else "#E2E8F0", lw=1.0 if is_major else 0.6, linestyle="-" if is_major else ":", zorder=2)
        if is_major:
            add_text(px0 - 0.35, yy, f"{pct}%", fontsize=7.8, weight="normal", color="#334155", ha="right")

    # Vertical gridlines & month labels
    xs = [px0 + (i / (n_months - 1)) * pw for i in range(n_months)]
    for i, m in enumerate(months):
        ax.plot([xs[i], xs[i]], [py0, py0 + ph], color="#F1F5F9", lw=0.8, zorder=2)
        add_text(xs[i], py0 - 0.42, m, fontsize=8.0, weight="bold", color="#1E293B")

    # Milestone gate threshold line (green dashed)
    gy = py0 + (gate_pct / 100.0) * ph
    ax.plot([px0, px0 + pw], [gy, gy], color="#059669", lw=1.8, linestyle="-.", zorder=3)
    add_text(px0 + pw + 0.18, gy, f"GATE: {gate_pct}%", fontsize=7.6, weight="bold", color="#047857", ha="left")

    # Plot Planned & Actual curves
    py_planned = [py0 + (v / 100.0) * ph for v in planned]
    py_actual = [py0 + (v / 100.0) * ph for v in actual]
    ax.plot(xs, py_planned, color="#0284C7", lw=2.4, linestyle="--", marker="o", markersize=6, zorder=4)
    ax.plot(xs, py_actual, color="#DC2626", lw=2.4, linestyle="-", marker="s", markersize=6, zorder=5)

    # Header & Legend
    add_text(8.0, 10.45, f"CONSTRUCTION PROGRESS S-CURVE (PLANNED VS. ACTUAL) | {dwg_code}", fontsize=9.2, weight="bold")
    add_text(4.8, 9.65, "[Blue Dashed ●] Planned Progress (%)", fontsize=7.8, weight="bold", color="#0369A1")
    add_text(11.2, 9.65, "[Red Solid ■] Actual Progress (%)", fontsize=7.8, weight="bold", color="#B91C1C")

    # Bottom title block
    tb = patches.Rectangle((0.6, 0.4), 14.8, 1.55, linewidth=1.2, edgecolor="#94A3B8", facecolor="#F1F5F9", zorder=2)
    ax.add_patch(tb)
    add_text(
        8.0,
        1.50,
        f"STRUCTVQA SCHEDULE GOVERNANCE | GRID STEP: 5% MINOR / 20% MAJOR | MILESTONE RELEASE GATE = {gate_pct}%",
        fontsize=7.6,
        weight="bold",
    )
    add_text(
        8.0,
        0.82,
        "ALL DATA POINTS ALIGN EXACTLY TO 5% GRID INCREMENTS  |  SLIPPAGE = PLANNED (%) MINUS ACTUAL (%)",
        fontsize=7.3,
        weight="normal",
        color="#334155",
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(img_path, dpi=160)
    plt.close(fig)

    scene = SceneGraph(
        task_id=task_id,
        family="scurve_chart",
        seed=seed,
        difficulty=difficulty,
        units="%",
        primitives={
            "months": months,
            "planned_pct": planned,
            "actual_pct": actual,
            "query_month": query_month,
        },
        title_block_rules={
            "milestone_gate_pct": gate_pct,
            "grid_step_pct": 5,
            "drawing_code": dwg_code,
        },
        rendered_text_boxes=text_boxes,
    )

    gt, steps = solve_scurve_task(scene, chosen_subtype)

    if chosen_subtype == "max_slippage_month":
        question = (
            "Looking at the Planned (blue dashed) and Actual (red solid) S-curves across all shown periods, "
            "in which single month is the schedule slippage (Planned minus Actual) the largest? Return the month label (format: M followed by the month number)."
        )
        ans_type, tol = "string", 0.0
        prims = ["Planned Progress", "Actual Progress", gt]
    elif chosen_subtype == "variance_at_month":
        question = (
            f"At period {query_month}, what is the exact percentage-point slippage (Planned % minus Actual %) "
            "between the two curves? Note that all data points fall on 5% grid lines."
        )
        ans_type, tol = "integer", 0.0
        prims = [query_month, "Planned Progress", "Actual Progress"]
    else:
        question = (
            "Which is the earliest month in which the Actual Progress curve (red solid line) reaches or exceeds "
            "the horizontal green Milestone Release Gate line? Return the month label."
        )
        ans_type, tol = "string", 0.0
        prims = [f"GATE: {gate_pct}%", gt]

    task = VisualTask(
        task_id=task_id,
        family="scurve_chart",
        subtype=chosen_subtype,
        seed=seed,
        difficulty=difficulty,
        image_path=str(img_path),
        question=question,
        answer_type=ans_type,
        ground_truth=gt,
        tolerance=tol,
        required_visual_primitives=prims,
        reasoning_steps=steps,
    )
    return task, scene
