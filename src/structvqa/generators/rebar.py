from __future__ import annotations
import random
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from structvqa.schemas import Difficulty, SceneGraph, TextBox, VisualTask

PI_FIXED = 3.1416
REBAR_SUBTYPES = [
    "total_steel_area_mm2",
    "bar_count_diff",
    "cover_deficit_mm",
]


def solve_rebar_task(scene: SceneGraph, subtype: str) -> Tuple[str, List[str]]:
    p = scene.primitives
    n_bot = int(p["bottom_bar_count"])
    n_top = int(p["top_bar_count"])
    d_bot = int(p["bottom_bar_dia_mm"])
    actual_cover = int(p["actual_cover_mm"])
    min_cover = int(scene.title_block_rules["min_clear_cover_mm"])

    if subtype == "total_steel_area_mm2":
        area = round(n_bot * (PI_FIXED / 4.0) * (d_bot ** 2), 2)
        return f"{area:.2f}", [
            f"Visually count red bottom tension bars inside stirrup: {n_bot}",
            f"Read bottom bar diameter from callout: {d_bot} mm",
            f"Compute {n_bot} * (3.1416 / 4) * {d_bot}^2 = {area:.2f} sq mm",
        ]

    if subtype == "bar_count_diff":
        diff = n_bot - n_top
        return str(diff), [
            f"Count bottom red tension bars ({n_bot}) and top blue hanger bars ({n_top})",
            f"Subtract: {n_bot} - {n_top} = {diff}",
        ]

    if subtype == "cover_deficit_mm":
        deficit = max(0, min_cover - actual_cover)
        return str(deficit), [
            f"Read title block minimum clear cover: {min_cover} mm",
            f"Read actual clear cover on section: {actual_cover} mm",
            f"Compute deficit max(0, {min_cover} - {actual_cover}) = {deficit} mm",
        ]

    raise ValueError(f"Unknown rebar subtype: {subtype}")


def generate_rebar_task(
    seed: int,
    out_dir: Path,
    subtype: str | None = None,
    difficulty: Difficulty = "medium",
) -> Tuple[VisualTask, SceneGraph]:
    rng = random.Random(seed)
    chosen_subtype = subtype or REBAR_SUBTYPES[seed % len(REBAR_SUBTYPES)]

    width_mm = rng.choice([300, 350, 400, 450])
    depth_mm = rng.choice([450, 500, 550, 600, 650])
    d_bot = rng.choice([16, 20, 25])
    d_top = rng.choice([12, 16])

    if difficulty == "easy":
        n_bot = rng.choice([3, 4])
        n_top = 2
    elif difficulty == "medium":
        n_bot = rng.choice([4, 5])
        n_top = rng.choice([2, 3])
    else:
        n_bot = rng.choice([5, 6])
        n_top = rng.choice([2, 3, 4])
    if n_top >= n_bot:
        n_top = n_bot - 1

    min_cover = rng.choice([40, 45, 50])
    if chosen_subtype == "cover_deficit_mm" and rng.random() < 0.75:
        actual_cover = min_cover - rng.choice([5, 10, 15, 20])
    else:
        actual_cover = rng.choice([25, 30, 35, 40, 45, 50])

    stirrup_spacing = rng.choice([100, 125, 150, 175])
    dwg_code = f"STR-BM-{seed:04d}"
    task_id = f"f2_rebar_{chosen_subtype}_{seed}"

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
        fontsize: float = 8.5,
        weight: str = "bold",
        color: str = "#0F172A",
        ha: str = "center",
        va: str = "center",
    ):
        ax.text(x, y, text, fontsize=fontsize, fontweight=weight, color=color, ha=ha, va=va, zorder=6)
        char_w = 0.095 * (fontsize / 8.0)
        lines = text.split("\n")
        box_w = max(len(ln) for ln in lines) * char_w
        box_h = len(lines) * 0.25 * (fontsize / 8.0)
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

    # Beam concrete cross-section box
    bx, by, bw, bh = 3.8, 3.1, 4.8, 5.4
    beam_rect = patches.Rectangle((bx, by), bw, bh, linewidth=2.4, edgecolor="#1E293B", facecolor="#E2E8F0", zorder=2)
    ax.add_patch(beam_rect)

    # Stirrup inner loop
    inset = 0.45
    stirrup = patches.FancyBboxPatch(
        (bx + inset, by + inset),
        bw - 2 * inset,
        bh - 2 * inset,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        linewidth=2.0,
        linestyle="--",
        edgecolor="#475569",
        facecolor="#F8FAFC",
        zorder=3,
    )
    ax.add_patch(stirrup)

    # Draw bottom tension bars (red circles)
    bar_r_bot = 0.16 if d_bot <= 16 else (0.19 if d_bot == 20 else 0.22)
    bot_xs = [bx + inset + 0.35 + i * ((bw - 2 * inset - 0.70) / max(1, n_bot - 1)) for i in range(n_bot)]
    for cx in bot_xs:
        ax.add_patch(patches.Circle((cx, by + inset + 0.32), bar_r_bot, facecolor="#B91C1C", edgecolor="#450A0A", lw=1.2, zorder=5))

    # Draw top hanger bars (blue circles)
    bar_r_top = 0.14 if d_top <= 12 else 0.17
    top_xs = [bx + inset + 0.35 + i * ((bw - 2 * inset - 0.70) / max(1, n_top - 1)) for i in range(n_top)]
    for cx in top_xs:
        ax.add_patch(patches.Circle((cx, by + bh - inset - 0.32), bar_r_top, facecolor="#0369A1", edgecolor="#082F49", lw=1.2, zorder=5))

    # Dimension arrows: Width & Depth
    ax.annotate("", xy=(bx, by + bh + 0.55), xytext=(bx + bw, by + bh + 0.55), arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.2))
    add_text(bx + bw / 2, by + bh + 0.95, f"Beam Width b = {width_mm} mm", fontsize=8.5, color="#1E293B")

    ax.annotate("", xy=(bx - 0.55, by), xytext=(bx - 0.55, by + bh), arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.2))
    add_text(1.7, by + bh / 2, f"Depth D\n{depth_mm} mm", fontsize=8.5, color="#1E293B")

    # Right-hand engineering schedule panel (note: bar counts deliberately omitted so VLM must visually count!)
    sched_box = patches.Rectangle((9.6, 3.1), 5.8, 5.4, linewidth=1.2, edgecolor="#CBD5E1", facecolor="#F8FAFC", zorder=2)
    ax.add_patch(sched_box)
    add_text(12.5, 8.05, "REINFORCEMENT CALLOUTS", fontsize=8.8, color="#0F172A")
    add_text(12.5, 7.10, f"Bottom Tension Bar (Red): Ø{d_bot} mm", fontsize=8.2, weight="normal", color="#991B1B")
    add_text(12.5, 6.20, f"Top Hanger Bar (Blue): Ø{d_top} mm", fontsize=8.2, weight="normal", color="#075985")
    add_text(12.5, 5.30, f"Shear Stirrup: Ø8 @ {stirrup_spacing} mm c/c", fontsize=8.2, weight="normal", color="#334155")
    add_text(12.5, 4.35, f"Actual Clear Cover: {actual_cover} mm", fontsize=8.6, weight="bold", color="#0F172A")
    add_text(12.5, 3.55, f"Section Ref: {dwg_code}", fontsize=7.8, weight="normal", color="#475569")

    # Title block (100% visually grounded rules & formula)
    tb = patches.Rectangle((0.6, 0.45), 14.8, 1.85, linewidth=1.2, edgecolor="#94A3B8", facecolor="#F1F5F9", zorder=2)
    ax.add_patch(tb)
    add_text(
        8.0,
        1.75,
        f"STRUCTVQA RCC BEAM SECTION | DWG: {dwg_code} | MIN CLEAR COVER = {min_cover} mm | PI = {PI_FIXED}",
        fontsize=7.8,
        weight="bold",
    )
    add_text(
        8.0,
        0.95,
        "STEEL AREA FORMULA: A = n * (PI / 4) * d^2 (mm^2)  |  [Red Circle] Bottom Bar  |  [Blue Circle] Top Bar",
        fontsize=7.4,
        weight="normal",
        color="#334155",
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(img_path, dpi=160)
    plt.close(fig)

    scene = SceneGraph(
        task_id=task_id,
        family="rebar_section",
        seed=seed,
        difficulty=difficulty,
        units="mm",
        primitives={
            "width_mm": width_mm,
            "depth_mm": depth_mm,
            "bottom_bar_count": n_bot,
            "top_bar_count": n_top,
            "bottom_bar_dia_mm": d_bot,
            "top_bar_dia_mm": d_top,
            "actual_cover_mm": actual_cover,
            "stirrup_spacing_mm": stirrup_spacing,
        },
        title_block_rules={
            "min_clear_cover_mm": min_cover,
            "pi": PI_FIXED,
            "drawing_code": dwg_code,
        },
        rendered_text_boxes=text_boxes,
    )

    gt, steps = solve_rebar_task(scene, chosen_subtype)

    if chosen_subtype == "total_steel_area_mm2":
        question = (
            "Count the bottom tension bars (red circles) inside the beam stirrup, read their diameter from the callout, "
            "and compute their total cross-sectional steel area in sq mm (rounded to 2 decimal places) using the formula printed in the title block."
        )
        ans_type, tol = "number", 0.5
        prims = [f"Ø{d_bot} mm", str(PI_FIXED)]
    elif chosen_subtype == "bar_count_diff":
        question = (
            "How many more bottom tension bars (red circles) than top hanger bars (blue circles) "
            "are drawn inside the beam cross-section?"
        )
        ans_type, tol = "integer", 0.0
        prims = ["Bottom Tension Bar", "Top Hanger Bar"]
    else:
        question = (
            "Compare the Actual Clear Cover in the callout panel against the Minimum Clear Cover rule printed in the title block. "
            "What is the clear-cover deficit in mm (required minimum minus actual provided; reply 0 if compliant)?"
        )
        ans_type, tol = "integer", 0.0
        prims = [f"{actual_cover} mm", f"MIN CLEAR COVER = {min_cover} mm"]

    task = VisualTask(
        task_id=task_id,
        family="rebar_section",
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
