from __future__ import annotations
import random
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from structvqa.schemas import Difficulty, SceneGraph, TextBox, VisualTask

CHALLAN_SUBTYPES = [
    "ghost_volume_m3",
    "escrow_hold_inr",
    "clause42_cement_penalty_inr",
]

CONCRETE_DENSITY_KGM3 = 2400
BAG_WEIGHT_KG = 50
CEMENT_RATE_INR = 420


def solve_challan_task(scene: SceneGraph, subtype: str) -> Tuple[str, List[str]]:
    p = scene.primitives
    billed_m3 = float(p["billed_volume_m3"])
    gross_kg = int(p["gross_weight_kg"])
    tare_kg = int(p["tare_weight_kg"])
    net_kg = gross_kg - tare_kg
    delivered_m3 = round(net_kg / CONCRETE_DENSITY_KGM3, 2)
    ghost_m3 = round(max(0.0, billed_m3 - delivered_m3), 2)
    rate_inr = int(p["concrete_rate_inr"])
    claimed_bags = int(p["claimed_cement_bags"])
    plc_cement_kg = int(p["plc_cement_kg"])
    actual_bags = round(plc_cement_kg / BAG_WEIGHT_KG, 2)
    missing_bags = max(0, int(round(claimed_bags - actual_bags)))

    if subtype == "ghost_volume_m3":
        return f"{ghost_m3:.2f}", [
            f"Compute weighbridge net mass: {gross_kg} - {tare_kg} = {net_kg} kg",
            f"Convert to m^3 at 2400 kg/m^3: {net_kg} / 2400 = {delivered_m3:.2f} m^3",
            f"Subtract from billed challan volume: {billed_m3:.2f} - {delivered_m3:.2f} = {ghost_m3:.2f} m^3",
        ]

    if subtype == "escrow_hold_inr":
        hold = int(round(ghost_m3 * rate_inr))
        return str(hold), [
            f"Delivered volume = ({gross_kg} - {tare_kg}) / 2400 = {delivered_m3:.2f} m^3",
            f"Ghost volume = {billed_m3:.2f} - {delivered_m3:.2f} = {ghost_m3:.2f} m^3",
            f"Escrow hold = {ghost_m3:.2f} * INR {rate_inr} = INR {hold}",
        ]

    if subtype == "clause42_cement_penalty_inr":
        penalty = missing_bags * 2 * CEMENT_RATE_INR
        return str(penalty), [
            f"PLC dispensed cement bags = {plc_cement_kg} kg / 50 kg = {int(actual_bags)} bags",
            f"Missing bags = {claimed_bags} - {int(actual_bags)} = {missing_bags} bags",
            f"Clause 42 double recovery = 2 * {missing_bags} * INR {CEMENT_RATE_INR} = INR {penalty}",
        ]

    raise ValueError(f"Unknown challan subtype: {subtype}")


def generate_challan_task(
    seed: int,
    out_dir: Path,
    subtype: str | None = None,
    difficulty: Difficulty = "medium",
) -> Tuple[VisualTask, SceneGraph]:
    rng = random.Random(seed)
    chosen_subtype = subtype or CHALLAN_SUBTYPES[seed % len(CHALLAN_SUBTYPES)]

    wb_vol_m3 = rng.choice([5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0])
    ghost_m3 = rng.choice([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    billed_vol_m3 = round(wb_vol_m3 + ghost_m3, 2)
    net_kg = int(round(wb_vol_m3 * CONCRETE_DENSITY_KGM3))
    tare_kg = rng.choice([11200, 11850, 12400, 12750, 13100])
    gross_kg = tare_kg + net_kg
    rate_inr = rng.choice([6800, 7200, 7600, 7800, 8200])
    grade = rng.choice(["M30", "M40", "M45", "M50"])

    claimed_bags = rng.choice([60, 70, 80, 90, 100, 120])
    missing_bags = rng.choice([4, 6, 8, 10, 12, 15])
    plc_cement_kg = (claimed_bags - missing_bags) * BAG_WEIGHT_KG

    challan_no = f"CHLN-2026-{seed:04d}"
    vehicle = f"UP32-KT-{1000 + (seed * 37) % 8999}"
    task_id = f"f4_challan_{chosen_subtype}_{seed}"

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
        fontsize: float = 8.0,
        weight: str = "normal",
        color: str = "#0F172A",
        ha: str = "left",
        va: str = "center",
    ):
        ax.text(x, y, text, fontsize=fontsize, fontweight=weight, color=color, ha=ha, va=va, zorder=6)
        char_w = 0.092 * (fontsize / 8.0)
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

    # Header
    add_text(8.0, 10.40, "DUAL-SOURCE CONCRETE AUDIT: PAPER CHALLAN VS. GATE WEIGHBRIDGE PLC", fontsize=9.0, weight="bold", ha="center")

    # Left Panel: Supplier Paper Challan
    ax.add_patch(patches.Rectangle((0.6, 2.7), 7.0, 7.1, linewidth=1.6, edgecolor="#334155", facecolor="#FFFBEB", zorder=2))
    ax.add_patch(patches.Rectangle((0.6, 8.9), 7.0, 0.9, linewidth=0, facecolor="#FEF3C7", zorder=3))
    add_text(4.1, 9.35, "PANEL A: SUPPLIER RMC CHALLAN", fontsize=8.4, weight="bold", color="#92400E", ha="center")

    left_rows = [
        ("Challan No:", challan_no),
        ("Vehicle Plate:", vehicle),
        ("Concrete Grade:", grade),
        ("Billed Volume:", f"{billed_vol_m3:.2f} m^3"),
        ("Claimed Cement:", f"{claimed_bags} bags"),
        ("Contract Rate:", f"INR {rate_inr} / m^3"),
    ]
    for idx, (k, v) in enumerate(left_rows):
        yy = 8.15 - idx * 0.92
        add_text(0.95, yy, k, fontsize=8.0, weight="bold", color="#475569", ha="left")
        add_text(7.25, yy, v, fontsize=8.2, weight="bold", color="#0F172A", ha="right")

    # Right Panel: Gate Weighbridge & Batching Plant PLC
    ax.add_patch(patches.Rectangle((8.4, 2.7), 7.0, 7.1, linewidth=1.6, edgecolor="#0369A1", facecolor="#F0F9FF", zorder=2))
    ax.add_patch(patches.Rectangle((8.4, 8.9), 7.0, 0.9, linewidth=0, facecolor="#E0F2FE", zorder=3))
    add_text(11.9, 9.35, "PANEL B: WEIGHBRIDGE & PLC LOG", fontsize=8.4, weight="bold", color="#075985", ha="center")

    if difficulty == "easy":
        right_rows = [
            ("Gate Ticket:", f"WB-{seed:04d}"),
            ("Vehicle ANPR:", vehicle),
            ("Net Concrete Mass:", f"{net_kg} kg"),
            ("Gross / Tare:", f"{gross_kg} / {tare_kg} kg"),
            ("PLC Cement Silo:", f"{plc_cement_kg} kg"),
            ("PLC W/C Ratio:", "0.42"),
        ]
    else:
        # Medium & Hard omit pre-computed Net Mass so VLM must compute Gross - Tare
        right_rows = [
            ("Gate Ticket:", f"WB-{seed:04d}"),
            ("Vehicle ANPR:", vehicle),
            ("Gross Weight:", f"{gross_kg} kg"),
            ("Tare Weight:", f"{tare_kg} kg"),
            ("PLC Cement Silo:", f"{plc_cement_kg} kg"),
            ("PLC W/C Ratio:", "0.42"),
        ]
    for idx, (k, v) in enumerate(right_rows):
        yy = 8.15 - idx * 0.92
        add_text(8.75, yy, k, fontsize=8.0, weight="bold", color="#475569", ha="left")
        add_text(15.05, yy, v, fontsize=8.2, weight="bold", color="#0F172A", ha="right")

    # Bottom Governance Formula Strip (100% visually grounded)
    ax.add_patch(patches.Rectangle((0.6, 0.45), 14.8, 1.75, linewidth=1.2, edgecolor="#94A3B8", facecolor="#F1F5F9", zorder=2))
    add_text(
        8.0,
        1.68,
        f"AUDIT CONSTANTS: CONCRETE DENSITY = {CONCRETE_DENSITY_KGM3} kg/m^3  |  1 CEMENT BAG = {BAG_WEIGHT_KG} kg  |  CEMENT RATE = INR {CEMENT_RATE_INR}/BAG",
        fontsize=7.4,
        weight="bold",
        ha="center",
    )
    add_text(
        8.0,
        0.92,
        "ESCROW HOLD = (BILLED m^3 - DELIVERED m^3) * CONTRACT RATE  |  CLAUSE 42 PENALTY = 2 * MISSING BAGS * CEMENT RATE",
        fontsize=7.2,
        weight="normal",
        color="#334155",
        ha="center",
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(img_path, dpi=160)
    plt.close(fig)

    scene = SceneGraph(
        task_id=task_id,
        family="challan_audit",
        seed=seed,
        difficulty=difficulty,
        units="INR/m3",
        primitives={
            "challan_no": challan_no,
            "vehicle": vehicle,
            "grade": grade,
            "billed_volume_m3": billed_vol_m3,
            "gross_weight_kg": gross_kg,
            "tare_weight_kg": tare_kg,
            "net_weight_kg": net_kg,
            "concrete_rate_inr": rate_inr,
            "claimed_cement_bags": claimed_bags,
            "plc_cement_kg": plc_cement_kg,
        },
        title_block_rules={
            "concrete_density_kgm3": CONCRETE_DENSITY_KGM3,
            "bag_weight_kg": BAG_WEIGHT_KG,
            "cement_rate_inr": CEMENT_RATE_INR,
        },
        rendered_text_boxes=text_boxes,
    )

    gt, steps = solve_challan_task(scene, chosen_subtype)

    if chosen_subtype == "ghost_volume_m3":
        question = (
            "Cross-check Panel A (Supplier Challan) against Panel B (Weighbridge Log) using the concrete density constant at the bottom. "
            "What is the overbilled ghost concrete volume in cubic meters (rounded to 2 decimal places)?"
        )
        ans_type, tol = "number", 0.05
        prims = [f"{billed_vol_m3:.2f} m^3", str(CONCRETE_DENSITY_KGM3)]
    elif chosen_subtype == "escrow_hold_inr":
        question = (
            "Using the contract rate in Panel A, the weighbridge weights in Panel B, and the Escrow Hold formula at the bottom, "
            "calculate the exact Escrow Hold amount in INR (integer only, no currency symbol or commas)."
        )
        ans_type, tol = "integer", 0.0
        prims = [f"INR {rate_inr}", f"{billed_vol_m3:.2f} m^3"]
    else:
        question = (
            "Compare the claimed cement bags in Panel A against the actual PLC Cement Silo weight in Panel B. "
            "Using the Clause 42 formula at the bottom, compute the exact double-recovery penalty in INR (integer only)."
        )
        ans_type, tol = "integer", 0.0
        prims = [f"{claimed_bags} bags", f"{plc_cement_kg} kg"]

    task = VisualTask(
        task_id=task_id,
        family="challan_audit",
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
