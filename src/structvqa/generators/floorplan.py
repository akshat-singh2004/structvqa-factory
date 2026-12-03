from __future__ import annotations
import math
import random
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from structvqa.schemas import (
    ColumnMarker,
    Difficulty,
    DoorEdge,
    RoomNode,
    SceneGraph,
    TextBox,
    VisualTask,
)

HABITABLE_POOL = [
    "Living Room",
    "Master Bedroom",
    "Study",
    "Dining Hall",
    "Guest Room",
    "Conference Room",
    "Office Cabin",
    "Studio Bay",
    "Lounge",
]

SUBTYPES = [
    "area_exclusion",
    "door_traversal_bfs",
    "perimeter_column_count",
    "min_width_spec_audit",
]


def _bfs_distance(doors: List[DoorEdge], start_id: str, end_id: str) -> int:
    adj: Dict[str, List[str]] = {}
    for d in doors:
        if d.room_b == "EXTERIOR":
            continue
        adj.setdefault(d.room_a, []).append(d.room_b)
        adj.setdefault(d.room_b, []).append(d.room_a)
    q = deque([(start_id, 0)])
    seen = {start_id}
    while q:
        cur, dist = q.popleft()
        if cur == end_id:
            return dist
        for nxt in adj.get(cur, []):
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, dist + 1))
    return -1


def solve_floorplan_task(scene: SceneGraph, subtype: str) -> Tuple[str, List[str]]:
    """Independent deterministic solver operating strictly on the scene graph."""
    if subtype == "area_exclusion":
        excluded = [r for r in scene.rooms if r.category == "service_shaft"]
        included = [r for r in scene.rooms if r.category != "service_shaft"]
        total = round(sum(r.w * r.h for r in included), 2)
        steps = [
            f"Identify non-shaft rooms: {', '.join(r.name for r in included)}",
            f"Exclude service shaft: {', '.join(r.name for r in excluded)}",
            f"Sum room areas (w*h): {total:.2f} sq m",
        ]
        return f"{total:.2f}", steps

    if subtype == "door_traversal_bfs":
        start_id = scene.metadata["bfs_start_id"]
        end_id = scene.metadata["bfs_end_id"]
        dist = _bfs_distance(scene.doors, start_id, end_id)
        return str(dist), [
            f"Trace interior door openings from {start_id} to {end_id}",
            f"Shortest BFS path crosses {dist} interior door(s)",
        ]

    if subtype == "perimeter_column_count":
        side = scene.metadata["target_edge"]
        count = sum(1 for c in scene.columns if side in c.edges)
        return str(count), [
            f"Locate {side.upper()} exterior wall via North compass arrow",
            f"Count solid black structural column markers on that edge: {count}",
        ]

    if subtype == "min_width_spec_audit":
        min_w = float(scene.title_block_rules["min_clear_width_m"])
        violators = [r for r in scene.rooms if r.category != "service_shaft" and min(r.w, r.h) < min_w]
        if len(violators) != 1:
            raise ValueError(f"Expected exactly 1 violator for spec audit, got {len(violators)}")
        v = violators[0]
        return v.name, [
            f"Read title block rule: Min Clear Width = {min_w:.1f} m",
            f"Compare shortest side of each non-shaft room -> {v.name} ({min(v.w, v.h):.1f} m < {min_w:.1f} m)",
        ]

    raise ValueError(f"Unknown floorplan subtype: {subtype}")


def generate_floorplan_task(
    seed: int,
    out_dir: Path,
    subtype: str | None = None,
    difficulty: Difficulty = "medium",
) -> Tuple[VisualTask, SceneGraph]:
    rng = random.Random(seed)
    chosen_subtype = subtype or SUBTYPES[seed % len(SUBTYPES)]

    cols = 2 if difficulty == "easy" else 3
    rows = 2 if difficulty in ("easy", "medium") else 3

    col_widths = [round(rng.choice([3.2, 3.6, 4.0, 4.4, 4.8, 5.2, 5.6]), 1) for _ in range(cols)]
    row_heights = [round(rng.choice([3.2, 3.6, 4.0, 4.4, 4.8, 5.2]), 1) for _ in range(rows)]

    # For spec_audit, guarantee exactly one room violates min_clear_width_m cleanly
    min_clear_rule = 3.0
    if chosen_subtype == "min_width_spec_audit":
        col_widths = [round(rng.choice([3.6, 4.0, 4.4, 4.8, 5.2]), 1) for _ in range(cols)]
        row_heights = [round(rng.choice([3.4, 3.8, 4.2, 4.6]), 1) for _ in range(rows)]
        # Make one bay narrower (2.4m) and keep the rest >= 3.4m
        narrow_col = rng.randrange(cols)
        col_widths[narrow_col] = 2.4
        min_clear_rule = 3.0

    xs = [0.0]
    for w in col_widths:
        xs.append(round(xs[-1] + w, 2))
    ys = [0.0]
    for h in row_heights:
        ys.append(round(ys[-1] + h, 2))

    total_w, total_h = xs[-1], ys[-1]

    # Build grid rooms
    names = rng.sample(HABITABLE_POOL, k=min(len(HABITABLE_POOL), cols * rows))
    rooms: List[RoomNode] = []
    grid_map: Dict[Tuple[int, int], RoomNode] = {}

    # Pick service shaft cell (avoid narrow column during spec_audit so violator is unique)
    shaft_cell = (cols - 1, rows - 1)
    if chosen_subtype == "min_width_spec_audit":
        # Pick only 1 room in narrow_col to be habitable, make other rooms in narrow_col service_shaft if rows==2
        # Better: only 1 room violates by overriding room geometry cleanly inside its bay
        pass

    idx = 0
    for r_idx in range(rows):
        for c_idx in range(cols):
            rid = f"R{r_idx}_{c_idx}"
            is_shaft = (c_idx, r_idx) == shaft_cell
            if chosen_subtype == "min_width_spec_audit" and col_widths[c_idx] < min_clear_rule:
                # Only bottom row in narrow_col is habitable violator; upper cells become Service Shaft / Utility
                is_shaft = r_idx > 0
            r_name = "Service Shaft" if is_shaft else names[idx]
            if not is_shaft:
                idx += 1
            node = RoomNode(
                id=rid,
                name=r_name if not is_shaft or (c_idx, r_idx) == shaft_cell else f"Utility Shaft {r_idx}",
                category="service_shaft" if is_shaft else "habitable",
                x=xs[c_idx],
                y=ys[r_idx],
                w=col_widths[c_idx],
                h=row_heights[r_idx],
            )
            rooms.append(node)
            grid_map[(c_idx, r_idx)] = node

    # Guarantee unique service shaft name if multiple shafts exist
    shaft_count = 0
    for rm in rooms:
        if rm.category == "service_shaft":
            shaft_count += 1
            rm.name = "Service Shaft" if shaft_count == 1 else f"Service Shaft {shaft_count}"

    # Build connected spanning tree + optional extra door so BFS is interesting and unambiguous
    non_shaft_coords = [coord for coord, rm in grid_map.items() if rm.category != "service_shaft"]
    doors: List[DoorEdge] = []
    visited = {non_shaft_coords[0]}
    frontier = [non_shaft_coords[0]]
    edge_set = set()

    while frontier:
        cur = frontier.pop(rng.randrange(len(frontier)))
        cx, cy = cur
        neighbors = [(cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)]
        rng.shuffle(neighbors)
        for nb in neighbors:
            if nb in non_shaft_coords and nb not in visited:
                visited.add(nb)
                frontier.append(nb)
                a, b = grid_map[cur], grid_map[nb]
                key = tuple(sorted([a.id, b.id]))
                edge_set.add(key)
                if cur[0] != nb[0]:  # vertical shared wall
                    wall_x = max(a.x, b.x)
                    wall_y = a.y + a.h / 2.0
                    doors.append(DoorEdge(id=f"D{len(doors)+1}", room_a=a.id, room_b=b.id, orientation="vertical", x=wall_x, y=wall_y))
                else:  # horizontal shared wall
                    wall_x = a.x + a.w / 2.0
                    wall_y = max(a.y, b.y)
                    doors.append(DoorEdge(id=f"D{len(doors)+1}", room_a=a.id, room_b=b.id, orientation="horizontal", x=wall_x, y=wall_y))

    # Add 1 exterior entry door on south wall of room (0,0)
    entry_room = grid_map[(0, 0)]
    doors.append(
        DoorEdge(
            id="D_EXT",
            room_a=entry_room.id,
            room_b="EXTERIOR",
            orientation="horizontal",
            x=entry_room.x + entry_room.w / 2.0,
            y=0.0,
        )
    )

    # Structural columns at grid intersections (randomly omit 1-2 non-corner perimeter columns for variation)
    columns: List[ColumnMarker] = []
    for yi, yv in enumerate(ys):
        for xi, xv in enumerate(xs):
            is_corner = (xi in (0, cols)) and (yi in (0, rows))
            edges: List[str] = []
            if yi == rows:
                edges.append("north")
            if yi == 0:
                edges.append("south")
            if xi == cols:
                edges.append("east")
            if xi == 0:
                edges.append("west")
            # Keep corners always; drop occasional mid-edge column so count genuinely varies
            if not is_corner and edges and rng.random() < 0.35:
                continue
            columns.append(ColumnMarker(id=f"C_{xi}_{yi}", x=xv, y=yv, edges=edges))

    # Pick BFS pair with maximum shortest distance >= 2
    habitable_rooms = [r for r in rooms if r.category != "service_shaft"]
    best_pair = (habitable_rooms[0], habitable_rooms[-1], 1)
    for i in range(len(habitable_rooms)):
        for j in range(i + 1, len(habitable_rooms)):
            d = _bfs_distance(doors, habitable_rooms[i].id, habitable_rooms[j].id)
            if d > best_pair[2]:
                best_pair = (habitable_rooms[i], habitable_rooms[j], d)

    target_edge = rng.choice(["north", "south", "east", "west"])

    task_id = f"f1_floorplan_{chosen_subtype}_{seed}"
    scene = SceneGraph(
        task_id=task_id,
        family="architectural_floorplan",
        seed=seed,
        difficulty=difficulty,
        canvas_width_m=total_w,
        canvas_height_m=total_h,
        rooms=rooms,
        doors=doors,
        columns=columns,
        title_block_rules={
            "min_clear_width_m": min_clear_rule,
            "drawing_code": f"ARC-FP-{seed:04d}",
        },
        metadata={
            "bfs_start_id": best_pair[0].id,
            "bfs_start_name": best_pair[0].name,
            "bfs_end_id": best_pair[1].id,
            "bfs_end_name": best_pair[1].name,
            "target_edge": target_edge,
        },
    )

    # Render crisp CAD-style PNG
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_dir / "image.png"

    fig, ax = plt.subplots(figsize=(10.5, 7.6), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")

    pad_x = 2.2
    pad_y_bottom = 2.6
    pad_y_top = 1.8
    ax.set_xlim(-pad_x, total_w + pad_x + 1.8)
    ax.set_ylim(-pad_y_bottom, total_h + pad_y_top)
    ax.set_aspect("equal")
    ax.axis("off")

    text_boxes: List[TextBox] = []

    def add_tracked_text(x: float, y: float, text: str, fontsize: float, weight: str = "bold", color: str = "#0F172A", ha: str = "center", va: str = "center"):
        ax.text(x, y, text, fontsize=fontsize, fontweight=weight, color=color, ha=ha, va=va, zorder=6)
        # Approximate text bbox in meter coordinates for deterministic collision checking
        char_w = 0.085 * (fontsize / 8.0)
        lines = text.split("\n")
        box_w = max(len(ln) for ln in lines) * char_w
        box_h = len(lines) * 0.24 * (fontsize / 8.0)
        x0 = x - box_w / 2 if ha == "center" else (x if ha == "left" else x - box_w)
        y0 = y - box_h / 2 if va == "center" else (y if va == "bottom" else y - box_h)
        text_boxes.append(TextBox(label=text.replace("\n", " "), x0=round(x0, 3), y0=round(y0, 3), x1=round(x0 + box_w, 3), y1=round(y0 + box_h, 3), font_size=fontsize))

    # Draw rooms
    for rm in rooms:
        fill = "#E2E8F0" if rm.category == "service_shaft" else "#F8FAFC"
        hatch = "///" if rm.category == "service_shaft" else None
        rect = patches.Rectangle(
            (rm.x, rm.y), rm.w, rm.h,
            linewidth=2.2, edgecolor="#1E293B", facecolor=fill, hatch=hatch, zorder=2
        )
        ax.add_patch(rect)
        label_str = f"{rm.name}\n{rm.w:.1f}m × {rm.h:.1f}m"
        add_tracked_text(rm.x + rm.w / 2.0, rm.y + rm.h / 2.0, label_str, fontsize=8.5)

    # Draw doors (clear white gap + cyan arc swing marker)
    for d in doors:
        if d.orientation == "vertical":
            ax.plot([d.x, d.x], [d.y - d.width / 2, d.y + d.width / 2], color="#FFFFFF", linewidth=5.5, zorder=4)
            arc = patches.Arc((d.x, d.y - d.width / 2), d.width * 2, d.width * 2, angle=0, theta1=0, theta2=90, color="#0284C7", linewidth=1.4, linestyle="--", zorder=5)
            ax.add_patch(arc)
            ax.plot([d.x, d.x + d.width], [d.y - d.width / 2, d.y - d.width / 2], color="#0284C7", linewidth=1.6, zorder=5)
        else:
            ax.plot([d.x - d.width / 2, d.x + d.width / 2], [d.y, d.y], color="#FFFFFF", linewidth=5.5, zorder=4)
            arc = patches.Arc((d.x - d.width / 2, d.y), d.width * 2, d.width * 2, angle=0, theta1=0, theta2=90, color="#0284C7", linewidth=1.4, linestyle="--", zorder=5)
            ax.add_patch(arc)
            ax.plot([d.x - d.width / 2, d.x - d.width / 2], [d.y, d.y + d.width], color="#0284C7", linewidth=1.6, zorder=5)

    # Draw structural columns
    col_sz = 0.34
    for col in columns:
        crect = patches.Rectangle(
            (col.x - col_sz / 2, col.y - col_sz / 2), col_sz, col_sz,
            facecolor="#0F172A", edgecolor="#0F172A", zorder=7
        )
        ax.add_patch(crect)

    # Exterior dimension callouts (Top & Left)
    for i, w in enumerate(col_widths):
        x_mid = xs[i] + w / 2.0
        y_dim = total_h + 0.65
        ax.annotate("", xy=(xs[i], y_dim), xytext=(xs[i + 1], y_dim), arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.0))
        add_tracked_text(x_mid, y_dim + 0.32, f"{w:.1f} m", fontsize=8.0, weight="normal", color="#334155")

    for j, h in enumerate(row_heights):
        y_mid = ys[j] + h / 2.0
        x_dim = -0.85
        ax.annotate("", xy=(x_dim, ys[j]), xytext=(x_dim, ys[j + 1]), arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.0))
        add_tracked_text(x_dim - 0.55, y_mid, f"{h:.1f} m", fontsize=8.0, weight="normal", color="#334155")

    # North Compass Arrow (Top-Right)
    nx, ny = total_w + 1.4, total_h - 0.6
    ax.annotate("", xy=(nx, ny + 1.1), xytext=(nx, ny), arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2.2))
    add_tracked_text(nx, ny + 1.45, "N", fontsize=11.0, weight="bold", color="#0F172A")

    # Legend & Title Block (Bottom strip — 100% image-grounded)
    tb = patches.Rectangle((-1.8, -2.25), total_w + 5.2, 1.45, linewidth=1.2, edgecolor="#94A3B8", facecolor="#F1F5F9", zorder=3)
    ax.add_patch(tb)
    title_str = (
        f"STRUCTVQA ARCHITECTURAL FLOORPLAN | DWG: {scene.title_block_rules['drawing_code']} | "
        f"UNITS: METERS | DESIGN RULE: MIN CLEAR ROOM WIDTH = {min_clear_rule:.1f} m"
    )
    legend_str = "LEGEND: [■ Solid Square] RCC Structural Column   |   [Blue Arc Gap] Door Opening   |   [Hatched] Service Shaft (Non-Habitable)"
    add_tracked_text((total_w + 1.6) / 2.0, -1.25, title_str, fontsize=7.6, weight="bold", color="#0F172A")
    add_tracked_text((total_w + 1.6) / 2.0, -1.82, legend_str, fontsize=7.2, weight="normal", color="#334155")

    fig.tight_layout(pad=0.4)
    fig.savefig(img_path, dpi=160)
    plt.close(fig)

    scene.rendered_text_boxes = text_boxes

    # Compute ground truth via independent solver
    gt, steps = solve_floorplan_task(scene, chosen_subtype)

    if chosen_subtype == "area_exclusion":
        question = (
            "Using the room dimensions shown in the floorplan, what is the total combined floor area "
            "(in square meters, rounded to 2 decimal places) of all habitable rooms excluding any Service Shaft?"
        )
        ans_type = "number"
        tol = 0.05
        prims = [r.name for r in rooms]
    elif chosen_subtype == "door_traversal_bfs":
        question = (
            f"Starting inside {best_pair[0].name}, what is the minimum number of interior door openings "
            f"(shown as blue arc gaps) you must pass through to reach {best_pair[1].name}?"
        )
        ans_type = "integer"
        tol = 0.0
        prims = [best_pair[0].name, best_pair[1].name]
    elif chosen_subtype == "perimeter_column_count":
        question = (
            f"Using the North arrow for orientation, how many RCC structural columns (solid black squares) "
            f"lie along the {target_edge.upper()} exterior perimeter wall?"
        )
        ans_type = "integer"
        tol = 0.0
        prims = ["N"]
    else:
        question = (
            "According to the Design Rule printed in the drawing title block, which habitable room "
            "(excluding Service Shafts) violates the minimum clear room width requirement? Return the exact room name."
        )
        ans_type = "string"
        tol = 0.0
        prims = [f"{min_clear_rule:.1f} m", gt]

    task = VisualTask(
        task_id=task_id,
        family="architectural_floorplan",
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
