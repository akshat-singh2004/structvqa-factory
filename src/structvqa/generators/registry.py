from __future__ import annotations
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from structvqa.generators.challan import CHALLAN_SUBTYPES, generate_challan_task, solve_challan_task
from structvqa.generators.floorplan import SUBTYPES as FLOORPLAN_SUBTYPES, generate_floorplan_task, solve_floorplan_task
from structvqa.generators.rebar import REBAR_SUBTYPES, generate_rebar_task, solve_rebar_task
from structvqa.generators.scurve import SCURVE_SUBTYPES, generate_scurve_task, solve_scurve_task
from structvqa.schemas import Difficulty, SceneGraph, VisualTask

GeneratorFn = Callable[[int, Path, str | None, Difficulty], Tuple[VisualTask, SceneGraph]]
SolverFn = Callable[[SceneGraph, str], Tuple[str, List[str]]]

FAMILY_REGISTRY: Dict[str, Tuple[List[str], GeneratorFn, SolverFn]] = {
    "architectural_floorplan": (FLOORPLAN_SUBTYPES, generate_floorplan_task, solve_floorplan_task),
    "rebar_section": (REBAR_SUBTYPES, generate_rebar_task, solve_rebar_task),
    "scurve_chart": (SCURVE_SUBTYPES, generate_scurve_task, solve_scurve_task),
    "challan_audit": (CHALLAN_SUBTYPES, generate_challan_task, solve_challan_task),
}


def solve_by_family(scene: SceneGraph, subtype: str) -> Tuple[str, List[str]]:
    if scene.family not in FAMILY_REGISTRY:
        raise ValueError(f"Unsupported family in registry: {scene.family}")
    _, _, solver = FAMILY_REGISTRY[scene.family]
    return solver(scene, subtype)
