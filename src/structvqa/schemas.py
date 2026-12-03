from __future__ import annotations
from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field

Difficulty = Literal["easy", "medium", "hard"]
AnswerType = Literal["number", "integer", "string"]


class TextBox(BaseModel):
    label: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float


class RoomNode(BaseModel):
    id: str
    name: str
    category: Literal["habitable", "service_shaft", "corridor", "wet_area"]
    x: float
    y: float
    w: float
    h: float

    @property
    def area(self) -> float:
        return round(self.w * self.h, 2)


class DoorEdge(BaseModel):
    id: str
    room_a: str
    room_b: str
    orientation: Literal["horizontal", "vertical"]
    x: float
    y: float
    width: float = 0.9


class ColumnMarker(BaseModel):
    id: str
    x: float
    y: float
    edges: List[Literal["north", "south", "east", "west"]] = Field(default_factory=list)


class SceneGraph(BaseModel):
    task_id: str
    family: str
    seed: int
    difficulty: Difficulty
    units: str = "m"
    canvas_width_m: float = 16.0
    canvas_height_m: float = 11.0
    rooms: List[RoomNode] = Field(default_factory=list)
    doors: List[DoorEdge] = Field(default_factory=list)
    columns: List[ColumnMarker] = Field(default_factory=list)
    primitives: Dict[str, Any] = Field(default_factory=dict)
    title_block_rules: Dict[str, Any] = Field(default_factory=dict)
    rendered_text_boxes: List[TextBox] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class VisualTask(BaseModel):
    task_id: str
    family: str
    subtype: str
    seed: int
    difficulty: Difficulty
    image_path: str
    question: str
    answer_type: AnswerType
    ground_truth: str
    tolerance: float = 0.0
    required_visual_primitives: List[str] = Field(default_factory=list)
    reasoning_steps: List[str] = Field(default_factory=list)


class GateResult(BaseModel):
    gate: str
    passed: bool
    detail: str


class ValidationReport(BaseModel):
    task_id: str
    passed: bool
    gates: List[GateResult]
