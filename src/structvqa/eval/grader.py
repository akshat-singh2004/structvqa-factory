from __future__ import annotations
import re
from typing import Optional, Tuple

from structvqa.schemas import VisualTask


def extract_final_answer(raw_text: str, answer_type: str) -> str:
    if not raw_text:
        return ""
    text = raw_text.strip()

    # 1. Preferred explicit marker: FINAL_ANSWER: <value>
    m = re.search(r"FINAL_ANSWER\s*[:=]\s*(.+)", text, flags=re.IGNORECASE)
    candidate = m.group(1).strip() if m else text.splitlines()[-1].strip()

    # Clean markdown bolding, quotes, trailing period
    candidate = re.sub(r"[`*\"']", "", candidate).strip()
    candidate = re.sub(r"\.$", "", candidate).strip()

    if answer_type in ("number", "integer"):
        # Remove currency prefixes & thousand commas
        cleaned = candidate.replace(",", "")
        cleaned = re.sub(r"(?i)\b(?:inr|rs\.?|usd|sq\.?\s*m|sq\.?\s*mm|m\^2|mm\^2|m\^3|mm|m|bags|doors|%|percentage\s*points?)\b", "", cleaned)
        cleaned = cleaned.replace("₹", "").strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        if nums:
            return nums[0]
        # Fallback: scan full response for last number
        all_nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        return all_nums[-1] if all_nums else candidate

    # String answers: normalize month codes like "Month 4" -> "M4"
    m_month = re.fullmatch(r"(?i)(?:month\s*)?(m\d+)", candidate)
    if m_month:
        return m_month.group(1).upper()
    m_month_num = re.fullmatch(r"(?i)month\s*(\d+)", candidate)
    if m_month_num:
        return f"M{m_month_num.group(1)}"

    return candidate


def classify_failure(task: VisualTask, extracted: str, error: Optional[str]) -> str:
    if error:
        return "API_ERROR"
    if not extracted:
        return "FORMAT_PARSE_ERROR"

    if task.answer_type in ("number", "integer"):
        try:
            float(extracted)
        except ValueError:
            return "FORMAT_PARSE_ERROR"

    if task.subtype in ("door_traversal_bfs", "perimeter_column_count"):
        return "SPATIAL_GRAPH_ERROR"
    if task.subtype in ("total_steel_area_mm2", "bar_count_diff"):
        return "VISUAL_COUNTING_ERROR"
    if task.family == "scurve_chart":
        return "CHART_GRID_READING_ERROR"
    if task.family == "challan_audit" or task.subtype == "area_exclusion":
        return "CROSS_PANEL_ARITHMETIC_ERROR"
    if task.subtype in ("min_width_spec_audit", "cover_deficit_mm"):
        return "SPEC_RULE_GROUNDING_ERROR"
    return "OTHER_REASONING_ERROR"


def grade_prediction(
    task: VisualTask, raw_response: str, error: Optional[str] = None
) -> Tuple[bool, str, Optional[str]]:
    if error:
        return False, "", "API_ERROR"

    extracted = extract_final_answer(raw_response, task.answer_type)
    gt = task.ground_truth.strip()

    correct = False
    if task.answer_type == "number":
        try:
            correct = abs(float(extracted) - float(gt)) <= max(task.tolerance, 1e-6)
        except ValueError:
            correct = False
    elif task.answer_type == "integer":
        try:
            correct = abs(float(extracted) - float(gt)) <= 1e-6
        except ValueError:
            correct = False
    else:
        correct = extracted.strip().lower() == gt.strip().lower()

    failure_type = None if correct else classify_failure(task, extracted, error)
    return correct, extracted, failure_type
