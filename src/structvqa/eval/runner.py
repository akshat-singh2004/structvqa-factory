from __future__ import annotations
import base64
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from structvqa.eval.grader import grade_prediction
from structvqa.schemas import VisualTask

SYSTEM_INSTRUCTION = (
    "You are evaluating an engineering visual reasoning benchmark. "
    "Read the image carefully, show brief reasoning (2-4 lines max), "
    "and end your response on the final line strictly with:\n"
    "FINAL_ANSWER: <exact value only, no units or extra words>"
)

BLIND_INSTRUCTION = (
    "You are running a text-only blind baseline (no image is provided). "
    "Attempt to guess the exact answer from the question alone. "
    "End your response strictly with:\n"
    "FINAL_ANSWER: <value>"
)


def _extract_retry_seconds(err_text: str, attempt: int) -> float:
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err_text)
    if m:
        return min(65.0, float(m.group(1)) + 2.0)
    m2 = re.search(r"retry in (\d+(?:\.\d+)?)s", err_text, flags=re.IGNORECASE)
    if m2:
        return min(65.0, float(m2.group(1)) + 2.0)
    return min(60.0, 12.0 * (2 ** attempt))


def _post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: int = 90,
    max_retries: int = 3,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    last_err = ""
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:500]
            last_err = f"HTTP {e.code}: {body}"
            # Do not retry hard daily quota exhaustion (limit: 0 or PerDay)
            is_daily_cap = "PerDay" in body or "limit: 0" in body
            if e.code in (429, 500, 502, 503, 504) and not is_daily_cap and attempt < max_retries:
                wait_s = _extract_retry_seconds(body, attempt)
                print(f"    [retry {attempt+1}/{max_retries}] HTTP {e.code} -> sleeping {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue
            raise RuntimeError(last_err) from e
        except Exception as e:
            last_err = str(e)
            if attempt < max_retries:
                wait_s = 6.0 * (attempt + 1)
                print(f"    [retry {attempt+1}/{max_retries}] {last_err[:80]} -> sleeping {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue
            raise RuntimeError(last_err) from e
    raise RuntimeError(last_err)


def _encode_png_b64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def _call_gemini(model_name: str, prompt: str, image_path: Optional[Path]) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    parts: List[Dict[str, Any]] = [{"text": prompt}]
    if image_path is not None:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "image/png",
                    "data": _encode_png_b64(image_path),
                }
            }
        )

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 2048},
    }
    resp = _post_json(url, payload, {"Content-Type": "application/json"})
    candidates = resp.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"No candidates returned: {resp}")
    out_parts = candidates[0].get("content", {}).get("parts", [])
    return "\n".join(p.get("text", "") for p in out_parts if p.get("text")).strip()


def _call_bedrock(model_name: str, prompt: str, image_path: Optional[Path]) -> str:
    """Invoke any AWS Bedrock multimodal model via Converse API (Nova, Claude, Llama Vision)."""
    try:
        import boto3  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install boto3 (`pip install boto3`) to use bedrock:* models") from exc

    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
    client = boto3.client("bedrock-runtime", region_name=region)

    content: List[Dict[str, Any]] = [{"text": prompt}]
    if image_path is not None:
        content.append(
            {"image": {"format": "png", "source": {"bytes": image_path.read_bytes()}}}
        )

    resp = client.converse(
        modelId=model_name,
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"temperature": 0.0, "maxTokens": 1024},
    )
    blocks = resp.get("output", {}).get("message", {}).get("content", [])
    return "\n".join(b.get("text", "") for b in blocks if b.get("text")).strip()


def _call_openai_compat(
    provider: str, model_name: str, prompt: str, image_path: Optional[Path]
) -> str:
    cfg = {
        "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
        "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
        "nvidia": ("https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY"),
        "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    }
    base_url, env_key = cfg[provider]
    api_key = os.getenv(env_key)
    if not api_key:
        raise RuntimeError(f"Missing {env_key} environment variable")

    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_path is not None:
        b64 = _encode_png_b64(image_path)
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )

    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": content}],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/structvqa-factory"
        headers["X-Title"] = "StructVQA-Factory"

    resp = _post_json(base_url, payload, headers)
    return resp["choices"][0]["message"]["content"].strip()


def _call_mock(mode: str, task: VisualTask) -> str:
    rng = random.Random(f"{mode}:{task.task_id}")
    if mode == "perfect":
        return f"Verified from scene geometry.\nFINAL_ANSWER: {task.ground_truth}"
    if mode == "blind-random":
        if task.answer_type == "integer":
            return f"Guessing without image.\nFINAL_ANSWER: {rng.choice([0, 1, 99])}"
        if task.answer_type == "number":
            return "Guessing without image.\nFINAL_ANSWER: 12.34"
        return "Guessing without image.\nFINAL_ANSWER: Unknown"
    fail_prob = {"easy": 0.15, "medium": 0.35, "hard": 0.55}[task.difficulty]
    if rng.random() > fail_prob:
        return f"Analyzed image features.\nFINAL_ANSWER: {task.ground_truth}"
    if task.answer_type == "integer":
        return f"Estimated count.\nFINAL_ANSWER: {int(float(task.ground_truth)) + 1}"
    if task.answer_type == "number":
        return f"Estimated value.\nFINAL_ANSWER: {float(task.ground_truth) + 2.5:.2f}"
    return "Estimated label.\nFINAL_ANSWER: M1"


def invoke_model(model_spec: str, task: VisualTask) -> Tuple[str, Optional[str], int]:
    """model_spec: provider:model_name (gemini:*, blind:*, bedrock:*, blind-bedrock:*, openrouter:*, groq:*, mock:*)."""
    t0 = time.perf_counter()
    if ":" not in model_spec:
        return "", f"Invalid model_spec '{model_spec}' (expected provider:model)", 0
    provider, model_name = model_spec.split(":", 1)
    provider = provider.strip().lower()

    is_blind = provider in ("blind", "blind-bedrock")
    prompt = f"{BLIND_INSTRUCTION if is_blind else SYSTEM_INSTRUCTION}\n\nQuestion: {task.question}"
    img_path = None if is_blind else Path(task.image_path)

    try:
        if provider == "mock":
            raw = _call_mock(model_name, task)
        elif provider == "gemini":
            raw = _call_gemini(model_name, prompt, img_path)
        elif provider == "blind":
            if model_name.startswith("mock-"):
                raw = _call_mock("blind-random", task)
            else:
                raw = _call_gemini(model_name, prompt, None)
        elif provider in ("bedrock", "blind-bedrock"):
            raw = _call_bedrock(model_name, prompt, img_path)
        elif provider in ("openai", "openrouter", "nvidia", "groq"):
            raw = _call_openai_compat(provider, model_name, prompt, img_path)
        else:
            raise RuntimeError(f"Unsupported provider '{provider}'")
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return raw, None, latency_ms
    except Exception as exc:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return "", str(exc), latency_ms


def load_tasks_from_dir(out_root: Path, limit: Optional[int] = None) -> List[VisualTask]:
    manifest_path = out_root / "manifest.json"
    tasks: List[VisualTask] = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest:
            t_path = Path(entry["dir"]) / "task.json"
            if t_path.exists():
                tasks.append(VisualTask.model_validate_json(t_path.read_text(encoding="utf-8")))
    else:
        for t_path in sorted(out_root.glob("task_*/task.json")):
            tasks.append(VisualTask.model_validate_json(t_path.read_text(encoding="utf-8")))
    return tasks[:limit] if limit else tasks


def summarize_results(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_model: Dict[str, Dict[str, Any]] = {}
    models = sorted({r["model"] for r in records})

    for m in models:
        m_recs = [r for r in records if r["model"] == m]
        total = len(m_recs)
        correct = sum(1 for r in m_recs if r["correct"])
        api_errors = sum(1 for r in m_recs if r["failure_type"] == "API_ERROR")
        avg_lat = round(sum(r["latency_ms"] for r in m_recs) / max(1, total), 1)

        fam_acc: Dict[str, Dict[str, Any]] = {}
        for fam in sorted({r["family"] for r in m_recs}):
            fr = [r for r in m_recs if r["family"] == fam]
            fc = sum(1 for r in fr if r["correct"])
            fam_acc[fam] = {
                "correct": fc,
                "total": len(fr),
                "accuracy_pct": round(100.0 * fc / max(1, len(fr)), 1),
            }

        diff_acc: Dict[str, Dict[str, Any]] = {}
        for diff in ("easy", "medium", "hard"):
            dr = [r for r in m_recs if r["difficulty"] == diff]
            if dr:
                dc = sum(1 for r in dr if r["correct"])
                diff_acc[diff] = {
                    "correct": dc,
                    "total": len(dr),
                    "accuracy_pct": round(100.0 * dc / len(dr), 1),
                }

        failures = defaultdict(int)
        for r in m_recs:
            if not r["correct"] and r["failure_type"]:
                failures[r["failure_type"]] += 1

        by_model[m] = {
            "correct": correct,
            "total": total,
            "accuracy_pct": round(100.0 * correct / max(1, total), 1),
            "api_errors": api_errors,
            "avg_latency_ms": avg_lat,
            "by_family": fam_acc,
            "by_difficulty": diff_acc,
            "failure_taxonomy": dict(failures),
        }

    return {
        "total_evaluations": len(records),
        "models_evaluated": models,
        "summary_by_model": by_model,
    }


def _persist(out_root: Path, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary = summarize_results(records)
    (out_root / "eval_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (out_root / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_evaluation(
    out_root: Path,
    model_specs: List[str],
    limit: Optional[int] = None,
    delay_sec: float = 0.0,
    resume: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    tasks = load_tasks_from_dir(out_root, limit=limit)
    if not tasks:
        raise RuntimeError(f"No generated tasks found in {out_root}")

    results_path = out_root / "eval_results.json"
    existing_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if resume and results_path.exists():
        try:
            prior = json.loads(results_path.read_text(encoding="utf-8"))
            for r in prior:
                # Keep valid completed predictions; always re-run previous API_ERROR entries
                if r.get("failure_type") != "API_ERROR":
                    existing_map[(r["model"], r["task_id"])] = r
        except Exception:
            existing_map = {}

    records: List[Dict[str, Any]] = []
    # Preserve completed records from other models not in current run (additive multi-provider runs!)
    active_set = set(model_specs)
    for (m, _tid), rec in existing_map.items():
        if m not in active_set:
            records.append(rec)

    for model_spec in model_specs:
        print(f"\n=== Evaluating {model_spec} on {len(tasks)} task(s) ===")
        for idx, task in enumerate(tasks, start=1):
            key = (model_spec, task.task_id)
            if key in existing_map:
                cached = existing_map[key]
                records.append(cached)
                st = "PASS" if cached["correct"] else f"FAIL ({cached['failure_type']})"
                print(f"  [{idx:02d}/{len(tasks):02d}] {task.task_id} | CACHED | PRED={cached['extracted_answer']} | {st}")
                continue

            raw, err, lat_ms = invoke_model(model_spec, task)
            correct, extracted, failure_type = grade_prediction(task, raw, err)
            status = "PASS" if correct else f"FAIL ({failure_type})"
            print(
                f"  [{idx:02d}/{len(tasks):02d}] {task.task_id} | GT={task.ground_truth} | PRED={extracted or 'ERR'} | {status}"
            )
            rec = {
                "model": model_spec,
                "task_id": task.task_id,
                "family": task.family,
                "subtype": task.subtype,
                "difficulty": task.difficulty,
                "ground_truth": task.ground_truth,
                "extracted_answer": extracted,
                "correct": correct,
                "failure_type": failure_type,
                "error": err,
                "latency_ms": lat_ms,
                "raw_response": raw[:800],
            }
            records.append(rec)
            _persist(out_root, records)
            if delay_sec > 0 and not model_spec.startswith("mock:"):
                time.sleep(delay_sec)

    summary = _persist(out_root, records)
    print("\n=== EVALUATION SUMMARY ===")
    for m, stats in summary["summary_by_model"].items():
        print(
            f"  {m:36s} | Acc: {stats['accuracy_pct']:5.1f}% ({stats['correct']}/{stats['total']}) | Avg: {stats['avg_latency_ms']}ms | Failures: {stats['failure_taxonomy']}"
        )
    return records, summary
