"""Parity, KL-divergence, anti-looping, needle, and result-schema metrics."""

from __future__ import annotations

import math
import re
from typing import Any

_WORD_RE = re.compile(r"[A-Za-z0-9_']+")


def compute_dup8(text: str, min_gap: int = 8, jaccard_threshold: float = 0.75) -> dict[str, int]:
    """Compute exact and near-duplicate 8-gram repetition counts over generated words."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < 8:
        return {"word_count": len(words), "total_8grams": 0, "exact_dup8": 0, "near_dup8": 0}

    windows = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
    window_sets = [frozenset(w) for w in windows]

    seen_exact: set[tuple[str, ...]] = set()
    exact_dup8 = 0
    near_dup8 = 0

    for idx, w in enumerate(windows):
        if w in seen_exact:
            exact_dup8 += 1
        seen_exact.add(w)

        if idx >= min_gap:
            cur = window_sets[idx]
            for prev_idx in range(idx - min_gap + 1):
                prev = window_sets[prev_idx]
                inter = len(cur & prev)
                union = len(cur) + len(prev) - inter
                if union > 0 and (inter / union) >= jaccard_threshold:
                    near_dup8 += 1
                    break

    return {
        "word_count": len(words),
        "total_8grams": len(windows),
        "exact_dup8": exact_dup8,
        "near_dup8": near_dup8,
    }


def _step_to_prob_map(top_logprobs: list[dict[str, Any]], eps: float = 1e-12) -> dict[str, float]:
    """Convert a llama-server top_logprobs list into a normalized probability dictionary."""
    probs: dict[str, float] = {}
    for entry in top_logprobs:
        tok = str(entry.get("token", entry.get("id", "")))
        lp = float(entry.get("logprob", -100.0))
        p = max(eps, math.exp(lp))
        probs[tok] = probs.get(tok, 0.0) + p
    total = sum(probs.values())
    if total > 0:
        for k in probs:
            probs[k] /= total
    return probs


def compute_topk_kl(
    ref_prompts: list[dict[str, Any]],
    cand_prompts: list[dict[str, Any]],
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare greedy token parity and top-K KL(P_ref || P_cand) across aligned prompts."""
    greedy_matches = 0
    total_tokens = 0
    kl_values: list[float] = []

    cand_by_id = {p["id"]: p for p in cand_prompts}

    for ref in ref_prompts:
        cand = cand_by_id.get(ref["id"])
        if not cand:
            continue
        ref_steps = ref.get("steps", [])
        cand_steps = cand.get("steps", [])
        n = min(len(ref_steps), len(cand_steps))
        for i in range(n):
            total_tokens += 1
            r_tok = ref_steps[i].get("token")
            c_tok = cand_steps[i].get("token")
            if r_tok == c_tok:
                greedy_matches += 1

            p_map = _step_to_prob_map(ref_steps[i].get("top_logprobs", []), eps=eps)
            q_map = _step_to_prob_map(cand_steps[i].get("top_logprobs", []), eps=eps)
            if not p_map or not q_map:
                continue

            support = set(p_map) | set(q_map)
            p_raw = {k: p_map.get(k, eps) for k in support}
            q_raw = {k: q_map.get(k, eps) for k in support}
            p_sum = sum(p_raw.values())
            q_sum = sum(q_raw.values())

            kl = 0.0
            for k in support:
                pk = p_raw[k] / p_sum
                qk = q_raw[k] / q_sum
                kl += pk * math.log(pk / qk)
            kl_values.append(max(0.0, kl))

    return {
        "greedy_matches": greedy_matches,
        "total_tokens": total_tokens,
        "greedy_match_rate": (greedy_matches / total_tokens) if total_tokens else 0.0,
        "kl_steps": len(kl_values),
        "mean_kl": (sum(kl_values) / len(kl_values)) if kl_values else None,
        "max_kl": max(kl_values) if kl_values else None,
    }


def check_needle_answer(response_text: str, needle_code: str) -> bool:
    """Return True if the exact needle code appears in the generated response."""
    return needle_code.upper() in response_text.upper()


REQUIRED_SECTIONS = ("meta", "hardware", "tier1_parity", "tier2_throughput", "tier3_resources")


def validate_result_schema(data: dict[str, Any]) -> list[str]:
    """Validate that a rung result dictionary has all required top-level and key nested fields."""
    errors: list[str] = []
    for key in REQUIRED_SECTIONS:
        if key not in data or not isinstance(data[key], dict):
            errors.append(f"Missing or non-dict top-level key: {key}")

    if "meta" in data and isinstance(data["meta"], dict):
        for k in ("run_id", "backend", "model_name", "timestamp_utc"):
            if not data["meta"].get(k):
                errors.append(f"meta.{k} is required")

    if "tier1_parity" in data and isinstance(data["tier1_parity"], dict):
        for k in ("t1a_prompts", "t1b_needle", "t1c_long_prose"):
            if k not in data["tier1_parity"]:
                errors.append(f"tier1_parity.{k} is required")

    if "tier2_throughput" in data and isinstance(data["tier2_throughput"], dict):
        for k in ("t2a_llama_bench", "t2b_batched_bench", "t2c_cold_prefill_ttft"):
            if k not in data["tier2_throughput"]:
                errors.append(f"tier2_throughput.{k} is required")

    if "tier3_resources" in data and isinstance(data["tier3_resources"], dict):
        for k in ("total_vram_mib", "peak_dedicated_vram_mib", "peak_shared_gpu_mem_mib"):
            if k not in data["tier3_resources"]:
                errors.append(f"tier3_resources.{k} is required")

    return errors
