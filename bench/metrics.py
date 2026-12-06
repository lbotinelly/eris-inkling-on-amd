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


def _entry_key(entry: dict[str, Any]) -> tuple[str, bool]:
    """Return a canonical token key preferring stable token IDs over surface text."""
    tok_id = entry.get("id")
    if tok_id is not None:
        return f"id:{tok_id}", True
    return f"tok:{entry.get('token', '')}", False


def _step_to_prob_map(top_logprobs: list[dict[str, Any]], eps: float = 1e-12) -> tuple[dict[str, float], bool]:
    """Convert a llama-server top_logprobs list into a normalized probability dictionary."""
    probs: dict[str, float] = {}
    all_ids = True
    for entry in top_logprobs:
        tok, used_id = _entry_key(entry)
        all_ids = all_ids and used_id
        lp = float(entry.get("logprob", -100.0))
        p = max(eps, math.exp(lp))
        probs[tok] = probs.get(tok, 0.0) + p
    total = sum(probs.values())
    if total > 0:
        for k in probs:
            probs[k] /= total
    return probs, all_ids


def compute_topk_kl(
    ref_prompts: list[dict[str, Any]],
    cand_prompts: list[dict[str, Any]],
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare greedy token parity and top-K KL(P_ref || P_cand) across aligned prompts.

    Uses stable token IDs whenever available (avoiding collisions when special tokens
    decode to empty strings). Also computes strictly prefix-locked `step0_mean_kl` /
    `step0_max_kl` and `first_diverge_step_mean` across prompts.
    """
    greedy_matches = 0
    total_tokens = 0
    kl_values: list[float] = []
    step0_kls: list[float] = []
    first_diverge_steps: list[int] = []
    used_id_steps = 0
    used_fallback_steps = 0
    prob_id_steps = 0
    prob_fallback_steps = 0
    matched_prompt_ids: list[str] = []

    cand_by_id = {p["id"]: p for p in cand_prompts}

    for ref in ref_prompts:
        cand = cand_by_id.get(ref["id"])
        if not cand:
            continue
        ref_steps = ref.get("steps", [])
        cand_steps = cand.get("steps", [])
        n = min(len(ref_steps), len(cand_steps))
        if n > 0:
            matched_prompt_ids.append(str(ref["id"]))
        diverged_at: int | None = None
        for i in range(n):
            total_tokens += 1
            r_id = ref_steps[i].get("id")
            c_id = cand_steps[i].get("id")
            if r_id is not None and c_id is not None:
                matched = r_id == c_id
                used_id_steps += 1
            else:
                matched = ref_steps[i].get("token") == cand_steps[i].get("token")
                used_fallback_steps += 1

            if matched:
                greedy_matches += 1
            elif diverged_at is None:
                diverged_at = i

            p_map, p_ids = _step_to_prob_map(ref_steps[i].get("top_logprobs", []), eps=eps)
            q_map, q_ids = _step_to_prob_map(cand_steps[i].get("top_logprobs", []), eps=eps)
            if not p_map or not q_map:
                continue
            if p_ids and q_ids:
                prob_id_steps += 1
            else:
                prob_fallback_steps += 1
                # Re-key by token text if one side lacks IDs so support aligns consistently.
                if p_ids != q_ids:
                    p_map = {
                        f"tok:{e.get('token', '')}": v
                        for e, v in zip(ref_steps[i].get("top_logprobs", []), p_map.values())
                    }
                    q_map = {
                        f"tok:{e.get('token', '')}": v
                        for e, v in zip(cand_steps[i].get("top_logprobs", []), q_map.values())
                    }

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
            kl = max(0.0, kl)
            kl_values.append(kl)
            if i == 0:
                step0_kls.append(kl)

        first_diverge_steps.append(diverged_at if diverged_at is not None else n)

    if prob_id_steps > 0 and prob_fallback_steps == 0:
        prob_support_mode = "id"
    elif prob_id_steps > 0:
        prob_support_mode = "mixed"
    elif prob_fallback_steps > 0:
        prob_support_mode = "token_fallback"
    else:
        prob_support_mode = "none"

    if used_id_steps > 0 and used_fallback_steps == 0 and prob_support_mode == "id":
        key_mode = "id"
    elif used_id_steps > 0 or prob_id_steps > 0:
        key_mode = "mixed"
    else:
        key_mode = "token_fallback"

    return {
        "metric_version": "v2_token_id_topk_surrogate",
        "token_key_mode": key_mode,
        "prob_support_key_mode": prob_support_mode,
        "unambiguous_token_ids": key_mode == "id",
        "ref_prompt_count": len(ref_prompts),
        "cand_prompt_count": len(cand_prompts),
        "matched_prompts": len(matched_prompt_ids),
        "matched_prompt_ids": matched_prompt_ids,
        "step0_prompts": len(step0_kls),
        "greedy_matches": greedy_matches,
        "total_tokens": total_tokens,
        "greedy_match_rate": (greedy_matches / total_tokens) if total_tokens else 0.0,
        "kl_steps": len(kl_values),
        "mean_kl": (sum(kl_values) / len(kl_values)) if kl_values else None,
        "max_kl": max(kl_values) if kl_values else None,
        "step0_mean_kl": (sum(step0_kls) / len(step0_kls)) if step0_kls else None,
        "step0_max_kl": max(step0_kls) if step0_kls else None,
        "first_diverge_step_mean": (
            sum(first_diverge_steps) / len(first_diverge_steps) if first_diverge_steps else None
        ),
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


def evaluate_gates(
    data: dict[str, Any],
    *,
    max_step0_kl: float = 0.5,
    max_shared_delta_mib: float = 512.0,
    expected_prompts: int = 10,
    min_prose_tokens: int = 128,
    min_prose_8grams: int = 32,
    require_token_id_mode: bool = True,
) -> dict[str, Any]:
    """Evaluate 4-tier acceptance gates explicitly as PASS, FAIL, or INCOMPLETE."""
    t1 = data.get("tier1_parity", {})
    t1a = t1.get("t1a_prompts", {})
    vs_ref = t1a.get("vs_reference") or {}
    matched_prompts = vs_ref.get("matched_prompts")
    step0_prompts = vs_ref.get("step0_prompts")
    kl_steps = vs_ref.get("kl_steps")
    key_mode = vs_ref.get("token_key_mode")
    if (
        not vs_ref
        or vs_ref.get("reference_file") == "self"
        or int(t1a.get("prompt_count") or 0) < expected_prompts
        or (matched_prompts is not None and int(matched_prompts) < expected_prompts)
        or (step0_prompts is not None and int(step0_prompts) < expected_prompts)
        or (kl_steps is not None and int(kl_steps) == 0)
        or (require_token_id_mode and key_mode is not None and key_mode != "id")
        or vs_ref.get("step0_mean_kl") is None
    ):
        parity_status = "INCOMPLETE"
    elif float(vs_ref["step0_mean_kl"]) <= max_step0_kl:
        parity_status = "PASS"
    else:
        parity_status = "FAIL"

    needle_map = t1.get("t1b_needle", {})
    if not isinstance(needle_map, dict) or not needle_map:
        needle_status = "INCOMPLETE"
    elif any(int(b.get("total") or 0) == 0 for b in needle_map.values()):
        needle_status = "INCOMPLETE"
    elif all(int(b.get("passed") or 0) == int(b.get("total") or 0) for b in needle_map.values()):
        needle_status = "PASS"
    else:
        needle_status = "FAIL"

    prose = t1.get("t1c_long_prose", {})
    if (
        prose.get("exact_dup8") is None
        or prose.get("near_dup8") is None
        or int(prose.get("tokens_predicted") or 0) < min_prose_tokens
        or int(prose.get("total_8grams") or 0) < min_prose_8grams
    ):
        prose_status = "INCOMPLETE"
    elif int(prose["exact_dup8"]) == 0 and int(prose["near_dup8"]) == 0:
        prose_status = "PASS"
    else:
        prose_status = "FAIL"

    t3 = data.get("tier3_resources", {})
    shared_samples = t3.get("shared_samples")
    if (
        t3.get("telemetry_available") is False
        or t3.get("shared_telemetry_available") is False
        or int(t3.get("samples") or 0) == 0
        or (shared_samples is not None and int(shared_samples) == 0)
        or t3.get("delta_shared_gpu_mem_mib") is None
    ):
        spill_status = "INCOMPLETE"
    elif float(t3["delta_shared_gpu_mem_mib"]) <= max_shared_delta_mib:
        spill_status = "PASS"
    else:
        spill_status = "FAIL"

    gates = {
        "parity_step0_kl": parity_status,
        "needle_recall": needle_status,
        "prose_antiloop": prose_status,
        "vram_no_spill": spill_status,
    }
    statuses = set(gates.values())
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "INCOMPLETE" in statuses:
        overall = "INCOMPLETE"
    else:
        overall = "PASS"

    return {
        "overall": overall,
        "gates": gates,
        "thresholds": {
            "max_step0_kl": max_step0_kl,
            "max_shared_delta_mib": max_shared_delta_mib,
            "expected_prompts": expected_prompts,
            "exact_dup8": 0,
            "near_dup8": 0,
        },
        "reference_file": vs_ref.get("reference_file"),
    }
