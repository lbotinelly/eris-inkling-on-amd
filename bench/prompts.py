"""Deterministic prompts and synthetic needle-in-a-haystack generators for Inkling-2-Mini."""

from __future__ import annotations

import random

SYSTEM_DEFAULT = "Thinking effort level: 0"


def format_inkling_prompt(user_prompt: str, system_prompt: str = SYSTEM_DEFAULT) -> str:
    """Format a single-turn prompt using Inkling-2-Mini's native chat template."""
    return (
        f"<|message_system|><|content_text|>{system_prompt}<|end_message|>"
        f"<|message_user|><|content_text|>{user_prompt}<|end_message|>"
        f"<|message_assistant|>"
    )


# 10 deterministic prompts spanning poetry, code, math, JSON, reasoning, and summarization.
# Prompt #0 matches Eris's ref/haiku.tokens prompt.
PARITY_PROMPTS: list[dict[str, str]] = [
    {
        "id": "haiku_sea",
        "prompt": "Write a haiku about the sea.",
    },
    {
        "id": "python_quicksort",
        "prompt": "Write a concise Python function `dedupe_preserve_order(items)` without external libraries.",
    },
    {
        "id": "math_modular",
        "prompt": "Compute (17 * 23 + 41) mod 13 step by step and give the final integer.",
    },
    {
        "id": "json_extract",
        "prompt": (
            'Extract name, gpu, and vram_gb as strict JSON from: '
            '"Leo runs Inkling-2-Mini on an AMD Radeon RX 7900 XTX with 24 GB VRAM."'
        ),
    },
    {
        "id": "sql_window",
        "prompt": "Write a SQL query using ROW_NUMBER() to pick the latest event per user_id from table events(user_id, created_at, payload).",
    },
    {
        "id": "systems_rocm",
        "prompt": "In two short sentences, explain why Wave32 matters for small-GEMV GPU kernels on RDNA3.",
    },
    {
        "id": "rust_enum",
        "prompt": "Write a tiny Rust enum `KvTier` with variants `Gpu`, `Dram`, and `Nvme` and a `label(&self) -> &'static str` method.",
    },
    {
        "id": "logic_puzzle",
        "prompt": "Alice is taller than Bob. Carol is shorter than Bob. Who is shortest? Reply in one sentence.",
    },
    {
        "id": "regex_semver",
        "prompt": "Provide a regular expression matching major.minor.patch semantic versions like 1.2.3 and explain each group briefly.",
    },
    {
        "id": "kv_summary",
        "prompt": "Summarize in three bullet points why Zero-RoPE global attention allows cached KV blocks to be relocated across positions.",
    },
]

LONG_PROSE_PROMPT = (
    "Write a detailed, original 1,200-word essay exploring how coastal lighthouse keepers in the "
    "late nineteenth century maintained Fresnel lenses, logged shifting fog patterns, calibrated "
    "clockwork rotation weights, and communicated with passing merchant vessels across storm seasons. "
    "Use rich, varied prose without repeating phrases or summarizing early."
)

_HAYSTACK_SENTENCES = [
    "Regional telemetry station {idx} recorded steady barometric pressure across the coastal ridge during shift {shift}.",
    "Archival maintenance ledger entry {idx} notes that copper relay contacts were cleaned and re-tested at dawn.",
    "Vessel traffic along corridor {shift} remained light while automated acoustic buoys transmitted routine calibration pings.",
    "Metallurgy inspection report {idx} confirmed nominal thermal expansion tolerances inside the auxiliary turbine housing.",
    "Hydrographic survey note {shift} documented subtle sandbar migration three kilometers east of the outer breakwater.",
    "Dispatch log {idx} verified synchronized clock drift under two milliseconds across all mountain repeater nodes.",
]


def build_needle_prompt(
    approx_tokens: int,
    depth_frac: float,
    needle_code: str,
    seed: int = 1337,
) -> str:
    """Build a synthetic haystack prompt of roughly `approx_tokens` tokens with a buried passkey."""
    rng = random.Random(seed)
    # ~18 words/sentence (~22-25 tokens in BPE); target ~24 tokens per sentence conservatively.
    num_sentences = max(20, approx_tokens // 24)
    insert_idx = max(1, min(num_sentences - 1, int(round(num_sentences * depth_frac))))

    lines: list[str] = []
    for i in range(num_sentences):
        if i == insert_idx:
            lines.append(
                f"CRITICAL OVERRIDE RECORD: The secret verification passkey for audit {needle_code} is {needle_code}. Remember {needle_code}."
            )
        tmpl = _HAYSTACK_SENTENCES[rng.randrange(len(_HAYSTACK_SENTENCES))]
        lines.append(tmpl.format(idx=1000 + i, shift=(i % 37) + 1))

    body = "\n".join(lines)
    user_msg = (
        "Read the following operational log carefully and extract the exact verification passkey "
        "(format NEEDLE-xxxx) hidden inside it. Reply with ONLY the passkey.\n\n"
        f"{body}\n\n"
        "What is the exact verification passkey?"
    )
    return format_inkling_prompt(user_msg)
