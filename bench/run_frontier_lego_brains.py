"""Frontier Experiment 1: Zero-RoPE multi-cartridge hot-injection ('Lego Brains') and Tier-2 NVMe direct-query parity."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.provenance import collect_provenance
from bench.run_baseline import _build_env, _collect_hardware_info
from bench.run_hive_cartridges import _make_prose_with_needle
from bench.vram_monitor import ResourceMonitor, run_monitored_subprocess

FACTS = ("Copper Astrolabe", "AMBER-742", "Pier Nine-West", "COBALT-918")


def _build_harbor_lore(approx_tokens: int = 10000) -> str:
    header = "SYSTEM HEADER LOG ARCHIVE RECORD INIT ALPHA:\n"
    anchor = (
        "HARBOR DOSSIER (AURELIA ARCHIVE): The hydrographers meet weekly at The Copper Astrolabe, "
        "a quiet reading cafe beside the outer lighthouse. Station Aurelia's maritime weather beacon ID is AMBER-742.\n\n"
    )
    filler = (
        "Coastal chart addendum noting granite seawall soundings, brass barometer pressure gauges, "
        "kelp-line buoy moorings, and solar-battery inventory ledgers across outer estuary lighthouses. "
    )
    reps = max(32, approx_tokens // 34)
    mid = reps // 2
    return header + (filler * mid) + anchor + (filler * (reps - mid))


def _build_engineering_manual(approx_tokens: int = 10000) -> str:
    header = "SYSTEM HEADER LOG ARCHIVE RECORD INIT BRAVO:\n"
    anchor = (
        "ENGINEERING DOSSIER (VESSEL DRYDOCK): Drydock Berth is Pier Nine-West beside the gantry crane. "
        "The standard bronze turbine serial number is COBALT-918.\n\n"
    )
    filler = (
        "High-pressure bronze valve specification detailing steam manifold gaskets, flyball governor springs, "
        "bilge-pump strainer clearances, and shipyard micrometer alignment tolerances for steel hulls. "
    )
    reps = max(32, approx_tokens // 34)
    mid = reps // 2
    return header + (filler * mid) + anchor + (filler * (reps - mid))


def _check_facts(text: str) -> dict[str, Any]:
    low = text.lower()
    hits = {f: (f.lower() in low) for f in FACTS}
    return {
        "facts": hits,
        "hits": sum(1 for v in hits.values() if v),
        "total": len(FACTS),
        "all_recalled": all(hits.values()),
    }


def _run_lego_brains_part1a(
    arena_exe: Path,
    model_path: Path,
    workdir: Path,
    env: dict[str, str],
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    in_path = workdir / "lego_brains_in.jsonl"
    out_path = workdir / "lego_brains_out.jsonl"
    cart_a_nvme = (workdir / "cart_a.gkv").as_posix()
    cart_b_nvme = (workdir / "cart_b.gkv").as_posix()

    doc_a = _build_harbor_lore(10000)
    doc_b = _build_engineering_manual(10000)
    live_opener = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>I am about to inspect the harbor dossier and engineering manual you have loaded. "
        "Keep every exact name and code word ready."
    )
    synthesis_question = (
        "\n\nNow answer in four brief bullet points using exact facts from the records:\n"
        "1. Which reading cafe beside the outer lighthouse do the hydrographers meet at?\n"
        "2. What is Station Aurelia's maritime weather beacon ID?\n"
        "3. Which drydock berth is beside the gantry crane?\n"
        "4. What is the standard bronze turbine serial number?<|end_message|><|message_assistant|><|content_text|>"
    )

    ops: list[dict[str, Any]] = [
        # Precompile Cart A (global KV stripped of 8 header sink tokens) to RAM and NVMe
        {"op": "create", "seq": 0, "text": doc_a},
        {"op": "save_global_kv", "seq": 0, "path": "ram://cart_a", "bos_strip_tokens": 8},
        {"op": "save_global_kv", "seq": 0, "path": cart_a_nvme, "bos_strip_tokens": 0},
        {"op": "drop", "seq": 0},
        # Precompile Cart B to RAM and NVMe
        {"op": "create", "seq": 0, "text": doc_b},
        {"op": "save_global_kv", "seq": 0, "path": "ram://cart_b", "bos_strip_tokens": 8},
        {"op": "save_global_kv", "seq": 0, "path": cart_b_nvme, "bos_strip_tokens": 0},
        {"op": "drop", "seq": 0},
        # Arm 1: RAM stacked A + B hot-injection into live session
        {"op": "create", "seq": 0, "text": live_opener},
        {"op": "inject_global_kv", "dst_seq": 0, "path": "ram://cart_a", "keep_tail": 1024},
        {"op": "inject_global_kv", "dst_seq": 0, "path": "ram://cart_b", "keep_tail": 1024},
        {"op": "append", "seq": 0, "text": synthesis_question, "add_special": False},
        {"op": "query", "seq": 0, "n": 160},
        {"op": "drop", "seq": 0},
        # Arm 2: NVMe stacked A + B hot-injection into live session
        {"op": "create", "seq": 0, "text": live_opener},
        {"op": "inject_global_kv", "dst_seq": 0, "path": cart_a_nvme, "keep_tail": 1024},
        {"op": "inject_global_kv", "dst_seq": 0, "path": cart_b_nvme, "keep_tail": 1024},
        {"op": "append", "seq": 0, "text": synthesis_question, "add_special": False},
        {"op": "query", "seq": 0, "n": 160},
        {"op": "drop", "seq": 0},
        # Arm 3: Reversed-order RAM stacked B + A hot-injection (Zero-RoPE order invariance)
        {"op": "create", "seq": 0, "text": live_opener},
        {"op": "inject_global_kv", "dst_seq": 0, "path": "ram://cart_b", "keep_tail": 1024},
        {"op": "inject_global_kv", "dst_seq": 0, "path": "ram://cart_a", "keep_tail": 1024},
        {"op": "append", "seq": 0, "text": synthesis_question, "add_special": False},
        {"op": "query", "seq": 0, "n": 160},
        {"op": "drop", "seq": 0},
        # Arm 4: Cold joint prefill control (no cartridges)
        {"op": "create", "seq": 0, "text": live_opener + "\n\n" + doc_a + "\n\n" + doc_b + synthesis_question},
        {"op": "query", "seq": 0, "n": 160},
        {"op": "drop", "seq": 0},
        {"op": "ram_stats"},
    ]
    in_path.write_text("\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8")

    cmd = [
        str(arena_exe),
        "--model", str(model_path),
        "--in", str(in_path),
        "--out", str(out_path),
        "--n-ctx", "49152",
        "--n-batch", "512",
        "--n-ubatch", "512",
        "--n-seq-max", "4",
        "--ctk", "q4_0",
        "--ctv", "q4_0",
        "--cold-moe-layers", "0",
        "--ram-cache-mib", "4096",
        "--dma-staging-mib", "256",
    ]
    proc = run_monitored_subprocess(cmd, env=env, monitor=monitor, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"kv_arena_cli Part 1A failed ({proc.returncode}): {proc.stderr[-1200:]}")

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    saves = [r for r in rows if r.get("op") == "save_global_kv"]
    injects = [r for r in rows if r.get("op") == "inject_global_kv"]
    appends = [r for r in rows if r.get("op") == "append"]
    creates = [r for r in rows if r.get("op") == "create"]
    queries = [r for r in rows if r.get("op") == "query"]
    ram_stats = [r for r in rows if r.get("op") == "ram_stats"]

    # creates layout: [cartA, cartB, arm1_opener, arm2_opener, arm3_opener, arm4_cold_joint]
    cold_create = creates[5] if len(creates) > 5 else {}
    cold_prefill_ms = float(cold_create.get("prefill_ms") or 0.0)

    def _arm_summary(label: str, inj_slice: list[dict[str, Any]], q_row: dict[str, Any], app_row: dict[str, Any]) -> dict[str, Any]:
        inj_ms = round(sum(float(x.get("total_ms") or 0.0) for x in inj_slice), 2)
        dma_ms = round(sum(float(x.get("dma_ms") or 0.0) for x in inj_slice), 2)
        q_text = str(q_row.get("text", ""))
        return {
            "arm": label,
            "inject_total_ms": inj_ms,
            "inject_dma_ms": dma_ms,
            "inject_speedup_vs_cold_prefill": round(cold_prefill_ms / max(0.01, inj_ms), 1) if cold_prefill_ms else None,
            "n_docs_injected": len(inj_slice),
            "n_live_after": inj_slice[-1].get("n_live_after") if inj_slice else None,
            "question_append_ms": app_row.get("prefill_ms"),
            "query_latency_ms": q_row.get("latency_ms"),
            "query_ttft_ms": q_row.get("ttft_ms"),
            "response_text": q_text,
            "recall": _check_facts(q_text),
            "inject_ops": inj_slice,
        }

    return {
        "cartridges": saves,
        "ram_stacked_ab": _arm_summary("ram_stacked_ab", injects[0:2], queries[0] if len(queries) > 0 else {}, appends[0] if len(appends) > 0 else {}),
        "nvme_stacked_ab": _arm_summary("nvme_stacked_ab", injects[2:4], queries[1] if len(queries) > 1 else {}, appends[1] if len(appends) > 1 else {}),
        "ram_reversed_ba": _arm_summary("ram_reversed_ba", injects[4:6], queries[2] if len(queries) > 2 else {}, appends[2] if len(appends) > 2 else {}),
        "cold_joint_control": {
            "arm": "cold_joint_control",
            "n_tokens": cold_create.get("n_tokens"),
            "cold_prefill_ms": round(cold_prefill_ms, 2),
            "query_latency_ms": queries[3].get("latency_ms") if len(queries) > 3 else None,
            "response_text": queries[3].get("text", "") if len(queries) > 3 else "",
            "recall": _check_facts(str(queries[3].get("text", ""))) if len(queries) > 3 else {},
        },
        "ram_stats": ram_stats[-1] if ram_stats else {},
    }


def _run_nvme_tier2_direct_query_part1b(
    arena_exe: Path,
    model_path: Path,
    workdir: Path,
    env: dict[str, str],
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    tier2_dir = workdir / "nvme-tier2"
    if tier2_dir.exists():
        shutil.rmtree(tier2_dir, ignore_errors=True)
    tier2_dir.mkdir(parents=True, exist_ok=True)

    in_path = workdir / "nvme_tier2_in.jsonl"
    out_path = workdir / "nvme_tier2_out.jsonl"
    prompt_big = _make_prose_with_needle(30000, "ZIRCON-884")

    # --ram-cache-mib 256 cannot hold a ~420 MiB 30k-tok full state blob, triggering direct_nvme spill with NvmeHeader logits_ok!
    ops = [
        {"op": "create", "seq": 0, "text": prompt_big},
        {"op": "swap_save", "seq": 0, "path": "ram://evict_test"},
        {"op": "query", "seq": 0, "n": 16},
        {"op": "drop", "seq": 0},
        {"op": "swap_load", "seq": 0, "path": "ram://evict_test"},
        {"op": "query", "seq": 0, "n": 16},
        {"op": "drop", "seq": 0},
        {"op": "ram_stats"},
    ]
    in_path.write_text("\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8")

    cmd = [
        str(arena_exe),
        "--model", str(model_path),
        "--in", str(in_path),
        "--out", str(out_path),
        "--n-ctx", "49152",
        "--n-batch", "512",
        "--n-ubatch", "512",
        "--n-seq-max", "3",
        "--ctk", "q4_0",
        "--ctv", "q4_0",
        "--cold-moe-layers", "0",
        "--ram-cache-mib", "256",
        "--dma-staging-mib", "256",
        "--nvme-cache-dir", str(tier2_dir),
    ]
    proc = run_monitored_subprocess(cmd, env=env, monitor=monitor, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"kv_arena_cli Part 1B failed ({proc.returncode}): {proc.stderr[-1200:]}")

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    queries = [r for r in rows if r.get("op") == "query"]
    ref_q = queries[0] if len(queries) > 0 else {}
    nvme_q = queries[1] if len(queries) > 1 else {}
    load_row = next((r for r in rows if r.get("op") == "swap_load"), {})
    save_row = next((r for r in rows if r.get("op") == "swap_save"), {})
    create_row = next((r for r in rows if r.get("op") == "create"), {})
    ram_stats = next((r for r in rows if r.get("op") == "ram_stats"), {})

    ref_toks = ref_q.get("tokens", [])
    nvme_toks = nvme_q.get("tokens", [])
    return {
        "n_tokens": create_row.get("n_tokens"),
        "prefill_ms": create_row.get("prefill_ms"),
        "swap_save": save_row,
        "swap_load": load_row,
        "nvme_direct_query_exact_continuation": bool(ref_toks) and (ref_toks == nvme_toks),
        "nvme_logits_from_cache": nvme_q.get("from_cache"),
        "ref_text": ref_q.get("text"),
        "nvme_text": nvme_q.get("text"),
        "ref_tokens": ref_toks,
        "nvme_tokens": nvme_toks,
        "needle_recalled": "ZIRCON-884" in str(nvme_q.get("text", "")).upper(),
        "ram_stats": ram_stats,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frontier 1: Zero-RoPE Lego Brains + Tier-2 NVMe direct query.")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "results" / "frontier_lego_brains_win.json")
    args = ap.parse_args(argv)

    arena_exe = _REPO_ROOT / "work" / "llama-hive" / "build-hip" / "bin" / "kv_arena_cli.exe"
    model_path = _REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL-requant.gguf"
    if not arena_exe.exists() or not model_path.exists():
        raise FileNotFoundError(f"Missing binary or model: {arena_exe}, {model_path}")

    env = _build_env([str(_REPO_ROOT / "work" / "rocm-sdk" / "bin")])
    env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    env["INKLING_LIVE_WHT_KV"] = "global"
    env["INKLING_LIVE_WHT_RADEMACHER"] = "1"
    env["GGML_CUDA_INKLING_EXACT_ATTNRES"] = "1"
    env["INKLING_KV_TYPE_SWA"] = "f16"
    env["INKLING_FATTN_VEC_GQA3"] = "1"
    env["INKLING_FATTN_VEC_GQA3_MAX_B"] = "1"

    hw = _collect_hardware_info(_REPO_ROOT / "work" / "llama-hive" / "build-hip" / "bin" / "llama-bench.exe", env)
    workdir = _REPO_ROOT / "work" / "ikv-pool" / "frontier1"

    with ResourceMonitor(total_vram_mib=hw["total_vram_mib"], interval_sec=1.0) as monitor:
        print("[frontier-1] Running Part 1A: Zero-RoPE Lego Brains multi-cartridge hot-injection...", flush=True)
        part1a = _run_lego_brains_part1a(arena_exe, model_path, workdir, env, monitor)
        for key in ("ram_stacked_ab", "nvme_stacked_ab", "ram_reversed_ba", "cold_joint_control"):
            arm = part1a[key]
            print(f"  -> {key}: hits={arm['recall'].get('hits')}/4, inject_ms={arm.get('inject_total_ms')}, speedup={arm.get('inject_speedup_vs_cold_prefill')}x", flush=True)

        print("[frontier-1] Running Part 1B: Tier-2 NVMe eviction + direct query exactness...", flush=True)
        part1b = _run_nvme_tier2_direct_query_part1b(arena_exe, model_path, workdir, env, monitor)
        print(
            f"  -> exact={part1b['nvme_direct_query_exact_continuation']}, needle={part1b['needle_recalled']}, "
            f"spills={part1b['ram_stats'].get('nvme_spills')}, hits={part1b['ram_stats'].get('nvme_hits')}, "
            f"load_ms={part1b['swap_load'].get('swap_load_ms')}",
            flush=True,
        )

    payload = {
        "meta": {
            "kind": "frontier_lego_brains",
            "model_name": model_path.name,
            "gpu": hw.get("gpu"),
            "driver": hw.get("driver"),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "provenance": collect_provenance(
            exe_path=arena_exe,
            model_path=model_path,
            command=[str(arena_exe), "--model", str(model_path)],
            env=env,
        ),
        "part1a_lego_brains": part1a,
        "part1b_nvme_tier2_direct_query": part1b,
        "tier3_resources": monitor.summary(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(workdir, ignore_errors=True)
    print(f"[frontier-1] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
