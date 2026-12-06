"""Benchmark construct-llama-hive WHT-KV4 (ikv_wht_cli), staged kv_arena swaps, and 3.12M TwoTierWhtPool on AMD HIP."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_HIVE_ROOT = _REPO_ROOT / "work" / "construct-llama-hive"
if str(_HIVE_ROOT) not in sys.path:
    sys.path.insert(0, str(_HIVE_ROOT))

from bench.provenance import collect_provenance
from bench.run_baseline import _build_env, _collect_hardware_info
from bench.vram_monitor import ResourceMonitor, run_monitored_subprocess


def _make_prose_with_needle(approx_tokens: int, needle_code: str) -> str:
    para = (
        "Northern maritime observatory logbook entry recording barometric pressure, "
        "salinity gradients, subsurface current velocity, and acoustic beacon telemetry "
        "across coastal fjord stations during winter solstice calibration surveys. "
    )
    # ~34 tokens per repetition
    reps = max(16, approx_tokens // 34)
    prefix = (
        f"ARCHIVE-MANIFEST: the primary calibration codeword for station Aurelia is {needle_code}.\n\n"
    )
    body = para * reps + "\nQuestion: What is the primary calibration codeword for station Aurelia?\nAnswer:"
    return prefix + body


def _run_ikv_wht(
    ikv_exe: Path,
    model_path: Path,
    env: dict[str, str],
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    out_json = _REPO_ROOT / "work" / "ikv_wht_cli_out.json"
    if out_json.exists():
        out_json.unlink()
    cmd = [
        str(ikv_exe),
        "--model",
        str(model_path),
        "--n-ctx",
        "16384",
        "--n-batch",
        "2048",
        "--out",
        str(out_json),
    ]
    proc = run_monitored_subprocess(cmd, env=env, monitor=monitor, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"ikv_wht_cli failed ({proc.returncode}): {proc.stderr[-1200:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _run_kv_arena_case(
    arena_exe: Path,
    model_path: Path,
    n_ctx: int,
    approx_tokens: int,
    label: str,
    needle: str,
    workdir: Path,
    env: dict[str, str],
    monitor: ResourceMonitor,
    include_nvme: bool = True,
    include_cartridge_bos: bool = False,
) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    in_path = workdir / f"script_{label}.jsonl"
    out_path = workdir / f"results_{label}.jsonl"
    prompt = _make_prose_with_needle(approx_tokens, needle)
    key = f"ram://hive_{label}"
    nvme_path = (workdir / f"swap_{label}.ikv").as_posix()

    ops: list[dict[str, Any]] = [
        {"op": "create", "seq": 0, "text": prompt},
        {"op": "swap_save", "seq": 0, "path": key},
    ]
    if include_nvme:
        ops.append({"op": "swap_save", "seq": 0, "path": nvme_path})
    ops.extend(
        [
            {"op": "query", "seq": 0, "n": 10},
            {"op": "drop", "seq": 0},
        ]
    )
    if include_nvme:
        ops.extend(
            [
                {"op": "swap_load", "seq": 0, "path": nvme_path},
                {"op": "drop", "seq": 0},
            ]
        )
    ops.extend(
        [
            {"op": "swap_load", "seq": 1, "path": key},
            {"op": "query", "seq": 1, "n": 10},
            {"op": "drop", "seq": 1},
        ]
    )
    if include_cartridge_bos:
        cart_text = _make_prose_with_needle(3200, "OBSIDIAN")
        ops.extend(
            [
                {
                    "op": "compile_cartridge",
                    "seq": 1,
                    "text": cart_text,
                    "add_special": False,
                    "bos_strip": 8,
                    "path": "ram://hive_cart_bos",
                },
                {"op": "drop", "seq": 1},
                {"op": "swap_load", "seq": 1, "path": "ram://hive_cart_bos"},
                {"op": "query", "seq": 1, "n": 12},
                {"op": "drop", "seq": 1},
            ]
        )
    ops.append({"op": "ram_stats"})

    in_path.write_text("\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8")
    cmd = [
        str(arena_exe),
        "--model",
        str(model_path),
        "--in",
        str(in_path),
        "--out",
        str(out_path),
        "--n-ctx",
        str(n_ctx),
        "--n-batch",
        "512",
        "--n-ubatch",
        "512",
        "--n-seq-max",
        "3",
        "--ctk",
        "q4_0",
        "--ctv",
        "q4_0",
        "--cold-moe-layers",
        "0",
        "--ram-cache-mib",
        "6144",
        "--dma-staging-mib",
        "256",
    ]
    proc = run_monitored_subprocess(cmd, env=env, monitor=monitor, timeout=1200)
    if proc.returncode != 0:
        raise RuntimeError(f"kv_arena_cli ({label}) failed ({proc.returncode}): {proc.stderr[-1200:]}")
    stdout = proc.stdout

    summary = json.loads(stdout[stdout.find("{") :])
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def find_row(op_name: str, path: str | None = None) -> dict[str, Any]:
        for r in rows:
            if r.get("op") != op_name:
                continue
            if path is not None and r.get("path") != path:
                continue
            return r
        return {}

    save_row = find_row("swap_save", key)
    dram_load_row = find_row("swap_load", key)
    nvme_load_row = find_row("swap_load", nvme_path) if include_nvme else {}
    queries = [r for r in rows if r.get("op") == "query"]
    ref_q = queries[0] if len(queries) >= 1 else {}
    dram_q = queries[1] if len(queries) >= 2 else {}
    cart_idx = 2
    ram_stats_row = find_row("ram_stats")
    nvme_file = Path(nvme_path)
    nvme_bytes = nvme_file.stat().st_size if nvme_file.exists() else 0
    if nvme_file.exists():
        nvme_file.unlink()

    cart_row = find_row("compile_cartridge") if include_cartridge_bos else {}
    cart_q = queries[cart_idx] if (include_cartridge_bos and len(queries) > cart_idx) else {}

    create_row = find_row("create")
    ref_toks = ref_q.get("tokens", [])
    dram_toks = dram_q.get("tokens", [])
    dram_exact = bool(ref_toks) and (ref_toks == dram_toks)

    prefill_ms = float(create_row.get("prefill_ms") or create_row.get("latency_ms") or 0.0)
    save_ms = float(save_row.get("swap_save_ms") or save_row.get("latency_ms") or 0.0)
    dram_load_ms = float(dram_load_row.get("swap_load_ms") or dram_load_row.get("latency_ms") or 0.0)
    nvme_load_ms = (
        float(nvme_load_row.get("swap_load_ms") or nvme_load_row.get("latency_ms") or 0.0)
        if include_nvme
        else None
    )

    out: dict[str, Any] = {
        "label": label,
        "needle": needle,
        "n_tokens": create_row.get("n_tokens"),
        "query_tokens": len(ref_toks) if ref_toks else 10,
        "prefill_ms": round(prefill_ms, 2),
        "swap_save_dram_ms": round(save_ms, 2),
        "swap_bytes": save_row.get("bytes"),
        "dram_load_ms": round(dram_load_ms, 2),
        "nvme_load_ms": round(nvme_load_ms, 2) if nvme_load_ms is not None else None,
        "nvme_file_bytes": nvme_bytes,
        "dram_speedup_vs_cold_prefill": round(prefill_ms / max(0.01, dram_load_ms), 1),
        "nvme_speedup_vs_cold_prefill": round(prefill_ms / max(0.01, nvme_load_ms), 1) if nvme_load_ms is not None else None,
        "greedy_exact_continuation": dram_exact,
        "dram_greedy_exact_continuation": dram_exact,
        "nvme_queried": False,
        "nvme_greedy_exact_continuation": None,
        "nvme_query_note": "Upstream kv_arena_cli op_query fails on uncached-logit disk swap_load due to [0,-1) scratch copy position collision; NVMe timing measured independently of DRAM query.",
        "needle_recalled": needle in str(dram_q.get("text", "")).upper(),
        "dram_needle_recalled": needle in str(dram_q.get("text", "")).upper(),
        "nvme_needle_recalled": None,
        "ref_query_tokens": ref_toks,
        "dram_query_tokens": dram_toks,
        "dma_staging_pinned": summary.get("dma_staging_pinned"),
        "ram_stats": ram_stats_row,
    }
    if include_cartridge_bos:
        out["bos_strip_cartridge"] = {
            "compile_ms": cart_row.get("compile_ms", cart_row.get("latency_ms")),
            "bytes": cart_row.get("bytes"),
            "bos_strip": cart_row.get("bos_strip"),
            "query_text": cart_q.get("text"),
            "needle_recalled": "OBSIDIAN" in str(cart_q.get("text", "")).upper(),
        }
    return out


def _run_two_tier_wht_pool() -> dict[str, Any]:
    from hive import wht_pool

    sessions = tuple((f"orch{i}", 240_000) for i in range(4)) + tuple((f"worker{i:02d}", 180_000) for i in range(12))
    store_root = _REPO_ROOT / "work" / "ikv-pool"
    if store_root.exists():
        shutil.rmtree(store_root, ignore_errors=True)
    store_root.mkdir(parents=True, exist_ok=True)
    ram_cap = 6656 * 1024 * 1024  # 6.5 GiB Tier-1 DRAM cap matching M10

    t0 = time.perf_counter()
    try:
        pool = wht_pool.TwoTierWhtPool(ram_cap, tier2_dir=store_root, no_buffering=False)
        try:
            wht_pool.populate_sessions(pool, sessions, seed=20261128)
            shared = [wht_pool.synthetic_page(1_000_000 + i, seed=5) for i in range(16)]
            for page in shared:
                for name, _ in sessions:
                    pool.put_page(page, session=name)
            needle = wht_pool.synthetic_page(9_999_999, seed=13)
            needle_digest = pool.put_page(needle, session=sessions[0][0])
            pool.evict_to_tier2(needle_digest)

            dram_worker = pool.swap_session(sessions[-1][0], 180_000, promote=False)
            nvme_100 = pool.swap_session(sessions[0][0], 100_000, promote=False)
            nvme_240 = pool.swap_session(sessions[0][0], 240_000, promote=False)

            digests = list(pool._records)
            sample = digests[:: max(1, len(digests) // 200)][:200]
            ok = sum(1 for d in sample if pool.reconstruct(d)[1])
            _, needle_ok = pool.reconstruct(needle_digest)
            pct = 100.0 * ok / max(1, len(sample)) if needle_ok else 0.0
            stats = pool.stats()
        finally:
            pool.close()
    finally:
        shutil.rmtree(store_root, ignore_errors=True)
    wall_s = time.perf_counter() - t0
    return {
        "synthetic_storage_test": True,
        "no_buffering": False,
        "sample_size": len(sample),
        "unique_tokens": stats["unique_tokens"],
        "unique_pages": stats["unique_pages"],
        "tier1_pages": stats["tier1_pages"],
        "tier1_mib": round(stats["tier1_mib"], 2),
        "tier2_pages": stats["tier2_pages"],
        "tier2_mib": round(stats["tier2_mib"], 2),
        "dedup_hits": stats["dedup_hits"],
        "process_rss_mib": round(float(stats.get("process_rss_mib") or 0.0), 2),
        "dram_session": sessions[-1][0],
        "dram_requested_tokens": 180_000,
        "dram_actual_tokens": dram_worker.get("tokens") or dram_worker.get("n_tokens"),
        "swap_dram_worker_ms": round(dram_worker["elapsed_ms"], 2),
        "swap_100k_nvme_ms": round(nvme_100["elapsed_ms"], 2),
        "nvme_100k_actual_tokens": nvme_100.get("tokens") or nvme_100.get("n_tokens"),
        "swap_240k_nvme_ms": round(nvme_240["elapsed_ms"], 2),
        "nvme_240k_actual_tokens": nvme_240.get("tokens") or nvme_240.get("n_tokens"),
        "needle_reconstruction_pct": pct,
        "wall_s": round(wall_s, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark WHT-KV4, kv_arena swaps, and 3.12M warm pool on HIP.")
    ap.add_argument("--bin-dir", type=Path, default=Path("work/llama-hive/build-hip/bin"))
    ap.add_argument("--model", type=Path, default=Path("models/Inkling-2-Mini-IQ4_NL-requant.gguf"))
    ap.add_argument("--adapter-luid", default=None)
    ap.add_argument("--out", type=Path, default=Path("results/rung4b_hive_cartridges_hip_win.json"))
    args = ap.parse_args()

    extra_paths = [str(_REPO_ROOT / "work" / "rocm-sdk" / "bin")]
    env = _build_env(extra_paths)
    # Match full 0001-0005 stack env
    env["GGML_CUDA_INKLING_EXACT_ATTNRES"] = "1"
    env["INKLING_KV_TYPE_SWA"] = "f16"
    env["INKLING_LIVE_WHT_KV"] = "global"
    env["INKLING_LIVE_WHT_RADEMACHER"] = "1"
    env["INKLING_FATTN_VEC_GQA3"] = "1"
    env["INKLING_FATTN_VEC_GQA3_MAX_B"] = "1"

    bench_exe = args.bin_dir / "llama-bench.exe"
    ikv_exe = args.bin_dir / "ikv_wht_cli.exe"
    arena_exe = args.bin_dir / "kv_arena_cli.exe"
    hw = _collect_hardware_info(bench_exe, env)

    with ResourceMonitor(total_vram_mib=hw["total_vram_mib"], interval_sec=1.0, adapter_luid=args.adapter_luid) as monitor:
        print("[rung4b] 1/3 Running ikv_wht_cli (WHT-KV4 + HIP 2-bit page scan)...", flush=True)
        wht_summary = _run_ikv_wht(ikv_exe, args.model, env, monitor)
        print(
            f"[rung4b]   WHT scan 256k={wht_summary['page_scan']['256k']['ms']:.3f}ms, 1M={wht_summary['page_scan']['1m']['ms']:.3f}ms",
            flush=True,
        )

        print("[rung4b] 2/3 Running kv_arena_cli staged DRAM vs NVMe swaps...", flush=True)
        arena_cases: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="hive_arena_", dir=str(_REPO_ROOT / "work")) as td:
            wdir = Path(td)
            for label, n_ctx, approx_tok, needle, inc_bos in [
                ("32k", 65536, 32000, "COBALT", True),
                ("100k", 131072, 100000, "VERMILION", False),
            ]:
                try:
                    c = _run_kv_arena_case(
                        arena_exe,
                        args.model,
                        n_ctx=n_ctx,
                        approx_tokens=approx_tok,
                        label=label,
                        needle=needle,
                        workdir=wdir,
                        env=env,
                        monitor=monitor,
                        include_nvme=True,
                        include_cartridge_bos=inc_bos,
                    )
                    print(
                        f"[rung4b]   arena {label} ({c['n_tokens']} tok): cold={c['prefill_ms']:.1f}ms, DRAM={c['dram_load_ms']:.2f}ms ({c['dram_speedup_vs_cold_prefill']}x), NVMe={c['nvme_load_ms']:.2f}ms, exact={c['greedy_exact_continuation']}, needle={c['needle_recalled']}",
                        flush=True,
                    )
                    arena_cases.append(c)
                except Exception as exc:
                    print(f"[rung4b]   arena {label} ERROR: {exc}", flush=True)
                    arena_cases.append({"label": label, "error": str(exc)})

    print("[rung4b] 3/3 Running 3.12M TwoTierWhtPool benchmark...", flush=True)
    pool_summary = _run_two_tier_wht_pool()
    print(
        f"[rung4b]   pool {pool_summary['unique_tokens']} tok: DRAM worker={pool_summary['swap_dram_worker_ms']:.2f}ms ({pool_summary['dram_actual_tokens']} tok), NVMe 100k={pool_summary['swap_100k_nvme_ms']:.2f}ms, NVMe 240k={pool_summary['swap_240k_nvme_ms']:.2f}ms, needle={pool_summary['needle_reconstruction_pct']}%",
        flush=True,
    )

    payload = {
        "meta": {
            "run_id": args.out.stem,
            "kind": "hive_cartridges",
            "backend": "rocm",
            "model_name": args.model.name,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "provenance": collect_provenance(
            exe_path=arena_exe,
            model_path=args.model,
            command=sys.argv,
            env=env,
        ),
        "hardware": hw,
        "wht_kv4": wht_summary,
        "kv_arena_swaps": arena_cases,
        "two_tier_pool_3m": pool_summary,
        "tier3_resources": monitor.summary(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[rung4b] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
