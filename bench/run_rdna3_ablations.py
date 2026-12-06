"""Measure AMD RDNA3 (gfx1100) Windows WDDM runtime tunables A/B:
1. True hipGraph ON (GGML_CUDA_DISABLE_GRAPHS unset) vs Pipelined (GGML_CUDA_DISABLE_GRAPHS=1)
   across Makdok (h6-lbf16-UD-Q4_K_M) and construct-llama-hive HIP (IQ4_NL-requant).
   NOTE: ggml-cuda/graph.cuh checks getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr, so
   setting "0" still disables graphs (fixed in v2; see IMP-01).
2. Makdok INKLING2_LAST_ROWS=16 vs 0 prefill speedup check.

Saves structured metrics to results/ablation_rdna3_tunables_v2_win.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.provenance import collect_provenance

ROCM_BIN = ROOT / "work" / "rocm-sdk" / "bin"


def _hip_env(**extra: str | None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    env["PATH"] = f"{ROCM_BIN};{env.get('PATH', '')}"
    for k, v in extra.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


def _run_bench(cmd: list[str], env: dict[str, str], timeout: int = 300) -> list[dict[str, Any]]:
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1000:]}")
    return json.loads(proc.stdout)


def _run_batched(cmd: list[str], env: dict[str, str], timeout: int = 300) -> list[dict[str, Any]]:
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Batched bench failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1000:]}")
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("{"):
            rows.append(json.loads(s))
    return rows


def _extract_bench_map(rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rows:
        np_, ng, nd = r.get("n_prompt", 0), r.get("n_gen", 0), r.get("n_depth", 0)
        ts = r.get("avg_ts")
        if ts is None:
            continue
        if np_ > 0 and ng == 0 and nd == 0:
            out[f"pp{np_}"] = round(float(ts), 2)
        elif ng > 0 and np_ == 0:
            out[f"tg{ng}_d{nd}"] = round(float(ts), 2)
    return out


def _extract_batch_map(rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rows:
        pl = r.get("pl") or r.get("n_parallel") or r.get("npl")
        if pl is None:
            continue
        ts = r.get("speed_tg")
        if ts is None and r.get("tg") and r.get("t_tg"):
            ts = (float(r["tg"]) * float(pl)) / float(r["t_tg"])
        if ts is not None:
            out[f"B{int(pl)}"] = round(float(ts), 2)
    return out


def _pct(new: float | None, old: float | None) -> float | None:
    if not new or not old:
        return None
    return round(((new - old) / old) * 100.0, 2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure true hipGraph ON (unset) vs OFF (=1) and LAST_ROWS on gfx1100.")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "ablation_rdna3_tunables_v2_win.json")
    args = ap.parse_args(argv)

    makdok_bin = ROOT / "work" / "llama-makdok" / "build-hip" / "bin"
    hive_bin = ROOT / "work" / "llama-hive" / "build-hip" / "bin"
    makdok_model = ROOT / "models" / "Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf"
    hive_model = ROOT / "models" / "Inkling-2-Mini-IQ4_NL-requant.gguf"

    t0 = time.perf_counter()
    print("=== 1. True hipGraph ON (unset) vs OFF (=1) on Makdok (h6-lbf16, q8_0/q4_0) ===", flush=True)
    makdok_graph: dict[str, Any] = {}
    for label, val in [("graph_on", None), ("graph_off", "1")]:
        env = _hip_env(GGML_CUDA_DISABLE_GRAPHS=val)
        cmd_tg = [
            str(makdok_bin / "llama-bench.exe"),
            "-m", str(makdok_model), "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q4_0", "-ub", "1024", "-r", "2",
            "-p", "0", "-n", "128", "-d", "0,4096,16384", "-o", "json",
        ]
        cmd_pp = [
            str(makdok_bin / "llama-bench.exe"),
            "-m", str(makdok_model), "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q4_0", "-ub", "1024", "-r", "2",
            "-p", "512", "-n", "0", "-o", "json",
        ]
        cmd_bat = [
            str(makdok_bin / "llama-batched-bench.exe"),
            "-m", str(makdok_model), "-ngl", "99", "-fa", "on",
            "-ctk", "q8_0", "-ctv", "q4_0", "-c", "8192", "-b", "2048", "-ub", "512",
            "-npp", "512", "-ntg", "128", "-npl", "1,4,8", "--output-format", "jsonl",
        ]
        r0 = _run_bench(cmd_tg, env)
        r_pp = _run_bench(cmd_pp, env)
        r_bat = _run_batched(cmd_bat, env)
        bench_map = _extract_bench_map(r0 + r_pp)
        batch_map = _extract_batch_map(r_bat)
        makdok_graph[label] = {
            "bench": bench_map,
            "batched": batch_map,
            "commands": {"tg": cmd_tg, "pp": cmd_pp, "batched": cmd_bat},
            "relevant_env": collect_provenance(exe_path=makdok_bin / "llama-bench.exe", model_path=makdok_model, command=cmd_tg, env=env),
        }
        print(f"  Makdok {label}: {bench_map} | {batch_map}", flush=True)

    print("=== 2. True hipGraph ON (unset) vs OFF (=1) on Hive HIP (IQ4_NL-requant, WHT-128 q4_0, GQA-3) ===", flush=True)
    hive_graph: dict[str, Any] = {}
    for label, val in [("graph_on", None), ("graph_off", "1")]:
        env = _hip_env(
            GGML_CUDA_DISABLE_GRAPHS=val,
            GGML_CUDA_INKLING_EXACT_ATTNRES="1",
            INKLING_KV_TYPE_SWA="f16",
            INKLING_LIVE_WHT_KV="global",
            INKLING_LIVE_WHT_RADEMACHER="1",
            INKLING_FATTN_VEC_GQA3="1",
            INKLING_FATTN_VEC_GQA3_MAX_B="1",
        )
        cmd_tg = [
            str(hive_bin / "llama-bench.exe"),
            "-m", str(hive_model), "-ngl", "99", "-fa", "1",
            "-ctk", "q4_0", "-ctv", "q4_0", "-r", "2",
            "-p", "0", "-n", "128", "-d", "0,4096,16384", "-o", "json",
        ]
        cmd_pp = [
            str(hive_bin / "llama-bench.exe"),
            "-m", str(hive_model), "-ngl", "99", "-fa", "1",
            "-ctk", "q4_0", "-ctv", "q4_0", "-r", "2",
            "-p", "512", "-n", "0", "-o", "json",
        ]
        r_tg = _run_bench(cmd_tg, env)
        r_pp = _run_bench(cmd_pp, env)
        bench_map = _extract_bench_map(r_tg + r_pp)
        hive_graph[label] = {
            "bench": bench_map,
            "commands": {"tg": cmd_tg, "pp": cmd_pp},
            "relevant_env": collect_provenance(exe_path=hive_bin / "llama-bench.exe", model_path=hive_model, command=cmd_tg, env=env),
        }
        print(f"  Hive {label}: {bench_map}", flush=True)

    print("=== 3. Makdok INKLING2_LAST_ROWS=16 vs 0 prefill speedup ===", flush=True)
    last_rows_ab: dict[str, Any] = {}
    last_rows_provenance: dict[str, Any] = {}
    for label, val in [("last_rows_0", "0"), ("last_rows_16", "16")]:
        env = _hip_env(GGML_CUDA_DISABLE_GRAPHS="1", INKLING2_LAST_ROWS=val)
        cmd_pp = [
            str(makdok_bin / "llama-bench.exe"),
            "-m", str(makdok_model), "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q4_0", "-ub", "1024", "-r", "3",
            "-p", "512,2048,4096", "-n", "0", "-o", "json",
        ]
        r_pp = _run_bench(cmd_pp, env)
        bench_map = _extract_bench_map(r_pp)
        last_rows_ab[label] = bench_map
        last_rows_provenance[label] = collect_provenance(exe_path=makdok_bin / "llama-bench.exe", model_path=makdok_model, command=cmd_pp, env=env)
        print(f"  Makdok {label}: {bench_map}", flush=True)

    makdok_winner = (
        "graph_on"
        if makdok_graph["graph_on"]["bench"].get("tg128_d0", 0.0)
        >= makdok_graph["graph_off"]["bench"].get("tg128_d0", 0.0)
        else "graph_off"
    )
    hive_winner = (
        "graph_on"
        if hive_graph["graph_on"]["bench"].get("tg128_d0", 0.0)
        >= hive_graph["graph_off"]["bench"].get("tg128_d0", 0.0)
        else "graph_off"
    )

    deltas = {
        "makdok_graph_off_vs_on_pct": {
            k: _pct(makdok_graph["graph_off"]["bench"].get(k), makdok_graph["graph_on"]["bench"].get(k))
            for k in makdok_graph["graph_on"]["bench"]
        },
        "makdok_batched_graph_off_vs_on_pct": {
            k: _pct(makdok_graph["graph_off"]["batched"].get(k), makdok_graph["graph_on"]["batched"].get(k))
            for k in makdok_graph["graph_on"]["batched"]
        },
        "hive_graph_off_vs_on_pct": {
            k: _pct(hive_graph["graph_off"]["bench"].get(k), hive_graph["graph_on"]["bench"].get(k))
            for k in hive_graph["graph_on"]["bench"]
        },
        "makdok_last_rows_16_vs_0_pct": {
            k: _pct(last_rows_ab["last_rows_16"].get(k), last_rows_ab["last_rows_0"].get(k))
            for k in last_rows_ab["last_rows_0"]
        },
        "recommended_makdok_graphs_enabled": makdok_winner == "graph_on",
        "recommended_hive_graphs_enabled": hive_winner == "graph_on",
    }

    payload = {
        "meta": {
            "kind": "rdna3_tunables_ablation_v2",
            "graph_toggle_fix": "GGML_CUDA_DISABLE_GRAPHS is unset for graph_on and =1 for graph_off (getenv!=nullptr check)",
            "gpu": "AMD Radeon RX 7900 XTX (gfx1100)",
            "os": "Windows 11 WDDM",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "provenance": {
            "makdok_graph_on": makdok_graph["graph_on"]["relevant_env"],
            "makdok_graph_off": makdok_graph["graph_off"]["relevant_env"],
            "hive_graph_on": hive_graph["graph_on"]["relevant_env"],
            "hive_graph_off": hive_graph["graph_off"]["relevant_env"],
            "makdok_last_rows": last_rows_provenance,
        },
        "hip_graph_makdok": makdok_graph,
        "hip_graph_hive": hive_graph,
        "inkling2_last_rows": last_rows_ab,
        "deltas": deltas,
    }

    out_path = args.out if args.out.is_absolute() else (ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path} in {payload['meta']['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
