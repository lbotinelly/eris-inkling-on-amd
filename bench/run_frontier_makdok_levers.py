"""Frontier Experiment 2: Hidden Makdok levers (INKLING2_DRAFT_KV_WINDOW, INKLING2_FAR_Q8_HEADS, hybrid swarm INKLING2_SPEC_MULTI_NMAX)."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.metrics import check_needle_answer
from bench.prompts import PARITY_PROMPTS, build_needle_prompt, format_inkling_prompt
from bench.provenance import collect_provenance
from bench.run_baseline import _collect_hardware_info, _http_json, _wait_server_ready
from bench.run_character_demo_bench import _http_stream_completion, _stop_proc
from bench.vram_monitor import ResourceMonitor
from scripts.serve_inkling import build_launch_spec


def _boot_and_run_probes(
    *,
    preset: str,
    port: int,
    extra_env: dict[str, str | None],
    probes: list[tuple[str, str, str | None, int]],
    total_vram_mib: float,
    log_name: str,
    extra_args: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cmd, env, info = build_launch_spec(
        preset,
        port=port,
        no_webui=True,
        extra_args=[*(extra_args or []), "--log-file", str(_REPO_ROOT / "work" / log_name)],
    )
    for k, v in extra_env.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    Path(info["slot_dir"]).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with ResourceMonitor(total_vram_mib=total_vram_mib, interval_sec=1.0) as monitor:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
        monitor.add_pid(proc.pid)
        try:
            _wait_server_ready(f"http://127.0.0.1:{port}", proc)
            for label, prompt, code, n_pred in probes:
                resp = _http_stream_completion(
                    f"http://127.0.0.1:{port}/completion",
                    {"prompt": prompt, "n_predict": n_pred, "temperature": 0.0, "seed": 42, "cache_prompt": False},
                    timeout=900.0,
                )
                timings = resp.get("timings") or {}
                text = str(resp.get("content", ""))
                rows.append(
                    {
                        "label": label,
                        "tokens_evaluated": resp.get("tokens_evaluated"),
                        "tokens_predicted": resp.get("tokens_predicted"),
                        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 2),
                        "prompt_per_second": round(float(timings.get("prompt_per_second") or 0.0), 2),
                        "predicted_ms": round(float(timings.get("predicted_ms") or 0.0), 2),
                        "predicted_per_second": round(float(timings.get("predicted_per_second") or 0.0), 2),
                        "client_ttft_ms": resp.get("_client_ttft_ms"),
                        "client_total_ms": resp.get("_client_total_ms"),
                        "needle_passed": check_needle_answer(text, code) if code else None,
                        "output_sha256_12": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
                    }
                )
        finally:
            _stop_proc(proc, monitor)
    return rows, monitor.summary()


def _run_hybrid_swarm(
    *,
    port: int,
    total_vram_mib: float,
    enable_graphs: bool,
) -> dict[str, Any]:
    repo_models = _REPO_ROOT / "models"
    draft_path = repo_models / "dspark-Inkling-2-Mini-Q8_0_Old.gguf"
    cmd, env, info = build_launch_spec(
        "swarm",
        slots=8,
        port=port,
        no_webui=True,
        extra_args=[
            "--spec-type", "draft-dspark",
            "--spec-draft-model", str(draft_path),
            "--spec-draft-ngl", "99",
            "--spec-draft-n-max", "5",
            "-ctkd", "q8_0",
            "-ctvd", "q4_0",
            "--backend-sampling",
            "--log-file", str(_REPO_ROOT / "work" / f"frontier_hybrid_swarm_{'gon' if enable_graphs else 'goff'}.log"),
        ],
    )
    if enable_graphs:
        env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    else:
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    env["INKLING2_DRAFT_KV_WINDOW"] = "4096"
    env["INKLING2_SPEC_MULTI_NMAX"] = "0,3"
    Path(info["slot_dir"]).mkdir(parents=True, exist_ok=True)

    prompts = [format_inkling_prompt(PARITY_PROMPTS[i % len(PARITY_PROMPTS)]["prompt"]) for i in range(8)]
    concurrency_results: list[dict[str, Any]] = []

    with ResourceMonitor(total_vram_mib=total_vram_mib, interval_sec=1.0) as monitor:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
        monitor.add_pid(proc.pid)
        try:
            _wait_server_ready(f"http://127.0.0.1:{port}", proc)
            # Warmup request
            _http_json(
                f"http://127.0.0.1:{port}/completion",
                {"prompt": prompts[0], "n_predict": 32, "temperature": 0.0, "seed": 1, "cache_prompt": False},
            )
            for b in (1, 2, 4, 8):
                def _one(idx: int) -> dict[str, Any]:
                    return _http_json(
                        f"http://127.0.0.1:{port}/completion",
                        {
                            "prompt": prompts[idx],
                            "n_predict": 256,
                            "temperature": 0.0,
                            "seed": 100 + idx,
                            "cache_prompt": False,
                        },
                        timeout=300.0,
                    )

                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=b) as pool:
                    resps = list(pool.map(_one, range(b)))
                wall_s = time.perf_counter() - t0
                total_pred = sum(int(r.get("tokens_predicted") or 0) for r in resps)
                per_req_ts = [float((r.get("timings") or {}).get("predicted_per_second") or 0.0) for r in resps]
                concurrency_results.append(
                    {
                        "concurrency": b,
                        "total_tokens_predicted": total_pred,
                        "wall_s": round(wall_s, 3),
                        "aggregate_tok_s": round(total_pred / max(0.001, wall_s), 2),
                        "mean_per_req_tok_s": round(sum(per_req_ts) / max(1, len(per_req_ts)), 2),
                    }
                )
        finally:
            _stop_proc(proc, monitor)
    return {
        "graphs_enabled": enable_graphs,
        "draft_kv_window": 4096,
        "spec_multi_nmax": "0,3",
        "concurrency": concurrency_results,
        "tier3_resources": monitor.summary(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frontier 2: Hidden Makdok speed & hybrid-swarm levers.")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "results" / "frontier_makdok_levers_win.json")
    ap.add_argument("--port", type=int, default=18140)
    args = ap.parse_args(argv)

    _, base_env, base_info = build_launch_spec("companion", port=args.port, no_webui=True)
    hw = _collect_hardware_info(Path(base_info["server_exe"]).parent / "llama-bench.exe", base_env)
    total_vram = hw["total_vram_mib"]

    p_32k = build_needle_prompt(32000, 0.5, "NEEDLE-LEV32-4921", seed=77)
    p_96k = build_needle_prompt(96000, 0.5, "NEEDLE-LEV96-8314", seed=77)
    p_120k = build_needle_prompt(120000, 0.5, "NEEDLE-LEV120-9052", seed=77)

    # Part 2A: INKLING2_DRAFT_KV_WINDOW sweep
    print("[frontier-2] Part 2A: INKLING2_DRAFT_KV_WINDOW sweep (unset, 4096, 8192, 16384)...", flush=True)
    part2a: list[dict[str, Any]] = []
    for win in (None, "4096", "8192", "16384"):
        label = "full_unset" if win is None else f"win_{win}"
        rows, res_mon = _boot_and_run_probes(
            preset="companion",
            port=args.port,
            extra_env={"INKLING2_DRAFT_KV_WINDOW": win, "INKLING2_FAR_Q8_HEADS": "2"},
            probes=[
                ("pop_32k", p_32k, "NEEDLE-LEV32-4921", 256),
                ("pop_96k", p_96k, "NEEDLE-LEV96-8314", 256),
            ],
            total_vram_mib=total_vram,
            log_name=f"frontier2a_{label}.log",
        )
        part2a.append({"draft_kv_window": win or "unset", "probes": rows, "tier3_resources": res_mon})
        print(
            f"  -> {label}: 32k={rows[0]['predicted_per_second']} tok/s, 96k={rows[1]['predicted_per_second']} tok/s, "
            f"hashes={[r['output_sha256_12'] for r in rows]}, vram_peak={res_mon.get('peak_dedicated_vram_mib')}",
            flush=True,
        )

    # Part 2B: INKLING2_FAR_Q8_HEADS sweep (2, 4, 8)
    print("[frontier-2] Part 2B: INKLING2_FAR_Q8_HEADS sweep (2, 4, 8)...", flush=True)
    part2b: list[dict[str, Any]] = []
    for heads in ("2", "4", "8"):
        rows, res_mon = _boot_and_run_probes(
            preset="companion",
            port=args.port,
            extra_env={"INKLING2_DRAFT_KV_WINDOW": None, "INKLING2_FAR_Q8_HEADS": heads},
            probes=[
                ("pop_96k", p_96k, "NEEDLE-LEV96-8314", 128),
                ("pop_120k", p_120k, "NEEDLE-LEV120-9052", 128),
            ],
            total_vram_mib=total_vram,
            log_name=f"frontier2b_heads{heads}.log",
        )
        part2b.append({"far_q8_heads": int(heads), "probes": rows, "tier3_resources": res_mon})
        print(
            f"  -> heads={heads}: 96k pp={rows[0]['prompt_per_second']} tg={rows[0]['predicted_per_second']}, "
            f"120k pp={rows[1]['prompt_per_second']} tg={rows[1]['predicted_per_second']}, "
            f"shared_delta={res_mon.get('delta_shared_gpu_mem_mib')}",
            flush=True,
        )

    # Part 2C: Hybrid Companion-Swarm (NP=8 + DSpark + SPEC_MULTI_NMAX=0,3)
    print("[frontier-2] Part 2C: Hybrid Companion-Swarm (NP=8 + DSpark + SPEC_MULTI_NMAX=0,3)...", flush=True)
    part2c_goff = _run_hybrid_swarm(port=args.port, total_vram_mib=total_vram, enable_graphs=False)
    print(f"  -> graphs_off: {part2c_goff['concurrency']}", flush=True)
    part2c_gon = _run_hybrid_swarm(port=args.port, total_vram_mib=total_vram, enable_graphs=True)
    print(f"  -> graphs_on : {part2c_gon['concurrency']}", flush=True)

    payload = {
        "meta": {
            "kind": "frontier_makdok_levers",
            "gpu": hw.get("gpu"),
            "driver": hw.get("driver"),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "provenance": collect_provenance(
            exe_path=Path(base_info["server_exe"]),
            model_path=Path(base_info["model_path"]),
            draft_path=Path(base_info["draft_path"]) if base_info.get("draft_path") else None,
            command=base_info.get("command", []),
            env=base_env,
        ),
        "part2a_draft_kv_window": part2a,
        "part2b_far_q8_heads": part2b,
        "part2c_hybrid_swarm": [part2c_goff, part2c_gon],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[frontier-2] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
