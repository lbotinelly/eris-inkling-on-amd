"""Measure populated-context DSpark speculative decode throughput on the companion preset (BEN-05)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.metrics import check_needle_answer
from bench.prompts import build_needle_prompt, format_inkling_prompt
from bench.provenance import collect_provenance
from bench.run_baseline import _collect_hardware_info, _wait_server_ready
from bench.run_character_demo_bench import _http_stream_completion
from bench.vram_monitor import ResourceMonitor
from scripts.serve_inkling import build_launch_spec


def _stop_proc(proc: subprocess.Popen[str] | None, monitor: ResourceMonitor) -> None:
    if proc is None:
        return
    monitor.remove_pid(proc.pid)
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure DSpark decode throughput across populated context lengths.")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "results" / "probe_dspark_populated_ctx_win.json")
    ap.add_argument("--preset", default="companion")
    ap.add_argument("--port", type=int, default=18130)
    ap.add_argument("--adapter-luid", default=None)
    args = ap.parse_args(argv)

    cmd, env, info = build_launch_spec(
        args.preset,
        port=args.port,
        no_webui=True,
        extra_args=["--log-file", str(_REPO_ROOT / "work" / "dspark_populated_probe.log")],
    )

    bench_exe = Path(info["server_exe"]).parent / "llama-bench.exe"
    hw = _collect_hardware_info(bench_exe, env)
    Path(info["slot_dir"]).mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []
    with ResourceMonitor(total_vram_mib=hw["total_vram_mib"], interval_sec=1.0, adapter_luid=args.adapter_luid) as monitor:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
        monitor.add_pid(proc.pid)
        try:
            _wait_server_ready(f"http://127.0.0.1:{args.port}", proc)

            short_prompt = format_inkling_prompt(
                "Write a clean Python implementation of binary search with edge-case handling and docstrings, "
                "then trace it on [1, 3, 5, 7, 9] for target 7."
            )
            probes: list[tuple[str, str, str | None]] = [("short_61tok", short_prompt, None)]
            for label, approx_tok in [("pop_8k", 8000), ("pop_32k", 32000), ("pop_64k", 64000), ("pop_96k", 96000)]:
                code = f"NEEDLE-DSPARK-{label.upper()}-4921"
                probes.append((label, build_needle_prompt(approx_tok, 0.5, code, seed=77), code))

            for label, prompt, code in probes:
                print(f"[dspark-probe] Running {label}...", flush=True)
                try:
                    resp = _http_stream_completion(
                        f"http://127.0.0.1:{args.port}/completion",
                        {"prompt": prompt, "n_predict": 256, "temperature": 0.0, "seed": 42, "cache_prompt": False},
                        timeout=900.0,
                    )
                except Exception as exc:
                    print(f"  -> ERROR on {label}: {exc}", flush=True)
                    cases.append({"label": label, "error": str(exc)})
                    continue
                timings = resp.get("timings") or {}
                text = resp.get("content", "")
                row = {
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
                }
                cases.append(row)
                print(
                    f"  -> eval={row['tokens_evaluated']} tok, pred={row['tokens_predicted']} tok, "
                    f"decode={row['predicted_per_second']} tok/s, needle={row['needle_passed']}",
                    flush=True,
                )
        finally:
            _stop_proc(proc, monitor)

    payload = {
        "meta": {
            "kind": "dspark_populated_context_probe",
            "preset": args.preset,
            "ctx_window": info["ctx_size"],
            "model_name": Path(info["model_path"]).name,
            "draft_name": Path(info["draft_path"]).name if info.get("draft_path") else None,
            "gpu": hw.get("gpu"),
            "driver": hw.get("driver"),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "provenance": collect_provenance(
            exe_path=Path(info["server_exe"]),
            model_path=Path(info["model_path"]),
            draft_path=Path(info["draft_path"]) if info.get("draft_path") else None,
            command=cmd,
            env=env,
        ),
        "probes": cases,
        "tier3_resources": monitor.summary(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[dspark-probe] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
