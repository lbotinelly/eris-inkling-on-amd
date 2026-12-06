"""Frontier Experiment 3: True ~240k semantic needle recall (10%/50%/90%) and 256k ring-windowed DSpark fit."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.metrics import check_needle_answer
from bench.prompts import build_needle_prompt
from bench.provenance import collect_provenance
from bench.run_baseline import _collect_hardware_info, _http_json, _wait_server_ready
from bench.run_character_demo_bench import _http_stream_completion, _stop_proc
from bench.vram_monitor import ResourceMonitor
from scripts.serve_inkling import build_launch_spec


def _calibrate_needle_prompt(base_url: str, target_tokens: int, depth: float, code: str, seed: int) -> tuple[str, int]:
    """Use /tokenize to tune build_needle_prompt right near target_tokens without overflowing 260k."""
    guess = int(target_tokens * 1.15)
    prompt = build_needle_prompt(guess, depth, code, seed=seed)
    n_tok = len(_http_json(f"{base_url}/tokenize", {"content": prompt}).get("tokens", []))
    if n_tok > 0:
        scaled = int(guess * (target_tokens / n_tok))
        prompt = build_needle_prompt(scaled, depth, code, seed=seed)
        n_tok = len(_http_json(f"{base_url}/tokenize", {"content": prompt}).get("tokens", []))
    return prompt, n_tok


def _run_longctx_needles(port: int, total_vram_mib: float, target_tokens: int) -> dict[str, Any]:
    cmd, env, info = build_launch_spec(
        "longctx",
        port=port,
        no_webui=True,
        extra_args=["--log-file", str(_REPO_ROOT / "work" / "frontier3a_longctx_needles.log")],
    )
    Path(info["slot_dir"]).mkdir(parents=True, exist_ok=True)
    depths = [(0.1, "NEEDLE-256K-10-4109"), (0.5, "NEEDLE-256K-50-7325"), (0.9, "NEEDLE-256K-90-9841")]
    rows: list[dict[str, Any]] = []

    with ResourceMonitor(total_vram_mib=total_vram_mib, interval_sec=1.0) as monitor:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
        monitor.add_pid(proc.pid)
        try:
            _wait_server_ready(f"http://127.0.0.1:{port}", proc)
            for idx, (depth, code) in enumerate(depths):
                prompt, tokenized = _calibrate_needle_prompt(f"http://127.0.0.1:{port}", target_tokens, depth, code, 900 + idx)
                print(f"[frontier-3a] Running depth={depth} tokenized={tokenized}...", flush=True)
                resp = _http_stream_completion(
                    f"http://127.0.0.1:{port}/completion",
                    {"prompt": prompt, "n_predict": 64, "temperature": 0.0, "seed": 42, "cache_prompt": False},
                    timeout=900.0,
                )
                timings = resp.get("timings") or {}
                text = str(resp.get("content", ""))
                row = {
                    "depth_frac": depth,
                    "needle_code": code,
                    "tokens_evaluated": resp.get("tokens_evaluated") or tokenized,
                    "tokens_predicted": resp.get("tokens_predicted"),
                    "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 2),
                    "prompt_per_second": round(float(timings.get("prompt_per_second") or 0.0), 2),
                    "predicted_ms": round(float(timings.get("predicted_ms") or 0.0), 2),
                    "predicted_per_second": round(float(timings.get("predicted_per_second") or 0.0), 2),
                    "needle_passed": check_needle_answer(text, code),
                    "response_preview": text[:160],
                }
                rows.append(row)
                print(f"  -> pass={row['needle_passed']} eval={row['tokens_evaluated']} pp={row['prompt_per_second']} tg={row['predicted_per_second']}", flush=True)
        finally:
            _stop_proc(proc, monitor)

    return {"probes": rows, "tier3_resources": monitor.summary()}


def _run_256k_ring_dspark(port: int, total_vram_mib: float, target_tokens: int, draft_window: int) -> dict[str, Any]:
    draft_path = _REPO_ROOT / "models" / "dspark-Inkling-2-Mini-Q8_0_Old.gguf"
    cmd, env, info = build_launch_spec(
        "longctx",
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
            "--log-file", str(_REPO_ROOT / "work" / f"frontier3b_256k_dspark_{draft_window}.log"),
        ],
    )
    env["INKLING2_DRAFT_KV_WINDOW"] = str(draft_window)
    Path(info["slot_dir"]).mkdir(parents=True, exist_ok=True)

    with ResourceMonitor(total_vram_mib=total_vram_mib, interval_sec=1.0) as monitor:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
        monitor.add_pid(proc.pid)
        try:
            _wait_server_ready(f"http://127.0.0.1:{port}", proc)
            code = f"NEEDLE-256K-DSP-{draft_window}"
            prompt, tokenized = _calibrate_needle_prompt(f"http://127.0.0.1:{port}", target_tokens, 0.5, code, 950)
            print(f"[frontier-3b] Running 256k + DSpark win={draft_window} tokenized={tokenized}...", flush=True)
            resp = _http_stream_completion(
                f"http://127.0.0.1:{port}/completion",
                {"prompt": prompt, "n_predict": 192, "temperature": 0.0, "seed": 42, "cache_prompt": False},
                timeout=900.0,
            )
            timings = resp.get("timings") or {}
            text = str(resp.get("content", ""))
            result = {
                "draft_kv_window": draft_window,
                "status": "ok",
                "tokens_evaluated": resp.get("tokens_evaluated") or tokenized,
                "tokens_predicted": resp.get("tokens_predicted"),
                "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 2),
                "prompt_per_second": round(float(timings.get("prompt_per_second") or 0.0), 2),
                "predicted_per_second": round(float(timings.get("predicted_per_second") or 0.0), 2),
                "client_ttft_ms": resp.get("_client_ttft_ms"),
                "needle_passed": check_needle_answer(text, code),
                "response_preview": text[:160],
            }
        except Exception as exc:
            result = {"draft_kv_window": draft_window, "status": "error", "error": str(exc)}
        finally:
            _stop_proc(proc, monitor)
    result["tier3_resources"] = monitor.summary()
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frontier 3: 256k needle recall + ring-windowed DSpark.")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "results" / "frontier_256k_needle_win.json")
    ap.add_argument("--port", type=int, default=18150)
    ap.add_argument("--target-tokens", type=int, default=240000)
    args = ap.parse_args(argv)

    _, base_env, base_info = build_launch_spec("longctx", port=args.port, no_webui=True)
    hw = _collect_hardware_info(Path(base_info["server_exe"]).parent / "llama-bench.exe", base_env)

    print(f"[frontier-3] Running Part 3A: longctx 240k needles (10%/50%/90%)...", flush=True)
    part3a = _run_longctx_needles(args.port, hw["total_vram_mib"], args.target_tokens)

    print("[frontier-3] Running Part 3B: longctx 240k + ring-windowed DSpark...", flush=True)
    dspark_runs: list[dict[str, Any]] = []
    run_4096 = _run_256k_ring_dspark(args.port, hw["total_vram_mib"], args.target_tokens, 4096)
    dspark_runs.append(run_4096)
    shared_delta = float((run_4096.get("tier3_resources") or {}).get("delta_shared_gpu_mem_mib") or 0.0)
    if run_4096.get("status") != "ok" or shared_delta > 512.0:
        print(f"  -> win=4096 status={run_4096.get('status')} shared_delta={shared_delta}, trying win=2048...", flush=True)
        dspark_runs.append(_run_256k_ring_dspark(args.port, hw["total_vram_mib"], args.target_tokens, 2048))

    payload = {
        "meta": {
            "kind": "frontier_256k_needle",
            "ctx_window": 263168,
            "target_tokens": args.target_tokens,
            "gpu": hw.get("gpu"),
            "driver": hw.get("driver"),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "provenance": collect_provenance(
            exe_path=Path(base_info["server_exe"]),
            model_path=Path(base_info["model_path"]),
            command=base_info.get("command", []),
            env=base_env,
        ),
        "part3a_longctx_needles": part3a,
        "part3b_256k_ring_dspark": dspark_runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[frontier-3] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
