"""Matched-weight WHT-128 ON vs OFF A/B ablation on Hive HIP (IQ4_NL-requant, BEN-01/03)."""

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

from bench.metrics import compute_dup8, compute_topk_kl
from bench.prompts import LONG_PROSE_PROMPT, PARITY_PROMPTS, format_inkling_prompt
from bench.provenance import collect_provenance
from bench.run_baseline import _collect_hardware_info, _extract_steps, _http_json, _wait_server_ready
from bench.vram_monitor import ResourceMonitor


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


def _run_arm(
    *,
    arm_name: str,
    server_exe: Path,
    model_path: Path,
    kv_type: str,
    env: dict[str, str],
    port: int,
    hw: dict[str, Any],
    ref_prompts: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cmd = [
        str(server_exe),
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        "8192",
        "-np",
        "1",
        "-b",
        "2048",
        "-ub",
        "512",
        "-fa",
        "on",
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "--no-webui",
        "--log-file",
        str(_REPO_ROOT / "work" / f"wht_ab_{arm_name}.log"),
    ]
    with ResourceMonitor(total_vram_mib=hw["total_vram_mib"], interval_sec=1.0) as monitor:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
        monitor.add_pid(proc.pid)
        try:
            _wait_server_ready(f"http://127.0.0.1:{port}", proc)

            records: list[dict[str, Any]] = []
            for item in PARITY_PROMPTS:
                resp = _http_json(
                    f"http://127.0.0.1:{port}/completion",
                    {
                        "prompt": format_inkling_prompt(item["prompt"]),
                        "n_predict": 32,
                        "temperature": 0.0,
                        "seed": 42,
                        "n_probs": 20,
                        "cache_prompt": False,
                    },
                    timeout=300.0,
                )
                records.append(
                    {
                        "id": item["id"],
                        "content": resp.get("content", ""),
                        "tokens_evaluated": resp.get("tokens_evaluated"),
                        "tokens_predicted": resp.get("tokens_predicted"),
                        "steps": _extract_steps(resp),
                    }
                )

            t2 = _http_json(
                f"http://127.0.0.1:{port}/completion",
                {
                    "prompt": format_inkling_prompt(
                        "Write a clean Python implementation of binary search with docstrings, then trace it on [1, 3, 5, 7, 9] for target 7."
                    ),
                    "n_predict": 256,
                    "temperature": 0.0,
                    "seed": 42,
                    "cache_prompt": False,
                },
                timeout=300.0,
            )

            prose_resp = _http_json(
                f"http://127.0.0.1:{port}/completion",
                {
                    "prompt": format_inkling_prompt(LONG_PROSE_PROMPT),
                    "n_predict": 1024,
                    "temperature": 1.0,
                    "seed": 42,
                    "cache_prompt": False,
                },
                timeout=600.0,
            )
            prose_text = prose_resp.get("content", "")
            prose_dup = compute_dup8(prose_text)
        finally:
            _stop_proc(proc, monitor)

    res = {
        "kv_type": kv_type,
        "vs_matched_fp16_ref": compute_topk_kl(ref_prompts, records) if ref_prompts is not None else None,
        "t2_server_decode": {
            "tokens_evaluated": t2.get("tokens_evaluated"),
            "tokens_predicted": t2.get("tokens_predicted"),
            "predicted_per_second": (t2.get("timings") or {}).get("predicted_per_second"),
        },
        "t1c_long_prose": {
            "tokens_predicted": prose_resp.get("tokens_predicted"),
            "predicted_per_second": (prose_resp.get("timings") or {}).get("predicted_per_second"),
            **prose_dup,
        },
        "tier3_resources": monitor.summary(),
        "provenance": collect_provenance(exe_path=server_exe, model_path=model_path, command=cmd, env=env),
    }
    return res, records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run matched-weight WHT-128 ON vs OFF A/B test on Hive HIP.")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "results" / "ablation_wht128_matched_iq4nl_requant_win.json")
    ap.add_argument(
        "--ref-out",
        type=Path,
        default=_REPO_ROOT / "results" / "ref_hive_iq4nl_requant_fp16kv.json",
    )
    args = ap.parse_args(argv)

    hive_bin = _REPO_ROOT / "work" / "llama-hive" / "build-hip" / "bin"
    server_exe = hive_bin / "llama-server.exe"
    bench_exe = hive_bin / "llama-bench.exe"
    model_path = _REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL-requant.gguf"

    base_env = os.environ.copy()
    base_env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    for k in (
        "INKLING_LIVE_WHT_KV",
        "INKLING_LIVE_WHT_RADEMACHER",
        "GGML_CUDA_INKLING_EXACT_ATTNRES",
        "INKLING_KV_TYPE_SWA",
        "INKLING_FATTN_VEC_GQA3",
        "INKLING_FATTN_VEC_GQA3_MAX_B",
    ):
        base_env.pop(k, None)
    rocm_sdk = _REPO_ROOT / "work" / "rocm-sdk" / "bin"
    if rocm_sdk.exists():
        base_env["PATH"] = f"{rocm_sdk}{os.pathsep}{base_env.get('PATH', '')}"

    hw = _collect_hardware_info(bench_exe, base_env)

    env_base_hive = dict(base_env)
    env_base_hive.update(
        {
            "GGML_CUDA_INKLING_EXACT_ATTNRES": "1",
            "INKLING_KV_TYPE_SWA": "f16",
            "INKLING_FATTN_VEC_GQA3": "1",
            "INKLING_FATTN_VEC_GQA3_MAX_B": "1",
        }
    )

    env_wht_on = dict(env_base_hive)
    env_wht_on.update(
        {
            "INKLING_LIVE_WHT_KV": "global",
            "INKLING_LIVE_WHT_RADEMACHER": "1",
        }
    )

    t0 = time.perf_counter()
    print("[wht-ab] 1/3 Matched FP16-KV reference (IQ4_NL-requant)...", flush=True)
    ref_res, ref_records = _run_arm(
        arm_name="fp16_ref",
        server_exe=server_exe,
        model_path=model_path,
        kv_type="f16",
        env=env_base_hive,
        port=18120,
        hw=hw,
        ref_prompts=None,
    )
    args.ref_out.parent.mkdir(parents=True, exist_ok=True)
    args.ref_out.write_text(json.dumps({"prompts": ref_records}, indent=2), encoding="utf-8")

    print("[wht-ab] 2/3 Unrotated q4_0 KV (same IQ4_NL-requant weights)...", flush=True)
    q4_off_res, q4_off_records = _run_arm(
        arm_name="q4_unrotated",
        server_exe=server_exe,
        model_path=model_path,
        kv_type="q4_0",
        env=env_base_hive,
        port=18121,
        hw=hw,
        ref_prompts=ref_records,
    )
    print(f"  -> unrotated q4_0: {q4_off_res['vs_matched_fp16_ref']}", flush=True)

    print("[wht-ab] 3/3 Rademacher WHT-128 q4_0 KV (fidelity-hive env)...", flush=True)
    wht_on_res, wht_on_records = _run_arm(
        arm_name="q4_wht128_rademacher",
        server_exe=server_exe,
        model_path=model_path,
        kv_type="q4_0",
        env=env_wht_on,
        port=18122,
        hw=hw,
        ref_prompts=ref_records,
    )
    print(f"  -> WHT-128 q4_0: {wht_on_res['vs_matched_fp16_ref']}", flush=True)

    trace_path = args.out.with_suffix(".traces.json")
    trace_path.write_text(
        json.dumps(
            {
                "fp16_ref": ref_records,
                "q4_unrotated": q4_off_records,
                "q4_wht128_rademacher": wht_on_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    payload = {
        "meta": {
            "kind": "matched_weight_wht128_ablation",
            "model_name": model_path.name,
            "reference_file": args.ref_out.name,
            "trace_file": trace_path.name,
            "metric_version": "v2_token_id_topk_surrogate",
            "gpu": hw.get("gpu"),
            "driver": hw.get("driver"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "arms": {
            "fp16_ref": ref_res,
            "q4_unrotated": q4_off_res,
            "q4_wht128_rademacher": wht_on_res,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[wht-ab] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
