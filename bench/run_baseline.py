"""Run the 4-tier baseline / rung benchmark suite on llama.cpp binaries."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python bench/run_baseline.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.metrics import (
    check_needle_answer,
    compute_dup8,
    compute_topk_kl,
    evaluate_gates,
    validate_result_schema,
)
from bench.prompts import (
    LONG_PROSE_PROMPT,
    PARITY_PROMPTS,
    build_needle_prompt,
    format_inkling_prompt,
)
from bench.provenance import collect_provenance, file_sha256_cached
from bench.vram_monitor import ResourceMonitor, run_monitored_subprocess


DEFAULT_ROCM_SDK_PATHS = [
    r"F:\Tools\ComfyUI\python_embeded\Lib\site-packages\_rocm_sdk_libraries_custom\bin",
    r"F:\Tools\ComfyUI\python_embeded\Lib\site-packages\_rocm_sdk_core\bin",
]


def _build_env(extra_paths: list[str]) -> dict[str, str]:
    env = os.environ.copy()
    existing = [p for p in extra_paths if p and Path(p).exists()]
    if existing:
        env["PATH"] = os.pathsep.join(existing) + os.pathsep + env.get("PATH", "")
    return env


def _file_sha256_prefix(path: Path, nbytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:16]


def _collect_hardware_info(bench_exe: Path, env: dict[str, str]) -> dict[str, Any]:
    ps_cmd = (
        "$os = Get-CimInstance Win32_OperatingSystem; "
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1; "
        "$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Radeon|AMD|NVIDIA' } | Select-Object -First 1; "
        "@{ os=$os.Caption; os_build=$os.BuildNumber; ram_gib=[math]::Round($os.TotalVisibleMemorySize/1MB,2); "
        "cpu=$cpu.Name; gpu=$gpu.Name; driver=$gpu.DriverVersion } | ConvertTo-Json -Compress"
    )
    hw_proc = subprocess.run(["pwsh", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=15)
    hw = json.loads(hw_proc.stdout) if hw_proc.returncode == 0 and hw_proc.stdout.strip() else {}

    dev_proc = subprocess.run([str(bench_exe), "--list-devices"], capture_output=True, text=True, env=env, timeout=20)
    ver_proc = subprocess.run([str(bench_exe), "--version"], capture_output=True, text=True, env=env, timeout=20)

    devices_text = (dev_proc.stdout + "\n" + dev_proc.stderr).strip()
    total_vram_mib = 24560.0
    m = re.search(r"\((\d+)\s*MiB,\s*\d+\s*MiB free\)", devices_text)
    if m:
        total_vram_mib = float(m.group(1))

    ver_full = (ver_proc.stdout + "\n" + ver_proc.stderr).strip() if ver_proc.returncode == 0 else "unknown"
    hw["python"] = platform.python_version()
    hw["llama_version"] = ver_full.splitlines()[-1] if ver_full else "unknown"
    hw["llama_version_full"] = ver_full
    hw["devices_output"] = devices_text
    hw["total_vram_mib"] = total_vram_mib
    return hw


def _run_llama_bench(
    bench_exe: Path,
    model_path: Path,
    kv_type_k: str,
    kv_type_v: str,
    reps: int,
    prefill_sizes: list[int],
    depths: list[int],
    bench_extra_args: list[str],
    env: dict[str, str],
    monitor: ResourceMonitor,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Core repeatable d=0 baseline (-r reps): pp512 and tg128
    cmds: list[list[str]] = [
        [
            str(bench_exe),
            "-m",
            str(model_path),
            "-ngl",
            "99",
            "-fa",
            "1",
            "-ctk",
            kv_type_k,
            "-ctv",
            kv_type_v,
            "-r",
            str(reps),
            "-p",
            "512",
            "-n",
            "128",
            "-o",
            "json",
        ]
    ]
    if prefill_sizes:
        cmds.append(
            [
                str(bench_exe),
                "-m",
                str(model_path),
                "-ngl",
                "99",
                "-fa",
                "1",
                "-ctk",
                kv_type_k,
                "-ctv",
                kv_type_v,
                "-r",
                "1",
                "--no-warmup",
                "-p",
                ",".join(str(x) for x in prefill_sizes),
                "-n",
                "0",
                "-o",
                "json",
            ]
        )
    if depths:
        small_depths = [d for d in depths if d < 65536]
        large_depths = [d for d in depths if d >= 65536]
        depth_batches = ([small_depths] if small_depths else []) + [[d] for d in large_depths]
        for dbatch in depth_batches:
            cmds.append(
                [
                    str(bench_exe),
                    "-m",
                    str(model_path),
                    "-ngl",
                    "99",
                    "-fa",
                    "1",
                    "-ctk",
                    kv_type_k,
                    "-ctv",
                    kv_type_v,
                    "-r",
                    "1",
                    "--no-warmup",
                    "-p",
                    "0",
                    "-n",
                    "128",
                    "-d",
                    ",".join(str(x) for x in dbatch),
                    "-o",
                    "json",
                ]
            )
    for base_cmd in cmds:
        cmd = base_cmd + list(bench_extra_args)
        proc = run_monitored_subprocess(cmd, env=env, monitor=monitor, timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError(f"llama-bench failed ({proc.returncode}): {proc.stderr[-1000:]}")
        parsed = json.loads(proc.stdout)
        for item in parsed:
            rows.append(
                {
                    "n_prompt": item.get("n_prompt"),
                    "n_gen": item.get("n_gen"),
                    "n_depth": item.get("n_depth"),
                    "avg_ts": item.get("avg_ts"),
                    "stddev_ts": item.get("stddev_ts"),
                    "avg_ns": item.get("avg_ns"),
                    "type_k": item.get("type_k"),
                    "type_v": item.get("type_v"),
                    "flash_attn": item.get("flash_attn"),
                }
            )
    return rows


def _run_batched_bench(
    batched_exe: Path,
    model_path: Path,
    kv_type_k: str,
    kv_type_v: str,
    bench_extra_args: list[str],
    env: dict[str, str],
    monitor: ResourceMonitor,
) -> list[dict[str, Any]]:
    cmd = [
        str(batched_exe),
        "-m",
        str(model_path),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-ctk",
        kv_type_k,
        "-ctv",
        kv_type_v,
        "-c",
        "4096",
        "-b",
        "2048",
        "-ub",
        "512",
        "-npp",
        "256",
        "-ntg",
        "128",
        "-npl",
        "1,4,8",
        "--output-format",
        "jsonl",
    ] + list(bench_extra_args)
    proc = run_monitored_subprocess(cmd, env=env, monitor=monitor, timeout=900)
    stdout, stderr = proc.stdout, proc.stderr

    results: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            results.append(obj)
        except json.JSONDecodeError:
            pass
    if proc.returncode != 0 and not results:
        return [{"error": stderr[-800:], "returncode": proc.returncode}]
    return results


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_sec: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            res = _http_json(f"{base_url}/health", timeout=5.0)
            if res.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError("Timed out waiting for llama-server /health")


def _extract_steps(resp: dict[str, Any]) -> list[dict[str, Any]]:
    raw_probs = resp.get("completion_probabilities") or resp.get("probs") or []
    steps: list[dict[str, Any]] = []
    for entry in raw_probs:
        tok = entry.get("token", entry.get("content", ""))
        top = entry.get("top_logprobs") or entry.get("probs") or []
        norm_top = []
        for t in top:
            norm_top.append(
                {
                    "token": t.get("token", t.get("tok_str", "")),
                    "id": t.get("id"),
                    "logprob": t.get("logprob", math_log(t.get("prob"))),
                }
            )
        steps.append({"token": tok, "id": entry.get("id"), "top_logprobs": norm_top})
    return steps


def math_log(prob: Any) -> float:
    import math

    if prob is None:
        return -100.0
    return math.log(max(1e-12, float(prob)))


def _parse_needle_suite(spec: str) -> list[tuple[str, int, list[float]]]:
    suite: list[tuple[str, int, list[float]]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        label, tok_s, count_s = part.split(":")
        count = int(count_s)
        if count == 5:
            depths = [0.10, 0.30, 0.50, 0.70, 0.90]
        elif count == 3:
            depths = [0.10, 0.50, 0.90]
        elif count == 1:
            depths = [0.50]
        else:
            depths = [round((i + 1) / (count + 1), 2) for i in range(count)]
        suite.append((label.strip(), int(tok_s), depths))
    return suite


def _run_server_tier1(
    server_exe: Path,
    model_path: Path,
    ctx_size: int,
    kv_type_k: str,
    kv_type_v: str,
    port: int,
    needle_suite: list[tuple[str, int, list[float]]],
    needle_n_predict: int,
    spec_type: str | None,
    spec_draft_model: Path | None,
    spec_draft_n_max: int,
    server_extra_args: list[str],
    env: dict[str, str],
    monitor: ResourceMonitor,
    save_ref_path: Path | None,
    ref_path: Path | None,
    run_id: str,
    trace_out_path: Path | None = None,
) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    log_path = _REPO_ROOT / "work" / f"llama-server-{port}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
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
        str(ctx_size),
        "-np",
        "1",
        "-fa",
        "on",
        "-ctk",
        kv_type_k,
        "-ctv",
        kv_type_v,
        "--no-webui",
        "--log-file",
        str(log_path),
    ]
    if spec_type:
        cmd.extend(
            [
                "--spec-type",
                spec_type,
                "--spec-draft-n-max",
                str(spec_draft_n_max),
                "-ctkd",
                kv_type_k,
                "-ctvd",
                kv_type_v,
            ]
        )
        if spec_draft_model is not None:
            cmd.extend(["--spec-draft-model", str(spec_draft_model), "--spec-draft-ngl", "99"])
    if server_extra_args:
        cmd.extend(server_extra_args)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
    monitor.add_pid(proc.pid)
    try:
        _wait_server_ready(base_url, proc)

        # T1a: 10 prompts x 32 greedy steps with top-20 logprobs
        print(f"[{run_id}]   T1a: 10 parity prompts (32 tok each)...", flush=True)
        t1a_records: list[dict[str, Any]] = []
        for idx, item in enumerate(PARITY_PROMPTS, start=1):
            prompt = format_inkling_prompt(item["prompt"])
            resp = _http_json(
                f"{base_url}/completion",
                {
                    "prompt": prompt,
                    "n_predict": 32,
                    "temperature": 0.0,
                    "seed": 42,
                    "n_probs": 20,
                    "cache_prompt": False,
                },
            )
            timings = resp.get("timings", {})
            t1a_records.append(
                {
                    "id": item["id"],
                    "content": resp.get("content", ""),
                    "tokens_evaluated": resp.get("tokens_evaluated"),
                    "tokens_predicted": resp.get("tokens_predicted"),
                    "prompt_ms": timings.get("prompt_ms"),
                    "predicted_ms": timings.get("predicted_ms"),
                    "steps": _extract_steps(resp),
                }
            )
            print(f"[{run_id}]     T1a {idx}/10 ({item['id']}) done", flush=True)

        if save_ref_path is not None:
            save_ref_path.parent.mkdir(parents=True, exist_ok=True)
            save_ref_path.write_text(json.dumps({"prompts": t1a_records}, indent=2), encoding="utf-8")

        trace_name: str | None = None
        if trace_out_path is not None:
            trace_out_path.parent.mkdir(parents=True, exist_ok=True)
            trace_out_path.write_text(json.dumps({"prompts": t1a_records}, indent=2), encoding="utf-8")
            trace_name = trace_out_path.name

        parity_summary: dict[str, Any] = {
            "prompt_count": len(t1a_records),
            "steps_per_prompt": 32,
            "has_logprobs": all(len(r["steps"]) > 0 and len(r["steps"][0].get("top_logprobs", [])) > 0 for r in t1a_records),
            "trace_file": trace_name,
        }
        if ref_path is not None:
            if not ref_path.exists():
                raise FileNotFoundError(f"Requested reference parity file does not exist: {ref_path}")
            ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
            parity_summary["vs_reference"] = {
                "reference_file": str(ref_path.name),
                "reference_sha256": file_sha256_cached(ref_path),
                **compute_topk_kl(ref_data["prompts"], t1a_records),
            }
        elif save_ref_path is not None:
            parity_summary["vs_reference"] = {
                "reference_file": "self",
                **compute_topk_kl(t1a_records, t1a_records),
            }
        else:
            parity_summary["vs_reference"] = {
                "reference_file": None,
                "status": "NO_REFERENCE",
            }

        # T1b & T2c: Multi-depth needle recall across configured suite
        needle_results: dict[str, Any] = {}
        cold_prefills: dict[str, Any] = {}
        for ctx_label, approx_tok, depths in needle_suite:
            print(f"[{run_id}]   T1b: Needle {ctx_label} ({len(depths)} depths)...", flush=True)
            runs: list[dict[str, Any]] = []
            passed = 0
            prompt_ms_list: list[float] = []
            prompt_tps_list: list[float] = []
            for idx, d in enumerate(depths):
                code = f"NEEDLE-{ctx_label.upper()}-{idx + 1}742"
                prompt = build_needle_prompt(approx_tok, d, code, seed=100 + idx)
                t0 = time.perf_counter()
                resp = _http_json(
                    f"{base_url}/completion",
                    {
                        "prompt": prompt,
                        "n_predict": needle_n_predict,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": False,
                    },
                    timeout=900.0,
                )
                wall_s = time.perf_counter() - t0
                content = resp.get("content", "")
                ok = check_needle_answer(content, code)
                if ok:
                    passed += 1
                timings = resp.get("timings", {})
                p_ms = timings.get("prompt_ms")
                p_tps = timings.get("prompt_per_second")
                if p_ms is not None:
                    prompt_ms_list.append(float(p_ms))
                if p_tps is not None:
                    prompt_tps_list.append(float(p_tps))
                print(
                    f"[{run_id}]     {ctx_label} depth={d:.2f}: pass={ok}, tok={resp.get('tokens_evaluated')}, ttft={p_ms}ms",
                    flush=True,
                )
                runs.append(
                    {
                        "depth_frac": d,
                        "needle_code": code,
                        "tokens_evaluated": resp.get("tokens_evaluated"),
                        "passed": ok,
                        "response_preview": content.strip()[:120],
                        "prompt_ms": p_ms,
                        "prompt_per_second": p_tps,
                        "predicted_per_second": timings.get("predicted_per_second"),
                        "wall_s": round(wall_s, 3),
                    }
                )
            needle_results[ctx_label] = {"passed": passed, "total": len(depths), "runs": runs}
            cold_prefills[ctx_label] = {
                "mean_prompt_ms": round(sum(prompt_ms_list) / len(prompt_ms_list), 2) if prompt_ms_list else None,
                "mean_prompt_tok_s": round(sum(prompt_tps_list) / len(prompt_tps_list), 2) if prompt_tps_list else None,
            }

        # T2 server decode probe (256 greedy tokens)
        print(f"[{run_id}]   T2 server decode probe (256 tok, greedy)...", flush=True)
        srv_prompt = format_inkling_prompt(
            "Write a clean Python implementation of binary search with edge-case handling and docstrings, then trace it on [1, 3, 5, 7, 9] for target 7."
        )
        srv_resp = _http_json(
            f"{base_url}/completion",
            {
                "prompt": srv_prompt,
                "n_predict": 256,
                "temperature": 0.0,
                "seed": 42,
                "cache_prompt": False,
            },
            timeout=600.0,
        )
        srv_timings = srv_resp.get("timings", {})

        # T1c: Long-prose anti-looping stress test (temp=1.0, 1024 tokens)
        print(f"[{run_id}]   T1c: Long-prose anti-looping (1024 tok, temp=1.0)...", flush=True)
        prose_prompt = format_inkling_prompt(LONG_PROSE_PROMPT)
        prose_resp = _http_json(
            f"{base_url}/completion",
            {
                "prompt": prose_prompt,
                "n_predict": 1024,
                "temperature": 1.0,
                "seed": 42,
                "cache_prompt": False,
            },
            timeout=600.0,
        )
        prose_text = prose_resp.get("content", "")
        prose_metrics = compute_dup8(prose_text)
        prose_timings = prose_resp.get("timings", {})

        return {
            "t1a_prompts": {
                **parity_summary,
                "samples": [
                    {
                        "id": r["id"],
                        "tokens_predicted": r["tokens_predicted"],
                        "content_preview": r["content"][:160],
                    }
                    for r in t1a_records
                ],
            },
            "t1b_needle": needle_results,
            "t1c_long_prose": {
                "tokens_predicted": prose_resp.get("tokens_predicted"),
                "predicted_per_second": prose_timings.get("predicted_per_second"),
                **prose_metrics,
                "text_preview": prose_text[:240],
            },
            "t2c_cold_prefill_ttft": cold_prefills,
            "t2_server_decode": {
                "tokens_evaluated": srv_resp.get("tokens_evaluated"),
                "tokens_predicted": srv_resp.get("tokens_predicted"),
                "prompt_per_second": srv_timings.get("prompt_per_second"),
                "predicted_per_second": srv_timings.get("predicted_per_second"),
                "prompt_ms": srv_timings.get("prompt_ms"),
                "predicted_ms": srv_timings.get("predicted_ms"),
            },
        }
    finally:
        monitor.remove_pid(proc.pid)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def determine_exit_code(
    payload: dict[str, Any],
    *,
    collect_only: bool = False,
    save_reference: bool = False,
) -> int:
    """Return 0 when collecting/saving reference or all gates PASS; 2 when acceptance gates fail/incomplete."""
    if collect_only or save_reference:
        return 0
    overall = str((payload.get("gate_evaluation") or {}).get("overall") or "INCOMPLETE")
    return 0 if overall == "PASS" else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Rung 0/N baseline tests on Inkling-2-Mini.")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--backend", required=True, choices=["rocm", "vulkan"])
    ap.add_argument("--bin-dir", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--ctx-size", type=int, default=20480)
    ap.add_argument("--kv-type", default="f16")
    ap.add_argument("--kv-type-v", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--prefill-sizes", default="2048,4096")
    ap.add_argument("--depths", default="4096,16384")
    ap.add_argument("--needle-suite", default="8k:7800:5,16k:15500:5")
    ap.add_argument("--needle-n-predict", type=int, default=128)
    ap.add_argument("--spec-type", default=None)
    ap.add_argument("--spec-draft-model", type=Path, default=None)
    ap.add_argument("--spec-draft-n-max", type=int, default=5)
    ap.add_argument("--bench-extra-arg", action="append", default=[])
    ap.add_argument("--server-extra-arg", action="append", default=[])
    ap.add_argument("--skip-llama-bench", action="store_true")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--extra-path", action="append", default=[])
    ap.add_argument("--save-reference", type=Path, default=None)
    ap.add_argument("--reference-parity", type=Path, default=None)
    ap.add_argument("--adapter-luid", default=None, help="Explicit Windows typeperf GPU adapter LUID substring.")
    ap.add_argument(
        "--collect-only",
        action="store_true",
        help="Write result JSON and exit 0 even when gate_evaluation.overall != PASS.",
    )
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    kv_type_k = args.kv_type
    kv_type_v = args.kv_type_v or args.kv_type
    kv_label = kv_type_k if kv_type_k == kv_type_v else f"{kv_type_k}/{kv_type_v}"

    prefill_sizes = [int(x.strip()) for x in args.prefill_sizes.split(",") if x.strip()]
    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    needle_suite = _parse_needle_suite(args.needle_suite)

    extra_paths = list(args.extra_path)
    if args.backend == "rocm" and not extra_paths:
        extra_paths = DEFAULT_ROCM_SDK_PATHS
    env = _build_env(extra_paths)

    if args.reference_parity is not None and not args.reference_parity.exists():
        raise FileNotFoundError(f"--reference-parity file does not exist: {args.reference_parity}")

    bench_exe = args.bin_dir / "llama-bench.exe"
    batched_exe = args.bin_dir / "llama-batched-bench.exe"
    server_exe = args.bin_dir / "llama-server.exe"

    hw = _collect_hardware_info(bench_exe, env)
    if "(none)" in hw["devices_output"]:
        raise RuntimeError(f"No GPU devices detected for backend={args.backend}: {hw['devices_output']}")

    trace_out = args.out.with_suffix(".t1a_trace.json")

    with ResourceMonitor(total_vram_mib=hw["total_vram_mib"], interval_sec=1.0, adapter_luid=args.adapter_luid) as monitor:
        if args.skip_llama_bench:
            t2a: list[dict[str, Any]] = []
            t2b: list[dict[str, Any]] = []
        else:
            print(f"[{args.run_id}] Running T2a llama-bench...", flush=True)
            t2a = _run_llama_bench(bench_exe, args.model, kv_type_k, kv_type_v, args.reps, prefill_sizes, depths, args.bench_extra_arg, env, monitor)
            print(f"[{args.run_id}] Running T2b llama-batched-bench...", flush=True)
            t2b = _run_batched_bench(batched_exe, args.model, kv_type_k, kv_type_v, args.bench_extra_arg, env, monitor)
        print(f"[{args.run_id}] Running Tier 1 via llama-server...", flush=True)
        t1 = _run_server_tier1(
            server_exe=server_exe,
            model_path=args.model,
            ctx_size=args.ctx_size,
            kv_type_k=kv_type_k,
            kv_type_v=kv_type_v,
            port=args.port,
            needle_suite=needle_suite,
            needle_n_predict=args.needle_n_predict,
            spec_type=args.spec_type,
            spec_draft_model=args.spec_draft_model,
            spec_draft_n_max=args.spec_draft_n_max,
            server_extra_args=args.server_extra_arg,
            env=env,
            monitor=monitor,
            save_ref_path=args.save_reference,
            ref_path=args.reference_parity,
            run_id=args.run_id,
            trace_out_path=trace_out,
        )

    res_summary = monitor.summary()
    model_full_sha = file_sha256_cached(args.model)
    payload: dict[str, Any] = {
        "meta": {
            "run_id": args.run_id,
            "backend": args.backend,
            "model_name": args.model.name,
            "model_size_bytes": args.model.stat().st_size,
            "model_sha256_head": (model_full_sha or _file_sha256_prefix(args.model))[:16],
            "model_sha256": model_full_sha,
            "ctx_size": args.ctx_size,
            "kv_type": kv_label,
            "flash_attn": "on",
            "spec_type": args.spec_type,
            "spec_draft_model": args.spec_draft_model.name if args.spec_draft_model else None,
            "spec_draft_n_max": args.spec_draft_n_max if args.spec_type else None,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "provenance": collect_provenance(
            exe_path=server_exe,
            model_path=args.model,
            draft_path=args.spec_draft_model,
            command=sys.argv,
            env=env,
        ),
        "hardware": hw,
        "tier1_parity": {
            "t1a_prompts": t1["t1a_prompts"],
            "t1b_needle": t1["t1b_needle"],
            "t1c_long_prose": t1["t1c_long_prose"],
        },
        "tier2_throughput": {
            "t2a_llama_bench": t2a,
            "t2b_batched_bench": t2b,
            "t2c_cold_prefill_ttft": t1["t2c_cold_prefill_ttft"],
            "t2_server_decode": t1["t2_server_decode"],
        },
        "tier3_resources": res_summary,
    }
    payload["gate_evaluation"] = evaluate_gates(payload)

    errors = validate_result_schema(payload)
    if errors:
        raise RuntimeError(f"Result schema validation failed: {errors}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{args.run_id}] Wrote {args.out} (gates={payload['gate_evaluation']['overall']})", flush=True)
    return determine_exit_code(
        payload,
        collect_only=args.collect_only,
        save_reference=args.save_reference is not None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
