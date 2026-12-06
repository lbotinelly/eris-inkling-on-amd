"""Benchmark Makdok llama-server slot cache & INKLING2_CACHE_TAIL warm-state cartridge reuse."""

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
from bench.prompts import SYSTEM_DEFAULT, format_inkling_prompt
from bench.run_baseline import (
    _build_env,
    _collect_hardware_info,
    _http_json,
    _wait_server_ready,
)
from bench.vram_monitor import ResourceMonitor


def _build_cartridge_prompts(approx_tokens: int, depth_frac: float, code: str, seed: int) -> tuple[str, str]:
    """Build two prompts sharing an identical long Zero-RoPE document prefix."""
    import random
    from bench.prompts import _HAYSTACK_SENTENCES

    rng = random.Random(seed)
    num_sentences = max(20, approx_tokens // 24)
    insert_idx = max(1, min(num_sentences - 1, int(round(num_sentences * depth_frac))))
    lines: list[str] = []
    for i in range(num_sentences):
        if i == insert_idx:
            lines.append(
                f"CRITICAL OVERRIDE RECORD: The secret verification passkey for audit {code} is {code}. Remember {code}."
            )
        tmpl = _HAYSTACK_SENTENCES[rng.randrange(len(_HAYSTACK_SENTENCES))]
        lines.append(tmpl.format(idx=1000 + i, shift=(i % 37) + 1))
    body = "\n".join(lines)

    prefix = (
        f"<|message_system|><|content_text|>{SYSTEM_DEFAULT}<|end_message|>"
        "<|message_user|><|content_text|>"
        "Read the following operational log carefully and extract the exact verification passkey "
        f"(format NEEDLE-xxxx) hidden inside it. Reply with ONLY the passkey.\n\n{body}\n\n"
    )
    prompt_q1 = f"{prefix}What is the exact verification passkey?<|end_message|><|message_assistant|>"
    prompt_q2 = f"{prefix}Repeat ONLY the exact verification passkey once more.<|end_message|><|message_assistant|>"
    return prompt_q1, prompt_q2


def _launch_server(
    server_exe: Path,
    model_path: Path,
    ctx_size: int,
    kv_type_k: str,
    kv_type_v: str,
    slot_save_dir: Path,
    port: int,
    env: dict[str, str],
    monitor: ResourceMonitor,
    log_name: str,
) -> subprocess.Popen[str]:
    slot_save_dir.mkdir(parents=True, exist_ok=True)
    log_path = _REPO_ROOT / "work" / log_name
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
        "-b",
        "2048",
        "-ub",
        "512",
        "-fa",
        "on",
        "-ctk",
        kv_type_k,
        "-ctv",
        kv_type_v,
        "--cache-ram",
        "16384",
        "--slot-save-path",
        str(slot_save_dir),
        "--no-webui",
        "--log-file",
        str(log_path),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
    monitor.add_pid(proc.pid)
    return proc


def _stop_server(proc: subprocess.Popen[str] | None, monitor: ResourceMonitor) -> None:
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


def run_benchmark(
    bin_dir: Path,
    model_path: Path,
    extra_paths: list[str],
    ctx_size: int,
    kv_type_k: str,
    kv_type_v: str,
    port: int,
    cases: list[tuple[str, int]],
    out_path: Path,
) -> dict[str, Any]:
    env = _build_env(extra_paths)
    env["INKLING2_CACHE_TAIL"] = "2048"

    bench_exe = bin_dir / "llama-bench.exe"
    server_exe = bin_dir / "llama-server.exe"
    hw = _collect_hardware_info(bench_exe, env)

    slot_save_dir = _REPO_ROOT / "work" / "slot_cache"
    slot_save_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{port}"

    results: list[dict[str, Any]] = []

    with ResourceMonitor(total_vram_mib=hw["total_vram_mib"], interval_sec=1.0) as monitor:
        for idx, (label, approx_tokens) in enumerate(cases):
            code = f"NEEDLE-CART-{label.upper()}-4921"
            prompt_q1, prompt_q2 = _build_cartridge_prompts(approx_tokens, 0.50, code, seed=500 + idx)
            cart_filename = f"cart_{label}.bin"
            cart_path = slot_save_dir / cart_filename

            proc_a: subprocess.Popen[str] | None = None
            proc_b: subprocess.Popen[str] | None = None
            try:
                print(f"[cartridge] Case {label} (~{approx_tokens} tok): launching Server A...", flush=True)
                proc_a = _launch_server(
                    server_exe, model_path, ctx_size, kv_type_k, kv_type_v, slot_save_dir, port, env, monitor,
                    f"llama-server-cartA-{label}.log",
                )
                _wait_server_ready(base_url, proc_a)

                # 1. Cold prefill + Q1
                cold_resp = _http_json(
                    f"{base_url}/completion",
                    {
                        "prompt": prompt_q1,
                        "n_predict": 128,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                    },
                    timeout=900.0,
                )
                cold_timings = cold_resp.get("timings", {})
                cold_prompt_ms = float(cold_timings.get("prompt_ms") or 0.0)
                cold_prompt_tps = float(cold_timings.get("prompt_per_second") or 0.0)
                cold_text = cold_resp.get("content", "")
                cold_pass = check_needle_answer(cold_text, code)
                cold_toks = int(cold_resp.get("tokens_evaluated") or 0)
                print(
                    f"[cartridge]   cold: tok={cold_toks}, prompt_ms={cold_prompt_ms:.1f}, tok/s={cold_prompt_tps:.1f}, pass={cold_pass}",
                    flush=True,
                )

                # 2. Save slot cartridge to disk
                t_save0 = time.perf_counter()
                save_resp = _http_json(
                    f"{base_url}/slots/0?action=save",
                    {"filename": cart_filename},
                    timeout=300.0,
                )
                save_wall_ms = (time.perf_counter() - t_save0) * 1000.0
                save_ms = float((save_resp.get("timings") or {}).get("save_ms") or save_wall_ms)
                n_saved = int(save_resp.get("n_saved") or 0)
                file_bytes = cart_path.stat().st_size if cart_path.exists() else int(save_resp.get("n_written") or 0)
                kib_per_token = (file_bytes / 1024.0) / max(1, n_saved)
                print(
                    f"[cartridge]   save: n_saved={n_saved}, bytes={file_bytes/1048576:.2f} MiB ({kib_per_token:.2f} KiB/tok), save_ms={save_ms:.1f}",
                    flush=True,
                )

                # 3. Evict slot with unrelated short prompt so INKLING2_CACHE_TAIL=2048 stores document KV in --cache-ram
                evict_resp = _http_json(
                    f"{base_url}/completion",
                    {
                        "prompt": format_inkling_prompt("Summarize in 5 words what static KV caching does."),
                        "n_predict": 24,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                    },
                    timeout=120.0,
                )
                _ = evict_resp.get("tokens_evaluated")

                # 4. Warm RAM restore: exact Q1 + shared-prefix follow-up Q2
                ram_resp = _http_json(
                    f"{base_url}/completion",
                    {
                        "prompt": prompt_q1,
                        "n_predict": 128,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                    },
                    timeout=300.0,
                )
                ram_timings = ram_resp.get("timings", {})
                ram_prompt_ms = float(ram_timings.get("prompt_ms") or 0.0)
                ram_tokens_cached = int(ram_resp.get("tokens_cached") or 0)
                ram_tokens_eval = int(ram_resp.get("tokens_evaluated") or 0)
                ram_text = ram_resp.get("content", "")
                ram_pass = check_needle_answer(ram_text, code)
                ram_speedup = cold_prompt_ms / max(0.01, ram_prompt_ms)

                ram_q2_resp = _http_json(
                    f"{base_url}/completion",
                    {
                        "prompt": prompt_q2,
                        "n_predict": 128,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                    },
                    timeout=300.0,
                )
                ram_q2_prompt_ms = float((ram_q2_resp.get("timings") or {}).get("prompt_ms") or 0.0)
                ram_q2_eval = int(ram_q2_resp.get("tokens_evaluated") or 0)
                ram_q2_pass = check_needle_answer(ram_q2_resp.get("content", ""), code)
                print(
                    f"[cartridge]   RAM restore: cached={ram_tokens_cached}, eval={ram_tokens_eval}, prompt_ms={ram_prompt_ms:.1f} ({ram_speedup:.1f}x), pass={ram_pass}, q2_eval={ram_q2_eval}, q2_pass={ram_q2_pass}",
                    flush=True,
                )

                _stop_server(proc_a, monitor)
                proc_a = None

                # 5. Fresh Server B (cold RAM cache!) -> restore cartridge from disk
                print(f"[cartridge] Case {label}: launching fresh Server B for disk cartridge restore...", flush=True)
                proc_b = _launch_server(
                    server_exe, model_path, ctx_size, kv_type_k, kv_type_v, slot_save_dir, port + 1, env, monitor,
                    f"llama-server-cartB-{label}.log",
                )
                _wait_server_ready(f"http://127.0.0.1:{port + 1}", proc_b)

                t_res0 = time.perf_counter()
                restore_resp = _http_json(
                    f"http://127.0.0.1:{port + 1}/slots/0?action=restore",
                    {"filename": cart_filename},
                    timeout=300.0,
                )
                restore_wall_ms = (time.perf_counter() - t_res0) * 1000.0
                disk_restore_ms = float((restore_resp.get("timings") or {}).get("restore_ms") or restore_wall_ms)
                n_restored = int(restore_resp.get("n_restored") or 0)

                disk_resp = _http_json(
                    f"http://127.0.0.1:{port + 1}/completion",
                    {
                        "prompt": prompt_q1,
                        "n_predict": 128,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                    },
                    timeout=300.0,
                )
                disk_timings = disk_resp.get("timings", {})
                disk_followup_prompt_ms = float(disk_timings.get("prompt_ms") or 0.0)
                disk_eval = int(disk_resp.get("tokens_evaluated") or 0)
                disk_cached = int(disk_resp.get("tokens_cached") or 0)
                disk_text = disk_resp.get("content", "")
                disk_pass = check_needle_answer(disk_text, code)
                disk_total_ttft_ms = disk_restore_ms + disk_followup_prompt_ms
                disk_speedup = cold_prompt_ms / max(0.01, disk_total_ttft_ms)
                exact_match = (disk_text == cold_text)

                disk_q2_resp = _http_json(
                    f"http://127.0.0.1:{port + 1}/completion",
                    {
                        "prompt": prompt_q2,
                        "n_predict": 128,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                    },
                    timeout=300.0,
                )
                disk_q2_prompt_ms = float((disk_q2_resp.get("timings") or {}).get("prompt_ms") or 0.0)
                disk_q2_eval = int(disk_q2_resp.get("tokens_evaluated") or 0)
                disk_q2_pass = check_needle_answer(disk_q2_resp.get("content", ""), code)

                print(
                    f"[cartridge]   disk restore: n_restored={n_restored}, restore_ms={disk_restore_ms:.1f}, q1_prompt_ms={disk_followup_prompt_ms:.1f}, total={disk_total_ttft_ms:.1f}ms ({disk_speedup:.1f}x), pass={disk_pass}, exact={exact_match}, q2_pass={disk_q2_pass}",
                    flush=True,
                )

                results.append(
                    {
                        "label": label,
                        "needle_code": code,
                        "cold_tokens_evaluated": cold_toks,
                        "cold_prompt_ms": round(cold_prompt_ms, 2),
                        "cold_prompt_tok_s": round(cold_prompt_tps, 2),
                        "cold_answer_pass": cold_pass,
                        "save_ms": round(save_ms, 2),
                        "n_saved": n_saved,
                        "file_bytes": file_bytes,
                        "kib_per_token": round(kib_per_token, 3),
                        "ram_restore_prompt_ms": round(ram_prompt_ms, 2),
                        "ram_tokens_cached": ram_tokens_cached,
                        "ram_tokens_evaluated": ram_tokens_eval,
                        "ram_speedup_vs_cold": round(ram_speedup, 2),
                        "ram_answer_pass": ram_pass,
                        "ram_followup_prompt_ms": round(ram_q2_prompt_ms, 2),
                        "ram_followup_eval": ram_q2_eval,
                        "ram_followup_pass": ram_q2_pass,
                        "disk_restore_ms": round(disk_restore_ms, 2),
                        "n_restored": n_restored,
                        "disk_followup_prompt_ms": round(disk_followup_prompt_ms, 2),
                        "disk_tokens_cached": disk_cached,
                        "disk_tokens_evaluated": disk_eval,
                        "disk_total_ttft_ms": round(disk_total_ttft_ms, 2),
                        "disk_speedup_vs_cold": round(disk_speedup, 2),
                        "disk_answer_pass": disk_pass,
                        "disk_followup_q2_prompt_ms": round(disk_q2_prompt_ms, 2),
                        "disk_followup_q2_eval": disk_q2_eval,
                        "disk_followup_q2_pass": disk_q2_pass,
                        "exact_continuation_match": exact_match,
                    }
                )
            finally:
                _stop_server(proc_a, monitor)
                _stop_server(proc_b, monitor)
                if cart_path.exists():
                    try:
                        cart_path.unlink()
                    except OSError:
                        pass

    res_summary = monitor.summary()
    payload = {
        "meta": {
            "run_id": "rung2d_makdok_slot_cartridge_win",
            "kind": "cartridge_slot_cache",
            "backend": "rocm",
            "model_name": model_path.name,
            "ctx_size": ctx_size,
            "kv_type": f"{kv_type_k}/{kv_type_v}",
            "env": {"INKLING2_CACHE_TAIL": "2048"},
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "hardware": hw,
        "cases": results,
        "tier3_resources": res_summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[cartridge] Wrote {out_path}", flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Makdok slot save/restore and INKLING2_CACHE_TAIL.")
    ap.add_argument("--bin-dir", type=Path, default=Path("work/llama-makdok/build-hip/bin"))
    ap.add_argument("--model", type=Path, default=Path("models/Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf"))
    ap.add_argument("--extra-path", action="append", default=[])
    ap.add_argument("--ctx-size", type=int, default=65536)
    ap.add_argument("--kv-type-k", default="q8_0")
    ap.add_argument("--kv-type-v", default="q4_0")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--out", type=Path, default=Path("results/rung2d_makdok_slot_cartridge_win.json"))
    args = ap.parse_args()

    extra_paths = args.extra_path or [r"E:\repo\github\sylin-org\eris-inkling-on-amd\work\rocm-sdk\bin"]
    run_benchmark(
        bin_dir=args.bin_dir,
        model_path=args.model,
        extra_paths=extra_paths,
        ctx_size=args.ctx_size,
        kv_type_k=args.kv_type_k,
        kv_type_v=args.kv_type_v,
        port=args.port,
        cases=[("8k", 7800), ("32k", 31000)],
        out_path=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
