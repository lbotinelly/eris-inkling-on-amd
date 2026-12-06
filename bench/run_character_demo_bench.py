"""Benchmark a real character-sheet .md workflow: Vanilla Inkling vs. Kitted-Out Inkling + Cartridges."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.prompts import SYSTEM_DEFAULT, format_inkling_prompt
from bench.provenance import collect_provenance
from bench.run_baseline import _collect_hardware_info, _http_json, _wait_server_ready
from bench.vram_monitor import ResourceMonitor
from scripts.serve_inkling import build_launch_spec

_LOCATIONS = [
    ("Harbor District", "Salt-stained limestone seawalls, brass foghorns, and dry-dock slipways where retired trawlers are refitted before the autumn storms."),
    ("Clockmaker Row", "Narrow cobbled alleys smelled of machine oil and cedar shavings; apprentices test escapements on public benches before dusk."),
    ("Observatory Hill", "An iron-domed refraction tower overlooking the cape, stacked with tide tables, brass sextants, and stormbarometer ledgers."),
    ("Sunken Market", "Low-tide vaults beneath the old pier where salvagers barter copper wire, chart tubes, and waterproofed signal lanterns."),
]


def build_character_sheet_md(approx_tokens: int = 9500) -> str:
    """Build a realistic Markdown character bible and session log of ~approx_tokens."""
    header = """# Character Bible: Kaelen Vance, Lantern-Warden of Oakhaven

## Identity & Voice
- Name: Kaelen Vance
- Role: Retired harbor hydrographer and night lantern-warden of Oakhaven
- Voice rules: Stay strictly in character as Kaelen Vance. Speak in grounded, observant, practical prose with dry coastal humor. Never mention being an AI or language model.
- Physical tells: Rubs a scarred left thumb along an unlit brass pocket lighter when thinking; carries a salt-warped surveyor's notebook.
- Favorite quiet haunt: **The Copper Astrolabe** (a cramped chartroom tavern beside Pier 4 where old pilots drink spiced chicory).
- Unbroken personal oath: **"Keep the harbor beacon lit until the third tide."**

## Core Relationships
- Mara Lind: Chief pilot at Oakhaven Port Authority; trusts Kaelen's tide calculations more than the new telegraph gauges.
- Tarek Solis: Apprentice prism-grinder at the South Lighthouse; constantly borrows Kaelen's Vernier calipers.
- Inspector Halloway: Harbor customs auditor who owes Kaelen three favors from the winter gale of '41.

## Chronological Field & Session Log
"""
    entries: list[str] = []
    # ~48 tokens per log entry -> target remaining tokens after ~240 token header
    target_entries = max(30, (approx_tokens - 240) // 48)
    for i in range(1, target_entries + 1):
        loc_name, loc_desc = _LOCATIONS[(i - 1) % len(_LOCATIONS)]
        day = 100 + i
        baro = 992 + (i * 3) % 28
        entries.append(
            f"### Entry {day:03d} — {loc_name}\n"
            f"Checked meridian Alignment Marker #{10 + (i % 19)} ({loc_desc}) Barometric reading {baro} hPa, "
            f"swell interval {7 + (i % 6)} seconds, lamp oil reserve at {64 + (i * 5) % 35}% capacity.\n"
        )
    return header + "\n".join(entries)


def build_character_prompts(approx_tokens: int = 9500) -> tuple[str, str, str]:
    """Build shared character .md prefix plus two in-character follow-up prompts."""
    char_md = build_character_sheet_md(approx_tokens=approx_tokens)
    prefix = (
        f"<|message_system|><|content_text|>{SYSTEM_DEFAULT}<|end_message|>"
        "<|message_user|><|content_text|>"
        "Adopt the character documented in the Markdown character sheet below and respond completely in character.\n\n"
        f"{char_md}\n\n"
    )
    q1 = (
        f"{prefix}"
        "As Kaelen Vance, a nervous apprentice asks where you go to think in peace and what promise still keeps you walking the seawall at night. "
        "Reply in 2 concise paragraphs mentioning the exact haunt name and your personal oath."
        "<|end_message|><|message_assistant|>"
    )
    q2 = (
        f"{prefix}"
        "As Kaelen Vance, give the harbor watch a quick briefing: name your favorite quiet tavern and state your unbroken personal oath verbatim."
        "<|end_message|><|message_assistant|>"
    )
    return prefix, q1, q2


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


def _http_stream_completion(
    url: str,
    payload: dict[str, Any],
    *,
    extra_wait_ms: float = 0.0,
    timeout: float = 900.0,
) -> dict[str, Any]:
    """Stream SSE completion from llama-server and record true monotonic client TTFT and total time."""
    req_payload = {**payload, "stream": True}
    req = urllib.request.Request(
        url,
        data=json.dumps(req_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    first_token_ms: float | None = None
    chunks: list[str] = []
    last_obj: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            last_obj = obj
            delta = obj.get("content") or ""
            if delta:
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t_start) * 1000.0
                chunks.append(delta)
    client_completion_ms = (time.perf_counter() - t_start) * 1000.0
    if first_token_ms is None:
        first_token_ms = client_completion_ms

    out = dict(last_obj)
    out["content"] = "".join(chunks)
    out["_client_ttft_ms"] = round(extra_wait_ms + first_token_ms, 2)
    out["_client_total_ms"] = round(extra_wait_ms + client_completion_ms, 2)
    return out


def _extract_completion_metrics(resp: dict[str, Any], extra_wait_ms: float = 0.0) -> dict[str, Any]:
    timings = resp.get("timings") or {}
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    predicted_ms = float(timings.get("predicted_ms") or 0.0)
    wait_ms = extra_wait_ms + prompt_ms
    total_ms = wait_ms + predicted_ms
    text = (resp.get("content") or "").strip()
    low = text.lower()
    return {
        "tokens_evaluated": int(resp.get("tokens_evaluated") or 0),
        "tokens_cached": int(resp.get("tokens_cached") or 0),
        "tokens_predicted": int(resp.get("tokens_predicted") or 0),
        "prompt_ms": round(prompt_ms, 2),
        "prompt_tok_s": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "restore_ms": round(extra_wait_ms, 2),
        "wait_to_first_token_ms": round(wait_ms, 2),
        "predicted_ms": round(predicted_ms, 2),
        "decode_tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "total_wall_ms": round(total_ms, 2),
        "client_ttft_ms": resp.get("_client_ttft_ms"),
        "client_total_ms": resp.get("_client_total_ms"),
        "recall_tavern": "copper astrolabe" in low,
        "recall_oath": "third tide" in low and "harbor beacon" in low,
        "preview": text[:280],
    }


def _launch_vanilla(
    server_exe: Path,
    model_path: Path,
    port: int,
    ctx_size: int,
    monitor: ResourceMonitor,
    log_name: str,
) -> subprocess.Popen[str]:
    log_path = _REPO_ROOT / "work" / log_name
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
        "f16",
        "-ctv",
        "f16",
        "--no-webui",
        "--log-file",
        str(log_path),
    ]
    env = os.environ.copy()
    rocm_sdk_bin = _REPO_ROOT / "work" / "rocm-sdk" / "bin"
    if rocm_sdk_bin.exists():
        env["PATH"] = f"{rocm_sdk_bin}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
    monitor.add_pid(proc.pid)
    return proc


def run_demo_bench(out_path: Path, approx_tokens: int = 9500, adapter_luid: str | None = None) -> dict[str, Any]:
    prefix, _, prompt_q = build_character_prompts(approx_tokens=approx_tokens)
    bake_prompt = f"{prefix}Confirm with OK.<|end_message|><|message_assistant|>"

    makdok_bench = _REPO_ROOT / "work" / "llama-makdok" / "build-hip" / "bin" / "llama-bench.exe"
    rocm_sdk_env = os.environ.copy()
    rocm_sdk_bin = _REPO_ROOT / "work" / "rocm-sdk" / "bin"
    if rocm_sdk_bin.exists():
        rocm_sdk_env["PATH"] = f"{rocm_sdk_bin}{os.pathsep}{rocm_sdk_env.get('PATH', '')}"
    hw = _collect_hardware_info(makdok_bench, rocm_sdk_env)

    vanilla_vulkan = _REPO_ROOT / "tools" / "bin" / "llama-b13024-vulkan" / "llama-server.exe"
    vanilla_rocm = _REPO_ROOT / "tools" / "bin" / "llama-b13024-rocm" / "llama-server.exe"
    vanilla_model = _REPO_ROOT / "models" / "Inkling-2-Mini-Q4_K_M.gguf"

    slot_dir = _REPO_ROOT / "work" / "cartridges_payoff_tmp"
    shutil.rmtree(slot_dir, ignore_errors=True)
    slot_dir.mkdir(parents=True, exist_ok=True)

    arms: dict[str, Any] = {}
    kitted_info: dict[str, Any] = {}
    with ResourceMonitor(total_vram_mib=hw["total_vram_mib"], interval_sec=1.0, adapter_luid=adapter_luid) as monitor:
        try:
            # 1. Vanilla Vulkan (no cartridge, streamed exact same prompt_q)
            print("[demo-bench] 1/4 Vanilla Vulkan (no cartridge, streamed)...", flush=True)
            proc: subprocess.Popen[str] | None = None
            try:
                proc = _launch_vanilla(vanilla_vulkan, vanilla_model, 18110, 20480, monitor, "demo_vulkan.log")
                _wait_server_ready("http://127.0.0.1:18110", proc)
                resp = _http_stream_completion(
                    "http://127.0.0.1:18110/completion",
                    {"prompt": prompt_q, "n_predict": 192, "temperature": 0.0, "seed": 42, "cache_prompt": False},
                    timeout=900.0,
                )
                arms["vanilla_vulkan"] = _extract_completion_metrics(resp)
                print(
                    f"  -> client_ttft={arms['vanilla_vulkan']['client_ttft_ms']} ms, "
                    f"client_total={arms['vanilla_vulkan']['client_total_ms']} ms",
                    flush=True,
                )
            finally:
                _stop_proc(proc, monitor)

            # 2. Vanilla ROCm (no cartridge, streamed exact same prompt_q)
            print("[demo-bench] 2/4 Vanilla ROCm (no cartridge, streamed)...", flush=True)
            proc = None
            try:
                proc = _launch_vanilla(vanilla_rocm, vanilla_model, 18111, 20480, monitor, "demo_rocm.log")
                _wait_server_ready("http://127.0.0.1:18111", proc)
                resp = _http_stream_completion(
                    "http://127.0.0.1:18111/completion",
                    {"prompt": prompt_q, "n_predict": 192, "temperature": 0.0, "seed": 42, "cache_prompt": False},
                    timeout=600.0,
                )
                arms["vanilla_rocm"] = _extract_completion_metrics(resp)
                print(
                    f"  -> client_ttft={arms['vanilla_rocm']['client_ttft_ms']} ms, "
                    f"client_total={arms['vanilla_rocm']['client_total_ms']} ms",
                    flush=True,
                )
            finally:
                _stop_proc(proc, monitor)

            # 3. Kitted-out companion: Cold (same prompt_q) + Bake prefix + Warm RAM cartridge (same prompt_q)
            print("[demo-bench] 3/4 Kitted-Out companion (Cold + Warm RAM cartridge, streamed)...", flush=True)
            cmd_a, env_a, kitted_info = build_launch_spec(
                "companion",
                port=18112,
                slot_dir=slot_dir,
                no_webui=True,
                extra_args=["--log-file", str(_REPO_ROOT / "work" / "demo_kitted_a.log")],
            )
            proc_a: subprocess.Popen[str] | None = None
            try:
                proc_a = subprocess.Popen(cmd_a, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env_a)
                monitor.add_pid(proc_a.pid)
                _wait_server_ready("http://127.0.0.1:18112", proc_a)

                # 3a Cold (cache_prompt=False so it does not pre-warm the follow-up; identical prompt_q)
                cold_resp = _http_stream_completion(
                    "http://127.0.0.1:18112/completion",
                    {"prompt": prompt_q, "n_predict": 192, "temperature": 0.0, "seed": 42, "cache_prompt": False, "id_slot": 0},
                    timeout=600.0,
                )
                arms["kitted_cold"] = _extract_completion_metrics(cold_resp)

                # Bake shared character prefix onto slot 0, save .bin, then evict slot 0 to --cache-ram
                _http_json(
                    "http://127.0.0.1:18112/completion",
                    {"prompt": bake_prompt, "n_predict": 1, "temperature": 0.0, "seed": 42, "cache_prompt": True, "id_slot": 0},
                    timeout=600.0,
                )
                t0 = time.perf_counter()
                save_resp = _http_json(
                    "http://127.0.0.1:18112/slots/0?action=save",
                    {"filename": "kaelen.bin"},
                    timeout=300.0,
                )
                save_ms = float((save_resp.get("timings") or {}).get("save_ms") or (time.perf_counter() - t0) * 1000.0)
                cart_file = slot_dir / "kaelen.bin"
                arms["cartridge_save"] = {
                    "save_ms": round(save_ms, 2),
                    "n_saved": int(save_resp.get("n_saved") or 0),
                    "file_mib": round(cart_file.stat().st_size / 1048576.0, 2) if cart_file.exists() else None,
                }

                # Evict slot 0 so INKLING2_CACHE_TAIL=2048 moves prefix into --cache-ram
                _http_json(
                    "http://127.0.0.1:18112/completion",
                    {
                        "prompt": format_inkling_prompt("Summarize lighthouse foghorn safety in one short sentence."),
                        "n_predict": 24,
                        "temperature": 0.0,
                        "seed": 42,
                        "cache_prompt": True,
                        "id_slot": 0,
                    },
                    timeout=120.0,
                )

                # 3b Warm RAM restore + identical prompt_q
                ram_resp = _http_stream_completion(
                    "http://127.0.0.1:18112/completion",
                    {"prompt": prompt_q, "n_predict": 192, "temperature": 0.0, "seed": 42, "cache_prompt": True, "id_slot": 0},
                    timeout=300.0,
                )
                arms["kitted_ram_cartridge"] = _extract_completion_metrics(ram_resp)
                print(
                    f"  -> cold_ttft={arms['kitted_cold']['client_ttft_ms']} ms | "
                    f"RAM_ttft={arms['kitted_ram_cartridge']['client_ttft_ms']} ms (cached={arms['kitted_ram_cartridge']['tokens_cached']})",
                    flush=True,
                )
            finally:
                _stop_proc(proc_a, monitor)

            # 4. Fresh Server B (empty RAM) -> restore kaelen.bin from NVMe -> identical prompt_q
            print("[demo-bench] 4/4 Kitted-Out fresh server + NVMe .bin cartridge restore...", flush=True)
            cmd_b, env_b, _ = build_launch_spec(
                "companion",
                port=18113,
                slot_dir=slot_dir,
                no_webui=True,
                extra_args=["--log-file", str(_REPO_ROOT / "work" / "demo_kitted_b.log")],
            )
            proc_b: subprocess.Popen[str] | None = None
            try:
                proc_b = subprocess.Popen(cmd_b, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env_b)
                monitor.add_pid(proc_b.pid)
                _wait_server_ready("http://127.0.0.1:18113", proc_b)

                # Single continuous client monotonic clock spanning /slots/0?action=restore through streamed response.
                t_res = time.perf_counter()
                res_resp = _http_json(
                    "http://127.0.0.1:18113/slots/0?action=restore",
                    {"filename": "kaelen.bin"},
                    timeout=300.0,
                )
                client_restore_ms = (time.perf_counter() - t_res) * 1000.0
                server_restore_ms = (res_resp.get("timings") or {}).get("restore_ms")
                disk_resp = _http_stream_completion(
                    "http://127.0.0.1:18113/completion",
                    {"prompt": prompt_q, "n_predict": 192, "temperature": 0.0, "seed": 42, "cache_prompt": True, "id_slot": 0},
                    extra_wait_ms=client_restore_ms,
                    timeout=300.0,
                )
                nvme_metrics = _extract_completion_metrics(disk_resp, extra_wait_ms=client_restore_ms)
                nvme_metrics["client_restore_ms"] = round(client_restore_ms, 2)
                nvme_metrics["server_restore_ms"] = round(float(server_restore_ms), 2) if server_restore_ms is not None else None
                arms["kitted_nvme_cartridge"] = nvme_metrics
                print(
                    f"  -> NVMe client_ttft={arms['kitted_nvme_cartridge']['client_ttft_ms']} ms, "
                    f"client_total={arms['kitted_nvme_cartridge']['client_total_ms']} ms",
                    flush=True,
                )
            finally:
                _stop_proc(proc_b, monitor)
        finally:
            shutil.rmtree(slot_dir, ignore_errors=True)

    payload = {
        "meta": {
            "kind": "vanilla_vs_kitted_character_demo_v2",
            "matched_prompt_across_all_arms": True,
            "streaming_client_ttft": True,
            "os_page_cache_note": "Fresh Server B clears server RAM cache; OS file cache may still hold recently written .bin pages",
            "gpu": hw.get("gpu", "AMD Radeon RX 7900 XTX"),
            "driver": hw.get("driver"),
            "approx_prompt_tokens": approx_tokens,
            "n_predict": 192,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "provenance": {
            "vanilla_vulkan": collect_provenance(
                exe_path=vanilla_vulkan,
                model_path=vanilla_model,
                env=rocm_sdk_env,
            ),
            "vanilla_rocm": collect_provenance(
                exe_path=vanilla_rocm,
                model_path=vanilla_model,
                env=rocm_sdk_env,
            ),
            "kitted_companion": collect_provenance(
                exe_path=Path(kitted_info["server_exe"]),
                model_path=Path(kitted_info["model_path"]),
                draft_path=Path(kitted_info["draft_path"]) if kitted_info.get("draft_path") else None,
                command=cmd_a,
                env=env_a,
            ) if kitted_info else None,
        },
        "arms": arms,
        "tier3_resources": monitor.summary(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[demo-bench] Wrote {out_path}", flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Vanilla vs Kitted-Out Inkling on a ~9.5k character .md prompt.")
    ap.add_argument("--tokens", type=int, default=9500)
    ap.add_argument("--adapter-luid", default=None)
    ap.add_argument("--out", type=Path, default=Path("results/demo_vanilla_vs_kitted_character_win.json"))
    args = ap.parse_args()
    run_demo_bench(out_path=args.out, approx_tokens=args.tokens, adapter_luid=args.adapter_luid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
