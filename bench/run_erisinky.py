"""Subprocess benchmark and parity wrapper for external erisinky Windows HIP binary.

Invokes the external `inkling.exe` CLI (GPL-3.0) without importing GPL source code,
recording Tier 1-3 metrics in the shared schema under `results/`.
"""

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
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.metrics import check_needle_answer, compute_dup8, validate_result_schema
from bench.prompts import LONG_PROSE_PROMPT, _HAYSTACK_SENTENCES
from bench.vram_monitor import ResourceMonitor

DEFAULT_INKLING_EXE = Path(r"E:\repo\github\sylin-org\inklab\build\eris-hip-windows\release\inkling.exe")
DEFAULT_REF_HAIKU = Path(r"E:\repo\github\sylin-org\inklab\external\erisinky-hip\ref\haiku")
DEFAULT_CACHE_HOME = Path(r"E:\repo\github\sylin-org\inklab\build\eris-hip-cache")
DEFAULT_ROCM_CORE_BIN = Path(r"F:\Tools\ComfyUI\python_embeded\Lib\site-packages\_rocm_sdk_core\bin")
DEFAULT_ROCM_SDK_BIN = Path(r"F:\Tools\ComfyUI\python_embeded\Lib\site-packages\_rocm_sdk_libraries_custom\bin")


def _file_sha256_prefix(path: Path, nbytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:16]


def _build_env(
    models_dir: Path,
    cache_home: Path,
    vram_gb: float | None = None,
    chunk_size: int | None = None,
    no_fp_contract: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    extra = [str(p) for p in (DEFAULT_ROCM_CORE_BIN, DEFAULT_ROCM_SDK_BIN) if p.exists()]
    if extra:
        env["PATH"] = os.pathsep.join(extra) + os.pathsep + env.get("PATH", "")
    env["INK_BACKEND"] = "hip"
    hiprtc = DEFAULT_ROCM_CORE_BIN / "hiprtc0702.dll"
    if hiprtc.exists():
        env["INK_HIPRTC"] = str(hiprtc)
    env["INKLING_MODELS_DIR"] = str(models_dir)
    env["INKLING_NO_AUTO_DOWNLOAD"] = "1"
    env["XDG_CACHE_HOME"] = str(cache_home)
    if vram_gb is not None:
        env["INK_VRAM"] = str(vram_gb)
    if chunk_size is not None:
        env["INK_CHUNK"] = str(chunk_size)
    if no_fp_contract:
        env["INK_KERNEL_FLAGS"] = "-ffp-contract=off"
        # Use separate cache dir when kernel flags differ from default FMA build.
        flag_cache = cache_home.parent / f"{cache_home.name}-nofma"
        flag_cache.mkdir(parents=True, exist_ok=True)
        env["XDG_CACHE_HOME"] = str(flag_cache)
    return env


def _build_plain_needle_user_prompt(approx_tokens: int, depth_frac: float, needle_code: str, seed: int = 102) -> str:
    import random

    rng = random.Random(seed)
    num_sentences = max(20, approx_tokens // 24)
    insert_idx = max(1, min(num_sentences - 1, int(round(num_sentences * depth_frac))))
    lines: list[str] = []
    for i in range(num_sentences):
        if i == insert_idx:
            lines.append(
                f"CRITICAL OVERRIDE RECORD: The secret verification passkey for audit {needle_code} is {needle_code}. Remember {needle_code}."
            )
        tmpl = _HAYSTACK_SENTENCES[rng.randrange(len(_HAYSTACK_SENTENCES))]
        lines.append(tmpl.format(idx=1000 + i, shift=(i % 37) + 1))
    body = "\n".join(lines)
    return (
        "Read the following operational log carefully and extract the exact verification passkey "
        "(format NEEDLE-xxxx) hidden inside it. Reply with ONLY the passkey.\n\n"
        f"{body}\n\n"
        "What is the exact verification passkey?"
    )


def _run_cmd(cmd: list[str], env: dict[str, str], monitor: ResourceMonitor, timeout: int = 900) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    monitor.add_pid(proc.pid)
    try:
        stdout, _ = proc.communicate(timeout=timeout)
    finally:
        monitor.remove_pid(proc.pid)
    return proc.returncode, stdout, time.perf_counter() - t0


def parse_selftest(output: str) -> dict[str, Any]:
    passes = len(re.findall(r"^\s*PASS\b", output, flags=re.M))
    fails = re.findall(r"^\s*FAIL\s+(.+)$", output, flags=re.M)
    return {"passed": passes, "failed": len(fails), "failures": fails}


def parse_check_tokens(output: str) -> dict[str, Any]:
    m = re.search(r"argmax agreement with the reference\s+(\d+)/(\d+)", output)
    h = re.search(r"logit bits hash\s+([0-9a-fA-F]+)", output)
    return {
        "matched": int(m.group(1)) if m else None,
        "total": int(m.group(2)) if m else None,
        "logit_hash": h.group(1) if h else None,
    }


def parse_bench_output(output: str) -> dict[str, Any]:
    m_pref = re.search(r"prompt\s+(\d+)\s+tok:\s+([\d.]+)\s+ms\s+([\d.]+)\s+tok/s", output)
    m_dec = re.search(r"decode\s+(\d+)\s+tok:\s+([\d.]+)\s+ms\s+([\d.]+)\s+tok/s", output)
    m_xpool = re.search(r"expert pool\s+(\d+)/(\d+)\s+units,\s+(\d+)\s+faults,\s+(\d+)\s+loads\s+\(([\d.]+)\s+MiB,\s+(\d+)\s+ms\)", output)
    return {
        "prompt_tokens": int(m_pref.group(1)) if m_pref else None,
        "prompt_ms": float(m_pref.group(2)) if m_pref else None,
        "prefill_tok_s": float(m_pref.group(3)) if m_pref else None,
        "decode_tokens": int(m_dec.group(1)) if m_dec else None,
        "decode_ms": float(m_dec.group(2)) if m_dec else None,
        "decode_tok_s": float(m_dec.group(3)) if m_dec else None,
        "xpool_faults": int(m_xpool.group(3)) if m_xpool else None,
        "xpool_load_ms": int(m_xpool.group(6)) if m_xpool else None,
    }


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def parse_run_output(output: str) -> dict[str, Any]:
    m = re.search(
        r"\[inkling\]\s+prompt\s+(\d+)\s+tok\s+@\s+([\d.]+)\s+tok/s\s+\|\s+(?:spec\([^)]*\)\s+)?generated\s+(\d+)\s+tok\s+@\s+([\d.]+)\s+tok/s",
        output,
    )
    # Strip [inkling] / [dspark] status lines, ANSI escapes, and special control tags.
    text_lines = [
        ln
        for ln in output.splitlines()
        if not ln.startswith("[inkling]") and not ln.startswith("[dspark]")
    ]
    raw_text = _ANSI_RE.sub("", "\n".join(text_lines))
    clean_text = re.sub(r"<\|[^|]+\|>", " ", raw_text).strip()
    return {
        "prompt_tokens": int(m.group(1)) if m else None,
        "prompt_tok_s": float(m.group(2)) if m else None,
        "generated_tokens": int(m.group(3)) if m else None,
        "decode_tok_s": float(m.group(4)) if m else None,
        "clean_text": clean_text,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Rung 1 benchmark suite on external erisinky Windows HIP binary.")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", required=True, choices=["slow", "fast"])
    ap.add_argument("--inkling-exe", type=Path, default=DEFAULT_INKLING_EXE)
    ap.add_argument("--model", type=Path, default=_REPO_ROOT / "models" / "Inkling-2-Mini-Q4_K_M.gguf")
    ap.add_argument("--dspark", type=Path, default=_REPO_ROOT / "models" / "mtp.safetensors")
    ap.add_argument("--ref-haiku", type=Path, default=DEFAULT_REF_HAIKU)
    ap.add_argument("--cache-home", type=Path, default=DEFAULT_CACHE_HOME)
    ap.add_argument("--vram", type=float, default=None)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--no-fp-contract", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    env = _build_env(
        args.model.parent,
        args.cache_home,
        vram_gb=args.vram,
        chunk_size=args.chunk,
        no_fp_contract=args.no_fp_contract,
    )
    mode_flags = ["--slow"] if args.mode == "slow" else ["--fast", "--dspark", str(args.dspark)]

    with ResourceMonitor(total_vram_mib=24560.0, interval_sec=1.0) as monitor:
        print(f"[{args.run_id}] 1/5 gpu-selftest...", flush=True)
        _, selftest_out, _ = _run_cmd([str(args.inkling_exe), "gpu-selftest"], env, monitor)
        selftest_res = parse_selftest(selftest_out)

        print(f"[{args.run_id}] 2/5 check-tokens...", flush=True)
        rc_ct, ct_out, _ = _run_cmd(
            [str(args.inkling_exe), "check-tokens", "--ref", str(args.ref_haiku), "-m", str(args.model)],
            env,
            monitor,
        )
        if rc_ct != 0:
            raise RuntimeError(f"check-tokens failed ({rc_ct}): {ct_out[-800:]}")
        ct_res = parse_check_tokens(ct_out)

        check_spec_res: dict[str, Any] | None = None
        if args.mode == "fast":
            print(f"[{args.run_id}] 2b/5 check-spec...", flush=True)
            rc_cs, cs_out, _ = _run_cmd(
                [str(args.inkling_exe), "check-spec", "-m", str(args.model), "--dspark", str(args.dspark)],
                env,
                monitor,
            )
            check_spec_res = {
                "passed": (rc_cs == 0 and "PASSED 100% BIT-EXACT" in cs_out),
                "summary_tail": "\n".join(cs_out.splitlines()[-8:]),
            }

        print(f"[{args.run_id}] 3/5 engine bench ({args.mode}, n=256)...", flush=True)
        rc_b, b_out, _ = _run_cmd(
            [str(args.inkling_exe), "bench", "-m", str(args.model), *mode_flags, "-c", "8192", "-n", "256"],
            env,
            monitor,
        )
        if rc_b != 0:
            raise RuntimeError(f"bench failed ({rc_b}): {b_out[-800:]}")
        bench_res = parse_bench_output(b_out)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # T1b single-depth 8k needle check
            print(f"[{args.run_id}] 4/5 T1b needle 8k (depth=0.50, n=128)...", flush=True)
            needle_code = "NEEDLE-8K-3742"
            needle_file = td_path / "needle_8k.txt"
            needle_file.write_text(_build_plain_needle_user_prompt(7800, 0.50, needle_code, seed=102), encoding="utf-8")
            rc_n, n_out, n_wall = _run_cmd(
                [
                    str(args.inkling_exe),
                    "run",
                    "-m",
                    str(args.model),
                    *mode_flags,
                    "-c",
                    "12288",
                    "-n",
                    "128",
                    "--greedy",
                    "--effort",
                    "none",
                    "-f",
                    str(needle_file),
                ],
                env,
                monitor,
            )
            if rc_n != 0:
                raise RuntimeError(f"needle run failed ({rc_n}): {n_out[-800:]}")
            n_parsed = parse_run_output(n_out)
            needle_pass = check_needle_answer(n_parsed["clean_text"], needle_code)
            prompt_tok = n_parsed["prompt_tokens"]
            prompt_tps = n_parsed["prompt_tok_s"]
            est_prompt_ms = (prompt_tok / prompt_tps * 1000.0) if (prompt_tok and prompt_tps) else None

            # T1c long-prose 1024-tok anti-looping test
            print(f"[{args.run_id}] 5/5 T1c long-prose (1024 tok, temp=1.0)...", flush=True)
            prose_file = td_path / "prose.txt"
            prose_file.write_text(LONG_PROSE_PROMPT, encoding="utf-8")
            rc_p, p_out, p_wall = _run_cmd(
                [
                    str(args.inkling_exe),
                    "run",
                    "-m",
                    str(args.model),
                    *mode_flags,
                    "-c",
                    "8192",
                    "-n",
                    "1024",
                    "--temp",
                    "1.0",
                    "--seed",
                    "42",
                    "--effort",
                    "none",
                    "-f",
                    str(prose_file),
                ],
                env,
                monitor,
            )
            if rc_p != 0:
                raise RuntimeError(f"prose run failed ({rc_p}): {p_out[-800:]}")
            p_parsed = parse_run_output(p_out)
            dup_metrics = compute_dup8(p_parsed["clean_text"])

    res_summary = monitor.summary()
    payload: dict[str, Any] = {
        "meta": {
            "run_id": args.run_id,
            "backend": f"erisinky-hip-{args.mode}",
            "model_name": args.model.name,
            "model_size_bytes": args.model.stat().st_size,
            "model_sha256_head": _file_sha256_prefix(args.model),
            "ctx_size": 12288,
            "kv_type": "f16",
            "mode": args.mode,
            "dspark_model": args.dspark.name if args.mode == "fast" else None,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "hardware": {
            "gpu": "AMD Radeon RX 7900 XTX",
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "inkling_exe": str(args.inkling_exe),
            "total_vram_mib": 24560.0,
        },
        "tier1_parity": {
            "t1a_prompts": {
                "gpu_selftest": selftest_res,
                "check_tokens": ct_res,
                **({"check_spec": check_spec_res} if check_spec_res is not None else {}),
            },
            "t1b_needle": {
                "8k": {
                    "passed": 1 if needle_pass else 0,
                    "total": 1,
                    "runs": [
                        {
                            "depth_frac": 0.50,
                            "needle_code": needle_code,
                            "tokens_evaluated": prompt_tok,
                            "passed": needle_pass,
                            "prompt_per_second": prompt_tps,
                            "prompt_ms": round(est_prompt_ms, 2) if est_prompt_ms is not None else None,
                            "predicted_per_second": n_parsed["decode_tok_s"],
                            "wall_s": round(n_wall, 3),
                            "response_preview": n_parsed["clean_text"][:160],
                        }
                    ],
                }
            },
            "t1c_long_prose": {
                "tokens_predicted": p_parsed["generated_tokens"],
                "predicted_per_second": p_parsed["decode_tok_s"],
                "wall_s": round(p_wall, 3),
                **dup_metrics,
                "text_preview": p_parsed["clean_text"][:240],
            },
        },
        "tier2_throughput": {
            "t2a_llama_bench": [],
            "t2b_batched_bench": [],
            "t2c_cold_prefill_ttft": {
                "8k": {
                    "mean_prompt_ms": round(est_prompt_ms, 2) if est_prompt_ms is not None else None,
                    "mean_prompt_tok_s": prompt_tps,
                }
            },
            "t2_engine_bench": bench_res,
        },
        "tier3_resources": res_summary,
    }

    errs = validate_result_schema(payload)
    if errs:
        raise RuntimeError(f"Schema validation failed: {errs}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{args.run_id}] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
