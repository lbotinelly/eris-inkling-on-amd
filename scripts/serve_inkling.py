"""One-command launcher for verified Inkling-2-Mini presets on AMD ROCm/HIP."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PresetSpec:
    """Declarative specification for a verified Inkling-2-Mini server configuration."""

    name: str
    headline: str
    bin_candidates: tuple[str, ...]
    model_candidates: tuple[str, ...]
    draft_candidates: tuple[str, ...]
    ctx_size: int
    n_parallel: int
    n_batch: int
    n_ubatch: int
    kv_type_k: str
    kv_type_v: str
    cache_ram_mib: int
    cpu_token_embd: bool
    spec_type: str | None
    spec_draft_n_max: int
    enable_graphs: bool
    env: dict[str, str]


PRESETS: dict[str, PresetSpec] = {
    "companion": PresetSpec(
        name="companion",
        headline="All-around companion/coding: DSpark 169.2 tok/s (61-tok prompt), 104.9->81.8 tok/s populated, 135k ctx",
        bin_candidates=(
            "work/llama-makdok/build-hip/bin/llama-server.exe",
            "work/llama-makdok/build-hip/bin/llama-server",
            "tools/bin/llama-server.exe",
            "tools/bin/llama-server",
        ),
        model_candidates=(
            "models/Inkling-2-Mini-h6-lbf16-requant.gguf",
            "models/Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf",
        ),
        draft_candidates=("models/dspark-Inkling-2-Mini-Q8_0_Old.gguf",),
        ctx_size=135168,
        n_parallel=1,
        n_batch=2048,
        n_ubatch=512,
        kv_type_k="q8_0",
        kv_type_v="q4_0",
        cache_ram_mib=16384,
        cpu_token_embd=False,
        spec_type="draft-dspark",
        spec_draft_n_max=5,
        enable_graphs=False,
        env={
            "INKLING2_FAR_Q8_HEADS": "2",
            "INKLING2_CACHE_TAIL": "2048",
        },
    ),
    "swarm": PresetSpec(
        name="swarm",
        headline="Multi-agent / swarm emulation: 8 parallel slots, ~362-376 tok/s aggregate, 131k ctx pool",
        bin_candidates=(
            "work/llama-makdok/build-hip/bin/llama-server.exe",
            "work/llama-makdok/build-hip/bin/llama-server",
            "tools/bin/llama-server.exe",
            "tools/bin/llama-server",
        ),
        model_candidates=(
            "models/Inkling-2-Mini-h6-lbf16-requant.gguf",
            "models/Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf",
        ),
        draft_candidates=(),
        ctx_size=131072,
        n_parallel=8,
        n_batch=2048,
        n_ubatch=512,
        kv_type_k="q8_0",
        kv_type_v="q4_0",
        cache_ram_mib=16384,
        cpu_token_embd=True,
        spec_type=None,
        spec_draft_n_max=0,
        enable_graphs=True,
        env={
            "INKLING2_FAR_Q8_HEADS": "2",
            "INKLING2_CACHE_TAIL": "2048",
        },
    ),
    "longctx": PresetSpec(
        name="longctx",
        headline="Max 256k all-GPU zero-spill on 24 GB WDDM (LL-01 -ub 512 + CPU token_embd)",
        bin_candidates=(
            "work/llama-makdok/build-hip/bin/llama-server.exe",
            "work/llama-makdok/build-hip/bin/llama-server",
            "tools/bin/llama-server.exe",
            "tools/bin/llama-server",
        ),
        model_candidates=("models/Inkling-2-Mini-h6-lbf16-requant.gguf",),
        draft_candidates=(),
        ctx_size=263168,
        n_parallel=1,
        n_batch=2048,
        n_ubatch=512,
        kv_type_k="q8_0",
        kv_type_v="q4_0",
        cache_ram_mib=16384,
        cpu_token_embd=True,
        spec_type=None,
        spec_draft_n_max=0,
        enable_graphs=False,
        env={
            "INKLING2_FAR_Q8_HEADS": "2",
            "INKLING2_CACHE_TAIL": "2048",
        },
    ),
    "companion-turbo": PresetSpec(
        name="companion-turbo",
        headline="Fast 65k DSpark window (related historical Rung 2c hit 173.97 tok/s on UD-Q4_K_M + draft-n-max 3)",
        bin_candidates=(
            "work/llama-makdok/build-hip/bin/llama-server.exe",
            "work/llama-makdok/build-hip/bin/llama-server",
            "tools/bin/llama-server.exe",
            "tools/bin/llama-server",
        ),
        model_candidates=(
            "models/Inkling-2-Mini-h6-lbf16-requant.gguf",
            "models/Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf",
        ),
        draft_candidates=("models/dspark-Inkling-2-Mini-Q8_0_Old.gguf",),
        ctx_size=65536,
        n_parallel=1,
        n_batch=2048,
        n_ubatch=512,
        kv_type_k="q8_0",
        kv_type_v="q4_0",
        cache_ram_mib=16384,
        cpu_token_embd=False,
        spec_type="draft-dspark",
        spec_draft_n_max=5,
        enable_graphs=False,
        env={
            "INKLING2_FAR_Q8_HEADS": "2",
            "INKLING2_CACHE_TAIL": "2048",
        },
    ),
    "fast-f16": PresetSpec(
        name="fast-f16",
        headline="Peak raw non-speculative FP16-KV speed (~111 tok/s B=1, 4,435 tok/s prefill, 20k ctx)",
        bin_candidates=(
            "work/llama-makdok/build-hip/bin/llama-server.exe",
            "work/llama-makdok/build-hip/bin/llama-server",
            "tools/bin/llama-server.exe",
            "tools/bin/llama-server",
        ),
        model_candidates=(
            "models/Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf",
            "models/Inkling-2-Mini-h6-lbf16-requant.gguf",
        ),
        draft_candidates=(),
        ctx_size=20480,
        n_parallel=1,
        n_batch=2048,
        n_ubatch=1024,
        kv_type_k="f16",
        kv_type_v="f16",
        cache_ram_mib=8192,
        cpu_token_embd=False,
        spec_type=None,
        spec_draft_n_max=0,
        enable_graphs=False,
        env={
            "INKLING2_LAST_ROWS": "16",
            "INKLING2_CACHE_TAIL": "2048",
        },
    ),
    "fidelity-hive": PresetSpec(
        name="fidelity-hive",
        headline="Highest 4-bit KV fidelity (WHT-128 Rademacher + GQA-3, q4_0 KV, 135k ctx)",
        bin_candidates=(
            "work/llama-hive/build-hip/bin/llama-server.exe",
            "work/llama-hive/build-hip/bin/llama-server",
        ),
        model_candidates=(
            "models/Inkling-2-Mini-IQ4_NL-requant.gguf",
            "models/Inkling-2-Mini-IQ4_NL.gguf",
        ),
        draft_candidates=(),
        ctx_size=135168,
        n_parallel=1,
        n_batch=2048,
        n_ubatch=512,
        kv_type_k="q4_0",
        kv_type_v="q4_0",
        cache_ram_mib=16384,
        cpu_token_embd=False,
        spec_type=None,
        spec_draft_n_max=0,
        enable_graphs=True,
        env={
            "GGML_CUDA_INKLING_EXACT_ATTNRES": "1",
            "INKLING_KV_TYPE_SWA": "f16",
            "INKLING_LIVE_WHT_KV": "global",
            "INKLING_LIVE_WHT_RADEMACHER": "1",
            "INKLING_FATTN_VEC_GQA3": "1",
            "INKLING_FATTN_VEC_GQA3_MAX_B": "1",
        },
    ),
}


def resolve_candidate_path(
    explicit: Path | None,
    candidates: tuple[str, ...],
    repo_root: Path = _REPO_ROOT,
) -> Path | None:
    """Resolve an explicit path or the first existing candidate under repo_root."""
    if explicit is not None:
        return explicit if explicit.is_absolute() else (repo_root / explicit)
    for rel in candidates:
        cand = repo_root / rel
        if cand.exists():
            return cand
    if candidates:
        return repo_root / candidates[0]
    return None


def build_launch_spec(
    preset_name: str,
    *,
    repo_root: Path = _REPO_ROOT,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int | None = None,
    slots: int | None = None,
    slot_dir: Path | None = None,
    cache_ram_mib: int | None = None,
    model: Path | None = None,
    draft_model: Path | None = None,
    bin_dir: Path | None = None,
    rocm_bin: Path | None = None,
    no_webui: bool = False,
    extra_args: list[str] | None = None,
    base_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Build the llama-server command line, environment, and resolved metadata for a preset."""
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}. Valid presets: {', '.join(PRESETS)}")

    spec = PRESETS[preset_name]
    if bin_dir is not None:
        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        server_exe = (bin_dir if bin_dir.is_absolute() else (repo_root / bin_dir)) / exe_name
    else:
        server_exe = resolve_candidate_path(None, spec.bin_candidates, repo_root=repo_root)
        assert server_exe is not None

    model_path = resolve_candidate_path(model, spec.model_candidates, repo_root=repo_root)
    assert model_path is not None
    draft_path = resolve_candidate_path(draft_model, spec.draft_candidates, repo_root=repo_root)

    resolved_slot_dir = slot_dir if slot_dir is not None else Path("work/cartridges")
    if not resolved_slot_dir.is_absolute():
        resolved_slot_dir = repo_root / resolved_slot_dir

    eff_ctx = ctx_size if ctx_size is not None else spec.ctx_size
    eff_slots = slots if slots is not None else spec.n_parallel
    eff_cram = cache_ram_mib if cache_ram_mib is not None else spec.cache_ram_mib

    cmd: list[str] = [
        str(server_exe),
        "-m",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        str(eff_ctx),
        "-np",
        str(eff_slots),
        "-b",
        str(spec.n_batch),
        "-ub",
        str(spec.n_ubatch),
        "-fa",
        "on",
        "-ctk",
        spec.kv_type_k,
        "-ctv",
        spec.kv_type_v,
        "--cache-ram",
        str(eff_cram),
        "--slot-save-path",
        str(resolved_slot_dir),
        "-a",
        "inkling-2-mini",
    ]
    if spec.cpu_token_embd:
        cmd.extend(["-ot", "token_embd.weight=CPU"])
    if spec.spec_type and draft_path is not None:
        cmd.extend(
            [
                "--spec-type",
                spec.spec_type,
                "--spec-draft-model",
                str(draft_path),
                "--spec-draft-ngl",
                "99",
                "--spec-draft-n-max",
                str(spec.spec_draft_n_max),
                "-ctkd",
                spec.kv_type_k,
                "-ctvd",
                spec.kv_type_v,
                "--backend-sampling",
            ]
        )
    if no_webui:
        cmd.append("--no-webui")
    if extra_args:
        cmd.extend(extra_args)

    env = dict(base_env if base_env is not None else os.environ)
    env.update(spec.env)
    # ggml-cuda/graph.cuh disables graphs whenever GGML_CUDA_DISABLE_GRAPHS exists (even if "0").
    if spec.enable_graphs:
        env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    else:
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

    rocm_sdk_bin = rocm_bin if rocm_bin is not None else (repo_root / "work" / "rocm-sdk" / "bin")
    if not rocm_sdk_bin.is_absolute():
        rocm_sdk_bin = repo_root / rocm_sdk_bin
    if rocm_sdk_bin.exists():
        cur_path = env.get("PATH", "")
        env["PATH"] = f"{rocm_sdk_bin}{os.pathsep}{cur_path}" if cur_path else str(rocm_sdk_bin)

    verified_model = (repo_root / spec.model_candidates[0]) if spec.model_candidates else model_path
    is_fallback_model = (model is None) and bool(spec.model_candidates) and (model_path != verified_model)

    effective_preset_env = dict(spec.env)
    if not spec.enable_graphs:
        effective_preset_env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

    info = {
        "preset": spec.name,
        "headline": spec.headline,
        "server_exe": server_exe,
        "model_path": model_path,
        "verified_model": verified_model,
        "is_fallback_model": is_fallback_model,
        "draft_path": draft_path,
        "slot_dir": resolved_slot_dir,
        "rocm_sdk_bin": rocm_sdk_bin if rocm_sdk_bin.exists() else None,
        "ctx_size": eff_ctx,
        "n_parallel": eff_slots,
        "kv_type": f"{spec.kv_type_k}/{spec.kv_type_v}",
        "enable_graphs": spec.enable_graphs,
        "preset_env": effective_preset_env,
    }
    return cmd, env, info


def format_preset_table() -> str:
    """Format available presets as a human-readable summary table."""
    lines = [
        "Available Inkling-2-Mini presets:",
        "",
        f"  {'Preset':<17} {'Ctx':>7} {'Slots':>5} {'KV':<10} Description",
        f"  {'-' * 17} {'-' * 7} {'-' * 5} {'-' * 10} {'-' * 54}",
    ]
    for p in PRESETS.values():
        kv = f"{p.kv_type_k}/{p.kv_type_v}"
        lines.append(f"  {p.name:<17} {p.ctx_size:>7} {p.n_parallel:>5} {kv:<10} {p.headline}")
    lines.extend(
        [
            "",
            "Examples:",
            "  python scripts/serve_inkling.py companion",
            "  python scripts/serve_inkling.py swarm --slots 8 --port 8080",
            "  python scripts/serve_inkling.py longctx --no-webui",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Launch Inkling-2-Mini llama-server using verified RX 7900 XTX ROCm/HIP presets.",
    )
    ap.add_argument(
        "preset",
        nargs="?",
        default="companion",
        help="Preset name (default: companion). Run with --list to see all presets.",
    )
    ap.add_argument("--list", action="store_true", help="List available presets and exit.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    ap.add_argument("--ctx", type=int, default=None, help="Override --ctx-size.")
    ap.add_argument("--slots", type=int, default=None, help="Override --parallel slot count (-np).")
    ap.add_argument(
        "--slot-dir",
        type=Path,
        default=Path("work/cartridges"),
        help="Directory for saved KV cartridges (default: work/cartridges).",
    )
    ap.add_argument("--cache-ram", type=int, default=None, help="Override --cache-ram MiB.")
    ap.add_argument("--model", type=Path, default=None, help="Override main GGUF path.")
    ap.add_argument("--draft-model", type=Path, default=None, help="Override DSpark draft GGUF path.")
    ap.add_argument("--bin-dir", type=Path, default=None, help="Override llama-server directory.")
    ap.add_argument("--rocm-bin", type=Path, default=None, help="Override ROCm SDK bin/ directory.")
    ap.add_argument("--no-webui", action="store_true", help="Disable the built-in Llama Chat WebUI.")
    ap.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow falling back to an un-requantized model when the verified preset artifact is missing.",
    )
    ap.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra raw flag forwarded to llama-server (repeatable; use --extra-arg=-flag form).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print resolved env and command without launching.")
    args = ap.parse_args(argv)

    if args.list:
        print(format_preset_table())
        return 0

    if args.preset not in PRESETS:
        print(f"Error: unknown preset {args.preset!r}.\n", file=sys.stderr)
        print(format_preset_table(), file=sys.stderr)
        return 2

    cmd, env, info = build_launch_spec(
        args.preset,
        host=args.host,
        port=args.port,
        ctx_size=args.ctx,
        slots=args.slots,
        slot_dir=args.slot_dir,
        cache_ram_mib=args.cache_ram,
        model=args.model,
        draft_model=args.draft_model,
        bin_dir=args.bin_dir,
        rocm_bin=args.rocm_bin,
        no_webui=args.no_webui,
        extra_args=args.extra_arg,
    )

    missing: list[str] = []
    if not Path(info["server_exe"]).exists():
        missing.append(f"llama-server binary not found: {info['server_exe']}")
    if not Path(info["model_path"]).exists():
        missing.append(f"Model GGUF not found: {info['model_path']}")
    if info["draft_path"] is not None and not Path(info["draft_path"]).exists():
        missing.append(f"Draft GGUF not found: {info['draft_path']}")

    if missing and not args.dry_run:
        for msg in missing:
            print(f"Error: {msg}", file=sys.stderr)
        print("See docs/getting-started.md for build and model download steps.", file=sys.stderr)
        return 1

    if info["is_fallback_model"]:
        warn = (
            f"Verified model missing ({info['verified_model']}); "
            f"resolved fallback model {info['model_path']} has a different VRAM envelope."
        )
        if not args.dry_run and not args.allow_fallback:
            print(f"Error: {warn}", file=sys.stderr)
            print("Create the verified GGUF first or pass --allow-fallback (and consider lowering --ctx).", file=sys.stderr)
            return 1
        print(f"WARNING: {warn}", file=sys.stderr)

    print("=" * 72)
    print(f"Inkling-2-Mini Launcher  | preset: {info['preset']}")
    print(f"Summary                  | {info['headline']}")
    print(f"Model                    | {info['model_path']}" + (" (FALLBACK)" if info["is_fallback_model"] else ""))
    if info["draft_path"] is not None:
        print(f"Draft model              | {info['draft_path']}")
    print(f"Context / Slots / KV     | ctx={info['ctx_size']} | slots={info['n_parallel']} | kv={info['kv_type']}")
    print(f"OpenAI API endpoint      | http://{args.host}:{args.port}/v1  (model alias: inkling-2-mini)")
    if not args.no_webui:
        print(f"WebUI (Llama Chat)       | http://{args.host}:{args.port}/")
    print(f"Cartridge slot dir       | {info['slot_dir']}")
    print(f"hipGraph enabled         | {info['enable_graphs']} (GGML_CUDA_DISABLE_GRAPHS {'unset' if info['enable_graphs'] else '= 1'})")
    print(f"Preset env vars          | {info['preset_env']}")
    if info["rocm_sdk_bin"] is not None:
        print(f"ROCm SDK PATH prepended  | {info['rocm_sdk_bin']}")
    print("Command:")
    print("  " + subprocess.list2cmdline(cmd) if os.name == "nt" else "  " + " ".join(cmd))
    print("=" * 72, flush=True)

    if args.dry_run:
        return 0

    Path(info["slot_dir"]).mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, env=env)

    def _forward_stop(_signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGINT, _forward_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _forward_stop)

    try:
        return proc.wait()
    except KeyboardInterrupt:
        _forward_stop(signal.SIGINT, None)
        try:
            return proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
