# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## First Stop

Read **[`AGENTS.md`](AGENTS.md)** and **[`docs/getting-started.md`](docs/getting-started.md)** before running builds, downloading GGUFs, or benchmarking. `docs/getting-started.md` is the step-by-step agent bootstrap guide (host probe, installs, model matrix, known Windows/ROCm traps, verification gates, and next research opportunities).

## Quick Commands

```powershell
# 1. Verify harness unit tests & Markdown tables (no GPU needed)
python -m unittest discover -s tests -v
python bench/render_results.py

# 2. Build AMD HIP binaries (Windows ROCm + Clang + Ninja, gfx1100)
scripts\build-llama-hip-win.cmd

# 3. Always prepend ROCm SDK DLLs before running HIP binaries or benchmarks
$env:PATH = "$PWD\work\rocm-sdk\bin;" + $env:PATH

# 4. Run 4-tier benchmark harness on Makdok / Hive HIP
python bench/run_baseline.py --help
```

## Critical Guardrails

- **Never commit** `models/`, `tools/bin/`, `work/`, `*.gguf`, `*.safetensors`, or cartridge scratch files.
- **License hygiene:** Do not copy GPL-3.0 code (`erisinky`, `inkling-ikv`, `inkspren`) into tracked files; invoke external engines only as black-box CLI processes for comparisons.
- **Windows WDDM traps:** Always run `llama-bench` depths `>= 65,536` in isolated subprocesses (`bench/run_baseline.py` already does this) and watch `delta_shared_gpu_mem_mib` in `tier3_resources` — a `~1.5–1.8 GiB` jump means GDDR6 spilled into PCIe shared RAM (`2 tok/s` cliff).
- **GGUF block-size rule:** For `gguf_stream_requant_multi`, `blk.*.ffn_down_exps.weight` has `ne0 = 1152` (32-aligned, NOT 256-aligned) — use `iq4_nl`/`q4_0`, whereas `ffn_gate_up_exps` and `token_embd`/`output` (`ne0 = 2304`) accept `q4_K`/`q6_K`.
- **Single GPU rule:** Never run two GPU benchmarks concurrently on a 24 GB card; wait for each process cleanly and verify zero lingering `llama-*` processes.
