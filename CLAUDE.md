# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## First Stop

Read **[`AGENTS.md`](AGENTS.md)**, **[`docs/getting-started.md`](docs/getting-started.md)**, and **[`docs/lessons-learned.md`](docs/lessons-learned.md)** before running builds, downloading GGUFs, or benchmarking. `docs/getting-started.md` is the step-by-step agent bootstrap guide (host probe, installs, model matrix, verification gates, and next research opportunities), and `docs/lessons-learned.md` logs every concrete platform/WDDM/HIP incident (`LL-01`..`LL-17`) with root causes and verified fixes.

## Make the First Result Useful

Follow the user's interest and the **[first-experiment guide](docs/getting-started.md#first-experiment)**. Start a new setup with a short saved-prefix cartridge: bake a character brief or project note, clear the slot, restore, and ask a factual question. Then introduce the relevant frontier: **Lego global-KV composition**, **managed Tier-2 reload**, **~240k-token recall**, or **workload-specific tuning**. The guide links each runner and recorded artifact, with exact commands and prerequisites.

Keep the frontier scope visible: a two-document recall example, a 16-token managed reload check, and three long-input passkeys are useful demonstrations. They do not qualify a new general-purpose preset. The runners execute full experiments, use fixed Windows fixture paths, and overwrite their historical JSON unless given fresh `--out` paths. Follow `AGENTS.md` for measurement boundaries, nonsecret provenance, and cartridge compatibility; use one GPU workload at a time.

## Quick Commands

```powershell
# 0. Inspect presets, then preview a small first-cartridge setup
python scripts/serve_inkling.py --list
python scripts/serve_inkling.py companion --ctx 16384 --cache-ram 1024 --dry-run
python scripts/cartridge.py --help
# Launch + bake/restore recipe: docs/getting-started.md#first-experiment
# Full playbook: docs/cartridges-and-presets.md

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
- **Windows ROCm DLLs & builds:** Prepend `work/rocm-sdk/bin` to `PATH` before invoking any HIP binary, and run incremental builds from `vcvars64.bat` ([`LL-10`](docs/lessons-learned.md#ll-10-windows-rocm-sdk-path-vcvars64-mtexe-and-msvc-cmath-guard)).
- **Windows WDDM traps:** Always run `llama-bench` depths `>= 65,536` in isolated subprocesses ([`LL-02`](docs/lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench), handled by `bench/run_baseline.py`), drop `-ub 1024 -> -ub 512` past `200k` ([`LL-01`](docs/lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)), and watch `delta_shared_gpu_mem_mib` in `tier3_resources` — a `~1.5–2.3 GiB` jump means GDDR6 spilled into PCIe shared RAM (`2 tok/s` cliff).
- **GGUF block-size rule:** For `gguf_stream_requant_multi`, `blk.*.ffn_down_exps.weight` has `ne0 = 1152` (32-aligned, NOT 256-aligned) — use `iq4_nl`/`q4_0`, whereas `ffn_gate_up_exps` and `token_embd`/`output` (`ne0 = 2304`) accept `q4_K`/`q6_K` ([`LL-11`](docs/lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned)).
- **Single GPU rule:** Never run two GPU benchmarks concurrently on a 24 GB card; wait for each process cleanly and verify zero lingering `llama-*` processes.
