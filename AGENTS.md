# Agent Instructions — `inkling-SoG-ROCm`

Welcome! If you are an AI coding agent bootstrapping or extending this repository for **Inkling-2-Mini** on AMD GPUs, read **[`docs/getting-started.md`](docs/getting-started.md)** first — it is the full host probe, toolchain/model checklist, build guide, and pitfall manual written by the previous agent so you don't rediscover traps the hard way.

## Help the User Find a First Experiment

Use the user's interest to choose one small, useful result. For a new setup, default to **baking a short character brief or project note, clearing the slot, and asking a question after restoration**. This makes saved-prefix memory tangible before attempting a large benchmark. Probe the host, use the compatible build/model pair, and follow the copyable commands in **[Choose a first experiment](docs/getting-started.md#first-experiment)**.

Teach one advanced idea at a time through something the user can try and observe. Connect the result to their own character, project, or notes, and let their curiosity guide the next experiment. Keep the tone warm and clear: verification should support the fun of tinkering, with practical constraints beside the step they affect.

Once that works, offer the next experiment that fits their curiosity:

| Interest | Route and scope |
|---|---|
| Reusable companions or reference notes | Established `companion` + `cartridge.py` saved-prefix workflow; begin with a small context and unique cartridge name. |
| Combining reference packs | **Lego global-KV composition:** independently prepare two documents, inject both into a fresh session, then ask about their facts. The frontier evidence covers one synthetic pair and one reversed order. |
| Memory larger than the warm RAM cache | **Managed Tier-2 reload:** the Lego runner also forces a state through file-backed eviction and checks a 16-token continuation. This is the managed `ram://` path; raw `.ikv` loading is a separate path. |
| Recall across a very long document | **About 240k actual input tokens:** three passkey positions in `longctx`, with roughly three minutes of cold prefill per probe on the recorded host. The full runner also tries DSpark arms that exceeded its resource threshold. |
| Finding a faster local workload | **Conditional Makdok tuning:** draft-window, FAR-head, and concurrent-request sweeps. Choose by the user's request latency, memory budget, and quality checks; the winning setting varies by workload. |

The frontier runners execute complete experiments with fixed model/build paths. Run one at a time, supply a fresh `--out` under `work/experiments/`, and keep published `results/*.json` intact. Explain the observed result and its scope before suggesting the next step.

---

## Core Repository Map

- **Benchmarks & Parity Harness (Apache-2.0/MIT):**
  - [`bench/run_baseline.py`](bench/run_baseline.py) — 4-tier verification suite (`T1a` 10-prompt greedy/step-0 KL parity, `T1b`/`T2c` multi-depth needle recall & cold TTFT, `T1c` 1,024-token `near_dup8` anti-looping, `T2a`/`T2b` `llama-bench` & `llama-batched-bench`, `T3` Windows GPU VRAM & Shared Memory sampler).
  - [`bench/run_cartridge_slot_bench.py`](bench/run_cartridge_slot_bench.py) — Makdok slot-cache cartridge TTFT benchmark (`RAM` + cold `NVMe` restore with `INKLING2_CACHE_TAIL`).
  - [`bench/run_hive_cartridges.py`](bench/run_hive_cartridges.py) — Native HIP `ikv_wht_cli` (`WHT-KV4` codec + 2-bit GPU page scan), `kv_arena_cli` staged DRAM/NVMe swaps, and separate synthetic Python `TwoTierWhtPool` (`3.12M` synthetic token positions).
  - [`bench/run_rdna3_ablations.py`](bench/run_rdna3_ablations.py) & [`bench/eval_rwht128_weights.py`](bench/eval_rwht128_weights.py) — WDDM `hipGraph` / `INKLING2_LAST_ROWS` ablations and offline `RWHT128` weight-rotation quantization check.
  - **Frontier experiments:** [`run_frontier_lego_brains.py`](bench/run_frontier_lego_brains.py) ([composition + managed Tier-2 data](results/frontier_lego_brains_win.json)); [`run_frontier_256k_needle.py`](bench/run_frontier_256k_needle.py) ([~240k recall data](results/frontier_256k_needle_win.json)); [`run_frontier_makdok_levers.py`](bench/run_frontier_makdok_levers.py) ([conditional tuning data](results/frontier_makdok_levers_win.json)). Setup and run boundaries are in the [experiment guide](docs/getting-started.md#first-experiment).
  - [`bench/plot_charts.py`](bench/plot_charts.py) & [`bench/render_results.py`](bench/render_results.py) — Rebuilds `docs/charts/*.png` and [`docs/results.md`](docs/results.md) directly from `results/*.json`.
  - [`tests/test_metrics.py`](tests/test_metrics.py) — Unit tests for KL divergence, needle parsing, and anti-looping detectors.
- **One-Command Launcher & Cartridge CLI:**
  - [`scripts/serve_inkling.py`](scripts/serve_inkling.py) & [`scripts/inkling.cmd`](scripts/inkling.cmd) — Launches the documented `companion`, `swarm`, `longctx`, `companion-turbo`, `fast-f16`, and `fidelity-hive` presets.
  - [`scripts/cartridge.py`](scripts/cartridge.py) & [`docs/cartridges-and-presets.md`](docs/cartridges-and-presets.md) — Save/load/query Zero-RoPE slot cartridges and run `kv_arena_cli` DRAM/NVMe swap demos.
- **AMD HIP Porting Stack & Build Scripts:**
  - [`patches/README.md`](patches/README.md) — Exact base commits, HIP fixes, and build instructions.
  - [`patches/construct-llama-hive-hip-gfx1100.patch`](patches/construct-llama-hive-hip-gfx1100.patch) & [`patches/ikv-wht-hip-gfx1100.patch`](patches/ikv-wht-hip-gfx1100.patch) — Reproducible AMD HIP (`gfx1100`) ports of `godspede/construct-llama-hive` (`0001–0005`, `kv_arena`, `gguf_stream_requant_multi`, `ikv_wht`).
  - [`scripts/build-llama-hip-win.cmd`](scripts/build-llama-hip-win.cmd) — Windows ROCm + Clang + Ninja build helper.
- **Specs, Results & Community Research:**
  - [`docs/getting-started.md`](docs/getting-started.md) — **Read this first** before installing, building, or running benchmarks (includes the **Addendum for Other AMD GPU Architectures & VRAM Tiers**).
  - [`docs/lessons-learned.md`](docs/lessons-learned.md) — **Canonical incident & root-cause log (`LL-01`..`LL-17`)** documenting every WDDM spill trap, HIP porting fix, GGUF constraint, and rejected optimization.
  - [`docs/story.md`](docs/story.md), [`docs/benchmark-spec.md`](docs/benchmark-spec.md), [`docs/results.md`](docs/results.md), [`docs/research/bsky-crawl.md`](docs/research/bsky-crawl.md), [`docs/research/sources-and-practices.md`](docs/research/sources-and-practices.md), [`docs/research/community-sweep.md`](docs/research/community-sweep.md).

---

## Non-Negotiable Agent Rules

1. **Probe the host before assuming paths, VRAM, or ISA:** Desktop Windows holds `~3.8–5.1 GiB` of your 24 GB VRAM (`gfx1100`), leaving `~19–20.5 GiB` usable ([`LL-01`](docs/lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)). Check `Get-CimInstance` / `rocm-smi` and free disk (`>= 60 GiB` recommended) before downloading GGUFs.
2. **Prepend unified ROCm SDK DLLs on Windows:** Whenever invoking any HIP binary (`llama-bench.exe`, `llama-server.exe`, `gguf_stream_requant_multi.exe`, `ikv_wht_cli.exe`, `kv_arena_cli.exe`), prepend your ROCm SDK `bin/` directory (locally `work/rocm-sdk/bin`) to `PATH` ([`LL-10`](docs/lessons-learned.md#ll-10-windows-rocm-sdk-path-vcvars64-mtexe-and-msvc-cmath-guard)).
3. **Never commit binaries, weights, or scratch directories:** `models/`, `tools/bin/`, `work/`, `*.gguf`, `*.safetensors`, and `.ikv`/pool scratch files are gitignored. Never copy `work/ikv-pool` into tracked folders, and always clean temporary GPU processes before committing.
4. **Strict License Boundary (`Apache-2.0/MIT` vs `GPL-3.0`):** Keep all tracked code (`bench/`, `patches/`, `scripts/`, `tests/`) Apache-2.0/MIT compatible. Never copy or vendor GPL-3.0 code from `Eriskii/erisinky`, `Eriskii/inkling-ikv`, or `orual/inkspren` — invoke GPL engines only as external black-box binaries if comparing baselines.
5. **No Unverified Speed Claims — Always Pass the 4-Tier Gate:** Never publish a throughput win without checked `T1a` parity (`step0_mean_kl` against a prefix-locked FP16-KV reference, [`LL-14`](docs/lessons-learned.md#ll-14-judge-quantization-fidelity-with-prefix-locked-step0_mean_kl)), `T1b` needle recall, `T1c` prose anti-looping (`exact_dup8 == 0`, `near_dup8 == 0`, [`LL-13`](docs/lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping)), and `T3` zero shared-memory spill (`delta_shared_gpu_mem_mib` low). Also remember **Windows WDDM isolates long-context runs cleanly only when depths `>= 65,536` run in fresh subprocesses** ([`LL-02`](docs/lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench), handled automatically by `bench/run_baseline.py`).
6. **Follow GGUF schema & block-alignment constraints:**
   - Makdok's `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` (`inkling2`, 734 tensors) uses native `NVFP4` (`type 40`) on `blk.0..19` and is **not** interchangeable with upstream `inkling2_loop` (744 tensors) GGUFs ([`LL-12`](docs/lessons-learned.md#ll-12-gguf-schema-split-between-inkling2-and-inkling2_loop)).
   - `blk.*.ffn_down_exps.weight` has `ne0 = 1152` (divisible by `32`, **not** `256`) -> re-quantize `ffn_down_exps` with `iq4_nl`/`q4_0`, never `q4_K`/`q6_K` ([`LL-11`](docs/lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned))!
7. **Keep experiments reproducible and metrics specific:** Record actual input tokens separately from allocated context, memory preparation separately from streamed client TTFT, and decode rate separately from whole-request time. Preserve each arm's executed command, effective nonsecret environment, and engine/model/draft identities; current frontier manifests omit some of these. Redact credentials before sharing. A completed frontier run is not a passed four-tier gate; missing telemetry remains unknown ([benchmark specification](docs/benchmark-spec.md), [frontier review](revisions/05-frontier-experiments-review.md)).
8. **One GPU workload at a time; keep cartridge identities matched:** Stop the interactive server before launching an arena or frontier runner, wait for child processes to exit, and check for leftovers. Restore cartridges only with the same engine build, model, KV types, and WHT mode; the automatic preflight cannot establish every field. `.bin` slot snapshots and global-KV cartridges are different formats ([cartridge playbook](docs/cartridges-and-presets.md)).

---

## Standard Verification Commands

```powershell
# CPU-only unit checks + table rendering (no GPU required)
python -m unittest discover -s tests -v
python bench/render_results.py

# Regenerate charts (requires matplotlib)
work\rocm-venv\Scripts\python.exe bench/plot_charts.py
```
