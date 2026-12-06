# inkling-SoG-ROCm

*(**Shoulders of Giants** edition — AMD ROCm/HIP)*

End-to-end reproduction, AMD RDNA3 (`gfx1100`) HIP porting, Zero-RoPE KV cartridge engineering, and cross-engine optimization of **Inkling-2-Mini** (Thinking Machines Lab's 26.4B total / 3.8B active looped hybrid MoE transformer) on a single **24 GB AMD Radeon RX 7900 XTX** running Windows 11.

Inspired by [President Goku's Bluesky thread](https://bsky.app/profile/presidentgoku.bsky.social/post/3n3olb7zkec27) (`godspede/construct-llama-hive` & [`inkling-llama-hive`](https://github.com/godspede/inkling-llama-hive), RTX 3090 Ti CUDA), [Eris's `.ikv` / `erisinky` research](https://eriskii.net/research/inkling-ikv), [`Makdok/llama.cpp-inkling2-amd`](https://github.com/Makdok/llama.cpp-inkling2-amd), [`orual/inkspren`](https://github.com/orual/inkspren), and [`jakemannix` / `dave-9000ish`'s ROCm HIP work](https://github.com/Eriskii/erisinky/pull/12).

> **Read the Story:** Want the relaxed narrative version — why Inkling-2-Mini is so fun to hack on, how we broke the `131k` WDDM wall all the way to `256k`, and everyone who made it possible? Read **[`docs/story.md`](docs/story.md)**.

> **Quick Launch & Cartridges:** Want to run Inkling-2-Mini right now (`companion` `~169 tok/s`, 8-slot `swarm` `~376 tok/s`, `256k` `longctx`) or save/load Zero-RoPE KV cartridges? Jump to **[`docs/cartridges-and-presets.md`](docs/cartridges-and-presets.md)** (`python scripts/serve_inkling.py companion` & `python scripts/cartridge.py bake`).

> **Agentic Bootstrap ("Welcome Mat"):** Cloning this repo with an AI coding agent (`Claude Code`, `Antigravity`, `Cursor`, `Codex`, `Gemini CLI`)? Start at **[`AGENTS.md`](AGENTS.md)**, **[`CLAUDE.md`](CLAUDE.md)**, **[`docs/getting-started.md`](docs/getting-started.md)** (including the **Addendum for Other AMD GPU Architectures & `8 GB – 48+ GB` VRAM Tiers**), and **[`docs/lessons-learned.md`](docs/lessons-learned.md)** (`LL-01`..`LL-17`).

---

## Executive Headline Results (`RX 7900 XTX`, `gfx1100`, Windows 11 WDDM)

All local numbers below are directly measured on a 24 GB RX 7900 XTX alongside an active Windows desktop (`~3.8–5.1 GiB` baseline VRAM reservation) and stored in `results/*.json`:

| Metric | Vanilla Baseline (Rung 0) | Best Measured on RX 7900 XTX | Improvement / Configuration |
|---|---:|---:|---|
| **Peak Prefill (`pp2048`, `-ub 1024`)** | `1,471.03 tok/s` (ROCm) / `57.49` (Vulkan) | **`4,435.64 tok/s`** | **`77×` vs Vulkan / `3.0×` vs Vanilla** (Makdok NVFP4 WMMA + `INKLING2_LAST_ROWS=16`) |
| **Single-Stream Decode (`B=1`, `tg128 @ d=0`)** | `82.19 tok/s` (ROCm) / `71.02` (Vulkan) | **`111.18 tok/s`** | **`+35.3%`** (`Rung 2a` Makdok `f16` KV); `108.23 tok/s` on `Rung 5a` Hybrid |
| **Batched Aggregate Decode (`B=8`)** | `200.97 tok/s` (ROCm) / `76.88` (Vulkan) | **`376.44 tok/s`** | **`+87.3%` vs ROCm / `4.9×` vs Vulkan** (`Rung 5a` Hybrid Re-quant; `375.76` on `Rung 2a`) |
| **DSpark Speculative Decode (`T2` server)** | `51.89 tok/s` (vanilla server `q4_0`) | **`173.97 tok/s`** (`61`-tok prompt, `65k` win) / **`169.16 tok/s`** (`61`-tok prompt, `135k` win) | **`3.35×` vs vanilla server** (`dspark-Q8_0_Old` + `--backend-sampling`; populated `companion`: `104.9` @ `7.5k`, `103.9` @ `29.7k`, `91.0` @ `59.2k`, `81.8` @ `88.7k` `probe_dspark_populated_ctx_win.json`) |
| **Zero-Spill Long Context (`all-GPU`, WDDM)** | `20k` max (`f16`) / `131k = 2.03 tok/s` (`Rung 2b` spill) | **`131k = 72.85 tok/s` (`Rung 5a`)** / **`256k = 55.53 tok/s` (`Rung 6`)** | **`35.9×` @ `131k` + `12/12` needles (`8k–128k`, `116k` actual; `256k` pending)** (`Coda Re-quant` + `-ot token_embd.weight=CPU`, `q8/q4` KV) |
| **Live 4-bit KV Fidelity (`step0_mean_kl`)** | `0.5122` (`195/320`, matched `q4_0` unrotated) | **`0.3886` (`203/320` greedy, matched)** / `-24.1%` KL (`-53.3%` max) | **Rademacher WHT-128** matched A/B (`IQ4_NL-requant`, token-ID `BEN-01` metric; historical `Rung 4a` = `0.2246` mixed-weight) |
| **Offline `RWHT128` Core Weight Rotation** | Unrotated `Q8_0` -> `Q4`/`Q5` MSE baseline | **`-16.37%` MSE (`blk.17.attn_v`) / `-9.62%` mean** | Real Looped-Core `blk.6..17` offline check (`kurtosis 5.24 -> 3.36`, `3.33..4.63 -> ~3.00`, not yet in runtime presets) |
| **Offline Cartridge Storage Codec (`WHT-KV4`)** | `32.0 KiB/tok` Global / `160 MiB` SWA (`f16`) | **`8.25 KiB/tok` Global / `26.25 MiB` SWA** | **`-68.0%` output logit KL** vs `q4_0` (`0.00513` vs `0.01604`, `DC_mean` sink error `5.3e-15`; FP16 = `8×8×128×2×2 B`) |
| **Warm Cartridge Context Restore (`State Load`)** | `129.37 s` (`126.5k` Hive) / `10.06 s` (`28.7k` Makdok) | **`159.17 ms` (`126.5k` DRAM)** / **`118.2 ms` (`28.7k` RAM)** | **`812.8×`** (`126.5k` Hive DRAM `exact=True`) & **`85.1×`** (`28.7k` Makdok slot); NVMe load `1,029 ms` / `669 ms` (`15.0×`) |
| **GPU 2-Bit Cartridge Page Scan (`gfx1100`)** | CPU linear scan / `1.6 ms` Eris Metal ref | **`1.474 ms` (`256k`) / `5.602 ms` (`1M`)** | Native HIP kernel (`ikv_wht_cli` v2; `1.429 / 5.567 ms` v1), needle recall **Rank #1** at `10% / 50% / 90%` |
| **Synthetic Two-Tier Storage Page Pool** | Single-session VRAM only | **`3,121,472` synthetic tok pos (`100%` 200-pg sample)** | Python storage-layer check (`TwoTierWhtPool`, buffered I/O, not live GPU inference): `181k` DRAM swap `1.94 ms`, `240k` NVMe `409.50 ms` |

---

## Visual Overview

### 1. Optimization Ladder vs. External Community References
![Decode Throughput Ladder](docs/charts/decode_ladder.png)
- Kernel fusions + RDNA3 FP16 WMMA lift `B=1` from `82.19 -> 111.18 tok/s` and `B=8` from `200.97 -> 376.44 tok/s`, confirming Inkling-2-Mini is launch-latency bound at `B=1` and scales strongly with batch size or `DSpark` (`169.2–174.0 tok/s`).

### 2. Breaking the Windows WDDM `131k` Spill Cliff All the Way to `256k` All-GPU
![Context Depth Scaling](docs/charts/context_depth_curve.png)
- Un-requantized Makdok (`Rung 2b`, `15.31 GiB` weights) fits cleanly at `64k` (`87.50 tok/s`) alongside a Windows desktop, then collapses into PCIe shared-memory paging at `131k` (`2.03 tok/s`).
- **Novel Cross-Engine Fix (`Rung 5a` + `Rung 6`):** Re-quantizing only the last 4 coda MoE layers (`blk.20..23`) + `token_embd` via `gguf_stream_requant_multi` reclaims **`1,078.97 MiB`** (`1.054 GiB`, unlocking **`131k = 72.85 tok/s`**, **`160k = 71.51 tok/s`**, and **`131k` DSpark `169.16 tok/s` on a `61`-token prompt**), and host-mapping `-ot token_embd.weight=CPU` (`-362 MiB` more, `-ub 512`) extends zero-spill Windows all-GPU execution all the way to **`256k` (`262,144` tokens at `55.53 tok/s`)** with **`12/12` needle recall (`8k–128k`, `116k` actual tokens; `256k` recall pending)**!

### 3. Zero-RoPE KV Cartridges: `812.8×` DRAM State Load & `1.47 ms` HIP Page Scan
![Cartridge TTFT & Page Scan](docs/charts/cartridge_ttft_speedup.png)
- Because Inkling-2-Mini sets `rope.dimension_count = 0` on its 8 global layers and uses `1,024`-token sliding windows on its 40 local layers, saved KV states work well for prefix restoration and shared-prefix reuse:
  - **Makdok + `llama-server` Slot Cache (`INKLING2_CACHE_TAIL=2048`):** `28.7k` (`32k` nominal) restores in **`118.2 ms` (`85.1×` vs `10.06 s`)** from RAM and **`669.3 ms` (`15.0×`)** from NVMe (passing needles without token-for-token continuation match).
  - **`kv_arena_cli` Staged DMA Swaps (`256 MiB` pinned ring, `rung4b_hive_cartridges_v2_win.json`):** `126,501` tokens load from pageable DRAM in **`159.17 ms` (`812.8×` vs `129.37 s`)** (`dram_exact=True` on 10-tok query, `needle=True`) and from NVMe in **`1,029.30 ms`** (timing only; disk query unsupported upstream).
  - **Synthetic Two-Tier Storage Pool (`3,121,472` synthetic tok pos, not live GPU inference):** `worker11` (`181k` tok) DRAM swap in **`1.94 ms`**, `100k` NVMe in **`228.70 ms`**, `100%` reconstruction across a 200-page sample, plus **`1.474 ms` (`256k`) / `5.602 ms` (`1M`)** native HIP 2-bit Hamming page selection.

### 4. KV Quantization Fidelity (Matched-Weight WHT-128 A/B + Codec)
![KV Quantization Fidelity](docs/charts/kv_fidelity_vs_vram.png)
- In a matched-weight A/B on identical `IQ4_NL-requant` weights using `BEN-01` token-ID metrics (`ablation_wht128_matched_iq4nl_requant_win.json`), enabling **`WHT-128 + Rademacher + GQA-3`** (`fidelity-hive`) cuts `step0_mean_kl` by **`-24.1%`** (`0.5122 -> 0.3886`), cuts worst-case `step0_max_kl` by **`-53.3%`** (`2.3106 -> 1.0796`), and improves greedy parity from `195/320` to **`203/320`** with `0` prose loops (`T1c`).
- In offline cartridge capture (`ikv_wht_cli`), **`WHT-KV4 + DC_mean + Tiered SWA`** lowers output logit KL by **`68%`** (`0.01604 -> 0.00513`) at `8.25 KiB/tok` (`32.0 KiB/tok` FP16 global) with **`5.33e-15`** algebraic sink-fold equivalence error.

---

## Optimization Ladder (`Rung 0 -> Rung 6`)

Full per-rung tables, cold TTFT, needle recall, anti-looping (`exact_dup8` / `near_dup8`), and Windows GPU memory telemetry live in [`docs/results.md`](docs/results.md).

| Rung | Engine / Stack | Model (`GGUF`) | KV | Peak Context (Zero-Spill) | `tg128 @ d=0` / `Eff.` | `B=8` | Key Finding |
|---|---|---|---|---:|---:|---:|---|
| **Rung 0b** | Vanilla `llama.cpp b13024` Vulkan | `Q4_K_M` | `f16` | `4k–20k` | `71.02` | `76.88` | Severe prefill bottleneck (`58.86 tok/s`) on 48-pass looped MoE |
| **Rung 0a** | Vanilla `llama.cpp b13024` ROCm | `Q4_K_M` | `f16` | `20k` | `82.19` | `200.97` | `41×` faster prefill (`2,408 tok/s`), capped by `f16` KV + WDDM |
| **Rung 0.5a** | Vanilla ROCm + `q4_0` KV | `Q4_K_M` | `q4_0` | `64k` | `69.32` | `345.31` | Unlocks `64k` & `15/15` needle, but unrotated `q4_0` drops greedy match (`156/320`) |
| **Rung 1d** | `erisinky` Windows HIP (`--vram 18 --chunk 64 --no-fp-contract`) | `Q4_K_M` | `f16` | `8k` | `26.20` | — | `12/12` `gpu-selftest`, `39/39` `check-tokens`, `100%` spec; `xpool` spills `+1.6 GiB` over desktop |
| **Rung 2a** | `Makdok` HIP (`inkling2-amd`) | `h6-lbf16-UD-Q4_K_M` | `f16` | `20k` | **`111.18`** | `375.76` | Native RDNA3 `NVFP4` (`type 40`) FP16 WMMA + Inkling fusions (`4,216 tok/s` `pp512`) |
| **Rung 2b** | `Makdok` HIP (`FAR_Q8_HEADS=2`) | `h6-lbf16-UD-Q4_K_M` | `q8/q4` | `64k` (`131k` spills) | `107.44` | `371.30` | `87.50 tok/s` @ `64k`, hits WDDM spill cliff @ `131k` (`2.03 tok/s`) |
| **Rung 2c** | `Makdok` HIP + `DSpark` (`--backend-sampling`, `draft-n-max 3`) | `h6-lbf16-UD-Q4_K_M` + `dspark-Q8_0_Old` | `q8/q4` | `64k` win (`61`-tok prompt) | **`173.97`** (short) | — | Related to `companion-turbo`: `62–92%` accept (`117–142` filled `8k–32k`), `9/9` needle |
| **Rung 2d** | `llama-server` Slot Cache + `CACHE_TAIL=2048` | `h6-lbf16-UD-Q4_K_M` | `q8/q4` | `28.7k` slot | `118.2 ms` RAM restore | — | **`85.1×`** RAM / **`15.0×`** NVMe load, needle `PASS`, `exact_match=NO` |
| **Rung 3a/3b** | `construct-llama-hive` HIP (`0001–0005` port) | `IQ4_NL` | `f16` / `WHT-128 q4_0` | `24k` | `65.50 / 64.17` | `307.9 / 303.4` | `+42.6%` vs stock (`0001–0003` GQA3 off); WHT-128 `64.17 tok/s` (`0` loops) |
| **Rung 4a** | Hive HIP + `gguf_stream_requant_multi` | `IQ4_NL-requant` (`-2.0 GiB`) | `WHT-128 q4_0` | **`131k`** (`3.5 GiB` free) | `65.36` (`51.01` @ `131k`) | `308.10` | `step0_mean_kl = 0.2246` (diff-weight ref; see matched A/B `0.3886` vs `0.5122`) |
| **Rung 4b (v2)** | Hive HIP (`ikv_wht_cli`, `kv_arena_cli`) + Pool | `IQ4_NL-requant` | `WHT-KV4` | `126.5k` arena / `3.12M` synth | **`159.2 ms` (`813×`)** | — | **`1.474 ms`** `256k` HIP scan, `10-tok` DRAM exact (`NVMe` timed), synthetic 3.12M pool |
| **Rung 5a** | **Hybrid:** `Makdok NVFP4` + Coda Re-quant | `h6-lbf16-requant` (`-1.05 GiB`) | `q8/q4` | **`160k`** (`71.51 tok/s`) | `108.23` (**`72.85`** @ `131k`) | **`376.44`** | **`35.9×` vs Rung 2b @ `131k`**, `step0_mean_kl = 0.2744`, `9/9` needle |
| **Rung 5b** | **Hybrid + `DSpark` (`135k` window)** | `h6-lbf16-requant` + `dspark-Q8_0_Old` | `q8/q4` | **`135k`** win (`2.25 GiB` free) | **`169.16`** (short) | — | `61`-tok prompt `169.2`; populated `companion` decodes `104.9` (`8k`) .. `81.8` (`96k`) |
| **Rung 6** | **Hybrid + CPU `token_embd` (`-ub 512`)** | `h6-lbf16-requant` + `-ot token_embd.weight=CPU` | `q8/q4` | **`256k`** (`55.53 tok/s`) | `97.68` (**`55.53`** @ `256k`) | `361.56` | **`12/12` needles (`8k–128k`; `256k` pending), `0` loops, `+170 MiB` shared** |

---

## AMD RDNA3 (`gfx1100`) & Windows WDDM Engineering Lessons

Porting `construct-llama-hive`, pushing Makdok to `256k`, and auditing community ideas on Windows 11 surfaced 9 concrete platform findings (see **[`docs/lessons-learned.md`](docs/lessons-learned.md)** for full root-cause postmortems `LL-01`..`LL-17` and [`patches/`](patches/)):

1. **ROCm Backend Guard in `inkling2_cuda_fa_rel_available()` ([`LL-07`](docs/lessons-learned.md#ll-07-silent-hip-fallbacks-when-porting-cuda-patches-0003-to-0005)):** Upstream `0003`/`0005` checked `ggml_backend_reg_by_name("CUDA")` exclusively; accepting `"ROCm"` is required to activate fused relative-position flash attention on AMD GPUs.
2. **`fattn-vec` GQA-3 Non-Turing Routing (`fattn.cu`, [`LL-07`](docs/lessons-learned.md#ll-07-silent-hip-fallbacks-when-porting-cuda-patches-0003-to-0005)):** Patch `0005` placed GQA-3 (`ncols2=3` for `D=128`) only inside `if (turing_mma_available(cc))`. Mirroring the quantized-KV check in the non-Turing / `amd_wmma_available` branch unlocks GQA-3 (`30–35%` speedup on `Q4_0` KV) on `gfx1100`.
3. **ROCm 7.2.1 64-Bit Warp Mask Requirement ([`LL-06`](docs/lessons-learned.md#ll-06-rocm-721-requires-64-bit-warp-masks-on-wave32)):** `amd_warp_sync_functions.h` static-asserts `sizeof(MaskT) == 8`, failing on literal `0xffffffff` in `__shfl_xor_sync` / `__all_sync`. Replacing those with `ggml_cuda_shfl_xor(..., 32)` and `ggml_cuda_all(...)` builds cleanly for Wave32 `gfx1100` (and stays CUDA-portable).
4. **Windows WDDM Multi-Depth & `-ub 1024` Scratch Spill Traps ([`LL-01`](docs/lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k), [`LL-02`](docs/lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench), [`LL-04`](docs/lessons-learned.md#ll-04-llama-bench-warmup-pass-doubles-long-context-probe-time)):** Running growing depths (`4k..131k`) inside one `llama-bench` process fragments WDDM VRAM, AND at `256k` (`d=262,144`) `-ub 1024` doubles the compute buffer across the WDDM cliff (`+2.28 GiB` shared). Isolating depths `>= 65,536` (`run_baseline.py`), passing `--no-warmup`, and keeping `-ub 512` (`Rung 6`) unlocked **`256k` at `55.53 tok/s` all-GPU**.
5. **GGUF Block-Size Rule (`ne0 = 1152` on Inkling MoE Down Projections, [`LL-11`](docs/lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned)):** `blk.*.ffn_down_exps.weight` has `ne0 = 1152`, divisible by `32` (`iq4_nl`, `q4_0`, `q8_0`) but **not** `256` (`1152 % 256 = 128`), so K-quants (`q4_K`, `q6_K`) assert on `ffn_down_exps`. Use `iq4_nl` for `ffn_down_exps` and reserve `q4_K`/`q6_K` for `ffn_gate_up_exps` / `token_embd` / `output` (`ne0 = 2304`).
6. **True `hipGraph` ON (Unset) vs. Pipelined (`=1`) on Windows WDDM `gfx1100` ([`LL-09`](docs/lessons-learned.md#ll-09-hipgraph-on-vs-pipelined-is-workload-dependent-on-windows-gfx1100)):** `ggml-cuda/graph.cuh` disables graphs whenever `GGML_CUDA_DISABLE_GRAPHS` *exists* in the environment (so `"0"` still disables graphs!). Re-testing true ON (unset) vs OFF (`=1`) in `ablation_rdna3_tunables_v2_win.json` confirmed Makdok pipelined (`=1`) leads single-stream `tg128 @ d=0` (`108.55` vs `104.98 tok/s`, `+3.4%`), while true graphs edge out `pp512` (`4,214` vs `4,086`) and `B=8` (`365.82` vs `363.49`); Hive HIP with live WHT-128 active was virtually tied (`65.74` ON vs `65.80` OFF).
7. **Cross-Engine Re-Quantization + Host-Mapped `token_embd=CPU` ([`LL-05`](docs/lessons-learned.md#ll-05-host-mapped-token_embd-cpu-offload-frees-362-mib-at-zero-speed-cost), [`LL-12`](docs/lessons-learned.md#ll-12-gguf-schema-split-between-inkling2-and-inkling2_loop)):** Leaving Makdok's 20 native `NVFP4` layers untouched while streaming-requantizing `blk.20..23` + `token_embd` (`-1,079 MiB`) and passing `-ot token_embd.weight=CPU` (`-362 MiB`, `3,933` vs `3,893 tok/s` `pp512`, `0` parity change) lifted max Windows zero-spill context from `96k -> 256k`!
8. **`RWHT128` Core Weight Rotation (`ablation_rwht128_weight_quant_win.json`):** Verified on 8 real `blk.6..17` `Q8_0` matrices that `D H_128 D` suppresses outlier kurtosis toward `3.00` and cuts 4-bit/5-bit quantization MSE by up to **`16.37%`** (`9.62%` mean).
9. **Unselective SWA KV-Drop Fails the 4-Tier Gate ([`LL-13`](docs/lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping), [`LL-14`](docs/lessons-learned.md#ll-14-judge-quantization-fidelity-with-prefix-locked-step0_mean_kl)):** Skipping SWA KV on the first 10 SWA slots bumped short decode (`90.86 -> 99.95 tok/s` @ `4k`) and kept `3/3` `8k` needle, **but collapsed `T1a` greedy (`136 -> 28/320`, `KL=7.95`) and induced `106` `near_dup8` prose loops** — proving full-suite gating prevents false optimizations.

---

## Repository Structure & Research Archive

- **One-Command Launcher & Cartridge Playground:**
  - [`scripts/serve_inkling.py`](scripts/serve_inkling.py) & [`scripts/inkling.cmd`](scripts/inkling.cmd) — Launch verified presets (`companion`, `swarm`, `longctx`, `companion-turbo`, `fast-f16`, `fidelity-hive`) with ROCm SDK `PATH`, WDDM-safe batch sizes, and slot caching configured automatically.
  - [`scripts/cartridge.py`](scripts/cartridge.py) — CLI to `bake`, `save`, `load`, `ask`, `erase`, and `list` Zero-RoPE KV slot cartridges or run `arena-demo` (`kv_arena_cli`).
  - [`docs/cartridges-and-presets.md`](docs/cartridges-and-presets.md) — Playbook covering OpenAI/Llama Chat endpoints, swarm emulation, companion lore cartridges, and `kv_arena_cli`.
- **Agentic Bootstrap Kit:**
  - [`AGENTS.md`](AGENTS.md) & [`CLAUDE.md`](CLAUDE.md) — Root orientation, verification gates, and non-negotiable guardrails for coding agents.
  - [`docs/getting-started.md`](docs/getting-started.md) — Full host-probe, toolchain/model checklist, pitfall manual, tuning recipe, and **Other AMD GPU Architectures (`RDNA 2/3/3.5 APU/4/CDNA`) & VRAM-Tier (`8–48+ GB`) Addendum**.
  - [`docs/lessons-learned.md`](docs/lessons-learned.md) — Engineering incident log (`LL-01`..`LL-17`) with root causes, fixes, and verification JSON links.
- **Benchmark Suite & Charting (`Apache-2.0` / `MIT`):**
  - [`bench/run_baseline.py`](bench/run_baseline.py) — 4-tier parity (`T1a`), multi-depth needle (`T1b`/`T2c`), anti-looping prose (`T1c`), throughput (`T2a`/`T2b`), and Windows GPU counter telemetry (`T3`).
  - [`bench/run_cartridge_slot_bench.py`](bench/run_cartridge_slot_bench.py) — Makdok cold vs RAM/disk slot-cache cartridge benchmark (`Rung 2d`).
  - [`bench/run_hive_cartridges.py`](bench/run_hive_cartridges.py) — Native HIP `ikv_wht_cli` (`WHT-KV4` + page scan), `kv_arena_cli` DRAM/NVMe swaps, and separate synthetic Python `TwoTierWhtPool` (`3.12M` positions, `Rung 4b`).
  - [`bench/run_rdna3_ablations.py`](bench/run_rdna3_ablations.py) & [`bench/eval_rwht128_weights.py`](bench/eval_rwht128_weights.py) — Windows WDDM tunables and `RWHT128` Core weight-rotation checks.
  - [`bench/plot_charts.py`](bench/plot_charts.py) & [`bench/render_results.py`](bench/render_results.py) — Generate `docs/charts/*.png` and `docs/results.md` from `results/*.json`.
  - [`tests/test_metrics.py`](tests/test_metrics.py) — Unit tests for KL divergence, needle parsing, and `dup8`/`near_dup8` anti-looping metrics.
- **AMD HIP Porting Artifacts:**
  - [`patches/construct-llama-hive-hip-gfx1100.patch`](patches/construct-llama-hive-hip-gfx1100.patch) — Full HIP port of `construct-llama-hive` patches `0001–0005`, `kv_arena`, and `gguf_stream_requant_multi` over `llama.cpp@1d3aad2fd`.
  - [`patches/ikv-wht-hip-gfx1100.patch`](patches/ikv-wht-hip-gfx1100.patch) — Native HIP build & 64-bit wave mask portability for `ikv_wht_cli`.
  - [`patches/README.md`](patches/README.md) & [`scripts/build-llama-hip-win.cmd`](scripts/build-llama-hip-win.cmd) — Exact build recipe for Windows ROCm 7.2.1 + Clang + Ninja (`gfx1100`).
- **Research & Specs:**
  - [`docs/story.md`](docs/story.md) — Friendly GitHub-ready narrative article with rationale, charts, and full community credits.
  - [`docs/benchmark-spec.md`](docs/benchmark-spec.md), [`docs/results.md`](docs/results.md), [`docs/research/bsky-crawl.md`](docs/research/bsky-crawl.md), [`docs/research/sources-and-practices.md`](docs/research/sources-and-practices.md), [`docs/research/community-sweep.md`](docs/research/community-sweep.md).

---

## How to Reproduce

### 1. Run Unit Tests & Regenerate Charts / Tables (No GPU Required)
```powershell
python -m unittest discover -s tests -v
python bench/render_results.py
# Using a virtualenv with matplotlib installed:
work\rocm-venv\Scripts\python.exe bench/plot_charts.py
```

### 2. Build Native AMD HIP Binaries (`gfx1100`, Windows)
Follow [`patches/README.md`](patches/README.md) (which lists pinned upstream commits and arguments for both core and auxiliary builds) to compile on Windows:
```powershell
scripts\build-llama-hip-win.cmd work\llama-hive work\llama-hive\build-hip work\rocm-sdk gfx1100
scripts\build-hive-tools-win.cmd work\construct-llama-hive work\llama-hive work\llama-hive\build-hip work\rocm-sdk gfx1100
```

### 3. Run Rung 5a / 5b (Streaming Coda Re-Quant + Hybrid NVFP4 131k Benchmark)
```powershell
# Prepend unified ROCm SDK DLLs before running HIP binaries
$env:PATH = "$PWD\work\rocm-sdk\bin;" + $env:PATH

# Stream-requantize Makdok coda layers (preserving native NVFP4 blk.0..19)
work\llama-hive\build-hip\bin\gguf_stream_requant_multi.exe `
  models\Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf `
  models\Inkling-2-Mini-h6-lbf16-requant.gguf `
  "blk\.(20|21|22|23)\.ffn_down_exps\.weight=iq4_nl" `
  "blk\.(20|21|22|23)\.ffn_gate_up_exps\.weight=q4_K" `
  "token_embd\.weight=q6_K"

# Run full 4-tier suite at ctx=135168
$env:INKLING2_FAR_Q8_HEADS = "2"
$env:GGML_CUDA_DISABLE_GRAPHS = "1"
python bench/run_baseline.py `
  --run-id rung5a_hybrid_makdok_requant_131k_win --backend rocm `
  --bin-dir work/llama-makdok/build-hip/bin `
  --model models/Inkling-2-Mini-h6-lbf16-requant.gguf `
  --ctx-size 135168 --kv-type q8_0 --kv-type-v q4_0 `
  --depths 4096,16384,32768,65536,131072 `
  --needle-suite "8k:7800:3,32k:31500:3,64k:63500:3" `
  --reference-parity results/ref_makdok_fp16kv.json `
  --out results/rung5a_hybrid_makdok_requant_131k_win.json
```

---

## Attribution & License Boundary

- **This repository (`bench/`, `patches/`, `scripts/`, `docs/`, `results/`):** Released under the [Apache-2.0 `LICENSE`](LICENSE) (MIT-compatible with `ggml-org/llama.cpp` and [`Makdok/llama.cpp-inkling2-amd`](https://github.com/Makdok/llama.cpp-inkling2-amd); matches [`godspede/construct-llama-hive`](https://github.com/godspede/construct-llama-hive)).
- **External `GPL-3.0` engines ([`Eriskii/erisinky`](https://github.com/Eriskii/erisinky), [`Eriskii/inkling-ikv`](https://github.com/Eriskii/inkling-ikv), [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky)):** Used strictly as external CLI subprocesses for comparative `Rung 1` black-box measurements. No GPL-3.0 source code or kernels are copied or vendored into this repository.
- **Model Weights:** Inkling-2-Mini weights (`thinkingmachines/Inkling-2-Mini`), GGUF quantizations, and DSpark drafters belong to their respective authors and are gitignored under `models/`.
