# Engineering Lessons Learned — `inkling-SoG-ROCm`

This document captures concrete incidents, silent failure modes, root causes, and verified mitigations discovered while building, porting, and benchmarking **Inkling-2-Mini** on AMD RDNA3 (`gfx1100`, Radeon RX 7900 XTX 24 GB) under Windows 11 WDDM + ROCm 7.2.1.

Every entry includes observed evidence from `results/*.json`, `patches/`, or `bench/`, along with actionable fixes so future contributors and coding agents do not repeat the same debugging loops.

---

## Quick Index

| ID | Category | Summary | Evidence / Primary Target |
|---|---|---|---|
| **[LL-01](#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)** | WDDM / VRAM | `-ub 1024` doubles WDDM compute scratch across the 24 GB ceiling at `256k`; `-ub 512` runs zero-spill (`55.53 tok/s`) | [`rung6_makdok_requant_cpuembd_longctx_win.json`](../results/rung6_makdok_requant_cpuembd_longctx_win.json) |
| **[LL-02](#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench)** | WDDM / VRAM | Multi-depth sweeps in one `llama-bench` process fragment WDDM VRAM (`2.03 tok/s` spill cliff); isolate depths `>= 65,536` | [`bench/run_baseline.py`](../bench/run_baseline.py) |
| **[LL-03](#ll-03-wddm-pinned-host-memory-trap-e55)** | WDDM / VRAM | Large `hipHostMalloc` allocations count against WDDM VRAM (`E55`); use pageable DRAM + `256 MiB` pinned DMA ring | [`kv_arena_cli`](../patches/construct-llama-hive-hip-gfx1100.patch) |
| **[LL-04](#ll-04-llama-bench-warmup-pass-doubles-long-context-probe-time)** | WDDM / VRAM | `llama-bench` runs a hidden warmup pass unless `--no-warmup` is set, mimicking spill timeouts at `176k–256k` | [`ablation_bonus_256k_win.json`](../results/ablation_bonus_256k_win.json) |
| **[LL-05](#ll-05-host-mapped-token_embd-cpu-offload-frees-362-mib-at-zero-speed-cost)** | WDDM / VRAM | `-ot token_embd.weight=CPU` reclaims `~362 MiB` VRAM with ~0% speed penalty and zero parity change (`0.2744` KL) | [`ablation_bonus_256k_win.json`](../results/ablation_bonus_256k_win.json) |
| **[LL-06](#ll-06-rocm-721-requires-64-bit-warp-masks-on-wave32)** | ROCm / HIP | `amd_warp_sync_functions.h` requires 64-bit warp masks even on RDNA3 Wave32; use `ggml_cuda_shfl_xor` / `ggml_cuda_all` | [`patches/construct-llama-hive-hip-gfx1100.patch`](../patches/construct-llama-hive-hip-gfx1100.patch) |
| **[LL-07](#ll-07-silent-hip-fallbacks-when-porting-cuda-patches-0003-to-0005)** | ROCm / HIP | `use_fa_rel` checked `"CUDA"` only and `0005` GQA-3 `ncols2=3` checked `turing_mma_available()` only — silently skipping HIP | [`patches/construct-llama-hive-hip-gfx1100.patch`](../patches/construct-llama-hive-hip-gfx1100.patch) |
| **[LL-08](#ll-08-makdok-use_far-wmma-path-rejects-q4_0-keys)** | ROCm / HIP | Makdok `use_far()` `type_ok` accepts `F16`/`BF16`/`Q8_0` keys only; use `-ctk q8_0 -ctv q4_0` on Makdok, `WHT-128 q4_0` on Hive | [`ablation_bonus_256k_win.json`](../results/ablation_bonus_256k_win.json) |
| **[LL-09](#ll-09-hipgraph-on-vs-pipelined-is-workload-dependent-on-windows-gfx1100)** | ROCm / HIP | `GGML_CUDA_DISABLE_GRAPHS` checks key existence; true A/B shows pipelined (`=1`) leads Makdok `d=0` by `+3.40%`, graphs ON wins `pp512`/`B=8`, Hive tied | [`ablation_rdna3_tunables_v2_win.json`](../results/ablation_rdna3_tunables_v2_win.json) |
| **[LL-10](#ll-10-windows-rocm-sdk-path-vcvars64-mtexe-and-msvc-cmath-guard)** | ROCm / HIP | Prepend `work/rocm-sdk/bin` to `PATH`, wrap Ninja rebuilds in `vcvars64.bat` (`mt.exe`), and guard `<cmath>` on MSVC `>= 14.51` | [`scripts/build-llama-hip-win.cmd`](../scripts/build-llama-hip-win.cmd) |
| **[LL-11](#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned)** | GGUF / Quality | `blk.*.ffn_down_exps.weight` has `ne0 = 1152` (32-aligned, NOT 256-aligned); K-quants assert — use `iq4_nl`/`q4_0`/`q8_0` | [`ablation_makdok_requant_win.json`](../results/ablation_makdok_requant_win.json) |
| **[LL-12](#ll-12-gguf-schema-split-between-inkling2-and-inkling2_loop)** | GGUF / Quality | Makdok `inkling2` (734 tensors, `NVFP4` type 40) is incompatible with upstream `inkling2_loop` (744 tensors); keep `blk.0..19` untouched | [`ablation_makdok_requant_win.json`](../results/ablation_makdok_requant_win.json) |
| **[LL-13](#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping)** | GGUF / Quality | `INKLING2_SWA_DROP_N=10` speeds `4k` decode (`90.86 -> 99.95`) and keeps `8k` needle (`3/3`), but crashes KL (`7.947`) and triggers `106` `near_dup8` loops | [`ablation_iska_swa_drop_win.json`](../results/ablation_iska_swa_drop_win.json) |
| **[LL-14](#ll-14-judge-quantization-fidelity-with-prefix-locked-step0_mean_kl)** | GGUF / Quality | Autoregressive KL explodes to `10–15` nats once greedy tokens diverge (~step 12); judge parity with `step0_mean_kl` | [`docs/benchmark-spec.md`](benchmark-spec.md) |
| **[LL-15](#ll-15-kv_arena_cli-reserves-seq-1-as-scratch-requiring-n-seq-max-3)** | Tooling / CLI | `kv_arena_cli` reserves `seq=1` as internal scratch; `--n-seq-max 2` fails (`rc=1`), so pass `--n-seq-max 3` | [`bench/run_hive_cartridges.py`](../bench/run_hive_cartridges.py) |
| **[LL-16](#ll-16-powershell-argparse-flag-escaping-and-dspark-draft-kv-matching)** | Tooling / CLI | Pass `--server-extra-arg=-b --server-extra-arg=2048` (`=` form) and match `-ctkd`/`-ctvd` with `32k` draft KV window on DSpark | [`bench/run_baseline.py`](../bench/run_baseline.py) |
| **[LL-17](#ll-17-pep-668-virtualenv-isolation-and-mandatory-visual-chart-inspection)** | Tooling / CLI | Use `work/rocm-venv` via `uv pip install` for Python packages and visually inspect rendered PNGs for title/label clipping | [`bench/plot_charts.py`](../bench/plot_charts.py) |

---

## Category A — Windows WDDM, VRAM & Long-Context Scaling

### LL-01 WDDM ubatch 1024 scratch spill at 256k

- **Symptom:** The initial Rung 6 full-suite run (`ctx=263,168`, `h6-lbf16-requant.gguf`, `-ot token_embd.weight=CPU`, `q8_0/q4_0` KV) passed `T2a`, then silently spilled **`+2.28 GiB`** into Windows Shared GPU Memory (`peak_shared_gpu_mem_mib`) during the `d=262,144` pass when run with `-ub 1024`.
- **Root Cause:** Desktop Windows 11 holds `~3.8–5.1 GiB` of the 24 GB (`24,560 MiB`) RX 7900 XTX VRAM (`4,385.57 MiB` baseline during Rung 6). At `256k` (`d=262,144`), physical micro-batch `-ub 1024` doubles the attention/compute scratch buffer allocation relative to `-ub 512`, pushing total dedicated VRAM demand just over the active WDDM ceiling and forcing Windows to page allocations over PCIe.
- **Fix:** Drop physical micro-batch back to **`-ub 512`** at `ctx >= 200k` while keeping `gguf_stream_requant_multi` coda compression (`-1,078.97 MiB`) and `-ot token_embd.weight=CPU` (`-362 MiB`).
- **Verification:** Clean Rung 6 re-run ([`results/rung6_makdok_requant_cpuembd_longctx_win.json`](../results/rung6_makdok_requant_cpuembd_longctx_win.json)) ran `256k` (`d=262,144`) all-GPU at **`55.53 tok/s`** with `peak_dedicated_vram_mib = 24,125.64` (`min_free_vram_mib = 434.36`), **`delta_shared_gpu_mem_mib = 170.48 MiB`** (zero spill across `1,047` samples), **`12/12` needle recall (including `3/3` at `128k` / `68.60 s` mean TTFT)**, and `0` `near_dup8` loops.

### LL-02 WDDM multi-depth fragmentation spill in llama-bench

- **Symptom:** Sweeping `-d 4096,16384,32768,65536,131072` inside a *single* `llama-bench` process triggered massive PCIe Shared GPU Memory paging (`+1,797 MiB` shared spill) and collapsed decode throughput to **`2.03 tok/s`** on [`results/rung2b_makdok_hip_q8k_q4v_win.json`](../results/rung2b_makdok_hip_q8k_q4v_win.json).
- **Root Cause:** Under Windows WDDM, ROCm's allocator (`VMM: no` in device init output) reallocates and fragments large KV/scratch buffers across growing `-d` steps within the same process instead of cleanly reclaiming contiguous GDDR6 blocks.
- **Fix:** Run every `llama-bench` depth **`>= 65,536`** in an **isolated fresh subprocess** (implemented automatically in [`bench/run_baseline.py`](../bench/run_baseline.py)) and treat `tier3_resources.delta_shared_gpu_mem_mib` (sampled via `typeperf`) as a hard non-negotiable Tier 3 gate.

### LL-03 WDDM pinned host memory trap E55

- **Symptom:** Large pinned host allocations (`hipHostMalloc` / `cudaHostAlloc`) intended as multi-GiB KV swap pools count against the Windows WDDM GPU memory budget and degrade both parity and throughput once system memory allocations collide with active GDDR6 commitments.
- **Root Cause:** Windows WDDM treats pinned GPU-mapped host buffers differently from Linux ROCm HMM/UVA, counting multi-GiB pinned allocations toward driver commit limits.
- **Fix:** Store multi-gigabyte Tier-1 warm cartridge pools (`6,655 MiB`, `12,907` pages in [`results/rung4b_hive_cartridges_hip_win.json`](../results/rung4b_hive_cartridges_hip_win.json)) in **pageable `std::vector` host RAM**, and funnel GPU↔host transfers through a fixed **`256 MiB` pinned DMA staging ring** inside `kv_arena_cli`.

### LL-04 llama-bench warmup pass doubles long-context probe time

- **Symptom:** Initial `176k` (`d=180,224`) and `192k` (`d=196,608`) envelope probes timed out at `65–150 s`, appearing like an earlier WDDM spill cliff than actually existed.
- **Root Cause:** By default, `llama-bench` runs a full **warmup prefill** before the timed pass unless **`--no-warmup`** is passed — effectively doubling total prefill wall time at `176k–256k` depths.
- **Fix:** Always pass `--no-warmup` in extended depth sweeps (`T2a` and standalone probes) and set realistic `220–300 s` timeouts for `176k–256k` cold prefills.
- **Verification:** Re-probing with `--no-warmup` in [`results/ablation_bonus_256k_win.json`](../results/ablation_bonus_256k_win.json) revealed clean all-GPU scaling all the way through `256k`: `176k = 66.02 tok/s` (`136.73 s`), `192k = 59.66 tok/s` (`163.78 s`), `208k = 58.88 tok/s` (`179.64 s`), `224k = 56.04 tok/s` (`203.50 s`), `240k = 55.65 tok/s` (`227.48 s`), and `256k = 54.95 tok/s` (`243.51 s`).

### LL-05 Host-mapped token_embd CPU offload frees 362 MiB at zero speed cost

- **Symptom:** Even after coda re-quantization reclaimed `1.054 GiB`, pushing Makdok all-GPU past `160k` on a desktop Windows 24 GB card left almost no KV headroom for `192k–256k`.
- **Root Cause & Cross-Pollination:** Following `orual/inkspren`'s placement insight, `token_embd.weight` is only an embedding lookup table: during single-stream decode (`tg`), Inkling reads just **1 row (`2,304` elements)** per token over PCIe rather than streaming multi-megabyte matrix weights (`output.weight` stays on GPU).
- **Fix & Evidence:** Add `-ot token_embd.weight=CPU` in long-context launches. Controlled A/B in [`results/ablation_bonus_256k_win.json`](../results/ablation_bonus_256k_win.json) confirmed near-zero performance impact (`pp512`: `3,933.48` CPU vs `3,893.27` GPU; `tg128 @ d=0`: `102.90` vs `103.64`; `tg128 @ 16k`: `94.05` vs `91.84 tok/s`), freed `~362 MiB` VRAM, and kept `step0_mean_kl` identical (`0.2744`).

---

## Category B — AMD ROCm and HIP Porting on RDNA3 gfx1100

### LL-06 ROCm 721 requires 64-bit warp masks on Wave32

- **Symptom:** Compiling upstream CUDA warp reductions (`patches/0004`, `patches/0005`, `ikv_wht/wht_kernels.cu`) with ROCm 7.2.1 `clang++` failed immediately inside `amd_warp_sync_functions.h` on `static_assert(sizeof(MaskT) == 8)`.
- **Root Cause:** Although RDNA3 `gfx1100` executes in **Wave32** mode, ROCm 7.2.1's HIP warp-sync intrinsics (`__shfl_xor_sync`, `__all_sync`) require a **64-bit mask (`uint64_t`)** rather than CUDA's 32-bit `0xffffffff` literal.
- **Fix:** Replace literal `0xffffffff` mask calls with `ggml.cpp`'s cross-platform helpers `ggml_cuda_shfl_xor(..., 32)` / `ggml_cuda_all(...)` (or explicit `uint64_t` masks in standalone HIP kernels), captured in [`patches/construct-llama-hive-hip-gfx1100.patch`](../patches/construct-llama-hive-hip-gfx1100.patch) and [`patches/ikv-wht-hip-gfx1100.patch`](../patches/ikv-wht-hip-gfx1100.patch).

### LL-07 Silent HIP fallbacks when porting CUDA patches 0003 to 0005

- **Symptom:** The first compiled HIP build ran without errors, yet fused relative-position FlashAttention and GQA-3 `Q4_0` KV acceleration were silently bypassed.
- **Root Cause:** Two guards in upstream CUDA patches assumed NVIDIA naming/architecture checks:
  1. `inkling2_cuda_fa_rel_available()` checked `ggml_backend_reg_by_name("CUDA")` exclusively, skipping `"ROCm"`.
  2. `fattn.cu` patch `0005` placed GQA-3 (`ncols2=3` for `D=128`) only inside `if (turing_mma_available(cc))`.
- **Fix:** Accept `"ROCm"` alongside `"CUDA"` in `inkling2_cuda_fa_rel_available()`, and mirror the quantized-KV GQA-3 `ncols2=3` dispatch in the non-Turing / `amd_wmma_available` branch in `fattn.cu` ([`patches/construct-llama-hive-hip-gfx1100.patch`](../patches/construct-llama-hive-hip-gfx1100.patch)). In `ablation_hive_hip_stock_vs_patched.json`, patches `0001–0003` (`INKLING_FATTN_VEC_GQA3=0` in both arms) lifted `tg128 @ d=0` **`+42.6%`** over stock `1d3aad2fd` (`45.84 -> 65.37 tok/s`), and enabling the GQA-3 fix allowed `WHT-128 q4_0` (`Rung 3b`) to decode at `64.17 tok/s` alongside FP16 KV (`65.50 tok/s`).

### LL-08 Makdok use_far WMMA path rejects q4_0 keys

- **Symptom:** Passing `-ctk q4_0 -ctv q4_0` to Makdok's HIP binary falls back out of its fast RDNA3 FP16 WMMA attention path (`use_far()`) into slow dense attention (`ablation_bonus_256k_win.json` metadata note).
- **Root Cause:** In `Makdok/llama.cpp-inkling2-amd` `src/models/inkling2.cpp`, `use_far()`'s `type_ok` whitelist permits only `F16`, `BF16`, and `Q8_0` key caches.
- **Fix:** On **Makdok HIP**, always pair `-ctk q8_0 -ctv q4_0` with `INKLING2_FAR_Q8_HEADS=2` (`0.2744` historical `step0_mean_kl`, `256k` support). When strict **4-bit keys (`q4_0`)** are desired, use our **Hive HIP** build (`fidelity-hive`, [`results/ablation_wht128_matched_iq4nl_requant_win.json`](../results/ablation_wht128_matched_iq4nl_requant_win.json)), whose `fattn-vec` GQA-3 + Rademacher `WHT-128` cuts matched-weight 10-prompt `step0_mean_kl` from `0.5122` to **`0.3886`** (`-24.1%`) with `0` prose loops.

### LL-09 hipGraph ON vs pipelined is workload-dependent on Windows gfx1100

- **Symptom:** Setting `GGML_CUDA_DISABLE_GRAPHS=1` (`INK_GRAPH=0`) gave a large boost on `dave-9000ish`'s Linux `gfx1031` setup, raising the question of whether Windows `gfx1100` behaves identically.
- **Hidden Env-Toggle Bug Caught in Code Review (`IMP-01`):** Upstream `ggml/src/ggml-cuda/graph.cuh:66` uses `(getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr)`. That checks key *existence*, not value — so our v1 run setting `GGML_CUDA_DISABLE_GRAPHS="0"` (`results/ablation_rdna3_tunables_win.json`) actually ran with graphs disabled in both arms!
- **Controlled v2 Evidence (`GGML_CUDA_DISABLE_GRAPHS` unset vs `=1`, [`results/ablation_rdna3_tunables_v2_win.json`](../results/ablation_rdna3_tunables_v2_win.json)):**
  - On **Makdok**, pipelined (`DISABLE_GRAPHS=1`) still leads single-stream decode **`+3.40%`** at `d=0` (`108.55` vs `104.98 tok/s`), `4k` (`101.80` vs `101.16`), and `16k` (`98.81` vs `97.27`), while true `hipGraph` ON (unset) wins `pp512` (`4,214.06` vs `4,086.43`) and `B=8` batching (`365.82` vs `363.49`).
  - On **Hive HIP** (with all live `WHT-128` + `GQA-3` variables explicitly active), true ON and OFF were essentially tied across depths (`65.74` vs `65.80` at `d=0`, `62.65` vs `62.41` at `4k`, `61.01` vs `61.00` at `16k`).
- **Rule:** To truly enable graphs, **unset** `GGML_CUDA_DISABLE_GRAPHS` cleanly (handled automatically via `PresetSpec.enable_graphs` in [`scripts/serve_inkling.py`](../scripts/serve_inkling.py)). Keep `enable_graphs=False` for single-stream Makdok presets and `enable_graphs=True` for batched `swarm`. Also note v2 `INKLING2_LAST_ROWS=16` vs `0` was within noise on `pp512`/`pp2048`/`pp4096` (`4,460.26` vs `4,447.83` at `pp2048`).

### LL-10 Windows ROCm SDK PATH vcvars64 mt.exe and MSVC cmath guard

- **Symptoms & Fixes:**
  1. **Missing HIP DLLs at runtime:** Running `llama-bench.exe`, `llama-server.exe`, `gguf_stream_requant_multi.exe`, `ikv_wht_cli.exe`, or `kv_arena_cli.exe` without `work/rocm-sdk/bin` on `PATH` fails to resolve `amdhip64_7.dll` / `rocblas.dll`. Always prepend `$env:PATH = "$PWD\work\rocm-sdk\bin;" + $env:PATH`.
  2. **Incremental Ninja rebuild fails (`lld-link: unable to find mt.exe`):** Running bare `cmake --build` from an uninitialized shell fails during manifest embedding. Run builds from a `vcvars64.bat` environment (`cmd /c scripts\build-llama-hip-win.cmd` or the generated configure wrapper).
  3. **MSVC `>= 14.51` `<cmath>` host/device ambiguity:** Newer MSVC STL headers cause `__gnu_cxx` / `std::float16_t` overload ambiguities in `hipcc` / Clang; keep the `<cmath>` guard documented in [`patches/README.md`](../patches/README.md) applied inside the local ROCm SDK headers when compiling from source.

---

## Category C — Inkling-2-Mini GGUF Layout, Quantization & Quality Gates

### LL-11 ffn_down_exps ne0 1152 is 32-aligned not 256-aligned

- **Symptom:** Attempting to stream-requantize `blk.*.ffn_down_exps.weight` with K-quants (`q4_K`, `q6_K`) triggers a block-alignment assertion in `gguf_stream_requant_multi`.
- **Root Cause:** Inkling-2-Mini's MoE intermediate width is `1152`. Because `1152 % 32 == 0` while **`1152 % 256 == 128`**, 256-element super-block types (`Q4_K`, `Q6_K`) cannot represent `ffn_down_exps.weight`. Meanwhile `ffn_gate_up_exps`, `token_embd`, and `output` have `ne0 = 2304` (`2304 % 256 == 0`), so K-quants work on them cleanly.
- **Fix:** Always target `ffn_down_exps` with **`iq4_nl`** / `q4_0` / `q8_0` (`blck_size = 32`), and reserve `q4_K` / `q6_K` for `ffn_gate_up_exps`, `token_embd`, and `output` (used in both [`results/ablation_makdok_requant_win.json`](../results/ablation_makdok_requant_win.json) to save `1,078.97 MiB` and Rung 4a to save `~2.0 GiB`).

### LL-12 GGUF schema split between inkling2 and inkling2_loop

- **Symptom:** Assuming Makdok's native `NVFP4` GGUF and upstream `llama.cpp` `IQ4_NL` / `Q4_K_M` GGUFs share identical tensor counts or metadata fails at load or conversion.
- **Root Cause:** Makdok's `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` carries `general.architecture = inkling2` (`734` tensors) with native `NVFP4` (`GGML_TYPE_NVFP4 = type 40`) in `blk.0..19`, whereas upstream PR checkpoints use `inkling2_loop` (`744` tensors).
- **Fix:** Keep Makdok checkpoints on Makdok HIP and `inkling2_loop` checkpoints on Hive HIP / upstream `llama.cpp`. When shrinking Makdok GGUFs via `gguf_stream_requant_multi`, leave `blk.0..19` and `output.weight` untouched in native `NVFP4`/`Q6_K` and compress only outer coda/embedding tensors (`blk.20..23` + `token_embd`, [`results/ablation_makdok_requant_win.json`](../results/ablation_makdok_requant_win.json)).

### LL-13 Unselective 10-SWA KV drop fails parity and triggers prose looping

- **Symptom:** A community-inspired hypothesis (`INKLING2_SWA_DROP_N=10`: skipping KV writes/attention in the first 10 SWA layers to speed decode and save memory) looked promising on superficial microbenchmarks — boosting `tg128 @ 4k` from `90.86` to `99.95 tok/s` and still passing `3/3` `8k` needle checks — yet produced visibly broken long-form output.
- **Root Cause & Verification ([`results/ablation_iska_swa_drop_win.json`](../results/ablation_iska_swa_drop_win.json)):** Running the full 4-tier gate immediately caught catastrophic degradation:
  - `T1a` greedy token match collapsed from `136/320` (`42.5%`) to **`28/320` (`8.75%`)**, diverging at step `0.0` mean with **`step0_mean_kl = 7.947`** (vs `0.274` baseline).
  - `T1c` 1,024-token prose devolved into severe repetition loops (**`exact_dup8 = 89`**, **`near_dup8 = 106`**, vs `0` / `0` baseline).
- **Fix & Principle:** We reverted `INKLING2_SWA_DROP_N` cleanly and rejected the optimization. **Never accept a throughput win based only on `llama-bench` + needle checks** — always enforce `T1a` `step0_mean_kl` and `T1c` `exact_dup8`/`near_dup8 == 0`.

### LL-14 Judge quantization fidelity with prefix-locked step0_mean_kl

- **Symptom:** Measuring full-sequence autoregressive top-20 KL across 32 greedy steps yields misleadingly huge values (`mean_kl = 12.75–13.62` nats on `Rung 0.5a`, `Rung 5a`, `Rung 6`) even when output quality, needle recall, and coherence are high. In addition, special tokens whose surface text decodes as `""` (e.g., ID `200010` vs `200008`) collided when `bench/metrics.py` keyed probability maps by surface `token` strings (`BEN-01`).
- **Root Cause:** Once greedy decoding picks a valid near-tie alternative around step ~12 (e.g., phrasing variation), all subsequent steps compare logprobs conditioned on **diverged prefixes**, inflating sequence-averaged KL to `10–15` nats regardless of real model fidelity; and keying by empty surface strings merges distinct special token IDs into the same bucket.
- **Fix:** Key both greedy equality and top-K KL probability support by **stable token IDs** (`v2_token_id_topk_surrogate` in [`bench/metrics.py`](../bench/metrics.py)) and always evaluate against a **matched-weight FP16-KV reference** (`BEN-03`, saving full `t1a_trace.json`). In the matched-weight `IQ4_NL-requant` A/B ([`results/ablation_wht128_matched_iq4nl_requant_win.json`](../results/ablation_wht128_matched_iq4nl_requant_win.json)), Rademacher `WHT-128` cuts `step0_mean_kl` by `-24.1%` (`0.5122 -> 0.3886`, max `2.3106 -> 1.0796`), whereas broken `drop=10` spikes `step0_mean_kl` to `7.947`.

---

## Category D — Harness, CLI & Cartridge Tooling

### LL-15 kv_arena_cli reserves seq 1 as scratch requiring n-seq-max 3

- **Symptom:** Running `kv_arena_cli` with `--n-seq-max 2` immediately aborts with `rc=1` and `seq is the reserved scratch sequence`.
- **Root Cause:** Upstream `kv_arena` uses sequence slot `1` internally as a staging/scratch sequence during zero-RoPE KV swaps.
- **Fix:** Always launch `kv_arena_cli` with **`--n-seq-max 3`** or higher (handled automatically in [`bench/run_hive_cartridges.py`](../bench/run_hive_cartridges.py)).

### LL-16 PowerShell argparse flag escaping and DSpark draft KV matching

- **Symptoms & Fixes:**
  1. **`-b` flag parsing collision:** Passing `--server-extra-arg -b` in PowerShell causes Python `argparse` to treat `-b` as a top-level flag instead of a forwarded server argument. Always use the equals form: **`--server-extra-arg=-b --server-extra-arg=2048`**.
  2. **DSpark speculative draft KV alignment:** Pairing `dspark-Inkling-2-Mini-Q8_0_Old.gguf` with quantized target KV without matching `-ctkd`/`-ctvd` (and capping draft context around `32k` with `--backend-sampling`) risks mismatch or excess VRAM growth (`384 MiB` model + linear draft KV, unlike `DFlash2-Mix`'s `O(1)` `~12 MiB` draft KV).

### LL-17 PEP 668 virtualenv isolation and mandatory visual chart inspection

- **Symptoms & Fixes:**
  1. **System Python PEP 668 error:** Running global `pip install matplotlib` on Python 3.14 fails with externally-managed environment protections. Always install visualization/scientific packages into the gitignored virtualenv **`work/rocm-venv`** (`uv venv work/rocm-venv && uv pip install --python work/rocm-venv/Scripts/python.exe matplotlib numpy`).
  2. **Uninspected Matplotlib exports clip labels:** Initial chart renders clipped the `decode_ladder.png` title, collided with annotation arrows on `context_depth_curve.png`, and crowded y-labels on `kv_fidelity_vs_vram.png`. Always inspect every regenerated PNG directly after tweaking `subplots_adjust`, `xlim`, or annotation coordinates in [`bench/plot_charts.py`](../bench/plot_charts.py).
