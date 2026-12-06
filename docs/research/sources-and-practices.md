# Sources, Technical Practices & RX 7900 XTX Porting Reference

Consolidated from the Bluesky crawl ([`bsky-crawl.md`](bsky-crawl.md)), `famelos.com`, `eriskii.net`, GitHub repositories/PRs, HuggingFace model listings, and local machine inspection (`2026-12-05`).

---

## 1. External Resources & Repositories

### Writeups & Reports
| Resource | URL | Scope |
|---|---|---|
| **Inkling Hive Writeup (Target Thread)** | <https://famelos.com/inkling-hive/inkling-hive-complete.html> | President Goku's full RTX 3090 Ti report: 12 optimization families, benchmarks, methods, traps, failed runs (`E55`/`E56`), replication steps |
| **Eris `.ikv` & Sparse Paging** | <https://eriskii.net/research/inkling-ikv> | Zero-RoPE `.ikv` pre-compiled cartridges, `WHT-KV4` (8.25 KiB/tok) & `WHT-K3V2` (5.25 KiB/tok), `DC_mean` sink fold, 8-tok BOS strip, 2-bit sketches, 10M-tok needle tests |
| **Eris Inkling Turbo (v2)** | <https://eriskii.net/research/inkling-turbo> | Zero-sync `DSpark` speculative decoding (`AcceptPolicy::exact`), QuaRot WHT32 `dnQ4`, WS3P stage pruning (`renorm_damp = 50%`), `LoopCD`, `Plato's Key`, Layer-17 effort circuit |

### Track A — `llama.cpp` + `construct-llama-hive` (Apache-2.0)
| Repo / Path | URL | Notes |
|---|---|---|
| **`godspede/construct-llama-hive`** | <https://github.com/godspede/construct-llama-hive> | Public snapshot `866720c` (`2026-12-01`). Contains `patches/0001`–`0005`, `src/kv_arena`, `src/ikv_wht/wht_kernels.cu`, `src/hive_engine` (`gguf_stream_requant.cpp`, `gguf_stream_requant_multi.cpp`, `state_swap_cli.cpp`), `hive/` (Python + 15-tool `hive.mcp_server`), `bench/verify_*.py`, `results/*.json`, and `docs/whitepapers/` |
| **Base `llama.cpp` commit** | <https://github.com/ggml-org/llama.cpp> | Patches `0001`–`0005` apply in order on commit `e4f5168` |

*(Note: President Goku's Dec 3–4 thread updates reporting ~150–164 tok/s and 448k–1M context with `~Q5`/`~Q6` are newer than the `866720c` snapshot and are not yet published in `construct-llama-hive` as of `2026-12-05`.)*

### Track B — `erisinky` + Multi-Backend CUDA/ROCm (GPL-3.0)
| Repo / PR / Branch | URL | Notes |
|---|---|---|
| **`Eriskii/erisinky`** | <https://github.com/Eriskii/erisinky> | Upstream Rust + Metal inference engine (`main` at `41f3bd6`, v0.2.1) |
| **`Eriskii/inkling-ikv`** | <https://github.com/Eriskii/inkling-ikv> | Pre-compiled `.ikv` cartridge CLI, multi-file stitching, and server |
| **Multi-backend PR (`Eriskii/erisinky#12`)** | <https://github.com/Eriskii/erisinky/pull/12> | Draft PR from `jakemannix:multi-backend` adding Apple M1–M4 + macOS 15 + compressed models (`#8`), session forks (`#9`), `msl2c` MSL-to-C++ runtime translator, CUDA, and AMD ROCm/HIP (`dave-9000ish`) |
| **Companion `inkling-ikv` PR (`#5`)** | <https://github.com/Eriskii/inkling-ikv/pull/5> | Multi-backend & server support in `inkling-ikv` |
| **`jakemannix/erisinky`** | <https://github.com/jakemannix/erisinky/tree/multi-backend> <br> <https://github.com/jakemannix/erisinky/tree/feat/m1-m4-and-compressed-models> | `multi-backend` contains `docs/cuda_rocm_port.md`, `docs/multi_backend_changes.md`, and merged ROCm PRs `#8` and `#10` by `dave-9000ish` (`2026-12-04`) |
| **`dave-9000ish/inkling-lab`** | <https://github.com/dave-9000ish/inkling-lab> | AMD ROCm contributor's helper scripts (`start-inkling-compressed.sh`, `chat.sh`, `ikv/`, `docs/`) |

### Models & GGUFs on HuggingFace
| Repo | URL | Available Files / Role |
|---|---|---|
| **`thinkingmachines/Inkling-2-Mini`** | <https://huggingface.co/thinkingmachines/Inkling-2-Mini> | Upstream weights (Apache-2.0): 26.4B total / 3.8B active MoE (24 layers × 128 experts, Top-8, layers 6–17 looped 3× = 48 effective passes; 40 SWA-1024 + 8 Global NoPE passes) |
| **`ggml-org/Inkling-2-Mini-GGUF`** | <https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF> | `Inkling-2-Mini-IQ4_NL.gguf` (primary `construct-llama-hive` target), plus `BF16`, `Q8_0`, `NVFP4`, `imatrix.gguf`, `mmproj-*` |
| **`jakemannix/Inkling-2-Mini-Compressed-GGUF`** | <https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF> | `Inkling-2-Mini-96E-FF1024-Healed-imatrix-Q3_K.gguf`, `FF1024-Healed-imatrix-Q2_K`/`Q3_K`, `FF1024-Q2_K-v2`/`Q3_K-v2`, `FF1024-QAD-Q2_K`, `FF1024-ZS-imatrix-Q2_K`/`Q3_K` |

### Referenced Research Papers
- **KVCOMM** (NeurIPS 2025): <https://arxiv.org/abs/2510.12872>
- **TokenDance** (Apr 2026): <https://arxiv.org/abs/2604.03143>
- **QuaRot** (NeurIPS 2024): <https://arxiv.org/abs/2404.00456>
- **Exact Rejection Sampling** (Leviathan et al., ICML 2023): <https://arxiv.org/abs/2211.17192>
- **Decoupled $k_1/k_2$ MoE Renormalization** (Chen & Yao, 2026): <https://arxiv.org/abs/2609.04575>
- **EARS** (tested & rejected for prose loops): <https://arxiv.org/abs/2512.13194>
- **SpecMoE** (cross-token budgets broke batch invariance): <https://arxiv.org/abs/2604.10152>

---

## 2. Track A Practices: `construct-llama-hive` (12 Optimization Families)

> **Important methodological caveat from `famelos.com`:** Each optimization family below was measured individually in its own configuration, **not** as one integrated end-to-end run. Live attention still stores `Q4_0` (`9.00 KiB/tok`); `WHT-KV4` (`8.25 KiB/tok`) is an offline/storage codec, and the `3.12M` page store benchmark used synthetic content-hashed pages.

### Headline Measurements (RTX 3090 Ti, 24 GB, Windows)
| Family | Headline Measurement | Configuration |
|---|---|---|
| **Decode kernels + re-quantization** | `92.58 tok/s` (`B=1`, 4k) vs `56.5 tok/s` stock `llama.cpp` | All-GPU, 4k ctx, 1 stream (`7,319 -> 2,617` CUDA launches/tok) |
| **Long-context `fattn-vec` (`0005`)** | `64.00 tok/s` @ `124,742` ctx (vs `31.61 tok/s` stock `fattn-vec`); `43.87 tok/s` @ `416,582` ctx (vs `13.25 tok/s`) | Shipped `IQ4_NL`, all-GPU, `B=1`, `GGML_CUDA_INKLING_EXACT_ATTNRES=1`, `INKLING_KV_TYPE_SWA=f16`, global `Q4_0` + Rademacher WHT |
| **All-GPU multi-stream context** | `65.91 tok/s` summed over 4 streams @ 448k (90% full), `22,687 MiB` peak | 448k all-GPU (`cold=0`), re-quantized GGUF |
| **Offloaded context (Phase-3)** | `1,100.02 tok/s` prefill, `36.4 tok/s` decode @ 524k (`Q8_0`-first CPU placement) | 4 `Q8_0` layers on CPU (`0–5` & `18–23` saved `5,220 MiB` vs `0–11`) |
| **Live KV precision** | Logit KL `4.49e-03` (SWA FP16 + global Q4_0) vs `1.53e-02` (all Q4_0) | Bit-exact engine, fixed prompt set |
| **Offline `WHT-KV4` codec** | Logit KL `0.001543` vs `0.010482` (`Q4_0`) at `8.25 KiB/tok` (`8,448 B/tok`) | 2,048 captured tokens (`M10`), includes $1/\sqrt{d_k}$ scaling |
| **Staged DRAM / NVMe restore (`M9`)** | `67.79 ms` (DRAM) vs `701.63 ms` (NVMe) for 100k tokens | 524k offloaded engine, `Q4_0` cartridges, paged DRAM + pinned staging ring |
| **Pinned hot-swap** | `69.8 ms` to restore a full 128k slot (`59.2 ms` to park; `129 ms` round trip) | Hot-swap CLI, 1 populated 128k slot |
| **Two-tier warm pool (`M10`)** | `3,121,472` warm tokens (`762,496` Tier-1 DRAM `6,143.2 MiB` + `2,358,976` Tier-2 NVMe `19,005.4 MiB`; `8,194 MiB` RSS) | Host-only synthetic 64-tok pages + `26.25 MiB` SWA tail per session |
| **2-bit page sketch scan** | `0.352 ms` @ 256k, `1.353 ms` @ 1M (8,192 × 128-tok pages) | CUDA kernel (`src/ikv_wht/wht_kernels.cu`) |
| **Scheduler / tool-yield (`M12`)** | Yields GPU cells in `25.93 ms`, swaps back from DRAM in `6.84 ms` | Elastic scheduler run |
| **KV infill (`M14`)** | `100,130` pre-encoded tokens injected from DRAM in `205.35 ms` vs `350.9 s` cold prefill | Infill run |
| **Systems traps** | Page eviction `84,836.4 ms -> 10.71 ms` (`7,924×`) | Batch sort instead of per-victim scan |

### `llama.cpp` Patch Stack (`e4f5168`, LF line endings)
Apply in strict order with `core.autocrlf=false`:
1. `0001-cuda-graph-multi-shape-key.patch` — Graph cache key includes token & node counts + `ggml_backend_cuda_graph_counters` (`GGML_CUDA_GRAPH_OPT=1`, `GGML_CUDA_GRAPH_CHUNK_SIZE=0`).
2. `0002-batch-kernel-parity-optin.patch` — Opt-in switches in `mmq-few.cu`, `mmvf.cu`, `mmvq.cu` (`GGML_CUDA_DISABLE_MMQ_FEW`, `GGML_CUDA_MMVF_UP_TO_8`, `GGML_CUDA_FORCE_MMVQ_MOE`).
3. `0003-inkling2-cuda-fusions-and-graph-opt.patch` — Adds `inkling-fuse.cuh` and `inkling-wht.cuh`; 10 op fusions (`GGML_CUDA_INKLING_FUSE_MASK=0x3FF`: `0x001` L2 norm+clip, `0x002` SiTU GLU, `0x004` loop-control blend, `0x008` add+scale, `0x010` arange/scale/i32 copy, `0x020` dual RMS norm+concat, `0x040` AttnRes mix, `0x080` MoE weight norm+scale, `0x100` static 4-tap conv, `0x200` dynamic 4-tap conv) plus Phase-2/Phase-3 graph optimizations.
4. `0004-rademacher-live-wht128.patch` — Adds SplitMix64 Rademacher signing ($T(x) = D H D x$) to `__inkling_wht128__` (`INKLING_LIVE_WHT_RADEMACHER=1`) to remove the unsigned Sylvester row-0 DC spike.
5. `0005-fattn-vec-gqa3-and-warp-skip.patch` — In `fattn-vec.cuh` / `fattn.cu`: 32× mask/rel-pos hoist, warp `-inf` tile skip, and `GQA_MODE` (`ncols2=3` for `D=128`, `gqa_ratio % 3 == 0`).

### Key Parity / Long-Context Environment Variables
```sh
GGML_CUDA_GRAPH_OPT=1
GGML_CUDA_GRAPH_CHUNK_SIZE=0
GGML_CUDA_INKLING_EXACT_ATTNRES=1
INKLING_KV_TYPE_SWA=f16
INKLING_LIVE_WHT_KV=global
INKLING_LIVE_WHT_RADEMACHER=1
INKLING_FATTN_VEC_GQA3=1
INKLING_FATTN_VEC_GQA3_MAX_B=1
```

### Verification Commands in `construct-llama-hive`
- CPU-only unit checks (no GPU/weights needed):
  - `python -m pytest -q tests`
  - `python bench/verify_m9_staged_dram_ikv.py --unit-only`
  - `python bench/verify_m10_wht_3m_pool.py --unit-only`
- Native CUDA tools & full GPU verifiers (expect `16/16` and `20/20`):
  - `src\kv_arena\build.cmd cuda` and `src\ikv_wht\build.cmd cuda`
  - `python bench/verify_m9_staged_dram_ikv.py`
  - `python bench/verify_m10_wht_3m_pool.py`
- Streaming GGUF re-quantizer: `src/hive_engine/gguf_stream_requant_multi.cpp` (frees `~2.00 GiB` VRAM on `IQ4_NL` by re-quantizing `Q8_0` tensors).

---

## 3. Track B Practices: `erisinky` + AMD ROCm/HIP (`dave-9000ish` & `jakemannix`)

### How the ROCm/HIP Port Works
- Metal Shading Language kernels remain the single source of truth; `src/msl2c.rs` translates `.metal` -> C++ at startup and compiles via `hiprtc` against `libamdhip64.so` (ROCm 5.7+; tested on ROCm 7.2 and 7.13), caching binaries in `~/.cache/inkling/kernels/`.
- Runtime controls: `INK_BACKEND=hip`, `INK_VRAM=GB`, `-c N`, `INK_CHUNK=1024`, `INK_HIP=/path/to/libamdhip64.so`, `INK_GRAPH=1` (opt-in `hipGraph`), `INK_GPU_DEBUG=1`.

### Real-Hardware AMD Benchmarks (`dave-9000ish`, RX 6750 XT `gfx1031`, 12 GB eGPU, ROCm 7.13)
| Benchmark / Model | Initial PR #8 | PR #10 (`3b4ef2c`) | `llama.cpp` ROCm (`ncmoe=0`) |
|---|---:|---:|---:|
| `inkling gpu-selftest` | 14/14 PASS | **14/14 PASS** | — |
| `check-tokens` (`FF1024-Q2_K`) | 39/39 | **39/39** (`747.2 ms`) | reference |
| `bench-mm` (`1024×2048×2304`) | `21.96 ms` (`0.44 TFLOPS`) | **`2.69 ms` (`3.59 TFLOPS`, CPU check ok)** | — |
| `FF1024-Healed-Q2_K` prefill (`2,394 tok`) | `32.0 tok/s` | **`259.2 tok/s`** | `291.1 tok/s` (`pp2048`) |
| `FF1024-Healed-Q2_K` decode (`run` / `bench --slow`) | `14.42 / 24.04 tok/s` | **`78.35 / 89.56 tok/s`** | `56.3 tok/s` (`tg64`) |
| `96E-FF1024-Q3_K` prefill (`2,394 tok`) | `31.1 tok/s` | **`253.7 tok/s`** | `416.1 tok/s` (`pp2048`) |
| `96E-FF1024-Q3_K` decode (`run` / `bench --slow`) | `13.65 / 26.02 tok/s` | **`59.75 / 65.93 tok/s`** | `53.1 tok/s` (`tg128`) |

### Crucial AMD ROCm Engineering Lessons from `dave-9000ish` (`PR #10`)
1. **Non-XNACK VRAM allocation:** On consumer RDNA GPUs where `hipDeviceAttributeConcurrentManagedAccess == 0`, `hipMallocManaged` + prefetch left `0 MiB` in VRAM. Switching `BufKind::Shared` to explicit `hipMalloc` GDDR6 VRAM + a lazy host shadow flushed before `submit()` lifted `bench-launch` ~40–45× and decode from `24 -> 78–89 tok/s`.
2. **Zero-spill `fdot2` prefill GEMM:** Packing `_Float16` pairs with `__builtin_amdgcn_fdot2` (and `fmaf` fallback) + 128-bit vector loads (`ext_vector_type(4)`) + `#pragma unroll 1` eliminated 37 VGPR spills (`0` spills, `93` VGPRs) and jumped `bench-mm` from `0.44 -> 3.59 TFLOPS`.
3. **`hipGraph` vs pipelined launches:** `HipKernelNodeParams` ABI order is `(block, extra, func, grid, params, shared)`. On ROCm 7.13 `gfx1031`, pipelined launches (`INK_GRAPH=0`: `89.56 tok/s`) actually beat `hipGraph` (`INK_GRAPH=1`: `86.20 tok/s`).
4. **Bit-exact FMA parity:** Clang's default intra-statement FMA contraction caused 1-ULP drift vs CPU `ikv.rs` in `k_ikv4_to_wht_compress` and `k_ikv4_swa_to_fp16`; wrapping with `#pragma clang fp contract(off)` (`ink_mul_add_nofma`) restored 100% hash parity.

### Algorithmic Innovations from `eriskii.net/research/inkling-turbo`
- **Lossless `DSpark` speculative decoding:** Exact rejection sampling (`AcceptPolicy::exact`, `arXiv:2211.17192`) + `DualSamDrafter` + `AdaptiveK` (`K=3..6`).
- **Variance-preserving MoE pruning (`WS3P`, `renorm_damp = 50%`):** Geometric-mean denominator $\sqrt{W_{\text{kept}} \cdot W_{\text{ref}}}$ with $k_2 = 8$ keeps pruned FFN variance at $1.00\times$ with zero loops; per-token cumulative mass preserves `T=1 == T=8` batch invariance.
- **QuaRot Block-32 Hadamard + `dnQ4`:** Rotates all 24 `moe_down` matrices at startup (`FF=1152 = 36×32`).

---

## 4. Systems Traps & Known Failed Approaches (Avoid Repeating)

1. **Windows WDDM page-locked memory traps (`E55`):** Large pinned host pools count against GPU VRAM on Windows (peaked at `22,647 MiB` and broke parity). Keep the large pool in **pageable DRAM** behind a small **pinned staging ring**.
2. **WHT-KV4 scaling & sink scope (`E56`):** Omitting $1/\sqrt{d_k}$ or applying `DC_mean` outside the 8 global passes degraded logit KL (`0.14458` / `0.31466`) compared to `Q4_0` (`0.07852`). Correcting both brought KL to `0.001543`.
3. **Altering loop pass count:** Running Inkling's core 2× or 4× instead of 3× broke quality (`KL 0.525` and `0.236` respectively).
4. **Naive suffix speculation / relaxed acceptance:** Suffix speculation alone slowed decode (`0.898×`, 16.7% accept, 28 mismatches). Relaxed speculative acceptance (`min_p`, `typical`, `EARS`) caused absorbing prose repetition loops on 3,000-word generation — only exact rejection sampling remained loop-free.
5. **Naive layer offload order:** Offloading layers `0–11` used `5,220 MiB` more VRAM and ran slower (`27.27 tok/s`) than offloading `Q8_0`-heavy outer layers `0–5` & `18–23` (`32.06 tok/s`).

---

## 5. RX 7900 XTX (`gfx1100`) Porting Notes

- **Hardware parity:** The RX 7900 XTX (`gfx1100`, RDNA3, 24 GB GDDR6, ~960 GB/s) closely matches the RTX 3090 Ti's 24 GB VRAM and 1,008 GB/s memory bandwidth, and runs **wave32** natively (matching warp-32 assumptions in `inkling-wht.cuh` and `fattn-vec.cuh` cleanly once CUDA warp intrinsics/shuffles are mapped to HIP equivalents).
- **Build & runtime options on this Windows 11 host:**
  - **Option A — Native Windows HIP SDK (`-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100`):** Directly tests Windows WDDM behavior (including `construct-llama-hive`'s staging-ring workaround) and keeps everything native, but requires porting `construct-llama-hive` CUDA patches (`inkling-fuse.cuh`, `inkling-wht.cuh`, `fattn-vec.cuh`, `wht_kernels.cu`, `kv_arena`) to HIP and installing AMD HIP SDK + MSVC/Ninja/CMake.
  - **Option B — WSL2 Ubuntu + ROCm:** Lets us build and run `jakemannix/erisinky` (`multi-backend`) immediately on `gfx1100` using Linux `libamdhip64.so` + `hiprtc` (since `erisinky` targets Linux `.so` loading) and also run `llama.cpp` ROCm without Windows WDDM overhead.
- **Storage layout reminder:** Place downloaded GGUFs (`~15–16 GiB`), `llama.cpp` / `erisinky` build artifacts, and any `19 GiB` Tier-2 NVMe pool files on `C:` (`228 GB` free) or `F:` (`132 GB` free), keeping `E:` (`42.3 GB` free) clean.

---

## 6. `inklab` Context, `Makdok/llama.cpp-inkling2-amd` & Cartridges Evaluation (`2026-12-06`)

### `Makdok/llama.cpp-inkling2-amd` (`inkling2-amd` branch)
Discovered via `inklab`'s research notebook (`S25`): <https://github.com/Makdok/llama.cpp-inkling2-amd> (pushed `2026-11-24`, `inkling2-amd` branch) — an AMD RDNA3 (`gfx1100`) `llama.cpp` fork targeting Inkling-2-Mini on a 24 GB RX 7900 XTX (`~3,000 tok/s` prefill, `~110 tok/s` decode, up to `262,144` ctx claimed):
- `255dc78` / `4c4f621`: Far mode of `FLASH_ATTN_EXT_BANDED` on the HIP WMMA flash-attention kernel + Inkling-2 attention with device-built masks.
- `4508a9b`: Fused kernels for the small-op patterns of Inkling 2 (`ggml-cuda`/HIP).
- `250ca7f`: Cheaper DSpark drafting for Inkling 2.
- `5da3964` / `5ca79e3`: Staged input uploads on ROCm, no GPU wait before a CPU split, and device compute-buffer headroom in `ggml-alloc`.
- `73e0d6b` / `f105a11`: Multi-slot Inkling 2 conversations + optional prompt-cache save when a slot would lose a long tail.

### `inklab` Windows HIP Findings (`docs/eris-radeon-reproduction.md`)
- `INK_KERNEL_FLAGS=-ffp-contract=off` eliminates the `1e-7` FMA rounding discrepancy in `erisinky`'s `gpu-selftest` (`12/12 PASS` instead of `11/12` on `tensor matmul (simdgroup)`).
- `INK_VRAM=18` and `INK_CHUNK=64` prevent `erisinky` from over-allocating its `xpool` budget over an active Windows desktop VRAM reservation (avoiding WDDM Shared GPU Memory paging).

### Cartridges Evaluation (Is It Worth Pursuing?)
`inklab` (`E00`–`E16`) separates two distinct forms of reusable neural state:
1. **Zero-RoPE KV Cartridges (`.ikv` / `WHT-KV4` / `kv_arena` / slot tail cache):** **High priority & immediately worthwhile.** Because Inkling-2-Mini's 8 global layers lack RoPE (and 40 layers are 1,024-tok sliding windows), pre-compiled file/session KV cartridges (`8.25 KiB/tok` in `WHT-KV4` + `26.25 MiB` SWA tail) can be parked in DRAM/NVMe and injected in `<100 ms` vs. `4–21+ s` cold prefill at `8k–32k+` (with `5.58x` lower KL than `Q4_0` reported by `construct-llama-hive`).
2. **Recurrent Hidden-State / Activation Writeback (`inklab` Phase 3–4, `Plato's Key`):** `inklab` verified bit-exact state capture/writeback at recurrent boundaries (`l_out-35` / `L17`), showing loop states are steerable, though cross-session fact transfer via hidden states remains exploratory research rather than a turnkey inference speedup. Our effort prioritizes **KV cartridges** + `llama.cpp` slot/arena caching.

