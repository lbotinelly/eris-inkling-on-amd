# Community Optimization Sweep — Inkling-2-Mini (Web, GitHub & Bluesky Status)

- **Compiled:** `2026-12-06`
- **Scope:** Follow-up global sweep beyond our baseline crawl ([`bsky-crawl.md`](bsky-crawl.md) and [`sources-and-practices.md`](sources-and-practices.md)) to identify additional community optimization tricks, flags, drafters, KV compression methods, and AMD ROCm/HIP practices.

---

## 1. Authenticated Bluesky Global Sweep (`2026-12-06` via `ghostlight`)

- **Method:** Queried `https://bsky.app/search` inside the user's authenticated Chromium session via `ghostlight` MCP across `Inkling-2-Mini`, `inkling rocm`, `inkling amd`, `inkling dflash`, `inkling dspark`, `inkling cartridge`, and `inkling ikv` (`inkling2 rocm` returned 0 results), plus inspected `@presidentgoku.bsky.social`, `@iskamag.com`, and `@eriskii.net`.

### Newly Discovered Community Projects & Techniques (Observed `2026-12-06`)

| Author (`Handle`) | Repo / Reference | Platform / Scope | Key Observed Technique & Claims |
|---|---|---|---|
| **President Goku** (`@presidentgoku.bsky.social`, `7h` ago) | `famelos.com`: *Inkling 2 Mini on an RTX 3090 Ti: 169 tok/s, Loop-Aware ~Q6 Core, and 128K–1M MFlashKV v2* | Windows RTX 3090 Ti (`llama.cpp` CUDA) | **169.0 tok/s** bit-exact decode on `17.74 GiB` via `LoopQ6K-DownQ51-Core-RWHT128` (`0.00394` KL, `-64.9%` vs `IQ4_NL`) combining Eris's weight rotation (`RWHT128`) into weight quantization, **`DFlash2-Mix`**, and **`MFlashKV v2`** (`29.1 MiB 4-leader...`, `128K–1M` cartridges) |
| **Orual** (`@nonbinary.computer`) | <https://github.com/orual/inkspren> (`crates/inkspren-core/src/ikv/mod.rs`) | **AMD ROCm (`RX 9070 XT`)** + Apple Metal (Rust) | From-scratch ROCm/Metal runtime derived from `erisinky`; fast AMD ROCm decode, `.ikv` token prefix injection, behavior trees compiled to weights; also notes **`lucebox`** as fast AMD Inkling runtime |
| **Dave** (`@dave.9000ish.uk`) | <https://github.com/dave-9000ish/inkling-lab> (`ikv` dir) & `jakemannix/erisinky#8` | **AMD ROCm (`RX 6750 XT` Linux)** + `llama.cpp` | Eris `.ikv` cartridge workflow adapted for `llama.cpp` + Linux AMD ROCm; managed buffer prefetch + lazy kernel/event tuning on ROCm 7.13 |
| **Iska** (`@iskamag.com`, `3d` / `4h–7h` ago) | Bluesky research updates | Loop pruning & KV ablations | (1) **`loopcd dspark`**: reports skipping 6 layers (saving several hundred MB) with unchanged math (`"No new kernel needed"`); (2) **`10 SWA layers` KV removal** keeping `93/94` argmax (`4h` ago); (3) **4-bit KV improvement** reporting `KLD=0.0027`; (4) neuron edits reducing overthinking without a separate reasoning gate |
| **Josh Landau** (`@jslandau.cc`) | <https://github.com/alesha-pro/maya-inkling-mini> | RTX 3090 (`Maya v1.1.84`) | Reports `131 tok/s` plain / `231 tok/s` with `DSpark`, `GSQ-RCO + runtime --ablate`, `344K` context, image & tool support |
| **Ant Stanley** (`@iamstan.dev`, `4h` ago) | <https://github.com/antstanley/inky-lambda> (`docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md`) | Hand-fused Rust + CUDA (EC2/Lambda) | **`17M / 105 chunk` cartridge** RAM hot-loading experiments (`Neon`) |
| **Mei** (`@mei.computer`, `2d` ago) | <https://github.com/tijs/mei> (`Mei 0.23.0`) | macOS (`32 GB M1 Max`, `49K` ctx) | **Query-selected SSD KV paging**: summarizes cold KV pages on write and fetches highest-scoring SSD pages per query (`1.58 -> 4.73 tok/s` at `49K` `Q4`) |
| **Chris Patil** (`@donotgogently.bsky.social`, `3h` ago) | <https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning> | Apple M3 Max (`Strata v0.2.21`) | `v1.4` 8-bit trunk pack + 39 Metal kernel patches: `40.8 -> 73.8 tok/s` (`+81%`, 1 stream) and `+43% / +34% / +20%` batched decode at `2 / 4 / 8` |
| **Tima Kunayev** (`@dj.kz`) | <https://github.com/djkz/erisinky> & <https://github.com/djkz/inkling-ikv> | Apple Silicon (Rust + Metal) | Calling Python inside the thinking loop + variable loop counts for higher hard-problem accuracy |
| **Amy Tobey** (`@renice.bsky.social`) | <https://github.com/tobert/nagaya> | Multi-vendor (NVIDIA / **AMD** / Intel) | Exokernel GPU megakernel (`council v2` server) with built-in swarming, looping, and DGX Spark `inkling-2-mini` work |
| **Oskar** (`@austegard.com`) | Reply citing `@eriskii.net` | Apple M5 Max | Eris's **multi-lane** speculative decode (~`200 tok/s` typical, `600+` / `910 tok/s` peak) |
| **`llama.cpp v1.1.0`** (`@signalmatrixai.bsky.social`, `@machinamag.fr`) | Upstream `ggml-org/llama.cpp` | Cross-platform | Mainline Inkling-2 + DSpark/DFlash split plus `--target-bpw` auto per-tensor quantization sizing |

### Actionable Candidates Evaluated for RX 7900 XTX (`gfx1100`)

| Candidate Optimization | Status in `eris-inkling-on-amd` | Applicability / Next-Step Priority |
|---|---|---|
| Native RDNA3 WMMA + Inkling fusions (`Makdok`) | **Implemented & benchmarked (`Rung 2a–2d`, `5a–5b`)** | `111.18 tok/s` `B=1`, `4,435.64 tok/s` `pp2048` |
| Rademacher `WHT-128` live KV + `GQA-3` + `WHT-KV4` / `kv_arena` | **Implemented & benchmarked (`Rung 3b`, `4a`, `4b`)** | `step0_mean_kl = 0.2246`, `799.2×` DRAM load, `1.429 ms` HIP page scan |
| Streaming coda re-quant over native `NVFP4` GGUF | **Novel contribution shipped (`Rung 5a–5b`)** | `160k` zero-spill (`71.51 tok/s`), `131k` DSpark (`169.16 tok/s`) |
| **Iska's `loopcd dspark` 6-layer skip / `10 SWA` KV drop** | **New candidate (untested locally)** | **High ROI / Easy test:** Drops ~hundreds of MiB VRAM & SWA KV bandwidth without custom kernels |
| **Goku's `LoopQ6K-DownQ51-Core-RWHT128` + `MFlashKV v2` + `DFlash2-Mix`** | **New candidate (untested on HIP)** | **High ROI / Medium effort:** `RWHT128` weight rotation cuts weight quant KL `-64.9%`; `MFlashKV v2` extends `128K–1M` |
| **Orual's `inkspren` ROCm runtime (`orual/inkspren`) & `dave-9000ish/inkling-lab/ikv`** | **New AMD ROCm reference engines** | **Medium ROI:** Worth head-to-head Linux/WSL2 ROCm comparison against `Makdok` HIP (`111 / 174 / 376 tok/s`) |
| **`mei` query-selected SSD KV paging (`256k–1M+` spill)** | **Partially covered by `ikv_wht_cli` page scan (`1.43 ms`)** | **Medium ROI:** Pairing `ikv_wht_cli` top-page selection with live decode would unlock `>192k` without full WDDM VRAM residency |
| `chrispatil` M3 Metal tuning / `djkz` Metal / `antstanley` EC2 CUDA | **Out of scope (Metal / CUDA only)** | Useful algorithmic ideas, non-AMD kernels |

---

## 2. Public Web, GitHub & Local Artifact Sweep

### A. Mainline `llama.cpp` Loop-KV Optimization
- **Flag:** `LLAMA_INKLING_LAST_LOOP_KV=1`
- **Mechanism:** Shares/reuses KV across the 3 loop passes over layers `6–17`, preventing naive `3×` KV allocation growth inside loop-aware upstream `llama.cpp` branches.
- **Comparison vs our ports:** Both `Makdok/llama.cpp-inkling2-amd` and `construct-llama-hive` already keep KV allocation compact without needing naive 3× duplication, while Makdok additionally keeps high precision on critical far-context K heads via `INKLING2_FAR_Q8_HEADS=2`.

### B. Makdok RDNA3 (`gfx1100`) Fork Tunables (Inspected in `work/llama-makdok/src/models/inkling2.cpp`)
Direct inspection of Makdok's fork revealed several specialized runtime controls worth benchmarking on Windows WDDM:
- **Native `GGML_TYPE_NVFP4` (`type 40`) FP16 WMMA kernels** on layers `0..19` (`Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf`), keeping coda expert layers `20..23` at `Q5_K`/`Q8_0`.
- **`INKLING2_LAST_ROWS=n` (`n >= 16`, default off):** During single-sequence prefill (`n_tokens > n`), after storing K/V, drops unused earlier rows on the final layer application (`n_layer == 23` / final pass) so heavy MoE FFN/head projections only execute on the trailing `n` rows needed for output logits and short-conv states. Tested A/B in `results/ablation_rdna3_tunables_win.json`.
- **`INKLING2_FAR_Q8_HEADS=2`:** Holds `q8_0` key precision for top far-attention heads inside `-ctk q8_0 -ctv q4_0` long-context runs.
- **`INKLING2_CACHE_TAIL=2048`:** Caps warm slot-cache restore tail window (`23.1×` at `8k`, `85.1×` at `32k` in Rung 2d).
- **`INKLING2_DRAFT_KV_WINDOW=32768` + `--backend-sampling`:** Constrains draft KV window for speculative decoding with DSpark (`dspark-Inkling-2-Mini-Q8_0_Old.gguf`), delivering `173.97 tok/s` server code decode in Rung 2c.
- **`INKLING2_BANDED=1`, `INKLING2_SWA_ROT=1`, `INKLING2_FAR=1`, `INKLING2_FAR_Q8=1`, `INKLING2_FAR_CAUSAL=1`:** Enabled by default unless explicitly disabled (`=0`).

### C. GGUF Architecture Schema Split (`inkling2` vs `inkling2_loop`)
Inspecting local and sibling workspace models uncovered an incompatible schema split:
- `E:\repo\github\sylin-org\inklab\models\Inkling-2-Mini-NVFP4.gguf` (`17.63 GB`, 744 tensors, `general.architecture = inkling2_loop`, keys `inkling2_loop.loop.start=6`, `inkling2_loop.loop.end=18`, `inkling2_loop.loop.count=3`, `inkling2_loop.attention.relative_length=16`).
- `models/Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` (`16.44 GB`, 734 tensors, `general.architecture = inkling2`, keys `inkling2.num_loops=3`, `inkling2.loop.core_start=6`, `inkling2.loop.core_end=18`, `GGML_TYPE_NVFP4 = 40` on `blk.0..19`, `Q5_K` on `blk.20..23.ffn_gate_up_exps`, `Q8_0` on `blk.20..23.ffn_down_exps`).
- Consequence: upstream `inkling2_loop` GGUFs cannot be directly swapped into `inkling2` builds without metadata/tensor mapping, whereas **`gguf_stream_requant_multi`** *can* cross-pollinate Makdok's native-`NVFP4` `inkling2` GGUF cleanly.

### D. Speculative Decoding (`DSpark` / `DFlash2` / `MTP`)
- Community setups pair `Inkling-2-Mini` with `dspark` (`--spec-type draft-dspark`) or `mtp.safetensors` / `dspark-Inkling-2-Mini-Q8_0_Old.gguf`, and newer `dflash2` loss-optimized speculative drafters.
- On our RX 7900 XTX (`gfx1100`), Makdok + `dspark-Inkling-2-Mini-Q8_0_Old.gguf` + `--backend-sampling` achieved `62–92%` draft acceptance (`mean len 2.82–3.75`) and **`173.97 tok/s`** server decode (`Rung 2c`).

### E. KV Cartridges (`construct-llama-hive` / `inkling-ikv`)
- **`Zero-RoPE` (`rope_dim = 0`)** makes global attention KV keys position-free, allowing arbitrary KV slicing/injection (`kv_arena`), RAM/disk slot snapshots (`Makdok`), and `WHT-KV4` compression (`8.25 KiB/tok` + `DC_mean` sink folding + 2-bit GPU Hamming sketch scan).
- On RDNA3 HIP (`gfx1100`), our ported `ikv_wht_cli` + `kv_arena_cli` reached **`1.429 ms` `256k` page scan** (beating Eris Metal `1.6 ms`) and **`799.2×` (`162.0 ms` vs `129,468 ms`)** `100k` DRAM cartridge load (`Rung 4b`).

### F. ROCm/HIP vs Vulkan & `hipGraph` (`GGML_CUDA_DISABLE_GRAPHS`)
- Across community RX 7900 XTX / Strix Halo / RDNA2–3 reports, Vulkan severely lags ROCm/HIP on Inkling-2-Mini's 48-pass looped MoE graph (`58.86 tok/s` prefill on Vulkan vs `2,408–4,478 tok/s` on ROCm/Makdok HIP).
- `dave-9000ish` (`gfx1031` Linux) noted `GGML_CUDA_DISABLE_GRAPHS=1` / `HIP_LAUNCH_BLOCKING` trade-offs around `hipGraph` capture overhead vs pipelined dispatch. We test `GGML_CUDA_DISABLE_GRAPHS=0` vs `1` A/B directly on Windows 11 WDDM `gfx1100` across both Makdok and `llama-hive` in `results/ablation_rdna3_tunables_win.json`.

---

## 3. Novel RDNA3 (`gfx1100`) Optimizations Deduced for Milestone 3
1. **`hipGraph` ON vs Pipelined (`GGML_CUDA_DISABLE_GRAPHS=1`) + `INKLING2_LAST_ROWS=16` WDDM A/B:** Quantify exact WDDM graph capture vs dispatch overhead on `gfx1100` (`Makdok` and `llama-hive`).
2. **Cross-Engine Streaming Coda Re-Quantization (`Makdok NVFP4` + `Goku gguf_stream_requant_multi`):** Keep Makdok's fast RDNA3 `GGML_TYPE_NVFP4` (`blk.0..19`) and `output.weight=Q6_K` untouched while streaming-requantizing `blk.20..23.ffn_down_exps` (`Q8_0 -> IQ4_NL`, `ne0=1152` 32-aligned), `blk.20..23.ffn_gate_up_exps` (`Q5_K -> Q4_K`, `ne0=2304` 256-aligned), and `token_embd.weight` (`Q8_0 -> Q6_K`). Reclaiming **`~1.05 GiB` VRAM** directly resolves Rung 2b's `d=131072` Windows WDDM spill (`2.03 tok/s`) while preserving native RDNA3 FP16 WMMA speed — tested end-to-end in **Rung 5a (`131k+` zero-spill)** and **Rung 5b (Hybrid + DSpark `170+ tok/s`)**!
