# Community Optimization Sweep — Inkling-2-Mini (Web, GitHub & Bluesky Status)

- **Compiled:** `2026-12-06`
- **Scope:** Follow-up global sweep beyond our baseline crawl ([`bsky-crawl.md`](bsky-crawl.md) and [`sources-and-practices.md`](sources-and-practices.md)) to identify additional community optimization tricks, flags, drafters, KV compression methods, and AMD ROCm/HIP practices.

---

## 1. Bluesky Live Search Status

- **Status:** Blocked / Authentication Required when logged out (`HTTP 403` on `public.api.bsky.app/xrpc/app.bsky.feed.searchPostsV2` preflight `OPTIONS` / CORS failure on `GET`).
- **Observed UI Message (`https://bsky.app/search`):**
  > *"Search is currently unavailable when logged out. Sign in or create an account to search for news, sports, politics, and everything else happening on Bluesky."*
- **Actionability:** Verified without login; we did **not** attempt any auth bypass. If you sign into Bluesky in the built-in browser pane later, we can re-run a targeted authenticated Bluesky search on `bsky.app/search` in one follow-up pass.

*(Meanwhile, Bluesky posts and threads previously indexed on the public web and linked repositories were cross-checked via web search and direct source inspection below.)*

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
