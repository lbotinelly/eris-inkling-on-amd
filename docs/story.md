# Chasing 174 tok/s and 256k Context on a Single AMD GPU: Our Inkling-2-Mini Adventure

*How a Bluesky thread on an RTX 3090 Ti turned into an AMD RDNA3 HIP port, Zero-RoPE KV cartridges, a broken-at-first-try 256k WDDM puzzle, and a one-command playground on a single 24 GB RX 7900 XTX.*

*(Want every raw table and JSON number without the story? Head straight to [`docs/results.md`](results.md) or grab the launcher in [`docs/cartridges-and-presets.md`](cartridges-and-presets.md). Otherwise, pull up a chair — let's walk through what actually happened.)*

---

## 1. Why Inkling-2-Mini Caught Everyone's Imagination

Every once in a while, a model comes along whose **architecture** is almost as fun to hack on as its outputs. **Inkling-2-Mini** (Thinking Machines Lab, `26.4B` total / `3.8B` active parameters) is one of those rare toys.

Instead of a standard 48-layer transformer stack, Inkling-2-Mini runs:
- **6 Prelude layers** (`blk.0..5`)
- **A 12-layer Looped Core (`blk.6..17`) executed 3 times per token** (36 inner passes!)
- **6 Coda layers** (`blk.18..23`)
- **40 Sliding-Window Attention passes** (`1,024`-token ring) paired with just **8 Global Attention passes that use Zero-RoPE (`rope_dim = 0`)**.

Pause and appreciate two system-level consequences of that layout:
1. Only **8 of 48 attention passes** grow linearly with context length — and because those 8 global passes carry **no rotary position embeddings**, a prefilled document's KV cache behaves like a portable read-only **cartridge** you can snapshot, move, or hot-swap in milliseconds.
2. At `B=1` decode, looping a `3.8B`-active MoE graph through 48 passes launches *thousands* of tiny kernels per token. On CUDA (`President Goku`'s RTX 3090 Ti thread) and Apple Silicon (`Eris`'s Metal work), fusing those passes and shrinking KV changed everything.

Naturally, we wanted to know: **how far can we push this on a single desktop Windows 11 AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB) — honestly, reproducibly, and without silent quality rot?**

---

## 2. Rule Zero: Build the Lie Detector First

Before touching a single kernel, we built a **4-tier verification gate** ([`bench/run_baseline.py`](../bench/run_baseline.py)) and learned our very first reality check about Windows desktop benchmarking:

- **Desktop Windows holds `~3.8–5.1 GiB` of your 24 GB VRAM** just for the compositor and browser tabs, leaving `~19–20.5 GiB` really yours.
- Worse: if Windows WDDM runs out of dedicated GDDR6, it **does not crash**. It quietly pages tensors over PCIe into Shared System Memory and keeps printing tokens — just at `2 tok/s` instead of `80 tok/s`.

So every single optimization in this repo had to clear all four tiers simultaneously:
1. **`T1a` Fidelity (`step0_mean_kl`):** Comparing 32-step greedy sequences against an FP16-KV reference cleanly taught us [`LL-14`](lessons-learned.md#ll-14-judge-quantization-fidelity-with-prefix-locked-step0_mean_kl) — once token ~12–20 diverges slightly, sequence-averaged KL spikes to `10+` nats even on healthy runs, so **prefix-locked `step0_mean_kl`** + greedy match is the real truth serum.
2. **`T1b` Long-Range Memory:** Needle-in-a-haystack recall at 10% / 50% / 90% document depth (all the way to `128k`).
3. **`T1c` Anti-Looping (`1,024` tokens of free prose):** Counting exact (`exact_dup8`) and near-duplicate (`near_dup8`) 8-word shingles — because quantization bugs love trapping looped MoEs inside polite repeating loops.
4. **`T3` Windows Hardware Counters:** Live `typeperf` polling of Dedicated Usage and **Shared GPU Memory Delta**. Any quiet PCIe spill disqualifies the run.

Establishing **Rung 0** on vanilla `llama.cpp` immediately showed why backend choice matters on a 48-pass MoE: **Vulkan prefilled at `58.86 tok/s`, whereas vanilla ROCm/HIP hit `2,408.48 tok/s` — `41×` faster right out of the gate**, decoding at `82.19 tok/s` (`B=1`).

![Decode Throughput Ladder](charts/decode_ladder.png)

---

## 3. Two Engines, Two Superpowers: Raw RDNA3 Speed vs. Surgical 4-Bit Fidelity

Once baselines were locked, two complementary communities gave us two very different superpowers to study and port:

### Track A: Makdok's RDNA3 Speed Demon (`111` Raw / `174` Speculative / `4,435 tok/s` Prefill)
[`Makdok/llama.cpp-inkling2-amd`](https://github.com/Makdok/llama.cpp-inkling2-amd) went straight at RDNA3's strengths: native `NVFP4` (`type 40`) kernels feeding **`gfx1100` FP16 WMMA**, far-banded attention (`INKLING2_FAR_Q8_HEADS=2`), tail caching (`INKLING2_CACHE_TAIL=2048`), and `INKLING2_LAST_ROWS=16` during prefill.

The numbers jumped dramatically:
- Prefill soared to **`4,435.64 tok/s`** (`pp2048`) — **`77×` faster than Vulkan**.
- Single-stream FP16 decode jumped to **`111.18 tok/s`** (`B=1`), and batched decode hit **`375.76 tok/s`** (`B=8`).
- Pairing `dspark-Inkling-2-Mini-Q8_0_Old.gguf` with `--backend-sampling` pushed server decode to **`173.97 tok/s`** at `64k` context (`62–92%` acceptance, `9/9` needle recall, `0` repetition loops).

*(For a fair cross-architecture sanity check on `Rung 1`, we also built `jakemannix/erisinky`'s HIP port externally — hitting `26.2 tok/s` decode cleanly on `12/12` `gpu-selftest` and `39/39` haiku parity, while showing why a native WMMA/fused graph in `llama.cpp` HIP pulls ahead on 24 GB WDDM.)*

### Track B: Porting President Goku's `construct-llama-hive` to AMD HIP
Meanwhile, President Goku (`godspede/construct-llama-hive`) was publishing a masterclass on RTX 3090 Ti CUDA: graph coalescing, 10 Inkling-specific op fusions (`0003`), live **Rademacher-signed 128-point Walsh-Hadamard KV rotation (`0004`)**, and **`fattn-vec` GQA-3 (`0005`)**.

Porting patches `0001–0005` onto `ggml-org/llama.cpp@1d3aad2fd` for AMD HIP (`patches/construct-llama-hive-hip-gfx1100.patch`) felt like a classic systems detective story — **every time it first compiled cleanly, one subtle CUDA assumption was silently opting AMD out**:

1. **64-bit warp masks on Wave32 ([`LL-06`](lessons-learned.md#ll-06-rocm-721-requires-64-bit-warp-masks-on-wave32)):** Even though `gfx1100` executes Wave32, ROCm 7.2.1's `amd_warp_sync_functions.h` hard-asserts `sizeof(MaskT) == 8`, rejecting CUDA's `0xffffffff`. Switching to `ggml_cuda_shfl_xor(..., 32)` and `ggml_cuda_all(...)` cured it portably.
2. **The `"CUDA"`-only check ([`LL-07`](lessons-learned.md#ll-07-silent-hip-fallbacks-when-porting-cuda-patches-0003-to-0005)):** `inkling2_cuda_fa_rel_available()` originally looked up `"CUDA"` exclusively, skipping fused relative-position FlashAttention on `"ROCm"`.
3. **The Turing-only GQA-3 branch ([`LL-07`](lessons-learned.md#ll-07-silent-hip-fallbacks-when-porting-cuda-patches-0003-to-0005)):** Patch `0005` tucked GQA-3 (`ncols2=3` for `D=128`) strictly inside `if (turing_mma_available(cc))`. Mirroring it to the `amd_wmma_available` branch unlocked the full **`+42.6%`** speed leap over stock `1d3aad2fd` — and look what Rademacher `WHT-128` did to 4-bit KV fidelity:

![KV Quantization Fidelity](charts/kv_fidelity_vs_vram.png)

Unrotated `q4_0` KV (`Rung 0.5a`) matched `156/320` greedy tokens. Live **Rademacher WHT-128** (`Rung 4a`) hit **`229/320` (`71.6%`)** and **`step0_mean_kl = 0.2246`** — beating even unrotated `q8_0/q4_0` (`0.3349`) at half the key footprint.

---

## 4. Breaking the `131k` WDDM Cliff All the Way to `256k` All-GPU

Here is where cross-pollinating *three* independent community efforts cracked open something neither did alone on desktop Windows.

Un-requantized Makdok (`15.31 GiB` GGUF) cruised cleanly through `96k` at `80.41 tok/s`, then slammed straight into the Windows WDDM ceiling at `131k`, crashing into PCIe paging at **`2.03 tok/s`** (`+1,797 MiB` Shared Memory spill — [`LL-02`](lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench)).

We solved it in three calm, surgical steps:

1. **Shrink Only the Single-Pass Coda (`Rung 5a` / `5b`):** Makdok keeps `blk.0..19` in native `NVFP4`, while its coda `blk.20..23` sat in heavier `Q5_K`/`Q8_0`. Remember `blk.6..17` run **3× per token**, while `blk.20..23` run **1× per token**! Using our HIP port of Goku's streaming `gguf_stream_requant_multi` — carefully dodging an assertion where `ffn_down_exps` has `ne0 = 1152` (32-aligned, *not* 256-aligned — [`LL-11`](lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned)) — reclaimed **`1,078.97 MiB` (`1.054 GiB`)** without touching a single `NVFP4` tensor. Result at `131k`: **`2.03 -> 72.85 tok/s` (`35.9×`)**, zero spill through **`160k` (`71.51 tok/s`)**, and **`131k` DSpark at `169.16 tok/s`**!
2. **Borrow Orual's `token_embd=CPU` Trick ([`LL-05`](lessons-learned.md#ll-05-host-mapped-token_embd-cpu-offload-frees-362-mib-at-zero-speed-cost)):** Auditing [`orual/inkspren`](https://github.com/orual/inkspren) surfaced a gem: `-ot token_embd.weight=CPU` reclaims `~362 MiB` VRAM while reading just one `2,304`-dim row per decode step over PCIe. Controlled A/B showed ~0% speed cost (`3,933` vs `3,893 tok/s` `pp512`; `94.05` vs `91.84` at `16k`) and identical `step0_mean_kl = 0.2744`.
3. **Catch the Hidden `-ub 1024` Scratch Trap (`Rung 6`, [`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)):** Even with both memory savers active, our *first* full `256k` (`d=262,144`) run spilled **`+2.28 GiB`** into Shared Memory right at the finish line. Why? Physical micro-batch `-ub 1024` doubled the WDDM compute scratch buffer across our active 24 GB desktop ceiling. Dropping to **`-ub 512`** snapped memory right back inside GDDR6: **`256k` (`262,144` tokens) all-GPU at `55.53 tok/s`**, `delta_shared_gpu_mem_mib = 170.48 MiB`, **`12/12` needle recall including `3/3` at `128k`**, and `0` repetition loops!

![Context Depth Scaling](charts/context_depth_curve.png)

*(Along the way, [`LL-04`](lessons-learned.md#ll-04-llama-bench-warmup-pass-doubles-long-context-probe-time) taught us not to mistake `llama-bench`'s default warmup prefill at `192k` for a spill — passing `--no-warmup` cleared the picture immediately.)*

---

## 5. When the Gate Earns Its Keep (and Verifying Dec 6 `RWHT128`)

Not every promising idea survives contact with a full test harness, and being honest about what *fails* is half the value of benchmarking:

- **Testing Iska's 10-SWA KV-Drop Idea ([`LL-13`](lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping)):** On Bluesky, `@iskamag.com` shared exciting pruning results from dropping KV on 10 SWA layers. When we tested an opt-in unselective `INKLING2_SWA_DROP_N=10` toggle on Makdok, short microbenchmarks *loved* it (`tg128 @ 4k` jumped `90.86 -> 99.95 tok/s`) and `8k` needle recall still scored `3/3`. **If we hadn't run `T1a` + `T1c`, we would have shipped a broken optimization:** greedy match collapsed (`136/320 -> 28/320`), `step0_mean_kl` exploded `0.274 -> 7.947`, and 1,024-token prose devolved into **`106` `near_dup8` repetition loops** (vs `0`). We reverted the toggle immediately. Unselective SWA dropping doesn't generalize; selective late-pass pruning or calibration is essential.
- **Verifying Goku's Dec 6 `RWHT128` Core Rotation (`ablation_rwht128_weight_quant_win.json`):** While reading Zack Frank's Dec 6 [`inkling-llama-hive`](https://github.com/godspede/inkling-llama-hive) update (`169.0 tok/s` with `LoopQ6K-DownQ51-Core-RWHT128` + `O(1)` `DFlash2-Mix` + `MFlashKV v2`), we wrote [`bench/eval_rwht128_weights.py`](../bench/eval_rwht128_weights.py) to test `D H_128 D` rotation directly on 8 real Looped-Core (`blk.6..17`) `Q8_0` matrices from `Inkling-2-Mini-IQ4_NL.gguf`. Every tensor's kurtosis compressed cleanly toward Gaussian `3.00` (e.g., `blk.11.attn_output` `5.24 -> 3.36`, `blk.17.attn_v` `4.63 -> 3.01`), slashing block-32 quantization MSE by up to **`16.37%`** (`9.62%` mean across all 8 matrices).

---

## 6. Playing With Zero-RoPE KV Cartridges & One-Command Presets

Numbers are great, but the real payoff is when you can **actually use this stuff in 30 seconds** without wrangling 18 CLI flags.

Because Inkling's 8 global passes are **Zero-RoPE**, prefilled documents aren't trapped inside one prompt:
- **Makdok Slot Cache (`INKLING2_CACHE_TAIL=2048`):** A `32k` (`28,691`-token) cold prefill drops from `10.06 s` to **`118.2 ms` (`85.1×`)** in RAM or **`669.3 ms` (`15.0×`)** from an NVMe `.bin` file.
- **Ported Hive HIP `kv_arena_cli` & `ikv_wht_cli`:** Using pageable host DRAM plus a `256 MiB` pinned DMA staging ring ([`LL-03`](lessons-learned.md#ll-03-wddm-pinned-host-memory-trap-e55) — because gigabyte pinned buffers count against WDDM VRAM), `kv_arena_cli` restored **`100k` (`126,501` tokens) in `162.00 ms` (`799.2×` vs `129.47 s` cold prefill)**, managed a **`3.12M`-token two-tier pool (`100%` reconstruction)**, and ran a native HIP 2-bit page scan over **`256k` tokens in `1.429 ms`** (`1M` in `5.567 ms`).

![Cartridge TTFT & Page Scan](charts/cartridge_ttft_speedup.png)

Everything is wrapped cleanly for everyday play in **[`scripts/serve_inkling.py`](../scripts/serve_inkling.py)** and **[`scripts/cartridge.py`](../scripts/cartridge.py)**:

```powershell
# 1. Start the best verified stack with Llama Chat + OpenAI API (http://127.0.0.1:8080/v1)
python scripts/serve_inkling.py companion        # ~169 tok/s DSpark, 131k ctx
python scripts/serve_inkling.py swarm            # 8 parallel slots, ~362-376 tok/s aggregate
python scripts/serve_inkling.py longctx          # 256k all-GPU zero-spill

# 2. Bake a document into a reusable Zero-RoPE KV cartridge and query it cleanly
python scripts/cartridge.py bake --name lessons --file docs/lessons-learned.md
python scripts/cartridge.py ask  --name lessons --question "Why did Rung 6 spill with -ub 1024?"

# 3. Or run the native HIP kv_arena_cli staged DRAM/NVMe swap demo (stop server first)
python scripts/cartridge.py arena-demo --tokens 4000
```

---

## 7. Standing on the Shoulders of Giants

Every result in this repository rests directly on the open engineering, generosity, and late-night benchmarks of the Inkling community:

- **Thinking Machines Lab** ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) — for releasing a genuinely inventive looped Zero-RoPE MoE architecture under Apache-2.0.
- **`ggml-org/llama.cpp`** ([repo](https://github.com/ggml-org/llama.cpp)) — for the portable tensor graph, server, and HIP backend everything builds upon.
- **President Goku / Zack Frank** (`@presidentgoku.bsky.social` · [`construct-llama-hive`](https://github.com/godspede/construct-llama-hive) · [`inkling-llama-hive`](https://github.com/godspede/inkling-llama-hive) · [`famelos.com`](https://famelos.com/inkling-hive/inkling-hive-frontier.html)) — whose CUDA fusions, Rademacher WHT-128, `gguf_stream_requant_multi`, `kv_arena`, `ikv_wht`, `RWHT128` Core rotation, `DFlash2-Mix`, and `MFlashKV v2` sparked this whole project.
- **Eris** (`@eriskii.net` · [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) · [`Eriskii/inkling-ikv`](https://github.com/Eriskii/inkling-ikv) · [research](https://eriskii.net/research/inkling-ikv)) — for inventing the Zero-RoPE `.ikv` cartridge paradigm, `WHT-KV4`, `DC_mean` sink folding, 2-bit sketches, `DSpark` exact acceptance, and the haiku/parity test discipline.
- **Makdok** ([`Makdok/llama.cpp-inkling2-amd`](https://github.com/Makdok/llama.cpp-inkling2-amd)) — for native AMD RDNA3 `NVFP4` (`type 40`) FP16 WMMA kernels, far-banded attention, `INKLING2_CACHE_TAIL`, and proving how fast `gfx1100` can fly.
- **Jake Mannix** ([`jakemannix/erisinky`](https://github.com/jakemannix/erisinky/tree/multi-backend) · [`Compressed-GGUF`](https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF)) & **Dave** (`@dave.9000ish.uk` · [`dave-9000ish/inkling-lab`](https://github.com/dave-9000ish/inkling-lab)) — for bringing `erisinky` + `.ikv` workflows to Linux AMD ROCm (`gfx1031`) and charting the early `hipGraph` and compression territory.
- **Orual** (`@nonbinary.computer` · [`orual/inkspren`](https://github.com/orual/inkspren)) — for RDNA4 `gfx1201` ROCm breakthroughs (`145.6 tok/s`, `ColdCache`), the `address_space(1)` zero-`flat_load` optimization notes, and the `-ot token_embd.weight=CPU` insight that helped unlock our `256k` Rung 6 run.
- **And the wider Bluesky & GitHub Inkling explorers** ([full community sweep](research/community-sweep.md)): **Iska** (`@iskamag.com`, loop pruning & KV ablations), **Mei** (`@mei.computer` · [`tijs/mei`](https://github.com/tijs/mei), query-selected SSD paging), **Chris Patil** (`@donotgogently.bsky.social`, M3 Max Metal kernel tuning), **Josh Landau** (`@jslandau.cc`, Maya `GSQ-RCO`), **Ant Stanley** (`@iamstan.dev`, chunked hot-loading), **Tima Kunayev** (`@dj.kz`), **Amy Tobey** (`@renice.bsky.social` · [`tobert/nagaya`](https://github.com/tobert/nagaya)), and **Oskar** (`@austegard.com`).

---

## 8. Where to Go Next

- **Want to run it right now?** Start with [`docs/cartridges-and-presets.md`](cartridges-and-presets.md).
- **Cloning on another AMD GPU (`8 GB – 48+ GB`, RDNA 2 / 3 / 3.5 APU / 4 / CDNA) or with an AI coding agent?** Use our bootstrap welcome mat at [`AGENTS.md`](../AGENTS.md), [`CLAUDE.md`](../CLAUDE.md), and [`docs/getting-started.md`](getting-started.md).
- **Want the raw truth behind every spike, cliff, and rejected hack?** Check [`docs/lessons-learned.md`](lessons-learned.md) (`LL-01`..`LL-17`) and every measured table in [`docs/results.md`](results.md).
