# Chasing the Red Inkling Dragon: up to 174 tok/s or 256k context on one AMD GPU

## 1. Oooh, a shiny new toy!

Every so often a model has an architecture that invites systems tinkering almost as much as prompting. **Inkling-2-Mini** (Thinking Machines Lab, `26.4B` total / `3.8B` active parameters) fits that bill. Instead of running a plain 48-layer stack top to bottom, it recycles its 12 middle layers (`blk.6..17`) three times per token like a built-in thinking loop, getting 48 passes of depth out of 24 layers of weights (6 Prelude, 12x3 Looped Core, 6 Coda). Across those 48 passes, 40 use Sliding-Window Attention (`1,024`-token ring) and just 8 use Global Attention without rotary position embeddings (**Zero-RoPE**, `rope_dim = 0`), skipping position stamps so long-term memories are not glued to one fixed spot in a prompt.

Two consequences fall right out of that design. First, only 8 of 48 attention passes grow linearly with context length. Most models stamp every cached token with its position, which ties the cache to that exact prompt. Inkling's 8 global passes skip the stamp, so a prefilled document's global KV cache acts like a portable cartridge you can snapshot and reload in milliseconds (the 40 sliding-window passes only need their last `1,024` tokens saved alongside it). Second, looping a `3.8B`-active MoE graph through 48 passes during single-stream (`B=1`) decode triggers thousands of tiny GPU kernel launches per token. After reading [President Goku](https://bsky.app/profile/presidentgoku.bsky.social)'s RTX 3090 Ti thread on CUDA and [Eris](https://bsky.app/profile/eriskii.net)'s work on Metal, I wanted to find out how far my own 24 GB AMD Radeon RX 7900 XTX (`gfx1100`) on Windows 11 could go without sacrificing output quality.

## 2. Wait, imagine what you could do with this at home

Before getting into patches and flags, think about why this model got my attention on a home desk in the first place. Because Inkling-2-Mini keeps its global KV free of rotary positions and loops a compact active core, it makes room for workflows a cloud API does not offer:

- Swappable companions and reference brains: You could keep a folder of saved character lore, coding guides, or private manuals on your own SSD and snap any of them back into memory like a game cartridge instead of waiting on giant prefills, fast enough for offline voice assistants or multi-character tabletop loops.
- Shared-brief agent swarms and forked thinking: Several local agents could start from the exact same prefilled project brief without reading it over and over, or fork competing debugging paths from a saved state like temporary Git branches.
- Attention-native personal memory on NVMe: Instead of stuffing choppy search snippets through text RAG, compressed Zero-RoPE pages could stay privately on your disk, get scored directly on the GPU, and load right into attention.
- Mixed home GPUs working like Lego bricks: You should not need a matching datacenter rack. On a mixed pile of personal cards, say this 24 GB RX 7900 XTX sitting alongside spare NVIDIA cards like an RTX 3060 Ti and an RTX 3050, the big card could carry heavy context and prefill while the smaller cards run specialist agents or tool calls.

Best of all, it would live on your own machine, with full control and no outside vendor in the middle. That was the wish list. (Spoiler: by the end, a character with a 16k-token backstory answers in half a second instead of ten.) Here is what happened once I started tuning the RX 7900 XTX.

> **Want to try this with your coding agent?** Open [the repository](https://github.com/lbotinelly/inkling-SoG-ROCm) in your coding agent and ask:
>
> “Read [`AGENTS.md`](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/AGENTS.md) and [`docs/getting-started.md`](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/docs/getting-started.md). Inspect my machine, choose a conservative supported path, and help me get a first character cartridge working. Consult the lessons learned as you go, and tell me what you verified.”

(If you want raw tables, JSON numbers, or the one-command launcher right away, jump to [`docs/results.md`](results.md) or [`docs/cartridges-and-presets.md`](cartridges-and-presets.md). Want to follow along on your own card? You need Makdok's fork built with the ROCm HIP SDK, the `15.31 GiB` `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` plus the `384 MiB` DSpark drafter, and, if your card is not a 24 GB RDNA3, the [VRAM tier table](getting-started.md#2-vram-tier-playbook-windows-wddm-vs-linux-rocm). Every preset exposes an OpenAI-compatible endpoint, so SillyTavern, Open WebUI, or any OpenAI client can talk to it.)

## 3. First, build a lie detector (Windows WDDM will lie to you)

Before playing with kernels, I built a 4-tier verification gate ([`bench/run_baseline.py`](../bench/run_baseline.py)), and the very first reality check about Windows desktop benchmarking hit me in the face. My daily-use Desktop Windows holds `~3.8 to 5.1 GiB` of the 24 GB VRAM for the compositor and browser tabs, leaving `~19 to 20.5 GiB` usable. Worse, when Windows WDDM runs out of dedicated GDDR6, it does not crash. It pages allocations over PCIe into Shared System Memory and keeps printing tokens at `2 tok/s` instead of `80 tok/s`.

Every optimization had to clear all four tiers together before I would count it:

1. Parity and KL (`T1a`): Checking 32-step greedy sequences against an FP16-KV reference quickly taught me [`LL-14`](lessons-learned.md#ll-14-judge-quantization-fidelity-with-prefix-locked-step0_mean_kl). Once a run picks `"The"` instead of `"A"` around token 14, naive KL compares two different sentences and screams `10+` nats even when the answer is spotless, so I gate on greedy match rate and prefix-locked `step0_mean_kl`.
2. Long-range recall (`T1b`): Needle-in-a-haystack checks at 10%, 50%, and 90% document depth out to `128k`.
3. Prose anti-looping (`T1c`): Generating `1,024` tokens of free prose and counting exact (`exact_dup8`) and near-duplicate (`near_dup8`) 8-word shingles, catching the classic looped-MoE meltdown where a quantization bug turns an articulate model into a polite broken record.
4. Windows memory counters (`T3`): Polling Dedicated Usage and Shared GPU Memory Delta via `typeperf` during every run so any silent PCIe spill shows up in the JSON.

I logged every configuration as a rung on a ladder so each number can be traced to its JSON in `results/`. Rung 0 is stock `llama.cpp`, Rung 1 is a second engine for cross-checks, Rung 2 is Makdok's fork, Rungs 3 and 4 are my HIP port of the Hive patches, and Rungs 5 and 6 are the combined long-context stack (half-steps like `0.5a` are stock builds with one extra knob). Depth sweeps are single runs on AMD driver `32.0.32029.2010`, and [`benchmark-spec.md`](benchmark-spec.md) has the full method.

Even the Rung 0 baseline showed how much backend choice matters on a 48-pass MoE: Vulkan prefilled at `58.86 tok/s`, whereas vanilla ROCm/HIP hit `2,408.48 tok/s` (`41x` faster right away) and decoded at `82.19 tok/s` (`B=1`), though FP16 KV ran out of room around `20k` context.

![Decode Throughput Ladder](charts/decode_ladder.png)

## 4. Two flavors of wizardry: raw RDNA3 speed vs. surgical 4-bit KV

Okay, baselines are on the board. Where do you go from 82 tok/s? Two community branches were chasing completely different sides of the same problem on `gfx1100`.

### Track A: Makdok makes the 7900 XTX fly

[`Makdok/llama.cpp-inkling2-amd`](https://github.com/Makdok/llama.cpp-inkling2-amd) targets RDNA3 directly with native `NVFP4` (`type 40`) FP16 WMMA kernels, far-banded attention (`INKLING2_FAR_Q8_HEADS=2`), tail caching (`INKLING2_CACHE_TAIL=2048`), and `INKLING2_LAST_ROWS=16` during prefill. Prefill jumped to `4,435.64 tok/s` in the best tuning run (`pp2048`, `77x` faster than Vulkan's `57.49`; one single-pass `pp2048` in the main table logged `2,243.83`, while `pp512` and `pp4096` held `4,216` and `3,916`), `B=1` FP16 decode hit `111.18 tok/s`, and `B=8` batching hit `375.76 tok/s` aggregate.

Speculative decoding stacked on top of that. Makdok's small DSpark drafter (`dspark-Inkling-2-Mini-Q8_0_Old.gguf`) guesses a few tokens ahead and the big model verifies them in one pass, keeping only exact matches. Paired with `--backend-sampling`, it pushed server decode to `173.97 tok/s` on a short 61-token prompt inside a `64k` window, and `117` to `142 tok/s` with `8k` to `32k` of real context filled (`62% to 92%` acceptance, `190/320` greedy parity, `9/9` needle recall, `0` repetition loops).

Wait, was `llama.cpp` even the right engine? As a cross-check from a second engine (`Rung 1`), I ran [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky/tree/multi-backend) as an external HIP subprocess. It passed `12/12` `gpu-selftest` and `39/39` haiku parity cleanly at `26.2 tok/s` decode (the better of its two HIP modes), while confirming that Makdok's WMMA and fused graph hold a wide lead on 24 GB Windows.

### Track B: Porting President Goku's CUDA stack to HIP

At the same time, [President Goku](https://bsky.app/profile/presidentgoku.bsky.social) ([`godspede/construct-llama-hive`](https://github.com/godspede/construct-llama-hive)) published CUDA graph coalescing, 10 Inkling fusions (`0003`), live Rademacher-signed 128-point Walsh-Hadamard KV rotation (`0004`), and `fattn-vec` GQA-3 (`0005`). Spinning KV vectors through that fast sign-flipped Walsh-Hadamard matrix smears spiky outlier channels evenly across dimensions so 4-bit quantization stops flattening the peaks that matter. Porting patches `0001` through `0005` onto `ggml-org/llama.cpp@1d3aad2fd` ([`patches/construct-llama-hive-hip-gfx1100.patch`](../patches/construct-llama-hive-hip-gfx1100.patch)) turned into a funny sanity check: early builds compiled on the first try, printed tokens, and happily bypassed half the fast paths because CUDA assumptions were hiding in three spots:

1. ROCm 7.2.1's `amd_warp_sync_functions.h` requires 64-bit warp masks (`sizeof(MaskT) == 8`) even though RDNA3 `gfx1100` runs Wave32, rejecting CUDA's `0xffffffff`. Switching to `ggml_cuda_shfl_xor(..., 32)` and `ggml_cuda_all(...)` made it compile portably ([`LL-06`](lessons-learned.md#ll-06-rocm-721-requires-64-bit-warp-masks-on-wave32)).
2. `inkling2_cuda_fa_rel_available()` originally looked up `"CUDA"` exclusively, skipping fused relative-position FlashAttention on `"ROCm"` ([`LL-07`](lessons-learned.md#ll-07-silent-hip-fallbacks-when-porting-cuda-patches-0003-to-0005)).
3. Patch `0005` placed GQA-3 (`ncols2=3` for `D=128`) strictly inside `if (turing_mma_available(cc))`. Mirroring that routing to `amd_wmma_available` let 4-bit `q4_0` KV with Rademacher `WHT-128` decode at `64.17 tok/s` (`Rung 3b`), right next to the same build's `65.50` with FP16 KV.

Once the fallbacks were fixed, patches `0001` to `0003` alone decoded `+42.6%` faster than stock `1d3aad2fd` (`45.84 -> 65.37 tok/s`, GQA-3 off in both arms). On fidelity, `WHT-128` lifted 4-bit KV parity from `156/320` for unrotated `q4_0` on stock `llama.cpp` (`Rung 0.5a`) to `193/320` (`Rung 3b`, `step0_mean_kl = 0.2338`), and to `229/320` (`71.6%`, `0.2246`) once Rung 4a also re-quantized the weights. Each run is scored against its own model's FP16-KV reference, so this compares fidelity loss across slightly different weights; for scale, unrotated `q8_0/q4_0` on Makdok scored `0.3349` with keys twice the size.

![KV Quantization Fidelity](charts/kv_fidelity_vs_vram.png)

## 5. Smashing through the 131k wall all the way to 256k

Then came the cliff. Un-requantized Makdok (`15.31 GiB` GGUF) cruised through `64k` at `87.50 tok/s`, crossed `131k`, and fell straight into PCIe paging at `2.03 tok/s` (`+1,797 MiB` Shared Memory spill, [`LL-02`](lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench)). Could I claw back enough VRAM without giving up Makdok's `NVFP4` speed? Three fixes pushed it all the way to `256k`, one borrowed straight from Orual and two I worked out on top of community tools:

1. Shrinking only the single-pass coda (`Rung 5a` / `5b`): Makdok keeps `blk.0..19` in native `NVFP4`, while the last 4 of the 6 coda layers (`blk.20..23`) sat in heavier `Q5_K`/`Q8_0`. Since the 12 core layers (`blk.6..17`) pay rent 3 times per token, I left them alone and put those 4 single-pass layers at the exit door on a diet instead using my HIP port of Goku's streaming `gguf_stream_requant_multi`. After hitting an alignment assert because `ffn_down_exps` has `ne0 = 1152` (32-aligned, not 256-aligned; use `iq4_nl`, [`LL-11`](lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned)), that step reclaimed `1,078.97 MiB` (`1.054 GiB`) without touching any `NVFP4` layer. Decode at `131k` jumped `2.03 -> 72.85 tok/s` (`35.9x`), staying zero-spill through `160k` (`71.51 tok/s`) and `131k` DSpark (`169.16 tok/s`).
2. Mapping `token_embd.weight=CPU` ([`LL-05`](lessons-learned.md#ll-05-host-mapped-token_embd-cpu-offload-frees-362-mib-at-zero-speed-cost)): Reading [Orual](https://bsky.app/profile/nonbinary.computer)'s [`orual/inkspren`](https://github.com/orual/inkspren) pointed me to `-ot token_embd.weight=CPU`. Because decode only pulls one `2,304`-dim embedding row per token over PCIe, offloading it freed `~362 MiB` VRAM with almost zero latency impact (`3,933` vs. `3,893 tok/s` `pp512`, `94.05` vs. `91.84` at `16k`) and unchanged `0.2744` `step0_mean_kl`.
3. Fixing the `-ub 1024` WDDM scratch spill ([`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)): One flag separated a PCIe meltdown from a 24 GB fit. My first full `256k` (`d=262,144`) run spilled `+2.28 GiB` into Shared Memory because `-ub 1024` doubled the compute scratch buffer past our active desktop margin. Dropping to `-ub 512` on the full stack (`Rung 6`: re-quantized coda, CPU `token_embd`, and `-ub 512` together) pulled `256k` back inside GDDR6 at `55.53 tok/s` with browser tabs still open (`delta_shared_gpu_mem_mib = 170.48 MiB`), `12/12` needle recall from `8k` to `128k` (needles at `256k` are still on my to-do list), and `0` repetition loops. Along the way, [`LL-04`](lessons-learned.md#ll-04-llama-bench-warmup-pass-doubles-long-context-probe-time) taught me to pass `--no-warmup` on `176k` to `256k` probes so a duplicate warmup prefill does not look like a spill timeout.

![Context Depth Scaling](charts/context_depth_curve.png)

## 6. When the lie detector saved me from myself (plus a check on `RWHT128`)

When [`@iskamag.com`](https://bsky.app/profile/iskamag.com) shared encouraging results on Bluesky from dropping KV on 10 SWA layers (`93/94` argmax kept with a specific choice of layers), I wired a simpler opt-in `INKLING2_SWA_DROP_N=10` toggle into Makdok that drops the first 10 SWA slots, to check the idea locally ([`LL-13`](lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping)). On microbenchmarks it looked tempting: `tg128 @ 4k` climbed from `90.86` to `99.95 tok/s` and `8k` needle recall still passed `3/3`. If I had stopped at a speed chart and an `8k` needle check, I could have posted a spicy benchmark and accidentally shipped a model that gets stuck repeating itself mid-essay. Under `T1a` and `T1c`, greedy parity collapsed (`136/320 -> 28/320`), `step0_mean_kl` jumped `0.274 -> 7.947`, and `1,024`-token prose broke into `106` `near_dup8` repetition loops (compared to `0` baseline). I reverted the toggle right away. That rules out my unselective early-SWA version, not Iska's: picking the right late-pass layers, or calibrating, is the part that matters.

Not every new idea broke, though. After reading Zack Frank's Dec 6 [`inkling-llama-hive`](https://github.com/godspede/inkling-llama-hive) update (`169.0 tok/s` with `LoopQ6K-DownQ51-Core-RWHT128`, constant `O(1)` `DFlash2-Mix`, and `MFlashKV v2`), I wanted to test whether `D H_128 D` rotation tamed Inkling's weights, so I wrote [`bench/eval_rwht128_weights.py`](../bench/eval_rwht128_weights.py) and ran it against 8 Looped-Core (`blk.6..17`) `Q8_0` matrices from `Inkling-2-Mini-IQ4_NL.gguf`. Rotating those blocks flattened spiky outlier weights back toward a smooth bell curve (`3.0` Gaussian kurtosis, with `blk.11.attn_output` dropping `5.24 -> 3.36` and `blk.17.attn_v` `4.63 -> 3.01`), cutting block-32 quantization MSE by up to `16.37%` (`9.62%` mean across all 8). That is an offline result for now: none of the presets use rotated weights yet, so wiring `RWHT128` into a live build is next on the bench.

## 7. Blow into the cartridge and hit play

Once a long document is prefilled into Inkling's 8 Zero-RoPE global layers, you do not have to throw that work away between chats or restarts. `llama-server`'s slot save and restore, paired with Makdok's tail cache (`INKLING2_CACHE_TAIL=2048`), turns a `10.06 s` cold `32k` (`28,691`-token) prefill into a `118.2 ms` (`85.1x`) RAM restore or a `669.3 ms` (`15.0x`) NVMe `.bin` load. Restored slots answered every needle question correctly, though their continuations were not token-for-token identical to the cold run. Using pageable host DRAM behind a `256 MiB` pinned DMA ring ([`LL-03`](lessons-learned.md#ll-03-wddm-pinned-host-memory-trap-e55) explains why large pinned buffers hurt on Windows WDDM), my HIP port of `kv_arena_cli` restored `100k` (`126,501` tokens) in `162.00 ms` with a greedy-exact continuation (`799.2x` vs. a `129.47 s` cold prefill on the Hive HIP build, about `977 tok/s` at that depth), managed a `3.12M`-token two-tier pool at `100%` reconstruction, and ran a native HIP 2-bit page scan over `256k` tokens in `1.429 ms` (`1M` in `5.567 ms`).

![Cartridge TTFT & Page Scan](charts/cartridge_ttft_speedup.png)

Nobody wants to paste 18 CLI flags just to test a cartridge, so [`scripts/serve_inkling.py`](../scripts/serve_inkling.py) and [`scripts/cartridge.py`](../scripts/cartridge.py) bundle the verified stacks and cartridge workflows into simple commands:

```powershell
# 1. Start a verified stack with Llama Chat + OpenAI API (http://127.0.0.1:8080/v1)
python scripts/serve_inkling.py companion --dry-run   # preview the exact flags first
python scripts/serve_inkling.py companion        # ~169 tok/s DSpark, 131k ctx
python scripts/serve_inkling.py swarm            # 8 parallel slots, ~362-376 tok/s aggregate
python scripts/serve_inkling.py longctx          # 256k all-GPU zero-spill (needs the re-quantized GGUF from Section 5)

# 2. Bake a document into a reusable Zero-RoPE KV cartridge and query it cleanly
python scripts/cartridge.py bake --name lessons --file docs/lessons-learned.md
python scripts/cartridge.py ask  --name lessons --question "Why did Rung 6 spill with -ub 1024?"

# 3. Or run the native HIP kv_arena_cli staged DRAM/NVMe swap demo (stop server first)
python scripts/cartridge.py arena-demo --tokens 4000
```

## 8. So... was all this tinkering worth it?

Looking back at where this started, a regular Windows 11 gaming PC with a single RX 7900 XTX went from `57.49 tok/s` Vulkan `pp2048` prefill and a `20k` FP16 ceiling to the list below. Each line comes from its own preset, so they do not all happen at once:

- Prefill: `4,435.64 tok/s` at `pp2048` (`fast-f16`).
- Speculative decode: `173.97 tok/s` on a short prompt (`companion-turbo`), `169.16 tok/s` in a `131k` window (`companion`), and `109` to `142 tok/s` with `8k` to `32k` of real context filled.
- Swarm: `376.44 tok/s` aggregate across 8 slots (`swarm`).
- 4-bit KV fidelity: `0.2246` `step0_mean_kl` via Rademacher `WHT-128` (`fidelity-hive`).
- Long context: all-GPU `256k` zero-spill at `55.53 tok/s` (`longctx`), with `12/12` needles passing up to `128k`.

![Vanilla vs. Kitted-Out Inkling Payoff](charts/vanilla_vs_kitted_payoff.png)

So how could we see this happening in practice? I ran a head-to-head character-sheet test (`results/demo_vanilla_vs_kitted_character_win.json`): loading a `15,981`-token Markdown character bible for Kaelen Vance, lantern-warden of Oakhaven, and asking him in character about his favorite tavern (`The Copper Astrolabe`) and his harbor-beacon oath (`192`-token reply).

On vanilla `llama.cpp` without cartridges (`Vulkan` or `ROCm`; stock `llama-server` can save slots too, but this arm measures the out-of-the-box path), every reply waited `10.45 s` to `10.67 s` before printing its first word (`13.39 s` to `13.67 s` total). With the kitted-out `companion` preset (`Makdok NVFP4`, compressed coda, `DSpark`), cold prefill dropped to `6.18 s`, restoring a saved `.bin` cartridge from NVMe dropped wait time to `1.25 s` (`8.6x` faster wait, `3.47 s` total), and warming from the slot RAM cache dropped wait time to `0.53 s` (`19.9x` faster wait, `2.78 s` total), with Kaelen remembering the tavern and oath across every arm and zero Shared Memory spill.

The biggest wins were rarely single magic flags. It was so cool to watch ideas from three different people snap together: keeping Makdok's native `NVFP4` layers untouched, trimming only the single-pass coda with Goku's streaming re-quantizer, borrowing Orual's `-ot token_embd.weight=CPU`, and nailing that one `-ub 512` WDDM scratch fix to make `256k` stick cleanly inside VRAM. And seeing the 4-tier gate catch `INKLING2_SWA_DROP_N=10` looping at `106` `near_dup8` repeats before it could sneak in as a fake speedup felt just as good.

Day to day, Zero-RoPE KV cartridges are what change how the model feels. Baking a doc or lore file once and loading tens of thousands of tokens back into memory in a fraction of a second turns giant context from a coffee break into something instant. If you pull the repo and try just one thing, spin up `companion` or `swarm` and load your first `.bin` cartridge.

## 9. Remember those wild ideas from Section 2?

Here is what they look like with real numbers and commands you can run right now:

- Swappable companions and reference brains: Run `python scripts/serve_inkling.py companion` (`131k` ctx, `DSpark`) and manage states with `python scripts/cartridge.py bake`, `load`, and `ask`. On Kaelen's `15,981`-token character bible above, an NVMe `.bin` restore took `1.25 s` (`8.6x` faster than vanilla ROCm), a warm RAM slot took `0.53 s` (`19.9x`), and his replies decoded at `85` to `100 tok/s`, faster than human speech.
- Shared-brief agent swarms and forked thinking: Run `python scripts/serve_inkling.py swarm` (`-np 8`, up to `376.44 tok/s` aggregate across 8 slots) when multiple agents share one codebase or campaign prefix. For deeper state forking and swapping across sessions, my HIP port of `kv_arena_cli` swapped `100k` tokens back from pageable DRAM in `162.00 ms` (`799.2x` faster than cold prefill) and held a `3.12M`-token warm pool across RAM and SSD.
- Attention-native personal memory on NVMe: Under `WHT-KV4`, global memories shrink to `8.25 KiB/tok` (about `8 GiB` per million tokens), while `ikv_wht_cli` scans `256k` of 2-bit sketches on HIP in `1.429 ms` (`5.567 ms` at `1M`). Pairing GPU sketch scoring with live attention paging (the MFlashKV v2 / Mei direction in [`docs/getting-started.md`](getting-started.md)) is the next thing I want to try, and it would turn a private local SSD folder into queryable long-term memory.
- Mixed home GPUs working like Lego bricks: Your 24 GB RX 7900 XTX handles `256k` context (`55.53 tok/s`), `4,435.64 tok/s` prefill, and multi-agent swarms. The 8 GB side is untested here so far: cards like an RTX 3060 Ti or an RTX 3050 should be able to run compact quants such as Jake Mannix's `FF1024-Healed-Q2_K` (`~7.75 GB`, which Jake and Dave ran at `78` to `90 tok/s` on a 12 GB RX 6750 XT), or offload `token_embd` plus Prelude and Coda layers to system RAM (`-ot`) while keeping the 3x-looped Core `blk.6..17` inside 8 GB VRAM as voice, tool, or verification workers. One boundary stays honest: `llama-server` `.bin` snapshots expect the same model, quant, and engine build, whereas `.ikv` and `WHT-KV4` cartridges are built on backend-portable math (I have only tested them on ROCm so far).

All of it runs offline on one consumer card, and none of it depends on someone else's server staying up.

## 10. Standing on the Shoulders of Giants ("SoG"! Get it?)

Everything here builds on work shared openly by the Inkling community:

- Thinking Machines Lab ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) for releasing an Apache-2.0 looped Zero-RoPE MoE model.
- `ggml-org/llama.cpp` ([repo](https://github.com/ggml-org/llama.cpp)) for the tensor engine, server, and HIP backend underneath it all.
- President Goku / Zack Frank ([`@presidentgoku.bsky.social`](https://bsky.app/profile/presidentgoku.bsky.social), [`construct-llama-hive`](https://github.com/godspede/construct-llama-hive), [`inkling-llama-hive`](https://github.com/godspede/inkling-llama-hive), [`famelos.com`](https://famelos.com/inkling-hive/inkling-hive-frontier.html)) for the CUDA fusions, Rademacher WHT-128, `gguf_stream_requant_multi`, `kv_arena`, `ikv_wht`, `RWHT128` Core rotation, `DFlash2-Mix`, and `MFlashKV v2`.
- Eris ([`@eriskii.net`](https://bsky.app/profile/eriskii.net), [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky), [`Eriskii/inkling-ikv`](https://github.com/Eriskii/inkling-ikv), [research](https://eriskii.net/research/inkling-ikv)) for the Zero-RoPE `.ikv` cartridge format, `WHT-KV4`, `DC_mean` sink folding, 2-bit sketches, `DSpark` exact acceptance, and the haiku/parity test discipline.
- Makdok ([`Makdok/llama.cpp-inkling2-amd`](https://github.com/Makdok/llama.cpp-inkling2-amd)) for native AMD RDNA3 `NVFP4` (`type 40`) FP16 WMMA kernels, far-banded attention, and `INKLING2_CACHE_TAIL`.
- Jake Mannix ([`jakemannix/erisinky`](https://github.com/jakemannix/erisinky/tree/multi-backend), [`Compressed-GGUF`](https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF)) and Dave ([`@dave.9000ish.uk`](https://bsky.app/profile/dave.9000ish.uk), [`dave-9000ish/inkling-lab`](https://github.com/dave-9000ish/inkling-lab)) for bringing `erisinky` and `.ikv` workflows to Linux AMD ROCm (`gfx1031`) and mapping out `hipGraph` behavior.
- Orual ([`@nonbinary.computer`](https://bsky.app/profile/nonbinary.computer), [`orual/inkspren`](https://github.com/orual/inkspren)) for RDNA4 `gfx1201` ROCm work (`145.6 tok/s`, `ColdCache`), `address_space(1)` `flat_load` elimination notes, and the `-ot token_embd.weight=CPU` placement idea behind Rung 6.
- Bluesky and GitHub contributors tracked in [`community-sweep.md`](research/community-sweep.md): Iska ([`@iskamag.com`](https://bsky.app/profile/iskamag.com)), Mei ([`@mei.computer`](https://bsky.app/profile/mei.computer), [`tijs/mei`](https://github.com/tijs/mei)), Chris Patil ([`@donotgogently.bsky.social`](https://bsky.app/profile/donotgogently.bsky.social)), Josh Landau ([`@jslandau.cc`](https://bsky.app/profile/jslandau.cc)), Ant Stanley ([`@iamstan.dev`](https://bsky.app/profile/iamstan.dev)), Tima Kunayev ([`@dj.kz`](https://bsky.app/profile/dj.kz)), Amy Tobey ([`@renice.bsky.social`](https://bsky.app/profile/renice.bsky.social), [`tobert/nagaya`](https://github.com/tobert/nagaya)), and Oskar ([`@austegard.com`](https://bsky.app/profile/austegard.com)).

## 11. Your turn to play

You can spin up any preset or play with `.bin` and `.ikv` cartridges using [`docs/cartridges-and-presets.md`](cartridges-and-presets.md). If you are adapting this repo to another AMD GPU (`8 GB to 48+ GB`, RDNA 2, RDNA 3, RDNA 3.5 APU, RDNA 4, or CDNA) or handing it to a coding agent, start with [`AGENTS.md`](../AGENTS.md), [`CLAUDE.md`](../CLAUDE.md), and [`docs/getting-started.md`](getting-started.md). On a 16 GB card (RX 9070 XT, 7800 XT, 6800 XT), begin from `UD-IQ3_XXS` (`10.9 GiB`) with `-ot token_embd.weight=CPU` and `-ctk q8_0 -ctv q4_0`. RDNA 2 has no FP16 WMMA, so Makdok's fast paths fall back, and [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky/tree/multi-backend) on Linux is the better first stop. The [VRAM tier table](getting-started.md#2-vram-tier-playbook-windows-wddm-vs-linux-rocm) covers 8 GB to 48 GB. For full postmortems and complete benchmark tables, read [`docs/lessons-learned.md`](lessons-learned.md) (`LL-01` through `LL-17`) and [`docs/results.md`](results.md). And the next time I dig an 8 GB NVIDIA card out of a drawer for an `inkling-SoG-CUDA` sequel, the same 4-tier gate is waiting.
