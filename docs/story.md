# Chasing the Red Inkling Dragon: up to 174 tok/s or 256k context on one AMD GPU

## 1. Oooh, a shiny new toy!

**Inkling-2-Mini**, from [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini), just hit the shelves. It has `26.4B` total parameters and `3.8B` active parameters, with a useful twist: its middle layers get three turns through the computation. Six opening layers, twelve middle layers used three times, and six closing layers give it 48 passes of depth from 24 layers of weights.

Forty of those passes attend to a recent window of `1,024` tokens. The other eight have global attention and can look across the longer context. They use Zero-RoPE (`rope_dim = 0`), so their cached keys don't carry rotary position encoding. Only the global part grows with the full context length. The [architecture and benchmark notes](benchmark-spec.md) have the details.

I wanted to get those repeated passes running well on AMD. I also wondered whether the global cache could hold a document I could save and plug into another conversation. Without rotary position encoding, perhaps two such documents could work together. The cache still depends on the model and the context that produced it, so I needed to test that.

I'd been following [President Goku](https://bsky.app/profile/presidentgoku.bsky.social)'s CUDA work and [Eris](https://bsky.app/profile/eriskii.net)'s Metal experiments. My machine has a 24 GB Radeon RX 7900 XTX (`gfx1100`) and runs Windows 11. The desktop and browser tabs were still there, taking their share of memory.

## 2. Wait, imagine what you could do with this at home

I wanted a character whose backstory I wouldn't have to feed in again every time. A prepared workshop manual would be handy too, or a campaign setting. Then I wanted to try loading two references together: a harbor dossier and an engineering handbook, with questions about both and, eventually, questions that needed both.

For coding agents, I had a similar idea. Prepare a project brief once, then let several agents start from it and follow different debugging or planning paths. Keep the prepared states in RAM or on storage between uses, and bring them back to the GPU when needed.

The character experiment worked well. With the prepared state in warm RAM, a roughly 16k-token prompt started getting an answer in about **0.6 seconds instead of ten**. The two-cartridge experiment worked in a fresh session too. Some of the other ideas still need work.

> **Want to try this with your coding agent?** Open [the repository](https://github.com/lbotinelly/inkling-SoG-ROCm) in your coding agent and ask:
>
> “Read [`AGENTS.md`](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/AGENTS.md) and [`docs/getting-started.md`](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/docs/getting-started.md). Inspect my machine, choose a conservative supported path, and help me get a first character cartridge working. Consult the lessons learned as you go, and tell me what you verified.”

Start with a small saved brief in the [first-experiment guide](getting-started.md#first-experiment). The launcher has an OpenAI-compatible endpoint for clients such as SillyTavern or Open WebUI. You'll need compatible engine builds and GGUFs; your agent can follow the [bootstrap guide](getting-started.md) and [pinned build recipes](../patches/README.md).

<div class="inkling-adventure" id="choose-your-route" role="navigation" aria-labelledby="adventure-title">
  <p class="inkling-adventure-kicker">A fork in the story</p>
  <p class="inkling-adventure-title" id="adventure-title"><strong>Choose your route</strong></p>
  <p class="inkling-adventure-scene">To your left: an eye-watering wall of benchmarks, kernel notes, and a suspicious graph toggle. To your right: a workbench covered in memory cartridges. What do you inspect first?</p>
  <div class="inkling-adventure-choices">
    <p class="inkling-choice-wrap">
      <a class="inkling-choice" href="#engine-room-route">
        <span class="inkling-choice-kicker">Route 01 · The engine room</span><br>
        <strong class="inkling-choice-title">Investigate the machinery</strong><br>
        <span class="inkling-choice-detail">Kernel tricks, quantization, and the WDDM dragon.</span><br>
        <span class="inkling-choice-sections">Sections 3 to 6</span>
      </a>
    </p>
    <p class="inkling-choice-wrap">
      <a class="inkling-choice inkling-choice-workbench" href="#workbench-route">
        <span class="inkling-choice-kicker">Route 02 · The workbench</span><br>
        <strong class="inkling-choice-title">Play with the cartridges</strong><br>
        <span class="inkling-choice-detail">A saved character, reusable memories, and Lego brains.</span><br>
        <span class="inkling-choice-sections">Sections 7 and 8</span>
      </a>
    </p>
  </div>
  <p class="inkling-adventure-footnote">You can always come back and take the other route.</p>
</div>

<p class="inkling-route-arrival" id="engine-room-route"><em>You chose the engine room. Mind the memory cliff.</em> <a href="#choose-your-route">Back to the fork</a></p>

## 3. First, build a lie detector (Windows WDDM will lie to you)

My desktop occupied roughly `3.8 to 5.1 GiB` of the card before inference started. When a large run exceeded the available dedicated memory, Windows kept it going through shared system memory over PCIe. The process stayed alive, producing about `2 tok/s`. "Still running" was a pretty low bar. The [incident log](lessons-learned.md) has the measurements and fixes.

![Three-headed dragon meme: DRM and Metal look fierce, while WDDM has a goofy face with its tongue out.](images/drm-metal-wddm-dragons.webp)

The [benchmark harness](../bench/run_baseline.py) gives each experiment a few familiar tests:

1. Compare next-token behavior on ten short prompts against a weight-matched FP16-KV reference. Use token IDs, including for special tokens that display as empty strings. The main diagnostic compares the first prediction at the same prefix; once two generated sentences diverge, their later probabilities describe different continuations.
2. Hide a passkey at a known position in a long input and ask the model to retrieve it.
3. Request 1,024 tokens of prose and check for repetition. A short answer can miss a model that gets stuck in a loop.
4. Record dedicated and shared GPU memory. If a counter isn't available, leave it unknown.

I want all four checks before recommending a configuration. The newer frontier probes later in the story have only had their smaller, specific checks so far.

The [results table](results.md) follows the configurations from stock engines through Makdok, the Hive HIP port, and the combined long-context work. Each is called a rung. Older fidelity scores that used token strings are provisional. The depth sweeps are single runs on AMD driver `32.0.32029.2010`; I wouldn't read much into small differences. The [specification](benchmark-spec.md) has the full method.

On the baseline run, Vulkan prefilled at `58.86 tok/s`, while ROCm/HIP reached `2,408.48 tok/s` and decoded at `82.19 tok/s`. FP16 KV still limited the practical window to around `20k`.

## 4. Two flavors of wizardry: raw RDNA3 speed vs. surgical 4-bit KV

### Track A: Makdok makes the 7900 XTX fly

[Makdok's Inkling fork](https://github.com/Makdok/llama.cpp-inkling2-amd) uses native `NVFP4` handling, FP16 WMMA kernels, fusions, and attention paths tuned for RDNA3. With it, FP16-KV decode reached `111.18 tok/s`, and the eight-stream batched benchmark reached `375.76 tok/s` aggregate in the [recorded ladder](results.md).

Reading the prompt before answering is called prefill. A tuned 2,048-token prefill run reached `4,460.26 tok/s` in the [corrected ablation](../results/ablation_rdna3_tunables_v2_win.json), cutting the wait while the model reads a character sheet or project brief.

DSpark adds speculative decoding: a small model drafts several tokens, and the larger model checks them. When the drafts are accepted, the system advances several tokens in one verification pass. It helps if that check costs less than generating each token through the larger model alone.

The historical [Rung 2c](../results/rung2c_makdok_hip_dspark_win.json) reached `173.97 tok/s` on a 61-token prompt, with original `UD-Q4_K_M` weights and a draft maximum of 3. The current `companion-turbo` preset uses different weights and draft settings. As the context fills, speed falls: [probes of the `companion` configuration](../results/probe_dspark_populated_ctx_win.json) recorded about `105 tok/s` at `7.5k` actual input tokens, `104` at `29.7k`, `91` at `59.2k`, and `82` at `88.7k`. All four needle checks passed.

![Decode throughput across the recorded configurations](charts/decode_ladder.png)

I also managed to compare graphs-on with graphs-off while leaving graphs disabled in both arms. `GGML_CUDA_DISABLE_GRAPHS="0"` still disables them: the engine checks whether the variable exists. In the [corrected comparison](../results/ablation_rdna3_tunables_v2_win.json), I removed it for the ON arm. Graphs-off single-stream decode recorded `108.55` versus `104.98 tok/s`, while graphs-on was slightly ahead in the eight-stream benchmark.

For a second engine, I tried [Jake Mannix's `erisinky` branch](https://github.com/jakemannix/erisinky/tree/multi-backend). Its Windows HIP run passed the self-tests and haiku checks at `26.2 tok/s`.

### Track B: Turn the vectors before squeezing them

A few large channels in a cache vector can be awkward for a coarse quantization grid. An orthogonal rotation spreads their influence across coordinates before quantization.

Goku uses a Rademacher-signed, 128-point Walsh-Hadamard rotation, or `WHT-128`, in [construct-llama-hive](https://github.com/godspede/construct-llama-hive). I ported that live KV work, along with the stack's CUDA fusions and attention optimizations, to HIP for the XTX.

Early builds compiled and produced text while skipping work I thought I'd enabled. Wave32 code needed 64-bit shuffle masks in this ROCm SDK. An availability check recognized `CUDA` but overlooked `ROCm`, and a hardware condition kept the fast attention branch from selecting the AMD route. The fixes are in the [HIP patch](../patches/construct-llama-hive-hip-gfx1100.patch) and [LL-06/LL-07 notes](lessons-learned.md).

With those paths working, the `0001` through `0003` comparison improved decode from `45.84` to `65.37 tok/s`, with GQA-3 off in both arms. My first WHT comparison had two problems: empty-string token collisions in the metric code, and different weights as well as different KV configurations. A review caught both. I kept the old runs and repeated the test with matching weights.

On identical `IQ4_NL-requant` weights, the [token-ID comparison](../results/ablation_wht128_matched_iq4nl_requant_win.json) brought the next-token probabilities closer to the FP16-cache reference. Step-zero top-K KL measures that difference; it fell from `0.5122` without rotation to `0.3886` with WHT/Rademacher, a `24.1%` reduction. Greedy agreement moved from `195/320` to `203/320`. The full traces are saved. This test covers ten short prompts; it doesn't establish broader long-context quality.

![Matched live-KV comparison and separate offline cartridge-codec results](charts/kv_fidelity_vs_vram.png)

## 5. Smashing through the 131k wall all the way to 256k

The original `15.31 GiB` Makdok GGUF ran at `87.50 tok/s` at `64k`. At `131k`, it fell to `2.03 tok/s`, with roughly `1.8 GiB` of additional shared GPU memory.

I started with Goku's streaming re-quantizer. Reducing the four final coda layers and the embedding table reclaimed about 1.05 GiB while leaving Makdok's native `NVFP4` layers intact. Those final layers run once per token; the middle twelve run three times. The down-projection dimension is `1152`, which works with 32-element quantization blocks but not 256-element K-quant blocks. The [recipe](../patches/README.md) and [LL-11](lessons-learned.md) list the compatible choices.

Orual's [inkspren experiments](https://github.com/orual/inkspren) suggested another place to look: host-map `token_embd.weight` with `-ot token_embd.weight=CPU`. That freed roughly 362 MiB in the comparison, with little change in decode speed. Most inference stayed on the GPU; the embedding table was on the CPU side.

At `262,144` depth, the temporary workspace was still too large. Changing the microbatch from `-ub 1024` to `-ub 512` avoided the large scratch-memory spill. The combined [Rung 6 result](results.md) reached `55.53 tok/s`, with shared-memory growth of about `170 MiB` instead of several gigabytes.

Then I hid passkeys in the input. The [recall probe](../results/frontier_256k_needle_win.json) calibrated the length through the tokenizer and recovered passkeys at 10%, 50%, and 90% of approximately 240,000 actual input tokens. All three passed, with subsequent decode at `58.30 to 60.13 tok/s`. Each cold prefill took about 186 seconds.

The `262,144`-token run measured capacity and throughput; the three retrieval tests used around `240k` actual input tokens. After waiting three minutes for each input to be read, I wanted to save that state for the next question.

![Historical context-depth performance; the separate frontier probe adds approximately 240k-token retrieval](charts/context_depth_curve.png)

DSpark's two windowed runs near that limit found the passkey, but decoded at only `13 to 14 tok/s` and exceeded the experiment's shared-memory threshold. Their prompt and output lengths differed from the ordinary long-context tests, so I can't pin the slowdown on one cause. I'd use the non-speculative `longctx` path near the card's capacity ceiling for now.

## 6. When the lie detector saved me from myself

After [Iska](https://bsky.app/profile/iskamag.com) reported encouraging results from dropping KV on selected SWA layers, I tried dropping the first ten. A short microbenchmark improved from `90.86` to `99.95 tok/s`, and a small needle test passed. Then the long prose test accumulated 106 near-duplicate matches and started looping. I [recorded the failure](lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping) and dropped that setting. Iska had selected particular layers; my unselective early-layer drop didn't test that approach.

In the [Makdok lever probes](../results/frontier_makdok_levers_win.json), a `4,096`-token draft window changed measured decode at `88,691` input tokens from `37.04` to `67.83 tok/s` and the whole request from `53.80` to `46.76 seconds`. At `29,662` tokens, the same setting slowed decode from `105.72` to `90.55`. A `16,384` draft window gave the shortest whole-request time in the longer test.

Raising `INKLING2_FAR_Q8_HEADS` from 2 to 8 shortened cold requests at `88.7k` and `110.9k` by about `10 to 11%`, at a cost of roughly `314 MiB`. Prefill improved in both cases. Decode improved at `88.7k` but slowed at `110.9k`.

With eight concurrent HTTP requests, a hybrid DSpark experiment reached `218.72` aggregate generated tok/s with graphs on, versus `187.98` with them off. Graphs were slower at the lower tested concurrency levels. These timings include HTTP request processing and mixed answer lengths, so they measure a different workload from the earlier batched microbenchmark.

The draft-window and FAR-head sweeps retained all 14 tested needles. Their output hashes changed, though, and they still need the matched-fidelity and prose checks before becoming a new default. These were single-pass frontier runs.

Goku's later [Hive work](https://github.com/godspede/inkling-llama-hive) also suggested rotating weights. An [offline `RWHT128` check](../bench/eval_rwht128_weights.py) reduced block-32 quantization error by `9.62%` on average across eight tested matrices. The presets don't use those rotated weights yet.

<p class="inkling-route-arrival" id="workbench-route"><em>You chose the workbench. Kaelen has been expecting you.</em> <a href="#choose-your-route">Back to the fork</a></p>

## 7. Blow into the cartridge and hit play

<a id="8-so-was-all-this-tinkering-worth-it"></a>

Kaelen Vance, lantern-warden of Oakhaven, has a favorite quiet tavern, the Copper Astrolabe, and an oath to keep the harbor beacon lit until the third tide. I gave him a long Markdown character sheet and asked for an answer in character. I wanted to come back to that backstory without waiting for the model to read the whole thing again.

A KV cache stores computations from earlier tokens for attention to reuse. Save a compatible snapshot and you can resume from it. Ordinary models can reuse saved prefixes too. For separately prepared memories, I wanted to try Inkling's global attention layout.

In the [character demonstration](../results/demo_vanilla_vs_kitted_character_v2_win.json), vanilla ROCm and the kitted companion (the tuned server configuration used for the experiment) received the same 15,962-token prompt and a 192-token response budget:

| Route | Time to first content | Completed response |
|---|---:|---:|
| Vanilla ROCm, cold prompt | `10.35 s` | `12.97 s` |
| Kitted companion, cold prompt | `5.83 s` | `7.95 s` |
| Kitted companion, warm RAM slot | **`0.62 s`** | **`2.50 s`** |
| Kitted companion, saved `.bin` file | `1.34 s` estimate | `3.47 s` estimate |

Kaelen remembered the tavern and oath in every arm. The warm-RAM result was timed directly at the streaming client: a `16.6x` speedup in time to first content versus vanilla ROCm.

The archived file-restoration timings are estimates. They add the server's restore duration to client stream timing, omit restore-request overhead, and may benefit from OS file caching. The current runner measures client elapsed time for both phases.

![Character response timings, with archived NVMe estimates labeled separately](charts/vanilla_vs_kitted_payoff.png)

### What exactly goes on the shelf?

Start with `llama-server`'s full slot snapshot: a `.bin` that requires a matching model, build, and cache settings. In the [earlier slot benchmark](results.md), a `28,691`-token prefix took `10.06 s` to prefill and `118.2 ms` to restore from RAM. Generating an answer comes after that preparation.

Hive's `kv_arena_cli` [restored `126,501` tokens from DRAM](../results/rung4b_hive_cartridges_v2_win.json) in `159.17 ms`, then reproduced ten continuation token IDs exactly. The comparable cold prefill took `129.37 s`. A raw `.ikv` file load was timed too, but the query afterward hit an upstream bug: cached logits were unavailable.

The [managed Tier-2 test](../results/frontier_lego_brains_win.json) used a `497.79 MiB`, `37,966`-token state, too large for its `256 MiB` RAM-cache cap. It was evicted into the file-backed tier and reloaded in `303.22 ms`. Reloading restored the cached logits as well as the state. All 16 continuation token IDs matched the control, including the planted codeword. This worked within the same process, through the managed cache; the separate raw-file query bug remains open.

The [cartridge playbook](cartridges-and-presets.md) covers these routes. For a small first try, [save a brief, clear the slot, and ask a question after restoring it](getting-started.md#first-experiment).

## 8. Lego brains: bring two memories to the conversation

For the two-cartridge test, I made synthetic harbor and engineering references, about `27.5k` tokens between them, with a few facts buried in repeated background text. The harbor reference contained the Copper Astrolabe and beacon ID `AMBER-742`; the engineering reference supplied berth `Pier Nine-West` and turbine serial `COBALT-918`. I prefilled each document independently and saved its global KV as a `GKV1` cartridge. These contain global memory and differ from the full `.bin` slot snapshots above.

The [Lego Brains runner](../bench/run_frontier_lego_brains.py) dropped the original sessions, created a fresh 37-token live session, and injected both cartridges. In the [recorded run](../results/frontier_lego_brains_win.json), the question asked for all four facts without providing the answers.

| Preparation route | Preparation time | Facts recalled |
|---|---:|---:|
| Inject A, then B from RAM | **`96.39 ms`** | `4/4` |
| Inject B, then A from RAM | `98.65 ms` | `4/4` |
| Inject A, then B from files | `356.13 ms` | `4/4` |
| Prefill both documents together as text | `19,475.02 ms` | `4/4` |

Both RAM loading orders produced the same answer text as the cold control. The file-backed route formatted the list differently but kept all four facts.

The times above cover attachment and prefill. Processing the question wasn't fully timed, and generating the answer took another roughly `1.1 to 1.2 seconds`. I tested one synthetic pair. The combined run also exceeded the current shared-memory threshold, so it doesn't yet qualify as a serving preset.

I'd like to try two packs that disagree about a date, or a rules pack and a character's history used together to write a scene. Those would test conflict handling and reasoning across documents. Larger collections still need testing too: how many packs can I attach before recall starts to suffer?

To try the existing probe, change a fact or reverse the loading order while keeping the model and cache configuration fixed. Then write a question that needs something from both documents.

## 9. Remember those wild ideas from Section 2?

A separate synthetic Python `TwoTierWhtPool` has indexed `3.12M` token positions across RAM and buffered storage, and the [HIP page-scan test](../results/rung4b_hive_cartridges_v2_win.json) scans `256k` compressed sketches in `1.474 ms`. These are storage and kernel measurements. I still need to connect memory selection to live attention paging, with ideas from MFlashKV and [Mei](https://github.com/tijs/mei) to investigate.

I'd also like to put the spare smaller GPUs to work while the XTX carries a large context. So far, these runs cover one AMD machine. Cartridge interchange across backends is untested.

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

The [bootstrap guide](getting-started.md#first-experiment) walks your coding agent through the host checks and a first saved brief. After that, you can try composition, managed reload, long-context recall, or [workload tuning](../bench/run_frontier_makdok_levers.py). The frontier runners launch full experiments and need the documented Windows builds and weights. Use the guide's fresh output paths to avoid overwriting the published measurements. Run one GPU workload at a time, and stop the serving process before starting a benchmark.

For a small first cartridge, start the compatible companion server and use a second PowerShell terminal:

```powershell
$cart = "first-" + [guid]::NewGuid().ToString("N")
python scripts/cartridge.py bake --name $cart --text "Mara repairs radios at the Copper Astrolabe. Her beacon code is AMBER-742."
python scripts/cartridge.py erase --slot 0
python scripts/cartridge.py ask --name $cart --question "Where does Mara work, and what is her beacon code?"
```

This saves a tiny `.bin` and checks the save/restore loop. The Kaelen benchmark uses a much longer character sheet. Once this works, replace the brief with a short file of your own, then grow it and watch how much prefill work reuse avoids. The [cartridge guide](cartridges-and-presets.md) explains the commands. Your agent also has [AGENTS.md](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/AGENTS.md), [CLAUDE.md](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/CLAUDE.md), and the [incident log](lessons-learned.md) to consult when something goes wrong.

For different hardware, check the [VRAM playbook](getting-started.md#2-vram-tier-playbook-windows-wddm-vs-linux-rocm). It separates local measurements from community results and projections. Use it to choose a first configuration, then measure your own machine.

There are plenty of knobs left to turn, and that 8 GB NVIDIA card in the drawer can wait for its own sequel.
