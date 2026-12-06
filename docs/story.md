# Chasing the Red Inkling Dragon: up to 174 tok/s or 256k context on one AMD GPU

## 1. Oooh, a shiny new toy!

I wanted to find out what an unusual little model could do on the gaming PC already on my desk. A few experiments later, I was saving a character's backstory, loading it again, and attaching two independently prepared reference cartridges to a fresh conversation. The fast tokens were welcome. Being able to play with what the model remembered was what kept me at the keyboard.

The model is **Inkling-2-Mini**, from [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini). It has `26.4B` total parameters and `3.8B` active parameters, with a useful twist: its middle layers get three turns through the computation. Six opening layers, twelve middle layers used three times, and six closing layers give it 48 passes of depth from 24 layers of weights.

Its attention has a similarly interesting split. Forty passes keep a small recent window of `1,024` tokens; eight global passes can look across the longer context. Those eight use **Zero-RoPE** (`rope_dim = 0`), so their cached keys do not carry rotary position encoding. Only that smaller global part grows with the full context length. The [architecture and benchmark notes](benchmark-spec.md) go into the details.

That suggested two kinds of tinkering. Could I make all those repeated passes run well on AMD? And could I save useful pieces of the model's computed memory, reload them, perhaps even combine them? A cache still depends on the model and the context that produced it; missing position encoding is an invitation to test composition. The two-cartridge experiment later in this story is the first small result from following that invitation.

After reading [President Goku](https://bsky.app/profile/presidentgoku.bsky.social)'s CUDA work and [Eris](https://bsky.app/profile/eriskii.net)'s Metal experiments, I brought my own machine to the party: a **24 GB Radeon RX 7900 XTX (`gfx1100`), running Windows 11**, with the usual desktop and browser tabs taking their share of memory.

## 2. Wait, imagine what you could do with this at home

Before the compiler flags, here was the wish list:

- **A shelf of characters and reference packs.** Give a companion a backstory, save the prepared state, and return to it later. Keep a workshop manual or a campaign setting beside it.
- **Conversations with more than one prepared memory.** Load a harbor dossier and an engineering handbook, then ask about both. Eventually, try questions that require the two to work together.
- **Several agents starting from the same brief.** Prepare a project once, then explore different debugging or planning paths from that starting point.
- **Memory that can move between GPU, RAM, and storage.** Keep the expensive work of reading a document available when the next conversation needs it.

The work below gets several of those ideas onto the bench. By the end, a character with a roughly 16k-token prompt starts answering in about **0.6 seconds instead of ten**, and a fresh session recalls facts from two separately prepared cartridges. There are also some useful failures, because a new knob is much more interesting when you can tell what it actually changed.

> **Want to try this with your coding agent?** Open [the repository](https://github.com/lbotinelly/inkling-SoG-ROCm) in your coding agent and ask:
>
> “Read [`AGENTS.md`](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/AGENTS.md) and [`docs/getting-started.md`](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/docs/getting-started.md). Inspect my machine, choose a conservative supported path, and help me get a first character cartridge working. Consult the lessons learned as you go, and tell me what you verified.”

The [first-experiment guide](getting-started.md#first-experiment) starts with a small saved brief, then offers the larger experiments. The launcher exposes an OpenAI-compatible endpoint for clients such as SillyTavern or Open WebUI. Compatible engine builds and GGUFs come first; the [bootstrap guide](getting-started.md) and [pinned build recipes](../patches/README.md) give the agent that map.

## 3. First, build a lie detector (Windows WDDM will lie to you)

Before changing kernels, I wanted four answers: did the model still behave sensibly, find the buried fact, finish a paragraph without looping, and stay inside a workable memory budget?

Windows made the last question important almost immediately. My desktop occupied roughly `3.8 to 5.1 GiB` of the card before inference started. When a large run exceeded the available dedicated memory, it kept going through shared system memory over PCIe. A model that had been comfortably conversational could sink to about `2 tok/s`. The process was alive; the conversation was going to take a while. The [incident log](lessons-learned.md) records the measurements and fixes.

![Three-headed dragon meme: DRM and Metal look fierce, while WDDM has a goofy face with its tongue out.](images/drm-metal-wddm-dragons.webp)

The [benchmark harness](../bench/run_baseline.py) gives each experiment a few familiar tests:

1. **Compare the next-token behavior.** Ten short prompts run against a weight-matched FP16-KV reference. Token IDs matter here, including special tokens that display as empty strings. The main diagnostic compares the first prediction at the same prefix; once two generated sentences diverge, comparing their later probabilities answers a different question.
2. **Hide a fact and ask for it back.** A passkey goes at a known position in a long input. Can the model retrieve it?
3. **Let it talk for a while.** A 1,024-token prose request and repetition checks can expose trouble a short answer misses.
4. **Watch the memory counters.** Record dedicated and shared GPU memory, and leave unavailable observations unknown.

These checks are the route from an interesting setting to a configuration I can recommend. The newer **frontier probes** later in the story are smaller experiments with explicitly limited checks; they are still candidates for that fuller process.

Each historical configuration is a rung in the [results table](results.md): stock engines first, then Makdok, the Hive HIP port, and the combined long-context work. Older string-key fidelity scores are marked provisional. Depth sweeps are single runs on AMD driver `32.0.32029.2010`, so small differences deserve a light touch. The [specification](benchmark-spec.md) has the full method.

The first large effect was easy to see. On the recorded baseline, Vulkan prefilled at `58.86 tok/s`, while ROCm/HIP reached `2,408.48 tok/s` and decoded at `82.19 tok/s`. FP16 KV still limited the practical window to around `20k`. There was plenty left to play with.

## 4. Two flavors of wizardry: raw RDNA3 speed vs. surgical 4-bit KV

### Track A: Makdok makes the 7900 XTX fly

[Makdok's Inkling fork](https://github.com/Makdok/llama.cpp-inkling2-amd) gave RDNA3 a much better route through the model: native `NVFP4` handling, FP16 WMMA kernels, fused work, and attention paths chosen for the card. In the [recorded ladder](results.md), FP16-KV decode reached `111.18 tok/s`, and the eight-stream batched benchmark reached `375.76 tok/s` aggregate.

Prefill, the work of reading the prompt before answering, also became a worthwhile knob. A tuned 2,048-token prefill run reached `4,460.26 tok/s` in the [corrected ablation](../results/ablation_rdna3_tunables_v2_win.json). Faster prefill is what makes a long character sheet or project brief less of a wait.

Then came **speculative decoding**. A small DSpark model drafts several tokens, and the larger model checks the proposal. Accepted drafts let the system advance by several tokens after a verification pass. The experiment is whether that shared checking costs less than producing each token through the larger model alone.

The historical [Rung 2c](../results/rung2c_makdok_hip_dspark_win.json) reached `173.97 tok/s` on a **61-token prompt**, with original `UD-Q4_K_M` weights and a draft maximum of 3. The current `companion-turbo` preset is related, but uses different weight/draft settings. For the `companion` configuration, [populated-context probes](../results/probe_dspark_populated_ctx_win.json) give a more useful sense of the curve: about `105 tok/s` at `7.5k` actual input tokens, `104` at `29.7k`, `91` at `59.2k`, and `82` at `88.7k`, with all four needle checks passing.

![Decode throughput across the recorded configurations](charts/decode_ladder.png)

Even the switches had something to teach me. `GGML_CUDA_DISABLE_GRAPHS="0"` still disables graphs because the engine checks whether the variable exists. A [corrected comparison](../results/ablation_rdna3_tunables_v2_win.json), removing it for the ON arm, recorded `108.55` versus `104.98 tok/s` in favor of graphs-off single-stream decode, while graphs-on was slightly ahead in the eight-stream benchmark. That is a useful reminder to inspect the setting a process received.

I also tried [Jake Mannix's `erisinky` branch](https://github.com/jakemannix/erisinky/tree/multi-backend) as a second engine. Its Windows HIP run passed the recorded self-tests and haiku checks at `26.2 tok/s`. Having another implementation to compare was useful even when it did not lead this particular speed chart.

### Track B: Turn the vectors before squeezing them

What if the values in a cache vector were arranged more evenly before quantization? A few large channels can be awkward for a coarse grid. An orthogonal rotation spreads their influence across coordinates, giving the quantizer a less lopsided job.

That is the attraction of Goku's **Rademacher-signed, 128-point Walsh-Hadamard rotation**, or `WHT-128`, in [construct-llama-hive](https://github.com/godspede/construct-llama-hive). Its live KV work sits alongside CUDA fusions and attention optimizations. I ported that stack to HIP so the same ideas could get a turn on the XTX.

The port had three memorable catches. Wave32 code still needed **64-bit shuffle masks** in this ROCm SDK. An availability check recognized `CUDA` but overlooked `ROCm`. And a fast attention branch was hidden behind a hardware condition that never selected the AMD route. Early builds compiled and produced text while skipping work I thought I had enabled. The [HIP patch](../patches/construct-llama-hive-hip-gfx1100.patch) and [LL-06/LL-07 notes](lessons-learned.md) preserve the details for the next agent.

Once those paths were working, the recorded `0001` through `0003` comparison improved decode from `45.84` to `65.37 tok/s`, with GQA-3 off in both arms. The WHT question needed its own controlled comparison. A review caught empty-string token collisions in the first metric implementation and a comparison that changed both weights and KV configuration. I kept those old runs as history and repeated the relevant test.

On **identical `IQ4_NL-requant` weights**, the [new token-ID comparison](../results/ablation_wht128_matched_iq4nl_requant_win.json) brought the next-token probabilities closer to the FP16-cache reference. Step-zero top-K KL, a measure of that difference, fell from **`0.5122` without rotation to `0.3886` with WHT/Rademacher**, a `24.1%` reduction. Greedy agreement moved from `195/320` to `203/320`. This is a diagnostic across ten short prompts, with the full traces saved; broader long-context quality is another experiment.

![Matched live-KV comparison and separate offline cartridge-codec results](charts/kv_fidelity_vs_vram.png)

This is one of my favorite kinds of knob: keep the model fixed, change how its cache is represented, and inspect what survives the squeeze.

## 5. Smashing through the 131k wall all the way to 256k

The original `15.31 GiB` Makdok GGUF ran at `87.50 tok/s` at `64k`, but a `131k` run fell to `2.03 tok/s` with roughly `1.8 GiB` of additional shared GPU memory. I started looking for memory I could shrink, move, or stop allocating in the first place.

Three changes addressed three different budgets:

1. **Shrink some stored weights.** Goku's streaming re-quantizer let me reduce the four final coda layers and the embedding table while keeping Makdok's native `NVFP4` layers intact. Those final layers run once per token; the middle twelve run three times. The change reclaimed about **1.05 GiB**. One alignment trap mattered: the down-projection dimension is `1152`, which works with 32-element quantization blocks but not 256-element K-quant blocks. The [recipe](../patches/README.md) and [LL-11](lessons-learned.md) identify the compatible choices.
2. **Move a small piece of work.** Orual's [inkspren experiments](https://github.com/orual/inkspren) suggested host-mapping `token_embd.weight` with `-ot token_embd.weight=CPU`. The recorded comparison freed roughly **362 MiB** with little change in decode speed. Most inference remained on the GPU, with this embedding table on the CPU side.
3. **Reduce temporary working space.** At `262,144` depth, changing the microbatch from `-ub 1024` to `-ub 512` avoided the large scratch-memory spill. The combined [Rung 6 result](results.md) recorded **`55.53 tok/s`**, with shared-memory growth of about `170 MiB` rather than the earlier multi-gigabyte cliff.

The distinction between fitting a sequence and finding something inside it became the next experiment. The [new recall probe](../results/frontier_256k_needle_win.json) calibrated its input through the tokenizer and recovered passkeys at 10%, 50%, and 90% of approximately **240,000 actual input tokens**. All three passed; subsequent decode ran at `58.30 to 60.13 tok/s`. Cold prefill took about **186 seconds** each.

So there are two results to keep straight: a `262,144`-token capacity/throughput run, and three retrieval tests around `240k` actual input tokens. The latter extends the earlier recall checks considerably. It also makes the appeal of saved state obvious: after spending three minutes reading a large input, I would like to keep that work.

![Historical context-depth performance; the separate frontier probe adds approximately 240k-token retrieval](charts/context_depth_curve.png)

I tried DSpark near that limit too. Its two windowed runs found the passkey, but decoded at only `13 to 14 tok/s` and exceeded the experiment's shared-memory threshold. Prompt and output lengths differed from the ordinary long-context tests, so this does not isolate a single cause. For now, the non-speculative `longctx` path supplies the stronger result near the card's capacity ceiling.

## 6. When the lie detector saved me from myself

Some experiments are useful because you decide not to keep them.

After [Iska](https://bsky.app/profile/iskamag.com) reported encouraging results from dropping KV on selected SWA layers, I tried a simpler version that dropped the first ten. A short microbenchmark improved from `90.86` to `99.95 tok/s`, and a small needle test passed. Then the long prose test accumulated **106 near-duplicate matches** and started looping. The [failure record](lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping) belongs beside the successful experiments. My unselective early-layer drop failed; Iska's chosen-layer approach remained a separate idea.

The newer [Makdok lever probes](../results/frontier_makdok_levers_win.json) give a gentler version of the same lesson: a setting can be good for one conversation and inconvenient for another.

- **How much should the drafter remember?** At `88,691` input tokens, a `4,096`-token draft window changed measured decode from `37.04` to `67.83 tok/s` and the whole request from `53.80` to `46.76 seconds`. At `29,662` tokens, the same setting slowed decode from `105.72` to `90.55`. A `16,384` draft window actually gave the shortest whole-request time in the longer test.
- **Where should extra memory help?** Raising `INKLING2_FAR_Q8_HEADS` from 2 to 8 shortened cold requests at `88.7k` and `110.9k` by about `10 to 11%`, at a cost of roughly `314 MiB`. Prefill improved in both cases; decode improved at `88.7k` but slowed at `110.9k`.
- **What happens when eight requests arrive together?** A hybrid DSpark experiment completed eight concurrent HTTP requests at `218.72` aggregate generated tok/s with graphs on, versus `187.98` with them off. Graphs were slower at the lower tested concurrency levels. This includes HTTP request processing and mixed answer lengths, so its numbers belong to a different workload from the earlier batched microbenchmark.

The draft-window and FAR-head sweeps retained all 14 tested needles, but their output hashes changed and they have not completed the matched-fidelity and prose checks needed for a new default. These are single-pass frontier observations. I like having a reason to choose a knob: a short chat, a long cold document, and a queue of requests ask different things of the card.

There is another experiment waiting on the bench: rotating **weights**, not just KV. An [offline `RWHT128` check](../bench/eval_rwht128_weights.py), inspired by Goku's later [Hive work](https://github.com/godspede/inkling-llama-hive), reduced block-32 quantization error by `9.62%` on average across eight tested matrices. The presets do not use those rotated weights yet. That gives the next live experiment a concrete question to answer.

## 7. Blow into the cartridge and hit play

<a id="8-so-was-all-this-tinkering-worth-it"></a>

Meet **Kaelen Vance, lantern-warden of Oakhaven**. He has a favorite quiet tavern, the Copper Astrolabe, and an oath to keep the harbor beacon lit until the third tide. I gave him a long Markdown character sheet and asked him to answer in character. Then I wanted to return to that prepared backstory without making the model read it from the beginning again.

A KV cache stores computations from earlier tokens that attention can reuse. A compatible saved snapshot lets you resume that state. Ordinary models can reuse saved prefixes too; Inkling's global attention layout makes additional experiments with separately prepared memory especially interesting.

In the [matched character demonstration](../results/demo_vanilla_vs_kitted_character_v2_win.json), every arm received the same **15,962-token prompt** and a **192-token response budget**:

| Route | Time to first content | Completed response |
|---|---:|---:|
| Vanilla ROCm, cold prompt | `10.35 s` | `12.97 s` |
| Kitted companion, cold prompt | `5.83 s` | `7.95 s` |
| Kitted companion, warm RAM slot | **`0.62 s`** | **`2.50 s`** |
| Kitted companion, saved `.bin` file | `1.34 s` estimate | `3.47 s` estimate |

All arms recalled the tavern and oath. The warm-RAM result is directly timed at the streaming client, a `16.6x` reduction in the wait for first content versus vanilla ROCm. The archived file-restoration estimates add the server's restore duration to client stream timing; they omit restore-request overhead, and OS file caching may help. The current runner measures client elapsed time for both phases. The warm slot was the part I wanted for everyday use: Kaelen could pick up the conversation almost immediately.

![Character response timings, with archived NVMe estimates labeled separately](charts/vanilla_vs_kitted_payoff.png)

### What exactly goes on the shelf?

The easiest starting point is `llama-server`'s full slot snapshot, a `.bin` tied to its model, build, and cache settings. In the [earlier slot benchmark](results.md), a `28,691`-token prefix that took `10.06 s` to prefill could be restored from RAM in `118.2 ms`. Those are preparation times; generating an answer is additional work.

The Hive `kv_arena_cli` opens up another set of experiments. Its [recorded DRAM test](../results/rung4b_hive_cartridges_v2_win.json) restored `126,501` tokens in `159.17 ms`, then reproduced ten continuation token IDs exactly. The comparable cold prefill took `129.37 s`. A raw `.ikv` file load was timed too, but its subsequent query hit an upstream bug when cached logits were unavailable.

The [new managed Tier-2 test](../results/frontier_lego_brains_win.json) found a working route through a different path. A `497.79 MiB`, `37,966`-token state exceeded a `256 MiB` RAM-cache cap, was evicted into the file-backed tier, and reloaded in `303.22 ms`. This route restored the cached logits as well as the state, and all **16 continuation token IDs matched** the control, including the planted codeword. It is a same-process managed-cache result; the separate raw-file query problem remains open.

The useful question is becoming tangible: which prepared states do I want close at hand, and which can wait on storage? The [cartridge playbook](cartridges-and-presets.md) covers the routes. The [first experiment](getting-started.md#first-experiment) uses a tiny brief, saves it, clears the slot, and asks a question after restoration.

## 8. Lego brains: bring two memories to the conversation

Saving one prepared document worked. The next question was more fun: **could I prepare two separately, attach both to a fresh conversation, and ask about both?**

I made two synthetic reference documents, about `27.5k` tokens between them, with a few facts buried in repeated background text. The harbor reference contained the Copper Astrolabe and beacon ID `AMBER-742`; the engineering reference supplied berth `Pier Nine-West` and turbine serial `COBALT-918`. Each document was prefilled independently, then its global KV was saved as a `GKV1` cartridge. These are global-memory packs, distinct from the full `.bin` slot snapshots above.

The [Lego Brains runner](../bench/run_frontier_lego_brains.py) dropped the original sessions, created a fresh 37-token live session, and injected the two cartridges. The question asked for all four facts without providing the answers. Here is the [recorded result](../results/frontier_lego_brains_win.json):

| Preparation route | Time for the recorded preparation operation | Facts recalled |
|---|---:|---:|
| Inject A, then B from RAM | **`96.39 ms`** | `4/4` |
| Inject B, then A from RAM | `98.65 ms` | `4/4` |
| Inject A, then B from files | `356.13 ms` | `4/4` |
| Prefill both documents together as text | `19,475.02 ms` | `4/4` |

The RAM arrangements produced the same answer text as the cold control. The file-backed route changed the list formatting and kept the facts. Reversing the RAM loading order worked in this example too. There is now a small local demonstration of **two independently prepared memories contributing to one answer**.

Those are attachment and prefill timings. Processing the question adds work that this artifact does not fully time, and generating the answer took another roughly `1.1 to 1.2 seconds`. This was one synthetic two-document recall exercise; conflicts, reasoning that depends on both documents, and larger collections are still experiments to try. The combined run also exceeded the current shared-memory threshold, so it remains a capability probe rather than a finished serving preset.

That is enough to make the next questions irresistible. What happens if two reference packs disagree about a date? Can a small rules pack and a character's history support a scene that needs both? How many useful packs can I attach before retrieval starts to suffer? A campaign setting, a machine manual, and a project brief are suddenly interesting things to prepare and keep.

## 9. Remember those wild ideas from Section 2?

There are now several different ways into them. Pick the experiment that makes you want to open a terminal:

- **Give a character a save file.** Start with a short piece of lore, bake a `.bin`, clear the slot, and ask for a fact after restoring. Then grow the document and watch how much prefill work reuse avoids. The [guided first experiment](getting-started.md#first-experiment) is the shortest route.
- **Choose the reference packs for a conversation.** The two-cartridge probe is ready to inspect and rerun. Change a fact, reverse the order, or design a question that needs information from both documents. Keep the model and cache configuration fixed while learning what composition preserves.
- **Try a different workload on the same card.** A cold long document, a warm character, and eight independent requests have different costs. The [frontier tuning runner](../bench/run_frontier_makdok_levers.py) gives the agent concrete comparisons to start from.

There is more room beyond the current demonstrations. A separate synthetic Python `TwoTierWhtPool` has indexed `3.12M` token positions across RAM and buffered storage, and the [HIP page-scan test](../results/rung4b_hive_cartridges_v2_win.json) scans `256k` compressed sketches in `1.474 ms`. Those are storage and kernel measurements. Connecting selection to live attention paging is the next systems experiment, with ideas from MFlashKV and [Mei](https://github.com/tijs/mei) to investigate.

The mixed-GPU workshop is still on the wish list too: the XTX carrying a large context while spare smaller cards handle other roles. These runs validate one AMD machine, and cartridge interchange across backends remains untested. For now, there is already quite a lot to do with one card and a folder of things worth remembering.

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

The [bootstrap guide](getting-started.md#first-experiment) now gives a coding agent a progression: probe the host, get a small saved brief working, then choose composition, managed reload, long-context recall, or tuning. The frontier runners launch full experiments and need the documented Windows builds and weights; the guide supplies fresh output paths so your trial does not overwrite the published measurements. Run one GPU workload at a time, and stop the serving process before handing the card to a benchmark.

For the first small cartridge, the shape of the experiment is simple. With the compatible companion server running, use a second PowerShell terminal:

```powershell
$cart = "first-" + [guid]::NewGuid().ToString("N")
python scripts/cartridge.py bake --name $cart --text "Mara repairs radios at the Copper Astrolabe. Her beacon code is AMBER-742."
python scripts/cartridge.py erase --slot 0
python scripts/cartridge.py ask --name $cart --question "Where does Mara work, and what is her beacon code?"
```

That tiny brief demonstrates the save/restore loop; it is not the large character benchmark. Once it works, replace it with a short file of your own. The [cartridge guide](cartridges-and-presets.md) explains the commands, and [AGENTS.md](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/AGENTS.md), [CLAUDE.md](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/main/CLAUDE.md), and the [incident log](lessons-learned.md) give your agent the accumulated workshop notes.

If your hardware differs, the [VRAM playbook](getting-started.md#2-vram-tier-playbook-windows-wddm-vs-linux-rocm) distinguishes local measurements, community results, and projections. Let that guide the first configuration, then measure what your machine actually does.

Pick one thing you want the model to remember. Save it, come back to it, and see what question it makes you want to ask next. There are plenty of knobs left to turn, and that 8 GB NVIDIA card in the drawer can wait for its own sequel.
