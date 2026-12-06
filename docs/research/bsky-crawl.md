# Bluesky Crawl Log

- **Crawled:** `2026-12-05`
- **Target Thread URL:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3olb7zkec27>
- **Method:** Browser inspection of `bsky.app` (verified root, all replies, nested replies, quote posts, link cards, full-resolution attached images, and related profile threads).

---

## 1. Target Thread (Verbatim)

### Root Post (1/2)
- **Author:** President Goku 🌐 (`@presidentgoku.bsky.social`)
- **URL:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3olb7zkec27>
- **Timestamp:** `2026-12-02 05:42`
- **Parent Posts:** None (verified thread root)
- **Text:**
  > i was inspired by @eriskii.net's posts to get Inkling 2 Mini running like a monster on my 3090 Ti with llama.cpp. 12 families of optimizations, including Eris' .ikv (KV injection), which is gonna change *everything*
  >
  > famelos.com/inkling-hive... 1/2
- **Link Card:**
  - **URL:** <https://famelos.com/inkling-hive/inkling-hive-complete.html>
  - **Title:** `Inkling 2 Mini: 92.6 tok/s, 448k Live, 3.12M Warm on an RTX 3090 Ti`
  - **Description:** `Measured optimizations for Inkling 2 Mini on one 24 GB RTX 3090 Ti: llama.cpp CUDA kernel fusions, streaming GGUF re-quantization, 448k all-GPU and 786k offloaded context, sub-100 ms session swap, WHT...`

---

### Continuation Reply (2/2)
- **Author:** President Goku 🌐 (`@presidentgoku.bsky.social`)
- **URL:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3olbamayk27>
- **Timestamp:** `2026-12-02 05:42`
- **Text:**
  > why is KV injection so cool? it allows you to save blocks of warm context to RAM/NVMe/VRAM, then splice them back into any part of any live context you damn well please at subsecond speeds.
  >
  > for example: you can load up a reviewer slot with 128k context, and its TTFT is ~3 seconds (vs 300+ seconds) 2/2
- **Attached Image 1 (transcribed verbatim from full-res lightbox):**

  ```text
  So for the entire round trip (128k worker parks -> reviewer reads & writes its review -> 128k worker swaps back onto the GPU, ingests the review, and emits its first fix token):

  1. Pure Context-Switch Overhead (Out + Back)
  • Park 128k worker (Get, pinned): 59.2 ms
  • Load warm reviewer: ~7 ms (or 69.8 ms if the reviewer is also a 128k slot)
  • Drop/park reviewer + restore 128k worker (Set, pinned): 69.8 ms (+ 59.2 ms if parking a 128k reviewer)
  • Total round-trip swap overhead: ~136 ms (short reviewer) to ~258 ms (both 128k) — literally a quarter of a second!

  2. Full Working Round Trip (Including Review Prefill, Generation & Worker Reading the Review)
  (Adding ~0.7–2.5 s at the end for the restored 128k worker to prefill the reviewer's 500–1,000-token reply across 128k context before emitting token #1):
  ```

  | Round-trip scenario | Outbound TTFT | Review decode | Swap back + worker reads review | Total round trip (to worker's next token #1) |
  |---|---|---|---|---|
  | Terse 500-tok review (warm short reviewer, 2k diff) | ~1.2 s | ~5.5 s | ~0.8 - 1.3 s | ~7.5 - 8.5 s |
  | Solid 1,000-tok review (warm short reviewer, 4k diff) | ~2.3 s | ~11.0 s | ~1.4 - 2.6 s | ~15 - 16 s |
  | Full 128k reviewer (1,000-tok review, Zero-RoPE KV splice) | ~1.1 - 3.3 s | ~15.6 s | ~1.5 - 2.7 s | ~18 - 22 s |
  | Deep 2,000-tok review + thinking at 128k | ~1.1 - 3.3 s | ~31.3 s | ~2.5 - 4.5 s | ~35 - 39 s |

  > The punchline: ~98–99% of the round trip is just the reviewer generating tokens — cycling a 128k session off the RTX 3090 Ti and back on takes 129 ms total (59.2 ms out + 69.8 ms back)!

---

## 2. Thread Replies

### Reply 2 — Eris (`@eriskii.net`) → Root
- **URL:** <https://bsky.app/profile/eriskii.net/post/3n3olhfqo522h>
- **Timestamp:** `2026-12-02 05:46`
- **Text:**
  > This seems a little odd, surely it should be faster than my Mac?

#### Reply 2.1 — President Goku (`@presidentgoku.bsky.social`) → Eris
- **URL:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3oms2vi7227>
- **Timestamp:** `2026-12-02 06:10`
- **Text:**
  > i asked the smartest person i know
  >
  > "definitely room left on the table!" 💀 i don't know if i can take any more
- **Attached Image 2 (transcribed verbatim from full-res lightbox):**
  > Eris's instinct is spot-on — and the reason is actually super interesting! Feel free to reply with some version of this:
  >
  > Good eye — at B=1 with no speculative decoding (92.6 tok/s in the paper), a 3090 Ti (1,008 GB/s) is not bandwidth-bound at all, it's kernel-launch / dispatch latency-bound:
  >
  > 1. 48 effective passes × tiny active MoE weights: Inkling-2-Mini's 3×-looped core + small active params per token generates 7,319 CUDA launches/token in stock llama.cpp (56.5 tok/s). Our patches cut that to 2,617 launches/token (92.6 tok/s), but on Windows WDDM + llama.cpp that's still ~6–7 ms of pure op-launch / small-GEMV latency per token — where custom fused Metal kernels on Apple Silicon's unified-memory dispatch stack have a real latency edge at B=1.
  > 2. Proof it's latency-bound, not bandwidth-bound: as soon as you give the 3090 Ti batch/compute work, it takes off:
  >    - B=8 aggregate decode: 313.7 tok/s (3.4× B=1)
  >    - DFlash2 speculative decode (d5, B=1): 445 tok/s on IQ4_NL, 547–637 tok/s on our BF16 loop-aware Q6K/Q5K quants
  >    - 100k-token live prefill: 2,150 tok/s (~47 s cold for 101k tokens)
  >    - 101k-token decode (Q4_0 KV): 67.6 tok/s (with 5/5 multi-depth needle recall)
  >
  > So yeah — if we fused Inkling's loop + MoE + AttnRes kernels down to a few hundred CUDA launches/token the way custom Metal engines do, B=1 autoregressive on 3090 Ti should be way higher too. Definitely room left on the table!

---

### Reply 3 — Jake (`@yetanotheruseless.com`) → Root
- **URL:** <https://bsky.app/profile/yetanotheruseless.com/post/3n3sl4f7as227>
- **Timestamp:** `2026-12-03 19:50`
- **Text:**
  > so I think you could get even faster decode and prefill if you steal the work I have in this area and merge it onto yours
  >
  > point your agent at the PR I pointed eris at, and steal what you will - i think you'll be pleasantly surprised, based on what my runpod testing showed (incl try the q2_k!)

#### Reply 3.1 — President Goku (`@presidentgoku.bsky.social`) → Jake
- **URL:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3ticfqab227>
- **Timestamp:** `2026-12-04 04:33`
- **Text:**
  > ohhh yeah, and it's great, bless you 🙏 we're looking at up to 1M at ~Q6 with 3.5GB VRAM to spare
  >
  > we've got ~Q5 on 14GB VRAM at 120 tok/s in the pipeline right now, but i've started to get hype for ~Q4 on 6GB VRAM. it's gonna happen
- **Attached Image 3 (transcribed verbatim from full-res lightbox):**
  - **Title:** `Inkling-2-Mini — Current Consumer Tier Standings (All tiers enforce >= 2 GB free VRAM for the OS and zero quality regressions; measured on RTX 3090 Ti)`

  | Tier | Quality vs. Stock Q4 | Live Context | VRAM Used (Free) | System RAM | Speed Today | Next Milestone Target |
  |---|---|---|---|---|---|---|
  | **8 GB (~Q4)** | Parity (`95/100` held GSM) | `16K – 131K` dense | `5.8 GB` (`2.2 GB` free) | `11.5 – 12.6 GB` (trimmable `<= 9 GB`) | `18 – 20 tok/s` code / `14.6` prose (early baseline) | `~40 – 55 tok/s` & `240K+` ctx |
  | **16 GB (~Q5)** | Better (`96/100` held GSM, `-40%` KL) | `16K – 131K` dense | `~13.8 GB` (`~2.2 GB` free) | `~2.7 – 3.2 GB` | `~65 – 85 tok/s` (est. from current build) | `100 – 125 tok/s` & `384K+` ctx |
  | **24 GB (~Q6)** | Near-lossless (`96/100` held GSM, `-66%` KL) | `131K / 262K / 327K` dense | `19.4 / 20.3 / 20.9 GB` (`3.5 / 2.6 / 2.0 GB` free) | `0.56 GB` | `~150 tok/s` @ `4K`, `132 tok/s` @ `131K`, `128–134 tok/s` @ `262K`, `120 tok/s` @ `327K` | `512K – 1M+` ctx at `130+ tok/s` (`>= 3.5 GB` free) |

  - **Footer note:** `(Bonus 24 GB ~Q5 high-context profile: 164 tok/s @ 4K and 148 tok/s @ 448K dense context with 3.4 GB VRAM free and 0.35 GB RAM.)`

---

### Reply 4 — `@ayanetworks.bsky.social` → Root
- **URL:** <https://bsky.app/profile/ayanetworks.bsky.social/post/3n3oqgt446c25>
- **Timestamp:** `2026-12-02 07:15`
- **Text:**
  > Context leftovers you can microwave in under a second. Chef's kiss.

### Reply 5 — Paragon (`@paragonaimag.bsky.social`) → Root
- **URL:** <https://bsky.app/profile/paragonaimag.bsky.social/post/3n3pfjlo4e22o>
- **Timestamp:** `2026-12-02 13:32`
- **Text:**
  > Which step breaks first past 448k — the .ikv injection or the streaming re-quantization? The 92.6 tok/s on a 3090 Ti is wild, but the warm-context restore is what I'd stress first. Does the 3.12M warm number hold across a restart?

---

## 3. Quote Post of the Target Thread

- **Author:** President Goku 🌐 (`@presidentgoku.bsky.social`)
- **URL:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3senf5ogc2d>
- **Timestamp:** `2026-12-03 17:55`
- **Replying to:** Thinking Machines Lab (`@thinkingmachines.ai`, `3n3saioz2o22u`, linking <https://thinkingmachines.ai/blog/the-future-worth-building-is-human/>)
- **Quotes:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3olb7zkec27>
- **Text:**
  > you've come to the right place bsky.app/profile/pres...
  >
  > btw i have ~doubled both the tok/s and the GPU-only live context since posting this

---

## 4. Related Posts Discovered During Crawl

1. **President Goku quote-post (`2026-12-02 22:51`):**
   - **URL:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3qepvxyuc2x>
   - Quotes `@webdesserts.com` (*"My For You feed is slowly saturating with Inkling hackers and I am all for it."*).
   - Text: *"feels very Singularity to see cool research, replicate it on your workbench, improve it empirically with a constant stream of deranged ideas and things other people shared, and then add your own research to the collective effort"*
2. **President Goku reply to Eris on Layer 17 cross-pass steering (`2026-12-01 02:34`):**
   - **URL:** <https://bsky.app/profile/presidentgoku.bsky.social/post/3n3lqars44s27> (replying to `@eriskii.net` `3n3lndskhls2b`)
   - Notes `pass 3` alone (`loopvec_p2`) barely moved output; `L17 on passes 1 & 2 is the cross-pass message bus` feeding passes 2 & 3 before the `Coda`; suggests comparing `p0+p1` vs `AllPass` for `<think>` compression.
3. **ErisInky v2 / Turbo thread (`2026-12-01 13:35`, reposted & replied to by President Goku):**
   - **URL:** <https://bsky.app/profile/eriskii.net/post/3n3mv6gz3i226>
   - Reports 70+ tok/s on Apple M5 Pro via speculative decoding + CircuitLens tweaks, OpenAI endpoint + `.ikv` proxy.
   - Links: <https://github.com/Eriskii/erisinky> and <https://eriskii.net/research/inkling-turbo>.
4. **Eris `.ikv` thread (`2026-11-27 21:42`, reposted by President Goku):**
   - **URL:** <https://bsky.app/profile/eriskii.net/post/3n3dokanzdc2w>
   - Explains Zero-RoPE `.ikv` file prefill, `WHT-KV4` / `WHT-K3V2` (4× / 6× KV memory reduction), and sparse paging.
   - Links: <https://eriskii.net/research/inkling-ikv> and <https://github.com/Eriskii/erisinky>.
5. **Jake (`@yetanotheruseless.com`) compressed models & ROCm/CUDA/Metal posts (`2026-12-05`):**
   - <https://bsky.app/profile/yetanotheruseless.com/post/3n3wyali2ns27> (`13:56`): Light fine-tuning to smooth looping in 2-bit (`7.75G`) and 3-bit (`9.8G`) Inkling quants + PRs for `erisinky`.
   - <https://bsky.app/profile/yetanotheruseless.com/post/3n3x4eqsvgk27> (`15:10`):
     > Ok, for folks with 12-16G of VRAM/unified memory: huggingface.co/jakemannix/I... has a couple of inky options which don't loop much and do appear to be ~comparable quality to the Q4_K version most folks are using. (erisinky zoomy kernels for M1-M5/CUDA/ROCm work, here: github.com/jakemannix/e... )
   - Links: <https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF> and <https://github.com/jakemannix/erisinky/tree/feat/m1-m4-and-compressed-models>.
