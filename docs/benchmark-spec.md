# Benchmark & Parity Specification

This document defines the 4-tier verification and benchmarking protocol used in `inkling-SoG-ROCm` to evaluate **Inkling-2-Mini** on the AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB VRAM) across vanilla baselines and optimized backends.

---

## Primary Baseline Model

- **Model:** `Inkling-2-Mini-Q4_K_M.gguf` (`17,478,094,048` bytes / `16.28 GiB`)
- **Rationale:** Matches Eris's baseline GGUF in [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky), allowing direct cross-engine comparison between vanilla `llama.cpp` (ROCm/HIP and Vulkan), patched `llama.cpp`, and `erisinky`.
- **Optional Secondary Models:** `Inkling-2-Mini-IQ4_NL.gguf` (President Goku's `construct-llama-hive` baseline) and `jakemannix/Inkling-2-Mini-Compressed-GGUF` (`Q2_K`/`Q3_K`) for later rungs.

---

## Tier 1 — Correctness, Parity & Anti-Looping Gates

Every optimization rung must pass Tier 1 before throughput gains are accepted:

1. **`T1a` — 10-Prompt Greedy Parity & Top-K Logprob KL Divergence**
   - **Prompts:** 10 deterministic prompts formatted with Inkling-2-Mini's native template (`<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>...<|end_message|><|message_assistant|>`), starting with Eris's reference haiku prompt (`"Write a haiku about the sea."`) plus Python coding, arithmetic, JSON extraction, reasoning, and summarization prompts.
   - **Decode settings:** `n_predict = 32`, `temperature = 0.0`, `seed = 42`, `n_probs = 20`, `cache_prompt = false`.
   - **Metrics:**
     - `greedy_match_rate` (`matched_tokens / total_tokens`, e.g. `320/320` or reported per-token match against a weight-matched FP16-KV reference on identical tokenizer IDs).
     - `mean_kl` and `max_kl` computed over the union of top-20 token-ID probabilities (`v2_token_id_topk_surrogate`, with `1e-12` epsilon floor and mass renormalization), paired with prefix-locked `step0_mean_kl` so mid-sequence greedy drift does not skew fidelity checks ([`LL-14`](lessons-learned.md#ll-14-judge-quantization-fidelity-with-prefix-locked-step0_mean_kl)). Historical cross-weight string-key comparisons are retained unmodified as provisional context.
2. **`T1b` — Multi-Depth Needle-in-a-Haystack Recall (Desktop-Safe `f16` vs. Part 2 Long Context)**
   - **Rung 0 (`f16` KV, `--ctx-size 20480`):** Because an active Windows desktop holds `~4.8 GiB` VRAM and `Inkling-2-Mini-Q4_K_M.gguf` takes `16.28 GiB`, `32k` `f16` KV overflows dedicated VRAM into Windows Shared GPU Memory over PCIe. Rung 0 therefore runs all-GPU without PCIe spill at `8k` & `16k` (5 depths: `0.10, 0.30, 0.50, 0.70, 0.90`) on ROCm, and `4k` (3 depths: `0.10, 0.50, 0.90`) on Vulkan. `32k+` sweeps unlock in Part 2 once `q4_0` / `WHT-KV4` KV quantization and GGUF re-quantization are enabled.
   - **Payload:** Deterministic synthetic paragraph haystack with a unique embedded passkey (`NEEDLE-<id>`), evaluated with `cache_prompt = false` and `temperature = 0.0`.
   - **Metrics:** Recall score (`X/N` per context bucket), server prompt-processing timing (`prompt_ms`, `prompt_tok_s` for `T2c`), and — in streamed cartridge workflow benchmarks ([`run_character_demo_bench.py`](../bench/run_character_demo_bench.py), [`run_dspark_populated_probe.py`](../bench/run_dspark_populated_probe.py)) — separate monotonic end-to-end streamed `client_ttft_ms`.
3. **`T1c` — Long-Prose Anti-Looping Stress Test**
   - **Prompt:** Long-form creative/technical essay prompt, `n_predict = 1024`, `temperature = 1.0`, `seed = 42`, `cache_prompt = false`.
   - **Metrics:**
     - `exact_dup8`: repeated exact 8-word shingles.
     - `near_dup8`: number of 8-word windows achieving Jaccard similarity $\ge 0.75$ with an earlier 8-word window (at least 8 words away), catching absorbing prose repetition loops caused by broken MoE renormalization, quantization drift, or unsafe KV drops ([`LL-13`](lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping)).

---

## Tier 2 — Throughput & Latency Envelope

1. **`T2a` — `llama-bench` Prefill & Depth Decode Sweep**
   - Command flags: `-ngl 99 -fa 1 -ctk <kv> -ctv <kv> -o json`
   - Tests:
     - Core (`-r 3`): `-p 512 -n 128` (`pp512` and `tg128 @ d=0`).
     - Extended (`-r 1 --no-warmup`, see [`LL-04`](lessons-learned.md#ll-04-llama-bench-warmup-pass-doubles-long-context-probe-time)): prefill (`2048,4096` on ROCm; `2048` on Vulkan) and decode depth (`tg128` at `d=4096, 16384` on ROCm; `d=4096` on Vulkan; depths `>= 65,536` isolated per process per [`LL-02`](lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench)).
2. **`T2b` — Batch Scaling (`B = 1, 4, 8`)**
   - Via `llama-batched-bench`: `-ngl 99 -fa on -c 4096 -b 2048 -ub 512 -npp 256 -ntg 128 -npl 1,4,8 --output-format jsonl`
   - Exposes whether `B=1` decode on `gfx1100` is kernel-launch-latency bound (`B=8` aggregate tok/s $\gg B=1$) or memory-bandwidth bound.
3. **`T2c` — Cold Prefill TTFT Baseline**
   - Captured directly from `T1b` cold prefills (`cache_prompt = false`) to quantify the baseline against Part 2 `.ikv` injection and staged DRAM swap.

---

## Tier 3 — Resource Envelope & Silent-Spill Detection

During `T2a`, `T2b`, and the `llama-server` Tier 1 suite, a background sampler polls Windows GPU adapter memory counters (`\GPU Adapter Memory(*)\Dedicated Usage`, `\GPU Adapter Memory(*)\Shared Usage`) and process RSS (`WorkingSet64`):

- `peak_dedicated_vram_mib`: peak dedicated GPU memory observed on the RX 7900 XTX (`24,560 MiB` total reported by `llama.cpp`).
- `delta_vram_mib`: increase over pre-run idle baseline.
- `min_free_vram_mib`: `24560 - peak_dedicated_vram_mib` (desktop-safe target: `>= 2,048 MiB`).
- `peak_shared_gpu_mem_mib` & `delta_shared_gpu_mem_mib`: detects silent spill from GDDR6 VRAM into shared system RAM over PCIe (e.g., WDDM multi-depth fragmentation [`LL-02`](lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench) or `-ub 1024` scratch spill [`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)).
- `peak_host_rss_mib`: peak host process memory of the active inference process.

---

## Tier 4 — Optimization Ladder

Results are saved under `results/rung<N>_<name>.json` and rendered into [`docs/results.md`](results.md) via `python bench/render_results.py`:

| Rung | Description | Target Status |
|---|---|---|
| **Rung 0** | Vanilla `llama.cpp` (`b13024`, `Q4_K_M`, FP16 KV) — ROCm/HIP & Vulkan | Part 1 Baseline |
| **Rung 1** | `jakemannix/erisinky` (`multi-backend` ROCm, `--slow` exact 3-pass) | Part 2 |
| **Rung 2** | `llama.cpp` HIP + ported patches `0001`–`0003` (`hipGraph` + fusions) | Part 2 |
| **Rung 3** | `llama.cpp` HIP + ported patches `0004`–`0005` (Rademacher WHT-128 + `fattn-vec` GQA-3) | Part 2 |
| **Rung 4** | Streaming re-quant / `Q8_0`-first offload + `WHT-KV4` staged DRAM/NVMe + `.ikv` | Part 2 |
| **Rung 5** | Speculative & Turbo (`DSpark` exact rejection sampling, `WS3P`, `L17-Coda`) + stacked end-to-end run | Part 2 |
