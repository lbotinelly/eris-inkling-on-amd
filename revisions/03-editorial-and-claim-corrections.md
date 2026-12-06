# Editorial and claim corrections

## Baseline and scope

This handoff reviews commit [`bb84ec0`](https://github.com/lbotinelly/inkling-SoG-ROCm/commit/bb84ec0457af6b71c6e3fc412bb4da3814eee545). That commit changes only `docs/story.md`; benchmark code, results, README, and charts retain their earlier state. All DOC items below are **open at this baseline**. This document requests corrections; it does not claim they have been implemented.

Preserve the useful Windows ROCm engineering results and community attribution. Narrow claims to what each experiment measured. Correct wording from existing evidence now; obtain new measurements only where the intended stronger claim requires them. Keep historical raw results intact, identifying superseding runs explicitly.

Implementation dependencies are in [01-implementation-and-reproducibility.md](01-implementation-and-reproducibility.md); measurement dependencies are in [02-benchmark-validity.md](02-benchmark-validity.md). P1 items affect central interpretation; P2 items improve consistency and usability.

## Improvements already made: preserve them

These are changes in the [pinned story](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/docs/story.md), not reasons to close the remaining tasks.

| Story location | Improvement to retain |
|---|---|
| Title; lines 104–110 | “174 tok/s **or** 256k” and separate results avoid promising simultaneous maxima. |
| Lines 33, 45, 47 | Discloses single-run depth sweeps, distinguishes best prefill tuning from the main table, and identifies the 173.97 result as a 61-token prompt. |
| Lines 57–59 | Correctly attributes the 42.6% gain to patches 0001–0003, with GQA-3 disabled in both arms. The supporting [ablation JSON](../results/ablation_hive_hip_stock_vs_patched.json) records that configuration. |
| Lines 69, 75 | States that 256k needle testing remains outstanding and distinguishes the author's unselective SWA experiment from Iska's selected layers. |
| Line 77 | Identifies weight rotation as an offline experiment unused by current presets. |
| Line 81 | Acknowledges that native slot restores passed needle checks without token-identical continuation. |
| Lines 116, 126 | Acknowledges stock slot saving and corrects the character example's decode rate to 85–100 tok/s. |
| Lines 128–129 | Marks integrated paging and 8GB experiments as future work; says cross-backend cartridge math was tested only on ROCm. |

<a id="doc-01"></a>
## DOC-01 — Finish the short-prompt DSpark qualification

**Priority: P1. Wording correction now; deeper throughput requires BEN-05.**

**Evidence.** The [Rung 5b record](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/results/rung5b_hybrid_makdok_requant_dspark_131k_win.json#L243-L250) evaluates 61 prompt tokens and predicts 256, reporting 169.16 tok/s. Its server capacity is 135,168 tokens. [Story](../docs/story.md) lines 67, 90, and 107 still associate this number with “131k”; [README](../README.md) lines 26, 46, and 80 also need correction.

**Proposed wording.** “The companion configuration measured 169.16 tok/s on a 61-token prompt with a 135,168-token context window allocated. Filled-context throughput is reported separately.” Preserve the analogous explicit qualifier for 173.97.

**Acceptance.** Every appearance of 169/174 distinguishes configured capacity from actual populated depth, including launcher comments and chart labels. No sentence implies 169 tok/s after reading 131k tokens. A stronger claim requires the measured prompt, output length, task, and repetitions specified by [BEN-05](02-benchmark-validity.md#ben-05), using the exact preset under [IMP-04](01-implementation-and-reproducibility.md#imp-04).

<a id="doc-02"></a>
## DOC-02 — Use actual token counts and identify the workload

**Priority: P1. Existing data support corrected labels; stronger coverage requires BEN-05.**

**Evidence.** The [Rung 2c needle records](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/results/rung2c_makdok_hip_dspark_win.json#L99-L225) support the new 117–142 tok/s range, but actual prompts contain 7,335–7,351, 14,437–14,454, and 28,735–28,770 tokens. The “8k,” “16k,” and “32k” strings are nominal suite labels. The harness requests 128-token needle completions; their actual generated lengths are not retained in these summaries. The same run's separate 1,024-token prose result is 83.43 tok/s.

**Proposed wording.** “Needle-answer probes measured 117–142 tok/s with approximately 7.3k–28.8k actual prompt tokens. The separate 1,024-token prose run measured 83.43 tok/s.” Label the summary's 109–142 range as spanning Rungs 2c and 5b, rather than a single preset. Use actual counts for long-range retrieval too: the nominal Rung 6 “128k” cases evaluate roughly 116k tokens.

**Acceptance.** [Story](../docs/story.md) lines 29, 47, 69, 107, and 110 and the other result surfaces distinguish nominal labels, evaluated tokens, generation length, and task. Keep “256k needle validation outstanding.” Do not turn short needle completions into general sustained-generation estimates. Use [BEN-05](02-benchmark-validity.md#ben-05) for exact-length and task-matched reruns.

<a id="doc-03"></a>
## DOC-03 — Separate the synthetic pool from model context restoration

**Priority: P1. Relabel now; integrated memory claims require BEN-04.**

**Evidence.** [`_run_two_tier_wht_pool()`](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_hive_cartridges.py#L243-L294) constructs synthetic pages, times page-store operations, and checks 200 sampled records plus a synthetic needle. It does not demonstrate restoring 3.12M tokens into a model or querying that combined memory. [Story](../docs/story.md) lines 81 and 127, [README](../README.md) lines 33 and 53, and the cartridge chart blend it with real GPU restoration.

**Proposed wording.** “A separate synthetic two-tier page-store benchmark represented 3.12M token positions across RAM and SSD. All 200 sampled records and the designated synthetic needle reconstructed successfully. Integrating this pool with live inference remains future work.” Describe 1.88ms as the timed pool operation, without implying a GPU context upload.

**Acceptance.** Pool figures occupy a visibly separate section/series labeled synthetic. “100% reconstruction” states its sample denominator and byte-reconstruction meaning. Real 126,501-token arena restoration remains a separate finding. Stronger claims require real model-derived pages, GPU restoration, and downstream correctness evidence under [BEN-04](02-benchmark-validity.md#ben-04).

<a id="doc-04"></a>
## DOC-04 — Correct timing names and pair each speedup with its own baseline

**Priority: P1. Labels and arithmetic can change now; client TTFT requires BEN-06.**

**Evidence.** [`_extract_completion_metrics()`](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_character_demo_bench.py#L103-L125) computes “TTFT” as `prompt_ms + restore_ms` and “wall time” by adding `predicted_ms`; it does not timestamp the first streamed token. [Story](../docs/story.md) line 18 newly says the character “answers in half a second,” although the [demo record](../results/demo_vanilla_vs_kitted_character_win.json) reports 0.535s preparation and about 2.781s combined server timings for that warm reply.

**Proposed wording.** “Warm reuse reduced server-reported prompt preparation from about 10.7s to 0.535s; the 192-token reply took about 2.8s by the benchmark's combined server timings.” Replace “before printing its first word” with the measured operation until a streamed client measurement exists.

The [README](../README.md) headline restore row also combines Makdok's cold baseline with the arena's faster load. Preserve these separate pairs from [slot results](../results/rung2d_makdok_slot_cartridge_win.json) and [arena results](../results/rung4b_hive_cartridges_hip_win.json):

| Experiment | Actual tokens | Cold preparation | RAM preparation/load | Ratio |
|---|---:|---:|---:|---:|
| Makdok slot cache | 28,691 | 10,057.45ms | 118.22ms | 85.07× |
| Hive arena | 40,501 | 29,296.14ms | 62.27ms | 470.4× |
| Hive arena | 126,501 | 129,467.88ms | 162.00ms | 799.2× |

**Acceptance.** No ratio combines different workloads or engines. Call the arena comparison “prefill versus state-load latency,” not observed client TTFT. Distinguish kernel-only page-scan timing from upload and end-to-end retrieval. Do not attach DRAM continuation validation to the NVMe path, which is loaded and dropped without a query in this harness. Future client TTFT and causal demo comparisons need [BEN-06](02-benchmark-validity.md#ben-06): identical questions, cache-enabled controls, explicit filesystem cache state, and timestamps through first streamed output.

<a id="doc-05"></a>
## DOC-05 — Narrow the Zero-RoPE portability explanation

**Priority: P1. Conceptual wording correction; composition needs new experiments.**

**Evidence.** [Pinned story lines 5–7](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/docs/story.md#L5-L7) connect absent positional stamps directly to portable document cartridges. The [slot experiment](../bench/run_cartridge_slot_bench.py) constructs questions sharing an identical long prefix. It tests restoration and prefix reuse, not arbitrary relocation or merging of independently prepared documents. Removing explicit rotary encoding does not remove hidden-state dependence on preceding content and local attention.

**Proposed wording.** “Inkling's global KV has no explicit rotary position encoding, making relocation and composition interesting research targets. Here we demonstrate saved-prefix restoration and shared-prefix reuse. Arbitrary cartridge composition and cross-backend interchange are not validated by these experiments.”

**Acceptance.** Distinguish four capabilities: snapshot restoration, shared-prefix reuse, independent-document composition, and serialized cross-engine compatibility. Do not imply ordinary KV caching requires Zero-RoPE. Retain the same-model/quant/build caveat and ROCm-only validation. Coordinate practical compatibility checks with [IMP-06](01-implementation-and-reproducibility.md#imp-06); document a separate experimental design before making stronger composition claims.

<a id="doc-06"></a>
## DOC-06 — Correct the fidelity-reference caveat

**Priority: P1. Caveat now; quantitative conclusions depend on BEN-01–03.**

**Evidence.** [Story line 59](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/docs/story.md#L59) now discloses different weights, but says each run uses its own model's FP16-KV reference. [Rung 3b](../results/rung3b_hive_hip_wht128_q4kv_gqa3_win.json) and [Rung 4a](../results/rung4a_hive_hip_requant_win.json) both use `ref_hive_iq4nl_fp16kv.json`, although Rung 4a changes the weight file through re-quantization. Its difference includes both weight and KV effects. Token-identity and probability-measurement defects also remain in the metric implementation.

**Proposed wording.** “These scores compare different configurations and references. Rung 4a uses the original Hive FP16-KV reference, so its score includes weight changes as well as KV changes. These historical diagnostics do not isolate rotation's effect and require revalidation with corrected token-ID metrics.”

**Acceptance.** Tables name the reference model/configuration and metric definition. Replace causal “WHT lifted fidelity from X to Y” language with descriptive observations until matched controls exist. Mark affected historical scores provisional without silently rewriting them. Revalidate through [BEN-01](02-benchmark-validity.md#ben-01), [BEN-02](02-benchmark-validity.md#ben-02), and [BEN-03](02-benchmark-validity.md#ben-03), after fixing the advertised preset under [IMP-02](01-implementation-and-reproducibility.md#imp-02).

<a id="doc-07"></a>
## DOC-07 — Align artifact, preset, and future-work claims

**Priority: P1 for executable claims; P2 for narrative consistency.**

**Evidence.** [Story lines 104–110](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/docs/story.md#L104-L110) now assigns each figure to a named preset. The unchanged [launcher](../scripts/serve_inkling.py) still lacks the WHT enablement needed for `fidelity-hive`; auxiliary source/build completeness and fallback behavior also need implementation work. The closing “all of it runs” at line 131 remains broader than the explicit future-work caveats immediately above it.

The new follow-along paragraph at line 20 lists the original 15.31GiB Makdok model. Identify that file as a conversion input where appropriate, and separately name the re-quantized output used for the advertised long-context results. The `companion` preset can fall back to the original model while keeping its large context allocation; readers need to know when they have departed from the measured artifact and memory envelope.

**Proposed wording.** “These measurements describe recorded benchmark configurations. Preset equivalence is being verified.” After validation, replace that interim wording with exact recorded preset/version references. Close the future-work section with “The demonstrated serving stack runs locally; integrated paging and mixed-GPU experiments remain next steps.”

**Acceptance.** Only call a preset verified when its model, flags, environment, executable, and result agree. Name the tested GGUF in the follow-along instructions and make fallback explicit under [IMP-06](01-implementation-and-reproducibility.md#imp-06). Do not advertise clean auxiliary builds before [IMP-03](01-implementation-and-reproducibility.md#imp-03) passes. Link exact provenance under [IMP-04](01-implementation-and-reproducibility.md#imp-04). Withdraw graph on/off causal conclusions pending [IMP-01](01-implementation-and-reproducibility.md#imp-01), because setting the disable variable to `0` still disables graphs. Preserve the corrected GQA attribution and other improvements above.

<a id="doc-08"></a>
## DOC-08 — Propagate corrections through every publication surface

**Priority: P2; required to complete DOC-01–07.**

**Evidence.** The [bb84ec0 diff](https://github.com/lbotinelly/inkling-SoG-ROCm/commit/bb84ec0457af6b71c6e3fc412bb4da3814eee545) only updates the story. [README](../README.md), [results tables](../docs/results.md), [getting started](../docs/getting-started.md), [presets guide](../docs/cartridges-and-presets.md), [lessons](../docs/lessons-learned.md), and embedded charts can still repeat the older claims. The tables and figures are generated by [render_results.py](../bench/render_results.py) and [plot_charts.py](../bench/plot_charts.py).

**Required changes.** Update generator labels, captions, and hard-coded interpretations before regenerating their outputs. A manual edit to generated Markdown or PNGs will otherwise be overwritten. Use consistent labels such as “configured capacity,” “actual prompt tokens,” “needle completion,” “state-load latency,” and “synthetic page store.”

**Acceptance.** Search all tracked text for affected numbers/phrases, inspect rendered figures, and verify each claim against its source record. Regeneration preserves the corrections. Document unresolved measurements explicitly; a global footnote is insufficient when a headline still implies the stronger result. No GPU run is required for these editorial checks; necessary experimental validation belongs to the linked BEN/IMP tasks.

**Optional footprint reconciliation.** The README's FP16 global baseline of 64KiB/token conflicts with its recorded geometry: `8 passes × 8 KV heads × 128 dimensions × 2 (K/V) × 2 bytes = 32KiB/token`. The WHT figure independently gives `8 × 8 × 2 × 66 = 8,448 bytes`, or 8.25KiB/token. Verify whether the FP16 claim intentionally includes an additional copy or allocation overhead; then correct the label/value consistently. Treat this as reconciliation of payload versus allocation, not proof of an unmeasured runtime memory saving.
