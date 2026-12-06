# Follow-up verification — 2026-12-06

**Reviewed snapshot:** [`90e7c9c517587b81888c0dbd2df07bdc97990de0`](https://github.com/lbotinelly/inkling-SoG-ROCm/tree/90e7c9c517587b81888c0dbd2df07bdc97990de0), compared with [`5454148`](https://github.com/lbotinelly/inkling-SoG-ROCm/compare/545414802b245144c8fcf92038262e53d302ee62...90e7c9c517587b81888c0dbd2df07bdc97990de0). The update contains three commits covering implementation repairs, new GPU artifacts, and publication synchronization.

## Assessment

This is a substantial improvement. The graph toggle, WHT preset, token-ID comparison on complete traces, and Linux test imports are repaired. The new matched WHT comparison and genuinely populated-context DSpark probes support narrower, useful claims. The same-question character demonstration and agent invitation preserve the article's appeal.

The blanket closure in [RESOLUTION.md](RESOLUTION.md) is premature. The remaining work is concentrated in acceptance completeness, missing-counter handling, cartridge compatibility, provenance, and a few public/agent-facing summaries. One new provenance regression can capture an authentication key. Correcting these items does not require repeating the entire benchmark ladder or rewriting the story.

**Checks performed:** all 15 CPU unit tests passed on this Linux host; `render_markdown(Path("results"))` exactly matched the committed results page; independent CPU recalculation reproduced the new matched WHT summaries from committed traces; focused fixtures reproduced the acceptance and telemetry gaps below. Source and saved JSON were inspected. No independent Windows GPU run or Windows auxiliary-tool compilation was performed during this follow-up.

## Verified improvements to retain

| Area | Verified improvement | Scope |
|---|---|---|
| IMP-01 | Graph ON removes `GGML_CUDA_DISABLE_GRAPHS`; OFF sets `1`. The new ablation uses distinct states. | Accept the configuration repair. Small performance differences remain observations from the recorded runs. |
| IMP-02 | `fidelity-hive` explicitly supplies WHT, Rademacher, SWA, GQA3, and attention settings. | Accept the clean-environment preset repair. |
| IMP-03 | Pinned auxiliary sources, the corrected copy patch, build commands for all three tools, and a root license are present. | The resolution log reports a Windows build; this reviewer checked the supplied reproduction path, not a fresh Windows compilation. |
| IMP-05 | Windows DLL loading is deferred and guarded; all 15 tests pass on Linux. | Accept the portable CPU-test repair. |
| BEN-01/03 | Matching weights and executable hashes, retained traces, and token-ID comparisons reproduce `0.5122484310 -> 0.3886247950` step-zero top-K KL, with greedy agreement `195/320 -> 203/320`. | A 24.1% mean reduction on the ten short-prompt diagnostic; broader task quality and long-prefix fidelity remain separate questions. |
| BEN-05 | New DSpark probes actually populate 7,519 / 29,677 / 59,199 / 88,706 input tokens, recording 104.89 / 103.89 / 90.95 / 81.82 tok/s. | Single needle-task runs with 256 generated tokens. Keep actual lengths and task labels. |
| BEN-06 | All five character arms use the same question; streamed first-content timing is implemented. Warm RAM records 623.29 ms first content and 2,501.01 ms complete response, versus 10,350.58 / 12,966.92 ms for vanilla ROCm. | Preserve the practical workflow comparison. A smaller NVMe timing-boundary issue remains below. |
| DOC findings | The main story now distinguishes synthetic storage, saved-prefix restoration, DRAM exactness, untested composition, and future work. | Keep the playful headings, character payoff, and invitation to a coding agent. Finish synchronization at the remaining locations below. |

## 1. P1 — Prevent credential capture in provenance (IMP-04 regression)

**Evidence:** [bench/provenance.py](../bench/provenance.py), lines 13 and 74–76, retains every variable beginning with `LLAMA_`. The pinned upstream recognizes `LLAMA_API_KEY` as the server authentication key ([upstream documentation](https://github.com/ggml-org/llama.cpp/blob/1d3aad2fd811a2a5efdd4eeb192eaefc1764519c/tools/server/README.md#L218)).

The harmless check below returns the sentinel unchanged:

```python
from bench.provenance import filter_relevant_env

filter_relevant_env({"LLAMA_API_KEY": "review-sentinel-not-a-secret"})
# {"LLAMA_API_KEY": "review-sentinel-not-a-secret"}
```

No `LLAMA_API_KEY` field was found in the committed `results/*.json` files at this snapshot. This is a confirmed capture path to repair before future result publication, not evidence of an existing leaked key.

**Suggested fix:** use an explicit allowlist of benchmark controls and redact authentication values before serialization. Apply the same rule to credential-bearing command arguments if recording them. A boolean such as `authentication_configured` is sufficient when that fact matters.

**Acceptance:** sentinel credentials never appear in serialized provenance, while the intended WHT, graph, and memory controls remain inspectable. No GPU run is required.

## 2. P1 — Finish acceptance coverage and outcome enforcement (BEN-01/02)

**Evidence:** [bench/metrics.py](../bench/metrics.py), lines 92–100 and 225–253, compares overlapping prompt/step records but evaluates the candidate's declared prompt count. It does not require complete reference coverage or meaningful prose output. [bench/run_baseline.py](../bench/run_baseline.py), lines 725–734, writes the gate result and then returns zero for every schema-valid result.

Two CPU cases were independently reproduced using the new committed reference traces:

| Input | Current result | Required result |
|---|---|---|
| Ten candidate prompts compared with only the first reference prompt | 32 compared tokens, KL 0, parity PASS; overall PASS with other valid fields | INCOMPLETE reference coverage |
| Zero generated prose tokens, empty text, both duplicate counters zero | Prose PASS; overall PASS with other valid fields | INCOMPLETE prose evidence |

The partial-reference case is produced by `compute_topk_kl(traces["fp16_ref"][:1], traces["fp16_ref"])` from [the matched trace file](../results/ablation_wht128_matched_iq4nl_requant_win.traces.json), followed by `evaluate_gates` with candidate `prompt_count=10` and otherwise passing needle/prose/resource fields.

Token IDs fix the original collision for complete traces, including the new WHT experiment. However, the fallback paths at metrics lines 48–53, 109–111, and 122–132 still accept decoded text when IDs are missing. `token_key_mode` only describes selected-token identity, so it can report `id` while probability support used text fallback.

**Suggested fix:** report and validate matched prompt identities, expected step-zero coverage, usable probability coverage, and adequate prose length. Require unambiguous token identities and a compatible tokenizer for accepted token-level comparisons. Preserve legacy calculations as explicitly provisional when these requirements cannot be met. Write failed/incomplete artifacts, then return a documented nonzero acceptance outcome; an explicit collect-only mode can separate successful data collection from approval.

**Acceptance:** the two cases above, missing expected probability records, and ambiguous token identities cannot pass. A deliberately failing valid result remains saved and produces an unmistakable failed acceptance outcome for an automated caller. The new matched WHT artifact is unaffected by the fallback issue because its records contain token IDs throughout.

## 3. P1 for acceptance — Missing shared counters can still pass (IMP-07)

**Evidence:** [bench/vram_monitor.py](../bench/vram_monitor.py), lines 208–209, substitutes zero for a missing shared-memory baseline. Lines 288–306 count a sample if either dedicated or shared parsing succeeds. Lines 310–315 then treat the aggregate as available telemetry without requiring a successful shared-memory sample.

A CPU mock containing only Dedicated Usage produced `telemetry_available=True`, `samples=1`, and `delta_shared_gpu_mem_mib=0.0`; the resource gate returned PASS. Entirely absent telemetry and timeout cleanup are improved, but partial telemetry still needs to fail closed.

The new `adapter_luid` parameter is also not wired through the benchmark callers/CLIs. Normal operation still selects the adapter with the highest initial dedicated-memory use, which need not be the inference device on a multi-GPU host.

**Suggested fix:** track successful baseline and runtime samples separately for each required counter. Missing shared observations must remain unknown. Connect monitor selection to the selected or observed inference adapter.

**Acceptance:** dedicated-only samples produce an INCOMPLETE spill verdict; a requested second adapter is actually monitored. These fixture checks need no performance rerun. This finding does not automatically invalidate the saved single-XTX measurements that contain shared-memory observations.

## 4. P2 — Complete cartridge compatibility preflight (IMP-06)

**Evidence:** [scripts/cartridge.py](../scripts/cartridge.py), lines 103–115, stores model path and context size. `cmd_ask`, lines 299–306, compares only model basenames; `cmd_load`, lines 256–265, bypasses preflight entirely. `cmd_save`, lines 236–249, leaves an existing sidecar unchanged when overwriting a snapshot.

A mocked saved `/old/model.gguf` at context 135168 and live `/new/model.gguf` at context 8192 passed `ask` and proceeded to restore and completion. This proves that identical names and different settings are not distinguished, not that different paths necessarily contain different weights. Missing live `/props` also permits the restore to proceed.

**Suggested fix:** share preflight between `ask` and `load`, record actual model/build/KV/WHT identity, validate relevant capacity, and refresh or invalidate sidecars when snapshots are overwritten. Report unknown compatibility explicitly. Preserve the useful prefix-before-restore and explicit fallback fixes already implemented.

**Acceptance:** same-name incompatible artifacts/settings are detected before touching a live slot; direct `load` follows the same checks; overwritten snapshots cannot inherit stale metadata. No benchmark campaign is needed.

## 5. P2 — Finish provenance coverage and timing labels (IMP-04 / BEN-06)

Full artifact SHA-256 and complete executable versions are valuable repairs. Remaining gaps should stay explicit:

- [Graph ablation v2](../results/ablation_rdna3_tunables_v2_win.json) records `command: null`; [run_rdna3_ablations.py](../bench/run_rdna3_ablations.py), lines 237–250, omits the command argument. Capture actual invocations and environments for each arm rather than an engine-wide reconstruction.
- [The character runner](../bench/run_character_demo_bench.py), lines 404–410, records provenance only for the kitted arm. Identify the vanilla executables/models separately.
- Git HEAD alone omits uncommitted source/patch state. New artifacts identify repository HEAD `5562eb9`, before the measured scripts were committed at `62fcc8f`. Record dirty/source identity sufficient to recover the measured implementation. Do not invent missing historical execution metadata.
- Character NVMe timing at runner lines 368–381 prefers the server's reported `restore_ms`, then adds streamed completion timing. That is a hybrid duration, not a single client clock spanning restore request through first content. Record actual client restore elapsed time or pass one starting timestamp through both operations. This precision issue does not erase the observed cache benefit.
- The arena v2 JSON explicitly says `nvme_queried=false` and leaves NVMe continuation exactness null because of the upstream cached-logit/query bug. Disk load latency remains publishable; mark continuation validation blocked/deferred instead of implying it was completed. DRAM's 10-token exactness is separately supported.

These items warrant precise resolution labels. They do not require withholding the narrower matched WHT, populated-depth, or streamed warm-RAM results.

## 6. P2 — Synchronize the remaining public and agent-facing claims (DOC findings)

| Location | Remaining issue | Focused correction |
|---|---|---|
| [plot_charts.py](../bench/plot_charts.py), line 536; fidelity chart title | Still claims `>68%` improvement at half the K footprint. The matched live experiment shows 24.1% and both arms use q4 keys; the separate codec panel labels 72 versus 66 bytes/vector. | Use a title such as **WHT-128: Matched Live-KV Fidelity and Offline Cartridge Codec Results**. Keep each improvement with its own experiment. Regenerate. |
| [render_results.py](../bench/render_results.py), line 59; [results.md](../docs/results.md), original parity table | Historical string-key numbers remain unmarked; one Mean KL column mixes step-zero and sequence-averaged values. | Add a historical/provisional notice and explicit metric identity in the generator. Preserve original artifacts. |
| [getting-started.md](../docs/getting-started.md), line 203; [lessons-learned.md](../docs/lessons-learned.md), line 89 | Current recommendations still cite `0.225` / `0.2246` as fidelity evidence. | Point to the matched `0.5122 -> 0.3886` result with its short-prompt diagnostic scope. |
| [serve_inkling.py](../scripts/serve_inkling.py), `companion-turbo`; [preset guide](../docs/cartridges-and-presets.md) | Preset prefers requantized weights and draft maximum 5; the quoted 173.97 tok/s [Rung 2c](../results/rung2c_makdok_hip_dspark_win.json) used original weights and draft maximum 3. | Align the preset to that run, mark the number as related historical evidence, or measure the exact preset. Do not equate them silently. |
| [story.md](../docs/story.md), lines 71 and 94; preset/bootstrap shorthand | Some `131k DSpark / 169 tok/s` descriptions still omit the 61-token input qualification. | Say context window and short prompt explicitly; use actual counts from the new probe for populated-depth statements. |
| [benchmark-spec.md](../docs/benchmark-spec.md), lines 23 and 28 | Still describes a canonical Rung 0 reference and server `prompt_ms` as TTFT, although RESOLUTION says this document was updated. | Update the specification to matched references and distinct server-processing/client-timing fields. |
| [getting-started.md](../docs/getting-started.md), VRAM tier table | Locally measured limits, community results, and projections share a safe-limit table; the multi-million pool is still attributed to `kv_arena`. | Label each evidence class and identify the multi-million pool as the separate synthetic Python storage experiment. This matters to an agent choosing a configuration. |

Smaller propagation fixes: qualify the AGENTS repository-map `3.12M warm tokens` phrase; update the old LL-09 index description; remove the remaining unsupported `96k` starting-point references in the bootstrap/README; remove or deprecate the synthetic `swap_240k_dram_ms` alias, whose new run actually restores 180,032 token positions.

## Suggested closure sequence

1. Prevent credential capture and finish the false-PASS cases. Keep their regression fixtures small and specific.
2. Complete shared cartridge preflight and per-invocation provenance, or mark their remaining scope explicitly partial.
3. Correct the chart generator, result labels, preset mapping, and agent-facing specification; regenerate derived files.
4. Update RESOLUTION with these bounded statuses. Treat the verified short-prompt fidelity comparison and populated-context measurements as progress already earned. Reserve additional GPU runs for claims that require new evidence.

The agent-assisted entry point remains a strength. Its instructions should lead the next tinkerer to a reliable first character cartridge, with deeper experiments available afterward. Preserve that experience while completing these repairs.
