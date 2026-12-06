# Frontier experiments and verification — 2026-12-06

**Reviewed snapshot:** [`71cef60dc04b5dc4c2746fed4859bf723cac779e`](https://github.com/lbotinelly/inkling-SoG-ROCm/tree/71cef60dc04b5dc4c2746fed4859bf723cac779e), compared with [`d0c706c`](https://github.com/lbotinelly/inkling-SoG-ROCm/compare/d0c706c05b21c3f52be4f7d65fa07b8ad9a26d3a...71cef60dc04b5dc4c2746fed4859bf723cac779e). This covers the Revision 04 repairs in `d857e2f` and the frontier experiments in `71cef60`.

## Assessment

The new material adds meaningful capability demonstrations: two independently prepared global-KV cartridges supply facts to a fresh session; a managed Tier-2 file-backed cache restores an exact short continuation; and non-speculative inference retrieves passkeys from about 240,000 actual input tokens. These advance the evidence beyond the earlier saved-prefix and approximately 116k-token recall demonstrations.

The new runs should be presented as frontier probes with their measured scope. They do not by themselves establish general document composition, a fully qualified new preset, or a universal tuning winner. The specific successes are interesting enough to publish accurately.

**Verification performed:** all 18 CPU tests passed on this Linux host. Repeating Revision 04's one-reference/ten-candidate and zero-prose cases now yields `INCOMPLETE` and exit code 2. Generated results Markdown matches the checked-in page. Source, JSON, recorded token arrays, and focused sentinel/mock checks were inspected. No independent GPU inference was run during this review.

## 1. New evidence worth bringing into the article

### 1.1 Two document cartridges compose in a controlled recall example

[The Lego runner](../bench/run_frontier_lego_brains.py), lines 80–129, independently prefills two synthetic reference documents, saves their global KV state as `GKV1` cartridges, drops the original sessions, and injects both into a fresh 37-token live session. The cartridges contain 14,467 and 12,987 global cells. The subsequent question does not supply the four planted answers.

The [saved artifact](../results/frontier_lego_brains_win.json) records:

| Arm | Recorded memory-preparation operation | Recall |
|---|---:|---:|
| RAM A+B | 96.39 ms injection | 4/4 facts |
| File-backed A+B | 356.13 ms injection | 4/4 facts |
| RAM B+A | 98.65 ms injection | 4/4 facts |
| Cold joint text control | 19,475.02 ms prefill, 27,597 tokens | 4/4 facts |

The RAM arms produce the same response text as the cold control. The file-backed arm changes list formatting while preserving all four answers. This supports **two-document composition for this controlled recall task**, including one reversal of loading order. The earlier assessment that composition had no local experimental evidence should now be narrowed accordingly.

**Timing boundary:** the 202x figure compares injection with cold document prefill. It excludes live-session creation and question processing; every `question_append_ms` is null. Query generation takes roughly 1.14–1.20 seconds. The roughly 0.3 ms `query_ttft_ms` is measured by the CLI after question append and is not a user-observed full-request latency.

**Other boundaries:** the task asks for four independent facts, using one pair of synthetic documents. It does not establish arbitrary multi-document reasoning, conflict resolution, or general order invariance. RAM cartridges strip eight header tokens while file cartridges strip zero, so those arms are not a pure storage-medium comparison. Files are written and read in the same execution, with no demonstrated OS-cache eviction. The combined run's shared-memory delta is 894.4 MiB, above the existing 512 MiB gate threshold; it should not be called a zero-spill, fully accepted preset.

**Suggested next presentation step:** show the practical idea of attaching a harbor reference and an engineering reference to a fresh session, then give the four-fact result and operation timings. Keep the broader possibilities as invitations to experiment.

### 1.2 Managed Tier-2 eviction and reload preserves a short exact continuation

Part 1B of [the same artifact](../results/frontier_lego_brains_win.json) deliberately places a 497.79 MiB, 37,966-token state into a cache with a 256 MiB RAM cap. It records one eviction/spill, one file-backed tier hit, a 303.22 ms load, and `logits_restored=true`. All 16 continuation token IDs match the pre-eviction control, and the planted `ZIRCON-884` answer is retained.

This is useful evidence for the **managed `ram://` Tier-2 eviction/reload path with cached logits**. The earlier raw-file `.ikv` load/query problem is a different path and remains blocked. Physical cold-storage latency, process-restart persistence, and arbitrary raw-file continuation are not established by this run.

Small reporting repair: `nvme_logits_from_cache` is null because the runner reads a nonexistent query field. Record the actual `swap_load.logits_restored` evidence instead ([runner](../bench/run_frontier_lego_brains.py), lines 255–273).

### 1.3 Actual approximately 240k-token passkey retrieval is now demonstrated

[The long-context runner](../bench/run_frontier_256k_needle.py) calibrates inputs through `/tokenize`. Its [saved results](../results/frontier_256k_needle_win.json) show:

| Actual input tokens | Insertion position | Decode tok/s | Cold prefill |
|---:|---:|---:|---:|
| 240,002 | 10% | 59.58 | 185.84 s |
| 239,986 | 50% | 60.13 | 185.82 s |
| 240,051 | 90% | 58.30 | 185.88 s |

All three retrieve the passkey. The run records 23,053.96 MiB peak dedicated memory, 1,506.04 MiB remaining dedicated headroom, and a 367.2 MiB shared-memory delta, below the harness's 512 MiB threshold.

**Supported wording:** three successful passkey retrievals at about 240k actual input tokens in the non-speculative `longctx` configuration. Keep the 263,168-token allocation separate from actual input length. The result expands measured recall depth substantially; it is not a complete 262,144-token semantic test or a broad long-document reasoning score. Cold ingestion takes about 3.1 minutes, before the approximately 59 tok/s decode phase.

The accompanying DSpark runs also retrieve the passkey, but show only 13.03 and 14.03 tok/s with shared-memory deltas of 738.96 and 737.12 MiB for draft windows 4,096 and 2,048. Both exceed the experiment's 512 MiB resource threshold. Their `status: ok` denotes completion, not acceptance. These runs use different prompts/output lengths from the non-speculative control, so avoid attributing an exact causal slowdown ratio to speculation or to shared-memory growth alone.

### 1.4 The Makdok levers reveal conditional tuning opportunities

[The lever runner](../bench/run_frontier_makdok_levers.py) and [results](../results/frontier_makdok_levers_win.json) support the following observations:

| Experiment | Recorded result | Practical scope |
|---|---|---|
| Draft window 4,096 versus unset at 88,691 input tokens | Decode 37.04 -> 67.83 tok/s (+83.1%); whole request 53.80 -> 46.76 s (-13.1%); baseline-adjusted peak dedicated usage about 871 MiB lower across the arm | A useful longer-workload candidate. At 29,662 tokens the same change reduces decode 14.3% and increases whole-request time 3.1%. |
| Draft window 16,384 at 88,691 tokens | Fastest whole request in that window sweep: 45.01 s | Selecting by total cold-request time gives a different winner than selecting by decode rate. |
| FAR_Q8_HEADS=8 versus 2 | Whole requests about 10–11% faster at 88,691 and 110,867 tokens, with roughly 314 MiB extra baseline-adjusted dedicated usage | Promising for prefill-dominated requests. Decode improves at 88.7k but worsens at 110.9k. |
| Eight concurrent HTTP requests, graphs ON versus OFF | 218.72 versus 187.98 aggregate generated tok/s over client wall time (+16.35%) | Both arms use the hybrid DSpark configuration. Graphs are slower at concurrency 1, 2, and 4. No otherwise matched non-speculative swarm control is included. |

All eight draft-window and six FAR-head needle checks pass. Output hashes differ between settings, so the evidence is retained needle success, not exact continuation or comprehensive fidelity equivalence. The concurrent HTTP workload has different timing and prompt boundaries from the earlier approximately 376 tok/s `llama-batched-bench` result; those figures should not be ranked directly.

The nominally similar 88.7k/unset-window/heads=2 arms also record 37.04 tok/s in Part 2A versus 81.06 in Part 2B. Generation length and test ordering differ. Keep the +83.1% result attached to its exact within-sweep comparison rather than presenting a universal DSpark improvement. Any candidate promoted to a verified preset should go through the existing quality and resource workflow for that selected configuration.

## 2. Revision 04 repairs that now hold

| Previous finding | Verified progress |
|---|---|
| Environment credential capture | `LLAMA_API_KEY` sentinel is removed. Ordinary long-form `--api-key` values are redacted. Remaining argument forms are listed below. |
| Partial-reference and empty-prose false PASS | Actual committed trace reproduction now returns `INCOMPLETE` for one reference versus ten candidates. Empty prose also returns `INCOMPLETE`. Both produce exit code 2; explicit collect-only mode is available. |
| Token identity disclosure | Selected-token and probability-support identity are tracked separately; mixed support no longer presents itself as pure ID mode. |
| Missing shared-memory counters | Dedicated-only telemetry now retains missing shared data as unknown and returns an INCOMPLETE resource verdict. |
| Adapter selection | The explicit adapter argument is wired into the four named baseline/character/cartridge/populated-context runners. |
| Cartridge preflight | `ask` and `load` share checks, known mismatches can block before restore, and overwriting a snapshot refreshes its sidecar. |
| Publication synchronization | Fidelity title, historical metric labeling, matched-reference specification, turbo historical qualifier, VRAM evidence classes, and synthetic-pool descriptions were corrected. |
| Historical limitations | RESOLUTION now explicitly preserves the old NVMe hybrid timing and the blocked raw-file continuation test, and bounds short-prompt fidelity appropriately. |

These are earned closures of the concrete earlier cases. Keep the repairs while completing the remaining cases below.

## 3. Remaining focused repairs

### 3.1 P1 before affected result publication: finish command credential redaction

[bench/provenance.py](../bench/provenance.py) recognizes a small set of long-form secret flags. Two supported forms still retain a sentinel:

```python
sanitize_command(["llama-server", "-hft", "review-sentinel"])
sanitize_command([
    "bench/run_baseline.py",
    "--server-extra-arg=--hf-token",
    "--server-extra-arg=review-sentinel",
])
```

`-hft` is an upstream alias for `--hf-token` ([pinned source](https://github.com/ggml-org/llama.cpp/blob/1d3aad2fd811a2a5efdd4eeb192eaefc1764519c/common/arg.cpp#L3082)). Baseline supports the forwarding syntax and still records raw `sys.argv`, so this is a reachable capture path. No actual exposed credential was observed in this review.

**Fix:** sanitize the actual executed child arguments, including supported aliases, and handle wrapper forwarding if wrapper commands are also retained. **Acceptance:** both sentinel cases are redacted while useful nonsecret configuration remains inspectable. The original environment-key repair is already working.

### 3.2 P2: required KV/WHT identity must not silently become compatible

[scripts/cartridge.py](../scripts/cartridge.py), lines 182–196, skips build/KV comparisons when either value is missing and then returns `compatible`. WHT mode is not collected or checked. The documented upstream `/props` response does not supply the KV/WHT fields on which full identity would depend ([pinned server source](https://github.com/ggml-org/llama.cpp/blob/1d3aad2fd811a2a5efdd4eeb192eaefc1764519c/tools/server/server-context.cpp#L5631)).

A fixture with matching model hash/context/build, saved q4 settings, and unknown live KV settings is accepted. Differing WHT modes are ignored. No incompatible GPU restore or corrupted output was demonstrated.

**Fix:** obtain effective configuration from the launcher or an explicit server capability. Treat absent required identity as unknown, and make any override explicit. **Acceptance:** unknown or different KV/WHT state cannot be labeled verified-compatible. Retain the now-working shared preflight and sidecar refresh.

### 3.3 P2: capture the actual frontier invocations

The two new server-based runners call `collect_provenance(command=base_info.get("command", []))`, but `build_launch_spec` returns the command separately from `info`. Both new artifacts therefore record `command: []`, and current source will repeat that behavior:

- [run_frontier_256k_needle.py](../bench/run_frontier_256k_needle.py), lines 170–175.
- [run_frontier_makdok_levers.py](../bench/run_frontier_makdok_levers.py), lines 245–250.

The [Lego runner](../bench/run_frontier_lego_brains.py), lines 324–328, records only executable/model and omits the actual Part 1A/1B context, cache, batching, and file arguments. The 240k artifact also omits draft identity despite its speculative arms. Character baseline command arrays remain absent even though their executable/model identities are now collected.

**Fix:** capture each arm's actual command, final environment, and applicable model/draft identity at its execution site. Preserve the recorded historical gaps; do not insert reconstructed metadata as if captured originally. Dirty-state disclosure is useful but does not make the uncommitted source recoverable by itself.

**Acceptance:** newly produced manifests identify the real differing invocations and include the drafter where used. This wiring can be checked with CPU mocks; it does not require another complete GPU sweep.

### 3.4 P2: propagate timing qualifications and surface the new demonstrations

The ledger correctly labels the saved character-v2 NVMe timing as server restore duration plus streamed completion. [The story](../docs/story.md), [results page](../docs/results.md), and payoff chart still call its 1.34 s result client TTFT without that qualification. Update the renderer/chart labels and prose for this historical row. The warm-RAM result remains supported; the current runner now measures client elapsed time for restore.

The new frontier scripts/results are not yet included in the story or generated results page. Add a short experiment section linking the three artifacts. Distinguish composition recall, memory preparation, managed Tier-2 continuation, actual long-input recall, and exploratory tuning. Update the old approximately 116k recall boundary with the new approximately 240k result while retaining the separate full-262k limitation.

Smaller remaining labels from Revision 04 include nominal `8k–32k` buckets described as filled, the old `96k` starting-point references, and the benchmark specification's remaining server-prefill TTFT shorthand. These are propagation fixes, not reasons to repeat measurements.

## 4. Suggested story addition

The cartridge metaphor now has a particularly inviting concrete example. Suggested wording for the author to adapt:

> I packed a harbor reference and an engineering reference into separate global-KV cartridges, then attached both to a fresh session. In this small test, it remembered all four planted facts, even when I reversed the loading order. Injecting both from RAM took about 96 milliseconds; ordinary joint prefill took 19.48 seconds. Those timings measure memory preparation, but the experiment gives the idea a practical shape: choose the reference packs for the conversation you want to have.

Keep the controlled-example qualification alongside this result. Put the full timing boundary and experiment details next to the linked data. The agent instructions and first-cartridge invitation can then lead readers toward this new experiment after their basic setup works.

## Suggested next pass

Finish the three implementation gaps above and synchronize the historical timing labels. Publish the scoped new capability results and give agents a discoverable route to the frontier scripts. Additional measurements should target whichever tuning candidate or broader composition claim the project actually wants to promote next; the existing successful probes remain valuable on their own.
