# Benchmark validity: implementation handoff

## Scope and disposition

This handoff reviews commit **`bb84ec0457af6b71c6e3fc412bb4da3814eee545`**. It records source inspection, checks against committed JSON, and small CPU calculations. **The reviewer did not independently rerun GPU inference.** Priorities below concern the reliability of measurements and claims, not an assertion that the optimized model produces bad answers.

Preserve the historical results. Add corrected derived metrics or newly identified runs with explicit provenance; do not silently replace old measurements. Retain the demonstrated engineering achievements: the recorded `262,144`-depth throughput, the large improvement after avoiding the WDDM spill cliff, model-backed arena restores, and the rejected SWA-drop experiment. A broken fidelity metric does not erase those observations.

Complete BEN-01 and BEN-02 before using the harness to approve new optimizations. BEN-04 and BEN-05 allow immediate documentation corrections from existing evidence. BEN-03 and BEN-06 define targeted additional measurements. BEN-07 limits repetition to claims whose uncertainty matters. Implementation/build/preset repairs are covered by the companion handoff; stabilize those configurations before collecting replacement measurements.

<a id="ben-01"></a>

## BEN-01 — Token identity in parity and KL

**Priority: P1 — confirmed metric correctness bug.**

**Evidence.** In [bench/metrics.py](../bench/metrics.py), [snapshot lines 48–59 and 90–114](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/metrics.py), probability maps use decoded `token` strings and greedy parity compares those strings. Distinct token IDs in the committed references render as `""`, including `200010` and `200008`. They therefore collapse into one probability entry and can count as matching generated tokens.

Recomputing the existing reference comparisons, then changing only the comparison keys to the already recorded IDs, produced:

| Comparison with vanilla FP16-KV reference | Existing string keys | Token-ID keys |
|---|---:|---:|
| Makdok greedy matches | 57/320 | 55/320 |
| Makdok step-zero KL | 0.921341 | 1.061109 |
| Hive step-zero KL | 1.355652 | 1.483177 |

Inputs are [ref_vanilla_rocm_fp16kv.json](../results/ref_vanilla_rocm_fp16kv.json), [ref_makdok_fp16kv.json](../results/ref_makdok_fp16kv.json), and [ref_hive_iq4nl_fp16kv.json](../results/ref_hive_iq4nl_fp16kv.json). The original calculations reproduce the corresponding archived rung values. These are corrected **top-K surrogate** calculations, not full-vocabulary KL.

**Impact.** The error demonstrably affects published numbers. It can also report perfect agreement for different selected tokens. Candidate rung traces are normally reduced to previews in `run_baseline.py`; only `--save-reference` preserves their full probability records, so not every historical metric can be corrected without another inference run.

**Suggested change.** Use stable token IDs for selected-token equality and probability support, with an explicit tokenizer compatibility check. Reject absent or ambiguous identities for token-level comparison. Save candidate probability traces, prompt identities, and reference identity separately from the compact result summary.

**Small CPU reproduction.** Run from the repository root using a shell that supports a heredoc; the Python body also works in an interactive interpreter. It changes only in-memory objects:

```bash
python - <<'PY'
import math
from bench.metrics import compute_topk_kl

def sample(chosen, p):
    return [{"id": "probe", "steps": [{
        "token": "", "id": chosen,
        "top_logprobs": [
            {"token": "", "id": 200010, "logprob": math.log(p)},
            {"token": "", "id": 200008, "logprob": math.log(1 - p)},
        ],
    }]}]

ref, cand = sample(200010, 0.9), sample(200008, 0.1)
print("string keys:", compute_topk_kl(ref, cand))
for prompt in ref + cand:
    for step in prompt["steps"]:
        step["token"] = str(step["id"])
        for entry in step["top_logprobs"]:
            entry["token"] = str(entry["id"])
print("ID keys:", compute_topk_kl(ref, cand))
PY
```

Current behavior is match `1/1`, KL `0`; ID-based behavior is match `0/1`, KL approximately `1.75778`.

**Acceptance and reruns.** Add the collision case to metric tests and verify the archived comparisons above. Recalculate wherever raw traces survive, recording metric version and source files. Rerun only the quality probes lacking raw traces; throughput does not require repetition merely because its adjacent fidelity metric changed.

<a id="ben-02"></a>

## BEN-02 — Fail-closed references and enforcement of documented gates

**Priority: P1 — a missing reference can look like perfect parity.**

**Evidence.** [AGENTS.md](../AGENTS.md) rule 5 requires agents to check parity against an FP16-KV reference, needle recall, repetition, and resource use before making speed claims. [Bootstrap Phase 4](../docs/getting-started.md#phase-4-verify-before-claiming-any-optimization) supplies commands and acceptance criteria for several of those checks. A procedural review gate therefore already exists. In the runner, [bench/run_baseline.py](../bench/run_baseline.py), [snapshot lines 444–454](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_baseline.py), substitutes self-comparison when a requested reference path does not exist. Lines 700–707 validate schema presence and return success; [bench/metrics.py](../bench/metrics.py), lines 145–172, does not evaluate recall, repetition, fidelity, or spill limits.

**Impact.** The runner does not enforce the documented human/agent review gate or record a complete machine-readable acceptance decision. A typo can produce `reference_file=self`, perfect agreement, and a successful exit, undermining the instructed review workflow. Schema-valid failure results can likewise be mistaken for accepted optimizations. The initial review's wording about an absent advertised automatic gate overstated the documentation gap; the remaining concern is reliable enforcement and reporting.

**Suggested change.** Implement the documented checks in the runner and specify acceptance thresholds where the instructions leave them open. Make reference creation an explicit mode; a missing explicitly supplied reference must fail. Require expected prompt coverage and complete measurements. Store per-gate `PASS`, `FAIL`, or `INCOMPLETE`, with the thresholds and reference used. Preserve failed-run data while making the overall outcome machine-readable. Define thresholds before the run; do not choose them to admit a preferred result. Treat missing resource samples as unknown, not zero spill.

**Acceptance and reruns.** CPU cases should establish that a nonexistent reference, empty probability trace, missing prompt, and absent telemetry cannot yield a passing result. A deliberately failed recall/loop fixture should remain inspectable while failing its gate. No GPU rerun is needed to establish this behavior. Annotate historical results as retrospectively evaluated or incomplete where thresholds/evidence are unavailable; do not imply that newly chosen gates were enforced originally.

<a id="ben-03"></a>

## BEN-03 — Matched references and meaningful fidelity scope

**Priority: P1 — needed before comparative quality claims.**

**Evidence.** [bench/metrics.py](../bench/metrics.py), [snapshot lines 99–118](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/metrics.py), independently renormalizes each top-20 distribution and assigns absent tokens `1e-12`. Step-zero KL covers one prediction for each of ten prompts; reference inputs are only 28–65 tokens long. [Rung 4a](../results/rung4a_hive_hip_requant_win.json) uses the Hive IQ4_NL reference, whereas [Rung 2b](../results/rung2b_makdok_hip_q8k_q4v_win.json) uses the Makdok reference. Their `0.2246` and `0.3349` values do not isolate rotation on identical model weights.

**Impact.** Diverged autoregressive prefixes, truncated support, and changed references answer different questions. The existing step-zero correction usefully avoids divergent-prefix comparisons, but ten short-prefix observations cannot establish fidelity at long context. Greedy disagreement also does not, by itself, establish inferior answers.

**Suggested change.** Name the current measure an epsilon-dependent, renormalized top-K KL surrogate. For rotation/KV ablations, hold engine, weights, tokenizer, input, sampling, and reference fixed. Use teacher forcing: evaluate both configurations on the same recorded continuation prefixes rather than each configuration's own generated history. Include selected positions at both short and representative long inputs. Prefer full-distribution logits; if unavailable, disclose retained probability mass and missing-support treatment. Add a small held-out task-quality check appropriate to the intended workload.

**Acceptance and reruns.** Every quality comparison identifies its exact shared reference and evaluated prefixes. Report trajectory agreement separately from teacher-forced distribution change and task success. Correct cross-reference wording immediately. New evidence requires targeted matched A/B quality probes after BEN-01 and configuration repairs; do not repeat the full optimization ladder or claim that a common FP16-KV reference is necessarily a BF16-weight reference.

<a id="ben-04"></a>

## BEN-04 — Synthetic page pool versus restored model context

**Priority: P1 — scope and token-count correction.**

**Evidence.** [bench/run_hive_cartridges.py](../bench/run_hive_cartridges.py), [snapshot lines 243–294](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_hive_cartridges.py), populates synthetic pages and checks 200 sampled reconstructions plus one designated page. The documented upstream [hive/wht_pool.py at 866720c](https://github.com/godspede/construct-llama-hive/blob/866720c/hive/wht_pool.py) labels `synthetic_page` a storage-layer test. Its resident `swap_session` path retrieves page objects and counts their lengths; it performs no GPU transfer or model-context installation.

The wrapper initializes its last session with 180,000 tokens, adds sixteen 64-token shared pages, requests 240,000 tokens from that session, and discards the returned count. Available pages represent **181,056 padded tokens**, yet the elapsed value is named `swap_240k_dram_ms`. The [result](../results/rung4b_hive_cartridges_hip_win.json) reports `1.88 ms`. The pool explicitly selects buffered I/O (`no_buffering=False`).

**Impact.** This is useful synthetic storage-capacity and integrity evidence. It does not establish a live 3.12M-token model memory or a 1.88 ms GPU context restore. “100% reconstruction” describes the tested sample, not exhaustive semantic recall.

**Suggested change.** Separate the synthetic Python page-store result from model-backed `kv_arena` restores. Preserve requested and actual token/page/byte counts, sample size, integrity failures, I/O mode, and whether bytes were copied or merely referenced. Reject undersized requests or label partial retrieval explicitly. Reserve model recall claims for inference queries.

**Acceptance and reruns.** Existing documentation can be corrected without rerunning the pool. A small CPU session-count case should expose the 180k-versus-240k mismatch; record a new synthetic result only if corrected timing/count claims are desired. Live pooled-memory claims require a separate bounded experiment with real captured KV, GPU installation, and subsequent model queries. They are not a prerequisite for retaining the verified single-context arena result.

<a id="ben-05"></a>

## BEN-05 — Actual populated depth and task-specific throughput

**Priority: P1 — distinguish allocation, processing depth, and quality coverage.**

**Evidence.** [bench/run_baseline.py](../bench/run_baseline.py), [snapshot lines 515–531](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_baseline.py), clears prompt reuse for a short binary-search request. [Rung 2c](../results/rung2c_makdok_hip_dspark_win.json) and [Rung 5b](../results/rung5b_hybrid_makdok_requant_dspark_131k_win.json) both record **61 input tokens** for their **173.97/169.16 tok/s** server measurements, with allocations of 65,536/135,168 tokens.

Their needle runs support 117.51–141.96 tok/s for Rung 2c and a combined 109.06–141.96 range across the two stacks' nominal 8k–32k buckets. Actual inputs span **7,335–29,238 tokens**. [Rung 6](../results/rung6_makdok_requant_cpuembd_longctx_win.json) separately records **55.53 tok/s at depth 262,144**, while its highest semantic needle inputs are **116,358–116,483 tokens**. [The revised story](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/docs/story.md) already acknowledges pending 256k needles; preserve that improvement.

**Suggested change.** Show allocated context, actual prompt/depth, output count, task, sampling, batch size, and aggregate/per-stream rate together. Keep approximate bucket labels only alongside actual counts. Describe the 109–142 range as needle-probe throughput. Preserve the 262k throughput claim while clearly separating untested semantic coverage. Eight-stream aggregate throughput is not per-agent latency.

**Acceptance and reruns.** Regenerate existing labels/tables directly from JSON; no inference is needed. A claim about speculative decoding after 131k populated tokens requires a targeted long-input run with logged actual depth. A 256k recall claim requires tokenizer-sized long-input semantic probes at several insertion depths, without truncation. If those runs are deferred, leave the narrower existing claims intact.

<a id="ben-06"></a>

## BEN-06 — Client TTFT, restore timing, and matched demo controls

**Priority: P1 — latency labels and restore correctness scope.**

**Evidence.** [bench/run_character_demo_bench.py](../bench/run_character_demo_bench.py), [snapshot lines 103–124](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_character_demo_bench.py), defines `wait_to_first_token_ms` as server `prompt_ms` plus restore time, and `total_wall_ms` as that sum plus server decode time. It does not measure streaming client arrivals. Cold arms use Q1; warm arms use Q2 (lines 197–215, 275–317). Engines, model files, KV formats, and speculative decoding also change between vanilla and optimized arms.

[bench/run_cartridge_slot_bench.py](../bench/run_cartridge_slot_bench.py), [snapshot lines 269–298](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_cartridge_slot_bench.py), similarly derives a restore-plus-prefill quantity. Both [slot cases](../results/rung2d_makdok_slot_cartridge_win.json) have nonexact continuations despite successful needle answers. In [the arena sequence](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_hive_cartridges.py), lines 95–115, the NVMe-loaded sequence is dropped without querying it; exact equality is checked only for the **ten-token DRAM query**. NVMe is saved after the first query, whereas DRAM was saved before it.

**Impact.** The observed warm savings remain useful, but they are not measured client TTFT or isolated effects of a single optimization. Restarting the server empties its cache, not necessarily the operating system's file cache. Arena DRAM exactness cannot be attached to its NVMe timing.

**Suggested change.** Rename existing fields in derived views to their measured quantities. Add separate monotonic client request, first-content-token, final-token, and restore timings. Match Q1/Q2 across cold and warm comparisons. Add vanilla cached controls only when making a causal cache/backend comparison; retain the current demo as a bundled user-workflow comparison. Save DRAM and disk snapshots at the same state and query both independently. Record cache conditions instead of assuming “cold NVMe.”

**Acceptance and reruns.** Correct current labels and ten-token/DRAM-only qualification from existing data. A targeted demo rerun should use identical prompts and actual streaming clocks. Repeat the arena restore probe once per medium from identical snapshots, retaining token IDs and stating the tested continuation length. No full performance sweep is required. Keep bake/save cost separate so recurring warm savings and one-time preparation are visible.

<a id="ben-07"></a>

## BEN-07 — Replication and qualified memory observations

**Priority: P2 — confidence and resource attribution.**

**Evidence.** [bench/run_baseline.py](../bench/run_baseline.py), [snapshot lines 126–180](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_baseline.py), uses one repetition for extended prefill/depth runs. [bench/vram_monitor.py](../bench/vram_monitor.py), [snapshot lines 116–124 and 152–220](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/vram_monitor.py), selects the adapter with highest initial dedicated usage and samples adapter-wide counters. Rung 6 records approximately 170 MiB shared-memory growth and 434 MiB minimum dedicated headroom; those samples support avoidance of the severe spill cliff, not literal proof of zero paging.

**Suggested change.** Identify the actual inference adapter, retain timestamped samples and measurement validity, and qualify results as “no observed sustained spill.” Attach uncertainty to small tuning deltas. Batch scaling can motivate a launch-overhead hypothesis; it cannot by itself prove the bottleneck. Separate kernel/model changes before attributing their individual contributions.

**Acceptance and reruns.** Correct literal zero-spill and definitive bottleneck wording now. Repeat only close decisions whose claimed advantage matters, using paired order-controlled runs after configuration repairs. Record dispersion and stop once uncertainty resolves that decision. Adapter matching and missing-sample behavior can be checked without another long-context sweep; rerun resource measurements only when existing adapter attribution or sampling is actually invalid.
