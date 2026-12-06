# Review handoff — 2026-12-06

This folder records the reading and implementation review requested by Leo, together with suggested corrections and concrete acceptance checks for the next agent. It contains review documents; the implementation, benchmark artifacts, and public article have not been changed by this handoff.

**Reviewed snapshot:** [`bb84ec0457af6b71c6e3fc412bb4da3814eee545`](https://github.com/lbotinelly/inkling-SoG-ROCm/tree/bb84ec0457af6b71c6e3fc412bb4da3814eee545), including the story revision published on December 6, 2026. The initial review covered `b96949bdd19f4f7db0ed605bc88454214d9d3242`. Their [comparison](https://github.com/lbotinelly/inkling-SoG-ROCm/compare/b96949bdd19f4f7db0ed605bc88454214d9d3242...bb84ec0457af6b71c6e3fc412bb4da3814eee545) changes only `docs/story.md`.

Findings are anchored to that snapshot. If implementation changes arrive after it, inspect the corresponding diff before treating an item as still open. A prose correction does not establish that the corresponding preset, metric, or experiment has been repaired.

**Follow-up verification:** [04-follow-up-verification.md](04-follow-up-verification.md) reviews the fixes and new evidence through `90e7c9c`. It confirms substantial repairs and records the remaining acceptance, provenance, compatibility, and publication gaps. Read it alongside [RESOLUTION.md](RESOLUTION.md) for the current review status.

**Latest pass:** [05-frontier-experiments-review.md](05-frontier-experiments-review.md) reviews `71cef60`, verifies the Revision 04 repairs, and assesses the new two-cartridge composition, Tier-2 reload, approximately 240k-token recall, and Makdok tuning experiments. It records the few remaining implementation gaps and suggested article additions.

## Assessment

The repository has a useful Windows ROCm integration study, concrete constrained-memory engineering, inspectable porting work, and an unusually helpful record of failed experiments. Its main remaining problems concern the agreement between effective configuration, what a measurement covers, and the claim attached to it.

Several implementation defects are confirmed. Other items are limits on the conclusions the current experiments support. The latter should be addressed through narrower wording, a controlled follow-up measurement, or both. A defective metric does not by itself establish that generated answers are worse; it establishes that the quoted metric needs correction.

### Preserve the agent-assisted entry point

The repository already supports a tinkerer working with a coding agent: [AGENTS.md](../AGENTS.md) and [CLAUDE.md](../CLAUDE.md) direct the agent through the [bootstrap guide](../docs/getting-started.md), host inspection, hardware-dependent choices, and the [incident log](../docs/lessons-learned.md). This is a substantial accessibility feature. The accumulated troubleshooting knowledge gives the next agent a practical starting point and lets the person focus on choosing an experiment. The initial review underweighted this part of the experience. A fresh-machine agent bootstrap was not independently run during this review.

Preserve that workflow and the character/cartridge demonstrations when applying these findings. Aim for one supported route to a first visible success, followed by optional deeper experiments. Reproducibility repairs should give the instructed agent the exact sources, configuration, and reliable checks it needs to help the tinkerer succeed. The repository also already specifies a procedural validation gate in AGENTS.md rule 5 and bootstrap Phase 4; [BEN-02](02-benchmark-validity.md#ben-02) concerns enforcement and result reporting in the runner.

## Reading order

| Document | Contents |
|---|---|
| [01-implementation-and-reproducibility.md](01-implementation-and-reproducibility.md) | Graph environment semantics, missing WHT preset configuration, clean-build gaps, provenance, and secondary tooling concerns. |
| [02-benchmark-validity.md](02-benchmark-validity.md) | Token identity, reference handling, acceptance criteria, fidelity controls, synthetic storage measurements, context-depth labels, and latency methodology. |
| [03-editorial-and-claim-corrections.md](03-editorial-and-claim-corrections.md) | Already-corrected story passages, remaining public claims, suggested replacement wording, and synchronization across README, article, charts, and generated tables. |
| [04-follow-up-verification.md](04-follow-up-verification.md) | Verification of the implementation/evidence/publication updates at `90e7c9c`, confirmed improvements, remaining gaps, and focused acceptance checks. |
| [05-frontier-experiments-review.md](05-frontier-experiments-review.md) | New capability demonstrations and tuning probes at `71cef60`, verification of Revision 04 repairs, remaining focused fixes, and suggested story copy. |

Issue identifiers remain stable across documents: `IMP-*` for implementation, `BEN-*` for benchmark interpretation, and `DOC-*` for editorial changes. Overlapping issues are cross-referenced so one fix can close several symptoms without duplicating work.

**Priority definitions:** `P1` means correct before relying on or promoting the affected result or verified configuration. `P2` means a focused follow-up for robustness, broader reproducibility, or precision. These are review priorities, not security severity ratings. Editorial items can often be corrected immediately while a related technical result remains provisional.

## First work items

| Order | Issue | Required outcome |
|---|---|---|
| 1 | [IMP-01: graph toggle](01-implementation-and-reproducibility.md#imp-01) | Enable graphs by removing the disabling environment key; rerun the actual ON/OFF comparison. |
| 2 | [IMP-02: fidelity preset](01-implementation-and-reproducibility.md#imp-02) | A clean shell launches the documented WHT and signing configuration. |
| 3 | [BEN-01: token identity](02-benchmark-validity.md#ben-01) | Compare compatible token IDs, preserve raw traces, and replace affected numerical claims with corrected or explicitly provisional results. |
| 4 | [BEN-02: reference and acceptance handling](02-benchmark-validity.md#ben-02) | An explicitly missing reference fails; outcome status distinguishes accepted, failed, and incomplete experiments. |
| 5 | [IMP-03: complete reproduction](01-implementation-and-reproducibility.md#imp-03) | A fresh checkout can acquire the pinned auxiliary sources and build all tools needed for the advertised path. |
| 6 | [BEN-04: synthetic pool](02-benchmark-validity.md#ben-04) and [DOC-03](03-editorial-and-claim-corrections.md#doc-03) | Report the actual storage workload/counts and separate it from model-backed GPU restore results. |

## Suggested execution order

### 1. Correct behavior and descriptions that need no GPU run

Start with the environment construction, token identity, and reference handling. Add regression checks for the demonstrated failure cases rather than broad tests that merely mirror the implementation. Apply the editorial corrections whose evidence is already in the committed JSON: short-prompt capacity versus populated depth, actual needle lengths, the synthetic pool, paired restore baselines, and the character timing labels.

Keep the accepted editorial improvements from `bb84ec0`; [the editorial document](03-editorial-and-claim-corrections.md) lists them. In particular, retain the explicit 61-token qualifier for the peak speculative result, the pending 256k needle test, the offline-only weight rotation qualification, and the untested hardware/paging distinctions.

### 2. Make the configuration reproducible

Use pinned engine/source revisions, full model hashes, patch identities, and effective command/environment manifests. Reproduce one supported Windows RX 7900 XTX path from a clean checkout and a clean shell before broadening hardware claims. A preset that selects a different model or missing optimization should identify that departure rather than retain the measured configuration's label.

### 3. Run only the measurements required to close the affected claims

The issue documents identify which results need rerunning and which can be corrected from stored data. The highest-value GPU follow-ups are the real graph ON/OFF comparison, a correctly configured WHT comparison with fixed weights/reference, populated-context speculative probes, and a same-question streamed restore test. Run GPU experiments sequentially as required by the repository's existing [agent guidance](../AGENTS.md).

If raw traces are insufficient to recompute a metric, state that and rerun the affected case. Preserve original artifacts as historical evidence with their limitations; attach a new metric/configuration version and provenance to replacement results. Do not present new summaries as independently measured when they are derived from old observations.

### 4. Synchronize the publication

Update the generators and regenerate `docs/results.md` and charts where appropriate; the repository directs contributors not to hand-edit the generated results table. Review the README, story, benchmark specification, lessons, presets, and chart labels together. Every displayed result should identify its relevant model/configuration, workload, actual token count, timing boundary, and validation coverage.

## Checks performed during this review

| Check | Observation at the reviewed snapshot |
|---|---|
| Results-table regeneration in memory | Matched the committed `docs/results.md` exactly. |
| Main HIP patch against documented llama.cpp base | `git apply --check` succeeded. |
| Standalone IKV patch against that same base | Failed because `src/ikv_wht/wht_kernels.cu` is absent; the auxiliary source acquisition/build path is missing from the recipe. |
| Clean-environment `fidelity-hive` launch construction | Omitted the WHT and Rademacher opt-ins. |
| Archived reference recalculation using token IDs | Changed the reported parity/KL values; detailed reproduction is in BEN-01. |
| Documented unit discovery on this Linux review host | Four tooling tests passed; the metrics module failed to import because Windows DLLs are loaded at import time. |
| GPU performance and correctness experiments | Inspected the published source and measurements; did not independently rerun Windows GPU workloads. |

These observations support the individual findings; they do not certify every kernel or the untested hardware tiers.

## Recording resolution

For each resolved item, record the implementing commit, the relevant check or result artifact, and any remaining limitation. A concise entry is enough:

```text
Issue: BEN-01
Status: resolved / partial / deferred with reason
Implementation commit:
Evidence or result artifact:
Public claims updated:
Remaining limitation:
```

Mark wording-only fixes separately from technical verification. If an existing result cannot be supported after correction, qualify or withdraw that particular claim while retaining the engineering work and historical record around it.
