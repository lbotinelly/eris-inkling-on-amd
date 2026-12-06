# Implementation and reproducibility revision plan

Reviewed source: `bb84ec0457af6b71c6e3fc412bb4da3814eee545` (`bb84ec0`), 2026-12-06. **All issues below are open at that revision.** This document records findings and proposed work; it does not change the implementation or certify GPU results.

**P1** means resolve before treating the affected configuration, comparison, or reproduction path as release evidence. **P2** means follow-up robustness or usability work. Priorities apply to affected claims, not to every historical result. Code findings were checked against tracked source. No GPU benchmarks were rerun, and the exact commits of the originally measured engine binaries cannot be established from the current result metadata.

## What already holds up

The project contains a substantial inspectable HIP patch, structured launcher arguments, a dry-run mode, recorded results, and an incident log that preserves failed approaches. The main patch passed `git apply --check` against a fresh checkout of the documented upstream base, `1d3aad2fd811a2a5efdd4eeb192eaefc1764519c`. That confirms patch applicability, not compilation or numerical correctness. Preserve these strengths while closing the gaps below. See [`patches/README.md`][patch-readme], [the main patch][main-patch], [`scripts/serve_inkling.py`][launcher], and [`docs/lessons-learned.md`][lessons].

<a id="imp-01"></a>
## IMP-01 — Correct graph enable/disable semantics

**Priority: P1. Status: open at `bb84ec0`. Confirmed source/configuration defect.**

**Evidence.** [`bench/run_rdna3_ablations.py`][ablations] labels `GGML_CUDA_DISABLE_GRAPHS="0"` as graph ON and `"1"` as OFF. [`scripts/serve_inkling.py`][launcher] uses `"0"` for `swarm` and `fidelity-hive`. However, the documented [upstream base, `graph.cuh` lines 65–67][upstream-graph], disables graphs whenever this environment variable **exists**, regardless of its value. The independently inspected [Makdok revision `64d6de3`, same file and lines][makdok-graph], has the same condition. That revision is a source comparison, not an assertion about the measured binary's provenance.

**Impact.** With the inspected implementations, both ablation cases disable graphs. The throughput observations may remain valid measurements, but their differences cannot establish a graph ON/OFF effect. LL-09's causal interpretation and the presets' graph labels need correction. The main patch does not modify this presence check. [Sources: main patch][main-patch], [LL-09][lessons].

**Suggested fix.** Enable graphs by removing the key from the child environment; disable them by setting `"1"`. Apply this consistently to launchers and ablations, including inherited environments. Confirm actual graph execution through supported diagnostics. Mark the existing comparison as superseded rather than silently relabelling historical samples.

**Acceptance criteria.** An ON child environment contains no disable key, including when its parent supplied one. An OFF environment contains the key. Runtime evidence shows the intended mode for each measured binary, and regenerated prose/tables describe only the corrected comparison.

**Rerun scope.** Repeat the focused graph ablation on each claimed engine with matched model, KV types, workload and environment; retain repetitions. Recheck quality if graph execution changes it. No unrelated long-context campaign is required to fix this issue.

<a id="imp-02"></a>
## IMP-02 — Enable the advertised WHT fidelity configuration

**Priority: P1. Status: open at `bb84ec0`. Confirmed clean-environment defect.**

**Evidence.** The `fidelity-hive` preset in [`scripts/serve_inkling.py`][launcher], lines 187–211, sets only the graph variable. In the [main patch][main-patch], lines 4025–4040, `INKLING_LIVE_WHT_KV` defaults to off; lines 3241–3247 make Rademacher signing opt-in. A CPU-only call to `build_launch_spec("fidelity-hive", base_env={})` returned no WHT variables. Conversely, [`docs/research/sources-and-practices.md`][practices], lines 87–90, and [`bench/run_hive_cartridges.py`][hive-bench], lines 310–313, specify the intended configuration.

**Impact.** A fresh shell does not enable the method behind the advertised WHT/Rademacher fidelity result. An inherited shell environment can conceal this. This defect alone does not disprove earlier manually configured runs. GQA-3 is already enabled by default in the patch, lines 791–805; distinguish that performance option from the missing WHT/signing opt-ins. The Hive graph ablation also sets `LLAMA_INKLING_KV_WHT`, a name not consumed by this patch. [Sources: main patch][main-patch], [ablation script][ablations].

**Suggested fix.** Set `INKLING_LIVE_WHT_KV=global` and `INKLING_LIVE_WHT_RADEMACHER=1` explicitly for the intended preset and ablation. Specify other required experimental switches from a verified manifest, rather than relying on ambient values. Correct graph handling through IMP-01.

**Acceptance criteria.** Clean-environment launch construction enables both required settings; conflicting inherited values cannot silently change the named preset. Runtime logs or equivalent diagnostics confirm the selected transform. Results preserve effective settings.

**Rerun scope.** Validate the corrected preset against its intended model and quality reference, then run a small representative throughput check. Reproduce the quoted fidelity figure before carrying it forward as a guarantee of the launcher.

<a id="imp-03"></a>
## IMP-03 — Make auxiliary tools reproducible from a clean checkout

**Priority: P1. Status: open at `bb84ec0`. Confirmed packaging/build gap.**

**Evidence.** [`README.md`][readme] describes the main patch as including `kv_arena` and `gguf_stream_requant_multi`, but its file changes add neither tool nor build registration. The [documented upstream tree][upstream-tree] also lacks those tools and `src/ikv_wht`. [`patches/README.md`][patch-readme], lines 21–28, gives only the upstream clone, checkout, main patch and build sequence. The [standalone IKV patch][ikv-patch] assumes an existing `src/ikv_wht/wht_kernels.cu` from a different source tree. Its clean-base applicability check failed with that path missing.

The [build helper][build-script], line 60, builds only the five named llama executables, not these auxiliary tools. Its source/SDK arguments are required, although the README's short reproduction example invokes it without arguments. This is a concrete missing reproduction chain, not evidence that the original local tools did not exist.

**Suggested fix.** Pin the required construct-llama-hive revision and identify which tree receives each patch. Include reproducible acquisition, HIP compilation, and registration of `ikv_wht_cli`, `kv_arena_cli`, and `gguf_stream_requant_multi`. Supply required build arguments and exact model conversion inputs. Document any local SDK header changes as an applicable patch or precise supported-toolchain alternative.

**Packaging follow-up (P2 recommendation).** The [reviewed repository tree][repo-tree] has no root `LICENSE` file, while the README describes Apache-2.0/MIT-compatible terms. Have the maintainer choose and document an explicit project license and preserve applicable upstream notices. This review makes no legal conclusion and does not select a license on the maintainer's behalf. Acceptance is an explicit license document and clear attribution boundaries.

**Acceptance criteria.** Starting with only the documented prerequisites and clean source directories produces all claimed executables. Every patch passes a check against its pinned target, the tools report versions, and a small cartridge/requantization smoke run succeeds. No undocumented files from the original `work/` tree are needed.

**Rerun scope.** One clean Windows/HIP build and small functional run per auxiliary path. The existing successful main-patch applicability check is reusable evidence; an expensive full benchmark ladder is unnecessary for packaging validation.

<a id="imp-04"></a>
## IMP-04 — Record complete model and execution provenance

**Priority: P1 for new release evidence. Status: open at `bb84ec0`. Confirmed metadata limitation.**

**Evidence.** [`bench/run_baseline.py`][baseline], lines 54–58, hashes only the first 8 MiB of a model and retains 16 hexadecimal characters as `model_sha256_head`. Lines 671–684 record selected arguments but omit the full command, effective experimental environment, engine commit/patch identity, executable digest, and complete model/drafter digests. Lines 72–82 retain only the final line of `--version`; recorded runs consequently expose a compiler description rather than a dependable engine revision. See, for example, [`results/rung4a_hive_hip_requant_win.json`][rung4a].

**Impact.** Changes after the hashed prefix are invisible to the current model identifier. Missing environment and build identity make it difficult to distinguish the intended WHT/graph configuration from another run. A filename and compiler string cannot establish that two measurements used identical artifacts.

**Suggested fix.** Introduce a versioned run manifest: full SHA-256 for input/output GGUFs and drafter; source revisions and patch hashes; executable hash and full version output; command arrays; relevant environment allowlist; toolchain/driver; benchmark revision; reference-file hashes; and acquisition/conversion instructions. Hash large immutable artifacts once and cache only against an adequately verified file identity. Do not capture unrelated environment secrets.

**Acceptance criteria.** A reviewer can identify all measured artifacts and reconstruct the effective invocation without the original shell. Modifying a model after byte 8 MiB changes its recorded digest. Missing historical provenance is explicitly unknown, never retroactively invented.

**Rerun scope.** Exercise manifest generation without a GPU where possible, then capture one representative run for each release configuration. Existing results may remain as historical observations with their limitations; rerun only those retained as reproducible release claims.

<a id="imp-05"></a>
## IMP-05 — Keep CPU tests portable

**Priority: P2. Status: open at `bb84ec0`. Confirmed Linux import failure.**

**Evidence.** [`tests/test_metrics.py`][metric-tests] imports parsing helpers from `bench.run_baseline`; that module imports `ResourceMonitor` at line 37. [`bench/vram_monitor.py`][monitor], lines 30–31, calls `ctypes.WinDLL` at import time. During this reading pass, Linux test discovery failed importing the metrics tests with `AttributeError: module 'ctypes' has no attribute 'WinDLL'`; four tooling tests passed. The README advertises CPU-only unit checks without qualifying them as Windows-only. [Sources: baseline module][baseline], [README][readme].

**Impact.** Contributors cannot run the advertised non-GPU checks on Linux even though the metrics and parsers themselves do not require Windows counters. This finding concerns test/import portability, not a claim that Windows monitoring failed.

**Suggested fix.** Separate pure parsing functions from platform-dependent orchestration. Initialize Windows APIs only when that implementation is selected. Unsupported GPU telemetry should produce an explicit unavailable state, not fabricated zero measurements. Keep genuine Windows integration tests platform-qualified.

**Acceptance criteria.** `python -m unittest discover -s tests -v` runs the pure suite on Windows and Linux; intentional platform skips are clear. Importing metrics or formatting helpers does not load native Windows libraries.

**Rerun scope.** CPU tests on both platforms and a focused Windows monitor smoke check. No model download or performance rerun is required.

<a id="imp-06"></a>
## IMP-06 — Make preset fallback and cartridge compatibility explicit

**Priority: P2. Status: open at `bb84ec0`. Confirmed configuration behavior; proposed safeguards.**

**Evidence.** [`scripts/serve_inkling.py`][launcher], lines 49–58 and 194–205, can select original, larger models when requantized models are absent while retaining the long-context preset. Selection checks existence, not artifact identity. The project records a different memory envelope for the original model in [`README.md`][readme]. [`scripts/cartridge.py`][cartridge], lines 180–192, stores a prompt hash and counts, but no model/build/KV/WHT compatibility manifest. `cmd_ask` restores state before checking for the saved prefix. The [cartridge playbook][playbook] correctly warns that snapshots depend on model, engine and KV configuration; the CLI does not enforce that warning.

**Impact.** A named verified preset can silently depart from its measured artifact and memory budget. Cartridge users can request an incompatible restore without a clear preflight explanation. These are failure opportunities, not evidence that every fallback spills or every mismatched restore corrupts output.

**Suggested fix.** Require the verified artifact by default, or make fallback an explicit mode with its own bounded context and status. Add a cartridge manifest tied to IMP-04; validate locally available identity and prefix metadata before restore. Treat absent historical manifests as unknown. Clarify that changing the supplied prefix may cause reevaluation rather than a guaranteed cache hit.

**Acceptance criteria.** Missing verified artifacts cannot silently retain their verification label. Compatible snapshots restore successfully; known-incompatible snapshots are rejected with the mismatched fields; unknown compatibility is visible. Prefix/metadata validation occurs before changing the target slot.

**Rerun scope.** CPU selection/manifest tests, then one matching and one deliberately mismatched server restore using small contexts. No full context sweep is necessary.

<a id="imp-07"></a>
## IMP-07 — Harden timeout cleanup and resource monitoring

**Priority: P2. Status: open at `bb84ec0`. Secondary robustness findings from static control-flow review.**

**Evidence.** In [`bench/run_baseline.py`][baseline], lines 183–188 and 245–250, and [`bench/run_hive_cartridges.py`][hive-bench], lines 64–69 and 166–171, `communicate(timeout=...)` is followed by a `finally` that only removes the PID from monitoring. Those paths contain no timeout termination/reaping step. [`bench/vram_monitor.py`][monitor], lines 116–124, chooses the adapter with the largest initial dedicated-memory usage; lines 207–221 convert missing baselines to zero and report peaks. [`bench/metrics.py`][metrics], lines 167–170, checks resource-field presence without requiring successful samples or adapter identity.

**Impact.** An unhandled timeout can leave work running after it is no longer monitored. On a different multi-GPU host, the busiest desktop adapter may not be the benchmark device. Missing telemetry can look deceptively complete. These scenarios were not reproduced on GPU hardware during this review, and do not invalidate runs that demonstrably collected appropriate samples.

**Suggested fix.** Centralize child lifecycle handling: terminate on timeout, escalate to kill when needed, drain/reap, then remove monitoring. Associate telemetry with the explicitly selected device and record that mapping. Report monitor startup/parse failures and insufficient samples as unavailable/error; do not permit such runs to pass a no-spill gate.

**Acceptance criteria.** A deliberately timed-out lightweight child leaves no process behind. Missing or malformed counter output cannot produce a passing resource gate. A multi-adapter fixture selects the requested device rather than the largest idle allocation. Windows integration confirms the mapping and useful samples.

**Rerun scope.** CPU failure-injection tests plus a short Windows monitor check. Revisit historical memory claims only if the original adapter mapping or sample validity is actually unresolved.

## Suggested implementation order

Fix IMP-01 and IMP-02 together, establish IMP-04 manifests before recording replacements, then complete IMP-03's clean reproduction. Address IMP-05–07 as focused follow-ups. Preserve historical JSON and link replacement runs to their predecessors. Coordinate quality/reference changes with [the benchmark revision plan](02-benchmark-validity.md) and public wording with [the editorial revision plan](03-editorial-and-claim-corrections.md).

## Pinned source references

[readme]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/README.md
[repo-tree]: https://github.com/lbotinelly/inkling-SoG-ROCm/tree/bb84ec0457af6b71c6e3fc412bb4da3814eee545
[launcher]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/scripts/serve_inkling.py
[cartridge]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/scripts/cartridge.py
[ablations]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_rdna3_ablations.py
[baseline]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_baseline.py
[hive-bench]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/run_hive_cartridges.py
[monitor]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/vram_monitor.py
[metrics]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/bench/metrics.py
[metric-tests]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/tests/test_metrics.py
[patch-readme]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/patches/README.md
[main-patch]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/patches/construct-llama-hive-hip-gfx1100.patch
[ikv-patch]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/patches/ikv-wht-hip-gfx1100.patch
[build-script]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/scripts/build-llama-hip-win.cmd
[lessons]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/docs/lessons-learned.md
[practices]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/docs/research/sources-and-practices.md
[playbook]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/docs/cartridges-and-presets.md
[rung4a]: https://github.com/lbotinelly/inkling-SoG-ROCm/blob/bb84ec0457af6b71c6e3fc412bb4da3814eee545/results/rung4a_hive_hip_requant_win.json
[upstream-graph]: https://github.com/ggml-org/llama.cpp/blob/1d3aad2fd811a2a5efdd4eeb192eaefc1764519c/ggml/src/ggml-cuda/graph.cuh#L65-L67
[upstream-tree]: https://github.com/ggml-org/llama.cpp/tree/1d3aad2fd811a2a5efdd4eeb192eaefc1764519c
[makdok-graph]: https://github.com/Makdok/llama.cpp-inkling2-amd/blob/64d6de3f330689ce4e713c25d7a90ae6a9a36ae6/ggml/src/ggml-cuda/graph.cuh#L65-L67
