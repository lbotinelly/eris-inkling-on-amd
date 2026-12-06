# Review Resolution Log — 2026-12-06

This ledger tracks the review handoff in [`revisions/README.md`](README.md) (`IMP-01..07`, `BEN-01..07`, `DOC-01..08`) and the follow-up verification in [`revisions/04-follow-up-verification.md`](04-follow-up-verification.md), preserving all historical `results/*.json` artifacts while reporting bounded, verifiable statuses for code, unit tests, GPU reruns, and documentation.

---

## Implementation & Reproducibility (`IMP-01`..`IMP-07`)

### `IMP-01` — Graph enable/disable semantics
- Status: resolved
- Evidence / artifacts: `scripts/serve_inkling.py` (`PresetSpec.enable_graphs`), `bench/run_rdna3_ablations.py`, `results/ablation_rdna3_tunables_v2_win.json`, `tests/test_tooling.py::test_all_presets_build_expected_flags_and_env`
- Remaining limitation: Enabling graphs by unsetting `GGML_CUDA_DISABLE_GRAPHS` confirmed Makdok single-stream decode still prefers pipelined (`108.55` vs `104.98 tok/s` at `d=0`), while true graphs edge `B=8` (`365.82` vs `363.49`) and `pp512` (`4,214` vs `4,086`). Hive HIP with WHT-128 active was essentially tied (`65.74` vs `65.80 tok/s`).

### `IMP-02` — Enable the advertised WHT fidelity configuration
- Status: resolved
- Evidence / artifacts: `scripts/serve_inkling.py` (`PRESETS["fidelity-hive"]`), `tests/test_tooling.py::test_all_presets_build_expected_flags_and_env`, `bench/run_wht_matched_ab.py`, `results/ablation_wht128_matched_iq4nl_requant_win.json`
- Remaining limitation: Verified end-to-end on GPU against a matched `IQ4_NL-requant` FP16 reference (`-24.1%` short-prompt `step0_mean_kl` improvement). Broader long-prefix WHT fidelity remains separate future work.

### `IMP-03` — Reproducible auxiliary tools & root `LICENSE`
- Status: resolved (host SDK prerequisites external)
- Evidence / artifacts: `LICENSE` (Apache-2.0), `patches/ikv-wht-hip-gfx1100.patch`, `scripts/build-hive-tools-win.cmd`, `patches/README.md` (pinned SHAs for `llama.cpp@1d3aad2fd81`, `construct-llama-hive@866720ca5`, `Makdok@64d6de3f3`)
- Remaining limitation: Verified patch application on clean `construct-llama-hive@866720c` worktree and compiled `ikv_wht_cli.exe`, `kv_arena_cli.exe`, and `gguf_stream_requant_multi.exe` locally on Windows (`HIVE_TOOLS_BUILD_OK`). External ROCm SDK / MSVC BuildTools remain host prerequisites.

### `IMP-04` — Provenance & credential hygiene
- Status: resolved in current code; historical/v2 saved JSONs retain explicit provenance gaps
- Evidence / artifacts: `bench/provenance.py` (explicit non-secret allowlist `_SAFE_LLAMA_ENV`, `_SECRET_KEY_RE` exclusion excluding `LLAMA_API_KEY`, `sanitize_command()` + `authentication_configured`, `repo_git_dirty`, `engine_git_dirty`), `bench/run_rdna3_ablations.py` (per-arm commands/env), `bench/run_character_demo_bench.py` (per-arm provenance for Vanilla Vulkan, Vanilla ROCm, and Kitted Companion), `tests/test_tooling.py`
- Remaining boundary on already-saved artifacts:
  - Committed v1/v2 GPU JSONs recorded at `5562eb9` / `90e7c9c` are preserved unmodified (`ablation_rdna3_tunables_v2_win.json` has `command: null` and `demo_vanilla_vs_kitted_character_v2_win.json` has only kitted provenance). New runs generated from current runners record per-arm commands and dirty git status.

### `IMP-05` — Portable CPU unit tests (no import-time `WinDLL`)
- Status: resolved
- Evidence / artifacts: `bench/vram_monitor.py`, `tests/test_metrics.py`, `tests/test_tooling.py`
- Remaining limitation: Deferred Windows DLL loading validated on Linux during follow-up (`15/15` OK) and extended with new regression tests here; no continuous Linux GitHub Actions runner is attached.

### `IMP-06` — Explicit preset fallback & shared cartridge preflight
- Status: resolved
- Evidence / artifacts: `scripts/serve_inkling.py` (`--allow-fallback`, `is_fallback_model`), `scripts/cartridge.py` (`_query_server_props()` collecting `model_path`, `model_sha256`, `n_ctx`, `build_info`, `kv_type_k`/`v`; shared `check_cartridge_compatibility()` enforced in both `cmd_load` and `cmd_ask` with `--force` override; `cmd_save` refreshing sidecar manifests unconditionally), `tests/test_tooling.py`
- Remaining limitation: Legacy `.meta.json` files created without `server_props` emit `compatibility=unknown`.

### `IMP-07` — Harden timeout cleanup, fail-closed resource telemetry & adapter selection
- Status: resolved
- Evidence / artifacts: `bench/vram_monitor.py` (separate `dedicated_samples` / `shared_samples` tracking without substituting `0.0` for missing shared baselines; `shared_telemetry_available`; `telemetry_available=False` and `delta_shared_gpu_mem_mib=None` when shared counter is absent; `--adapter-luid` wired across `run_baseline.py`, `run_dspark_populated_probe.py`, `run_hive_cartridges.py`, and `run_character_demo_bench.py`), `tests/test_metrics.py`
- Remaining limitation: Second-adapter `adapter_luid` filtering is verified via mocked Windows snapshots in CPU unit tests alongside single-GPU RX 7900 XTX measurements containing observed shared-memory deltas.

---

## Benchmark Validity (`BEN-01`..`BEN-07`)

### `BEN-01` — Token-ID parity & complete probability-support identity
- Status: resolved in harness & v2 matched ablation; legacy string-key artifacts marked provisional
- Evidence / artifacts: `bench/metrics.py` (`compute_topk_kl` tracks `prob_support_key_mode`, `unambiguous_token_ids`, `matched_prompts`, `step0_prompts`), `bench/render_results.py`, `tests/test_metrics.py`, `results/ablation_wht128_matched_iq4nl_requant_win.traces.json`
- Remaining limitation: Legacy `rung*.json` files lack retained token-ID traces and remain marked `*` provisional in `docs/results.md`.

### `BEN-02` — Fail-closed references & enforcement of documented gates
- Status: resolved in runner & gate evaluator; historical artifacts remain unmodified
- Evidence / artifacts: `bench/metrics.py` (`evaluate_gates()` enforces `expected_prompts`, `matched_prompts`, `step0_prompts`, `token_key_mode == "id"`, minimum prose `tokens_predicted`/`total_8grams`, and `shared_telemetry_available` / `shared_samples > 0`), `bench/run_baseline.py` (`determine_exit_code()` saves JSON first and exits `2` on `FAIL`/`INCOMPLETE` unless `--collect-only` or `--save-reference`), `tests/test_metrics.py`
- Remaining note: `AGENTS.md` Rule 5 and Bootstrap Phase 4 already specified the procedural review gate; the runner now enforces those checks automatically with machine-readable `PASS`/`FAIL`/`INCOMPLETE` status.

### `BEN-03` — Matched references & fidelity scope
- Status: resolved for matched short-prompt diagnostic; multi-kilotoken fidelity remains future work
- Evidence / artifacts: `bench/run_wht_matched_ab.py`, `results/ref_hive_iq4nl_requant_fp16kv.json`, `results/ablation_wht128_matched_iq4nl_requant_win.json`
- Remaining limitation: Matched A/B isolates `WHT-128` on identical `IQ4_NL-requant` weights using top-20 token-ID KL across 10 short parity prompts (`-24.1%` `step0_mean_kl`: `0.5122 -> 0.3886`, `-53.3%` `step0_max_kl`: `2.3106 -> 1.0796`, `195/320 -> 203/320` greedy). Multi-kilotoken teacher-forced KL and broader downstream tasks remain future work.

### `BEN-04` — Synthetic page pool vs model context restoration
- Status: resolved
- Evidence / artifacts: `bench/run_hive_cartridges.py` (deprecated misleading `swap_240k_dram_ms` alias; keeps `swap_dram_worker_ms` with `dram_actual_tokens`), `results/rung4b_hive_cartridges_v2_win.json`, `bench/render_results.py`, `bench/plot_charts.py`, `docs/getting-started.md`, `README.md`, `AGENTS.md`
- Remaining limitation: Historical v2 JSON retains `swap_240k_dram_ms` unmodified while `docs/results.md`, `README.md`, `AGENTS.md`, and `docs/getting-started.md` attribute the `3.12M`-token pool cleanly to the separate synthetic Python `TwoTierWhtPool` experiment.

### `BEN-05` — Actual populated depth & task-specific throughput
- Status: resolved for populated DSpark curve up to `88.7k` tokens; `256k` needle recall remains pending in `rung*.json`
- Evidence / artifacts: `bench/run_dspark_populated_probe.py`, `results/probe_dspark_populated_ctx_win.json` (`short_61tok=167.47`, `7,519=104.89`, `29,677=103.89`, `59,199=90.95`, `88,706=81.82 tok/s`), `scripts/serve_inkling.py` (`companion-turbo` qualified with historical `Rung 2c` `UD-Q4_K_M`/`draft-n-max 3` context), `docs/story.md`, `docs/cartridges-and-presets.md`
- Remaining limitation: `companion-turbo` preset (`h6-lbf16-requant`, `draft-n-max 5`) itself is unbenchmarked directly and explicitly distinguishes related historical `Rung 2c` (`173.97 tok/s`) evidence.

### `BEN-06` — Client TTFT, single-clock NVMe timing & blocked raw-disk `kv_arena` query
- Status: partially resolved / explicitly bounded
- Evidence / artifacts: `bench/run_character_demo_bench.py` (uses a single monotonic client clock spanning `/slots/0?action=restore` + streamed completion for future runs while recording `client_restore_ms` and `server_restore_ms`), `results/demo_vanilla_vs_kitted_character_v2_win.json`, `results/rung4b_hive_cartridges_v2_win.json` (`nvme_queried=false`, `nvme_query_note`)
- Remaining boundary:
  - In saved `demo_vanilla_vs_kitted_character_v2_win.json`, `kitted_nvme_cartridge` used server `restore_ms` + streamed completion (`client_ttft_ms = 1,337.74 ms`); future runs use the unified single client clock, and OS page cache may assist fresh-server `.bin` reads.
  - On raw `.ikv` disk `swap_load`, `kv_arena_cli` upstream `op_query` hits a `[0, -1)` scratch-copy collision when logits are uncached, so raw-disk continuation validation remains **blocked/deferred** (`nvme_queried=false`) while `10-tok` DRAM exactness (`159.17 ms`, `812.8x`) is separately verified.

### `BEN-07` — Replication & qualified memory telemetry
- Status: bounded in wording & documentation
- Remaining limitation: Depth sweeps remain single-run (`r=1`, driver `32.0.32029.2010`) and WDDM telemetry measures avoiding the severe spill cliff (`+170 MiB` shared delta at `256k`).

---

## Editorial & Publication Synchronization (`DOC-01`..`DOC-08`)

- **`DOC-01`..`DOC-08` + Follow-up Section 6:** Resolved across `bench/plot_charts.py` -> `docs/charts/kv_fidelity_vs_vram.png`, `bench/render_results.py` -> `docs/results.md`, `README.md`, `AGENTS.md`, `docs/story.md`, `docs/lessons-learned.md` (`LL-08`, `LL-09`), `docs/cartridges-and-presets.md`, `scripts/serve_inkling.py`, `docs/getting-started.md` (VRAM tier evidence classes, synthetic `TwoTierWhtPool` attribution, `0.5122 -> 0.3886` KL reference), and `docs/benchmark-spec.md` (matched references, streamed `client_ttft_ms` vs `prompt_ms`), while preserving the agent-assisted onboarding flow (`8a569f6`), coding-agent invitation (`5454148`), playful headings, and `blader/humanizer` constraints (`0` em/en dashes, `0` flagged AI words).
