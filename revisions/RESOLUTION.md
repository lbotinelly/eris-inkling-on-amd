# Review Resolution Log — 2026-12-06

This ledger closes out the review handoff in [`revisions/README.md`](README.md) across `IMP-01..07`, `BEN-01..07`, and `DOC-01..08`, preserving historical baseline JSONs while recording all code fixes, unit tests, targeted GPU reruns, and synchronized documentation updates. In line with `revisions/README.md` (`8a569f6`), it also preserves the agent-assisted entry point (`AGENTS.md`, `CLAUDE.md`, [`docs/getting-started.md`](../docs/getting-started.md), [`docs/lessons-learned.md`](../docs/lessons-learned.md)) and the character/cartridge demonstrations, backing that workflow with pinned upstream SHAs and reproducible build scripts.

## Implementation & Reproducibility (`IMP-01`..`IMP-07`)

### `IMP-01` — Graph enable/disable semantics
- Status: resolved
- Evidence / artifacts: `scripts/serve_inkling.py` (`PresetSpec.enable_graphs`), `bench/run_rdna3_ablations.py`, `results/ablation_rdna3_tunables_v2_win.json`, `tests/test_tooling.py::test_all_presets_build_expected_flags_and_env`
- Public claims updated: `docs/lessons-learned.md` (`LL-09`), `docs/results.md`, `README.md`, `docs/story.md`, `docs/cartridges-and-presets.md`
- Remaining limitation: Enabling graphs by unsetting `GGML_CUDA_DISABLE_GRAPHS` confirmed Makdok single-stream decode still prefers pipelined (`108.55` vs `104.98 tok/s` at `d=0`), while true graphs edge `B=8` (`365.82` vs `363.49`) and `pp512` (`4,214` vs `4,086`). Hive HIP with WHT-128 active was essentially tied (`65.74` vs `65.80 tok/s`).

### `IMP-02` — Enable the advertised WHT fidelity configuration
- Status: resolved
- Evidence / artifacts: `scripts/serve_inkling.py` (`PRESETS["fidelity-hive"]`), `tests/test_tooling.py::test_all_presets_build_expected_flags_and_env`, `bench/run_wht_matched_ab.py`, `results/ablation_wht128_matched_iq4nl_requant_win.json`
- Public claims updated: `docs/results.md`, `docs/charts/kv_fidelity_vs_vram.png`, `README.md`, `docs/story.md`, `docs/cartridges-and-presets.md`
- Remaining limitation: Clean-shell `fidelity-hive` explicitly injects `INKLING_LIVE_WHT_KV=global`, `INKLING_LIVE_WHT_RADEMACHER=1`, `GGML_CUDA_INKLING_EXACT_ATTNRES=1`, `INKLING_KV_TYPE_SWA=f16`, and `INKLING_FATTN_VEC_GQA3=1`. Verified end-to-end on GPU against a matched `IQ4_NL-requant` FP16 reference.

### `IMP-03` — Reproducible auxiliary tools & root `LICENSE`
- Status: resolved
- Evidence / artifacts: `LICENSE` (Apache-2.0), `patches/ikv-wht-hip-gfx1100.patch` (`copy from src/ikv_wht/wht_kernels.cu` -> `copy to src/ikv_wht/wht_kernels_hip.cpp`), `scripts/build-hive-tools-win.cmd`, `patches/README.md` (pinned SHAs for `llama.cpp@1d3aad2fd81`, `construct-llama-hive@866720ca5`, `Makdok@64d6de3f3`)
- Public claims updated: `README.md`, `docs/getting-started.md`, `patches/README.md`
- Remaining limitation: Verified `git apply --check` and full `git apply` on a fresh detached worktree of `construct-llama-hive@866720c`, and compiled `ikv_wht_cli.exe`, `kv_arena_cli.exe`, and `gguf_stream_requant_multi.exe` with `scripts/build-hive-tools-win.cmd` (`HIVE_TOOLS_BUILD_OK`). External upstream downloads (ROCm SDK / MSVC BuildTools) remain host prerequisites.

### `IMP-04` — Complete model & execution provenance
- Status: resolved for new runs; historical runs preserved with documented gaps
- Evidence / artifacts: `bench/provenance.py`, `bench/run_baseline.py`, `bench/run_rdna3_ablations.py`, `bench/run_wht_matched_ab.py`, `bench/run_dspark_populated_probe.py`, `bench/run_character_demo_bench.py`, `bench/run_hive_cartridges.py`
- Public claims updated: `docs/benchmark-spec.md` narrative parity across v2 JSONs
- Remaining limitation: All new v2 runs record full cached SHA-256 digests (`executable`, `model`, `draft`), full `--version` text, git HEADs, command array, and allowlisted environment variables. Historical v1 JSONs retain `model_sha256_head`.

### `IMP-05` — Portable CPU unit tests (no import-time `WinDLL`)
- Status: resolved
- Evidence / artifacts: `bench/vram_monitor.py` (`_ensure_win_psapi()` guarded by `sys.platform == "win32"`), `tests/test_metrics.py`, `tests/test_tooling.py`
- Public claims updated: `docs/getting-started.md`
- Remaining limitation: Verified `15/15` unit tests pass with `bench/vram_monitor.py` lazy-loading Windows DLLs only inside `get_process_rss_mib()`. Cross-OS CI on Linux is not attached to GitHub Actions here.

### `IMP-06` — Explicit preset fallback & cartridge preflight
- Status: resolved
- Evidence / artifacts: `scripts/serve_inkling.py` (`--allow-fallback`, `info["is_fallback_model"]`), `scripts/cartridge.py` (`_query_server_props()`, pre-restore prefix + model check in `cmd_ask`), `tests/test_tooling.py::test_imp06_fallback_warning_and_cartridge_preflight`
- Public claims updated: `docs/cartridges-and-presets.md`
- Remaining limitation: Legacy `.meta.json` files created before this update lack `server_props` and print `compatibility=unknown`.

### `IMP-07` — Harden timeout cleanup & resource monitoring
- Status: resolved
- Evidence / artifacts: `bench/vram_monitor.py` (`run_monitored_subprocess()`, `adapter_luid`, `telemetry_available=False` / `None` deltas on missing samples), `bench/run_baseline.py`, `bench/run_hive_cartridges.py`, `tests/test_metrics.py::test_imp07_timeout_reaps_child_and_missing_monitor_is_incomplete`
- Remaining limitation: Windows multi-adapter hardware fixture not physically tested beyond local single-discrete RX 7900 XTX (`luid_0x00000000_0x0000f8de_phys_0`).

---

## Benchmark Validity (`BEN-01`..`BEN-07`)

### `BEN-01` — Token-ID parity & top-K KL surrogate
- Status: resolved in harness & v2 ablation; historical summaries marked provisional
- Evidence / artifacts: `bench/metrics.py` (`_entry_key`, `compute_topk_kl` -> `v2_token_id_topk_surrogate`), `tests/test_metrics.py::test_ben01_empty_string_token_id_collision_and_archived_refs`, `results/ablation_wht128_matched_iq4nl_requant_win.traces.json`, sibling `.t1a_trace.json` preservation in `bench/run_baseline.py`
- Public claims updated: `docs/lessons-learned.md` (`LL-14`), `docs/story.md`, `README.md`, `docs/results.md`, `docs/charts/kv_fidelity_vs_vram.png`
- Remaining limitation: Historical candidate JSONs did not retain full probability traces, so archived cross-rung scores remain labeled provisional alongside the new matched-weight token-ID A/B.

### `BEN-02` — Fail-closed references & enforcement of documented gates
- Status: resolved
- Evidence / artifacts: `bench/run_baseline.py` (raises `FileNotFoundError` when `--reference-parity` is missing; sets `status: "NO_REFERENCE"` if omitted without `--save-reference`), `bench/metrics.py` (`evaluate_gates()` -> `PASS`/`FAIL`/`INCOMPLETE`), `tests/test_metrics.py::test_ben02_evaluate_gates_explicit_status`
- Remaining limitation: `AGENTS.md` Rule 5 and Bootstrap Phase 4 already defined the procedural verification gate; the runner now enforces that gate fail-closed in code using explicit default thresholds (`max_step0_kl=0.5`, `max_shared_delta_mib=512.0`) and machine-readable `PASS`/`FAIL`/`INCOMPLETE` reporting, while historical JSONs remain unmodified.

### `BEN-03` — Matched references & fidelity scope
- Status: resolved via controlled matched-weight GPU A/B
- Evidence / artifacts: `bench/run_wht_matched_ab.py`, `results/ref_hive_iq4nl_requant_fp16kv.json`, `results/ablation_wht128_matched_iq4nl_requant_win.json`
- Public claims updated: `docs/story.md`, `README.md`, `docs/results.md`, `docs/charts/kv_fidelity_vs_vram.png`, `docs/cartridges-and-presets.md`
- Remaining limitation: Matched A/B isolates `WHT-128` on identical `IQ4_NL-requant` weights using the top-20 token-ID KL surrogate across the 10 parity prompts (`-24.1%` `step0_mean_kl`: `0.5122 -> 0.3886`, `-53.3%` `step0_max_kl`: `2.3106 -> 1.0796`). Full-vocab logits and multi-kilotoken teacher-forced KL remain future work.

### `BEN-04` — Synthetic page pool vs model context restoration
- Status: resolved
- Evidence / artifacts: `bench/run_hive_cartridges.py`, `results/rung4b_hive_cartridges_v2_win.json`, `bench/render_results.py`, `bench/plot_charts.py` (`cartridge_ttft_speedup.png`)
- Public claims updated: `README.md`, `docs/story.md`, `docs/results.md`, `docs/charts/cartridge_ttft_speedup.png`
- Remaining limitation: Clearly separated `TwoTierWhtPool` (`synthetic_storage_test=True`, `no_buffering=False`, 200-page sample, actual `worker11` `181k` DRAM tokens) from live model-backed `kv_arena_cli` swaps. Live pooled multi-session model inference remains future work.

### `BEN-05` — Actual populated depth & task-specific throughput
- Status: resolved via populated-context GPU probe & label sync
- Evidence / artifacts: `bench/run_dspark_populated_probe.py`, `results/probe_dspark_populated_ctx_win.json` (`short_61tok=167.47`, `7,519=104.89`, `29,677=103.89`, `59,199=90.95`, `88,706=81.82 tok/s`)
- Public claims updated: `docs/story.md`, `README.md`, `docs/results.md`, `docs/charts/decode_ladder.png`, `docs/charts/context_depth_curve.png`, `docs/cartridges-and-presets.md`
- Remaining limitation: `256k` semantic needle retrieval remains explicitly marked pending (`12/12` verified up to `128k` / `116k` actual tokens).

### `BEN-06` — Client TTFT, restore timing & matched demo controls
- Status: resolved via matched-prompt streamed GPU rerun & `kv_arena` v2 rerun
- Evidence / artifacts: `bench/run_character_demo_bench.py`, `results/demo_vanilla_vs_kitted_character_v2_win.json` (identical `15,962`-tok prompt across all 5 arms + true streaming SSE `client_ttft_ms`: `10.35s` ROCm -> `1.34s` NVMe `7.7x` / `0.62s` RAM `16.6x`), `bench/run_hive_cartridges.py`, `results/rung4b_hive_cartridges_v2_win.json`
- Public claims updated: `docs/story.md`, `README.md`, `docs/results.md`, `docs/charts/vanilla_vs_kitted_payoff.png`, `docs/charts/cartridge_ttft_speedup.png`
- Remaining limitation: On raw file `swap_load`, `kv_arena_cli` upstream `op_query` lacks cached logits and hits a `[0, -1)` scratch-copy position bug (`X = Y = np - 1`), so NVMe `.ikv` load latency (`1,029.30 ms`) is measured separately from the 10-token DRAM exactness verification (`159.17 ms`, `812.8x`, `dram_exact=True`). Also OS page cache may assist fresh-server `.bin` reads in `demo_vanilla_vs_kitted_character_v2_win.json`.

### `BEN-07` — Replication & qualified memory telemetry
- Status: resolved in wording & documentation
- Public claims updated: `docs/story.md`, `docs/results.md`, `docs/charts/vanilla_vs_kitted_payoff.png`
- Remaining limitation: Depth sweeps remain single-run (`r=1`, driver `32.0.32029.2010`) and WDDM telemetry measures avoiding the severe spill cliff (`+170 MiB` shared delta at `256k`, `434 MiB` min dedicated headroom).

---

## Editorial & Publication Synchronization (`DOC-01`..`DOC-08`)

- **`DOC-01`..`DOC-08`:** Resolved across `README.md`, `docs/story.md`, `docs/lessons-learned.md`, `docs/cartridges-and-presets.md`, `docs/getting-started.md`, `bench/render_results.py` -> `docs/results.md`, and `bench/plot_charts.py` -> `docs/charts/*.png`. Fixed FP16 global footprint math (`32.0 KiB/tok`), replaced unbacked `96k`/`80.41` with measured `64k`/`87.50`, narrowed Zero-RoPE portability claims to prefix restoration & shared-prefix reuse, separated synthetic pool metrics, synchronized all preset/loader claims with tested artifacts, and preserved `docs/story.md`'s conversational style and `blader/humanizer` constraints (`0` em/en dashes, `0` flagged AI words).
