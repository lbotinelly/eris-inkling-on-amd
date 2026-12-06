# Measured Benchmark Results (`RX 7900 XTX`, `gfx1100`)

Auto-generated from `results/*.json` by `python bench/render_results.py`. For root causes behind spills, rejected ablations, and platform workarounds, see [`docs/lessons-learned.md`](lessons-learned.md).

## Visual Overview

![Decode Throughput Ladder](charts/decode_ladder.png)
![Context Depth Scaling](charts/context_depth_curve.png)
![Cartridge TTFT & Page Scan](charts/cartridge_ttft_speedup.png)
![KV Quantization Fidelity](charts/kv_fidelity_vs_vram.png)
![Vanilla vs. Kitted-Out Inkling Payoff](charts/vanilla_vs_kitted_payoff.png)

## Tier 2 — Throughput & Batch Scaling (`tok/s`)

| Run ID | Backend | KV | `pp512` | `pp2048` | `pp4096` | `tg128 @ d=0` | `tg128 @ 4k` | `tg128 @ 16k` | `tg128 @ 32k` | `tg128 @ 64k` | `tg128 @ 128k` | `tg128 @ 192k` | `tg128 @ 256k` | `B=1 / B=4 / B=8` | Effective Decode |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rung0_5a-rocm-q4km-q4kv` | `rocm` | `q4_0` | 2386.66 | 1496.33 | 2146.81 | 69.32 | 74.54 | 73.30 | 70.21 | 64.70 | — | — | — | `76.33 / 222.10 / 345.31` | 51.89 (server) |
| `rung0_5b-rocm-q4km-q4kv-dspark` | `rocm` | `q4_0` | — | — | — | — | — | — | — | — | — | — | — | — | 75.55 (server) |
| `rung0-rocm-q4km-f16kv` | `rocm` | `f16` | 2408.48 | 1471.03 | 2165.12 | 82.19 | 76.41 | 67.73 | — | — | — | — | — | `72.44 / 151.39 / 200.97` | 80.01 (prose) |
| `rung0-vulkan-q4km-f16kv` | `vulkan` | `f16` | 58.86 | 57.49 | — | 71.02 | 40.76 | — | — | — | — | — | — | `30.39 / 64.66 / 76.88` | 67.53 (prose) |
| `rung1a-erisinky-hip-slow` | `erisinky-hip-slow` | `f16` | 17.10 (p23) | — | — | — | — | — | — | — | — | — | — | — | 25.67 (engine) |
| `rung1c-erisinky-hip-fast` | `erisinky-hip-fast` | `f16` | 17.20 (p23) | — | — | — | — | — | — | — | — | — | — | — | 23.42 (engine) |
| `rung1d-erisinky-hip-slow-vram18` | `erisinky-hip-slow` | `f16` | 15.20 (p23) | — | — | — | — | — | — | — | — | — | — | — | 26.20 (engine) |
| `rung2a_makdok_hip_f16kv_win` | `rocm` | `f16` | 4216.37 | 2243.83 | 3916.27 | 111.18 | 100.23 | 97.83 | — | — | — | — | — | `107.70 / 272.89 / 375.76` | 106.96 (server) |
| `rung2b_makdok_hip_q8k_q4v_win` | `rocm` | `q8_0/q4_0` | 4223.85 | 2283.86 | 3822.06 | 107.44 | 98.99 | 99.07 | 94.74 | 87.50 | 2.03 | — | — | `105.40 / 271.58 / 371.30` | 105.63 (server) |
| `rung2c_makdok_hip_dspark_win` | `rocm` | `q8_0/q4_0` | — | — | — | — | — | — | — | — | — | — | — | — | 173.97 (server) |
| `rung3a_hive_hip_0001_0003_f16kv_win` | `rocm` | `f16` | 2072.21 | 1450.02 | 1924.64 | 65.50 | 62.34 | 60.47 | — | — | — | — | — | `65.01 / 206.85 / 307.89` | 64.44 (server) |
| `rung3b_hive_hip_wht128_q4kv_gqa3_win` | `rocm` | `q4_0` | 2075.86 | 1458.41 | 1930.65 | 64.17 | 60.17 | 59.52 | — | — | — | — | — | `63.45 / 202.56 / 303.40` | 62.08 (server) |
| `rung4a_hive_hip_requant_131k_win` | `rocm` | `q4_0` | 2070.13 | 1386.59 | 1921.13 | 65.36 | 62.43 | 61.48 | 59.49 | 56.10 | 51.01 | — | — | `65.29 / 207.43 / 308.10` | 65.07 (server) |
| `rung5a_hybrid_makdok_requant_131k_win` | `rocm` | `q8_0/q4_0` | 3601.59 | 1431.57 | 3351.91 | 108.23 | 98.57 | 98.41 | 73.45 | 82.97 | 72.85 | — | — | `102.32 / 273.21 / 376.44` | 102.49 (server) |
| `rung5b_hybrid_makdok_requant_dspark_131k_win` | `rocm` | `q8_0/q4_0` | — | — | — | — | — | — | — | — | — | — | — | — | 169.16 (server) |
| `rung6_makdok_requant_cpuembd_256k_win` | `rocm` | `q8_0/q4_0` | 3719.45 | 2045.88 | 3362.81 | 97.68 | 88.77 | 91.86 | 87.09 | 79.11 | 66.53 | 61.42 | 55.53 | `99.33 / 261.71 / 361.56` | 93.90 (server) |

## Tier 1 & Tier 3 — Parity, Needle Recall, Cold TTFT, Anti-Looping & Resource Envelope

> **Historical / provisional notice (`*`):** Historical `rung*.json` parity entries marked `*` used earlier surface-text matching and/or cross-weight references before `BEN-01` token-ID traces. For the controlled matched-weight short-prompt WHT-128 fidelity check (`v2_token_id_topk_surrogate`), see the [Matched-Weight WHT-128 A/B table](#matched-weight-wht-128-on-vs-off-ab-iq4_nl-requant-token-id-metrics-ben-01ben-03) below.

| Run ID | Greedy Match | KL (`step0` vs `seq-mean`) | Needle Recall (Cold TTFT) | Prose `near_dup8` (`exact`) | Peak Ded. VRAM (`Delta`) | Min Free VRAM | Peak Shared Spill (`Delta`) | Peak RSS |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `rung0_5a-rocm-q4km-q4kv` | `156/320*` | `1.275e+01 (seq-mean)*` | `8k`: 5/5 (4.11s)<br>`16k`: 5/5 (8.47s)<br>`32k`: 5/5 (20.90s) | `0 (0)` | 23673 MiB (+18963) | 887 MiB | 1107 MiB (+511) | 19803 MiB |
| `rung0_5b-rocm-q4km-q4kv-dspark` | `119/320*` | `1.594e+01 (seq-mean)*` | `8k`: 3/3 (4.61s) | `10 (0)` | 23662 MiB (+18604) | 898 MiB | 1614 MiB (+1011) | 19416 MiB |
| `rung0-rocm-q4km-f16kv` | `320/320*` | `0.000e+00 (seq-mean)*` | `8k`: 0/5 (4.24s)<br>`16k`: 2/5 (8.94s) | `0 (0)` | 23250 MiB (+18441) | 1310 MiB | 1603 MiB (+984) | 22731 MiB |
| `rung0-vulkan-q4km-f16kv` | `262/320*` | `4.448e+00 (seq-mean)*` | `4k`: 0/3 (2.56s) | `0 (0)` | 22404 MiB (+17808) | 2156 MiB | 1727 MiB (+1109) | 19170 MiB |
| `rung1a-erisinky-hip-slow` | `39/39 (haiku)` | `—` | `8k`: 1/1 (140.98s) | `0 (0)` | 22296 MiB (+17278) | 2264 MiB | 2226 MiB (+1624) | 17520 MiB |
| `rung1c-erisinky-hip-fast` | `39/39 (haiku + spec OK)` | `—` | `8k`: 1/1 | `0 (0)` | 22225 MiB (+17173) | 2335 MiB | 2247 MiB (+1645) | 18168 MiB |
| `rung1d-erisinky-hip-slow-vram18` | `39/39 (haiku)` | `—` | `8k`: 1/1 (299.22s) | `0 (0)` | 22334 MiB (+17299) | 2226 MiB | 2205 MiB (+1599) | 17496 MiB |
| `rung2a_makdok_hip_f16kv_win` | `57/320*` | `9.213e-01 (step0)*` | `8k`: 5/5 (2.33s)<br>`16k`: 5/5 (4.57s) | `0 (0)` | 21653 MiB (+17802) | 2907 MiB | 725 MiB (+126) | 15264 MiB |
| `rung2b_makdok_hip_q8k_q4v_win` | `183/320*` | `3.349e-01 (step0)*` | `8k`: 5/5 (2.40s)<br>`16k`: 5/5 (4.77s)<br>`32k`: 5/5 (9.84s) | `0 (0)` | 22160 MiB (+18344) | 2400 MiB | 2309 MiB (+1797) | 15370 MiB |
| `rung2c_makdok_hip_dspark_win` | `190/320*` | `3.347e-01 (step0)*` | `8k`: 3/3 (2.47s)<br>`16k`: 3/3 (4.94s)<br>`32k`: 3/3 (10.04s) | `0 (0)` | 21871 MiB (+18084) | 2689 MiB | 752 MiB (+241) | 15200 MiB |
| `rung3a_hive_hip_0001_0003_f16kv_win` | `144/320*` | `1.356e+00 (step0)*` | `8k`: 5/5 (4.63s)<br>`16k`: 5/5 (9.12s) | `86 (85)` | 22605 MiB (+18799) | 1955 MiB | 655 MiB (+143) | 22681 MiB |
| `rung3b_hive_hip_wht128_q4kv_gqa3_win` | `193/320*` | `2.338e-01 (step0)*` | `8k`: 5/5 (4.57s)<br>`16k`: 5/5 (9.11s) | `0 (0)` | 22108 MiB (+18303) | 2452 MiB | 655 MiB (+143) | 20861 MiB |
| `rung4a_hive_hip_requant_131k_win` | `229/320*` | `2.246e-01 (step0)*` | `8k`: 3/3 (4.51s)<br>`32k`: 3/3 (18.96s)<br>`64k`: 3/3 (42.79s) | `0 (0)` | 21059 MiB (+17180) | 3501 MiB | 758 MiB (+246) | 19567 MiB |
| `rung5a_hybrid_makdok_requant_131k_win` | `136/320*` | `2.744e-01 (step0)*` | `8k`: 3/3 (2.11s)<br>`32k`: 3/3 (8.93s)<br>`64k`: 3/3 (20.85s) | `0 (0)` | 21376 MiB (+17496) | 3184 MiB | 713 MiB (+202) | 14173 MiB |
| `rung5b_hybrid_makdok_requant_dspark_131k_win` | `166/320*` | `2.840e-01 (step0)*` | `8k`: 3/3 (2.19s)<br>`32k`: 3/3 (9.26s)<br>`64k`: 3/3 (21.39s) | `0 (0)` | 22307 MiB (+18427) | 2253 MiB | 823 MiB (+311) | 14391 MiB |
| `rung6_makdok_requant_cpuembd_256k_win` | `136/320*` | `2.744e-01 (step0)*` | `8k`: 3/3 (2.53s)<br>`32k`: 3/3 (10.71s)<br>`64k`: 3/3 (25.10s)<br>`128k`: 3/3 (68.60s) | `0 (0)` | 24126 MiB (+19740) | 434 MiB | 719 MiB (+170) | 14318 MiB |

## Cartridge & Slot-Cache Benchmarks (Warm-State Reuse)

| Run ID | Case | Cold TTFT (`tok/s`) | Save (`ms`, `KiB/tok`) | RAM Restore (`ms`, `Speedup`) | Disk Restore Total (`ms`, `Speedup`) | Greedy Exact Match | Needle (`Cold/RAM/Disk`) |
|---|---|---:|---:|---:|---:|---:|---|
| `rung2d_makdok_slot_cartridge_win` | `8k` (7289 tok) | 2667.4 ms (2732.6) | 373.4 ms (80.81 KiB/t) | 115.4 ms (23.1x) | 468.1 ms (5.7x) | `NO` | `PASS/PASS/PASS` |
| `rung2d_makdok_slot_cartridge_win` | `32k` (28691 tok) | 10057.5 ms (2852.7) | 556.8 ms (30.46 KiB/t) | 118.2 ms (85.1x) | 669.3 ms (15.0x) | `NO` | `PASS/PASS/PASS` |

## `WHT-KV4` Codec, HIP Page Scan, `kv_arena` Swaps & Synthetic 3.12M Pool (`rung4b_hive_cartridges_hip_win`)

- **Global `WHT-KV4` footprint:** `8.25 KiB/tok` | **Tiered-SWA:** `26.25 MiB` (vs `160 MiB` FP16)
- **HIP 2-bit Page Scan (`gfx1100`, `cuda=True`):** `256k = 1.429 ms`, `1M = 5.567 ms` (needle rank `1` at `10/50/90%`)

| Variant | Bytes/vec | Attn Cosine | Output Logit KL | Top-1 Match |
|---|---:|---:|---:|---:|
| `q4_0` | 72 | 0.99784 | 0.01604 | `True` |
| `wht_kv4` | 66 | 0.99856 | 0.00658 | `True` |
| `wht_kv4_dc` | 66 | 0.99864 | 0.00565 | `True` |
| `wht_tiered_swa` | 66 | 0.99856 | 0.00509 | `True` |
| `wht_combined` | 66 | 0.99864 | 0.00513 | `True` |

| Arena Swap Case | Tokens | Cold Prefill | DRAM Save | DRAM Load (`Speedup`) | NVMe Load | DRAM Exact (`10-tok`) | DRAM Needle | NVMe Queried |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `32k` | 40501 | 29296.1 ms | 190.12 ms | 62.27 ms (470.4x) | 370.33 ms | `True` | `True` | No (v1 harness) |
| `100k` | 126501 | 129467.9 ms | 423.71 ms | 162.00 ms (799.2x) | 1020.11 ms | `True` | `True` | No (v1 harness) |

- **Synthetic Two-Tier Page Store Benchmark (`3,121,472` synthetic token positions, buffered I/O, not live GPU model inference):** Tier-1 DRAM `6655.17 MiB` (12907 pages), Tier-2 NVMe `18493.41 MiB` (35866 pages), Dedup hits `240`, `worker DRAM swap (181,056 (worker11) tok) = 1.88 ms`, `100k NVMe swap = 155.4 ms`, `240k NVMe swap = 347.73 ms`, `200`-page sample reconstruction `100.0%`.

## `WHT-KV4` Codec, HIP Page Scan, `kv_arena` Swaps & Synthetic 3.12M Pool (`rung4b_hive_cartridges_v2_win`)

- **Global `WHT-KV4` footprint:** `8.25 KiB/tok` | **Tiered-SWA:** `26.25 MiB` (vs `160 MiB` FP16)
- **HIP 2-bit Page Scan (`gfx1100`, `cuda=True`):** `256k = 1.474 ms`, `1M = 5.602 ms` (needle rank `1` at `10/50/90%`)

| Variant | Bytes/vec | Attn Cosine | Output Logit KL | Top-1 Match |
|---|---:|---:|---:|---:|
| `q4_0` | 72 | 0.99784 | 0.01604 | `True` |
| `wht_kv4` | 66 | 0.99856 | 0.00658 | `True` |
| `wht_kv4_dc` | 66 | 0.99864 | 0.00565 | `True` |
| `wht_tiered_swa` | 66 | 0.99856 | 0.00509 | `True` |
| `wht_combined` | 66 | 0.99864 | 0.00513 | `True` |

| Arena Swap Case | Tokens | Cold Prefill | DRAM Save | DRAM Load (`Speedup`) | NVMe Load | DRAM Exact (`10-tok`) | DRAM Needle | NVMe Queried |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `32k` | 40501 | 29242.1 ms | 173.86 ms | 61.04 ms (479.1x) | 379.14 ms | `True` | `True` | No (timing only) |
| `100k` | 126501 | 129371.7 ms | 408.23 ms | 159.17 ms (812.8x) | 1029.30 ms | `True` | `True` | No (timing only) |

- **Synthetic Two-Tier Page Store Benchmark (`3,121,472` synthetic token positions, buffered I/O, not live GPU model inference):** Tier-1 DRAM `6655.17 MiB` (12907 pages), Tier-2 NVMe `18493.41 MiB` (35866 pages), Dedup hits `240`, `worker DRAM swap (180032 tok) = 1.94 ms`, `100k NVMe swap = 228.7 ms`, `240k NVMe swap = 409.5 ms`, `200`-page sample reconstruction `100.0%`.

## Ablation — Stock `llama.cpp@1d3aad2fd` vs. Ported Hive Patches `0001–0003` (`IQ4_NL`, `gfx1100`)

| Configuration | `pp512 @ d=0` | `pp512 @ 4k` | `tg128 @ d=0` | `tg128 @ 4k` |
|---|---:|---:|---:|---:|
| Stock `1d3aad2fd` (patches disabled) | 1673.32 | 1053.48 | 45.84 | 44.88 |
| Ported `0001–0003` HIP (`gfx1100`) | **2096.65** | **1795.97** | **65.37** | **63.60** |

## Ablation v2 — True `hipGraph` ON (`GGML_CUDA_DISABLE_GRAPHS` Unset) vs. Pipelined (`=1`) on `gfx1100`

*Supersedes historical v1 `GGML_CUDA_DISABLE_GRAPHS=0` check (`LL-09`, `IMP-01`): `ggml-cuda/graph.cuh` disables graphs whenever the env key exists regardless of value.*

| Variant / Target | `pp512` | `tg128 @ d=0` | `tg128 @ 4k` | `tg128 @ 16k` | `B=1 / B=4 / B=8` |
|---|---:|---:|---:|---:|---:|
| Makdok `hipGraph` ON (env unset) | 4214.06 | 104.98 | 101.16 | 97.27 | `104.17 / 266.61 / 365.82` |
| Makdok Pipelined (`DISABLE_GRAPHS=1`) | 4086.43 | **108.55** (+3.40%) | **101.8** | **98.81** | `103.12 / 267.67 / 363.49` |
| Hive HIP `hipGraph` ON (unset, live WHT-128) | 2087.22 | 65.74 | **62.65** | **61.01** | — |
| Hive HIP Pipelined (`DISABLE_GRAPHS=1`, WHT-128) | 2100.7 | **65.8** (+0.09%) | 62.41 | 61.0 | — |

- **`INKLING2_LAST_ROWS=16` vs `0` (v2):** `pp512` `4279.78` -> `4173.78`, `pp2048` `4447.83` -> `4460.26`, `pp4096` `4420.21` -> `4473.75`.

## Historical v1 Tunables Check (Superseded by Ablation v2 — `DISABLE_GRAPHS=0` Confound)

*Root-cause note: see [`LL-09`](lessons-learned.md#ll-09-hipgraph-on-vs-pipelined-is-workload-dependent-on-windows-gfx1100) for Windows WDDM vs. Linux `gfx1031` behavior.*

| Variant / Target | `pp512` | `tg128 @ d=0` | `tg128 @ 4k` | `tg128 @ 16k` | `B=1 / B=4 / B=8` |
|---|---:|---:|---:|---:|---:|
| Makdok `hipGraph` ON (`DISABLE_GRAPHS=0`) | 4170.97 | 105.05 | 100.17 | 98.26 | `103.16 / 266.32 / 365.04` |
| Makdok Pipelined (`DISABLE_GRAPHS=1`) | 4048.31 | **107.91** (+2.72%) | **101.42** | **98.44** | `102.13 / 265.93 / 363.96` |
| Hive HIP `hipGraph` ON (`DISABLE_GRAPHS=0`) | 2379.41 | **65.65** | **63.2** | **62.2** | — |
| Hive HIP Pipelined (`DISABLE_GRAPHS=1`) | 2381.61 | 65.33 (-0.49%) | 62.6 | 61.65 | — |

- **`INKLING2_LAST_ROWS=16` vs `0` (Makdok prefill):** `pp512` `4220.25` -> **`4242.24`** (`+0.52%`), `pp2048` `4431.11` -> `4435.64`, `pp4096` `4391.59` -> `4411.14`.

## Novel Optimization — Cross-Engine Makdok NVFP4 + Streaming Coda Re-Quantization

- **Conversion:** `models\Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` -> `models\Inkling-2-Mini-h6-lbf16-requant.gguf` (all 20 native `GGML_TYPE_NVFP4` layers `blk.0..19` + `output.weight=Q6_K` untouched; `blk.20..23.ffn_down_exps -> iq4_nl`, `blk.20..23.ffn_gate_up_exps -> q4_K`, `token_embd -> q6_K` — see [`LL-11`](lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned) and [`LL-12`](lessons-learned.md#ll-12-gguf-schema-split-between-inkling2-and-inkling2_loop)).
- **VRAM Reclaimed:** **`1078.97 MiB` (`1.054 GiB`)** (`15.31 GiB -> 14.26 GiB`) in `337.57 s` at a flat **`114.6 MiB` peak host RAM**.
- **Zero-Spill Envelope Beyond 128k (`q8_0/q4_0` KV):** `160k` (`d=163840`): **71.51 tok/s**, `192k` (`d=196608`): `timeout_120s_spill`.

## Bonus Ablation 1A — Host-Mapped `token_embd.weight=CPU` & `256k` All-GPU Envelope

- **Notes:** Includes `--no-warmup` ([`LL-04`](lessons-learned.md#ll-04-llama-bench-warmup-pass-doubles-long-context-probe-time)), `-ot token_embd.weight=CPU` ([`LL-05`](lessons-learned.md#ll-05-host-mapped-token_embd-cpu-offload-frees-362-mib-at-zero-speed-cost)), and keeping `-ub 512` at `256k` ([`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)).
- **`token_embd` GPU vs CPU (`-ub 1024`):** GPU (`pp512=3893.27`, `tg128@0=103.64`, `16k=91.84`) vs CPU (`pp512=3933.48`, `tg128@0=102.9`, `16k=94.05`) — ~0% penalty while freeing ~362 MiB VRAM.
- **Makdok Re-Quant + `token_embd=CPU` (`q8_0/q4_0` KV) All-GPU Envelope:** `176k`: **66.02 tok/s** (136.73s), `192k`: **59.66 tok/s** (163.78s), `208k`: **58.88 tok/s** (179.64s), `224k`: **56.04 tok/s** (203.5s), `240k`: **55.65 tok/s** (227.48s), `256k`: **54.95 tok/s** (243.51s).

## Bonus Ablation 1B — Unselective 10-SWA KV-Drop 4-Tier Gate (`INKLING2_SWA_DROP_N`)

*Rejected via 4-tier gate: see [`LL-13`](lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping) for full root cause.*

| Arm | `tg128 @ 4k` | `tg128 @ 16k` | Greedy Match | `step0_mean_kl` | `8k` Needle | Prose `near_dup8` (`exact`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (`drop=0`) | 90.86 | 93.09 | `136/320` | `0.274` | `3/3` | `0 (0)` | **PASS** |
| Drop First 10 SWA (`drop=10`) | 99.95 | 97.7 | `28/320` | `7.947` | `3/3` | `106 (89)` | **FAIL (KL + Loop)** |

## Bonus Ablation 2 — `RWHT128` Core Weight-Rotation Quantization Error (`blk.6..17`)

- **Evaluated `8` Looped-Core `Q8_0` matrices (`Inkling-2-Mini-IQ4_NL.gguf`):** Mean block-32 MSE reduction **`9.62%`** (4-bit) / **`9.48%`** (5-bit).

| Tensor | Kurtosis Raw -> `RWHT128` | 4-bit MSE Reduction | 5-bit MSE Reduction |
|---|---:|---:|---:|
| `blk.6.attn_q.weight` | `3.33` -> **`2.98`** | **+8.64%** | **+7.95%** |
| `blk.6.attn_output.weight` | `3.45` -> **`3.14`** | **+4.75%** | **+4.94%** |
| `blk.11.attn_q.weight` | `3.44` -> **`3.00`** | **+9.3%** | **+9.39%** |
| `blk.11.attn_output.weight` | `5.24` -> **`3.36`** | **+5.49%** | **+5.61%** |
| `blk.17.attn_q.weight` | `3.55` -> **`3.01`** | **+8.41%** | **+8.05%** |
| `blk.17.attn_output.weight` | `4.09` -> **`3.50`** | **+8.52%** | **+8.5%** |
| `blk.17.attn_k.weight` | `4.33` -> **`3.00`** | **+15.48%** | **+15.16%** |
| `blk.17.attn_v.weight` | `4.63` -> **`3.01`** | **+16.37%** | **+16.25%** |

## Matched-Weight WHT-128 ON vs. OFF A/B (`IQ4_NL-requant`, Token-ID Metrics `BEN-01`/`BEN-03`)

*Identical model (`Inkling-2-Mini-IQ4_NL-requant.gguf`), identical reference (`ref_hive_iq4nl_requant_fp16kv.json`), and token-ID top-K KL surrogate (`v2_token_id_topk_surrogate`).*

| Arm | Greedy Match | `step0_mean_kl` | `step0_max_kl` | `T2` Decode (`tok/s`) | Prose `near_dup8` (`exact`) |
|---|---:|---:|---:|---:|---:|
| Unrotated `q4_0` KV (WHT OFF) | `195/320` | `0.5122` | `2.3106` | 65.68 | `0 (0)` |
| Rademacher `WHT-128 q4_0` (`fidelity-hive`) | **`203/320`** | **`0.3886`** | **`1.0796`** | 64.92 | `0 (0)` |

## Populated-Context DSpark Probe (`companion` Preset, `135k` Window, `BEN-05`)

| Probe | Evaluated Tokens | Generated Tokens | Client TTFT | Prefill (`tok/s`) | Decode (`tok/s`) | Needle |
|---|---:|---:|---:|---:|---:|:---:|
| `short_61tok` | 61 | 256 | 0.54 s | 118.0 | **167.47** | `—` |
| `pop_8k` | 7,519 | 256 | 2.63 s | 2966.7 | **104.89** | `PASS` |
| `pop_32k` | 29,677 | 256 | 10.56 s | 2859.4 | **103.89** | `PASS` |
| `pop_64k` | 59,199 | 256 | 24.51 s | 2451.7 | **90.95** | `PASS` |
| `pop_96k` | 88,706 | 256 | 41.88 s | 2143.8 | **81.82** | `PASS` |

## Practical Payoff v2 — Matched-Prompt Streamed `15,962`-Token Character `.md` Workflow (`demo_vanilla_vs_kitted_character_v2_win.json`)

| Arm | Streamed Client TTFT | 192-Tok Reply (`decode`) | Client Total Time | Client TTFT Speedup vs. Vanilla ROCm | In-Character Recall |
|---|---:|---:|---:|---:|:---:|
| Vanilla Vulkan (no cartridge) | `10.04 s` | `2.97 s` (`64.4` tok/s) | `13.01 s` | **`1.0x`** | `PASS` |
| Vanilla ROCm (no cartridge) | `10.35 s` | `2.62 s` (`73.0` tok/s) | `12.97 s` | **`1.0x`** | `PASS` |
| Kitted-Out Cold (`companion` preset) | `5.83 s` | `2.13 s` (`89.8` tok/s) | `7.95 s` | **`1.8x`** | `PASS` |
| Kitted-Out NVMe `.bin` Cartridge | `1.34 s` | `2.13 s` (`89.5` tok/s) | `3.47 s` | **`7.7x`** | `PASS` |
| Kitted-Out Warm RAM Cartridge | `0.62 s` | `1.88 s` (`101.8` tok/s) | `2.50 s` | **`16.6x`** | `PASS` |

## Historical v1 Payoff Demo (`demo_vanilla_vs_kitted_character_win.json`, Q1/Q2 Unmatched Prompts)

| Arm | Wait to 1st Word (`TTFT`) | 192-Tok Reply | Total Wall Time | Wait Speedup vs. Vanilla ROCm | In-Character Recall |
|---|---:|---:|---:|---:|:---:|
| Vanilla Vulkan (no cartridge) | `10.45 s` | `3.22 s` (`59.3` tok/s) | `13.67 s` | **`1.0x`** | `PASS` |
| Vanilla ROCm (no cartridge) | `10.67 s` | `2.72 s` (`70.2` tok/s) | `13.39 s` | **`1.0x`** | `PASS` |
| Kitted-Out Cold (`companion` preset) | `6.18 s` | `1.91 s` (`100.0` tok/s) | `8.09 s` | **`1.7x`** | `PASS` |
| Kitted-Out NVMe `.bin` Cartridge | `1.25 s` | `2.23 s` (`85.8` tok/s) | `3.47 s` | **`8.6x`** | `PASS` |
| Kitted-Out Warm RAM Cartridge | `0.53 s` | `2.25 s` (`85.0` tok/s) | `2.78 s` | **`19.9x`** | `PASS` |

## External Published Reference Context (Different Hardware & Configs)

| Reference | Hardware / OS | Model / Backend | Published Numbers |
|---|---|---|---|
| **Eris (`Eriskii/erisinky`)** | Apple M5 Pro (48 GB unified, macOS) | `Inkling-2-Mini-Q4_K_M.gguf` (`erisinky` Metal 4) | Stock dense: `63 tok/s` decode, `2,200 tok/s` prefill; `--fast` Turbo: `88–136 tok/s` |
| **President Goku (`construct-llama-hive`)** | RTX 3090 Ti (24 GB, Windows 11) | `Inkling-2-Mini-IQ4_NL.gguf` (`llama.cpp` CUDA) | Stock `llama.cpp`: `56.5 tok/s` (`B=1` 4k); Dec 1 fused: `92.58 tok/s` (`B=1`), `313.7 tok/s` (`B=8`) |
| **President Goku Dec 6 (`inkling-llama-hive`)** | RTX 3090 Ti (24 GB, Windows 11) | `LoopQ6K-DownQ51-Core-RWHT128` + `DFlash2-Mix` | **`169.0 tok/s`** code / `117.1` prose (`p24-fuse`), `0.00394` BF16 KL, `MFlashKV v2` `29.1 MiB` index |
| **Jake / `dave-9000ish` (`erisinky#12`)** | RX 6750 XT (`gfx1031`, 12 GB, Linux ROCm 7.13) | `FF1024-Healed-Q2_K` (`erisinky` vs `llama.cpp`) | `erisinky` ROCm: `78.4–89.6 tok/s` decode / `259.2 tok/s` prefill vs `llama.cpp` ROCm: `56.3 tok/s` decode |
| **Orual (`orual/inkspren`)** | RX 9070 XT (`gfx1201`, 16 GB, Linux ROCm) | `UD-IQ3_XXS` (`10.9 GiB`) + `DFlash2` (`KV8` / `ColdCache`) | `145.6 tok/s` Criterion greedy / `138.6` CLI mean, `3,574–3,904` prefill, `90–149 tok/s` spilled `45K–267K` |
| **Makdok (`Makdok/llama.cpp-inkling2-amd`)** | RX 7900 XTX (`gfx1100`, 24 GB, Linux ROCm) | `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` (`llama.cpp` HIP) | `~3,000 tok/s` prefill, `~110 tok/s` decode, up to `262,144` ctx (without Windows desktop reservation) |
