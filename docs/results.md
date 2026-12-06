# Measured Benchmark Results (`RX 7900 XTX`, `gfx1100`)

Auto-generated from `results/rung*.json` by `python bench/render_results.py`.

## Tier 2 — Throughput & Batch Scaling (`tok/s`)

| Run ID | Backend | KV | `pp512` | `pp2048` | `pp4096` | `tg128 @ d=0` | `tg128 @ 4k` | `tg128 @ 16k` | `tg128 @ 32k` | `tg128 @ 64k` | `tg128 @ 128k` | `B=1 / B=4 / B=8` | Effective Decode |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rung0_5a-rocm-q4km-q4kv` | `rocm` | `q4_0` | 2386.66 | 1496.33 | 2146.81 | 69.32 | 74.54 | 73.30 | 70.21 | 64.70 | — | `76.33 / 222.10 / 345.31` | 51.89 (server) |
| `rung0_5b-rocm-q4km-q4kv-dspark` | `rocm` | `q4_0` | — | — | — | — | — | — | — | — | — | — | 75.55 (server) |
| `rung0-rocm-q4km-f16kv` | `rocm` | `f16` | 2408.48 | 1471.03 | 2165.12 | 82.19 | 76.41 | 67.73 | — | — | — | `72.44 / 151.39 / 200.97` | 80.01 (prose) |
| `rung0-vulkan-q4km-f16kv` | `vulkan` | `f16` | 58.86 | 57.49 | — | 71.02 | 40.76 | — | — | — | — | `30.39 / 64.66 / 76.88` | 67.53 (prose) |
| `rung1a-erisinky-hip-slow` | `erisinky-hip-slow` | `f16` | 17.10 (p23) | — | — | — | — | — | — | — | — | — | 25.67 (engine) |
| `rung1c-erisinky-hip-fast` | `erisinky-hip-fast` | `f16` | 17.20 (p23) | — | — | — | — | — | — | — | — | — | 23.42 (engine) |
| `rung1d-erisinky-hip-slow-vram18` | `erisinky-hip-slow` | `f16` | 15.20 (p23) | — | — | — | — | — | — | — | — | — | 26.20 (engine) |
| `rung2a_makdok_hip_f16kv_win` | `rocm` | `f16` | 4216.37 | 2243.83 | 3916.27 | 111.18 | 100.23 | 97.83 | — | — | — | `107.70 / 272.89 / 375.76` | 106.96 (server) |
| `rung2b_makdok_hip_q8k_q4v_win` | `rocm` | `q8_0/q4_0` | 4223.85 | 2283.86 | 3822.06 | 107.44 | 98.99 | 99.07 | 94.74 | 87.50 | 2.03 | `105.40 / 271.58 / 371.30` | 105.63 (server) |
| `rung2c_makdok_hip_dspark_win` | `rocm` | `q8_0/q4_0` | — | — | — | — | — | — | — | — | — | — | 173.97 (server) |
| `rung3a_hive_hip_0001_0003_f16kv_win` | `rocm` | `f16` | 2072.21 | 1450.02 | 1924.64 | 65.50 | 62.34 | 60.47 | — | — | — | `65.01 / 206.85 / 307.89` | 64.44 (server) |
| `rung3b_hive_hip_wht128_q4kv_gqa3_win` | `rocm` | `q4_0` | 2075.86 | 1458.41 | 1930.65 | 64.17 | 60.17 | 59.52 | — | — | — | `63.45 / 202.56 / 303.40` | 62.08 (server) |
| `rung4a_hive_hip_requant_131k_win` | `rocm` | `q4_0` | 2070.13 | 1386.59 | 1921.13 | 65.36 | 62.43 | 61.48 | 59.49 | 56.10 | 51.01 | `65.29 / 207.43 / 308.10` | 65.07 (server) |

## Tier 1 & Tier 3 — Parity, Needle Recall, Cold TTFT, Anti-Looping & Resource Envelope

| Run ID | Greedy Match | Mean KL | Needle Recall (Cold TTFT) | Prose `near_dup8` (`exact`) | Peak Ded. VRAM (`Delta`) | Min Free VRAM | Peak Shared Spill (`Delta`) | Peak RSS |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `rung0_5a-rocm-q4km-q4kv` | `156/320` | `1.275e+01` | `8k`: 5/5 (4.11s)<br>`16k`: 5/5 (8.47s)<br>`32k`: 5/5 (20.90s) | `0 (0)` | 23673 MiB (+18963) | 887 MiB | 1107 MiB (+511) | 19803 MiB |
| `rung0_5b-rocm-q4km-q4kv-dspark` | `119/320` | `1.594e+01` | `8k`: 3/3 (4.61s) | `10 (0)` | 23662 MiB (+18604) | 898 MiB | 1614 MiB (+1011) | 19416 MiB |
| `rung0-rocm-q4km-f16kv` | `320/320` | `0.000e+00` | `8k`: 0/5 (4.24s)<br>`16k`: 2/5 (8.94s) | `0 (0)` | 23250 MiB (+18441) | 1310 MiB | 1603 MiB (+984) | 22731 MiB |
| `rung0-vulkan-q4km-f16kv` | `262/320` | `4.448e+00` | `4k`: 0/3 (2.56s) | `0 (0)` | 22404 MiB (+17808) | 2156 MiB | 1727 MiB (+1109) | 19170 MiB |
| `rung1a-erisinky-hip-slow` | `39/39 (haiku)` | `—` | `8k`: 1/1 (140.98s) | `0 (0)` | 22296 MiB (+17278) | 2264 MiB | 2226 MiB (+1624) | 17520 MiB |
| `rung1c-erisinky-hip-fast` | `39/39 (haiku + spec OK)` | `—` | `8k`: 1/1 | `0 (0)` | 22225 MiB (+17173) | 2335 MiB | 2247 MiB (+1645) | 18168 MiB |
| `rung1d-erisinky-hip-slow-vram18` | `39/39 (haiku)` | `—` | `8k`: 1/1 (299.22s) | `0 (0)` | 22334 MiB (+17299) | 2226 MiB | 2205 MiB (+1599) | 17496 MiB |
| `rung2a_makdok_hip_f16kv_win` | `57/320` | `9.213e-01` | `8k`: 5/5 (2.33s)<br>`16k`: 5/5 (4.57s) | `0 (0)` | 21653 MiB (+17802) | 2907 MiB | 725 MiB (+126) | 15264 MiB |
| `rung2b_makdok_hip_q8k_q4v_win` | `183/320` | `3.349e-01` | `8k`: 5/5 (2.40s)<br>`16k`: 5/5 (4.77s)<br>`32k`: 5/5 (9.84s) | `0 (0)` | 22160 MiB (+18344) | 2400 MiB | 2309 MiB (+1797) | 15370 MiB |
| `rung2c_makdok_hip_dspark_win` | `190/320` | `3.347e-01` | `8k`: 3/3 (2.47s)<br>`16k`: 3/3 (4.94s)<br>`32k`: 3/3 (10.04s) | `0 (0)` | 21871 MiB (+18084) | 2689 MiB | 752 MiB (+241) | 15200 MiB |
| `rung3a_hive_hip_0001_0003_f16kv_win` | `144/320` | `1.356e+00` | `8k`: 5/5 (4.63s)<br>`16k`: 5/5 (9.12s) | `86 (85)` | 22605 MiB (+18799) | 1955 MiB | 655 MiB (+143) | 22681 MiB |
| `rung3b_hive_hip_wht128_q4kv_gqa3_win` | `193/320` | `2.338e-01` | `8k`: 5/5 (4.57s)<br>`16k`: 5/5 (9.11s) | `0 (0)` | 22108 MiB (+18303) | 2452 MiB | 655 MiB (+143) | 20861 MiB |
| `rung4a_hive_hip_requant_131k_win` | `229/320` | `2.246e-01` | `8k`: 3/3 (4.51s)<br>`32k`: 3/3 (18.96s)<br>`64k`: 3/3 (42.79s) | `0 (0)` | 21059 MiB (+17180) | 3501 MiB | 758 MiB (+246) | 19567 MiB |

## Cartridge & Slot-Cache Benchmarks (Warm-State Reuse)

| Run ID | Case | Cold TTFT (`tok/s`) | Save (`ms`, `KiB/tok`) | RAM Restore (`ms`, `Speedup`) | Disk Restore Total (`ms`, `Speedup`) | Greedy Exact Match | Needle (`Cold/RAM/Disk`) |
|---|---|---:|---:|---:|---:|---:|---|
| `rung2d_makdok_slot_cartridge_win` | `8k` (7289 tok) | 2667.4 ms (2732.6) | 373.4 ms (80.81 KiB/t) | 115.4 ms (23.1x) | 468.1 ms (5.7x) | `NO` | `PASS/PASS/PASS` |
| `rung2d_makdok_slot_cartridge_win` | `32k` (28691 tok) | 10057.5 ms (2852.7) | 556.8 ms (30.46 KiB/t) | 118.2 ms (85.1x) | 669.3 ms (15.0x) | `NO` | `PASS/PASS/PASS` |

## `WHT-KV4` Codec, HIP Page Scan, `kv_arena` Swaps & 3.12M Pool (`rung4b_hive_cartridges_hip_win`)

- **Global `WHT-KV4` footprint:** `8.25 KiB/tok` | **Tiered-SWA:** `26.25 MiB` (vs `160 MiB` FP16)
- **HIP 2-bit Page Scan (`gfx1100`, `cuda=True`):** `256k = 1.429 ms`, `1M = 5.567 ms` (needle rank `1` at `10/50/90%`)

| Variant | Bytes/vec | Attn Cosine | Output Logit KL | Top-1 Match |
|---|---:|---:|---:|---:|
| `q4_0` | 72 | 0.99784 | 0.01604 | `True` |
| `wht_kv4` | 66 | 0.99856 | 0.00658 | `True` |
| `wht_kv4_dc` | 66 | 0.99864 | 0.00565 | `True` |
| `wht_tiered_swa` | 66 | 0.99856 | 0.00509 | `True` |
| `wht_combined` | 66 | 0.99864 | 0.00513 | `True` |

| Arena Swap Case | Tokens | Cold Prefill | DRAM Save | DRAM Load (`Speedup`) | NVMe Load | Exact Match | Needle |
|---|---:|---:|---:|---:|---:|---:|---:|
| `32k` | 40501 | 29296.1 ms | 190.12 ms | 62.27 ms (470.4x) | 370.33 ms | `True` | `True` |
| `100k` | 126501 | 129467.9 ms | 423.71 ms | 162.00 ms (799.2x) | 1020.11 ms | `True` | `True` |

- **3.12M Two-Tier Warm Pool (`3,121,472` unique tokens):** Tier-1 DRAM `6655.17 MiB` (12907 pages), Tier-2 NVMe `18493.41 MiB` (35866 pages), Dedup hits `240`, `240k DRAM swap = 1.88 ms`, `100k NVMe swap = 155.4 ms`, `240k NVMe swap = 347.73 ms`, Reconstruction `100.0%`.

## External Published Reference Context (Different Hardware & Configs)

| Reference | Hardware / OS | Model / Backend | Published Numbers |
|---|---|---|---|
| **Eris (`Eriskii/erisinky`)** | Apple M5 Pro (48 GB unified, macOS) | `Inkling-2-Mini-Q4_K_M.gguf` (`erisinky` Metal 4) | Stock dense: `63 tok/s` decode, `2,200 tok/s` prefill; `--fast` Turbo: `88–136 tok/s` |
| **President Goku (`construct-llama-hive`)** | RTX 3090 Ti (24 GB, Windows 11) | `Inkling-2-Mini-IQ4_NL.gguf` (`llama.cpp` CUDA) | Stock `llama.cpp`: `56.5 tok/s` (`B=1` 4k); Patched `0001–0003`: `92.58 tok/s` (`B=1`), `313.7 tok/s` (`B=8`) |
| **Jake / `dave-9000ish` (`erisinky#12`)** | RX 6750 XT (`gfx1031`, 12 GB, Linux ROCm 7.13) | `FF1024-Healed-Q2_K` (`erisinky` vs `llama.cpp`) | `erisinky` ROCm: `78.4–89.6 tok/s` decode / `259.2 tok/s` prefill vs `llama.cpp` ROCm: `56.3 tok/s` decode |
