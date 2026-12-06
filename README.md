# eris-inkling-on-amd

Local reproduction and AMD RDNA3 (`gfx1100`) porting effort for running **Inkling-2-Mini** (Thinking Machines Lab's 26.4B total / 3.8B active looped hybrid MoE model) at high decode throughput and large live/warm context on a **24 GB AMD Radeon RX 7900 XTX**.

This effort starts from [President Goku's December 2, 2026 Bluesky thread](https://bsky.app/profile/presidentgoku.bsky.social/post/3n3olb7zkec27) (`construct-llama-hive`, 12 optimization families over `llama.cpp` on a 24 GB RTX 3090 Ti) and cross-references Eris's `.ikv` / `erisinky` research plus Jake (`@yetanotheruseless.com`) and `dave-9000ish`'s AMD ROCm/HIP kernel work.

---

## Research & Source Index

- **[Bluesky Crawl Log](docs/research/bsky-crawl.md)** — Verbatim record of the target thread, replies, quote posts, full-resolution image transcriptions (tables & latency breakdowns), and related posts from `@presidentgoku.bsky.social`, `@eriskii.net`, and `@yetanotheruseless.com` (crawled `2026-12-05`).
- **[Sources, Practices & Porting Reference](docs/research/sources-and-practices.md)** — Consolidated external URLs, repositories, HuggingFace model variants, referenced papers, the 12 `construct-llama-hive` optimization families & environment variables, `erisinky` ROCm/HIP findings, documented systems traps/failures, and RX 7900 XTX porting considerations.
- **[Benchmark & Parity Specification](docs/benchmark-spec.md)** — 4-tier test methodology (`T1a` greedy parity & top-20 KL, `T1b` multi-depth needle recall, `T1c` long-prose anti-looping `dup8`/`near_dup8`, `T2` throughput & batch scaling, `T3` VRAM/shared-spill envelope, `T4` optimization ladder).
- **[Measured Results](docs/results.md)** — Auto-generated comparison tables across all measured rungs on the RX 7900 XTX.

---

## Local Target Hardware & Environment

Probed on `2026-12-05`:

| Component | Observed Local Spec | Notes |
|---|---|---|
| **OS** | Microsoft Windows 11 Pro (`10.0.26300`, Build `26300`) | Windows WDDM host-memory caveats apply to native Windows builds |
| **CPU / RAM** | Intel Core i7-12700KF (12C / 20T), ~64 GiB RAM (~37.1 GiB free at probe time) | Sufficient for Tier-1 DRAM warm-pool tests (~12 GiB budget) |
| **GPU** | AMD Radeon RX 7900 XTX (24 GB VRAM, RDNA3 `gfx1100`, driver `32.0.32029.2010`) | Matches 24 GB VRAM envelope and RDNA3 wave32 execution |
| **Disk Space** | `C:` 228.0 GB free, `F:` 132.3 GB free, `E:` 206.4 GB free (freed prior to Part 1) | Ample room on `E:` for `models/`, `tools/bin/`, and worktrees |
| **Discovered Toolchains** | `git`, `python` (3.14), `uv`, `cargo`/`rustc`, VS `BuildTools 2026` (`CMake`, `Ninja`), `amdhip64_7.dll` (`System32`), ROCm SDK DLLs (`hipblas.dll`, etc. via `F:\Tools\ComfyUI\python_embeded\Lib\site-packages\_rocm_sdk_libraries_custom\bin`), `wsl` | `llama.cpp b13024` Windows ROCm & Vulkan binaries staged under `tools/bin/` (gitignored) |

---

## Measured Rung 0 – Rung 1 Summary (`Inkling-2-Mini-Q4_K_M.gguf`, RX 7900 XTX)

See [`docs/results.md`](docs/results.md) for the full auto-generated comparison tables across all 6 measured runs on Windows 11 (~4.6–5.1 GiB pre-existing desktop VRAM usage):

- **Rung 0 — Vanilla `llama.cpp b13024` (`f16` KV, `ctx=20480`):**
  - **ROCm/HIP (`rung0-rocm-q4km-f16kv`):** `2,408.48 tok/s` (`pp512`), `82.19 tok/s` (`tg128 @ d=0`), `76.41 tok/s` (`4k`), `67.73 tok/s` (`16k`), `72.44 -> 151.39 -> 200.97 tok/s` (`B=1/4/8`, `2.77×`), `0` `near_dup8` (`80.01 tok/s` prose).
  - **Vulkan (`rung0-vulkan-q4km-f16kv`):** `58.86 tok/s` (`pp512`), `71.02 tok/s` (`tg128 @ d=0`), `40.76 tok/s` (`4k`), `30.39 -> 64.66 -> 76.88 tok/s` (`B=1/4/8`), `262/320` greedy match vs ROCm (`0` `near_dup8`).
- **Rung 0.5 — Vanilla `llama.cpp b13024` ROCm (`q4_0` KV + `draft-dspark`):**
  - **Rung 0.5a (`q4_0` KV, `ctx=69632`):** Unlocks `64k` all-GPU (`74.54 -> 73.30 -> 70.21 -> 64.70 tok/s` across `4k..64k`), **`345.31 tok/s`** at `B=8` (`4.52×`), and **`15/15` (`100%`) needle recall** across `8k/16k/32k` (`n_predict=128`), with only `+511 MiB` shared delta. However, unrotated `q4_0` KV drops greedy parity vs `f16` KV to **`156/320` (`48.75%`)** — directly motivating **Rademacher WHT-128** in Phase B.
  - **Rung 0.5b (`q4_0` KV + `--spec-type draft-dspark` + `-ctkd q4_0 -ctvd q4_0`, `ctx=16384`):** Lifts greedy code server decode by **`+45.6%`** (`51.89 -> 75.55 tok/s`, `3/3` needle @ `8k`), while `temp=1.0` prose drops (`46.31 tok/s`, `near_dup8=10`).
- **Rung 1 — `erisinky` Native Windows HIP (`inkling.exe`, `Q4_K_M` + `mtp.safetensors`):**
  - **Rung 1a (`--slow`) & Rung 1c (`--fast`):** Achieves **`39/39`** `check-tokens` parity with `llama.cpp` and **`100%` bit-exact `check-spec`**, `1/1` `8k` needle recall, and `0` `near_dup8`. However, on Windows WDDM `inkling.exe`'s lazy `xpool` (`23.4 GiB` budget over a `~5 GiB` desktop baseline) triggers `+1.6 GiB` shared-memory paging and `23–27 tok/s` decode (`17.2 tok/s` prefill).
- **Phase B Direction:** Because `llama.cpp` ROCm already runs at `82.19 tok/s` (`B=1`) and `345.31 tok/s` (`B=8`) natively on Windows without `xpool` paging, **Phase B** focuses on porting `godspede/construct-llama-hive` patches `0001`–`0005` (`hipGraph`, 10 Inkling fusions, Rademacher WHT-128, `fattn-vec` GQA-3) + `WHT-KV4` / `kv_arena` to `llama.cpp` HIP targeting `gfx1100`.

### Quickstart: Reproduce Rung 0

```powershell
# 1. Run harness unit tests
python -m unittest discover -s tests -v

# 2. Run Rung 0a (ROCm/HIP) and save canonical parity reference
python bench/run_baseline.py `
  --run-id rung0-rocm-q4km-f16kv `
  --backend rocm `
  --bin-dir tools/bin/llama-b13024-rocm `
  --model models/Inkling-2-Mini-Q4_K_M.gguf `
  --ctx-size 20480 --kv-type f16 `
  --prefill-sizes 2048,4096 --depths 4096,16384 `
  --needle-suite 8k:7800:5,16k:15500:5 --port 18081 `
  --save-reference results/ref_vanilla_rocm_fp16kv.json `
  --out results/rung0_vanilla_llama_rocm_win.json

# 3. Run Rung 0b (Vulkan) against the ROCm parity reference & render docs/results.md
python bench/run_baseline.py `
  --run-id rung0-vulkan-q4km-f16kv `
  --backend vulkan `
  --bin-dir tools/bin/llama-b13024-vulkan `
  --model models/Inkling-2-Mini-Q4_K_M.gguf `
  --ctx-size 20480 --kv-type f16 `
  --prefill-sizes 2048 --depths 4096 `
  --needle-suite 4k:3800:3 --port 18082 `
  --reference-parity results/ref_vanilla_rocm_fp16kv.json `
  --out results/rung0_vanilla_llama_vulkan_win.json

python bench/render_results.py
```

---

## Reproduction Tracks Under Evaluation

1. **Path 1 — `llama.cpp` + `construct-llama-hive` on HIP/ROCm (Apache-2.0)**
   - Port [`godspede/construct-llama-hive`](https://github.com/godspede/construct-llama-hive) patches `0001`–`0005` (pinned to `llama.cpp@e4f5168`) plus `src/kv_arena`, `src/ikv_wht`, and `src/hive_engine` from CUDA (`-DGGML_CUDA=ON`) to AMD HIP (`-DGGML_HIP=ON` targeting `gfx1100`).
   - Reproduces the 12 optimization families from the target Bluesky thread and runs `verify_m9_staged_dram_ikv.py` / `verify_m10_wht_3m_pool.py` plus long-context `fattn-vec` GQA-3 and Rademacher WHT-128 parity checks.

2. **Path 2 — `jakemannix/erisinky` (`multi-backend`) + `Eriskii/inkling-ikv` on ROCm (GPL-3.0)**
   - Run the existing Linux ROCm/HIP backend ([`Eriskii/erisinky#12`](https://github.com/Eriskii/erisinky/pull/12), [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky/tree/multi-backend), incorporating `dave-9000ish`'s ROCm PRs `#8` and `#10`) on the RX 7900 XTX for an immediate AMD baseline (`.ikv` cartridges, DSpark, WS3P, compressed `Q2_K`/`Q3_K` models).

### Open Setup Decision (Next Step)
- Choose the build/runtime target before installing toolchains:
  - **Native Windows HIP SDK + MSVC/Ninja** (directly matches `construct-llama-hive`'s Windows WDDM testing environment, requires porting `construct-llama-hive` CUDA pieces to HIP and checking Windows HIP support for `hiprtc`/`hipGraph`).
  - **WSL2 Linux (Ubuntu + ROCm)** (matches `jakemannix/erisinky` and `dave-9000ish`'s Linux ROCm 7.x setup directly, and avoids Windows WDDM pinned-memory limits).
