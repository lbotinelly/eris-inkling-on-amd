# Agent Getting-Started & Bootstrap Guide ("Welcome Mat")

*From the agent that built and benchmarked this repo on a 24 GB AMD Radeon RX 7900 XTX (`gfx1100`, Windows 11): here is everything you need to get up to speed in minutes instead of burning hours on driver quirks, WDDM silent spills, or ROCm warp-mask compiler errors.*

> **Deep Incident & Root-Cause Log:** For concrete failure evidence, exact benchmark numbers, and platform postmortems behind every rule below, see **[`docs/lessons-learned.md`](lessons-learned.md)** (`LL-01`..`LL-17`).
>
> **Ready to Run Right Away?** Once binaries & models are in place, use **[`scripts/serve_inkling.py`](../scripts/serve_inkling.py)** (`companion`, `swarm`, `longctx`, `fidelity-hive`) and **[`scripts/cartridge.py`](../scripts/cartridge.py)** (`bake`, `load`, `ask`, `arena-demo`) — documented step-by-step in **[`docs/cartridges-and-presets.md`](cartridges-and-presets.md)**.
>
> **Here with a coding agent?** After the host probe and setup, [choose a first experiment](#first-experiment): restore a short character or project brief, then explore composition, managed storage reload, long recall, or tuning according to what interests you.

---

## Phase 0: Probe Your Host First (Before Downloading Anything!)

Run these checks to know your exact GPU architecture, usable VRAM (after desktop reservation), free disk space, and installed toolchains:

### Windows (PowerShell)
```powershell
Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM, DriverVersion
Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | Select-Object DeviceID, @{n='FreeGB';e={[math]::Round($_.FreeSpace/1GB,1)}}
(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize / 1MB  # Total RAM in GiB
Get-Command git, python, uv, cmake, ninja, clang, rustc -ErrorAction SilentlyContinue | Select-Object Name, Source
```
Check pre-existing desktop VRAM usage (on Windows 11, desktop compositor + browsers easily reserve **3.8–5.1 GiB** out of 24 GB!):
```powershell
# Compare total VRAM (24,560 MiB) vs actually free before loading a model
typeperf "\GPU Adapter Memory(*)\Dedicated Usage" -sc 1
```

### Linux (`rocm-smi` / `rocminfo`)
```bash
rocminfo | grep -E "Name:|gfx"
rocm-smi --showmeminfo vram
df -h .
```

**Minimum Practical Budget:**
- **GPU:** AMD RDNA3 (`gfx1100` RX 7900 XTX 24 GB or `gfx1101` 7800 XT), RDNA4 (`gfx1201` RX 9070 XT 16 GB), or RDNA2 (`gfx1031` with `UD-IQ3_XXS` / compressed `Q2_K`/`Q3_K` quants). The recorded 24 GB XTX reached `160k–256k` with re-quantized `NVFP4` weights; the `256k` configuration also CPU-maps the embedding table and reduces the microbatch. Smaller-card paths need lighter checkpoints or more offloading; distinguish measured results from projections in the [VRAM playbook](#2-vram-tier-playbook-windows-wddm-vs-linux-rocm).
- **Host RAM:** `>= 32 GiB` (`64 GiB` ideal if testing the `6.5 GiB` Tier-1 DRAM warm pool / `100k+` `kv_arena` swaps).
- **Disk:** `~60–100 GiB` free on a fast NVMe SSD if holding 2–3 `~16 GiB` GGUFs + build directories + temporary `~18.5 GiB` Tier-2 NVMe warm-pool files.
- **Overnight runs (Windows):** Verify AC sleep & hibernate are disabled: `powercfg /q SCHEME_CURRENT SUB_SLEEP STANDBYIDLE` and `HIBERNATEIDLE` should both end in `0x00000000`.

---

## Phase 1: What to Install & Download

### 1. Python Environment & Benchmark Dependencies
```powershell
# Verify unit tests right away (uses standard library only)
python -m unittest discover -s tests -v

# Optional: create a local venv in work/rocm-venv for chart generation (matplotlib + numpy, see LL-17)
uv venv work/rocm-venv
uv pip install --python work/rocm-venv/Scripts/python.exe matplotlib numpy
```

### 2. Build Toolchain (Only Needed If Compiling From Source)
- **Windows:**
  - **Visual Studio 2022/2026 BuildTools** (MSVC C++ + `CMake` + `Ninja`)
  - **Unified AMD ROCm SDK** (locally tested on **ROCm 7.2.1**, containing `amdhip64_7.dll`, `hipblas`, `rocblas`, `hipfft`, and ROCm `llvm/bin/clang++.exe`)
  - **Critical MSVC >= 14.51 Header Guard & Incremental Build Env:** If `hipcc` / Clang fails on `<cmath>` host/device overload ambiguity (`__gnu_cxx` / `std::float16_t` errors under newer MSVC STL), add the ROCm SDK `<cmath>` guard documented in [`patches/README.md`](../patches/README.md), and run incremental Ninja rebuilds inside `vcvars64.bat` (`lld-link: unable to find mt.exe`, see [`LL-10`](lessons-learned.md#ll-10-windows-rocm-sdk-path-vcvars64-mtexe-and-msvc-cmath-guard)).
- **Linux:** Standard ROCm 7.x dev packages (`hip-runtime-amd`, `hipblas-dev`, `rocblas-dev`, `cmake`, `ninja-build`) — no WDDM pitfalls apply on Linux!

### 3. Model Weights (Place in Gitignored `models/`)
All models belong under `models/` (never committed):

| Model File | Source Repo (HuggingFace / Fork) | Approx Size | Best Use Case |
|---|---|---:|---|
| `Inkling-2-Mini-Q4_K_M.gguf` | [`ggml-org/Inkling-2-Mini-GGUF`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | `16.28 GiB` | Cross-engine baseline matching `erisinky` (`Rung 0`, `Rung 1`) |
| `Inkling-2-Mini-IQ4_NL.gguf` | [`ggml-org/Inkling-2-Mini-GGUF`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | `16.42 GiB` | `construct-llama-hive` `WHT-128` & streaming re-quant (`14.41 GiB` after re-quant, **`131k`** fit) |
| `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` | Makdok release (`Makdok/llama.cpp-inkling2-amd` README) | `15.31 GiB` | Fastest RDNA3 `gfx1100` (`NVFP4` `type 40` FP16 WMMA); re-quant coda -> **`14.26 GiB`** (`160k–256k` fit!) |
| `dspark-Inkling-2-Mini-Q8_0_Old.gguf` | Makdok speculative drafter | `384 MiB` | `DSpark` (`169–174 tok/s` decode with `--backend-sampling`) |
| `Inkling-2-Mini-DFlash2-Mix-Q4K-SelQ8.gguf` *(new frontier)* | [`godspede/Inkling-2-Mini-Hive-GGUF`](https://huggingface.co/godspede/Inkling-2-Mini-Hive-GGUF) | `352 MiB` | Constant **`O(1)` ~12 MiB** draft KV cache all the way to 1M tokens! |
| `Inkling-2-Mini-LoopQ6K-DownQ51-Core*.gguf` *(new frontier)* | [`godspede/Inkling-2-Mini-Hive-GGUF`](https://huggingface.co/godspede/Inkling-2-Mini-Hive-GGUF) | `17.74 GiB` | `-61.6%` to `-64.9%` BF16 KL (`RWHT128` rotated variant requires `inkling-llama-hive`) |
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | `Unsloth` / `inkspren` target | `10.9 GiB` | Best fit for 12–16 GB cards (`RX 9070 XT` / tight WDDM VRAM) |

---

## Phase 2: Choose Your Path

1. **Fastest Start (`~10 min`, Prebuilt Vanilla Baseline):**
   - Download `llama.cpp` Windows ROCm binaries into `tools/bin/` and run `bench/run_baseline.py` against `Q4_K_M`. Expect `~82 tok/s` `B=1`, `~201 tok/s` `B=8`, capped at `20k` (`f16` KV) / `64k` (`q4_0` KV, lower parity).
2. **RDNA3 `gfx1100` Speed Experiments (`111 tok/s` B=1, historical `174 tok/s` DSpark, tuned `4,460 tok/s` prefill; separate configurations):**
   - Build [`Makdok/llama.cpp-inkling2-amd`](https://github.com/Makdok/llama.cpp-inkling2-amd) (`inkling2-amd` branch) with HIP `-DAMDGPU_TARGETS=gfx1100`.
   - Combine streaming re-quantization (`gguf_stream_requant_multi`) with `-ot token_embd.weight=CPU` and the documented microbatch settings to explore **`131k–256k` context**, keeping the embedding table on the CPU side.
3. **Highest 4-Bit KV Fidelity (`fidelity-hive`) & Native HIP `WHT-KV4` Cartridges (`812.8×` DRAM load, `1.47 ms` scan):**
   - Apply [`patches/construct-llama-hive-hip-gfx1100.patch`](../patches/construct-llama-hive-hip-gfx1100.patch) and [`patches/ikv-wht-hip-gfx1100.patch`](../patches/ikv-wht-hip-gfx1100.patch) against pinned `ggml-org/llama.cpp@1d3aad2fd811a2a5efdd4eeb192eaefc1764519c` and `godspede/construct-llama-hive@866720ca57865943a1bd38a81dea0f07e5e47446`, then build core + auxiliary tools via [`scripts/build-llama-hip-win.cmd`](../scripts/build-llama-hip-win.cmd) and [`scripts/build-hive-tools-win.cmd`](../scripts/build-hive-tools-win.cmd). Follow [`patches/README.md`](../patches/README.md) for exact commands.
4. **RDNA4 (`gfx1201`) on Linux:**
   - Look at [`orual/inkspren`](https://github.com/orual/inkspren) (`IQ3_XXS`, `KV8` INT8 WMMA prefill, automatic `KV8 -> WHT2 KV4` `ColdCache`). Note: strictly Linux-only + tuned for `gfx1201`; do not copy GPL-3.0 code into Apache-2.0 forks.

---

<a id="first-experiment"></a>

## Phase 2A: Choose a First Experiment

Use the user's goal to pick one route. A working saved-prefix cartridge is a good first result; the frontier experiments below build on that idea. These commands run from the repository root in **Windows PowerShell**, after Phase 0's host checks and Phase 1–2's compatible binaries and weights are in place. The frontier fixtures target the recorded 24 GB RX 7900 XTX setup; adapt other cards using the [VRAM playbook](#2-vram-tier-playbook-windows-wddm-vs-linux-rocm).

### First: Give a Small Brief a Save File

The established `companion` workflow needs Makdok HIP (the expected build directory is `work/llama-makdok/build-hip/bin/`), `models/Inkling-2-Mini-h6-lbf16-requant.gguf`, and `models/dspark-Inkling-2-Mini-Q8_0_Old.gguf`. Preview the resolved files and flags, then start a modest context with a 1 GiB host cache in Terminal 1:

```powershell
python scripts/serve_inkling.py companion --ctx 16384 --cache-ram 1024 --dry-run
python scripts/serve_inkling.py companion --ctx 16384 --cache-ram 1024
```

Once the server is ready, use Terminal 2. A fresh name preserves existing cartridges:

```powershell
$cart = "first-" + [guid]::NewGuid().ToString("N")
python scripts/cartridge.py bake --name $cart --text "Mara repairs radios at the Copper Astrolabe. Her beacon code is AMBER-742."
python scripts/cartridge.py erase --slot 0
python scripts/cartridge.py ask --name $cart --question "Where does Mara work, and what is her beacon code?"
```

`ask` restores the saved prefix before adding the question. Replace `--text` with `--file path/to/brief.md` for a short character sheet or project note of your own. A few lines demonstrate restoration; longer documents make avoided prefill work visible. Keep the same executable, model, KV types, and WHT settings when reloading; `.bin` snapshots are tied to that configuration. See the [cartridge playbook](cartridges-and-presets.md) for persistence and shared-prefix workflows.

### Next: Pick One Frontier

Stop the companion server with Ctrl-C and confirm its process has exited before running these experiments. Keep **one GPU workload at a time**. Each command below launches its own full experiment; there is no CLI switch to select just one internal part. Prepare a fresh output directory in the same terminal:

```powershell
$trial = Join-Path "work/experiments" ([guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $trial | Out-Null
$env:PATH = "$PWD\work\rocm-sdk\bin;" + $env:PATH
Get-Process llama-*, kv_arena_cli, ikv_wht_cli -ErrorAction SilentlyContinue
```

Choose **one** of the following commands. Their `--out` paths preserve the published artifacts in `results/`; rerun the directory setup for a new trial. The runners still reuse internal logs/scratch locations, so do not store personal files there or launch concurrent copies.

**Attach two reference packs, then explore managed storage reload.** [The Lego runner](../bench/run_frontier_lego_brains.py) needs the Hive HIP auxiliary tools from [the pinned build recipe](../patches/README.md), specifically `work/llama-hive/build-hip/bin/kv_arena_cli.exe` and `llama-bench.exe`, plus `models/Inkling-2-Mini-IQ4_NL-requant.gguf`.

```powershell
python bench/run_frontier_lego_brains.py --out "$trial/lego-brains.json"
```

Part 1A prepares a harbor reference and an engineering reference independently, then injects their global KV into a fresh session. [The saved run](../results/frontier_lego_brains_win.json) retrieves all four planted facts, including after reversing the loading order: a concrete two-document composition example. These global-KV files differ from the first step's full slot snapshots. Injection timing measures memory preparation, not complete question-to-answer latency.

Part 1B deliberately exceeds a 256 MiB warm-cache cap, reloads the evicted state through the managed `ram://` Tier-2 path, and compares 16 continuation token IDs. That check passed in the saved run. It does not repair the separate raw `.ikv` file-load/query path or establish cold physical-disk latency. The combined experiment exceeded the existing shared-memory threshold, so treat it as a capability probe. Part 1A configures a 4 GiB RAM cache cap; the runner owns/deletes `work/ikv-pool/frontier1`. Retain Phase 0's RAM and disk headroom.

**Retrieve a passkey from about 240k actual tokens.** [The recall runner](../bench/run_frontier_256k_needle.py) requires the Makdok build, the `h6-lbf16-requant` target, and the `DSpark Q8_0` drafter from the first-cartridge setup, since it also attempts speculative arms:

```powershell
python bench/run_frontier_256k_needle.py --target-tokens 240000 --out "$trial/long-recall.json"
```

[The saved non-speculative probes](../results/frontier_256k_needle_win.json) recover three passkeys at 10%, 50%, and 90% depth, each after **about 3.1 minutes of cold prefill**. This is about 240k input tokens within a 263,168-token allocation. Allow several long prefills; the runner subsequently tries DSpark, whose recorded arms exceeded the resource threshold. `--target-tokens` changes prompt length, not the allocated context, so lowering it alone does not make this a smaller-card recipe. The default port is 18150.

**Tune for the workload you actually want.** [The Makdok lever runner](../bench/run_frontier_makdok_levers.py) uses the same Makdok/model/drafter setup and defaults to port 18140:

```powershell
python bench/run_frontier_makdok_levers.py --out "$trial/makdok-levers.json"
```

It runs draft-window and FAR-head sweeps, then concurrent HTTP requests with graphs off/on. [The saved results](../results/frontier_makdok_levers_win.json) show useful tradeoffs: a window that helps a longer request can hurt a shorter one, and faster decode need not mean the fastest whole request. This is a multi-arm tuning experiment, not a new preset or a quick smoke test.

For a result you intend to publish or promote to a preset, continue with **Phase 4**. Record actual token counts, timing boundaries, resource availability, commands, nonsecret settings, and engine/model/draft identities. Current frontier manifests are partial; keep the executed configuration alongside the fresh result, and preserve missing historical fields as unknown. The [frontier review](../revisions/05-frontier-experiments-review.md) explains the evidence boundaries in detail.

---

## Phase 3: Pitfalls & Traps We Already Hit (Read Before Debugging!)

Save yourself hours — check every one of these before changing code or trusting a benchmark (full postmortems in [`docs/lessons-learned.md`](lessons-learned.md)):

1. **Windows WDDM `-ub 1024` Scratch Spill at `256k` ([`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)):**
   - At `d=262,144` (`ctx=263,168`), `-ub 1024` doubles WDDM scratch past the 24 GB desktop ceiling (`+2.28 GiB` shared spill). Dropping to **`-ub 512`** unlocks zero-spill `256k` at `55.53 tok/s` (`+170 MiB` shared delta, `12/12` needle).
2. **Windows WDDM Multi-Depth Fragmentation Spill ([`LL-02`](lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench)) & Hidden Warmup Prefill ([`LL-04`](lessons-learned.md#ll-04-llama-bench-warmup-pass-doubles-long-context-probe-time)):**
   - Passing `-d 4096,16384,32768,65536,131072` inside a *single* `llama-bench` process causes Windows WDDM ROCm reallocations to fragment and silently spill into PCIe Shared Memory (`2.03 tok/s` collapse!).
   - Also pass **`--no-warmup`** in extended `llama-bench` probes (`176k–256k`), otherwise a duplicate warmup prefill doubles wall time and mimics spill timeouts.
   - **Fix:** Always run depths `>= 65,536` in isolated fresh subprocesses (`bench/run_baseline.py` already handles this) and check `tier3_resources.delta_shared_gpu_mem_mib`!
3. **ROCm 7.2.1 64-Bit Warp Mask Compiler Error ([`LL-06`](lessons-learned.md#ll-06-rocm-721-requires-64-bit-warp-masks-on-wave32)):**
   - `amd_warp_sync_functions.h` `static_assert(sizeof(MaskT) == 8)` rejects CUDA's 32-bit `0xffffffff` in `__shfl_xor_sync` / `__all_sync`.
   - **Fix:** Use `ggml_cuda_shfl_xor(..., 32)` and `ggml_cuda_all(...)` (or explicit `uint64_t`), even though RDNA3 `gfx1100` runs **Wave32**.
4. **Silent Fallbacks When Porting CUDA `0003`–`0005` to HIP ([`LL-07`](lessons-learned.md#ll-07-silent-hip-fallbacks-when-porting-cuda-patches-0003-to-0005)):**
   - `inkling2_cuda_fa_rel_available()` originally checked only `"CUDA"`, skipping fused relative-position FlashAttention on `"ROCm"`.
   - `fattn.cu` `0005` placed GQA-3 (`ncols2=3` for `D=128`) only inside `if (turing_mma_available(cc))`. Mirror it in the non-Turing / `amd_wmma_available` branch so `gfx1100` gets the `30–35%` `Q4_0` KV speedup.
5. **GGUF Block-Size Rule (`ne0 = 1152` on Inkling MoE Down Projections, [`LL-11`](lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned)):**
   - `blk.*.ffn_down_exps.weight` has `ne0 = 1152`. `1152 % 32 == 0`, but **`1152 % 256 == 128`**! Target `ffn_down_exps` with `iq4_nl` / `q4_0` / `q8_0` (`blck_size = 32`), NEVER `q4_K`/`q6_K` (`blck_size = 256`), or `gguf_stream_requant_multi` will assert! (`ffn_gate_up_exps`, `token_embd`, and `output` have `ne0 = 2304`, so K-quants work fine there.)
6. **GGUF Schema Split (`inkling2` vs `inkling2_loop`, [`LL-12`](lessons-learned.md#ll-12-gguf-schema-split-between-inkling2-and-inkling2_loop)):**
   - Makdok's native `NVFP4` GGUF (`type 40`, `734` tensors, `general.architecture = inkling2`) is NOT directly interchangeable with upstream `llama.cpp` PR `inkling2_loop` GGUFs (`744` tensors, `Inkling-2-Mini-NVFP4.gguf`).
7. **`llama-server` PowerShell Flag Escaping (`-b`, [`LL-16`](lessons-learned.md#ll-16-powershell-argparse-flag-escaping-and-dspark-draft-kv-matching)):**
   - Passing `--server-extra-arg -b` confuses Python `argparse`. Always pass `--server-extra-arg=-b --server-extra-arg=2048`. Also match draft KV types explicitly (`-ctkd` / `-ctvd`) when pairing DSpark with quantized KV!
8. **`kv_arena_cli` Reserves `seq=1` as Scratch ([`LL-15`](lessons-learned.md#ll-15-kv_arena_cli-reserves-seq-1-as-scratch-requiring-n-seq-max-3)):**
   - Launching `kv_arena_cli` with `--n-seq-max 2` fails (`rc=1`, `seq is the reserved scratch sequence`). Pass `--n-seq-max 3` cleanly (already handled in `bench/run_hive_cartridges.py`).
9. **Windows WDDM Pinned-Host-Memory Trap (`E55`, [`LL-03`](lessons-learned.md#ll-03-wddm-pinned-host-memory-trap-e55)):**
   - Allocating gigabytes of `cudaHostAlloc` / `hipHostMalloc` counts against Windows WDDM VRAM budget and breaks parity/perf. Keep large warm KV pools in **pageable `std::vector` DRAM** backed by a small **256 MiB pinned DMA staging ring**.
10. **Prefix-Locked vs Diverged-Prefix KL ([`LL-14`](lessons-learned.md#ll-14-judge-quantization-fidelity-with-prefix-locked-step0_mean_kl)) & SWA-Drop Failure Mode ([`LL-13`](lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping)):**
   - Once greedy generation diverges from a reference around token ~12–20, autoregressive top-20 KL averages over mismatched prefixes (`10–15` nats). Always judge quantization fidelity using **`step0_mean_kl`** (prompt-locked next-token distribution), greedy match rate, needle recall (`T1b`), and prose anti-looping (`T1c`, which caught `INKLING2_SWA_DROP_N=10` failing at `KL=7.947` / `106` loops).

---

## Phase 4: Verify Before Claiming Any Optimization

```powershell
# 1. Unit tests must pass (works on both Windows and Linux)
python -m unittest discover -s tests -v

# 2. Run 4-tier benchmark against your FP16-KV reference (--reference-parity fails closed if missing!)
$env:PATH = "$PWD\work\rocm-sdk\bin;" + $env:PATH
python bench/run_baseline.py --run-id my_test --backend rocm ... --reference-parity results/ref_makdok_fp16kv.json --out results/my_test.json

# 3. Re-render tables and charts cleanly from JSON (never hand-edit docs/results.md!)
python bench/render_results.py
work\rocm-venv\Scripts\python.exe bench/plot_charts.py
```

Checklist before committing any new run:
- `T1b` Needle Recall = `100%` (`9/9` or `15/15`)
- `T1c` Long-Prose `exact_dup8 == 0` and `near_dup8 == 0`
- `T3` `delta_shared_gpu_mem_mib` stays bounded (~100–350 MiB desktop noise, never `+1,500+ MiB` spill!)
- Zero leftover background processes: `Get-Process llama-*, inkling, kv_arena_cli, ikv_wht_cli -ErrorAction SilentlyContinue`

---

## Phase 5: Highest-ROI Frontiers to Pursue Next (Once Stable)

If you want to push this stack even further on AMD RDNA3/RDNA4, here are the highest-leverage targets surfaced by our research & community sweep ([`docs/research/community-sweep.md`](research/community-sweep.md)):

1. **Port `godspede/inkling-llama-hive` (`0006–0015` + `DFlash2-Mix` + `MFlashKV v2`) to AMD HIP:**
   - Zack Frank's Dec 6 update (`famelos.com/inkling-hive/inkling-hive-frontier.html`, Apache-2.0) upgrades `DFlash2-Mix-Q4K-SelQ8.gguf` (`352 MiB`, **constant `O(1)` ~12 MiB draft KV** all the way to `1M` context, unlike DSpark's linear draft KV!), adds **`LoopQ6K-DownQ51-Core-RWHT128`** (`-64.9%` BF16 KL, `96/100` GSM-100), and adds **`MFlashKV v2`** (`29.1 MiB` 4-leader sparse host-RAM paging + in-graph query capture for `128K–1M`). Porting these Apache-2.0 patches to HIP (`gfx1100`) is the clearest path from `174 tok/s -> 220+ tok/s` and `160k–256k -> 512k–1M` on RX 7900 XTX.
2. **Eliminate `flat_load` Stalls in `ggml-hip` Kernels (`address_space(1)`):**
   - Borrow the assembly lesson documented by `orual/inkspren` (`docs/rocm-optimization-notes.md`): inspecting `hipcc -S` output and annotating global weight pointers with `__attribute__((address_space(1)))` removes compiler-generated `flat_load` / `s_wait_loadcnt_dscnt` stalls across MoE GEMV and prefill kernels.
3. **Linux ROCm Head-to-Head (`RX 7900 XTX` vs Windows WDDM):**
   - Linux removes both WDDM's `~3.8–5.1 GiB` desktop reservation and WDDM's graph-launch / pinned-memory constraints — freeing `~4 GiB` extra VRAM (`~384k–448k+` dense KV!) and allowing clean comparison against `orual/inkspren` (`ROCm`) and `Makdok` Linux numbers.
4. **Live Query-Selected KV Paging (Eris `WHT-KV4` / `Mei` / `MFlashKV v2` Unification):**
   - Connect our working `1.429 ms` HIP 2-bit sketch selector (`ikv_wht_cli`) directly to attention page gathering during live generation so `>256k` contexts stay fast even when >80% of cold global KV pages sit in pageable DRAM or NVMe.

---

## Addendum: Adapting for Other AMD GPU Architectures & VRAM Tiers

If you are cloning this repository onto an AMD GPU *other* than a 24 GB Windows RX 7900 XTX (`gfx1100`), probe your hardware in Phase 0 and adapt the build target, checkpoint quant, KV config, and offload layers using the matrices below.

### 1. AMD GPU Architecture & `AMDGPU_TARGETS` Matrix

Set `-DAMDGPU_TARGETS=<arch>` cleanly when invoking [`scripts/build-llama-hip-win.cmd`](../scripts/build-llama-hip-win.cmd) or Linux CMake builds:

| GPU Family & Example Hardware | `AMDGPU_TARGETS` | Warp / WMMA Notes | Recommended Engine & Checkpoint |
|---|---|---|---|
| **RDNA 4 (`gfx1201` / `gfx1200`)** <br> RX 9070 XT (16 GB), RX 9070, Radeon AI PRO R9700 (32 GB) | `gfx1201` (or `gfx1200`) | Wave32 + RDNA4 WMMA (`v_wmma_*` INT8/FP16) | Linux: [`orual/inkspren`](https://github.com/orual/inkspren) (`UD-IQ3_XXS`, `145.6 tok/s`, `KV8`/`ColdCache`) or Makdok HIP `UD-IQ3_XXS` / `Q4_K_M` |
| **RDNA 3 (`gfx1100` / `gfx1101` / `gfx1102`)** <br> RX 7900 XTX (24 GB), XT (20 GB), W7900 (48 GB), 7800 XT (16 GB), 7700 XT (12 GB), 7600 (8 GB) | `gfx1100` / `gfx1101` / `gfx1102` | Wave32 + RDNA3 FP16 WMMA (`Makdok` far-banded WMMA & `fattn-vec` GQA-3 both apply!) | **`20–48 GB`:** `Makdok` HIP (`h6-lbf16-requant` + `-ot token_embd.weight=CPU`) or `Hive` HIP (`IQ4_NL-requant`) <br> **`8–16 GB`:** `UD-IQ3_XXS` / `FF1024-Healed-Q2_K`/`Q3_K` + offload below |
| **RDNA 3.5 Unified APUs (`gfx1151` / `gfx1150`)** <br> Ryzen AI MAX+ Strix Halo (64–128 GB), Strix Point | `gfx1151` / `gfx1150` | Unified host/GPU pool (check BIOS UMA allocation or Linux GTT limits); skip `-ot token_embd.weight=CPU` when pool `>= 32 GB` | `Makdok` HIP or `Hive` HIP (`LoopQ6K` / `IQ4_NL`), `INKLING2_FAR_Q8_HEADS=4`, large dense KV + `DFlash2-Mix` |
| **RDNA 2 (`gfx1030` / `gfx1031` / `gfx1032`)** <br> RX 6900/6800 XT (16 GB), RX 6750/6700 XT (12 GB), RX 6600 (8 GB) | `gfx1030` / `gfx1031` / `gfx1032` | No FP16 WMMA (`far_probe` in Makdok falls back to dense/MMQ; check `GGML_CUDA_DISABLE_GRAPHS=1` A/B per [`dave-9000ish` #10](research/sources-and-practices.md)) | Linux ROCm: [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky/tree/multi-backend) (`FF1024-Healed-Q2_K`/`Q3_K`) or `llama-hive` HIP with quantized KV |
| **CDNA 2 / 3 (`gfx90a` / `gfx942`)** <br> Instinct MI210 / MI250 (64–128 GB), MI300X (192 GB) | `gfx90a` / `gfx942` | **Wave64 (`WARP_SIZE = 64`)** — check warp-reduction constants if porting custom HIP kernels (`ggml_cuda_shfl_xor(..., 32)` vs full wave), zero desktop WDDM overhead | `Hive` HIP or mainline `llama.cpp` ROCm with un-compressed `Q8_0` / `BF16` weights + full `f16` KV + `256k–1M` all-HBM context |

### 2. VRAM-Tier Playbook (Windows WDDM vs. Linux ROCm)

Always compute your real working budget first:

$$\text{usable\_vram} = \text{total\_vram} - \text{idle\_desktop\_vram} - 1.5\text{ GiB compute/fragmentation headroom}$$

*(Desktop Windows 11 typically holds `~2.5–4.5 GiB` on the primary display GPU; headless Linux frees nearly the full card!)*

| GPU VRAM Tier | Realistic Free Budget (Win / Linux) | Recommended GGUF (`Disk / VRAM`) | KV Cache & Offload Flags | Dense Zero-Spill Context (Evidence Class: Measured / Community / Projection) |
|---|---|---|---|---|
| **8 GB** (`RX 7600`, `6600`) | `~5.5 / 7.5 GiB` | `jakemannix` `FF1024-Healed-Q2_K` (`~7.75 GB`) or `UD-IQ3_XXS` (`10.9 GB`) | **Mandatory partial offload:** `-ot "token_embd.weight=CPU,blk\.(0|1|2|3|4|5|20|21|22|23)\.ffn_.*_exps\.weight=CPU"`, `-ctk q4_0 -ctv q4_0` (`Hive`) | *Projection:* `16k–32k` (`~10–25 tok/s` PCIe-bound MoE offload) |
| **12 GB** (`RX 6750 XT`, `7700 XT`) | `~8.5 / 11.5 GiB` | `FF1024-Healed-Q3_K` (`9.8 GB`) or `FF1024-Healed-Q2_K` (`7.75 GB`) | `-ot "token_embd.weight=CPU,blk\.(20|21|22|23)\.ffn_.*_exps\.weight=CPU"`, `-ctk q4_0 -ctv q4_0` | *Community report (`erisinky`) + projection:* `32k–64k` (`Q2_K` fits all-GPU on Linux -> `78–90 tok/s`) |
| **16 GB** (`RX 9070 XT`, `7800 XT`, `6800 XT`) | `~11.5 / 15.2 GiB` | `Inkling-2-Mini-UD-IQ3_XXS` (`10.9 GiB`) or compressed `FF1024-Healed-Q3_K` | `-ot "token_embd.weight=CPU"`, `-ctk q8_0 -ctv q4_0` (or `Hive` `WHT-128 q4_0`); on Linux `7800 XT` all weights fit (`0` offload!) | *Community report + projection:* **Linux:** `128k–256k` (`90–145 tok/s`); **Win11:** `32k–64k+` (`coda` on CPU extends further) |
| **20–24 GB** (`RX 7900 XT / XTX`) | `~19.0 / 23.2 GiB` | `Inkling-2-Mini-h6-lbf16-requant.gguf` (`14.26 GiB`) or `IQ4_NL-requant` (`14.41 GiB`) | `-ot "token_embd.weight=CPU"`, `INKLING2_FAR_Q8_HEADS=2`, `-ctk q8_0 -ctv q4_0` (Makdok) or `WHT-128 q4_0` (`Hive`) | *Measured locally (Win11 7900 XTX):* `131k–256k` capacity (`55.5–72.9 tok/s`; `256k` uses CPU-mapped embeddings and `-ub 512`) / `135k` win DSpark (`169.2` @ `61` tok, `104.9 -> 81.8` filled `7.5k–88.7k`). *Projection (Linux):* `320k–448k` |
| **32–48+ GB & Strix Halo** (`W7900`, `R9700`, `128 GB APU`) | `30–110+ GiB` | `LoopQ6K-DownQ51-Core` (`17.74 GiB`) or `Q8_0` (`27 GB` on 48 GB+) | Keep `token_embd` on GPU, `INKLING2_FAR_Q8_HEADS=4`, `f16` KV up to `128k` or `q8_0/q4_0` past `512k`, `DFlash2-Mix` (`12 MiB` draft KV) | *Community report (`godspede`) + projection:* `512k–1M` dense (separate synthetic Python `TwoTierWhtPool` benchmark indexed `3.12M` positions across DRAM/NVMe) |

### 3. Strictly Ordered Tuning Recipe (Do Not Guess!)

When fitting Inkling-2-Mini onto a new GPU, apply memory savers in this exact order to protect quality and throughput:

1. **Host-map input embeddings first ([`LL-05`](lessons-learned.md#ll-05-host-mapped-token_embd-cpu-offload-frees-362-mib-at-zero-speed-cost)):** Add `-ot "token_embd.weight=CPU"` (or `.ffn_.*` only after step 2). On Inkling, decode reads only ~1 row (`2,304` dims) per step over PCIe, reclaiming **`362–492 MiB` VRAM** with **~0% throughput penalty**.
2. **Shrink or offload outer single-pass layers — NEVER the Looped Core (`blk.6..17`):**
   - Layers `blk.6..17` execute **3× per token**, whereas `blk.0..5` (Prelude) and `blk.20..23` (Coda) execute **1× per token**.
   - First run `gguf_stream_requant_multi` on `blk.20..23` (respecting `ne0=1152` -> `iq4_nl` on `ffn_down_exps`, `q4_K` on `ffn_gate_up_exps`, see [`LL-11`](lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned)).
   - If you *still* need to spill weights to CPU RAM via `-ot`, always match outer layers `blk\.(20|21|22|23)\..*exps=CPU` and `blk\.(0|1|2|3)\.ffn_.*exps=CPU` — offloading `blk.6..17` triples PCIe traffic!
3. **Shrink Global KV (and use Rademacher WHT if on 4-bit K):**
   - Only **8 of 48 passes** allocate full-context global KV; the other 40 SWA passes cap at `1,024` tokens.
   - If using `4-bit` keys (`-ctk q4_0`), use **Hive HIP** with Rademacher `WHT-128` (`0004` + `0005`; matched-weight 10-prompt short diagnostic reduces `step0_mean_kl` `0.5122 -> 0.3886`, `-24.1%`). On **Makdok HIP**, keep `-ctk q8_0 -ctv q4_0` + `INKLING2_FAR_Q8_HEADS=2` (because Makdok's `use_far()` WMMA path requires `F16`/`BF16`/`Q8_0` keys — [`LL-08`](lessons-learned.md#ll-08-makdok-use_far-wmma-path-rejects-q4_0-keys)).
4. **Cap `--ctx-size` / `-ub` below the WDDM spill cliff & offload multi-doc scale to Cartridges ([`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k), [`LL-02`](lessons-learned.md#ll-02-wddm-multi-depth-fragmentation-spill-in-llama-bench)):**
   - Watch `tier3_resources.delta_shared_gpu_mem_mib`. At extreme depths (`>= 200k` on 24 GB), keep `-ub 512` (never `-ub 1024`). Once Shared Usage jumps `+1.5 GiB`, reduce `--ctx-size` by 16–32k and use `kv_arena` DRAM swaps (`62–162 ms`, `470×–799×` faster than prefill) or Makdok slot caching (`118 ms`, `85×`).

