# AMD HIP (`gfx1100`) Patches for Inkling-2-Mini

SPDX-License-Identifier: Apache-2.0

These patches port the `godspede/construct-llama-hive` CUDA optimization stack (`patches/0001`–`0005`, `relay/fa_patch.diff`, `relay/llamacpp-relay.patch`) and `src/ikv_wht/wht_kernels.cu` to AMD ROCm / HIP (`gfx1100` RDNA3 Wave32) on Windows 11.

## Upstream Attribution & Pinned Revisions

- Base engine: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) commit `1d3aad2fd811a2a5efdd4eeb192eaefc1764519c` (MIT)
- Optimization & `WHT-KV4` / `kv_arena` / `gguf_stream_requant_multi` suite: [`godspede/construct-llama-hive`](https://github.com/godspede/construct-llama-hive) commit `866720ca57865943a1bd38a81dea0f07e5e47446` (Apache-2.0)
- AMD RDNA3 `NVFP4` / `INKLING2_*` engine: [`Makdok/llama.cpp-inkling2-amd`](https://github.com/Makdok/llama.cpp-inkling2-amd) commit `64d6de3f330689ce4e713c25d7a90ae6a9a36ae6` (MIT)

## What `construct-llama-hive-hip-gfx1100.patch` Applies

1. Indexed relative-position FlashAttention (`use_fa_rel`, enabled on both `"CUDA"` and `"ROCm"` GPU backends in `src/models/inkling2.cpp`).
2. Multi-shape `cudaGraph`/`hipGraph` cache key (`0001`), batch-kernel parity opt-in switches (`0002`), and 10 Inkling-2 operator fusions + Phase 2/3 graph coalescing (`0003`).
3. Live Rademacher-signed 128-point Walsh-Hadamard KV transform (`0004`, using cross-platform `ggml_cuda_shfl_xor(..., 32)` for Wave32).
4. `fattn-vec` `GQA_MODE` (`ncols2=3`), 32x mask/rel-pos load hoist, and warp `-inf` tile skip (`0005`, extended to AMD RDNA3 `fattn.cu` quantized-KV routing and using `ggml_cuda_all(...)` for 64-bit HIP thread masks).
5. `ggml/src/ggml-cuda/vendors/hip.h` event aliases (`cudaEventCreate`, `cudaEventElapsedTime`).

`patches/ikv-wht-hip-gfx1100.patch` applies to `godspede/construct-llama-hive@866720ca5` and copies + ports `src/ikv_wht/wht_kernels.cu` to `src/ikv_wht/wht_kernels_hip.cpp` for AMD ROCm / HIP.

## How to Apply & Build Everything (Windows + ROCm 7.2.1 SDK)

```powershell
# 1. Core Hive HIP llama.cpp build (5 executables)
git clone https://github.com/ggml-org/llama.cpp.git work\llama-hive
git -C work\llama-hive config core.autocrlf false
git -C work\llama-hive checkout 1d3aad2fd811a2a5efdd4eeb192eaefc1764519c
git -C work\llama-hive apply ..\..\patches\construct-llama-hive-hip-gfx1100.patch
scripts\build-llama-hip-win.cmd work\llama-hive work\llama-hive\build-hip work\rocm-sdk gfx1100

# 2. Auxiliary Hive tools (ikv_wht_cli.exe, kv_arena_cli.exe, gguf_stream_requant_multi.exe)
git clone https://github.com/godspede/construct-llama-hive.git work\construct-llama-hive
git -C work\construct-llama-hive checkout 866720ca57865943a1bd38a81dea0f07e5e47446
git -C work\construct-llama-hive apply ..\..\patches\ikv-wht-hip-gfx1100.patch
scripts\build-hive-tools-win.cmd work\construct-llama-hive work\llama-hive work\llama-hive\build-hip work\rocm-sdk gfx1100

# 3. Makdok HIP NVFP4 build (companion / swarm / longctx / fast-f16)
git clone https://github.com/Makdok/llama.cpp-inkling2-amd.git work\llama-makdok
git -C work\llama-makdok checkout 64d6de3f330689ce4e713c25d7a90ae6a9a36ae6
scripts\build-llama-hip-win.cmd work\llama-makdok work\llama-makdok\build-hip work\rocm-sdk gfx1100
```

## Porting Lessons & Build Traps

See [`docs/lessons-learned.md`](../docs/lessons-learned.md) for the full HIP porting & build checklist:
- 64-bit Wave32 warp masks (`amd_warp_sync_functions.h` `sizeof(MaskT) == 8`): [`LL-06`](../docs/lessons-learned.md#ll-06-rocm-721-requires-64-bit-warp-masks-on-wave32)
- Silent `"CUDA"` / `turing_mma_available()` bypasses in `0003`–`0005`: [`LL-07`](../docs/lessons-learned.md#ll-07-silent-hip-fallbacks-when-porting-cuda-patches-0003-to-0005)
- Makdok `use_far()` `q4_0` key constraint vs Hive `WHT-128 q4_0`: [`LL-08`](../docs/lessons-learned.md#ll-08-makdok-use_far-wmma-path-rejects-q4_0-keys)
- Windows `rocm-sdk/bin` `PATH`, `vcvars64.bat` (`mt.exe`), and MSVC `>= 14.51` `<cmath>` guard: [`LL-10`](../docs/lessons-learned.md#ll-10-windows-rocm-sdk-path-vcvars64-mtexe-and-msvc-cmath-guard)
