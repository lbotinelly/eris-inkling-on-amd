# AMD HIP (`gfx1100`) Patches for Inkling-2-Mini

SPDX-License-Identifier: Apache-2.0

These patches port the `godspede/construct-llama-hive` CUDA optimization stack (`patches/0001`–`0005`, `relay/fa_patch.diff`, `relay/llamacpp-relay.patch`) and `src/ikv_wht/wht_kernels.cu` to AMD ROCm / HIP (`gfx1100` RDNA3 Wave32) on Windows 11.

## Upstream Attribution

- Base engine: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) commit `1d3aad2fd` (MIT)
- Optimization & `WHT-KV4` / `kv_arena` suite: [`godspede/construct-llama-hive`](https://github.com/godspede/construct-llama-hive) (Apache-2.0)

## What `construct-llama-hive-hip-gfx1100.patch` Applies

1. Indexed relative-position FlashAttention (`use_fa_rel`, enabled on both `"CUDA"` and `"ROCm"` GPU backends in `src/models/inkling2.cpp`).
2. Multi-shape `cudaGraph`/`hipGraph` cache key (`0001`), batch-kernel parity opt-in switches (`0002`), and 10 Inkling-2 operator fusions + Phase 2/3 graph coalescing (`0003`).
3. Live Rademacher-signed 128-point Walsh-Hadamard KV transform (`0004`, using cross-platform `ggml_cuda_shfl_xor(..., 32)` for Wave32).
4. `fattn-vec` `GQA_MODE` (`ncols2=3`), 32x mask/rel-pos load hoist, and warp `-inf` tile skip (`0005`, extended to AMD RDNA3 `fattn.cu` quantized-KV routing and using `ggml_cuda_all(...)` for 64-bit HIP thread masks).
5. `ggml/src/ggml-cuda/vendors/hip.h` event aliases (`cudaEventCreate`, `cudaEventElapsedTime`).

## How to Apply & Build (Windows + ROCm 7.2.1 SDK)

```powershell
git clone https://github.com/ggml-org/llama.cpp.git llama-hive
git -C llama-hive config core.autocrlf false
git -C llama-hive checkout 1d3aad2fd
git -C llama-hive apply ..\patches\construct-llama-hive-hip-gfx1100.patch
scripts\build-llama-hip-win.cmd llama-hive llama-hive\build-hip E:\path\to\rocm-sdk gfx1100
```
