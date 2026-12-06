@echo off
setlocal
REM Generalized Windows ROCm/HIP build helper for llama.cpp (Inkling-2-Mini gfx1100).
REM Usage: scripts\build-llama-hip-win.cmd <src_dir> <build_dir> <rocm_sdk_dir> [gpu_target]
REM Note: With MSVC BuildTools 2026 (_MSC_VER >= 1950), clang++ HIP headers may need
REM a #if !defined(_MSC_VER) || _MSC_VER < 1950 guard around the 6 C++23 constexpr math
REM built-in overloads in __clang_hip_cmath.h and __clang_cuda_math_forward_declares.h.

set "SRC_DIR=%~1"
set "BUILD_DIR=%~2"
set "SDK_DIR=%~3"
set "GPU_TGT=%~4"
if "%GPU_TGT%"=="" set "GPU_TGT=gfx1100"

if "%SRC_DIR%"=="" (
  echo Usage: %~nx0 ^<src_dir^> ^<build_dir^> ^<rocm_sdk_dir^> [gpu_target]
  exit /b 2
)
if "%SDK_DIR%"=="" (
  echo Error: rocm_sdk_dir is required.
  exit /b 2
)

for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_DIR=%%i"
if "%VS_DIR%"=="" set "VS_DIR=C:\Tools\BuildTools\2026"
call "%VS_DIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

set "SDK_POSIX=%SDK_DIR:\=/%"
set "HIP_PATH=%SDK_DIR%"
set "ROCM_PATH=%SDK_DIR%"
set "HIP_PLATFORM=amd"
set "HIP_CLANG_PATH=%SDK_DIR%\lib\llvm\bin"
set "HIP_DEVICE_LIB_PATH=%SDK_DIR%\lib\llvm\amdgcn\bitcode"
set "DEVICE_LIB_PATH=%SDK_DIR%\lib\llvm\amdgcn\bitcode"
set "PATH=%SDK_DIR%\bin;%SDK_DIR%\lib\llvm\bin;%PATH%"

cmake -S "%SRC_DIR%" -B "%BUILD_DIR%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DHIP_PLATFORM=amd ^
  -DCMAKE_C_COMPILER="%SDK_POSIX%/lib/llvm/bin/clang.exe" ^
  -DCMAKE_CXX_COMPILER="%SDK_POSIX%/lib/llvm/bin/clang++.exe" ^
  -DCMAKE_CXX_FLAGS="-Wno-unused-command-line-argument --rocm-path=%SDK_POSIX% --rocm-device-lib-path=%SDK_POSIX%/lib/llvm/amdgcn/bitcode" ^
  -DCMAKE_PREFIX_PATH="%SDK_POSIX%" ^
  -DGGML_HIP=ON ^
  -DGPU_TARGETS=%GPU_TGT% ^
  -DCMAKE_HIP_ARCHITECTURES=%GPU_TGT% ^
  -DGGML_HIP_GRAPHS=ON ^
  -DGGML_HIP_NO_VMM=ON ^
  -DGGML_CUDA_FA=ON ^
  -DGGML_CUDA_FA_ALL_QUANTS=OFF ^
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" ^
  -DGGML_NATIVE=ON ^
  -DGGML_OPENMP=ON ^
  -DLLAMA_BUILD_SERVER=ON ^
  -DLLAMA_BUILD_TOOLS=ON ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_CURL=OFF ^
  -DLLAMA_USE_PREBUILT_UI=OFF || exit /b 1

cmake --build "%BUILD_DIR%" --target llama-server llama-bench llama-batched-bench llama-cli llama-quantize -j 12 || exit /b 1
echo BUILD_LLAMA_HIP_WIN_OK
