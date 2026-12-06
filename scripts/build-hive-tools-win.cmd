@echo off
setlocal
REM Build auxiliary HIP cartridge & re-quantization tools from godspede/construct-llama-hive:
REM   ikv_wht_cli.exe, kv_arena_cli.exe, gguf_stream_requant_multi.exe
REM Usage: scripts\build-hive-tools-win.cmd <hive_src_dir> <llama_src_dir> <llama_build_dir> <rocm_sdk_dir> [gpu_target]

set "HIVE_DIR=%~1"
set "LLAMA_DIR=%~2"
set "BUILD_DIR=%~3"
set "SDK_DIR=%~4"
set "GPU_TGT=%~5"
if "%GPU_TGT%"=="" set "GPU_TGT=gfx1100"

if "%HIVE_DIR%"=="" (
  echo Usage: %~nx0 ^<hive_src_dir^> ^<llama_src_dir^> ^<llama_build_dir^> ^<rocm_sdk_dir^> [gpu_target]
  exit /b 2
)
if "%SDK_DIR%"=="" (
  echo Error: all 4 directory arguments are required.
  exit /b 2
)

for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_DIR=%%i"
if "%VS_DIR%"=="" set "VS_DIR=C:\Tools\BuildTools\2026"
call "%VS_DIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

set "SDK_POSIX=%SDK_DIR:\=/%"
set "HIP_PATH=%SDK_DIR%"
set "ROCM_PATH=%SDK_DIR%"
set "HIP_PLATFORM=amd"
set "HIP_DEVICE_LIB_PATH=%SDK_DIR%\lib\llvm\amdgcn\bitcode"
set "DEVICE_LIB_PATH=%SDK_DIR%\lib\llvm\amdgcn\bitcode"
set "PATH=%SDK_DIR%\bin;%SDK_DIR%\lib\llvm\bin;%PATH%"

if not exist "%BUILD_DIR%\bin" mkdir "%BUILD_DIR%\bin" || exit /b 1

"%SDK_DIR%\lib\llvm\bin\clang++.exe" -O2 -DNDEBUG -std=c++17 ^
  -Wno-unused-command-line-argument ^
  --rocm-path="%SDK_POSIX%" ^
  --rocm-device-lib-path="%SDK_POSIX%/lib/llvm/amdgcn/bitcode" ^
  -x hip --offload-arch=%GPU_TGT% -D__HIP_PLATFORM_AMD__=1 ^
  -I"%HIVE_DIR%\src\ikv_wht" ^
  -c "%HIVE_DIR%\src\ikv_wht\wht_kernels_hip.cpp" ^
  -o "%BUILD_DIR%\wht_kernels_hip.obj" || exit /b 1

"%SDK_DIR%\lib\llvm\bin\clang++.exe" -O2 -DNDEBUG -std=c++17 ^
  -DIKV_WHT_WITH_CUDA=1 ^
  -I"%HIVE_DIR%\src\ikv_wht" ^
  -I"%LLAMA_DIR%\include" ^
  -I"%LLAMA_DIR%\ggml\include" ^
  -I"%LLAMA_DIR%\vendor" ^
  -I"%LLAMA_DIR%\common" ^
  "%HIVE_DIR%\src\ikv_wht\ikv_wht_cli.cpp" ^
  "%BUILD_DIR%\wht_kernels_hip.obj" ^
  "%BUILD_DIR%\src\llama.lib" ^
  "%BUILD_DIR%\ggml\src\ggml.lib" ^
  "%BUILD_DIR%\ggml\src\ggml-base.lib" ^
  "%SDK_DIR%\lib\amdhip64.lib" ^
  -o "%BUILD_DIR%\bin\ikv_wht_cli.exe" || exit /b 1

"%SDK_DIR%\lib\llvm\bin\clang++.exe" -O2 -DNDEBUG -std=c++17 ^
  -I"%HIVE_DIR%\src\kv_arena" ^
  -I"%LLAMA_DIR%\src" ^
  -I"%LLAMA_DIR%\include" ^
  -I"%LLAMA_DIR%\ggml\include" ^
  -I"%LLAMA_DIR%\vendor" ^
  "%HIVE_DIR%\src\kv_arena\kv_arena_cli.cpp" ^
  "%BUILD_DIR%\src\llama.lib" ^
  "%BUILD_DIR%\ggml\src\ggml.lib" ^
  "%BUILD_DIR%\ggml\src\ggml-base.lib" ^
  -o "%BUILD_DIR%\bin\kv_arena_cli.exe" || exit /b 1

"%SDK_DIR%\lib\llvm\bin\clang++.exe" -O2 -DNDEBUG -std=c++17 ^
  -I"%LLAMA_DIR%\ggml\include" ^
  "%HIVE_DIR%\src\hive_engine\gguf_stream_requant_multi.cpp" ^
  "%BUILD_DIR%\ggml\src\ggml.lib" ^
  "%BUILD_DIR%\ggml\src\ggml-base.lib" ^
  -lpsapi ^
  -o "%BUILD_DIR%\bin\gguf_stream_requant_multi.exe" || exit /b 1

echo HIVE_TOOLS_BUILD_OK
