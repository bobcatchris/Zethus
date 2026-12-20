@echo off
REM Zethus Core Engine launcher: FastAPI gateway + isolated ROCm worker process.
REM Uses this project's ROCm environment (backend\.venv): torch 2.12 + HIP 7.2.0 and
REM every dependency of requirements.txt are installed there.
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM Z-264: nothing from the parent environment may leak into the stack. A PYTHONPATH left by another
REM project's shell can put ITS site-packages ahead of this venv's, PYTHONHOME can move the stdlib, and a
REM stale VIRTUAL_ENV names an environment that is not the one running. Scrubbed before the venv is used;
REM tools/ops/probe_venv_isolation.py pins these four names.
set "PYTHONPATH="
set "PYTHONHOME="
set "VIRTUAL_ENV="
set "PYTHONSTARTUP="

set "ENV_PATH=%~dp0..\.venv"
if not exist "%ENV_PATH%\Scripts\python.exe" set "ENV_PATH=%~dp0.venv"
set "ZETHUS_PYTHON=%ENV_PATH%\Scripts\python.exe"
if exist "%ENV_PATH%\Scripts\activate.bat" (
    call "%ENV_PATH%\Scripts\activate.bat"
)

if not exist "%ZETHUS_PYTHON%" (
    echo [zethus] ROCm python not found at %ZETHUS_PYTHON% - the project venv ^(backend\.venv^) is missing; not starting
    exit /b 1
)

REM AMD ROCm environment variables (matching reference engine runtime)
set "WG_ROCM_BASE=%ENV_PATH%\Lib\site-packages\"
if exist "%WG_ROCM_BASE%_rocm_sdk_core\bin" set "PATH=%WG_ROCM_BASE%_rocm_sdk_core\bin;!PATH!"
if exist "%WG_ROCM_BASE%_rocm_sdk_libraries_gfx110X_all\bin" set "PATH=%WG_ROCM_BASE%_rocm_sdk_libraries_gfx110X_all\bin;!PATH!"
if exist "%WG_ROCM_BASE%_rocm_sdk_devel\bin" (
    set "PATH=%WG_ROCM_BASE%_rocm_sdk_devel\bin;!PATH!"
    set "ROCM_HOME=%WG_ROCM_BASE%_rocm_sdk_devel"
)

REM Z-340 (AGENTS.md rule 2): every scratch and compile cache on S:, never C:. This launcher sets
REM CC/CXX to clang-cl, so a Studio started from it compiles Triton kernels and writes temp files -
REM without these, they land in the user's profile on C:. tools/ops/start_backend.ps1 has pinned the
REM same seven since Z-052 (an eighth, ZETHUS_FP8_TRITON_CACHE, since Z-420); this file is the launcher the owner actually runs, and ci_check stage 4
REM now holds both to it.
set "ZETHUS_TEMP=%~dp0..\Temp"
if not exist "%ZETHUS_TEMP%" mkdir "%ZETHUS_TEMP%"
set "TEMP=%ZETHUS_TEMP%"
set "TMP=%ZETHUS_TEMP%"
set "TMPDIR=%ZETHUS_TEMP%"
set "TRITON_CACHE_DIR=%ZETHUS_TEMP%\triton-cache"
set "TORCHINDUCTOR_CACHE_DIR=%ZETHUS_TEMP%\inductor-cache"
set "MIOPEN_USER_DB_PATH=%ZETHUS_TEMP%\miopen-db"
set "MIOPEN_CUSTOM_CACHE_DIR=%ZETHUS_TEMP%\miopen-cache"
REM Z-420: the FP8 kernel (backend/engine/shared/kernels/fp8_w8a16_triton.py) keeps its autotune result in its own JSON file, which defaults to
REM %USERPROFILE%\.triton\autotune\ (the user's profile folder, on the system drive). Whether that file exists decides whether the Z-405 fallback runs, so it is pinned too.
set "ZETHUS_FP8_TRITON_CACHE=%ZETHUS_TEMP%\triton-autotune\fp8_w8a16_cache.json"
if not exist "%TRITON_CACHE_DIR%" mkdir "%TRITON_CACHE_DIR%"
if not exist "%TORCHINDUCTOR_CACHE_DIR%" mkdir "%TORCHINDUCTOR_CACHE_DIR%"
if not exist "%MIOPEN_USER_DB_PATH%" mkdir "%MIOPEN_USER_DB_PATH%"
if not exist "%MIOPEN_CUSTOM_CACHE_DIR%" mkdir "%MIOPEN_CUSTOM_CACHE_DIR%"

set "CC=clang-cl"
set "CXX=clang-cl"
set "DISTUTILS_USE_SDK=1"
set "FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE"
set "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0"
set "TORCH_ROCM_AOTRITON=1"
set "SAGE_ROCM=sage"
set "WGP_TRITON_ATTN=1"
set "WGP_WAN_CROSS_KV=1"
set "WGP_WAN_CFG_CACHE=1"
set "WGP_WAN_CFG_CACHE_START_RATIO=0.65"
set "WGP_WAN_CFG_CACHE_INTERVAL=2"
set "WGP_WAN_CFG_CACHE_NORM_SCALE=1"
set "WGP_HIP_FLASH=1"
set "WGP_ROWNORM_KERNELS=1"
set "WGP_ARGON_EPILOGUE=1"
set "WGP_WAN_CONTIGUOUS_RESIDUAL=1"
set "WGP_LAZY_IMPORTS=1"
set "WGP_PREIMPORT=1"
set "WGP_QWEN35_PROMPT_ENHANCER_VLLM_CUDAGRAPH=1"
set "HSA_OVERRIDE_GFX_VERSION=11.0.0"
set "MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK=0"
set "MIOPEN_FIND_MODE=FAST"
set "MIOPEN_DEBUG_CONV_DIRECT_NAIVE_CONV_FWD=0"
set "WGP_SYNC_TRANSFERS=1"
set "WGP_VAE_NOMIOPEN=0"
set "WGP_WAN_LIGHT_VAE=1"

REM Engine switches (defaults in app/config.py; see app/engine/rocm_pacing.py for pacing knobs)
set ZETHUS_HOLD_MARGIN_MB=2048
REM Default port 31100 (Navi 31): uncommon by design so nothing else squats on it.
if not defined ZETHUS_PORT set ZETHUS_PORT=31100
if not defined ZETHUS_HOST set ZETHUS_HOST=0.0.0.0
if not defined ZETHUS_SERVE_STUDIO set ZETHUS_SERVE_STUDIO=1

echo [zethus] starting unified Studio and API gateway on http://%ZETHUS_HOST%:%ZETHUS_PORT%
echo [zethus] accessible locally at http://localhost:%ZETHUS_PORT% and on your LAN
"%ZETHUS_PYTHON%" -m uvicorn app.main:app --host %ZETHUS_HOST% --port %ZETHUS_PORT% --log-level info
endlocal
