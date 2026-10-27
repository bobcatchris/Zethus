@echo off
REM Zethus Core Engine launcher: FastAPI gateway + isolated ROCm worker process.
REM Uses the ROCm torch environment of the reference engine (G:\1ai\Wan2GP\wan2gp-env),
REM where torch 2.12 + HIP 7.2.0 and every dependency of requirements.txt are installed.
setlocal
cd /d "%~dp0"

set "ZETHUS_PYTHON=G:\1ai\Wan2GP\wan2gp-env\Scripts\python.exe"
if not exist "%ZETHUS_PYTHON%" (
    echo [zethus] ROCm python not found at %ZETHUS_PYTHON% - falling back to PATH python ^(needs torch+HIP^)
    set "ZETHUS_PYTHON=python"
)

REM Engine switches (defaults in app/config.py; see app/engine/rocm_pacing.py for pacing knobs)
set ZETHUS_VRAM_CAP_MB=21280
set ZETHUS_HOLD_MARGIN_MB=2048
REM Default port 31100 (Navi 31): uncommon by design so nothing else squats on it.
if not defined ZETHUS_PORT set ZETHUS_PORT=31100
if not defined ZETHUS_HOST set ZETHUS_HOST=0.0.0.0
if not defined ZETHUS_SERVE_STUDIO set ZETHUS_SERVE_STUDIO=1

echo [zethus] starting unified Studio and API gateway on http://%ZETHUS_HOST%:%ZETHUS_PORT%
echo [zethus] accessible locally at http://localhost:%ZETHUS_PORT% and on your LAN
"%ZETHUS_PYTHON%" -m uvicorn app.main:app --host %ZETHUS_HOST% --port %ZETHUS_PORT% --log-level info
endlocal
