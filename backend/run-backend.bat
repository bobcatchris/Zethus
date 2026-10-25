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

echo [zethus] starting API gateway on http://127.0.0.1:%ZETHUS_PORT%  (docs: /docs, live socket: /ws/live)
"%ZETHUS_PYTHON%" -m uvicorn app.main:app --host 127.0.0.1 --port %ZETHUS_PORT% --log-level info
endlocal
