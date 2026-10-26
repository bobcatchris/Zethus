@echo off
setlocal
cd /d "%~dp0..\.."

echo Running Project Zethus Local CI Gate...
python tools\ops\ci_check.py
if %ERRORLEVEL% NEQ 0 (
    echo [CI FAILED] Exit code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo [CI SUCCESS] All gates passed.
exit /b 0
