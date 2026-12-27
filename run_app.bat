@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   CSC567 Audio Noise Reduction - One-Click Launcher
echo ============================================================

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [1/3] Creating virtual environment .venv...
    call :find_python
    if errorlevel 1 goto :error
    call %SYS_PY% -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        goto :error
    )
)

"%VENV_PY%" -c "import numpy, scipy, matplotlib, gradio" >nul 2>&1
if errorlevel 1 (
    echo [2/3] Installing Python dependencies from requirements.txt...
    "%VENV_PY%" -m pip install --upgrade pip
    if errorlevel 1 goto :error
    "%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        goto :error
    )
)

echo [3/3] Launching Audio Noise Reduction GUI (browser will open automatically)...
echo       Press Ctrl+C in this window to stop the server.
echo.
"%VENV_PY%" "%~dp0app.py" --inbrowser %*
if errorlevel 1 goto :error

goto :eof

:find_python
set "SYS_PY="
py -3 --version >nul 2>&1
if not errorlevel 1 (
    set "SYS_PY=py -3"
    exit /b 0
)
python --version >nul 2>&1
if not errorlevel 1 (
    set "SYS_PY=python"
    exit /b 0
)
echo [ERROR] Python 3 was not found on PATH. Install Python 3 from https://www.python.org/downloads/
exit /b 1

:error
echo.
echo Launch failed with exit code %ERRORLEVEL%.
if not "%NO_PAUSE%"=="1" pause
exit /b 1
