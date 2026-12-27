@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   CSC567 Audio Noise Reduction - Generate Demo WAV
echo ============================================================

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Creating virtual environment .venv...
    call :find_python
    if errorlevel 1 goto :error
    call %SYS_PY% -m venv "%~dp0.venv"
    if errorlevel 1 goto :error
)

"%VENV_PY%" -c "import numpy, scipy" >nul 2>&1
if errorlevel 1 (
    echo Installing Python dependencies from requirements.txt...
    "%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 goto :error
)

"%VENV_PY%" "%~dp0generate_sample_wav.py" %*
if errorlevel 1 goto :error

echo.
echo Done! You can now upload the generated WAV in the GUI.
if not "%NO_PAUSE%"=="1" pause
exit /b 0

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
echo Demo WAV generation failed with exit code %ERRORLEVEL%.
if not "%NO_PAUSE%"=="1" pause
exit /b 1
