@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   CSC567 Audio Noise Reduction - Run Test Suite (pytest)
echo ============================================================

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Creating virtual environment .venv...
    call :find_python
    if errorlevel 1 goto :error
    call %SYS_PY% -m venv "%~dp0.venv"
    if errorlevel 1 goto :error
)

"%VENV_PY%" -c "import numpy, scipy, matplotlib, gradio" >nul 2>&1
if errorlevel 1 (
    echo Installing runtime dependencies from requirements.txt...
    "%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 goto :error
)

"%VENV_PY%" -c "import pytest" >nul 2>&1
if errorlevel 1 (
    echo Installing pytest into .venv...
    "%VENV_PY%" -m pip install pytest
    if errorlevel 1 goto :error
)

"%VENV_PY%" -m pytest -v %*
set "TEST_EXIT=%ERRORLEVEL%"

echo.
if "%TEST_EXIT%"=="0" (
    echo All tests passed!
) else (
    echo Some tests failed - exit code %TEST_EXIT%.
)
if not "%NO_PAUSE%"=="1" pause
exit /b %TEST_EXIT%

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
echo Test runner setup failed with exit code %ERRORLEVEL%.
if not "%NO_PAUSE%"=="1" pause
exit /b 1
