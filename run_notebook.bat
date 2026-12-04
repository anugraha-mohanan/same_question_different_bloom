@echo off
REM Opens the demo notebook. Needs this folder's .venv (run setup_env.bat once).
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo The Python environment is missing. Run setup_env.bat once, then start this file again.
    pause
    exit /b 1
)
"%PY%" -m jupyterlab notebooks\Rewriting_Bloom_Level_Demo.ipynb
