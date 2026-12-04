@echo off
REM Starts the tutor app WITHOUT THE BOOK from this folder (no textbook content).
REM Needs the paper folder's .venv (run ..\setup_env.bat once) and Ollama with llama3.
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo The Python environment is missing. Run setup_env.bat in the paper folder once, then start this file again.
    pause
    exit /b 1
)
"%PY%" -m streamlit run frontend\tutor_app.py %*
