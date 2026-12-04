@echo off
REM Starts the rewriting demo app in the browser. Needs this folder's .venv (run setup_env.bat once) and Ollama with llama3.
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo The Python environment is missing. Run setup_env.bat once, then start this file again.
    pause
    exit /b 1
)
"%PY%" -m streamlit run app\rewrite_app.py
