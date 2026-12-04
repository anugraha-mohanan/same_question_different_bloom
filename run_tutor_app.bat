@echo off
REM Starts BOTH demos in one browser app (choose the page in the sidebar):
REM   Rewriting demo = app\rewrite_app.py
REM   Tutor          = tutor_conversation_Q044_no_book\frontend\tutor_app.py (tutor without the textbook)
REM Needs this folder's .venv (run setup_env.bat once) and Ollama with llama3.
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo The Python environment is missing. Run setup_env.bat once, then start this file again.
    pause
    exit /b 1
)
"%PY%" -m streamlit run app\combined_app.py %*
