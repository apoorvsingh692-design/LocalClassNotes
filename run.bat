@echo off
setlocal
cd /d "%~dp0"

set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"

set "TMP=%ROOT%\.cache\tmp"
set "TEMP=%ROOT%\.cache\tmp"
set "PIP_CACHE_DIR=%ROOT%\.cache\pip"
set "HF_HOME=%ROOT%\.cache\huggingface"
set "HUGGINGFACE_HUB_CACHE=%ROOT%\.cache\huggingface\hub"
set "TORCH_HOME=%ROOT%\.cache\torch"
set "WEBVIEW2_USER_DATA_FOLDER=%ROOT%\.cache\webview"
set "PYTHONUTF8=1"

if not exist "%ROOT%\.venv\Scripts\pythonw.exe" (
  echo Creating virtual environment...
  python -m venv "%ROOT%\.venv"
  "%ROOT%\.venv\Scripts\python.exe" -m pip install -r "%ROOT%\requirements.txt"
)

start "" "%ROOT%\.venv\Scripts\pythonw.exe" "%ROOT%\desktop.py"
