@echo off
setlocal
cd /d "%~dp0"

rem Keep ALL caches, temp files, and models on D: drive
set "TMP=%~dp0.cache\tmp"
set "TEMP=%~dp0.cache\tmp"
set "PIP_CACHE_DIR=%~dp0.cache\pip"
set "HF_HOME=%~dp0.cache\huggingface"
set "HUGGINGFACE_HUB_CACHE=%~dp0.cache\huggingface\hub"
set "TORCH_HOME=%~dp0.cache\torch"
set "WEBVIEW2_USER_DATA_FOLDER=%~dp0.cache\webview"
set "PYTHONUTF8=1"

start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0desktop.py"
