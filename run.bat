@echo off
setlocal
cd /d "D:\LocalClassNotes"

rem Keep ALL caches, temp files, and models on D: drive
set "TMP=D:\LocalClassNotes\.cache\tmp"
set "TEMP=D:\LocalClassNotes\.cache\tmp"
set "PIP_CACHE_DIR=D:\LocalClassNotes\.cache\pip"
set "HF_HOME=D:\LocalClassNotes\.cache\huggingface"
set "HUGGINGFACE_HUB_CACHE=D:\LocalClassNotes\.cache\huggingface\hub"
set "TORCH_HOME=D:\LocalClassNotes\.cache\torch"
set "WEBVIEW2_USER_DATA_FOLDER=D:\LocalClassNotes\.cache\webview"
set "PYTHONUTF8=1"

start "" "D:\LocalClassNotes\.venv\Scripts\pythonw.exe" "D:\LocalClassNotes\desktop.py"
