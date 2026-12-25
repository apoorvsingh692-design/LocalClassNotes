$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:TMP = Join-Path $Root ".cache\tmp"
$env:TEMP = $env:TMP
$env:PIP_CACHE_DIR = Join-Path $Root ".cache\pip"
$env:HF_HOME = Join-Path $Root ".cache\huggingface"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $Root ".cache\huggingface\hub"
$env:TORCH_HOME = Join-Path $Root ".cache\torch"
$env:WEBVIEW2_USER_DATA_FOLDER = Join-Path $Root ".cache\webview"
$env:PYTHONUTF8 = "1"

$pyw = Join-Path $Root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pyw)) {
  Write-Host "Creating virtual environment..."
  python -m venv (Join-Path $Root ".venv")
  & (Join-Path $Root ".venv\Scripts\python.exe") -m pip install -r (Join-Path $Root "requirements.txt")
}
Start-Process $pyw (Join-Path $Root "desktop.py")
