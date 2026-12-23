$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
Write-Host "============================================"
Write-Host " DeepSearch - Week 10 Web Search Agent"
Write-Host "============================================"
try {
    python -c "import flask, requests, bs4" 2>$null
    if ($LASTEXITCODE -ne 0) { throw "missing dependencies" }
}
catch {
    Write-Host "[1/2] Installing Python dependencies..."
    python -m pip install -r requirements.txt
}
Write-Host "[2/2] Starting http://127.0.0.1:8000"
Write-Host "Press Ctrl+C to stop."
python app.py
