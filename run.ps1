$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    python -m venv (Join-Path $PSScriptRoot ".venv")
}

if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot ".env"))) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot ".env.example") -Destination (Join-Path $PSScriptRoot ".env")
}

& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Could not update pip." }
& $python -m pip install -e .
if ($LASTEXITCODE -ne 0) { throw "Could not install project dependencies." }

Write-Host "Starting Hybrid RAG at http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "The first start may download the local embedding and reranker models." -ForegroundColor Gray
& $python -m uvicorn rag_app.main:app --host 127.0.0.1 --port 8000
