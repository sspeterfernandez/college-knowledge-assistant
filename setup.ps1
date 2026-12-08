
$ErrorActionPreference = "Stop"

Write-Host "======================================" -ForegroundColor Cyan
Write-Host " College Knowledge Assistant Setup"
Write-Host "======================================" -ForegroundColor Cyan

# Check Python
Write-Host "`nChecking Python..." -ForegroundColor Yellow

py -3.12 --version

if ($LASTEXITCODE -ne 0) {
    throw "Python 3.12 is required. Please install it first."
}

# Check Ollama
Write-Host "`nChecking Ollama..." -ForegroundColor Yellow

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw "Ollama is not installed. Download it from https://ollama.com/download"
}

# Create virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "`nCreating virtual environment..." -ForegroundColor Yellow
    py -3.12 -m venv .venv
}

# Install dependencies
Write-Host "`nInstalling Python dependencies..." -ForegroundColor Yellow

& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed."
}

# Check whether the model is available
Write-Host "`nChecking Qwen model..." -ForegroundColor Yellow

$models = ollama list

if ($models -notmatch "qwen3.5:4b") {
    Write-Host "Downloading Qwen 3.5 4B..." -ForegroundColor Yellow
    ollama pull qwen3.5:4b
}

Write-Host "`n======================================" -ForegroundColor Green
Write-Host " Setup completed successfully!"
Write-Host "======================================" -ForegroundColor Green

Write-Host "`nTo launch the application, run:"
Write-Host ".\.venv\Scripts\python.exe -m streamlit run app.py" -ForegroundColor Cyan
