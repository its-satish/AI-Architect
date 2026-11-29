# ArchDiagram AI - one-time setup for Windows (needs internet only this once)
param([switch]$SkipOllama)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
Write-Host ""
Write-Host "ArchDiagram AI setup (Milestone 3)" -ForegroundColor Cyan
Write-Host "-----------------------------------"

# 1. Find Python 3.10+
$python = $null
foreach ($cand in @("py -3.12", "py -3.11", "py -3.10", "py -3", "python")) {
    try {
        $parts = $cand.Split(" ")
        $exe = $parts[0]; $args0 = @(); if ($parts.Length -gt 1) { $args0 = $parts[1..($parts.Length-1)] }
        $ver = & $exe @args0 -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver) {
            $maj, $min = $ver.Split(".")
            if ([int]$maj -eq 3 -and [int]$min -ge 10) { $python = $cand; break }
        }
    } catch { }
}
if (-not $python) {
    Write-Host "Python 3.10 or newer was not found." -ForegroundColor Red
    Write-Host "Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run setup again."
    exit 1
}
Write-Host "Using Python: $python ($ver)"

# 2. Virtual environment + packages
$parts = $python.Split(" "); $exe = $parts[0]; $args0 = @(); if ($parts.Length -gt 1) { $args0 = $parts[1..($parts.Length-1)] }
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment in .venv ..."
    & $exe @args0 -m venv .venv
}
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
Write-Host "Installing packages (one time) ..."
& $venvPy -m pip install --upgrade pip --quiet
& $venvPy -m pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) { Write-Host "Package install failed - check your internet connection and run setup again." -ForegroundColor Red; exit 1 }

# 2b. PyTorch (CPU build, ~200 MB) for the exact torch.fx path of "From code"
$hasTorch = $false
try { & $venvPy -c "import torch" 2>$null; $hasTorch = ($LASTEXITCODE -eq 0) } catch { }
if ($hasTorch) { Write-Host "PyTorch found." -ForegroundColor Green }
else {
    Write-Host "Installing PyTorch (CPU build, for 'From code' tracing; one time) ..."
    & $venvPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
    if ($LASTEXITCODE -ne 0) { Write-Host "PyTorch install failed; 'From code' will use the LLM draft only." -ForegroundColor Yellow }
}

# 3. Fonts
$tnr = Join-Path $env:WINDIR "Fonts\timesbd.ttf"
if (Test-Path $tnr) { Write-Host "Times New Roman Bold found." -ForegroundColor Green }
else { Write-Host "Times New Roman Bold not found; the bundled Liberation Serif (same metrics) will be used." -ForegroundColor Yellow }

# 4. Ollama + Creator model (optional: without it the keyword rules are used)
function Find-Ollama {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $p = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $p) { return $p }
    return $null
}
if ($SkipOllama) {
    Write-Host "Skipping Ollama (-SkipOllama). The Creator will use keyword rules." -ForegroundColor Yellow
} else {
    $ollama = Find-Ollama
    if (-not $ollama) {
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Host "Installing Ollama with winget (one time) ..."
            & winget install --id Ollama.Ollama -e --silent --accept-source-agreements --accept-package-agreements
            $ollama = Find-Ollama
        }
    }
    if (-not $ollama) {
        Write-Host "Ollama is not installed. Get it from https://ollama.com/download/windows and run setup again" -ForegroundColor Yellow
        Write-Host "(the app works without it; shapes then come from keyword rules only)." -ForegroundColor Yellow
    } else {
        Write-Host "Ollama found: $ollama" -ForegroundColor Green
        $model = (& $venvPy -c "from archdiag.llm import DEFAULT_MODEL; print(DEFAULT_MODEL)").Trim()
        & $venvPy -c "import sys; from archdiag import llm; sys.exit(0 if llm.ensure_running(20) else 1)"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Could not start Ollama; start it from the Start menu and run setup again." -ForegroundColor Yellow
        } else {
            & $venvPy -c "import sys; from archdiag import llm; s = llm.status(); sys.exit(0 if llm.has_model('$model', s['models']) else 1)"
            if ($LASTEXITCODE -ne 0) {
                Write-Host "Downloading the Creator model $model (about 5 GB, one time) ..."
                & $ollama pull $model
                if ($LASTEXITCODE -ne 0) { Write-Host "Model download failed; run setup again later." -ForegroundColor Yellow }
            } else {
                Write-Host "Creator model $model is installed." -ForegroundColor Green
            }
        }
        $gpu = $null
        try { $gpu = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader } catch { }
        if ($gpu) { Write-Host "GPU: $gpu" } else { Write-Host "No NVIDIA GPU detected; the model will run on the CPU (slower)." -ForegroundColor Yellow }
    }
}

# 5. Self-test
Write-Host "Running self-test ..."
& $venvPy -m pytest -q tests
if ($LASTEXITCODE -ne 0) { Write-Host "Self-test failed. Please send the output above." -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "Setup complete. Double-click start.bat to open ArchDiagram AI." -ForegroundColor Green
Write-Host "Everything now runs offline, including the local LLM."
