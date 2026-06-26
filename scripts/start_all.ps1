# Phase 4 — one-shot bring-up for the whole stack on Windows / PowerShell.
#
# This is a *guidance* script, not a daemon. It launches each long-running
# piece in its own PowerShell window so you can see logs side-by-side.
#
# Usage:
#   pwsh -File scripts/start_all.ps1
#   pwsh -File scripts/start_all.ps1 -SkipMinikube     # if already up

[CmdletBinding()]
param(
    [switch]$SkipMinikube,
    [switch]$SkipDocker,
    [switch]$SkipOllama
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

function Start-Window {
    param([string]$Title, [string]$Cmd)
    Write-Host "[start] $Title" -ForegroundColor Cyan
    Start-Process -FilePath "powershell.exe" -ArgumentList @(
        "-NoExit", "-Command",
        "`$Host.UI.RawUI.WindowTitle = '$Title'; Set-Location '$root'; $Cmd"
    )
}

# 1. Activate venv check ---------------------------------------------------
if (-not (Test-Path ".venv/Scripts/Activate.ps1")) {
    throw "No .venv found. Create one: python -m venv .venv ; .venv/Scripts/Activate.ps1 ; pip install -r requirements.txt"
}

# 2. Minikube --------------------------------------------------------------
if (-not $SkipMinikube) {
    Write-Host "[start] minikube" -ForegroundColor Cyan
    minikube status 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        minikube start --driver=docker --cpus=2 --memory=3072 --disk-size=10g
    } else {
        Write-Host "[skip ] minikube already running" -ForegroundColor Yellow
    }
    kubectl apply -f kubernetes/
}

# 3. Docker compose (Prometheus + Grafana) ---------------------------------
if (-not $SkipDocker) {
    docker compose up -d
}

# 4. Two port-forwards (workload + KSM) ------------------------------------
Start-Window "k8s pf: workload :30080→:8000" "kubectl -n sustaincloud port-forward svc/carbon-workload 30080:8000"
Start-Window "k8s pf: ksm :8080→:8080"        "kubectl -n sustaincloud port-forward svc/kube-state-metrics 8080:8080"

# 5. Ollama ---------------------------------------------------------------
if (-not $SkipOllama) {
    Start-Window "ollama serve" "ollama serve"
    Start-Sleep -Seconds 4
}

# 6. Agent runtime + API --------------------------------------------------
# IMPORTANT: the agent loop is started by the FastAPI lifespan IN THE SAME
# PROCESS as the /metrics endpoint. Running `python -m agent.main` in a
# separate window would update a DIFFERENT exporter singleton (the classic
# multi-process Prometheus bug) and metrics would appear stuck at 0.0.
# Configure the in-process loop via env vars below.
$agentEnv = "`$env:AGENT_BACKGROUND='true'; `$env:AGENT_INTERVAL_S='30'; `$env:AGENT_USE_LLM='true'; `$env:AGENT_DRY_RUN='true';"
Start-Window "SustainSched FastAPI + Agent :8088" `
    ".venv/Scripts/Activate.ps1; $agentEnv uvicorn agent.api.server:app --host 0.0.0.0 --port 8088"

Write-Host ""
Write-Host "[done] Stack starting. Open:"
Write-Host "  Prometheus  : http://localhost:9090/targets"
Write-Host "  Grafana     : http://localhost:3000 (admin/admin)"
Write-Host "  FastAPI     : http://localhost:8088/health"
Write-Host "  Validation  : python -m scripts.validate_phase4"
