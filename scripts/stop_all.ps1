# Stop Phase 4 stack — leaves Minikube/Docker volumes intact.
[CmdletBinding()]
param([switch]$Hard)

# Kill the helper windows we launched (titled).
Get-Process powershell -ErrorAction SilentlyContinue | Where-Object {
    $_.MainWindowTitle -match "^(k8s pf:|ollama serve|FastAPI :8088|Agent runtime)"
} | Stop-Process -Force -ErrorAction SilentlyContinue

docker compose down

if ($Hard) {
    minikube stop
}

Write-Host "stopped."
