$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv-indic\Scripts\python.exe'
$hostAddress = '127.0.0.1'
$port = 4173
$url = "http://${hostAddress}:$port"

if (-not (Test-Path -LiteralPath $python)) {
  throw "The OCR Python environment was not found at $python. Create .venv-indic first; see README.md."
}

$listeners = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
$backendProcesses = @(
  Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and
    $_.CommandLine -match '(?i)(-m\s+uvicorn\s+backend\.app\.main:app|uvicorn(?:\.exe)?\s+backend\.app\.main:app)' -and
    $_.CommandLine -match "(?i)--port\s+$port(?:\s|$)"
  }
)
if ($backendProcesses.Count -gt 0) {
  $pids = ($backendProcesses | ForEach-Object { $_.ProcessId }) -join ', '
  Write-Host "The Card Extractor backend is already running at $url (PID $pids)."
  Write-Host "Reuse this server; starting another on port $port would cause WinError 10048. Check OCR readiness at $url/api/health."
  exit 0
}

if ($listeners.Count -gt 0) {
  $owners = @($listeners | Select-Object -ExpandProperty OwningProcess -Unique)
  foreach ($ownerId in $owners) {
    $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerId" -ErrorAction SilentlyContinue
    if ($processInfo.CommandLine -match '(?i)(-m\s+uvicorn\s+backend\.app\.main:app|uvicorn(?:\.exe)?\s+backend\.app\.main:app)') {
      Write-Host "The Card Extractor backend is already running at $url (PID $ownerId)."
      Write-Host "Reuse this server; starting another on port $port would cause WinError 10048. Check OCR readiness at $url/api/health."
      exit 0
    }
  }

  try {
    $health = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 3 -ErrorAction Stop
    if ($health.engine -eq 'bodhan-ai/indic-ocr only' -and $health.mode -eq 'indic-ocr-vllm-cpu') {
      Write-Host "The Card Extractor backend is already running at $url."
      Write-Host "OCR status: $($health.status). Keep using the existing server; starting another on port $port would cause WinError 10048."
      exit 0
    }
  } catch {
    # The port is occupied, but it did not answer as this application's API.
  }

  $ownerText = foreach ($ownerId in $owners) {
    if ($ownerId -eq 0) {
      "Windows TCP stack (PID 0)"
      continue
    }
    $process = Get-Process -Id $ownerId -ErrorAction SilentlyContinue
    if ($process) { "$($process.ProcessName) (PID $ownerId)" } else { "PID $ownerId" }
  }
  if ($owners -contains 0) {
    throw "Windows still reports port $port as occupied after the server process closed. Wait briefly for the stale local socket to clear, then run scripts\start-backend.ps1 again."
  }
  throw "Port $port is already in use by $($ownerText -join ', '), and it is not this Card Extractor backend. Close that app or choose a different API port before starting."
}

Write-Host "Starting the Card Extractor backend at $url. Press Ctrl+C to stop it."
Push-Location $projectRoot
try {
  & $python -m uvicorn backend.app.main:app --host $hostAddress --port $port
  if ($LASTEXITCODE -ne 0) {
    throw "Uvicorn exited with code $LASTEXITCODE. If it reports WinError 10048, another process took port $port while startup was beginning."
  }
} finally {
  Pop-Location
}
