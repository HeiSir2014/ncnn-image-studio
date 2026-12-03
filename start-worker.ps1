# Start a GPU Worker connecting outbound via WebSocket to a Gateway server
$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$serverDir = Join-Path $scriptDir "server"
$envFile = Join-Path $serverDir ".env.worker"

if (Test-Path $envFile) {
  Get-Content $envFile | ForEach-Object {
    $line = $_.Trim()
    if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
      $idx = $line.IndexOf("=")
      $k = $line.Substring(0, $idx).Trim()
      $v = $line.Substring($idx + 1).Trim()
      if (-not [Environment]::GetEnvironmentVariable($k, "Process")) {
        [Environment]::SetEnvironmentVariable($k, $v, "Process")
      }
    }
  }
}

if (-not $env:QI_ROLE) {
  [Environment]::SetEnvironmentVariable("QI_ROLE", "worker", "Process")
}

if (-not $env:QI_GATEWAY_URL) {
  Write-Error "QI_GATEWAY_URL is not set. Configure it in server\.env.worker (e.g. QI_GATEWAY_URL=wss://your-gateway.example.com/ws/worker)."
  exit 1
}

Set-Location $serverDir
Write-Host "[worker] Connecting to $($env:QI_GATEWAY_URL) as $($env:QI_WORKER_ID)..." -ForegroundColor Cyan
bun run src/index.ts
