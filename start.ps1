# Unified startup script for ncnn-image-studio (standalone / gateway / worker)
param(
  [ValidateSet("standalone", "gateway", "worker")]
  [string]$Role = "",
  [string]$EnvFile = ""
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$serverDir = Join-Path $scriptDir "server"

if (-not $EnvFile) {
  $EnvFile = if ($Role -eq "worker") { Join-Path $serverDir ".env.worker" } else { Join-Path $scriptDir ".env" }
}

if (Test-Path $EnvFile) {
  Get-Content $EnvFile | ForEach-Object {
    $line = $_.Trim()
    if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
      $idx = $line.IndexOf("=")
      $k = $line.Substring(0, $idx).Trim()
      $v = $line.Substring($idx + 1).Trim()
      if ($v.Length -ge 2 -and (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'")))) {
        $v = $v.Substring(1, $v.Length - 2)
      }
      if (-not [Environment]::GetEnvironmentVariable($k, "Process")) {
        [Environment]::SetEnvironmentVariable($k, $v, "Process")
      }
    }
  }
}

if ($Role) {
  [Environment]::SetEnvironmentVariable("QI_ROLE", $Role, "Process")
}

$activeRole = if ($env:QI_ROLE) { $env:QI_ROLE.ToLower() } else { "standalone" }

if (-not (Get-Command bun -ErrorAction SilentlyContinue)) {
  Write-Error "Bun is required (>= 1.1). Install from https://bun.sh/"
  exit 1
}

Set-Location $serverDir

if (-not (Test-Path (Join-Path $serverDir "node_modules"))) {
  Write-Host "[studio] Installing server dependencies..." -ForegroundColor Cyan
  bun install
}

if ($activeRole -ne "gateway") {
  $addonPath = Join-Path $serverDir "native\qwenimage_native.node"
  $dllBin = Join-Path $scriptDir "bin\qwenimage_c.dll"
  $dllBuild = Join-Path $scriptDir "qwenimage-ncnn-vulkan\build\Release\qwenimage_c.dll"
  $modelBase = Join-Path $scriptDir "models\qwenimage21-q4-base-4step\transformer\blocks.ncnn.bin"
  $modelTurbo = Join-Path $scriptDir "models\qwenimage21-q4-turbo\transformer\blocks.ncnn.bin"

  if (-not (Test-Path $addonPath) -or ((-not (Test-Path $dllBin)) -and (-not (Test-Path $dllBuild))) -or ((-not (Test-Path $modelBase)) -and (-not (Test-Path $modelTurbo)))) {
    Write-Host "[studio] Missing prebuilt binaries or models. Running 'bun run setup --role $activeRole'..." -ForegroundColor Yellow
    bun run setup -- --role $activeRole
  }
}

Write-Host "[studio] Starting ncnn-image-studio (role=$activeRole)..." -ForegroundColor Cyan
bun run src/index.ts
