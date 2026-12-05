$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$serviceRoot = [System.IO.Path]::GetFullPath((Join-Path $projectRoot 'outputs/local_llm'))
$pidFile = Join-Path $serviceRoot 'service.pid'
if (-not (Test-Path -LiteralPath $pidFile)) { Write-Output 'No project service PID recorded.'; return }
$servicePid = [int](Get-Content -LiteralPath $pidFile)
$process = Get-Process -Id $servicePid -ErrorAction SilentlyContinue
if (-not $process) { Write-Output 'Recorded process is no longer running.'; return }
$expectedPrefix = $serviceRoot + [System.IO.Path]::DirectorySeparatorChar
$actualPath = [System.IO.Path]::GetFullPath($process.Path)
if (-not $actualPath.StartsWith($expectedPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
    [System.IO.Path]::GetFileName($actualPath) -ne 'ollama.exe') {
    throw 'PID no longer belongs to this project runtime; refusing to stop it.'
}
Stop-Process -Id $servicePid
Write-Output "Stopped project local model service $servicePid."
