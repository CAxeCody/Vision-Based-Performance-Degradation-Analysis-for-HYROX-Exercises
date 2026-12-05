param([string]$RuntimeVersion = 'v0.40.16')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$serviceRoot = Join-Path $projectRoot 'outputs/local_llm'
$runtimeExe = Join-Path $serviceRoot "$RuntimeVersion/ollama.exe"
if (-not (Test-Path -LiteralPath $runtimeExe)) {
    throw "Portable runtime absent: $runtimeExe. See docs/LOCAL_MODEL_FEEDBACK.md."
}
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_MODELS = Join-Path $serviceRoot 'models'
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_CONTEXT_LENGTH = '16384'
$env:OLLAMA_KEEP_ALIVE = '5m'
try {
    $existing = Invoke-RestMethod 'http://127.0.0.1:11434/api/version' -TimeoutSec 2
    Write-Output "Existing local service: $($existing.version). No second service started."
    return
} catch { }
$stamp = Get-Date -Format 'yyyyMMddTHHmmss'
$process = Start-Process -FilePath $runtimeExe -ArgumentList 'serve' -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $serviceRoot "serve-$stamp.stdout.log") `
    -RedirectStandardError (Join-Path $serviceRoot "serve-$stamp.stderr.log")
$process.Id | Set-Content -LiteralPath (Join-Path $serviceRoot 'service.pid')
Write-Output "Started local Ollama process $($process.Id) at http://127.0.0.1:11434 (no startup registration)."
