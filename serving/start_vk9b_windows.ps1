$ErrorActionPreference = "Stop"

# Start a Windows-side Vulkan llama-server and its outbound bridge to WSL.
# Required:
#   LLAMA_SERVER_EXE  path to llama-server.exe (Vulkan build)
#   VK9B_MODEL_GGUF   path to quantized base model GGUF
# Optional:
#   VK9B_LORA_GGUF    path to GGUF LoRA adapter
#   PYTHON_EXE        python.exe used for the bridge (default: python)

$root = $PSScriptRoot
$exe = $env:LLAMA_SERVER_EXE
$model = $env:VK9B_MODEL_GGUF
$lora = $env:VK9B_LORA_GGUF
$python = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { "python" }

if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { throw "Set LLAMA_SERVER_EXE to a valid llama-server.exe path." }
if (-not $model -or -not (Test-Path -LiteralPath $model)) { throw "Set VK9B_MODEL_GGUF to a valid GGUF model path." }

$bridge = Join-Path $root "vk9b_win_bridge.py"
$logDir = Join-Path $root "logs"
$stateDir = Join-Path $root "state"
New-Item -ItemType Directory -Force -Path $logDir, $stateDir | Out-Null

# Stop a previous bridge started from this directory.
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.CommandLine -like "*$bridge*" } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

# Stop an existing server on the same port.
Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.CommandLine -like "*--port 8776*" } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 800

$outLog = Join-Path $logDir "vk9b_serve.log"
$errLog = Join-Path $logDir "vk9b_serve.log.err"
Remove-Item $outLog, $errLog -Force -ErrorAction SilentlyContinue

# Avoid PowerShell JSON quoting issues by using the dedicated reasoning flag.
Remove-Item Env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS -ErrorAction SilentlyContinue

$llamaArgs = @(
  "-m", $model,
  "--host", "127.0.0.1",
  "--port", "8776",
  "-c", "16384",
  "-ngl", "99",
  "-t", "12",
  "-np", "1",
  "-fa", "on",
  "--reasoning", "off"
)
if ($lora) {
  if (-not (Test-Path -LiteralPath $lora)) { throw "VK9B_LORA_GGUF set but file not found: $lora" }
  $llamaArgs += @("--lora", $lora)
}

$p = Start-Process -FilePath $exe -ArgumentList $llamaArgs -WorkingDirectory (Split-Path $exe) `
  -RedirectStandardOutput $outLog -RedirectStandardError $errLog -WindowStyle Hidden -PassThru
Set-Content -Path (Join-Path $stateDir "vk9b_server.pid") -Value $p.Id -Encoding ASCII

$ready = $false
for ($i = 0; $i -lt 90; $i++) {
  Start-Sleep -Seconds 1
  if ($p.HasExited) { break }
  try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:8776/health" -TimeoutSec 2
    if ($h.status -eq "ok") { $ready = $true; break }
  } catch { }
}
if (-not $ready) {
  $tail = ""
  if (Test-Path -LiteralPath $errLog) { $tail = (Get-Content -LiteralPath $errLog -Tail 30 -ErrorAction SilentlyContinue) -join "`n" }
  throw "Vulkan llama-server failed to become ready. $tail"
}

$bOut = Join-Path $logDir "vk9b_win_bridge.log"
$bErr = Join-Path $logDir "vk9b_win_bridge.log.err"
Remove-Item $bOut, $bErr -Force -ErrorAction SilentlyContinue
$bp = Start-Process -FilePath $python -ArgumentList @("-u", $bridge) -WorkingDirectory $root `
  -RedirectStandardOutput $bOut -RedirectStandardError $bErr -WindowStyle Hidden -PassThru
Set-Content -Path (Join-Path $stateDir "vk9b_win_bridge.pid") -Value $bp.Id -Encoding ASCII
Start-Sleep -Seconds 1
Write-Output "VK9B_WIN_READY server_pid=$($p.Id) bridge_pid=$($bp.Id)"
