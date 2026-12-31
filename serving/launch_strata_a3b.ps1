param(
    [string]$StrataCmd = $env:STRATA_CMD,
    [string]$ModelPath = $env:STRATA_MODEL_PATH,
    [string]$CustomLabel = "local-qwen4-35b-a3b-iq2-xxs",
    [string]$Context = "8k",
    [int]$Port = 8899,
    [string]$Backend = "amd",
    [string]$ApiKeyEnv = "STRATA_API_KEY",
    [switch]$NoApiKey
)

$ErrorActionPreference = "Stop"

if (-not $StrataCmd -or -not (Test-Path -LiteralPath $StrataCmd)) {
    throw "Set STRATA_CMD to the Strata CLI path (strata.cmd), or install Strata Terminal first."
}
if (-not $ModelPath -or -not (Test-Path -LiteralPath $ModelPath)) {
    throw "Set STRATA_MODEL_PATH to a local GGUF shard directory or GGUF file."
}

if ($NoApiKey) {
    Write-Warning "No API key requested. Use only on loopback (access local) for temporary local tests."
    $authArgs = @("--no-api-key")
} elseif ($env:STRATA_API_KEY) {
    $authArgs = @("--api-key-env", "STRATA_API_KEY")
} else {
    throw "Set the STRATA_API_KEY environment variable, or pass -NoApiKey for a loopback-only local test."
}

$args = @(
    "launch",
    "--model-path", $ModelPath,
    "--custom-label", $CustomLabel,
    "--context", $Context,
    "--port", "$Port",
    "--backend", $Backend,
    "--access", "local",
    "--vision", "off",
    "--thinking", "off",
    "--drafting", "off",
    "--mtp", "off",
    "--tune", "skip",
    "--yes",
    "--no-tui"
) + $authArgs

& $StrataCmd @args
if ($LASTEXITCODE -ne 0) {
    throw "Strata launch failed with exit code $LASTEXITCODE"
}
