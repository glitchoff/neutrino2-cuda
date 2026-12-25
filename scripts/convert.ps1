param(
    [string]$Weights = "",
    [string]$DraftWeights = "",
    [string]$OutPacked = "",
    [string]$OutDraft = "",
    [string]$LlamaCppDir = "",
    [string]$FermionPath = "",
    [switch]$VerifyOnly,
    [switch]$IncludeDraft
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Converter = Join-Path $Root "convert_neutrino2_to_gguf.py"

if (-not $Weights)      { $Weights      = Join-Path $Root "models\neutrino-2-server.weights" }
if (-not $DraftWeights) { $DraftWeights = Join-Path $Root "models\neutrino-2-draft-server.weights" }
if (-not $OutPacked)    { $OutPacked    = Join-Path $Root "models\neutrino-2-packed.gguf" }
if (-not $OutDraft)     { $OutDraft     = Join-Path $Root "models\neutrino-2-draft.gguf" }
if (-not $LlamaCppDir)  { $LlamaCppDir  = Join-Path $Root "llama.cpp" }

if (-not (Test-Path $Converter)) {
    throw "Missing converter script: $Converter"
}
if (-not (Test-Path $Weights)) {
    throw "Missing weights: $Weights"
}

$PyPaths = @()
if ($env:PYTHONPATH) {
    $PyPaths += $env:PYTHONPATH
}
$GgufPy = Join-Path $LlamaCppDir "gguf-py"
if (Test-Path $GgufPy) {
    $PyPaths += $GgufPy
}
if ($FermionPath) {
    if (-not (Test-Path $FermionPath)) {
        throw "Specified -FermionPath does not exist: $FermionPath"
    }
    $PyPaths += $FermionPath
}
if ($PyPaths.Count -gt 0) {
    $env:PYTHONPATH = $PyPaths -join ";"
}

$OutDir = Split-Path -Parent $OutPacked
if ($OutDir -and -not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

if ($VerifyOnly) {
    python -u $Converter $Weights --verify
    exit $LASTEXITCODE
}

Write-Host "=== Verifying decoders ==="
python -u $Converter $Weights --verify
if ($LASTEXITCODE -ne 0) { throw "Verification failed" }

Write-Host "=== Converting main packed GGUF ==="
python -u $Converter $Weights --mode packed --out $OutPacked
if ($LASTEXITCODE -ne 0) { throw "Main conversion failed" }

if ($IncludeDraft) {
    if (-not (Test-Path $DraftWeights)) {
        throw "Missing draft weights: $DraftWeights"
    }
    $DraftOutDir = Split-Path -Parent $OutDraft
    if ($DraftOutDir -and -not (Test-Path $DraftOutDir)) {
        New-Item -ItemType Directory -Force -Path $DraftOutDir | Out-Null
    }
    Write-Host "=== Converting draft head GGUF ==="
    python -u $Converter $Weights --draft $DraftWeights --out $OutDraft
    if ($LASTEXITCODE -ne 0) { throw "Draft conversion failed" }
}

Write-Host "Done."
