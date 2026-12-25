param(
    [int]$ContextSize = 65536,
    [ValidateSet("q8_0", "q4_0")]
    [string]$KvType = "q8_0",
    [int]$BasinKV = 8192,
    [int]$BasinKVRefresh = 16,
    [int]$Port = 8090,
    [int]$ReasoningBudget = 2048,
    [switch]$Draft,
    [int]$DraftMax = 3,
    [switch]$UseWsl,
    [string]$ServerExe = "",
    [string]$Model = "",
    [string]$DraftModel = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

if ($UseWsl) {
    $RootSlash = $Root -replace '\\', '/'
    $WslRoot = (wsl -- wslpath -a "$RootSlash").Trim()
    if (-not $WslRoot -or $LASTEXITCODE -ne 0) {
        throw "Failed to convert Windows path to WSL path via wslpath: $Root"
    }
    $WslBin = "$WslRoot/bin"
    $WslModel = if ($Model) { (wsl -- wslpath -a ($Model -replace '\\', '/')).Trim() } else { "$WslRoot/models/neutrino-2-packed.gguf" }
    $ExtraArgs = ""
    if ($Draft) {
        $WslDraft = if ($DraftModel) { (wsl -- wslpath -a ($DraftModel -replace '\\', '/')).Trim() } else { "$WslRoot/models/neutrino-2-draft.gguf" }
        $ExtraArgs = "-md '$WslDraft' -ngld 99 --spec-type ngram-mod,draft-dspark --spec-draft-n-max $DraftMax --spec-draft-n-ubatch 128"
        Write-Host "[neutrino2-cuda] WSL2 Draft Head enabled (n-max=$DraftMax)."
    }
    $Cmd = "export LD_LIBRARY_PATH='$WslBin'; exec '$WslBin/llama-server' " +
           "-m '$WslModel' " +
           "-ngl 99 -fit off -ot 'token_embd\.weight=CPU' " +
           "-fa on -ctk $KvType -ctv $KvType " +
           "-b 512 -ub 256 -c $ContextSize -np 1 -cram 256 " +
           "--temp 0.6 --top-p 0.95 --reasoning-budget $ReasoningBudget " +
           "$ExtraArgs --host 127.0.0.1 --port $Port"
    Write-Host "[neutrino2-cuda] Starting WSL2 CUDA server on http://127.0.0.1:$Port (ctx=$ContextSize, kv=$KvType)..."
    wsl -- bash -c $Cmd
    exit $LASTEXITCODE
}

if (-not $ServerExe)  { $ServerExe  = Join-Path $Root "win-bin\llama-server.exe" }
if (-not $Model)      { $Model      = Join-Path $Root "models\neutrino-2-packed.gguf" }
if (-not $DraftModel) { $DraftModel = Join-Path $Root "models\neutrino-2-draft.gguf" }

if (-not (Test-Path $ServerExe)) {
    throw "llama-server.exe not found at $ServerExe (run scripts\build_win.ps1 first)"
}
if (-not (Test-Path $Model)) {
    throw "Model GGUF not found at $Model (run scripts\convert.ps1 first)"
}

$ServerArgs = @(
    "-m", $Model,
    "-ngl", "99",
    "-ot", "token_embd\.weight=CPU",
    "-fa", "1",
    "-ctk", $KvType,
    "-ctv", $KvType,
    "-b", "512",
    "-ub", "256",
    "-c", "$ContextSize",
    "-np", "1",
    "--load-mode", "dio",
    "--basin-kv", "$BasinKV",
    "--basin-kv-refresh", "$BasinKVRefresh",
    "--temp", "0.6",
    "--top-p", "0.95",
    "--reasoning-budget", "$ReasoningBudget",
    "--host", "127.0.0.1",
    "--port", "$Port"
)

if ($Draft) {
    if (-not (Test-Path $DraftModel)) {
        throw "Draft model GGUF not found at $DraftModel (run scripts\convert.ps1 -IncludeDraft first)"
    }
    if ($KvType -eq "q8_0" -and $BasinKV -ge 8192) {
        Write-Warning "Draft + BasinKV W=$BasinKV + q8_0 uses ~5,960 MiB VRAM (only ~35 MiB free on 6 GB GPU). Consider -KvType q4_0 or -BasinKV 4096."
    }
    $ServerArgs += @("-md", $DraftModel, "--spec-draft-n-max", "$DraftMax")
    Write-Host "[neutrino2-cuda] Draft Head enabled (n-max=$DraftMax)."
}

Write-Host "[neutrino2-cuda] Starting Windows native CUDA server on http://127.0.0.1:$Port (ctx=$ContextSize, kv=$KvType, basin_kv=$BasinKV, load=dio)..."
Write-Host "[neutrino2-cuda] Press Ctrl+C to stop."
& $ServerExe @ServerArgs
