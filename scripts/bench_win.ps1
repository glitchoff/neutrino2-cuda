param(
    [ValidateSet("q8_0", "q4_0")]
    [string]$KvType = "q8_0",
    [int]$Prompt = 512,
    [int]$Gen = 128,
    [int]$Reps = 2,
    [string]$BenchExe = "",
    [string]$Model = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

if (-not $BenchExe) { $BenchExe = Join-Path $Root "win-bin\llama-bench.exe" }
if (-not $Model)    { $Model    = Join-Path $Root "models\neutrino-2-packed.gguf" }

if (-not (Test-Path $BenchExe)) {
    throw "llama-bench.exe not found at $BenchExe (run scripts\build_win.ps1 first)"
}
if (-not (Test-Path $Model)) {
    throw "Model GGUF not found at $Model (run scripts\convert.ps1 first)"
}

& $BenchExe `
    -m $Model `
    -ot "token_embd\.weight=CPU" `
    -fa 1 `
    -ctk $KvType -ctv $KvType `
    -b 512 -ub 256 `
    -p $Prompt -n $Gen -r $Reps
