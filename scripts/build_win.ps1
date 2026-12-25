param(
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$CudaArch = "native",
    [string]$LlamaCppDir = "",
    [string]$BuildDir = "",
    [string]$OutDir = "",
    [string]$VcVars = "",
    [string]$CMakeExe = "",
    [string]$NinjaDir = "",
    [int]$Jobs = [Math]::Max(1, [Environment]::ProcessorCount),
    [switch]$Reconfigure
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

if (-not $LlamaCppDir) { $LlamaCppDir = Join-Path $Root "llama.cpp" }
if (-not $BuildDir)    { $BuildDir    = Join-Path $Root "build-win" }
if (-not $OutDir)      { $OutDir      = Join-Path $Root "win-bin" }

if (-not $CudaRoot) {
    $LocalCuda = Join-Path $Root "tools\cuda"
    if (Test-Path (Join-Path $LocalCuda "bin\nvcc.exe")) {
        $CudaRoot = $LocalCuda
    }
}
if (-not $CudaRoot -or -not (Test-Path (Join-Path $CudaRoot "bin\nvcc.exe"))) {
    throw "CUDA Toolkit not found. Set CUDA_PATH or pass -CudaRoot <path containing bin\nvcc.exe>."
}

if (-not (Test-Path (Join-Path $LlamaCppDir "CMakeLists.txt"))) {
    throw "llama.cpp source not found at $LlamaCppDir (clone ggml-org/llama.cpp at commit 1579b02 and apply patches\llama.cpp-neutrino2-cuda.patch)."
}

if (-not $VcVars) {
    $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $VsWhere) {
        $VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($VsPath) {
            $Candidate = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $Candidate) { $VcVars = $Candidate }
        }
    }
    if (-not $VcVars) {
        $Editions = @("BuildTools", "Community", "Professional", "Enterprise")
        foreach ($Ed in $Editions) {
            $Candidate = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\$Ed\VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $Candidate) {
                $VcVars = $Candidate
                break
            }
            $Candidate64 = "${env:ProgramFiles}\Microsoft Visual Studio\2022\$Ed\VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $Candidate64) {
                $VcVars = $Candidate64
                break
            }
        }
    }
}
if (-not $VcVars -or -not (Test-Path $VcVars)) {
    throw "MSVC vcvars64.bat not found. Install Visual Studio 2022 Build Tools (C++ workload) or pass -VcVars <path>."
}

if (-not $CMakeExe) {
    $Cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($Cmd) {
        $CMakeExe = $Cmd.Source
    } elseif (Test-Path "${env:ProgramFiles}\CMake\bin\cmake.exe") {
        $CMakeExe = "${env:ProgramFiles}\CMake\bin\cmake.exe"
    }
}
if (-not $CMakeExe -or -not (Test-Path $CMakeExe)) {
    throw "cmake.exe not found. Add CMake to PATH or pass -CMakeExe <path>."
}

if (-not $NinjaDir) {
    $NinjaCmd = Get-Command ninja -ErrorAction SilentlyContinue
    if ($NinjaCmd) {
        $NinjaDir = Split-Path -Parent $NinjaCmd.Source
    } else {
        $VsRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $VcVars)))
        $BundledNinja = Join-Path $VsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
        if (Test-Path (Join-Path $BundledNinja "ninja.exe")) {
            $NinjaDir = $BundledNinja
        }
    }
}

$CudaRootSlash = $CudaRoot -replace '\\', '/'
$ConfigureCmd = ""
if ($Reconfigure -or -not (Test-Path (Join-Path $BuildDir "build.ninja"))) {
    $ConfigureCmd = "`"$CMakeExe`" -S `"$LlamaCppDir`" -B `"$BuildDir`" -G Ninja " +
        "-DCMAKE_BUILD_TYPE=Release " +
        "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CudaArch -DGGML_CUDA_GRAPHS=ON " +
        "-DCUDAToolkit_ROOT=`"$CudaRootSlash`" " +
        "-DCMAKE_CUDA_COMPILER=`"$CudaRootSlash/bin/nvcc.exe`" " +
        "-DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF || exit /b 1`r`n"
}

$PathPrefix = if ($NinjaDir) { "%CUDA_PATH%\bin;$NinjaDir;%PATH%" } else { "%CUDA_PATH%\bin;%PATH%" }

$Bat = @"
@echo off
call "$VcVars" || exit /b 1
set "CUDA_PATH=$CudaRoot"
set "PATH=$PathPrefix"
$ConfigureCmd"$CMakeExe" --build "$BuildDir" --target test-basin-kv test-backend-ops llama-server llama-cli llama-bench -j $Jobs || exit /b 1
if not exist "$OutDir" mkdir "$OutDir"
copy /Y "$BuildDir\bin\*.exe" "$OutDir\" >nul || exit /b 1
copy /Y "$BuildDir\bin\*.dll" "$OutDir\" >nul || exit /b 1
copy /Y "%CUDA_PATH%\bin\cudart64_*.dll" "$OutDir\" >nul || exit /b 1
copy /Y "%CUDA_PATH%\bin\cublas64_*.dll" "$OutDir\" >nul || exit /b 1
copy /Y "%CUDA_PATH%\bin\cublasLt64_*.dll" "$OutDir\" >nul || exit /b 1
"@

$TmpBat = Join-Path ([System.IO.Path]::GetTempPath()) ("neutrino2_cuda_build_" + [System.Guid]::NewGuid().ToString("N") + ".bat")
[System.IO.File]::WriteAllText($TmpBat, $Bat, [System.Text.Encoding]::ASCII)
try {
    cmd.exe /c "`"$TmpBat`""
    if ($LASTEXITCODE -ne 0) {
        throw "Windows native build failed with exit code $LASTEXITCODE"
    }
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $TmpBat
}

Write-Host "[neutrino2-cuda] Windows native build completed -> $OutDir"
