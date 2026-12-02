# Build arc-pearl-miner and arc-tune on Windows (MSVC + CMake + Rust cargo)
# Usage:
#   powershell -ExecutionPolicy Bypass -File build.ps1
#   powershell -ExecutionPolicy Bypass -File build.ps1 -SkipTests

param(
    [switch]$SkipTests,
    [string]$RustToolchain = ""
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$BuildDir = Join-Path $Root "build\win\cmake"

function Find-CMake {
    $cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -and (Test-Path $cmd.Source)) { return $cmd.Source }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $hits = @(& $vswhere -latest -products * -find "**/CMake/CMake/bin/cmake.exe" 2>$null)
        foreach ($h in $hits) { if ($h -and (Test-Path $h)) { return $h } }
    }
    foreach ($p in @(
        "${env:ProgramFiles}\CMake\bin\cmake.exe",
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    )) { if (Test-Path $p) { return $p } }
    throw "CMake not found. Install CMake or Visual Studio 2022 Build Tools."
}

function Find-CTest([string]$cmakeExe) {
    $dir = Split-Path -Parent $cmakeExe
    $ct = Join-Path $dir "ctest.exe"
    if (Test-Path $ct) { return $ct }
    $cmd = Get-Command ctest -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Ensure-Blake3 {
    $b3Dir = Join-Path $Root "third_party\blake3"
    if (Test-Path (Join-Path $b3Dir "blake3.c")) { return }
    Write-Host "=== Fetching BLAKE3 C implementation (pinned 1.8.2) ==="
    New-Item -ItemType Directory -Force -Path $b3Dir | Out-Null
    $b3Commit = "df610ddc3b93841ffc59a87e3da659a15910eb46"
    $baseUrl = "https://raw.githubusercontent.com/BLAKE3-team/BLAKE3/$b3Commit/c"
    foreach ($f in @("blake3.h","blake3_impl.h","blake3.c","blake3_dispatch.c","blake3_portable.c","blake3_sse2.c","blake3_sse41.c","blake3_avx2.c","blake3_avx512.c")) {
        Invoke-WebRequest -Uri "$baseUrl/$f" -OutFile (Join-Path $b3Dir $f) -UseBasicParsing
    }
}

function Ensure-OpenClHeaders {
    $hdrRoot = Join-Path $Root "third_party\opencl-headers"
    $pinCommit = "4ea6df132107e3b4b9407f903204b5522fdffcd6"
    if (Test-Path (Join-Path $hdrRoot "CL\cl.h")) {
        $cur = (& git -C $hdrRoot rev-parse HEAD 2>$null)
        if ($cur -eq $pinCommit) { return }
    }
    Write-Host "=== Fetching Khronos OpenCL-Headers (pinned $pinCommit) ==="
    if (Test-Path $hdrRoot) { Remove-Item -Recurse -Force $hdrRoot }
    New-Item -ItemType Directory -Force -Path $hdrRoot | Out-Null
    & git -C $hdrRoot init -q
    & git -C $hdrRoot remote add origin https://github.com/KhronosGroup/OpenCL-Headers.git
    & git -C $hdrRoot fetch --depth 1 origin $pinCommit
    if ($LASTEXITCODE -ne 0) { throw "Failed to fetch OpenCL-Headers at $pinCommit" }
    & git -C $hdrRoot checkout -q --detach FETCH_HEAD
    $cur = (& git -C $hdrRoot rev-parse HEAD 2>$null)
    if ($cur -ne $pinCommit) { throw "OpenCL-Headers SHA mismatch: expected $pinCommit, got $cur" }
}

function Ensure-IgclHeader {
    $igclHdr = Join-Path $Root "src\igcl\igcl_api.h"
    $expectedSha = "8A60349AC2C5CBBC24DCFD68529881C07BFF4CCC28327A4EA4221E807AF37C26"
    if (Test-Path $igclHdr) {
        $h = (Get-FileHash $igclHdr -Algorithm SHA256).Hash.ToUpperInvariant()
        if ($h -eq $expectedSha) { return }
        Write-Host "=== Existing src\igcl\igcl_api.h hash mismatch, re-fetching pinned commit ==="
    }
    Write-Host "=== Fetching Intel IGCL header (pinned 1db55c36, Intel SLA 10.07.21) ==="
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $igclHdr) | Out-Null
    $igclCommit = "1db55c364b15649427a71a05d950ab9c1eaf9a07"
    $uri = "https://raw.githubusercontent.com/intel/drivers.gpu.control-library/$igclCommit/include/igcl_api.h"
    Invoke-WebRequest -Uri $uri -OutFile $igclHdr -UseBasicParsing
    $actualSha = (Get-FileHash $igclHdr -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($actualSha -ne $expectedSha) {
        Remove-Item $igclHdr -Force -ErrorAction SilentlyContinue
        throw "IGCL header SHA-256 mismatch: expected $expectedSha, got $actualSha"
    }
}

function Select-RustToolchain {
    if ($RustToolchain) {
        $env:RUSTUP_TOOLCHAIN = $RustToolchain
        return
    }
    if ($env:RUSTUP_TOOLCHAIN) { return }
    $rustup = Get-Command rustup -ErrorAction SilentlyContinue
    if (-not $rustup) { return }
    $installed = & rustup toolchain list 2>$null
    foreach ($tc in $installed) {
        if ($tc -match '^(1\.(8[5-9]|9\d|\d{3})\.\d+[^\s]*)') {
            $env:RUSTUP_TOOLCHAIN = $Matches[1]
            Write-Host "=== Selected Rust toolchain: $($env:RUSTUP_TOOLCHAIN) ==="
            return
        }
    }
}

function Ensure-GemmstonePatch {
    $gemmDir = Join-Path $Root "src\onednn\third_party\gemmstone"
    $patchFile = Join-Path $Root "src\onednn\patches\xe2_arc_optimizations.patch"
    if (-not (Test-Path (Join-Path $gemmDir "generator\pieces\case5_blake3.cxx"))) { return }
    if (-not (Test-Path $patchFile)) { return }
    Push-Location $Root
    try {
        & git rev-parse --is-inside-work-tree 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            & git apply --ignore-whitespace --directory="src/onednn/third_party/gemmstone" --reverse --check $patchFile 2>$null
            if ($LASTEXITCODE -ne 0) {
                Write-Host "=== Applying Intel Arc Xe2 gemmstone optimizations patch ==="
                & git apply --ignore-whitespace --directory="src/onednn/third_party/gemmstone" $patchFile
                if ($LASTEXITCODE -ne 0) { throw "Failed to apply $patchFile" }
            }
        } else {
            Push-Location $gemmDir
            try {
                & git apply --ignore-whitespace --reverse --check $patchFile 2>$null
                if ($LASTEXITCODE -ne 0) {
                    Write-Host "=== Applying Intel Arc Xe2 gemmstone optimizations patch ==="
                    & git apply --ignore-whitespace $patchFile
                    if ($LASTEXITCODE -ne 0) { throw "Failed to apply $patchFile" }
                }
            } finally {
                Pop-Location
            }
        }
    } finally {
        Pop-Location
    }
}

$cmake = Find-CMake
Write-Host "=== CMake: $cmake ==="
Select-RustToolchain
Ensure-Blake3
Ensure-OpenClHeaders
Ensure-IgclHeader
Ensure-GemmstonePatch

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
& $cmake -S $Root -B $BuildDir -A x64 -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

& $cmake --build $BuildDir --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

$relDir = Join-Path $BuildDir "Release"
Copy-Item (Join-Path $relDir "arc-pearl-miner.exe") (Join-Path $Root "arc-pearl-miner.exe") -Force
if (Test-Path (Join-Path $relDir "arc-tune.exe")) {
    Copy-Item (Join-Path $relDir "arc-tune.exe") (Join-Path $Root "arc-tune.exe") -Force
}
$dstKernels = Join-Path $Root "kernels"
New-Item -ItemType Directory -Force -Path $dstKernels | Out-Null
Copy-Item (Join-Path $relDir "kernels\*.cl") $dstKernels -Force

if (-not $SkipTests) {
    $ctest = Find-CTest $cmake
    if ($ctest) {
        Write-Host "=== Running CTest ==="
        & $ctest --test-dir $BuildDir -C Release --output-on-failure
        if ($LASTEXITCODE -ne 0) { throw "CTest failed" }
    }
}

Write-Host "=== Build complete: $(Join-Path $Root 'arc-pearl-miner.exe') ==="
