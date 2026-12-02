@echo off
setlocal EnableDelayedExpansion

cd /d "%~dp0"

REM Vendors nGEN and gemmstone (with the Case 5 extensions) from a pinned commit of oneDNN:
REM   third_party\ngen       <- third_party\ngen
REM   third_party\gemmstone  <- src\gpu\intel\gemm\jit\{include,generator,selector,gemmstone_config.hpp}
REM (both under src\onednn). Source: ONEDNN_SRC (a local checkout), else a shallow fetch of ONEDNN_REPO
REM pinned strictly to ONEDNN_COMMIT in the repo root's third_party\onednn-src.
REM   prepare_onednn_deps.bat          use third_party\onednn-src if pinned commit matches (fetch otherwise)
REM   prepare_onednn_deps.bat refresh  re-fetch ONEDNN_COMMIT
REM CMake runs this script at configure time.
if not defined ONEDNN_REPO set "ONEDNN_REPO=https://github.com/1640675651/oneDNN.git"
if not defined ONEDNN_COMMIT set "ONEDNN_COMMIT=cc2d97870f862f59887b601ea7c454b1b252443b"
set "ONEDNN_FETCH_DIR=..\..\third_party\onednn-src"
set "FETCH_STAMP=..\..\third_party\.case5_onednn_ref"
set "NGEN_DEST=third_party\ngen"
set "GEMMSTONE_DEST=third_party\gemmstone"
set "REFRESH=0"
if /I "%~1"=="refresh" set "REFRESH=1"

if defined ONEDNN_SRC (
    set "ONEDNN_ROOT=!ONEDNN_SRC!"
) else (
    call :fetch_onednn
    if errorlevel 1 exit /b 1
    set "ONEDNN_ROOT=!ONEDNN_FETCH_DIR!"
)

call :validate_onednn_root "!ONEDNN_ROOT!"
if errorlevel 1 (
    echo oneDNN tree at !ONEDNN_ROOT! is missing required nGEN / gemmstone / Case 5 sources.
    echo   expected: third_party\ngen\ngen.hpp
    echo             src\gpu\intel\gemm\jit\gemmstone_config.hpp
    echo             src\gpu\intel\gemm\jit\generator\pieces\case5_tile_xor.cxx
    echo   ONEDNN_REPO=!ONEDNN_REPO! ONEDNN_COMMIT=!ONEDNN_COMMIT!
    exit /b 1
)

set "JIT=!ONEDNN_ROOT!\src\gpu\intel\gemm\jit"
if not exist "third_party" mkdir "third_party"
call :mirror "!ONEDNN_ROOT!\third_party\ngen" "!NGEN_DEST!"
if errorlevel 1 exit /b 1
call :mirror "!JIT!\include" "!GEMMSTONE_DEST!\include"
if errorlevel 1 exit /b 1
call :mirror "!JIT!\generator" "!GEMMSTONE_DEST!\generator"
if errorlevel 1 exit /b 1
call :mirror "!JIT!\selector" "!GEMMSTONE_DEST!\selector"
if errorlevel 1 exit /b 1
robocopy "!JIT!" "!GEMMSTONE_DEST!" gemmstone_config.hpp /NFL /NDL /NJH /NJS /nc /ns /np >nul
if !ERRORLEVEL! GEQ 8 exit /b 1

if exist "patches\xe2_arc_optimizations.patch" (
    git -C "..\.." rev-parse --is-inside-work-tree >nul 2>&1
    if not errorlevel 1 (
        git -C "..\.." apply --ignore-whitespace --directory="src/onednn/third_party/gemmstone" --reverse --check "src/onednn/patches/xe2_arc_optimizations.patch" >nul 2>&1
        if errorlevel 1 (
            echo Applying src\onednn\patches\xe2_arc_optimizations.patch ...
            git -C "..\.." apply --ignore-whitespace --directory="src/onednn/third_party/gemmstone" "src/onednn/patches/xe2_arc_optimizations.patch"
            if errorlevel 1 (
                echo Failed to apply patches\xe2_arc_optimizations.patch
                exit /b 1
            )
        )
    ) else (
        pushd "!GEMMSTONE_DEST!"
        git apply --ignore-whitespace --reverse --check "..\..\patches\xe2_arc_optimizations.patch" >nul 2>&1
        if errorlevel 1 (
            echo Applying patches\xe2_arc_optimizations.patch ...
            git apply --ignore-whitespace "..\..\patches\xe2_arc_optimizations.patch"
            if errorlevel 1 (
                popd
                echo Failed to apply patches\xe2_arc_optimizations.patch
                exit /b 1
            )
        )
        popd
    )
)

set "DESC=!ONEDNN_ROOT!"
for /f %%h in ('git -C "!ONEDNN_ROOT!" rev-parse --short HEAD 2^>nul') do set "DESC=!ONEDNN_ROOT! @ %%h"
echo Case5 deps ready: !NGEN_DEST! and !GEMMSTONE_DEST! from !DESC!
exit /b 0

:validate_onednn_root
if not exist "%~1\third_party\ngen\ngen.hpp" exit /b 1
if not exist "%~1\src\gpu\intel\gemm\jit\include\gemmstone\generator.hpp" exit /b 1
if not exist "%~1\src\gpu\intel\gemm\jit\gemmstone_config.hpp" exit /b 1
if not exist "%~1\src\gpu\intel\gemm\jit\generator\pieces\case5_tile_xor.cxx" exit /b 1
exit /b 0

:fetch_onednn
set "WANT=!ONEDNN_REPO! !ONEDNN_COMMIT!"
set "LOCAL_HEAD="
for /f %%h in ('git -C "!ONEDNN_FETCH_DIR!" rev-parse HEAD 2^>nul') do set "LOCAL_HEAD=%%h"
if "!REFRESH!"=="0" if "!LOCAL_HEAD!"=="!ONEDNN_COMMIT!" (
    call :validate_onednn_root "!ONEDNN_FETCH_DIR!"
    if not errorlevel 1 exit /b 0
)
where git >nul 2>&1
if errorlevel 1 (
    echo git not found. Install Git or set ONEDNN_SRC to a local checkout of oneDNN.
    exit /b 1
)
if not exist "..\..\third_party" mkdir "..\..\third_party"
if exist "!ONEDNN_FETCH_DIR!" rmdir /S /Q "!ONEDNN_FETCH_DIR!"
if exist "!FETCH_STAMP!" del "!FETCH_STAMP!"
echo Fetching !ONEDNN_REPO! pinned commit !ONEDNN_COMMIT! into !ONEDNN_FETCH_DIR! ...
mkdir "!ONEDNN_FETCH_DIR!"
git -C "!ONEDNN_FETCH_DIR!" init -q
git -C "!ONEDNN_FETCH_DIR!" remote add origin "!ONEDNN_REPO!"
git -C "!ONEDNN_FETCH_DIR!" fetch --depth 1 origin "!ONEDNN_COMMIT!"
if errorlevel 1 (
    echo Failed to fetch !ONEDNN_REPO! at commit !ONEDNN_COMMIT!
    exit /b 1
)
git -C "!ONEDNN_FETCH_DIR!" checkout -q --detach FETCH_HEAD
if errorlevel 1 exit /b 1
set "LOCAL_HEAD="
for /f %%h in ('git -C "!ONEDNN_FETCH_DIR!" rev-parse HEAD 2^>nul') do set "LOCAL_HEAD=%%h"
if not "!LOCAL_HEAD!"=="!ONEDNN_COMMIT!" (
    echo oneDNN commit verification failed: expected !ONEDNN_COMMIT!, got !LOCAL_HEAD!
    exit /b 1
)
call :validate_onednn_root "!ONEDNN_FETCH_DIR!"
if errorlevel 1 exit /b 1
echo !WANT!> "!FETCH_STAMP!"
exit /b 0

:mirror
robocopy "%~1" "%~2" /MIR /NFL /NDL /NJH /NJS /nc /ns /np >nul
set "RC=!ERRORLEVEL!"
if !RC! GEQ 8 exit /b 1
exit /b 0
