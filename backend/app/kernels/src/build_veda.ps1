param([switch]$Clean, [string]$Define = "")
# Builds the Veda block-sparse attention extension (zethus_veda.pyd) next to the zethus_wmma one: same toolchain as build.ps1
# (ROCm SDK hipcc, MSVC cl/link, the base Python 3.12 headers and import library). `-Define "-DVS_BN=16"` passes
# extra preprocessor flags to hipcc. The result is copied to shared/kernels/zethus_veda.pyd.
$ErrorActionPreference = "Stop"
$root = "G:\1ai\Zethus" # REFERENCE_ENGINE: the build host's toolchain, not a product dependency
$sp = "$root\zethus-env\Lib\site-packages" # REFERENCE_ENGINE: the build host's toolchain, not a product dependency
$out = "$root\_diag\wmma_ext"
$rocm = "$sp\_rocm_sdk_devel"
$hipcc = "$rocm\bin\hipcc.exe"
$pyInc = "C:\Users\Christian\AppData\Local\Programs\Python\Python312\Include"
$pyLib = "C:\Users\Christian\AppData\Local\Programs\Python\Python312\libs\python312.lib"

$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] -ErrorAction SilentlyContinue }
}
$env:PATH = "$rocm\bin;$sp\_rocm_sdk_core\bin;$sp\_rocm_sdk_libraries_gfx110X_all\bin;$env:PATH"
$env:ROCM_HOME = $rocm
$env:PYTORCH_ROCM_ARCH = "gfx1100"

if ($Clean) { Remove-Item "$out\veda_sparse_rdna3.obj", "$out\module_veda.obj", "$out\zethus_veda.pyd" -ErrorAction SilentlyContinue }

$devLibs = "C:\PROGRA~1\AMD\ROCm\6.4\amdgcn\bitcode"
$src = "$out\veda_sparse_rdna3.hip"; $obj = "$out\veda_sparse_rdna3.obj"
if ((-not (Test-Path $obj)) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
    Write-Output "[build] hipcc veda_sparse_rdna3.hip $Define"
    $extra = @(); if ($Define) { $extra = $Define -split " " }
    # -ffp-contract=off: the exact-numerics path reproduces a kernel that rounds the scaled score and the subtraction separately; with the HIP default
    # (fast) the backend fuses them into one fma whenever it helps register allocation (the explicit __builtin_fmaf calls stay fused).
    & $hipcc --rocm-path="$rocm" --rocm-device-lib-path="$devLibs" -I"$rocm\include" -O3 -std=c++17 --offload-arch=gfx1100 -ffp-contract=off -D__HIP_PLATFORM_AMD__=1 @extra -c "$src" -o "$obj"
    if ($LASTEXITCODE -ne 0) { throw "hipcc veda_sparse_rdna3.hip failed ($LASTEXITCODE)" }
} else { Write-Output "[build] up-to-date veda_sparse_rdna3.hip" }

Write-Output "[build] cl module_veda.cpp"
& cl /nologo /O2 /std:c++17 /EHsc /MT /DNDEBUG /I"$sp\torch\include" /I"$pyInc" /Fo"$out\module_veda.obj" /c "$out\module_veda.cpp"
if ($LASTEXITCODE -ne 0) { throw "cl failed ($LASTEXITCODE)" }

Write-Output "[build] link"
& link /nologo /DLL "/OUT:$out\zethus_veda.pyd" "$out\module_veda.obj" "$out\veda_sparse_rdna3.obj" "$pyLib" "$rocm\lib\amdhip64.lib" "/LIBPATH:$rocm\lib" "/LIBPATH:$pyInc\..\libs"
if ($LASTEXITCODE -ne 0) { throw "link failed ($LASTEXITCODE)" }
Copy-Item "$out\zethus_veda.pyd" "$root\shared\kernels\zethus_veda.pyd" -Force
Write-Output "[build] OK $out\zethus_veda.pyd -> shared\kernels\zethus_veda.pyd"
