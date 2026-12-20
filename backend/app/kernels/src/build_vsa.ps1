param([switch]$Clean, [string]$Define = "")
# Builds the VSA block-sparse attention extension (zethus_vsa.pyd) next to the zethus_veda one: same toolchain as build_veda.ps1
# (ROCm SDK hipcc, MSVC cl/link, the base Python 3.12 headers and import library). The result is copied to
# shared/kernels/zethus_vsa.pyd.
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

if ($Clean) { Remove-Item "$out\vsa_sparse_rdna3.obj", "$out\module_vsa.obj", "$out\zethus_vsa.pyd" -ErrorAction SilentlyContinue }

$devLibs = "C:\PROGRA~1\AMD\ROCm\6.4\amdgcn\bitcode"
$src = "$out\vsa_sparse_rdna3.hip"; $obj = "$out\vsa_sparse_rdna3.obj"
if ((-not (Test-Path $obj)) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
    Write-Output "[build] hipcc vsa_sparse_rdna3.hip $Define"
    $extra = @(); if ($Define) { $extra = $Define -split " " }
    # -ffp-contract=off: the exact-numerics path reproduces a kernel that rounds the scaled score and the subtraction separately
    & $hipcc --rocm-path="$rocm" --rocm-device-lib-path="$devLibs" -I"$rocm\include" -O3 -std=c++17 --offload-arch=gfx1100 -ffp-contract=off -D__HIP_PLATFORM_AMD__=1 @extra -c "$src" -o "$obj"
    if ($LASTEXITCODE -ne 0) { throw "hipcc vsa_sparse_rdna3.hip failed ($LASTEXITCODE)" }
} else { Write-Output "[build] up-to-date vsa_sparse_rdna3.hip" }

Write-Output "[build] cl module_vsa.cpp"
& cl /nologo /O2 /std:c++17 /EHsc /MT /DNDEBUG /I"$sp\torch\include" /I"$pyInc" /Fo"$out\module_vsa.obj" /c "$out\module_vsa.cpp"
if ($LASTEXITCODE -ne 0) { throw "cl failed ($LASTEXITCODE)" }

Write-Output "[build] link"
& link /nologo /DLL "/OUT:$out\zethus_vsa.pyd" "$out\module_vsa.obj" "$out\vsa_sparse_rdna3.obj" "$pyLib" "$rocm\lib\amdhip64.lib" "/LIBPATH:$rocm\lib" "/LIBPATH:$pyInc\..\libs"
if ($LASTEXITCODE -ne 0) { throw "link failed ($LASTEXITCODE)" }
Copy-Item "$out\zethus_vsa.pyd" "$root\shared\kernels\zethus_vsa.pyd" -Force
Write-Output "[build] OK $out\zethus_vsa.pyd -> shared\kernels\zethus_vsa.pyd"
