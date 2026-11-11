param([switch]$Clean)
$ErrorActionPreference = "Stop"
$root = "G:\1ai\Wan2GP" # REFERENCE_ENGINE: the build host's toolchain, not a product dependency
$sp = "$root\wan2gp-env\Lib\site-packages" # REFERENCE_ENGINE: the build host's toolchain, not a product dependency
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

if ($Clean) { Remove-Item "$out\*.obj", "$out\*.pyd" -ErrorAction SilentlyContinue }

$devLibs = "C:\PROGRA~1\AMD\ROCm\6.4\amdgcn\bitcode"

$src = "$out\gemm.hip"; $obj = "$out\gemm.obj"
if ((-not (Test-Path $obj)) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
    Write-Output "[build] hipcc gemm.hip"
    & $hipcc --rocm-path="$rocm" --rocm-device-lib-path="$devLibs" -I"$rocm\include" -O3 -std=c++17 --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 -c "$src" -o "$obj"
    if ($LASTEXITCODE -ne 0) { throw "hipcc gemm.hip failed ($LASTEXITCODE)" }
} else { Write-Output "[build] up-to-date gemm.hip" }

$src = "$out\gemm_argon.hip"; $obj = "$out\gemm_argon.obj"
if ((-not (Test-Path $obj)) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
    Write-Output "[build] hipcc gemm_argon.hip"
    & $hipcc --rocm-path="$rocm" --rocm-device-lib-path="$devLibs" -I"$rocm\include" -O3 -std=c++17 --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 -c "$src" -o "$obj"
    if ($LASTEXITCODE -ne 0) { throw "hipcc gemm_argon.hip failed ($LASTEXITCODE)" }
} else { Write-Output "[build] up-to-date gemm_argon.hip" }

$src = "$out\gemm_argon_v2.hip"; $obj = "$out\gemm_argon_v2.obj"
if ((-not (Test-Path $obj)) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
    Write-Output "[build] hipcc gemm_argon_v2.hip"
    & $hipcc --rocm-path="$rocm" --rocm-device-lib-path="$devLibs" -I"$rocm\include" -O3 -std=c++17 --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 -c "$src" -o "$obj"
    if ($LASTEXITCODE -ne 0) { throw "hipcc gemm_argon_v2.hip failed ($LASTEXITCODE)" }
} else { Write-Output "[build] up-to-date gemm_argon_v2.hip" }

$src = "$out\fused_qknorm_rope_quant_int8.hip"; $obj = "$out\fused_qknorm.obj"
if ((-not (Test-Path $obj)) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
    Write-Output "[build] hipcc fused_qknorm_rope_quant_int8.hip"
    & $hipcc --rocm-path="$rocm" --rocm-device-lib-path="$devLibs" -I"$rocm\include" -O3 -std=c++17 --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 -c "$src" -o "$obj"
    if ($LASTEXITCODE -ne 0) { throw "hipcc fused_qknorm_rope_quant_int8.hip failed ($LASTEXITCODE)" }
} else { Write-Output "[build] up-to-date fused_qknorm_rope_quant_int8.hip" }

$src = "$out\sage2_rdna3_iu8.hip"; $obj = "$out\sage2_rdna3_iu8.obj"
if ((-not (Test-Path $obj)) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
    Write-Output "[build] hipcc sage2_rdna3_iu8.hip"
    & $hipcc --rocm-path="$rocm" --rocm-device-lib-path="$devLibs" -I"$rocm\include" -O3 -std=c++17 --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 -c "$src" -o "$obj"
    if ($LASTEXITCODE -ne 0) { throw "hipcc sage2_rdna3_iu8.hip failed ($LASTEXITCODE)" }
} else { Write-Output "[build] up-to-date sage2_rdna3_iu8.hip" }

$src = "$out\flash_rdna3.hip"; $obj = "$out\flash_rdna3.obj"
if ((-not (Test-Path $obj)) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
    Write-Output "[build] hipcc flash_rdna3.hip"
    & $hipcc --rocm-path="$rocm" --rocm-device-lib-path="$devLibs" -I"$rocm\include" -O3 -std=c++17 --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 -c "$src" -o "$obj"
    if ($LASTEXITCODE -ne 0) { throw "hipcc flash_rdna3.hip failed ($LASTEXITCODE)" }
} else { Write-Output "[build] up-to-date flash_rdna3.hip" }

Write-Output "[build] cl module.cpp"
& cl /nologo /O2 /std:c++17 /EHsc /MT /DNDEBUG /I"$sp\torch\include" /I"$pyInc" /Fo"$out\module.obj" /c "$out\module.cpp"
if ($LASTEXITCODE -ne 0) { throw "cl failed ($LASTEXITCODE)" }

Write-Output "[build] link"
& link /nologo /DLL "/OUT:$out\zethus_wmma.pyd" "$out\module.obj" "$out\gemm.obj" "$out\gemm_argon.obj" "$out\gemm_argon_v2.obj" "$out\fused_qknorm.obj" "$out\sage2_rdna3_iu8.obj" "$out\flash_rdna3.obj" "$pyLib" "$rocm\lib\amdhip64.lib" "/LIBPATH:$rocm\lib" "/LIBPATH:$pyInc\..\libs"
if ($LASTEXITCODE -ne 0) { throw "link failed ($LASTEXITCODE)" }
Write-Output "[build] OK $out\zethus_wmma.pyd"

