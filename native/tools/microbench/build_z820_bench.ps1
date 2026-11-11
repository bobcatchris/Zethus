<#
.SYNOPSIS
  Build and run the Z-820 C++/HIP Fast-Path microbenchmark on the AMD Radeon RX 7900 XTX.
#>
param([switch]$Run = $true)
$ErrorActionPreference = "Stop"

$repo = "S:\Zethus"
$worktree = "S:\Zethus\Temp\worktrees\ds-z820-fast"
$out = Join-Path $repo "Temp\microbench"
$tmp = Join-Path $repo "Temp\tmp"
New-Item -ItemType Directory -Force -Path $out, $tmp | Out-Null
$sdk = "C:\Program Files\AMD\ROCm\6.4"
$env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp

Write-Host ">>> Compiling z820_bench.hip with ROCm 6.4 clang++ for gfx1100..." -ForegroundColor Cyan
& "$sdk\bin\clang++.exe" -x hip --offload-arch=gfx1100 --offload-device-only --no-gpu-bundle-output -O3 -std=c++17 -ffp-contract=off "--rocm-path=$sdk" `
  -Wall -Wextra -Wno-unused-parameter "$worktree\native\tools\microbench\z820_bench.hip" -o "$out\z820_bench.co"
if ($LASTEXITCODE -ne 0) { throw "device compile failed" }

Write-Host ">>> Compiling z820_bench_host.cpp with MSVC..." -ForegroundColor Cyan
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat"

cmd /c "`"$vcvars`" >nul 2>&1 && cl /nologo /O2 /EHsc /std:c++17 /I`"$sdk\include`" `"$worktree\native\tools\microbench\z820_bench_host.cpp`" /Fe:`"$out\z820_bench_host.exe`" /Fo:`"$out\z820_bench_host.obj`" /link /LIBPATH:`"$sdk\lib`" amdhip64.lib"
if ($LASTEXITCODE -ne 0) { throw "host compile failed" }
Write-Host ">>> Successfully built $out\z820_bench.co and $out\z820_bench_host.exe" -ForegroundColor Green

if ($Run) {
  Write-Host ">>> Acquiring GPU lease via gpu_lease.py (Ruling 922)..." -ForegroundColor Yellow
  python "$repo\tools\ops\gpu_lease.py" acquire --agent DeepSeek-Harness --task Z-820 --ttl 15
  if ($LASTEXITCODE -ne 0) { throw "GPU lease acquisition failed" }
  try {
    $env:PATH = "$sdk\bin;" + $env:PATH
    Write-Host ">>> Executing Z-820 Microbenchmark on AMD RX 7900 XTX..." -ForegroundColor Green
    & "$out\z820_bench_host.exe" "$out\z820_bench.co"
  }
  finally {
    Write-Host ">>> Releasing GPU lease via gpu_lease.py..." -ForegroundColor Yellow
    python "$repo\tools\ops\gpu_lease.py" release --agent DeepSeek-Harness
  }
}
