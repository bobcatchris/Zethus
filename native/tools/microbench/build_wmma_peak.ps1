<#
.SYNOPSIS
  Build (and with -Run, run under the GPU lease) the WMMA peak microbenchmark: what the card sustains on its int8 and int4 matrix instructions.

.DESCRIPTION
  wmma_peak.hip is compiled for gfx1100 with the HIP SDK's clang into Temp\microbench\wmma_peak.co, wmma_peak_host.cpp with MSVC into
  Temp\microbench\wmma_peak_host.exe (AGENTS.md rule 2: nothing is written to the system drive). -Run takes the lease, runs both kernels, releases it.

.EXAMPLE
  .\native\tools\microbench\build_wmma_peak.ps1 -Run
#>
param([switch]$Run)
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $here "..\..\..")).Path
$out = Join-Path $repo "Temp\microbench"
$tmp = Join-Path $repo "Temp\tmp"
New-Item -ItemType Directory -Force -Path $out, $tmp | Out-Null
$sdk = if ($env:HIP_PATH) { $env:HIP_PATH.TrimEnd('\') } else { "C:\Program Files\AMD\ROCm\6.4" }
$env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp

& "$sdk\bin\clang++.exe" -x hip --offload-arch=gfx1100 --offload-device-only --no-gpu-bundle-output -O3 -std=c++17 -ffp-contract=off "--rocm-path=$sdk" `
  -Wall -Wextra -Wno-unused-parameter "$here\wmma_peak.hip" -o "$out\wmma_peak.co"
if ($LASTEXITCODE -ne 0) { throw "device compile failed" }

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vcvars`" >nul 2>&1 && cl /nologo /O2 /EHsc /std:c++17 /I`"$sdk\include`" `"$here\wmma_peak_host.cpp`" /Fe:`"$out\wmma_peak_host.exe`" /Fo:`"$out\wmma_peak_host.obj`" /link /LIBPATH:`"$sdk\lib`" amdhip64.lib"
if ($LASTEXITCODE -ne 0) { throw "host compile failed" }
"built $out\wmma_peak.co and wmma_peak_host.exe"

if ($Run) {
  Set-Location $repo
  python tools/ops/gpu_lease.py acquire --agent cursor --task "WMMA peak microbenchmark" --min-dedicated-mb 6500 --min-shared-mb 3500 --ttl 10
  if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not running"; exit 3 }
  try {
    $env:PATH = "$sdk\bin;" + $env:PATH
    foreach ($kernel in "wmma_peak_int8", "wmma_peak_int4") { & "$out\wmma_peak_host.exe" "$out\wmma_peak.co" $kernel }
  }
  finally {
    python tools/ops/gpu_lease.py release --agent cursor
  }
}
