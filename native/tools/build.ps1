<#
.SYNOPSIS
  Configure, build and test the native backend (zethus-core) on Windows.

.DESCRIPTION
  Imports the MSVC x64 environment, pins every temp location to <repo>\Temp (AGENTS.md rule 2: nothing
  is written to the system drive), then drives CMake through the presets in CMakePresets.json. The build
  tree lives in <repo>\Temp\build\<preset>.

  This script never starts a GPU process. The HIP and CUDA presets only compile and link; GPU
  conformance runs go through native\tools\run_gpu_gemm_check.ps1, which takes the hardware lease.

.PARAMETER Preset
  A configure preset name from CMakePresets.json. Default: windows-msvc-release.

.PARAMETER Target
  Build only this target (default: all).

.PARAMETER Test
  Run CTest after building (GPU-labelled tests are excluded by the presets and skip themselves).

.PARAMETER Filter
  With -Test: a CTest -R regular expression.

.PARAMETER Fresh
  Delete the build tree first.

.EXAMPLE
  .\native\tools\build.ps1 -Test
  .\native\tools\build.ps1 -Preset windows-msvc-hip-release -Test
#>
[CmdletBinding()]
param(
  [string]$Preset = "windows-msvc-release",
  [string]$Target = "",
  [switch]$Test,
  [string]$Filter = "",
  [switch]$Fresh
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$scratch = Join-Path $repo "Temp"
$tmp = Join-Path $scratch "tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

function Import-VcEnvironment {
  $vcvars = $null
  $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
  if (Test-Path $vswhere) {
    $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($install) { $vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat" }
  }
  if (-not $vcvars -or -not (Test-Path $vcvars)) {
    $vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
  }
  if (-not (Test-Path $vcvars)) { throw "MSVC x64 tools not found (looked for $vcvars)" }
  # vcvars writes its own temp files; keep them on the repository drive too.
  $env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp
  cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] -ErrorAction SilentlyContinue }
  }
  $env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp
}

function Find-Tool([string]$name, [string[]]$extraDirs) {
  $cmd = Get-Command $name -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }
  foreach ($d in $extraDirs) {
    $p = Join-Path $d "$name.exe"
    if (Test-Path $p) { return $p }
  }
  throw "$name not found on PATH"
}

if ($IsWindows -or $env:OS -eq "Windows_NT") { Import-VcEnvironment }
$env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp

$cmake = Find-Tool "cmake" @("C:\Program Files\CMake\bin")
$ninjaDirs = @("C:\Users\$env:USERNAME\AppData\Local\Programs\Python\Python310\Scripts", "C:\Users\$env:USERNAME\AppData\Local\Programs\Python\Python312\Scripts")
$ninja = Find-Tool "ninja" $ninjaDirs
$env:PATH = "$(Split-Path $ninja);$env:PATH"

$buildDir = Join-Path $scratch "build\$Preset"
if ($Fresh -and (Test-Path $buildDir)) {
  Write-Host "[build] removing $buildDir"
  Remove-Item -Recurse -Force $buildDir
}

Push-Location $repo
try {
  Write-Host "[build] configure preset $Preset"
  & $cmake --preset $Preset
  if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }

  Write-Host "[build] build"
  if ($Target) { & $cmake --build --preset $Preset --target $Target } else { & $cmake --build --preset $Preset }
  if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }

  if ($Test) {
    $ctest = Join-Path (Split-Path $cmake) "ctest.exe"
    Write-Host "[build] ctest"
    if ($Filter) { & $ctest --preset $Preset -R $Filter } else { & $ctest --preset $Preset }
    if ($LASTEXITCODE -ne 0) { throw "ctest reported failures ($LASTEXITCODE)" }
  }
  Write-Host "[build] OK ($Preset)"
} finally {
  Pop-Location
}
