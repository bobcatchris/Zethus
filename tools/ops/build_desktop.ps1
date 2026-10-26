<#
  Build the optional desktop window (src-tauri/) into  desktop\Zethus Studio.exe.

  Needs the Rust toolchain (MSVC flavour, with Visual Studio's C++ build tools) and the WebView2 runtime that
  ships with Windows 11. Nothing in the browser workflow depends on this, and nothing here touches it:
  frontend/package.json, the dev server and `npm run dev` are not involved.

  Everything the build writes stays on S: (AGENTS.md section 2): cargo's registry and build output go to
  Temp\cargo-home and Temp\cargo-target, scratch goes to Temp. Nothing lands on the system drive.

    powershell -File tools\ops\build_desktop.ps1                 # build the exe (and the studio if it is not built)
    powershell -File tools\ops\build_desktop.ps1 -Studio         # rebuild the studio first (npm run build)
    powershell -File tools\ops\build_desktop.ps1 -Test           # run the exe's unit tests, no exe
    powershell -File tools\ops\build_desktop.ps1 -Check          # type-check only (fast)

  The exe does not contain the studio: the engine serves frontend\dist, so after a UI change `npm run build`
  in frontend is enough and the exe needs no rebuild.
#>
param(
    [switch]$Studio,
    [switch]$Test,
    [switch]$Check
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)          # S:\Zethus
$T = Join-Path $root "Temp"
New-Item -ItemType Directory -Force -Path $T | Out-Null

# every tool artifact on S:
$env:TEMP = $T; $env:TMP = $T; $env:TMPDIR = $T
$env:CARGO_HOME = Join-Path $T "cargo-home"
$env:CARGO_TARGET_DIR = Join-Path $T "cargo-target"
$env:NPM_CONFIG_CACHE = Join-Path $T "npm-cache"
$manifest = Join-Path $root "src-tauri\Cargo.toml"

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "cargo was not found. Install the Rust toolchain (rustup, stable-x86_64-pc-windows-msvc) first."
}

if ($Check) { & cargo check --manifest-path $manifest; exit $LASTEXITCODE }
if ($Test) { & cargo test --manifest-path $manifest; exit $LASTEXITCODE }

# the studio the engine will serve
$dist = Join-Path $root "frontend\dist\index.html"
if ($Studio -or -not (Test-Path $dist)) {
    Write-Host "[studio] npm run build"
    Push-Location (Join-Path $root "frontend")
    try { & npm.cmd run build; if ($LASTEXITCODE -ne 0) { throw "studio build failed" } } finally { Pop-Location }
}

Write-Host "[exe] cargo build --release (a first build compiles every dependency)"
& cargo build --release --features custom-protocol --manifest-path $manifest
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

$built = Join-Path $env:CARGO_TARGET_DIR "release\zethus-studio.exe"
$out = Join-Path $root "desktop"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$exe = Join-Path $out "Zethus Studio.exe"
Copy-Item $built $exe -Force
Write-Host ("[done] {0}  ({1:N1} MB)" -f $exe, ((Get-Item $exe).Length / 1MB))
