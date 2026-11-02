# CPU-only door check driver: a host-backend core on its own pipe base, the gateway-built job, one verdict per case.
# No GPU, no lease. Cases are the extra arguments of door_check.py; the default list is the job as the gateway builds
# it, a real camera move (a refusal by name), and a denoising strength the route does not define (a refusal).
# Adapter cases (Z-205) name a file in ckpts/loras, so they are passed in, not defaulted (the store differs by machine):
#   door.ps1 -Cases '--lora ltx-2.3-22b-distilled-lora-384-1.1.safetensors:1.0', '--lora ltx-2.3-22b-distilled-lora-384-1.1.safetensors:0'
param(
    [string[]]$Cases = @('', '--camera zoom_in', '--strength 0.5'),
    [string]$Core = ''   # default: Temp\build\windows-msvc-release\bin\zethus-core.exe (build it with native\tools\build.ps1)
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
if (-not $env:ZETHUS_PYTHON) { $env:ZETHUS_PYTHON = Join-Path $root 'backend\.venv\Scripts\python.exe' }
if (-not $Core) { $Core = Join-Path $root 'Temp\build\windows-msvc-release\bin\zethus-core.exe' }
$log = Join-Path $root 'Temp\gateway_session\door'
New-Item -ItemType Directory -Force -Path $log | Out-Null
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; python = $env:ZETHUS_PYTHON; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
$env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
$env:ZETHUS_CORE_PIPE_BASE = 'zethus-door'
foreach ($case in $Cases) {
    $proc = Start-Process -FilePath $Core -ArgumentList @('serve', '--pipe-base', 'zethus-door') `
        -RedirectStandardOutput "$log\core_stdout.log" -RedirectStandardError "$log\core_stderr.log" `
        -PassThru -WindowStyle Hidden
    Start-Sleep -Seconds 2
    "=== door case: [$case]"
    $argList = @("$PSScriptRoot\door_check.py") + ($case -split ' ' | Where-Object { $_ })
    & $env:ZETHUS_PYTHON @argList 2>&1 | Select-Object -Last 8
    "exit=$LASTEXITCODE"
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    Start-Sleep -Seconds 1
}
