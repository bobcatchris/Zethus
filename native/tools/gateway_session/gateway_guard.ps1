# The gateway guard every session script in this directory shares. Dot-source it:  . "$PSScriptRoot\gateway_guard.ps1"
#
# Why it exists (Z-195, 2026-10-31 16:00). A session's pre-lease gate read port 31100 and the core, and its teardown stopped every `uvicorn app.main`
# python it found. A gateway the owner's launcher had just started was alive but not yet listening: the gate read clear, start_backend.ps1 then refused
# (its rule 1: a Zethus process is alive), and the teardown stopped that gateway, a process the session never started.
#
#   Test-NoZethusPython   the pre-lease gate. $false, naming the pids, while any gateway or worker python is alive, listening or not (yet).
#   Start-OwnGateway      starts the gateway through tools\ops\start_backend.ps1, from the repository root, and records what the start produced.
#                         It refuses to start beside a Zethus python it did not start: $LASTEXITCODE is 4 and the log says why.
#   Stop-OwnGateway       stops the process trees of the gateways recorded, each only while its pid still names the same process (pid and creation
#                         time), then waits for them and their listener to be gone. It never scans the process table for something to stop.
#
# The filter is the one tools\ops\start_backend.ps1 and stop_backend.ps1 use (rule 1: one GPU process at a time). Output inside a function goes to the
# host (Write-Host): a function's value is what it returns, nothing else.
$script:GatewayFilter = 'uvicorn app\.main|multiprocessing\.spawn|app\.engine'
$script:OwnGateway = @()        # one { Id; Created } for every process this session's own gateway start produced
$script:GatewayBaseline = @()   # the Zethus python pids alive when the session started its gateway (none, when the pre-lease gate passed)

function Get-ZethusPython {
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match $script:GatewayFilter })
}

function Format-ZethusPython($list) {
    (@($list) | ForEach-Object {
        $text = "$($_.CommandLine)"
        if ($text.Length -gt 90) { $text = $text.Substring(0, 90) + '...' }
        "pid $($_.ProcessId) (started $($_.CreationDate.ToString('HH:mm:ss'))): $text"
    }) -join ' | '
}

function Test-NoZethusPython {
    $live = @(Get-ZethusPython)
    if ($live.Count -eq 0) { return $true }
    Write-Host "a Zethus gateway or worker python is alive, possibly still starting and not yet on 31100: $(Format-ZethusPython $live)"
    Write-Host "it is not this session's: the session does not start, and the process is not touched (wait for it to end, or have its owner stop it)"
    return $false
}

function Register-OwnGateway([object[]]$Process = $null) {
    # The processes the session's own start produced: by default every Zethus python alive now that was not alive when the start began.
    if ($null -eq $Process) { $Process = @(Get-ZethusPython | Where-Object { $script:GatewayBaseline -notcontains $_.ProcessId }) }
    foreach ($p in @($Process)) {
        if (-not ($script:OwnGateway | Where-Object { $_.Id -eq [int]$p.ProcessId })) {
            $script:OwnGateway += [pscustomobject]@{ Id = [int]$p.ProcessId; Created = $p.CreationDate }
        }
    }
}

function Test-OwnAlive($own) {
    # the pid alone is not an identity (Windows reuses them): the creation time has to match the one recorded
    $cim = Get-CimInstance Win32_Process -Filter "ProcessId=$($own.Id)" -ErrorAction SilentlyContinue
    return [bool]($cim -and ($cim.CreationDate -eq $own.Created))
}

function Start-OwnGateway([string]$LogPath) {
    $foreign = @(Get-ZethusPython)
    if ($foreign.Count -gt 0) {
        $why = "refused: a Zethus python process is alive and it is not this session's: $(Format-ZethusPython $foreign). No gateway is started beside it and it is not touched."
        [IO.File]::WriteAllText($LogPath, $why + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
        $global:LASTEXITCODE = 4
        return
    }
    $script:GatewayBaseline = @()
    powershell -NoProfile -File tools\ops\start_backend.ps1 *> $LogPath
    $code = $LASTEXITCODE
    Register-OwnGateway
    $global:LASTEXITCODE = $code
}

function Stop-OwnGateway([int]$Port = 31100, [int]$WaitSec = 30) {
    # a record that no longer names the process recorded (the pid was reused) is not ours: it is neither stopped nor waited for
    $mine = @($script:OwnGateway | Where-Object { Test-OwnAlive $_ })
    foreach ($own in @($script:OwnGateway)) {
        if (Test-OwnAlive $own) { taskkill /PID $own.Id /T /F *> $null }
    }
    $ids = @($mine | ForEach-Object { $_.Id })
    for ($n = 0; $n -lt $WaitSec; $n++) {
        $alive = @($mine | Where-Object { Test-OwnAlive $_ })
        $listening = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Where-Object { $ids -contains $_.OwningProcess })
        if ($alive.Count -eq 0 -and $listening.Count -eq 0) { $script:OwnGateway = @(); return $true }
        Start-Sleep -Seconds 1
    }
    return $false
}
