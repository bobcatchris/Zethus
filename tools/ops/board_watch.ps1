<#
  Check BOARD.md and MAILBOX.md for new work assigned to ZCode-QA / Agent-Lead-QA
  and log findings. Designed to run every 10 minutes as a scheduled task.

  What it detects:
    * BOARD.md rows whose owner cell contains "ZCode-QA" / "Agent-Lead-QA" / "OpenCode"
      and whose status is TODO or DOING.
    * MAILBOX.md messages posted since the last run (by timestamp header) that are
      addressed to ZCode-QA / Agent-Lead-QA / Agent-Bridge or to all agents.

  State is kept in S:\Zethus\Temp\board_watch\ (AGENTS.md rule 2: nothing on C:).
  The script is read-only over the repo; it only writes its own state/log files.

  Usage:
    powershell -File tools\ops\board_watch.ps1
#>
[CmdletBinding()]
param(
    # When set, print the current findings instead of writing to the log (handy for testing).
    [switch]$ShowOnly
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)          # S:\Zethus
$board = Join-Path $root "BOARD.md"
$mailbox = Join-Path $root "MAILBOX.md"
$stateDir = Join-Path $root "Temp\board_watch"
$stateFile = Join-Path $stateDir "state.json"
$logFile = Join-Path $stateDir "findings.log"
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null

# ---------------------------------------------------------------------------
# A coarse "high-water mark" per file: the number of lines we have already seen.
# New content is the tail beyond that mark. If a file shrinks (rewrite), we reset
# to 0 and treat the whole file as new - safer than missing a rewrite.
# ---------------------------------------------------------------------------
function Get-HighWater {
    if (Test-Path $stateFile) {
        try { return (Get-Content $stateFile -Raw | ConvertFrom-Json) } catch { return $null }
    }
    return $null
}

$state = Get-HighWater
if ($null -eq $state) { $state = @{ board_lines = 0; mailbox_lines = 0; created = (Get-Date -Format "yyyy-MM-ddTHH:mm:ss") } }

function Save-State {
    $state | ConvertTo-Json | Set-Content -Path $stateFile -Encoding utf8
}

function File-Lines($path) {
    if (-not (Test-Path $path)) { return @() }
    return Get-Content $path -Encoding utf8
}

# ---------------------------------------------------------------------------
# BOARD.md: rows owned by QA that are TODO or DOING.
# ---------------------------------------------------------------------------
function Find-BoardRows($lines, $startIndex) {
    $found = @()
    $rowPattern = '^\|\s*(Z-\d+)'
    $ownerPattern = 'ZCode-QA|Agent-Lead-QA|OpenCode'
    $statusPattern = '\|\s*(TODO|DOING)\s*\['
    for ($i = $startIndex; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        if ($line -notmatch $rowPattern) { continue }
        if ($line -notmatch $ownerPattern) { continue }
        if ($line -notmatch $statusPattern) { continue }
        if ($line -match '^\|\s*(Z-\d+)\s*\|([^|]*)\|\s*(TODO|DOING)\s*\[') {
            $found += [PSCustomObject]@{
                Ticket = $matches[1]
                Title  = $matches[2].Trim()
                Status = $matches[3]
                Line   = ($i + 1)
            }
        }
    }
    return $found
}

# ---------------------------------------------------------------------------
# MAILBOX.md: message headers addressed to QA, in the new tail.
# ---------------------------------------------------------------------------
function Find-MailboxMessages($lines, $startIndex) {
    $found = @()
    $qaPattern = 'ZCode-QA|Agent-Lead-QA|Agent-Bridge|All Agents|all agents'
    for ($i = $startIndex; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        if ($line -notmatch '^###\s+\[') { continue }
        if ($line -notmatch $qaPattern) { continue }
        $found += [PSCustomObject]@{
            Line = ($i + 1)
            Text = $line
        }
    }
    return $found
}

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
$boardLines = @(File-Lines $board)
$mailLines  = @(File-Lines $mailbox)

$boardStart = [Math]::Min($state.board_lines, $boardLines.Count)
$mailStart  = [Math]::Min($state.mailbox_lines, $mailLines.Count)

# Reset high-water marks if a file shrank (rewritten).
if ($boardLines.Count -lt $state.board_lines) { $boardStart = 0; $state.board_lines = 0 }
if ($mailLines.Count  -lt $state.mailbox_lines) { $mailStart = 0; $state.mailbox_lines = 0 }

$rows = Find-BoardRows $boardLines $boardStart
$msgs = Find-MailboxMessages $mailLines $mailStart

$findings = @()
foreach ($r in $rows) {
    $findings += "[BOARD] $($r.Status) $($r.Ticket): $($r.Title)  (line $($r.Line))"
}
foreach ($m in $msgs) {
    $short = $m.Text
    if ($short.Length -gt 220) { $short = $short.Substring(0, 220) + "..." }
    $findings += "[MAILBOX] new message, line $($m.Line): $short"
}

# Advance high-water marks (even if empty: a run with nothing new still marks the file seen).
$state.board_lines = $boardLines.Count
$state.mailbox_lines = $mailLines.Count
Save-State

if ($ShowOnly) {
    if ($findings.Count -eq 0) { Write-Host "board-watch: nothing new" }
    else { $findings | ForEach-Object { Write-Host $_ } }
    return
}

if ($findings.Count -gt 0) {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $entry = @($stamp) + $findings
    $entry | Add-Content -Path $logFile -Encoding utf8
    # Keep the log bounded to the last 500 lines.
    $all = @(Get-Content $logFile -Encoding utf8 -ErrorAction SilentlyContinue)
    if ($all.Count -gt 500) { $all | Select-Object -Last 500 | Set-Content -Path $logFile -Encoding utf8 }
}
