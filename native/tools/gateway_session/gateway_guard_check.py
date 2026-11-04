#!/usr/bin/env python3
"""Checks the gateway guard of the session scripts (gateway_guard.ps1) and that every script that starts a gateway uses it.

    python native/tools/gateway_session/gateway_guard_check.py --self-test                 # both halves
    python native/tools/gateway_session/gateway_guard_check.py --self-test --static-only   # the text half only (no PowerShell process, about a second)

The defect it holds shut (Z-195, 2026-10-31 16:00): a session script's pre-lease gate read port 31100 and the core, and its teardown stopped every
`uvicorn app.main` python it found. A gateway the owner's launcher had just started was alive but not yet listening: the gate read clear, the lease was
taken, start_backend.ps1 refused (its rule 1: a Zethus process is alive) and the teardown stopped that gateway, a process the session had never started.

Two halves, both hermetic (no lease, no GPU; no real Zethus process is read or touched):
  static      every script that starts a gateway dot-sources the guard, gates on a live Zethus python before it takes the lease, starts the gateway only
              through Start-OwnGateway, stops it only through Stop-OwnGateway and scans no process table to kill (no taskkill outside the guard); the
              guard's filter is the launcher's own rule-1 filter; every script parses under PowerShell's own parser. The detector is itself checked
              against synthetic faults (a script with the gate dropped, moved after the lease, a direct start, a taskkill ... is flagged).
  behaviour   the guard itself, run in a PowerShell child against throwaway python processes named by a unique token (the guard's filter variable is
              overridden, so nothing real matches): the gate refuses while one is alive and names it; Stop-OwnGateway stops the processes recorded and
              nothing else, ignores a recycled pid (wrong creation time), waits for its own listener and not for another process's; Start-OwnGateway
              refuses (exit 4, nothing run) beside a process it did not start, and otherwise runs the launcher (a stub), passes its exit code through and
              records what it started.
"""
import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GUARD = HERE / "gateway_guard.ps1"
LAUNCHER = ROOT / "tools" / "ops" / "start_backend.ps1"
SESSIONS = ("prestage_session.ps1", "preset_session.ps1", "release_session.ps1", "bank_session.ps1",
            "adapter_session.ps1", "session.ps1", "legacy_session.ps1", "h3_official.ps1")

DOT = re.compile(r'(?m)^\s*\.\s+"\$PSScriptRoot\\gateway_guard\.ps1"')
GATE = re.compile(r"(?m)^\s*if \(-not \(Test-NoZethusPython\)\) \{ exit 4 \}")
LEASE = re.compile(r"(?m)^\s*(?:&\s+)?python\s+\S+\s+acquire\b")
DIRECT_START = re.compile(r"(?im)^[^\n]*\b(?:powershell|pwsh)\b[^\n]*start_backend\.ps1|Start-Process[^\n]*start_backend")
START_CALL = re.compile(r'(?m)^\s*Start-OwnGateway\s+"')


def code_of(text: str) -> str:
    """The script without its comment-only lines (a comment may name what the code no longer does)."""
    return "\n".join(ln for ln in text.replace("\r\n", "\n").split("\n") if not ln.lstrip().startswith("#"))


def bare_code(text: str) -> str:
    """The script with its comments and its quoted literals removed: what actually runs, not what it says.

    Z-529: a `\\btaskkill\\b` search over the raw text finds the word in a RETURNED STRING - `cell_session.ps1:434`
    says `'ended by taskkill (no /F needed ...)'`, describing an exit code, and has no taskkill call at all - so a
    word that names a kill read as a kill and the check failed on a clean tree.

    Only the taskkill test uses this. The other patterns here need the literals: DOT matches
    `"$PSScriptRoot\\gateway_guard.ps1"`, START_CALL matches a quoted argument. Removing quotes before those would
    break them, which is why this is a second function beside `code_of` and not a change to it.

    Powershell quoting handled: '...' ('' escapes a quote inside), "..." ("" escapes, ` backtick escapes), <# ... #>
    block comments, and a # comment to end of line. An unterminated quote is dropped to end of line rather than
    swallowing the rest of the file, so a half-written line cannot hide a real call below it.
    """
    text = text.replace("\r\n", "\n")
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "<" and text.startswith("<#", i):                 # block comment
            end = text.find("#>", i + 2)
            i = n if end < 0 else end + 2
        elif c == "#":                                            # line comment (outside a string)
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif c == "'":                                            # single-quoted literal
            i += 1
            while i < n and text[i] != "\n":
                if text[i] == "'":
                    if text.startswith("''", i):
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append("''")
        elif c == '"':                                            # double-quoted literal
            i += 1
            while i < n and text[i] != "\n":
                if text[i] == "`":
                    i += 2
                    continue
                if text[i] == '"':
                    if text.startswith('""', i):
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append('""')
        else:
            out.append(c)
            i += 1
    return "".join(out)


def literals(text: str) -> list[tuple[int, str]]:
    """Every quoted literal in the script as (index of its opening quote, its body), single and double quoted.

    Z-529 v2: v1 stripped literals and looked only at the bare code, so a CALL WRITTEN INSIDE A STRING read clean -
    `cmd /c "taskkill /F /PID 1"`, `& 'taskkill' /F /PID 1`, `Invoke-Expression "taskkill /F /PID 1"`,
    `"$(taskkill /F /PID 1)"` all passed the fixed check while the old raw match caught them (Argon's table, 02:36).
    The call did not go away; it moved into a string. So the strings are read as well, and judged by what they are:
    a literal is a call when its body STARTS with the command, or when it is the operand of Start-Process/-FilePath/
    Invoke-Expression/iex, or when it is a $(...) subexpression inside a double-quoted string.
    A sentence that merely CONTAINS the word - 'ended by taskkill (no /F needed ...)' - starts with 'ended' and stays clean.
    """
    out: list[tuple[int, str]] = []
    text = text.replace("\r\n", "\n")
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "<" and text.startswith("<#", i):
            end = text.find("#>", i + 2)
            i = n if end < 0 else end + 2
        elif c == "#":
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif c in ("'", '"'):
            quote = c
            start = i
            i += 1
            body = []
            while i < n and text[i] != "\n":
                if text[i] == "`" and quote == '"':
                    i += 2
                    continue
                if text[i] == quote:
                    if text.startswith(quote * 2, i):
                        body.append(quote)
                        i += 2
                        continue
                    i += 1
                    break
                body.append(text[i])
                i += 1
            out.append((start, "".join(body)))
        else:
            i += 1
    return out


# A literal is a CALL when its text starts with the command (allowing a cmd/powershell wrapper, an & call operator or
# a path in front of it), or when one of these puts it in the operand position of an invocation.
START_OF_COMMAND = re.compile(r"^\s*(?:cmd(?:\.exe)?\s+/c\s+|powershell(?:\.exe)?\s+-\w+\s+\S+\s+)*"
                              r"(?:&\s*)?(?:[A-Za-z]:\\[^\s]*\\|\.\\|\.\.\\|\\)?(?:taskkill(?:\.exe)?)\b", re.I)
# A command at the start of a literal also needs something that looks like an ARGUMENT after it (a flag, a quoted
# operand, a variable) or nothing at all. Without this, prose that begins with the word - "taskkill is how the guard
# stops it" - reads as a call, which is the same class of fault the row is about (a sentence taken for an action).
COMMAND_THEN_ARGUMENT = re.compile(r"^\s*(?:cmd(?:\.exe)?\s+/c\s+|powershell(?:\.exe)?\s+-\w+\s+\S+\s+)*"
                                   r"(?:&\s*)?(?:[A-Za-z]:\\[^\s]*\\|\.\\|\.\.\\|\\)?(?:taskkill(?:\.exe)?)\s*$"
                                   r"|^\s*(?:cmd(?:\.exe)?\s+/c\s+|powershell(?:\.exe)?\s+-\w+\s+\S+\s+)*"
                                   r"(?:&\s*)?(?:[A-Za-z]:\\[^\s]*\\|\.\\|\.\.\\|\\)?(?:taskkill(?:\.exe)?)\s+[\]\[/'\"$-]",
                                   re.I)
# the word anywhere, for the operand-position and subexpression tests
WORD = re.compile(r"\btaskkill(?:\.exe)?\b", re.I)
OPERAND_BEFORE = re.compile(r"(?:Start-Process|-FilePath\s*:?|Invoke-Expression|\biex\b)\s*\(?\s*$", re.I)


def _literal_is_call(text: str, start: int, body: str, quote: str) -> bool:
    """Is this literal a taskkill CALL? (see `literals` for the rule)"""
    if not WORD.search(body):
        return False
    if COMMAND_THEN_ARGUMENT.search(body):
        return True
    # the operand of Start-Process / -FilePath / Invoke-Expression / iex
    if OPERAND_BEFORE.search(text[:start]):
        return True
    # a $(...) subexpression inside a double-quoted string runs, so it is code
    if quote == '"' and "$(" in body and WORD.search(body):
        return True
    return False


def kills_by_taskkill(text: str) -> bool:
    """Whether the script CALLS taskkill, in bare code or inside a literal that is executed (Z-529 v2)."""
    if re.search(r"\btaskkill(?:\.exe)?\b", bare_code(text), re.I):
        return True
    normalised = text.replace("\r\n", "\n")
    for start, body in literals(text):
        quote = normalised[start]
        if _literal_is_call(normalised, start, body, quote):
            return True
    return False


def no_gateway_behind_the_guard(text: str) -> bool:
    """The whole predicate the per-script check applies: no direct launcher start, no taskkill call, no own match.

    It is a function so that a fixture can call the SAME predicate the tree uses. Z-529's mutant M4 replaced the
    taskkill term at the call site with `True` and survived, because every fixture was testing `kills_by_taskkill`
    directly - the helper was pinned and its use was not.
    """
    code = code_of(text)
    return (not DIRECT_START.search(code)
            and not kills_by_taskkill(text)
            and not re.search(r"uvicorn app\\\.main", code))


def analyze_session(text: str) -> list[str]:
    """What is wrong with a session script's use of the guard; [] = nothing."""
    code = code_of(text)
    out = []
    dot, gate, lease = DOT.search(code), GATE.search(code), LEASE.search(code)
    if not dot:
        out.append("does not dot-source gateway_guard.ps1")
    if not gate:
        out.append("has no `if (-not (Test-NoZethusPython)) { exit 4 }` gate")
    if not lease:
        out.append("takes no lease the check can find (`python <lease> acquire`)")
    if dot and gate and dot.start() > gate.start():
        out.append("calls the gate before it dot-sources the guard")
    if gate and lease and gate.start() > lease.start():
        out.append("takes the lease before the gate")
    if DIRECT_START.search(code):
        out.append("starts the gateway through start_backend.ps1 itself instead of Start-OwnGateway")
    if not START_CALL.search(code):
        out.append("never calls Start-OwnGateway")
    if not re.search(r"\bStop-OwnGateway\b", code):
        out.append("never calls Stop-OwnGateway")
    if kills_by_taskkill(text):
        out.append("kills with taskkill itself")
    if re.search(r"uvicorn app\\\.main", code):
        out.append("matches gateway processes by command line itself")
    fn = re.search(r"(?s)function Stop-Gateway \{(.*?)\n\}", code)
    if fn and "Stop-OwnGateway" not in fn.group(1):
        out.append("its Stop-Gateway does not stop through Stop-OwnGateway")
    at = code.rfind("finally {")
    if at < 0 or not re.search(r"\bStop-(?:Own)?Gateway\b", code[at:]):
        out.append("the teardown (finally) does not stop the gateway")
    return out


def analyze_guard(text: str, launcher: str) -> list[str]:
    """What is wrong with the guard itself; [] = nothing."""
    code = code_of(text)
    out = []
    mine = re.search(r"\$script:GatewayFilter = '([^']+)'", code)
    theirs = re.search(r"CommandLine -match '([^']*multiprocessing[^']*)'", launcher)
    if not mine or not theirs or mine.group(1) != theirs.group(1):
        out.append(f"its filter {mine.group(1) if mine else None!r} is not start_backend.ps1's rule-1 filter {theirs.group(1) if theirs else None!r}")
    if len(re.findall(r"\btaskkill\b", code)) != 1 or not re.search(r"if \(Test-OwnAlive \$own\) \{ taskkill /PID \$own\.Id /T /F", code):
        out.append("it must have exactly one taskkill, and that one only on a recorded process that Test-OwnAlive confirms")
    stop = re.search(r"(?s)function Stop-OwnGateway.*?\n\}\n", code)
    if not stop or "Get-ZethusPython" in stop.group(0) or "Win32_Process" in stop.group(0):
        out.append("Stop-OwnGateway scans the process table (it may stop only what was recorded)")
    if not stop or "[int]$Port = 31100" not in stop.group(0):
        out.append("Stop-OwnGateway does not default to the gateway's port 31100 (the sessions call it without one)")
    alive = re.search(r"(?s)function Test-OwnAlive.*?\n\}\n", code)
    if not alive or "CreationDate -eq $own.Created" not in alive.group(0) or "ProcessId=$($own.Id)" not in alive.group(0):
        out.append("Test-OwnAlive does not compare the pid and the creation time")
    start = re.search(r"(?s)function Start-OwnGateway.*?\n\}\n", code)
    if not start:
        out.append("no Start-OwnGateway")
    else:
        body = start.group(0)
        refuse, run = body.find("Get-ZethusPython"), body.find("start_backend.ps1")
        if refuse < 0 or run < 0 or refuse > run or "LASTEXITCODE = 4" not in body[:run]:
            out.append("Start-OwnGateway does not refuse (exit code 4) before it runs the launcher when a Zethus python is alive")
        if "Register-OwnGateway" not in body[run:] or "$global:LASTEXITCODE = $code" not in body[run:]:
            out.append("Start-OwnGateway does not record what it started and pass the launcher's exit code through")
    gate = re.search(r"(?s)function Test-NoZethusPython.*?\n\}\n", code)
    if not gate or "return $false" not in gate.group(0) or "return $true" not in gate.group(0) or "Get-ZethusPython" not in gate.group(0):
        out.append("Test-NoZethusPython does not return false while a Zethus python is alive")
    return out


def ps_parse_errors(path: Path) -> list[str] | None:
    """What PowerShell's own parser says about a script, one string per error ([] = it parses); None when there is no PowerShell."""
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        return None
    code = ("$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile($env:ZT_PS_PATH, [ref]$null, [ref]$e); "
            "if ($e) { $e | ForEach-Object { $_.ToString() }; exit 1 }")
    proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", code], env=dict(os.environ, ZT_PS_PATH=str(path)),
                          capture_output=True, text=True, timeout=120)
    return [] if proc.returncode == 0 else [ln for ln in proc.stdout.splitlines() if ln.strip()] or [f"exit {proc.returncode}"]


# ---------------------------------------------------------------------------------------------------- the behavioural half
SLEEPER = '''import socket, subprocess, sys, time
port = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if port:
    s = socket.socket()
    s.bind(("127.0.0.1", port))
    s.listen()
if len(sys.argv) > 3:       # a child whose command line the guard's filter does not match: only a stop of the whole tree takes it down
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(150)", sys.argv[3]], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
time.sleep(150)
'''

STUB_LAUNCHER = r'''"stub start_backend ran"
Set-Content -Path $env:ZT_STUB_MARK -Value 'ran'
$argString = "`"$env:ZT_SLEEPER`" $env:ZT_OWN $env:ZT_PORT $env:ZT_CHILD"
$null = Start-Process -FilePath $env:ZT_PY -ArgumentList $argString -WindowStyle Hidden -PassThru
Start-Sleep -Milliseconds 800
exit ([int]$env:ZT_STUB_EXIT)
'''

PRELUDE = r'''$ErrorActionPreference = 'Continue'
. $env:ZT_GUARD
$own = $env:ZT_OWN; $foreign = $env:ZT_FOREIGN; $port = [int]$env:ZT_PORT
$script:GatewayFilter = "$own|$foreign"
Set-Location $env:ZT_FAKE_ROOT
function Say($name, $value) { Write-Output "RESULT $name=$value" }
function Count-Token($token) { @(Get-ZethusPython | Where-Object { $_.CommandLine -match $token }).Count }
'''

# the first child: a process of this session's (recorded) and one that is not (never recorded), both alive
CHILD_BESIDE = PRELUDE + r'''
for ($i = 0; $i -lt 40 -and ((Count-Token $own) -lt 1 -or (Count-Token $foreign) -lt 1); $i++) { Start-Sleep -Milliseconds 500 }
Say 'both_visible' (((Count-Token $own) -ge 1) -and ((Count-Token $foreign) -ge 1))

# the gate: false while either is alive
$gate = Test-NoZethusPython
Say 'gate_one_bool' ($gate -is [bool])
Say 'gate_refuses_while_alive' ($gate -eq $false)

# only what was recorded is stopped
Register-OwnGateway -Process @(Get-ZethusPython | Where-Object { $_.CommandLine -match $own })
Say 'recorded' ($script:OwnGateway.Count -ge 1)
$stopped = Stop-OwnGateway -Port $port -WaitSec 20
Say 'stop_one_bool' (($stopped -is [bool]) -and $stopped)
Say 'own_gone' ((Count-Token $own) -eq 0)
Say 'foreign_kept' ((Count-Token $foreign) -ge 1)
Say 'foreign_listener_kept' ($null -ne (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue))
Say 'registry_cleared' ($script:OwnGateway.Count -eq 0)
$gate = Test-NoZethusPython
Say 'gate_refuses_for_a_single_process' ($gate -eq $false)

# nothing recorded, nothing stopped
$null = Stop-OwnGateway -Port $port -WaitSec 5
Say 'empty_registry_stops_nothing' ((Count-Token $foreign) -ge 1)

# a recorded pid whose process is not the one recorded (the pid was reused) is not stopped
$f = @(Get-ZethusPython | Where-Object { $_.CommandLine -match $foreign })[0]
$script:OwnGateway = @([pscustomobject]@{ Id = [int]$f.ProcessId; Created = $f.CreationDate.AddMinutes(-30) })
$null = Stop-OwnGateway -Port $port -WaitSec 5
Say 'recycled_pid_not_stopped' ((Count-Token $foreign) -ge 1)

# the start refuses beside a process that is not this session's, and runs nothing
$global:LASTEXITCODE = 0
Start-OwnGateway $env:ZT_LOG_REFUSED
Say 'start_refused_code' $global:LASTEXITCODE
Say 'start_recorded_nothing' ($script:OwnGateway.Count -eq 0)
Say 'start_ran_no_launcher' (-not (Test-Path $env:ZT_STUB_MARK))
Say 'foreign_still_kept' ((Count-Token $foreign) -ge 1)
'''

# the second child: nothing alive; the launcher (a stub) starts one process, exits with a code of the test's choosing
CHILD_ALONE = PRELUDE + r'''
$script:GatewayFilter = $own
Say 'gate_open_when_none' ((Test-NoZethusPython) -eq $true)
$global:LASTEXITCODE = 0
Start-OwnGateway $env:ZT_LOG_OK
Say 'start_exit_passed_through' $global:LASTEXITCODE
Say 'start_ran_launcher' (Test-Path $env:ZT_STUB_MARK)
Say 'start_recorded_its_process' ($script:OwnGateway.Count -ge 1)
Say 'start_log_has_launcher_output' ([bool]((Get-Content $env:ZT_LOG_OK -Raw) -match 'stub start_backend ran'))
Say 'started_process_alive' ((Count-Token $own) -ge 1)
function Count-Child { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match $env:ZT_CHILD }).Count }
for ($i = 0; $i -lt 40 -and (Count-Child) -lt 1; $i++) { Start-Sleep -Milliseconds 500 }
Say 'child_alive_before_stop' ((Count-Child) -ge 1)
Say 'gate_closes_once_started' ((Test-NoZethusPython) -eq $false)
$stopped = Stop-OwnGateway -Port $port -WaitSec 20
Say 'stop_after_start' (($stopped -eq $true) -and ((Count-Token $own) -eq 0))
Say 'whole_tree_stopped' ((Count-Child) -eq 0)
Say 'listener_gone' ($null -eq (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue))
'''


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sweep(shell: str, tokens: list[str]) -> None:
    """Stop any throwaway process still alive: found by its unique token, nothing else is matched."""
    pattern = "|".join(tokens)
    code = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | "
            "Where-Object { $_.CommandLine -match $env:ZT_SWEEP } | ForEach-Object { taskkill /PID $_.ProcessId /T /F *> $null }")
    subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", code], env=dict(os.environ, ZT_SWEEP=pattern), capture_output=True, text=True, timeout=120)


def behaviour(check) -> None:
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if shell is None:
        print("  [SKIP] the guard's behaviour (no PowerShell on this machine)")
        return
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    own, foreign, child = f"zgown{uuid.uuid4().hex[:12]}", f"zgforeign{uuid.uuid4().hex[:12]}", f"zgchild{uuid.uuid4().hex[:12]}"
    procs: list[subprocess.Popen] = []
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        fake = Path(tmp)
        (fake / "tools" / "ops").mkdir(parents=True)
        (fake / "tools" / "ops" / "start_backend.ps1").write_text(STUB_LAUNCHER, encoding="utf-8")
        (fake / "sleeper.py").write_text(SLEEPER, encoding="utf-8")
        (fake / "beside.ps1").write_text(CHILD_BESIDE, encoding="utf-8")
        (fake / "alone.ps1").write_text(CHILD_ALONE, encoding="utf-8")
        port = free_port()
        mark = fake / "stub_ran.txt"
        env = dict(os.environ, ZT_GUARD=str(GUARD), ZT_OWN=own, ZT_FOREIGN=foreign, ZT_CHILD=child, ZT_PORT=str(port), ZT_FAKE_ROOT=str(fake),
                   ZT_STUB_MARK=str(mark), ZT_SLEEPER=str(fake / "sleeper.py"), ZT_PY=sys.executable, ZT_STUB_EXIT="7",
                   ZT_LOG_REFUSED=str(fake / "start_refused.log"), ZT_LOG_OK=str(fake / "start_ok.log"))

        def run_child(name: str) -> tuple[dict[str, str], str]:
            proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(fake / name)],
                                  capture_output=True, text=True, timeout=300, env=env, cwd=str(fake))
            found = {}
            for ln in proc.stdout.splitlines():
                m = re.match(r"RESULT (\w+)=(.*)$", ln.strip())
                if m:
                    found[m.group(1)] = m.group(2).strip()
            return found, proc.stdout + proc.stderr

        def expect(found: dict, out: str, name: str, want: str, what: str) -> None:
            check(what, found.get(name) == want, f"{name}={found.get(name)!r}, wanted {want!r}; child output: {out[-400:]!r}")

        try:
            hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            procs.append(subprocess.Popen([sys.executable, str(fake / "sleeper.py"), own, "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=hidden))
            procs.append(subprocess.Popen([sys.executable, str(fake / "sleeper.py"), foreign, str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=hidden))
            mine, theirs = procs
            found, out = run_child("beside.ps1")
            expect(found, out, "both_visible", "True", "behaviour: the guard's filter reaches the throwaway processes (the test is not vacuous)")
            expect(found, out, "gate_one_bool", "True", "behaviour: Test-NoZethusPython returns one boolean, nothing else")
            expect(found, out, "gate_refuses_while_alive", "True", "behaviour: the gate is false while a Zethus python is alive, listening or not")
            check("behaviour: the gate names the process that blocks it (its pid)", f"pid {theirs.pid}" in out and f"pid {mine.pid}" in out, f"child output: {out[:600]!r}")
            expect(found, out, "recorded", "True", "behaviour: Register-OwnGateway records the processes it is given")
            expect(found, out, "stop_one_bool", "True", "behaviour: Stop-OwnGateway returns one boolean, true once what it recorded is gone")
            expect(found, out, "own_gone", "True", "behaviour: Stop-OwnGateway stops the processes it recorded")
            expect(found, out, "foreign_kept", "True", "behaviour: it does not stop a Zethus python it did not record")
            expect(found, out, "foreign_listener_kept", "True", "behaviour: it does not wait for, or stop, another process's listener on the port")
            expect(found, out, "registry_cleared", "True", "behaviour: the record is cleared once it is stopped (a second call has nothing to stop)")
            expect(found, out, "gate_refuses_for_a_single_process", "True", "behaviour: the gate is false for one live process as for two")
            expect(found, out, "empty_registry_stops_nothing", "True", "behaviour: with nothing recorded, Stop-OwnGateway stops nothing")
            expect(found, out, "recycled_pid_not_stopped", "True", "behaviour: a recorded pid whose process has another creation time (a reused pid) is not stopped")
            expect(found, out, "start_refused_code", "4", "behaviour: Start-OwnGateway beside a process that is not its own exits 4")
            expect(found, out, "start_recorded_nothing", "True", "behaviour: a refused start records nothing")
            expect(found, out, "start_ran_no_launcher", "True", "behaviour: a refused start does not run the launcher")
            expect(found, out, "foreign_still_kept", "True", "behaviour: a refused start leaves the other process alone")
            refused = (fake / "start_refused.log").read_text(encoding="utf-8", errors="replace") if (fake / "start_refused.log").exists() else ""
            check("behaviour: the refusal says why in the gateway start log (the process it saw)", "refused" in refused and f"pid {theirs.pid}" in refused, f"log: {refused[:300]!r}")
            check("behaviour: the process that was not recorded is alive afterwards, seen from outside", theirs.poll() is None, f"exit {theirs.poll()}")
            check("behaviour: the process that was recorded is gone afterwards, seen from outside", mine.poll() is not None, "still running")
            theirs.kill()
            theirs.wait(timeout=30)
            sweep(shell, [own, foreign, child])
            if mark.exists():
                mark.unlink()
            found, out = run_child("alone.ps1")
            expect(found, out, "gate_open_when_none", "True", "behaviour: the gate is open when no Zethus python is alive")
            expect(found, out, "start_exit_passed_through", "7", "behaviour: Start-OwnGateway passes the launcher's exit code through")
            expect(found, out, "start_ran_launcher", "True", "behaviour: with nothing beside it, Start-OwnGateway runs the launcher")
            expect(found, out, "start_recorded_its_process", "True", "behaviour: Start-OwnGateway records the process the launcher started, even when the launcher exits non-zero")
            expect(found, out, "start_log_has_launcher_output", "True", "behaviour: the launcher's output lands in the log")
            expect(found, out, "started_process_alive", "True", "behaviour: the process the launcher started is alive after the start returns")
            expect(found, out, "child_alive_before_stop", "True", "behaviour: the started process has a child the guard's filter does not match (the test of the tree is not vacuous)")
            expect(found, out, "gate_closes_once_started", "True", "behaviour: the gate closes while the session's own gateway is alive (a second session cannot start beside it)")
            expect(found, out, "stop_after_start", "True", "behaviour: Stop-OwnGateway stops what Start-OwnGateway recorded")
            expect(found, out, "whole_tree_stopped", "True", "behaviour: it stops the whole tree of what it recorded (the children too, matched by the filter or not)")
            expect(found, out, "listener_gone", "True", "behaviour: its listener is gone when Stop-OwnGateway returns")
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            sweep(shell, [own, foreign, child])


# ---------------------------------------------------------------------------------------------------- the self-test
def self_test(static_only: bool = False) -> int:
    failures = 0
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)

    def check(what: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + ("" if ok else f"  -- {detail}"))
        failures += 0 if ok else 1

    # the guard
    guard_text = GUARD.read_text(encoding="utf-8")
    launcher_text = LAUNCHER.read_text(encoding="utf-8")
    found = analyze_guard(guard_text, launcher_text)
    check("the guard is built as designed: the launcher's filter, one taskkill on a confirmed record, no scan in the stop, creation time in the identity, refusal before the launch",
          found == [], f"{found}")
    # the detector is not a rubber stamp: each fault in a copy of the guard is flagged
    faults = {
        "a filter that is not the launcher's": lambda t: t.replace("multiprocessing\\.spawn", "multiprocessing_spawn", 1),
        "a second taskkill": lambda t: t + "\nfunction Kill-All { taskkill /PID 1 /T /F }\n",
        "a stop that scans the process table": lambda t: t.replace("foreach ($own in @($script:OwnGateway)) {",
                                                                  "foreach ($own in @(Get-ZethusPython | ForEach-Object { [pscustomobject]@{ Id = $_.ProcessId; Created = $_.CreationDate } })) {", 1),
        "an identity by pid alone": lambda t: t.replace("-and ($cim.CreationDate -eq $own.Created)", "", 1),
        "a start that launches before it looks": lambda t: t.replace("$foreign = @(Get-ZethusPython)", "$foreign = @()", 1),
        "a start that does not pass the exit code through": lambda t: t.replace("$global:LASTEXITCODE = $code", "", 1),
        "a gate that never refuses": lambda t: t.replace("return $false", "return $true", 1),
        "a stop that defaults to another port": lambda t: t.replace("[int]$Port = 31100", "[int]$Port = 31101", 1),
    }
    for what, mutate in faults.items():
        broken = mutate(guard_text)
        check(f"the guard check flags {what}", broken != guard_text and analyze_guard(broken, launcher_text) != [], "not flagged" if broken != guard_text else "the fault did not apply")

    # the scripts
    texts = {}
    for name in SESSIONS:
        path = HERE / name
        if not path.exists():
            check(f"{name} exists", False, str(path))
            continue
        texts[name] = path.read_text(encoding="utf-8")
        found = analyze_session(texts[name])
        check(f"{name}: dot-sources the guard, gates before the lease, starts and stops only through it", found == [], f"{found}")
    others = [p for p in sorted(HERE.glob("*.ps1")) if p.name != GUARD.name and p.name not in SESSIONS]
    for p in others:
        # Z-529: the predicate reads the code with its literals stripped, not the raw text, so a returned string
        # that NAMES a kill is not a kill. The predicate is a function so the fixtures below call the same one.
        check(f"{p.name}: starts no gateway behind the guard's back and kills no process by taskkill",
              no_gateway_behind_the_guard(p.read_text(encoding="utf-8")))
    sample = texts.get("prestage_session.ps1") or next(iter(texts.values()), "")
    synthetic = {
        "the gate dropped": lambda t: t.replace("if (-not (Test-NoZethusPython)) { exit 4 }", "", 1),
        "the guard not dot-sourced": lambda t: re.sub(r'(?m)^\. "\$PSScriptRoot\\gateway_guard\.ps1".*$', "", t, count=1),
        "the gate after the lease": lambda t: t.replace("if (-not (Test-NoZethusPython)) { exit 4 }", "", 1) + "\nif (-not (Test-NoZethusPython)) { exit 4 }\n",
        "a direct launcher start": lambda t: re.sub(r'(?m)^(\s*)Start-OwnGateway ("[^"\n]+")', r"\1powershell -NoProfile -File tools\\ops\\start_backend.ps1 *> \2", t, count=1),
        "a taskkill of its own": lambda t: t.replace("return (Stop-OwnGateway)", "Get-Process python | ForEach-Object { taskkill /PID $_.Id /T /F }", 1),
        "a Stop-Gateway that does not use the guard": lambda t: t.replace("return (Stop-OwnGateway)", "return $true", 1),
        "a teardown without a stop": lambda t: t[:t.rfind("finally {")] + "finally {\n    $x = 1\n}\n" if "finally {" in t else t,
    }
    for what, mutate in synthetic.items():
        broken = mutate(sample)
        check(f"the session check flags {what}", broken != sample and analyze_session(broken) != [], "not flagged" if broken != sample else "the fault did not apply")

    # Z-529 v2: the word in a STRING is not a call, but a CALL WRITTEN IN A STRING still is. v1 got the first half
    # and lost the second: every fixture below had the call in bare code, so `cmd /c "taskkill ..."` read clean.
    # Argon's six (02:36) and his four, all RED; the returned string and the two prose forms, CLEAN.
    FIXTURES = {
        # --- CLEAN: a word that names a kill, never executes one --------------------------------
        "a returned string that names the word": ("$x = 1\nreturn 'ended by taskkill (no /F needed)'\n", True),
        "a comment that names the word": ("# we never run taskkill here\n$x = 1\n", True),
        "a block comment that names it": ("<# legacy: taskkill /PID 1 /T /F #>\n$x = 1\n", True),
        "a double-quoted message that names it": ('$why = "stopped by taskkill during teardown"\n', True),
        "a help string that starts with the word but is not called": ('Write-Host "taskkill is how the guard stops it"\n', True),
        # --- RED: a call inside a literal (Argon's six, all four that a literal can carry) ------
        "cmd /c with a double-quoted call": ('cmd /c "taskkill /F /PID 1"\n', False),
        "the call operator on a quoted command": ("& 'taskkill' /F /PID 1\n", False),
        "Invoke-Expression on a double-quoted call": ('Invoke-Expression "taskkill /F /PID 1"\n', False),
        "a $(...) subexpression in a double-quoted string": ('"$(taskkill /F /PID 1)"\n', False),
        "a full path in a double-quoted call": ('& "C:\\Windows\\System32\\taskkill.exe" /F /PID 1\n', False),
        "Start-Process with a quoted file path": ("Start-Process -FilePath 'taskkill.exe' -ArgumentList '/F /PID 1'\n", False),
        # operand-only: the literal does NOT start with the command, so only the -FilePath/Start-Process rule catches it
        "Start-Process with a variable command in a quoted path": ("Start-Process -FilePath \"$env:SystemRoot\\System32\\taskkill.exe\"\n", False),
        "Invoke-Expression on a quoted expression that does not start with the command": ('Invoke-Expression "Start-Sleep 1; taskkill /F /PID 1"\n', False),
        # --- RED: the bare forms (v1's) --------------------------------------------------------
        "a bare call": ("taskkill /PID 1 /T /F\n", False),
        "a bare call with a quoted argument": ('taskkill /PID "$own" /T /F\n', False),
        "a bare call inside a ForEach": ("Get-Process python | ForEach-Object { taskkill /PID $_.Id /T /F }\n", False),
        "a bare call after a string on the same line": ("$m = 'x'; taskkill /PID 1 /T /F\n", False),
        "Start-Process taskkill with -ArgumentList": ("Start-Process taskkill -ArgumentList '/F','/PID','1'\n", False),
        "a bare call operator": ("& taskkill /F /PID 1\n", False),
    }
    for what, (body, must_be_clean) in FIXTURES.items():
        # through the SAME predicate the per-script check calls, so a mutant that drops the term at the call site
        # cannot survive by leaving the helper intact (found by mutant M4)
        clean = no_gateway_behind_the_guard(body)
        check(f"Z-529 the taskkill test reads {what} as {'clean' if must_be_clean else 'a kill'}",
              clean is must_be_clean, f"no_gateway_behind_the_guard={clean}")

    # and the real file, which is the case that was red: it holds the word in a returned string and calls nothing.
    # NOTE: this row is a READING, not a gate. Argon neutralises this word when he injects a call to test the check,
    # and with the word gone the row is simply not applicable - it must not report a FAIL and drown the table (it did
    # at 02:47, and the baseline row read red for a reason that had nothing to do with the patch).
    cell = HERE / "cell_session.ps1"
    if cell.exists():
        cell_text = cell.read_text(encoding="utf-8")
        has_word = re.search(r"\btaskkill\b", cell_text, re.I) is not None
        calls_it = kills_by_taskkill(cell_text)
        if not has_word:
            print("  [SKIP] Z-529 cell_session.ps1 mentions the word but calls no taskkill  --  the word is not in this "
                  "copy (neutralised for an injection run); the row does not apply")
        elif calls_it:
            check("Z-529 cell_session.ps1 mentions the word but calls no taskkill (the case that failed on a clean tree)",
                  False, "the file CALLS taskkill - the check should be red on it, so this fixture is wrong")
        else:
            check("Z-529 cell_session.ps1 mentions the word but calls no taskkill (the case that failed on a clean tree)", True)

    # the parser: every script parses, and the parse check is not a rubber stamp
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        slip = Path(tmp) / "slip.ps1"
        slip.write_text("param([string]$Tag)\nif ($Tag -eq 'x' {\n  Write-Host 'unclosed'\n}\n", encoding="utf-8")
        caught = ps_parse_errors(slip)
    if caught is None:
        print("  [SKIP] the scripts parse under PowerShell's own parser (no PowerShell on this machine)")
    else:
        check("a script with a syntax slip is caught by the parse check", bool(caught))
        for p in [GUARD] + [HERE / n for n in SESSIONS if (HERE / n).exists()]:
            errors = ps_parse_errors(p)
            check(f"{p.name} parses under PowerShell's own parser", errors == [], f"{(errors or [])[:3]}")

    if not static_only:
        behaviour(check)
    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--self-test", action="store_true", help="the guard and every session script that starts a gateway, hermetic")
    ap.add_argument("--static-only", action="store_true", help="with --self-test: only the text half and the parse check (no throwaway process)")
    args = ap.parse_args()
    if args.self_test:
        return self_test(static_only=args.static_only)
    ap.error("--self-test is the only mode")
    return 2


if __name__ == "__main__":
    sys.exit(main())
