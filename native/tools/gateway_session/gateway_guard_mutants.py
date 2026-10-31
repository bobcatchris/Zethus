"""Mutation check for the gateway guard (Z-195): the proof that gateway_guard_check.py would notice if the guard, a session script's use of it, or the
host-memory stamp were wrong.

Each mutant is ONE edit of gateway_guard.ps1 (run against the full self-test, throwaway processes included), of one session script (run against the
static half) or of the host-memory stamp in prestage_check.py / prestage_session.ps1 (run against prestage_check.py's own self-test). The check must
go red on a [FAIL] row; a crash does not count as a kill, and a mutant whose find string is no longer in its file is reported as NOT APPLIED (so the
table cannot silently rot). Every file is restored byte for byte after each mutant (the hash is verified).

    python native/tools/gateway_session/gateway_guard_mutants.py            # every mutant
    python native/tools/gateway_session/gateway_guard_mutants.py NAME ...   # only these

Exit 0 when every mutant was killed. The files are edited in place while this runs: run it on a tree nobody else reads from (a lane). If it is
interrupted, `git diff` shows what was left. The guard's tests run against throwaway processes named by a unique token, through the guard's filter
variable; no mutant here replaces that filter with a pattern that could match a real process, and none may be added that does. Results go to
Temp/gateway_guard_mutants.json under this tree (gitignored)."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

GS = Path(__file__).resolve().parent
LANE = GS.parents[2]
GUARD = GS / "gateway_guard.ps1"
CHECK = GS / "gateway_guard_check.py"
PRESTAGE_CHECK = GS / "prestage_check.py"
PRESTAGE = GS / "prestage_session.ps1"
PY = sys.executable

FULL = [PY, str(CHECK), "--self-test"]
STATIC = [PY, str(CHECK), "--self-test", "--static-only"]
STAMP = [PY, str(PRESTAGE_CHECK), "--self-test"]

GATE = "if (-not (Test-NoZethusPython)) { exit 4 }"
OLD_KILL = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue |\n"
            "        Where-Object { $_.CommandLine -match 'uvicorn app\\.main' } |\n"
            "        ForEach-Object { taskkill /PID $_.ProcessId /T /F *> $null }")

# (name, file, find, replace, what it models, the command that must go red)
M = [
    # ---- the guard itself
    ("G01-filter-drifts-from-the-launcher", GUARD, "multiprocessing\\.spawn|app\\.engine'", "multiprocessing_spawn|app\\.engine'", "the guard's filter is no longer the launcher's rule-1 filter", FULL),
    ("G03-gate-never-refuses", GUARD, "    return $false\n}\n\nfunction Register-OwnGateway", "    return $true\n}\n\nfunction Register-OwnGateway", "Test-NoZethusPython returns true with a gateway alive", FULL),
    ("G04-gate-names-nothing", GUARD, 'possibly still starting and not yet on 31100: $(Format-ZethusPython $live)"', 'possibly still starting"', "the refusal does not say which process blocks it", FULL),
    ("G05-format-omits-pid", GUARD, '"pid $($_.ProcessId) (started', '"proc (started', "the process list carries no pid", FULL),
    ("G06-identity-by-pid-alone", GUARD, "-and ($cim.CreationDate -eq $own.Created)", "", "a reused pid is taken for the recorded process", FULL),
    ("G07-always-alive", GUARD, "return [bool]($cim -and ($cim.CreationDate -eq $own.Created))", "return $true", "Test-OwnAlive reads true for any record", FULL),
    ("G08-kill-unconfirmed", GUARD, "if (Test-OwnAlive $own) { taskkill /PID $own.Id /T /F *> $null }", "if ($true) { taskkill /PID $own.Id /T /F *> $null }", "the stop kills a record without confirming it names the process", FULL),
    ("G09-no-tree", GUARD, "taskkill /PID $own.Id /T /F", "taskkill /PID $own.Id /F", "the stop leaves the children of what it recorded", FULL),
    ("G11-start-never-refuses", GUARD, "if ($foreign.Count -gt 0) {", "if ($false) {", "the start runs the launcher beside a process that is not its own", FULL),
    ("G12-refusal-exit-3", GUARD, "$global:LASTEXITCODE = 4", "$global:LASTEXITCODE = 3", "the refusal exits with another code than the sessions' 4", FULL),
    ("G13-refusal-silent", GUARD, '[IO.File]::WriteAllText($LogPath, $why + "`r`n", (New-Object System.Text.UTF8Encoding($false)))', "$null = $why", "the refusal leaves no reason in the gateway start log", FULL),
    ("G14-start-records-nothing", GUARD, "    Register-OwnGateway\n    $global:LASTEXITCODE = $code", "    $global:LASTEXITCODE = $code", "the start does not record what it started (nothing for the teardown to stop)", FULL),
    ("G15-exit-code-lost", GUARD, "$global:LASTEXITCODE = $code", "$null = $code", "the launcher's exit code is not handed back to the session", FULL),
    ("G16-creation-time-not-recorded", GUARD, "Created = $p.CreationDate }", "Created = 0 }", "the record carries no creation time to compare", FULL),
    ("G18-registry-kept", GUARD, "{ $script:OwnGateway = @(); return $true }", "{ return $true }", "a stopped gateway stays on the record", FULL),
    ("G19-stop-returns-nothing", GUARD, "{ $script:OwnGateway = @(); return $true }", "{ $script:OwnGateway = @(); return }", "Stop-OwnGateway hands back nothing the session can read", FULL),
    ("G20-waits-for-any-listener", GUARD, "Where-Object { $ids -contains $_.OwningProcess }", "Where-Object { $true }", "the stop waits for another process's listener on the port", FULL),
    ("G21-single-process-passes-the-gate", GUARD, "if ($live.Count -eq 0) { return $true }", "if ($live.Count -le 1) { return $true }", "the gate lets one live Zethus python through", FULL),
    ("G23-stale-record-waited-for", GUARD, "$mine = @($script:OwnGateway | Where-Object { Test-OwnAlive $_ })", "$mine = @($script:OwnGateway)", "a record naming a reused pid is waited for as if it were ours", FULL),
    ("G25-launcher-path-wrong", GUARD, "tools\\ops\\start_backend.ps1 *> $LogPath", "tools\\ops\\start_backend_x.ps1 *> $LogPath", "the start runs a launcher that is not there", FULL),
    ("G27-stop-port-default", GUARD, "[int]$Port = 31100", "[int]$Port = 31101", "the stop waits on the Studio's port instead of the gateway's", FULL),
    # ---- the scripts' use of it
    ("S01-prestage-no-gate", GS / "prestage_session.ps1", GATE, "", "a session takes the lease without the live-python gate", STATIC),
    ("S02-session-guard-not-loaded", GS / "session.ps1", '. "$PSScriptRoot\\gateway_guard.ps1"', '. "$PSScriptRoot\\gateway_guards.ps1"', "the guard is dot-sourced from a path that is not there", STATIC),
    ("S03-legacy-direct-start", GS / "legacy_session.ps1", 'Start-OwnGateway "$log\\gateway_start.log"', 'powershell -NoProfile -File tools\\ops\\start_backend.ps1 *> "$log\\gateway_start.log"', "a session starts its gateway behind the guard's back", STATIC),
    ("S04-adapter-old-kill", GS / "adapter_session.ps1", "[void](Stop-OwnGateway)", OLD_KILL, "the old command-line kill is back in a teardown", STATIC),
    ("S05-bank-stop-does-nothing", GS / "bank_session.ps1", "    return (Stop-OwnGateway)", "    return $true", "Stop-Gateway no longer stops anything", STATIC),
    ("S06-h3-gate-exit-5", GS / "h3_official.ps1", GATE, "if (-not (Test-NoZethusPython)) { exit 5 }", "the gate exits with a code the sessions' table does not name", STATIC),
    ("S07-release-stop-does-nothing", GS / "release_session.ps1", "    return (Stop-OwnGateway)", "    return $true", "Stop-Gateway no longer stops anything", STATIC),
    ("S08-preset-guard-not-loaded", GS / "preset_session.ps1", '. "$PSScriptRoot\\gateway_guard.ps1"', '$null = "$PSScriptRoot\\gateway_guard.ps1"', "the guard is named but never loaded", STATIC),
    ("S10-session-teardown-no-stop", GS / "session.ps1", "[void](Stop-OwnGateway)", "$null = 0", "the teardown does not stop the gateway", STATIC),
    ("S11-legacy-gate-never-true", GS / "legacy_session.ps1", GATE, "if ($false -and -not (Test-NoZethusPython)) { exit 4 }", "the gate is written but cannot fire", STATIC),
    ("S12-adapter-never-starts", GS / "adapter_session.ps1", 'Start-OwnGateway "$log\\gateway_start.log"', "$LASTEXITCODE = 0", "the session never starts through the guard", STATIC),
    # ---- the host-memory stamp (prestage session and its judge)
    ("R01-ram-cell-blank", PRESTAGE_CHECK, "    return f\"{m['available_gb']:g}/{m['free_gb']:g}/{m['standby_gb']:g}\"", '    return "-"', "the table prints no host memory", STAMP),
    ("R02-report-drops-stamp", PRESTAGE_CHECK, '**fx[j["id"]], "host_memory_before": j.get("host_memory_before"),', '**fx[j["id"]], "host_memory_before": None,', "the report row loses the leg's reading", STAMP),
    ("R03-loader-drops-stamp", PRESTAGE_CHECK, '"host_memory_before": leg.get("host_memory_before")})', '"host_memory_before": None})', "the command does not read the stamp from legs.json", STAMP),
    ("R04-script-drops-stamp", PRESTAGE, "host_memory_before = $memBefore })", "})", "the session does not write the stamp into the leg", STAMP),
    ("R05-script-reads-nothing", PRESTAGE, "$memBefore = Get-HostMemory", "$memBefore = $null", "the session reads no host memory before a job", STAMP),
    ("R06-standby-understated", PRESTAGE, "($m.StandbyCacheCoreBytes + $m.StandbyCacheNormalPriorityBytes + $m.StandbyCacheReserveBytes)", "($m.StandbyCacheCoreBytes)", "the standby cache reads as the core share only", STAMP),
]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(cmd: list[str], timeout: int) -> tuple[int, str, bool]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(LANE))
        fails = [ln.strip() for ln in proc.stdout.splitlines() if "[FAIL]" in ln]
        crashed = "Traceback" in proc.stderr or "Traceback" in proc.stdout
        return proc.returncode, " | ".join(f[:150] for f in fails[:3]) or proc.stderr.strip()[-220:], crashed
    except subprocess.TimeoutExpired:
        return 124, "the check timed out", True


def main() -> int:
    only = set(sys.argv[1:])
    files = {m[1] for m in M}
    originals = {p: p.read_bytes() for p in files}
    hashes = {p: sha(b) for p, b in originals.items()}
    results = []
    for name, target, find, replace, expect, cmd in M:
        if only and name not in only:
            continue
        text = originals[target].decode("utf-8")
        crlf = "\r\n" in text
        f, r = (find.replace("\n", "\r\n"), replace.replace("\n", "\r\n")) if crlf else (find, replace)
        count = text.count(f)
        if count != 1:
            print(f"[{name}] NOT APPLIED: the find string occurs {count} times", flush=True)
            results.append({"mutant": name, "verdict": "not applied", "count": count})
            continue
        start = time.time()
        try:
            target.write_bytes(text.replace(f, r).encode("utf-8"))
            code, why, crashed = run(cmd, 300)
        finally:
            target.write_bytes(originals[target])
            if sha(target.read_bytes()) != hashes[target]:
                raise SystemExit(f"restore of {target} failed")
        verdict = "SURVIVED" if code == 0 else ("KILLED" if not crashed or "[FAIL]" in why else "CRASHED")
        print(f"[{name}] {verdict} (exit {code}, {time.time() - start:.0f} s)  models: {expect}\n      {why}", flush=True)
        results.append({"mutant": name, "verdict": verdict, "exit": code, "why": why, "models": expect})
    out = LANE / "Temp" / "gateway_guard_mutants.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    bad = [x["mutant"] for x in results if x["verdict"] != "KILLED"]
    print(f"mutants: {len(results)}, killed: {sum(1 for x in results if x['verdict'] == 'KILLED')}, others: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
