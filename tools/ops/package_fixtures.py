"""Z-257 package fixtures (msg-066 item 5; audit ratified msg-128 section 1).

The judges were authored 2026-11-01 under the soak window; the live arms were wired
at the close and first executed 2026-11-02 (receipts by 2026-11-02 12:00). CPU-only,
mock core - none of these fixtures touches the card (the live arms drive the mock
backend: the conformance core hosted in a subprocess, production gateway code).

The shipped package is the assembled working set (audit, ratified): the checkout,
the built frontend/dist, a ROCm Python resolved by the chain, the native core and
plugin DLLs from the build trees, checkpoints that live outside it, and the optional
portable exe. No installer exists by design (src-tauri bundle.active is false).

Five fixtures:
  F1 install-shape        - the assembled set resolves: every component present,
                            and a start through each documented launcher
                            (start_backend.ps1, backend/run-backend.bat) reports
                            `limits.vram_shared_accounting: pinned` on the health block
                            (msg-128 1a: Finding A's check at package level).
  F2 upgrade-preserves    - state written by the old set survives reassembly
                            byte-for-byte, except what the inventory names volatile.
                            Pinned as INTENDED (msg-128 1b): the memory-profile
                            override is in-memory only (config._USER_MEMORY_PROFILE);
                            a gateway restart returns the split defaults
                            (image Profile 1, video Profile 4). Persisting it is a
                            feature request for the owner, never a fixture.
  F3 uninstall-complete   - after the documented removal, nothing of the package
                            remains outside the named external state.
  F4 crash-recovery       - the centre: gateway and core killed BY PID mid-job;
                            the next start leaves no staging directory, no lease
                            and no zombie process (Z-241/Z-228 at package level),
                            including the Z-295 stale-lease shape: a dead pid's
                            gpu.lock is taken over and kept aside as
                            gpu.lock.stale.<the taker's pid> (msg-128 1c; the
                            taker's, as tools/ops/gpu_lease.py names it).
  F5 rollback-refusal     - assembling an older checkout over state written by a
                            newer one refuses and names both heads; it never
                            silently downgrades state.

Finding B (no gateway version surface): fixtures assert against checkout state -
`git rev-parse HEAD` and the core exe's stamp - and say so in their receipts.

The pure judges (inventory, preservation, leftovers, rollback, stale-takeover
shape) are exercised by --self-test on synthetic trees; the live arms (launcher
starts, the mid-job kill) sit behind --live and are executed at the close.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def _shared_root() -> Path:
    """The shared checkout of this tree (a land worktree's git-common-dir names it).

    The ROCm venv is a checkout-level artifact (gitignored), so a lane worktree has
    none; the interpreter the fixture drives is the shared checkout's, exactly as
    start_backend.ps1's chain resolves it there."""
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
                             capture_output=True, text=True, timeout=30, check=False).stdout.strip()
        if out:
            common = Path(out)
            if not common.is_absolute():
                common = (ROOT / common).resolve()
            return common.parent
    except Exception:
        pass
    return ROOT


SHARED_ROOT = _shared_root()
VENV_PY = next((c for c in (ROOT / "backend" / ".venv" / "Scripts" / "python.exe",
                            SHARED_ROOT / "backend" / ".venv" / "Scripts" / "python.exe") if c.is_file()),
               ROOT / "backend" / ".venv" / "Scripts" / "python.exe")
GATEWAY_PORT = 31100

# The state inventory (audit section 2): path -> preserved across upgrade?
# volatile = named, expected to change or vanish; everything else must survive.
STATE_INVENTORY = {
    "outputs/": "preserved",                    # receipts, soaks, generations
    "backend/logs/": "volatile",                # runtime logs rotate
    "Temp/desktop-profile/": "preserved",       # WebView2 profile: localStorage stores
    "Temp/gpu.lock": "volatile",                # runtime lease, never shipped state
    "Temp/gpu_jobs/": "volatile",
    "Temp/ipc_text_cache/": "volatile",
    "Temp/native_core/": "volatile",            # PID registry of running cores
    "backend/app/presets/": "shipped",          # globbed read-only at startup
}

# What an uninstall must leave: only state outside the package (external ckpts).
UNINSTALL_SURVIVORS = ("ckpts-external",)


def preserved_after_upgrade(before: dict, after: dict, inventory=STATE_INVENTORY) -> list[str]:
    """Names of preserved entries that changed or vanished across a reassembly.

    Only what the old set wrote can change or vanish: a preserved path that `before`
    never held (a fixture that wrote nothing there) asks nothing of the new set."""
    problems = []
    for path, kind in inventory.items():
        if kind != "preserved" or before.get(path) is None:
            continue
        if path not in after:
            problems.append(f"preserved state vanished on upgrade: {path}")
        elif after[path] != before[path]:
            problems.append(f"preserved state changed on upgrade: {path}")
    return problems


def uninstall_leftovers(remaining: list[str], survivors=UNINSTALL_SURVIVORS) -> list[str]:
    """Package files left after the documented removal, minus the named survivors."""
    return [p for p in remaining if p not in survivors]


def rollback_refusal(installed_head: str, state_head: str, installed_is_ancestor: bool | None) -> dict:
    """Older-over-newer refuses; same or newer proceeds. Both heads always named.

    Which is older is history, not the order of two hashes: the fixture answers it with
    `git merge-base --is-ancestor <installed> <state>` (exit 0 -> True, 1 -> False) and
    passes the answer in. None means git could not say (a head this clone does not
    have): the state is never downgraded on a guess, so that refuses too."""
    refuse = bool(installed_head and state_head and installed_head != state_head
                  and installed_is_ancestor is not False)
    if refuse and installed_is_ancestor is None:
        reason = "the order of the two heads is not known; refusing rather than risk a downgrade"
    elif refuse:
        reason = "the state was written by a newer checkout; refusing to downgrade it"
    else:
        reason = "the checkout is the state's own, or not older than it"
    return {"refuse": refuse, "installed_head": installed_head, "state_head": state_head, "reason": reason}


def stale_takeover_shape(lock: dict, holder_alive: bool, taker_pid: int) -> dict:
    """Z-295's crash shape: a live holder is never taken over; a dead pid's lease is
    moved aside atomically before the exclusive create, under the TAKER's pid
    (gpu.lock.stale.<taker_pid>: tools/ops/gpu_lease.py names it with os.getpid());
    the dead holder's pid is in the kept file, and is returned here as holder_pid."""
    if holder_alive:
        return {"take_over": False, "reason": "the holder is alive; the lease is a refusal"}
    return {"take_over": True, "aside": f"gpu.lock.stale.{taker_pid}", "holder_pid": lock.get("pid"),
            "reason": "the holder's pid is gone; the stale lease is kept aside for audit"}


def fixture_verdict(name: str, problems: list[str], detail: dict | None = None) -> dict:
    return {"fixture": name, "ok": not problems, "problems": problems, "detail": detail or {}}


def self_test() -> int:
    cases = []

    def case(name, got, want):
        cases.append((name, got == want))

    inv = STATE_INVENTORY
    case("F2 clean upgrade preserves",
         preserved_after_upgrade({"outputs/": "a", "Temp/desktop-profile/": "b"},
                                 {"outputs/": "a", "Temp/desktop-profile/": "b"}, inv), [])
    case("F2 MUTANT upgrade rewrites receipts: that rewrite is named, and only it",
         preserved_after_upgrade({"outputs/": "a", "Temp/desktop-profile/": "b"},
                                 {"outputs/": "CHANGED", "Temp/desktop-profile/": "b"}, inv),
         ["preserved state changed on upgrade: outputs/"])
    case("F2 MUTANT upgrade drops the profile store: that drop is named, and only it",
         preserved_after_upgrade({"outputs/": "a", "Temp/desktop-profile/": "b"},
                                 {"outputs/": "a"}, inv),
         ["preserved state vanished on upgrade: Temp/desktop-profile/"])
    case("F2 volatile lease may vanish",
         preserved_after_upgrade({"Temp/gpu.lock": "x"}, {}, inv), [])
    case("F2 a preserved path the old set never wrote asks nothing of the new one",
         preserved_after_upgrade({"outputs/": "a"}, {"outputs/": "a"}, inv), [])

    case("F3 complete uninstall leaves nothing",
         uninstall_leftovers(["ckpts-external"]), [])
    case("F3 MUTANT uninstall leaves the core behind",
         uninstall_leftovers(["ckpts-external", "Temp/build/windows-msvc-hip-release/bin/zethus-core.exe"]) != [], True)

    case("F5 same head proceeds", rollback_refusal("abc123", "abc123", False)["refuse"], False)
    case("F5 MUTANT older over newer refuses, though its hash sorts after the state's",
         rollback_refusal("zzz999", "aaa000", True)["refuse"], True)
    case("F5 newer over older proceeds, though its hash sorts before the state's",
         rollback_refusal("aaa000", "zzz999", False)["refuse"], False)
    case("F5 an order git could not give refuses rather than guess",
         rollback_refusal("aaa000", "zzz999", None)["refuse"], True)
    refusal = rollback_refusal("zzz999", "aaa000", True)
    case("F5 refusal names both heads", (refusal["installed_head"], refusal["state_head"]), ("zzz999", "aaa000"))

    case("F4 live holder never taken over",
         stale_takeover_shape({"pid": 42}, True, 7)["take_over"], False)
    case("F4 dead holder taken over, kept aside under the taker's pid, as gpu_lease.py names it",
         stale_takeover_shape({"pid": 42}, False, 7)["aside"], "gpu.lock.stale.7")
    taken = stale_takeover_shape({"pid": 42}, False, 7)
    case("F4 the dead holder's pid is the verdict's holder_pid, and not in the aside's name",
         (taken["holder_pid"], taken["aside"].endswith(".42")), (42, False))

    failed = [n for n, ok in cases if not ok]
    for n, ok in cases:
        print(f"  {'PASS' if ok else 'RED '}  {n}")
    print(f"[{len(cases) - len(failed)} PASS / {len(failed)} FAIL] package_fixtures --self-test")
    return 1 if failed else 0


# --------------------------------------------------------------------------------------------------
# the live arms: executed at the close (Z-257 row: receipts on disk by 2026-11-02 12:00). CPU-only -
# the core is the conformance mock (app.engine.ipc.mock_core) hosted in a subprocess, the gateway is
# the production one, and nothing posts a job that can reach the card. The runner refuses while a GPU
# lease is held or the gateway port is owned, so it only ever runs in a window-free slot.

LIVE_SCHEMA = "zethus.package-fixtures-live/1"
MODEL_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
FAMILY = "ltx25_distilled"


def _record(results: list, name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def _http_json(method: str, url: str, body: dict | None = None, timeout: float = 10.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"raw": raw[:300]}


def _health(port: int, timeout: float = 5.0) -> dict | None:
    try:
        status, payload = _http_json("GET", f"http://127.0.0.1:{port}/api/v1/system/health", timeout=timeout)
    except Exception:
        return None
    return payload if status == 200 and isinstance(payload, dict) else None


def _wait_health(port: int, timeout_s: float, pinned: bool = False) -> dict | None:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        last = _health(port)
        if last is not None and (not pinned
                                 or (last.get("limits") or {}).get("vram_shared_accounting") == "pinned"):
            return last
        time.sleep(2.0)
    return last


def _port_owner_pid(port: int) -> int | None:
    import psutil
    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN:
                return conn.pid
    except Exception:
        return None
    return None


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    import psutil
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def _stop_pid_tree(pid: int, timeout_s: float = 25.0) -> list[int]:
    """Stop a process and its children BY PID (R1 - never by name); returns every pid acted on."""
    import psutil
    acted: list[int] = []
    try:
        root = psutil.Process(pid)
    except Exception:
        return acted
    try:
        targets = root.children(recursive=True)
    except Exception:
        targets = []
    targets.append(root)
    for proc in targets:
        try:
            proc.terminate()
            acted.append(proc.pid)
        except Exception:
            pass
    _gone, alive = psutil.wait_procs(targets, timeout=timeout_s)
    for proc in alive:
        try:
            proc.kill()
            if proc.pid not in acted:
                acted.append(proc.pid)
        except Exception:
            pass
    if alive:
        psutil.wait_procs(alive, timeout=10.0)
    return acted


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _mock_core_host(argv: list[str]) -> int:
    """Host the conformance mock core until killed (the F4 'core' process). Private to --live."""
    opts = dict(zip(argv[::2], argv[1::2]))
    base = opts["--pipe-base"]
    sys.path.insert(0, str(ROOT / "backend"))
    os.environ["ZETHUS_CORE_PIPE_BASE"] = base
    from app.engine.ipc import mock_core, protocol as P

    mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(),
                                    capabilities={f"model.{FAMILY}": "e2e_verified"},
                                    steps=int(opts.get("--steps", "30")),
                                    step_seconds=float(opts.get("--step-seconds", "0.4")))
    mock.start()
    print(f"MOCK_CORE_READY pid={os.getpid()} base={base}", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        mock.stop()
    return 0


def _sweep_fixture_processes() -> list[int]:
    """Stop this process's own children, and the gateway port's owner, BY PID (R1).

    Only ever called after a fixture raised: the run refused to start with the port
    owned or a lease held, so anything alive here is this run's own."""
    import psutil
    acted: list[int] = []
    try:
        children = psutil.Process().children(recursive=True)
    except Exception:
        children = []
    for child in children:
        acted += _stop_pid_tree(child.pid)
    owner = _port_owner_pid(GATEWAY_PORT)
    if owner:
        acted += _stop_pid_tree(owner)
    return acted


def _staging_snapshot() -> dict:
    snap = {}
    for name in ("ipc_text_cache", "native_core"):
        folder = ROOT / "Temp" / name
        snap[name] = sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []
    return snap


def _f1_install_shape(results: list, scratch: Path) -> dict:
    print("F1 install-shape: the assembled set resolves; both documented launchers report pinned")
    detail: dict = {}
    # The assembled set is the shared checkout's (a lane worktree holds neither the built dist
    # nor the venv nor the built core); the launchers under test are that set's launchers.
    pkg = SHARED_ROOT
    head = subprocess.run(["git", "-C", str(pkg), "rev-parse", "HEAD"],
                          capture_output=True, text=True, timeout=30, check=False).stdout.strip()
    detail["checkout_head"] = head
    resolved = _record(results, "F1 the checkout names a head", bool(head), head[:12])

    dist = pkg / "frontend" / "dist" / "index.html"
    detail["frontend_dist"] = str(dist)
    resolved &= _record(results, "F1 frontend/dist is built", dist.is_file(), str(dist.relative_to(pkg)))

    pick = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                           str(pkg / "tools" / "ops" / "start_backend.ps1"), "-ResolveOnly"],
                          env=dict(os.environ, ZETHUS_PYTHON=str(VENV_PY)),
                          capture_output=True, text=True, timeout=60, check=False).stdout.strip()
    detail["interpreter_chain_pick"] = pick
    resolved &= _record(results, "F1 the interpreter chain resolves", "[resolve]" in pick and Path(
        pick.replace("[resolve]", "").strip()).is_file(), pick[-90:])

    core = pkg / "Temp" / "build" / "windows-msvc-hip-release" / "bin" / "zethus-core.exe"
    detail["core_exe"] = str(core)
    fresh = subprocess.run([sys.executable, str(ROOT / "tools" / "ops" / "core_freshness.py"), str(core)],
                           capture_output=True, text=True, timeout=60, check=False).stdout.strip()
    detail["core_freshness"] = fresh
    resolved &= _record(results, "F1 the native core is present and fresh", core.is_file() and "fresh" in fresh,
                        fresh[:110])

    ckpts = pkg / "ckpts"
    detail["ckpts_dir"] = str(ckpts)
    resolved &= _record(results, "F1 the external checkpoint store is present", ckpts.is_dir(), "ckpts/ (outside the package)")

    # launcher A: the documented PowerShell launcher, exactly as a user runs it
    lock_before = (pkg / "Temp" / "gpu.lock").read_bytes() if (pkg / "Temp" / "gpu.lock").exists() else None
    run_a = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(pkg / "tools" / "ops" / "start_backend.ps1")],
                           env=dict(os.environ, ZETHUS_PYTHON=str(VENV_PY)),
                           capture_output=True, text=True, timeout=420, check=False)
    detail["launcher_ps1_tail"] = (run_a.stdout + run_a.stderr).strip().splitlines()[-3:]
    health_a = _wait_health(GATEWAY_PORT, 30, pinned=True) if run_a.returncode == 0 else None
    owner_a = _port_owner_pid(GATEWAY_PORT)
    worker_a = (health_a or {}).get("worker_pid")
    ok_a = _record(results, "F1 start_backend.ps1 serves health with vram_shared_accounting: pinned",
                   health_a is not None
                   and (health_a.get("limits") or {}).get("vram_shared_accounting") == "pinned",
                   f"launcher exit {run_a.returncode}; gateway pid {owner_a}, worker pid {worker_a}")
    acted = _stop_pid_tree(owner_a) if owner_a else []
    if worker_a and _pid_alive(worker_a):
        acted += _stop_pid_tree(worker_a)
    time.sleep(2)
    ok_a &= _record(results, "F1 launcher A's processes are stopped by PID and the port is free",
                    not _pid_alive(owner_a) and not _pid_alive(worker_a) and _port_owner_pid(GATEWAY_PORT) is None,
                    f"pids acted on: {acted}")

    # launcher B: the documented batch launcher, in the foreground as a user runs it
    log_b = open(scratch / "run_backend_bat.log", "wb")
    proc_b = subprocess.Popen(["cmd", "/c", str(pkg / "backend" / "run-backend.bat")], cwd=str(pkg),
                              stdout=log_b, stderr=subprocess.STDOUT)
    health_b = _wait_health(GATEWAY_PORT, 300, pinned=True)
    owner_b = _port_owner_pid(GATEWAY_PORT)
    worker_b = (health_b or {}).get("worker_pid")
    ok_b = _record(results, "F1 backend/run-backend.bat serves health with vram_shared_accounting: pinned",
                   health_b is not None
                   and (health_b.get("limits") or {}).get("vram_shared_accounting") == "pinned",
                   f"gateway pid {owner_b}, worker pid {worker_b}")
    acted_b = _stop_pid_tree(proc_b.pid)
    if worker_b and _pid_alive(worker_b):
        acted_b += _stop_pid_tree(worker_b)
    if owner_b and _pid_alive(owner_b):
        acted_b += _stop_pid_tree(owner_b)
    log_b.close()
    time.sleep(2)
    ok_b &= _record(results, "F1 launcher B's processes are stopped by PID and the port is free",
                    not _pid_alive(owner_b) and not _pid_alive(worker_b) and _port_owner_pid(GATEWAY_PORT) is None,
                    f"pids acted on: {acted_b}")

    lock_after = (pkg / "Temp" / "gpu.lock").read_bytes() if (pkg / "Temp" / "gpu.lock").exists() else None
    untouched = _record(results, "F1 the GPU lease file is byte-identical across both launcher starts",
                        lock_before == lock_after, "no lease was taken, moved or dropped")
    return fixture_verdict("F1", [] if (resolved and ok_a and ok_b and untouched) else ["see the F1 checks above"], detail)


def _f2_upgrade_preserves(results: list, scratch: Path) -> dict:
    print("F2 upgrade-preserves: preserved state survives a reassembly byte-for-byte")
    old, new = scratch / "f2_old", scratch / "f2_new"

    def build(base: Path):
        for rel in STATE_INVENTORY:
            path = base / rel
            if rel.endswith("/"):
                path.mkdir(parents=True, exist_ok=True)
                (path / "marker.bin").write_bytes(f"state of {rel}".encode())
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"state of {rel}".encode())

    def hashes(base: Path) -> dict:
        out = {}
        for rel in STATE_INVENTORY:
            path = base / rel
            marker = (path / "marker.bin") if rel.endswith("/") else path
            out[rel] = _sha256_bytes(marker.read_bytes()) if marker.is_file() else None
        return out

    build(old)
    shutil.copytree(old, new)
    # the reassembly: shipped files are refreshed, volatile runtime state is dropped and recreated
    (new / "backend" / "app" / "presets" / "refreshed.txt").write_text("shipped, new revision", encoding="utf-8")
    (new / "Temp" / "gpu.lock").unlink()
    (new / "backend" / "logs").mkdir(parents=True, exist_ok=True)
    problems = preserved_after_upgrade(hashes(old), hashes(new))
    ok = _record(results, "F2 a reassembly preserves every preserved path and drops only volatile state",
                 problems == [], f"judge problems: {problems}")

    # msg-128 1b: the profile override is in-memory only; a fresh process (a restart) sees the split defaults
    code_a = ("from app import config; config.set_memory_profile(2); "
              "print(config.MEMORY_PROFILE, config.set_profile_for_kind('video'))")
    code_b = ("from app import config; print(config.MEMORY_PROFILE, config.set_profile_for_kind('image'), "
              "config.set_profile_for_kind('video'))")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "backend"), TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch))
    out_a = subprocess.run([str(VENV_PY), "-c", code_a], cwd=str(ROOT / "backend"), env=env,
                           capture_output=True, text=True, timeout=120, check=False).stdout.strip()
    out_b = subprocess.run([str(VENV_PY), "-c", code_b], cwd=str(ROOT / "backend"), env=env,
                           capture_output=True, text=True, timeout=120, check=False).stdout.strip()
    ok &= _record(results, "F2 the profile override lives in one process only (restart returns 1/4 by kind)",
                  out_a == "2 2" and out_b == "4 1 4",
                  f"with the override set: {out_a!r}; a fresh process: {out_b!r} (want '2 2' then '4 1 4')")
    return fixture_verdict("F2", [] if ok else ["see the F2 checks above"],
                           {"override_process": out_a, "fresh_process": out_b})


def _f3_uninstall(results: list, scratch: Path) -> dict:
    print("F3 uninstall-complete: the documented removal leaves only the external state")
    tree = scratch / "f3_tree"
    for rel in list(STATE_INVENTORY) + ["backend/app/main.py", "frontend/dist/index.html",
                                        "Temp/build/windows-msvc-hip-release/bin/zethus-core.exe"]:
        path = tree / rel
        if rel.endswith("/"):
            path.mkdir(parents=True, exist_ok=True)
            (path / "marker.bin").write_bytes(b"x")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    (tree / "ckpts-external").mkdir(parents=True, exist_ok=True)
    (tree / "ckpts-external" / "model.bin").write_bytes(b"weights live outside the package")
    # the documented removal: everything the package owns goes; external state is not the package's to delete
    for entry in sorted(tree.iterdir(), reverse=True):
        if entry.name in UNINSTALL_SURVIVORS:
            continue
        shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
    remaining = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file())
    problems = uninstall_leftovers([str(Path(r).parts[0]) for r in remaining])
    ok = _record(results, "F3 after removal only the external checkpoint store remains",
                 problems == [] and remaining == ["ckpts-external/model.bin"], f"remaining: {remaining}")
    return fixture_verdict("F3", [] if ok else ["see the F3 checks above"], {"remaining": remaining})


def _f4_lease_shapes(results: list, scratch: Path) -> list[str]:
    """The Z-295 stale-lease shape against the REAL gpu_lease module, redirected at a scratch lock."""
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location("z257_gpu_lease", ROOT / "tools" / "ops" / "gpu_lease.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lease_dir = scratch / "f4_lease"
    lease_dir.mkdir(parents=True, exist_ok=True)
    mod.LOCK = lease_dir / "gpu.lock"
    mod.RECEIPTS = lease_dir / "receipts"
    args = types.SimpleNamespace(agent="Z-257-fixture", app="", task="F4 lease shapes", ttl=30, pid=None,
                                 adopt_core=None, min_dedicated_mb=1e12, min_shared_mb=1e12)
    problems: list[str] = []

    def plant(pid: int):
        lock = {"agent": "Z-257-plant", "app": "", "task": "planted by the fixture", "host": "fixture",
                "start": datetime.now().astimezone().isoformat(), "pid": pid, "ttl_minutes": 240}
        mod.LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        return lock

    # a live holder is never taken over
    planted = plant(os.getpid())
    planted_bytes = mod.LOCK.read_bytes()
    rc = mod.cmd_acquire(args)
    shape = stale_takeover_shape(planted, True, os.getpid())
    alive_ok = _record(results, "F4 a live holder's lease refuses the takeover and is byte-untouched",
                       rc == 3 and mod.LOCK.read_bytes() == planted_bytes and shape["take_over"] is False,
                       f"acquire exit {rc} (want 3); judge agrees: {shape['take_over']}")
    if not alive_ok:
        problems.append("the live-holder lease leg misbehaved")

    # a dead holder's lease is taken over and kept aside under the TAKER's pid (gpu_lease.py:434)
    import psutil
    dead_pid = None
    for _attempt in range(5):
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        dead_pid = sleeper.pid
        sleeper.terminate()
        sleeper.wait(timeout=10)
        if not psutil.pid_exists(dead_pid):
            break
    planted = plant(dead_pid)
    rc = mod.cmd_acquire(args)
    aside = lease_dir / f"gpu.lock.stale.{os.getpid()}"
    new_lock = mod.read_lock() or {}
    shape = stale_takeover_shape(planted, False, os.getpid())
    dead_ok = _record(results, "F4 a dead holder's lease is taken over, aside named by the taker's pid",
                      rc == 0 and aside.is_file() and new_lock.get("agent") == "Z-257-fixture"
                      and json.loads(aside.read_text(encoding="utf-8")).get("pid") == dead_pid
                      and shape["take_over"] is True and shape["aside"] == aside.name
                      and shape["holder_pid"] == dead_pid,
                      f"acquire exit {rc} (want 0); aside {aside.name}; holder_pid {shape['holder_pid']}")
    if not dead_ok:
        problems.append("the dead-holder takeover leg misbehaved")
    release = types.SimpleNamespace(agent="Z-257-fixture", force=False, min_dedicated_mb=0.0, min_shared_mb=0.0)
    rc = mod.cmd_release(release)
    _record(results, "F4 the fixture's own scratch lease releases cleanly", rc == 0 and not mod.LOCK.exists(),
            f"release exit {rc}")
    return problems


def _f4_crash_recovery(results: list, scratch: Path) -> dict:
    print("F4 crash-recovery: gateway, worker and core killed by PID mid-job; the next start is clean")
    detail: dict = {}
    base = f"zethus-f257-{os.getpid()}"
    detail["pipe_base"] = base
    routes = scratch / "f4_routes.json"
    routes.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                  "routes": [{"family": FAMILY, "capability_cell": "windows+gfx1100",
                                              "qualification": "e2e_verified",
                                              "reason": "Z-257 F4 fixture manifest"}],
                                  "diagnostic_routes": []}, indent=2), encoding="utf-8")

    mock_log = open(scratch / "f4_mock_core.log", "wb")
    mock = subprocess.Popen([str(VENV_PY), str(Path(__file__).resolve()), "--mock-core-host",
                             "--pipe-base", base, "--steps", "30", "--step-seconds", "0.4"],
                            stdout=mock_log, stderr=subprocess.STDOUT)
    detail["core_pid"] = mock.pid
    staging_before = _staging_snapshot()
    lock_before = (SHARED_ROOT / "Temp" / "gpu.lock").read_bytes() if (SHARED_ROOT / "Temp" / "gpu.lock").exists() else None

    def start_gateway() -> subprocess.Popen:
        env = dict(os.environ)
        env.update({"ZETHUS_PORT": str(GATEWAY_PORT), "ZETHUS_CORE_PIPE_BASE": base,
                    "ZETHUS_NATIVE_ROUTES": str(routes), "PYTHONUNBUFFERED": "1",
                    "TEMP": str(scratch / "tmp"), "TMP": str(scratch / "tmp"), "TMPDIR": str(scratch / "tmp")})
        (scratch / "tmp").mkdir(parents=True, exist_ok=True)
        log = open(scratch / f"f4_gateway_{time.strftime('%H%M%S')}.log", "wb")
        return subprocess.Popen([str(VENV_PY), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                                 "--port", str(GATEWAY_PORT), "--log-level", "info"],
                                cwd=str(ROOT / "backend"), env=env, stdout=log, stderr=subprocess.STDOUT)

    mock_ready = False
    for _ in range(60):
        if mock.poll() is not None:
            break
        try:
            sys.path.insert(0, str(ROOT / "backend"))
            from app.engine.ipc import transport
            stream = transport.connect(f"\\\\.\\pipe\\{base}-control", timeout_s=2.0)
            stream.close()
            mock_ready = True
            break
        except Exception:
            time.sleep(1.0)
    ok = _record(results, "F4 the mock core process is up on its private pipes", mock_ready,
                 f"core pid {mock.pid}")

    gateway = start_gateway()
    detail["gateway_pid_first"] = gateway.pid
    health = _wait_health(GATEWAY_PORT, 240) if ok else None
    ok &= _record(results, "F4 the gateway starts against the mock core", health is not None,
                  f"gateway pid {gateway.pid}")

    job_id = None
    if health is not None:
        status, body = _http_json("POST", f"http://127.0.0.1:{GATEWAY_PORT}/api/v1/generate",
                                  {"model_id": MODEL_ID, "prompt": "Z-257 F4 crash-recovery fixture",
                                   "negative_prompt": "", "steps": 8, "resolution": "640x384",
                                   "seed": 7, "format": "h264", "frames": 17}, timeout=30)
        job_id = (body or {}).get("job_id") if status == 200 else None
        active = None
        deadline = time.time() + 240
        while time.time() < deadline and job_id:
            current = _health(GATEWAY_PORT)
            if current and current.get("active_job_id") == job_id:
                active = current
                break
            time.sleep(2.0)
        detail["job_id"] = job_id
        detail["worker_pid_first"] = (active or health or {}).get("worker_pid")
        ok &= _record(results, "F4 a job is in flight on the mock core (mid-job, by the gateway's own word)",
                      active is not None, f"job {job_id}; worker pid {detail['worker_pid_first']}")

    # the kill: gateway, worker and core, every one by PID (R1)
    acted: list[int] = []
    for pid in (detail.get("worker_pid_first"), gateway.pid, mock.pid):
        if pid:
            acted += _stop_pid_tree(pid)
    detail["pids_stopped"] = acted
    time.sleep(2)
    survivors = [p for p in (detail.get("worker_pid_first"), gateway.pid, mock.pid) if _pid_alive(p)]
    ok &= _record(results, "F4 no zombie: gateway, worker and core are all dead after the by-PID kill",
                  not survivors and _port_owner_pid(GATEWAY_PORT) is None,
                  f"survivors: {survivors}; pids acted on: {acted}")

    staging_after = _staging_snapshot()
    ok &= _record(results, "F4 the kill left no new staging directory behind",
                  staging_after == staging_before,
                  f"ipc_text_cache/native_core before {staging_before} after {staging_after}")
    lock_after = (SHARED_ROOT / "Temp" / "gpu.lock").read_bytes() if (SHARED_ROOT / "Temp" / "gpu.lock").exists() else None
    ok &= _record(results, "F4 the GPU lease file is byte-identical across the crash and the kill",
                  lock_after == lock_before, "the fixtures never held the card's lease")

    gateway2 = start_gateway()
    detail["gateway_pid_second"] = gateway2.pid
    health2 = _wait_health(GATEWAY_PORT, 240)
    clean = (health2 is not None and health2.get("active_job_id") is None
             and health2.get("worker_pid") not in (None, detail.get("worker_pid_first")))
    detail["worker_pid_second"] = (health2 or {}).get("worker_pid")
    ok &= _record(results, "F4 the next start is clean: no active job, a fresh worker, health answers",
                  clean, f"worker {detail.get('worker_pid_first')} -> {detail.get('worker_pid_second')}")
    acted2 = _stop_pid_tree(gateway2.pid)
    if detail.get("worker_pid_second") and _pid_alive(detail["worker_pid_second"]):
        acted2 += _stop_pid_tree(detail["worker_pid_second"])
    time.sleep(2)
    _record(results, "F4 the restarted gateway is stopped by PID and the port is free",
            _port_owner_pid(GATEWAY_PORT) is None, f"pids acted on: {acted2}")
    mock_log.close()
    return fixture_verdict("F4", [] if ok else ["see the F4 checks above"], detail)


def _f5_rollback(results: list) -> dict:
    print("F5 rollback-refusal: an older checkout over newer state refuses, and names both heads")
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, timeout=30, check=False).stdout.strip()
    older = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD~40"],
                           capture_output=True, text=True, timeout=30, check=False).stdout.strip()

    def is_ancestor(a: str, b: str):
        rc = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", a, b],
                            capture_output=True, timeout=30, check=False).returncode
        return {0: True, 1: False}.get(rc)

    downgrade = rollback_refusal(older, head, is_ancestor(older, head))
    same = rollback_refusal(head, head, is_ancestor(head, head))
    unknown = rollback_refusal("1" * 40, head, is_ancestor("1" * 40, head))
    ok = _record(results, "F5 older-over-newer refuses and names both heads (history, not hash order)",
                 downgrade["refuse"] is True and downgrade["installed_head"] == older
                 and downgrade["state_head"] == head,
                 f"{older[:8]} over {head[:8]}: {downgrade['reason']}")
    ok &= _record(results, "F5 the state's own head proceeds", same["refuse"] is False, same["reason"])
    ok &= _record(results, "F5 an order git cannot give refuses rather than guess",
                  unknown["refuse"] is True, unknown["reason"])
    return fixture_verdict("F5", [] if ok else ["see the F5 checks above"],
                           {"installed_older": older, "state_head": head})


def live() -> int:
    started = datetime.now().astimezone()
    stamp = started.strftime("%Y%m%d-%H%M%S")
    receipts_dir = ROOT / "outputs" / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = receipts_dir / f"{stamp}_z257_live_fixtures.json"
    results: list = []
    scratch = ROOT / "Temp" / "z257_live" / stamp
    scratch.mkdir(parents=True, exist_ok=True)

    def refuse(reason: str) -> int:
        receipt_path.write_text(json.dumps(
            {"schema": LIVE_SCHEMA, "refused": reason, "when": started.isoformat()}, indent=2) + "\n",
            encoding="utf-8")
        print(f"[refused] {reason}\n  receipt: {receipt_path}")
        return 2

    if (SHARED_ROOT / "Temp" / "gpu.lock").exists():
        return refuse("a GPU lease is held (Temp/gpu.lock exists): the live fixtures run only in a window-free slot")
    if _port_owner_pid(GATEWAY_PORT) is not None:
        return refuse(f"port {GATEWAY_PORT} is owned: the live fixtures need the gateway port free")
    if not VENV_PY.is_file():
        return refuse(f"the ROCm interpreter is missing: {VENV_PY}")

    print(f"== Z-257 live fixtures (mock core, CPU-only) - scratch {scratch}")

    def run(name, fn, *args):
        """A fixture that raises reads as that fixture's failure; its processes are swept by PID."""
        try:
            return fn(results, *args)
        except Exception as exc:  # noqa: BLE001 - the receipt is where the failure belongs
            _record(results, f"{name} ran to completion", False, f"{type(exc).__name__}: {exc}")
            swept = _sweep_fixture_processes()
            print(f"  [sweep] stopped this fixture's own processes by PID: {swept}", flush=True)
            return fixture_verdict(name, [f"exception: {type(exc).__name__}: {exc}"], {})

    verdicts = []
    verdicts.append(run("F1", _f1_install_shape, scratch))
    verdicts.append(run("F2", _f2_upgrade_preserves, scratch))
    verdicts.append(run("F3", _f3_uninstall, scratch))
    try:
        lease_problems = _f4_lease_shapes(results, scratch)
    except Exception as exc:  # noqa: BLE001
        _record(results, "F4 lease shapes ran to completion", False, f"{type(exc).__name__}: {exc}")
        lease_problems = [f"exception: {type(exc).__name__}: {exc}"]
    f4 = run("F4", _f4_crash_recovery, scratch)
    f4["problems"] = sorted(set(f4["problems"] + lease_problems))
    f4["ok"] = not f4["problems"]
    verdicts.append(f4)
    verdicts.append(run("F5", _f5_rollback))

    failed = [n for n, ok, _d in results if not ok]
    body = {"schema": LIVE_SCHEMA, "started": started.isoformat(), "finished": datetime.now().isoformat(),
            "checkout_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                            capture_output=True, text=True, timeout=30, check=False).stdout.strip(),
            "scratch": str(scratch), "port": GATEWAY_PORT, "model_id": MODEL_ID,
            "fixtures": verdicts,
            "checks": [{"name": n, "pass": ok, "detail": d} for n, ok, d in results],
            "ok": all(v["ok"] for v in verdicts) and not failed}
    receipt_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(f"[{len(results) - len(failed)} PASS / {len(failed)} FAIL] package_fixtures --live")
    print(f"  receipt: {receipt_path}")
    return 0 if body["ok"] else 1


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    if "--mock-core-host" in argv:
        return _mock_core_host(argv[argv.index("--mock-core-host") + 1:])
    if "--live" in argv:
        return live()
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
