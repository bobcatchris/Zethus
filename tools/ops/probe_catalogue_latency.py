"""Z-297 probe: the catalogue answers in 0.5 s because the REQUEST PATH HASHES NOTHING.

Authored under the SHAKEDOWN/soak window (msg-126): the code and this probe are written now and
RUN AT THE CLOSE. Nothing here was measured while the card was the soak's.

The defect it pins, from 2026-11-01 (msg-124 section 4): the adapter store is 586.3 GiB over 170
files and hashes at 0.67 GiB/s on this machine, so a catalogue read that streams adapters to key
a verdict is a ~876 s answer - and it only happened with a core connected, because with no core
`_attach_core_verdicts` returned before the hashing ("40 s with a core up, 0.4 s once killed").

What it proves, with the three core states msg-124 names plus a store that could not be hashed
in any budget at all:

  A. dead      - no core: no verdict block, no pending, no read of any adapter
  B. stalling  - a pipe that accepts and never answers: the same, inside the 0.5 s target
  C. healthy   - a mock core: rows are answered from the memo, absent ones as `pending`
  D. the request path reads ZERO adapter bytes: a 4 KiB file whose Path.stat is patched to
     600 GiB is put in front of the path (a read of it at 0.67 GiB/s would take ~15 minutes),
     and the checks are that it is never opened and the row is `pending`. D holds the filler
     and puts a FAKE core binary in front of the path, so its answer does not depend on whether
     this checkout has a built core (a landing worktree has none)
  E. the filler fills: with a built core and a real adapter, the row answers with a real
     fits/refused verdict (a failed row is not one), and the memo is written where it is read from

Inputs (msg-133 3(c)): nothing here needs ZETHUS_CORE_EXE, a ckpts link or a Temp/build in the
checkout it runs in - a gate that passes only where a variable is set passes only there. D fakes
its binary. E takes the LTX 2.5 model, one ltx2 adapter and the newest built zethus-core.exe from
this checkout or from the shared one that owns this worktree's git directory (`git rev-parse
--git-common-dir`), hardlinks the two files into its own store (the model is never copied, it is
18 GB; an adapter whose link the OS refuses, as the loras folder is a junction onto another
volume, is copied under a 256 MiB bar, and a larger file is refused by name, size and bar) and,
when an input is missing or a link cannot be made, FAILS and says which.

Run (at the close, not inside the window):
  python tools/ops/probe_catalogue_latency.py
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

# the private pipe base MUST be set before any app import: protocol.PIPE_BASE is read at import
PIPE_BASE = f"zethus-z297-{os.getpid()}"
os.environ["ZETHUS_CORE_PIPE_BASE"] = PIPE_BASE
os.environ.pop("ZETHUS_CORE_EXE", None)   # D fakes its binary and E finds its own: the probe must pass where this is unset

TARGET_S = 0.5
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


class _CountingReader:
    """Wraps open() for adapter paths so the probe can prove the request path read nothing."""

    def __init__(self):
        self.reads: list[str] = []
        self.original = open

    def __call__(self, file, *args, **kwargs):
        self.reads.append(str(file))
        return self.original(file, *args, **kwargs)


def _stall_server(stop: threading.Event, base: str):
    """A named pipe that accepts and never answers, on a private base so the live core is untouched."""
    import pywintypes
    import win32file
    import win32pipe

    name = rf"\\.\pipe\{base}-control"
    while not stop.is_set():
        try:
            handle = win32pipe.CreateNamedPipe(
                name, win32pipe.PIPE_ACCESS_DUPLEX,
                win32pipe.PIPE_TYPE_MESSAGE | win32pipe.PIPE_READMODE_MESSAGE | win32pipe.PIPE_WAIT,
                1, 65536, 65536, 0, None)
            win32pipe.ConnectNamedPipe(handle, None)
            stop.wait(30)
            win32file.CloseHandle(handle)
        except pywintypes.error:
            time.sleep(0.05)
        except Exception:
            break


def _catalogue_read(models: list) -> float:
    from app import main as gateway
    started = time.perf_counter()
    gateway._attach_core_verdicts(models)
    return (time.perf_counter() - started) * 1000.0


def _lora_rows(store: Path, name: str) -> list:
    return [{"model_id": name, "role": "lora", "relative_path": name}]


class _FakeExe:
    """A core binary that exists only as an identity: the three things the request path asks of one
    (str(), is_file() and stat().st_mtime_ns). D puts it in front of the path so its answer - a
    `pending` row - does not depend on whether this checkout has a built core."""

    def __str__(self) -> str:
        return "fake-core.exe"

    def is_file(self) -> bool:
        return True

    def stat(self):
        class _Stat:
            st_mtime_ns = 1
        return _Stat()


def _cold_binary_state(gateway) -> None:
    """Forget the cached binary and its freshness, so the next read looks both up through whatever
    the probe has patched (checked_at far in the past: the 60 s caches cannot answer)."""
    gateway._core_binary.update(exe=None, checked_at=-1e9)
    gateway._fresh_state.update(stamp=None, fresh=None, checked_at=0.0, refreshing=False)


def _settle_refresh(gateway, seconds: float = 2.0) -> None:
    """Let an in-flight freshness refresh finish before the patched checker is put back: the thread
    calls the module global when it runs, so a late one would reach the real core_freshness.py."""
    deadline = time.time() + seconds
    while gateway._fresh_state["refreshing"] and time.time() < deadline:
        time.sleep(0.01)


def _drain_filler_queue(gateway) -> int:
    """Empty the filler's queue without running it. D reads with the filler held, so what it queued
    (170 rows x every live family) must not become E's first work."""
    drained = 0
    while True:
        try:
            gateway._filler_queue.get_nowait()
        except queue.Empty:
            return drained
        gateway._filler_queue.task_done()
        drained += 1


_E_MODEL = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"


def _shared_checkout() -> Path | None:
    """The checkout that owns this worktree's git directory. `git rev-parse --git-common-dir` names
    the shared .git (relative to the cwd inside the shared checkout, absolute from a worktree) and its
    parent is the shared tree: a landing or lane worktree carries no ckpts and no Temp/build of its own."""
    try:
        done = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    out = done.stdout.strip()
    if done.returncode != 0 or not out:
        return None
    common = (ROOT / out).resolve()
    return common.parent if common.name == ".git" else None


def _e_inputs() -> tuple[dict | None, str]:
    """E's three inputs, looked for in this checkout and then in the shared one: the LTX 2.5 model,
    one ltx2 adapter and the newest built zethus-core.exe. Returns (inputs, "") or (None, what is
    missing). No environment variable is read."""
    roots = [ROOT]
    shared = _shared_checkout()
    if shared is not None and shared != ROOT:
        roots.append(shared)
    model = next((p for r in roots for p in [r / "ckpts" / "ltx_video" / "ltx_2_5" / _E_MODEL] if p.is_file()), None)
    adapter = next((p for r in roots for p in sorted((r / "ckpts" / "loras" / "ltx2").glob("*.safetensors"))
                    if p.is_file()), None)
    exes = [p for r in roots
            for pattern in ("Temp/build/*/bin/zethus-core.exe", "Temp/worktrees/*/Temp/build/*/bin/zethus-core.exe")
            for p in r.glob(pattern) if p.is_file()]
    exe = max(exes, key=lambda p: p.stat().st_mtime, default=None)
    missing = [what for what, found in (("the LTX 2.5 model", model), ("an ltx2 adapter", adapter),
                                        ("a built zethus-core.exe", exe)) if found is None]
    if missing:
        return None, f"missing {', '.join(missing)} (looked in {', '.join(str(r) for r in roots)})"
    return {"model": model, "adapter": adapter, "exe": exe}, ""


_COPY_BAR_MIB = 256.0         # msg-135: an adapter may be copied only under this bar; the 18 GB
                             # model never may. The ltx2 adapter is 183 MiB, so E stays inside it.


def _link_e_inputs(inputs: dict, store: Path, adapter_name: str) -> tuple[list[Path], str]:
    """Link the model into the probe's store and make the adapter available there.

    A hardlink is refused across volumes, and `ckpts\\loras` is a junction onto another volume while
    the model under `ckpts\\ltx_video` is not (Argon's 00:37 measurement: the model links into
    Temp without trouble, the adapter does not, same WinError 17 - my earlier "Temp and ckpts are
    different volumes" was wrong). So: link the model, and for an adapter small enough to copy
    (192 MB here) copy it, because a copy of the model is 18 GB and that is the only thing this
    helper refuses on principle rather than by size."""
    pairs = ((inputs["model"], store / "ltx_video" / "ltx_2_5" / inputs["model"].name, False),
             (inputs["adapter"], store / adapter_name, True))
    made: list[Path] = []
    for src, dst, may_copy in pairs:
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(str(src), str(dst))
        except OSError as exc:
            size_mib = src.stat().st_size / (1024 * 1024) if src.exists() else 0.0
            if not may_copy or size_mib > _COPY_BAR_MIB:
                return made, (f"cannot hardlink {src.name} into the probe store ({exc}) and it is "
                              f"{size_mib:.0f} MB, above the {_COPY_BAR_MIB:.0f} MB copy bar")
            try:
                shutil.copy2(str(src), str(dst))
            except OSError as copy_exc:
                return made, (f"cannot hardlink ({exc}) or copy ({copy_exc}) {src.name} into the "
                              f"probe store")
            print(f"[e] copied {src.name} ({size_mib:.0f} MB, under the {_COPY_BAR_MIB:.0f} MB copy bar): "
                  f"the link was refused ({exc}); the copy is removed when E ends")
        made.append(dst)
    return made, ""


def main() -> int:
    import shutil

    from app import config
    from app import main as gateway

    store = ROOT / "Temp" / "z297_store"
    shutil.rmtree(store, ignore_errors=True)
    store.mkdir(parents=True, exist_ok=True)
    config.CKPTS_DIR = store                     # the probe's own store, never the real one

    rows = _lora_rows(store, "probe_adapter.safetensors")
    (store / "probe_adapter.safetensors").write_bytes(b"\0" * 4096)

    # ---- A. dead: no core ----
    # msg-131 section 3: an UNLEARNED probe is not "no core" - the first read serves `pending`
    # while the background refresh runs. A must learn the answer first, then assert absence.
    gateway._core_probe.update(known=False, checked_at=0.0, refreshing=False)
    deadline = time.time() + 15.0
    while time.time() < deadline and not gateway._core_probe["known"]:
        gateway._core_probe_now()
        time.sleep(0.25)
    check("A0. the probe learns 'no core' in the background without blocking a read",
          gateway._core_probe["known"] and gateway._core_probe["caps"] is None,
          f"known={gateway._core_probe['known']} caps={gateway._core_probe['caps']}")
    ms = _catalogue_read(rows)
    check("A. dead: the catalogue path answers from the memo in the budget", ms < TARGET_S * 1000.0,
          f"{ms:.1f} ms")
    check("A2. dead: no verdict block and no pending row (absence says 'no core')",
          not rows[0].get("core_verdicts"), json.dumps(rows[0].get("core_verdicts")))

    # ---- B. stalling: accepts, never answers ----
    base = PIPE_BASE
    stop = threading.Event()
    server = threading.Thread(target=_stall_server, args=(stop, base), daemon=True)
    server.start()
    time.sleep(0.5)
    from app.engine.ipc import routing
    routing.reset_core_caps_cache()
    ms = _catalogue_read(rows)
    check("B. stalling pipe: still inside the budget (the probe is cached, the path never hashes)",
          ms < TARGET_S * 1000.0, f"{ms:.1f} ms")
    stop.set()

    # ---- D. a 600 GiB adapter that cannot be hashed in any budget -------------------------
    # Cursor's msg-130 review killed the first version of this case: `seek(600 GiB); write(1 byte)`
    # does NOT make an NTFS file sparse (Python never sets FILE_ATTRIBUTE_SPARSE_FILE), so it would
    # have allocated the whole length - on a machine whose S: had just been squeezed and whose C:
    # had hit 0 MB. It also assumed the volume supports sparse files, and a failure left the file
    # behind with no finally.
    #
    # The proof never needed a real file: D's evidence is a counting open() and the clock. So the
    # adapter is 4 KiB on disk and Path.stat is patched to report 600 GiB for it - the request path
    # sees a 600 GiB adapter and must not open it, and the same run is repeated over 170 rows to
    # prove the time does not scale with the store.
    from app.engine.ipc import mock_core
    ctl, evt = f"\\\\.\\pipe\\{base}-control", f"\\\\.\\pipe\\{base}-events"
    mock = mock_core.MockZethusCore(ctl, evt, capabilities={"model.ltx25_distilled": "e2e_verified"},
                                    steps=1, step_seconds=0.01)
    mock.start()
    time.sleep(0.2)
    routing.reset_core_caps_cache()
    gateway._core_probe.update(known=False, checked_at=0.0, refreshing=False)
    deadline = time.time() + 15.0
    while time.time() < deadline and not (gateway._core_probe["known"] and gateway._core_probe["caps"]):
        gateway._core_probe_now()
        time.sleep(0.25)
    gateway._memo_loaded["verdicts"] = False
    gateway._verdict_memo.clear()
    big = store / "big_600g.safetensors"
    big.write_bytes(b"\0" * 4096)
    real_stat = Path.stat
    SIX_HUNDRED = 600 * 1024 ** 3

    def big_stat(self, *a, **k):
        st = real_stat(self, *a, **k)
        if self.name == big.name:
            class _Fake:
                st_size = SIX_HUNDRED
                st_mtime_ns = st.st_mtime_ns
            return _Fake()
        return st

    reads: list[str] = []
    real_open = open

    def counting_open(file, *a, **k):
        reads.append(str(file))
        return real_open(file, *a, **k)

    import builtins
    # msg-133 3(c): D's rows must be `pending` whatever this checkout has built. With a learned core
    # and no binary the request path answers by ABSENCE (no row at all), and a landing worktree has no
    # Temp/build, so D puts a fake binary in front of the path, holds the filler (nothing in D may ask
    # a real core) and starts from a cold binary cache and a cold freshness state.
    real_exe, real_fresh, real_hold = gateway._core_inspect_exe, gateway._core_binary_fresh, gateway._FILLER_HOLD
    gateway._core_inspect_exe = lambda: _FakeExe()
    gateway._core_binary_fresh = lambda exe: True
    gateway._FILLER_HOLD = True
    _cold_binary_state(gateway)
    try:
        Path.stat = big_stat
        builtins.open = counting_open
        one = [{"model_id": "big", "role": "lora", "relative_path": big.name}]
        ms_one = _catalogue_read(one)
        many = [{"model_id": f"r{i}", "role": "lora", "relative_path": big.name} for i in range(170)]
        ms_many = _catalogue_read(many)
    finally:
        Path.stat = real_stat
        builtins.open = real_open
        _settle_refresh(gateway)
        gateway._core_inspect_exe, gateway._core_binary_fresh, gateway._FILLER_HOLD = real_exe, real_fresh, real_hold
        _cold_binary_state(gateway)
        _drain_filler_queue(gateway)
    adapter_reads = [x for x in reads if big.name in x]
    check("D. a 600 GiB adapter (patched stat) is never opened on the request path",
          not adapter_reads, f"{len(adapter_reads)} open(s) of it")
    check("D2. ...and the row is `pending`, inside the budget, not refused and not absent",
          ms_one < TARGET_S * 1000.0
          and any(v.get("pending") is True for v in (one[0].get("core_verdicts") or {}).values()),
          f"{ms_one:.1f} ms | {json.dumps(one[0].get('core_verdicts'))[:110]}")
    check("D3. ...and 170 rows do not cost more than one: the time does not scale with the store",
          ms_many < TARGET_S * 1000.0 and ms_many < max(4.0 * ms_one, 100.0),
          f"1 row {ms_one:.1f} ms, 170 rows {ms_many:.1f} ms")
    big.unlink(missing_ok=True)
    try:
        mock.stop()
    except Exception:
        pass

    # ---- E. the filler fills the row (with the mock core up) ----
    # Z-297: the settle test requires a real `fit` key (Cursor 19:42 item 4 - a failed row is a
    # retryable non-answer, not a settlement), so the door needs the REAL model file, a REAL ltx2
    # adapter inside the store it resolves, and a built core to ask. None of them is in a landing
    # or lane worktree, so E looks in this checkout and in the shared one that owns its git
    # directory (msg-133 3(c)), hardlinks the model into the probe's store (same volume, instant,
    # never a copy: a copy of the model is 18 GB on S:), links the adapter there too or copies it
    # under the 256 MiB bar when the OS refuses the link (msg-135), and patches the binary
    # lookup to the core it found. No ZETHUS_CORE_EXE and no ckpts link is needed, and a missing
    # input or a failed link is a FAIL that names it - not a silent pass and not a long wait.
    label_e = ("E. after the filler drains, the row answers with a real fit/refused verdict - "
               "a failed row does not settle it (Cursor 19:42 item 4)")
    adapter_name = f"probe_real_adapter_{os.getpid()}.safetensors"   # a new path per run: no memo hit from the last
    inputs, missing = _e_inputs()
    links: list[Path] = []
    link_error = ""
    if inputs is not None:
        # the store stays in the probe's own Temp: the model links there fine (Argon 00:37) and
        # only the adapter's source sits on a junction, which the helper now copies across.
        store_e = store / "e_inputs"
        store_e.mkdir(parents=True, exist_ok=True)
        links, link_error = _link_e_inputs(inputs, store_e, adapter_name)
    mock = None
    real_exe, real_fresh, real_hold = gateway._core_inspect_exe, gateway._core_binary_fresh, gateway._FILLER_HOLD
    try:
        if inputs is None:
            check(label_e, False, f"inputs missing - {missing}")
        elif link_error:
            check(label_e, False, link_error)
        else:
            # the filler asks the core E found; freshness is the family probe's subject (Z-260), so it is
            # answered True here: a shared build older than this checkout's sources must not turn E red
            gateway._core_inspect_exe = lambda: inputs["exe"]
            gateway._core_binary_fresh = lambda exe: True
            gateway._FILLER_HOLD = False
            _cold_binary_state(gateway)
            ctl, evt = f"\\\\.\\pipe\\{base}-control", f"\\\\.\\pipe\\{base}-events"
            from app.engine.ipc import mock_core        # the probe's own mock, as probe_native_dispatch uses
            mock = mock_core.MockZethusCore(ctl, evt, capabilities={"model.ltx25_distilled": "e2e_verified"},
                                            steps=1, step_seconds=0.01)
            mock.start()
            time.sleep(0.2)
            routing.reset_core_caps_cache()
            gateway._core_probe.update(known=False, checked_at=0.0, refreshing=False)
            deadline = time.time() + 15.0
            while time.time() < deadline and not (gateway._core_probe["known"] and gateway._core_probe["caps"]):
                gateway._core_probe_now()
                time.sleep(0.25)
            deadline = time.time() + 60.0
            settled = None
            while time.time() < deadline:
                row = _lora_rows(store, f"e_inputs/{adapter_name}")[0]
                _catalogue_read([row])
                verdicts = row.get("core_verdicts") or {}
                if verdicts and all("fit" in v for v in verdicts.values()):
                    settled = verdicts
                    break
                time.sleep(0.5)
            with gateway._memo_lock:
                memo_rows = list(gateway._verdict_memo.items())
            failed_rows = sum(1 for key, entry in memo_rows
                              if key.startswith(f"{store / 'e_inputs' / adapter_name}|") and entry[2].get("failed"))
            check(label_e, settled is not None, json.dumps(settled)[:140] if settled else
                  f"still pending after 60 s: {failed_rows} failed row(s) in the memo, core {inputs['exe']}")
    finally:
        _settle_refresh(gateway)
        gateway._core_inspect_exe, gateway._core_binary_fresh, gateway._FILLER_HOLD = real_exe, real_fresh, real_hold
        for link in links:
            try:
                link.unlink()
            except OSError:
                pass
        if mock is not None:
            try:
                mock.stop()
            except Exception:
                pass

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = receipts / f"{stamp}_z297_catalogue_latency.json"
    receipt.write_text(json.dumps({
        "task": "Z-297 catalogue latency and the pending field", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed), "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
