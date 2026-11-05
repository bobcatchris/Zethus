"""Z-284 probe (tools/ops/probe_land_junctions.py): hold land.drop_worktree to the junction rule.

Incident (MAILBOX 2026-11-01 04:08, Cursor): `git worktree remove --force` FOLLOWS
a junction inside the worktree and empties what it points at - that is how the
shared `Temp\\build` died during a lane-worktree cleanup. Unlinking the junction
first (and `shutil.rmtree`) leaves the target intact. land.py's teardown unlinked
only its own `frontend/node_modules` link and could otherwise hand git a tree
holding a `Temp\\build` junction pointing at the shared build folder. The fix:
`unlink_junctions` unlinks EVERY reparse point first, reported by target.

This probe registers two REAL detached worktrees (the runner's own shape),
plants the incident's two junctions plus a read-only file, and drops them with
the real function. It never touches the shared Temp\\build or any live tree;
the target is a synthetic folder under Temp/qa_scratch/z284.

  P1 baseline: planted junctions read as reparse points.
  P2 the scan lists exactly the planted junctions, with the target named.
  P3 drop_worktree on a registered worktree: exits, worktree dir gone.
  P4 GROUND TRUTH: the junction target survived byte-for-byte, including a
     sub-folder named `windows-msvc-hip-release` (the shared folder's live name).
  P5 unlink_junctions reports exactly the links it unlinked, targets intact.
  P6 the rmtree fallback is graded: with git's remove stubbed silent, the tree
     still goes through the onerror hook (a read-only file forces it to fire).
"""
import pathlib, stat, subprocess, sys

REPO = pathlib.Path(r"S:\Zethus")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # the land.py beside this probe (a held branch's own copy, Z-633)
import land  # noqa: E402

SCRATCH = REPO / "Temp" / "qa_scratch" / "probe_land_junctions"
if SCRATCH.exists():
    import shutil
    shutil.rmtree(SCRATCH, onerror=land._force_remove)
TARGET = SCRATCH / "target"
TARGET.mkdir(parents=True)
HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                      capture_output=True, text=True, check=True).stdout.strip()

COLLIDE = "windows-msvc-hip-release"
(TARGET / COLLIDE).mkdir()
GOLDEN = TARGET / "golden.txt"
GOLDEN.write_text("unjunctioned bytes; keep me\n", encoding="utf-8")
COLLIDE_FILE = TARGET / COLLIDE / "bin-core.exe"
COLLIDE_FILE.write_bytes(b"\x4d\x5a synthetic core; the name collides on purpose")
GOLDEN_BEFORE = GOLDEN.read_bytes()
COLLIDE_BEFORE = COLLIDE_FILE.read_bytes()

results = []
def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""), flush=True)

def plant(wt: pathlib.Path):
    nm = wt / "frontend" / "node_modules"
    tb = wt / "Temp" / "build"
    tb.parent.mkdir(parents=True, exist_ok=True)  # a real worktree has no Temp/ until the runner makes it
    subprocess.run(["cmd", "/c", "mklink", "/J", str(nm), str(TARGET)], check=True, capture_output=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(tb), str(TARGET)], check=True, capture_output=True)
    ro = wt / "readonly.txt"
    ro.write_text("forces the onerror hook\n", encoding="utf-8")
    ro.chmod(stat.S_IREAD)
    (wt / "loose.txt").write_text("an ordinary file\n", encoding="utf-8")
    return nm, tb, ro

def register(wt: pathlib.Path) -> None:
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(wt), HEAD],
                   check=True, capture_output=True)

wt1 = SCRATCH / "wt1"
register(wt1)
nm1, tb1, ro1 = plant(wt1)
check("P1 planted junctions read as reparse points",
      land._is_junction(nm1) and land._is_junction(tb1) and not land._is_junction(wt1 / "loose.txt"))

plan = land._junctions_under(wt1)
def _norm(t):
    return str(pathlib.Path(t.replace("\\\\?\\", "")))
check("P2 scan lists exactly the planted junctions, target named",
      sorted(str(p.relative_to(wt1)) for p, _t in plan) == ["Temp\\build", "frontend\\node_modules"]
      and all(_norm(t) == str(TARGET) for _p, t in plan), str(plan))

calls = []
orig_force = land._force_remove
def recording(func, path, exc):
    calls.append(str(path))
    return orig_force(func, path, exc)
land._force_remove = recording

err = None
try:
    land.drop_worktree(REPO, wt1)
except Exception as exc:  # noqa: BLE001 - the verdict is data
    err = exc
check("P3 drop_worktree exits, worktree dir gone", err is None and not wt1.exists(), repr(err))

survived = (GOLDEN.exists() and GOLDEN.read_bytes() == GOLDEN_BEFORE
            and COLLIDE_FILE.exists() and COLLIDE_FILE.read_bytes() == COLLIDE_BEFORE)
check("P4 target survived byte-for-byte, colliding name intact", survived,
      "golden=%s collide=%s" % (GOLDEN.exists(), COLLIDE_FILE.exists()))
wt2 = SCRATCH / "mini2"
(wt2 / "sub").mkdir(parents=True)
ro2 = wt2 / "sub" / "readonly.txt"
ro2.write_text("forces the onerror hook\n", encoding="utf-8")
ro2.chmod(stat.S_IREAD)
land_js = land._junctions_under(wt2)
subprocess.run(["cmd", "/c", "mklink", "/J", str(wt2 / "sub" / "link"), str(TARGET)],
               check=True, capture_output=True)
import shutil as _sh
_sh.rmtree(wt2, onerror=land._force_remove)
check("P5 rmtree fallback hook graded (read-only file forced it)", len(calls) >= 1,
      "%d onerror call(s)" % len(calls))

mini = SCRATCH / "mini"
(mini / "a").mkdir(parents=True)
subprocess.run(["cmd", "/c", "mklink", "/J", str(mini / "a" / "link"), str(TARGET)],
               check=True, capture_output=True)
subprocess.run(["cmd", "/c", "mklink", "/J", str(mini / "b"), str(TARGET)],
               check=True, capture_output=True)
unlinked = land.unlink_junctions(mini)
check("P6 unlink_junctions reports exactly the links, targets intact",
      sorted(str(p.relative_to(mini)) for p, _t in unlinked) == ["a\\link", "b"]
      and GOLDEN.exists() and GOLDEN.read_bytes() == GOLDEN_BEFORE and not (mini / "b").exists())

# ---- Z-633: a link that survives the unlink REFUSES the removal (the 2026-11-05 01:11 incident) ---------------------------
import os as _os


def _registered(wt: pathlib.Path) -> bool:
    out = subprocess.run(["git", "-C", str(REPO), "worktree", "list", "--porcelain"],
                         capture_output=True, text=True, check=True).stdout
    return str(wt).replace("\\", "/").lower() in out.replace("\\", "/").lower()


def _target_intact() -> bool:
    return (GOLDEN.exists() and GOLDEN.read_bytes() == GOLDEN_BEFORE
            and COLLIDE_FILE.exists() and COLLIDE_FILE.read_bytes() == COLLIDE_BEFORE)


wt3 = SCRATCH / "wt3"
register(wt3)
nm3 = wt3 / "frontend" / "node_modules"
subprocess.run(["cmd", "/c", "mklink", "/J", str(nm3), str(TARGET)], check=True, capture_output=True)
_real_rmdir, _real_unlink = _os.rmdir, _os.unlink


def _stuck_rmdir(p, *a, **k):
    if pathlib.Path(p) == nm3:
        raise PermissionError(13, "the unlink failed (simulated)", str(p))
    return _real_rmdir(p, *a, **k)


def _stuck_unlink(p, *a, **k):
    if pathlib.Path(p) == nm3:
        raise PermissionError(13, "the unlink failed (simulated)", str(p))
    return _real_unlink(p, *a, **k)


_os.rmdir, _os.unlink = _stuck_rmdir, _stuck_unlink
try:
    refusal = land.drop_worktree(REPO, wt3)
finally:
    _os.rmdir, _os.unlink = _real_rmdir, _real_unlink
check("P7 a link that survives the unlink refuses with a named sentence, and nothing is removed",
      isinstance(refusal, str) and "refusing to remove the worktree" in refusal and "node_modules" in refusal
      and "Nothing was removed" in refusal and wt3.exists() and land._is_junction(nm3) and _registered(wt3)
      and _target_intact(), repr(refusal)[:160])

stuck_err = None
_os.rmdir, _os.unlink = _stuck_rmdir, _stuck_unlink
try:
    land.make_worktree(REPO, SCRATCH, "wt3", HEAD)
except RuntimeError as exc:
    stuck_err = exc
finally:
    _os.rmdir, _os.unlink = _real_rmdir, _real_unlink
check("P8 make_worktree over a worktree whose link survives raises, and the target is intact",
      stuck_err is not None and "refusing to remove the worktree" in str(stuck_err) and wt3.exists() and _target_intact(),
      repr(stuck_err)[:120])

clean = land.drop_worktree(REPO, wt3)
check("P9 the same worktree with the unlink working: removed (None), target intact",
      clean is None and not wt3.exists() and not _registered(wt3) and _target_intact(), repr(clean))

wt4 = SCRATCH / "wt4"
register(wt4)
clean4 = land.drop_worktree(REPO, wt4)
check("P10 an unlinked tree (no link at all) is removed with no refusal",
      clean4 is None and not wt4.exists() and not _registered(wt4), repr(clean4))

wt5 = SCRATCH / "wt5"
register(wt5)
_real_walk = _os.walk


def _unlistable_walk(top, *a, onerror=None, **k):
    if onerror is not None:
        onerror(PermissionError(13, "access denied (simulated)", str(pathlib.Path(top) / "locked")))
    return iter(())


_os.walk = _unlistable_walk
try:
    unlisted_refusal = land.drop_worktree(REPO, wt5)
finally:
    _os.walk = _real_walk
check("P11 a directory that cannot be listed refuses (a link inside it could not be ruled out); nothing is removed",
      isinstance(unlisted_refusal, str) and "could not be listed" in unlisted_refusal and wt5.exists() and _registered(wt5),
      repr(unlisted_refusal)[:140])
land.drop_worktree(REPO, wt5)

fails = [r for r in results if not r[1]]
for name, ok, detail in results:
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""))
print("verdict:", "GREEN" if not fails else "RED (%d)" % len(fails))
sys.exit(1 if fails else 0)
