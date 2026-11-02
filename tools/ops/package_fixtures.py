"""Z-257 package fixtures (msg-066 item 5; audit ratified msg-128 section 1).

AUTHORED 2026-11-01 under the soak window, UNEXECUTED. Runs after WINDOW CLOSED and
the landing queue; receipts due on disk by 2026-11-02 12:00. CPU-only, mock core -
none of these fixtures touches the card (the live arms drive the mock backend).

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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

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


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    if "--live" in argv:
        # Executed at the close on the mock core: assemble the working set in a
        # scratch dir under Temp, drive the launchers, kill by PID mid-job, judge.
        # Wiring lands with the first execution (receipts by 2026-11-02 12:00).
        print("[refused] the live fixtures execute after WINDOW CLOSED (Z-257 row)")
        return 2
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
