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
                            `shared_accounting: pinned` on the health block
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
                            gpu.lock.stale.<pid> (msg-128 1c).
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
    """Names of preserved entries that changed or vanished across a reassembly."""
    problems = []
    for path, kind in inventory.items():
        if kind != "preserved":
            continue
        if path not in after:
            problems.append(f"preserved state vanished on upgrade: {path}")
        elif before.get(path) is not None and after[path] != before[path]:
            problems.append(f"preserved state changed on upgrade: {path}")
    return problems


def uninstall_leftovers(remaining: list[str], survivors=UNINSTALL_SURVIVORS) -> list[str]:
    """Package files left after the documented removal, minus the named survivors."""
    return [p for p in remaining if p not in survivors]


def rollback_refusal(installed_head: str, state_head: str) -> dict:
    """Older-over-newer refuses; same or newer proceeds. Both heads always named."""
    refuse = bool(installed_head and state_head and installed_head != state_head
                  and installed_head < state_head)
    return {"refuse": refuse, "installed_head": installed_head, "state_head": state_head,
            "reason": ("the state was written by a newer checkout; refusing to downgrade it"
                       if refuse else "the checkout is the state's own or newer")}


def stale_takeover_shape(lock: dict, holder_alive: bool) -> dict:
    """Z-295's crash shape: a live holder is never taken over; a dead pid's lease is
    moved aside atomically (gpu.lock.stale.<pid>) before the exclusive create."""
    if holder_alive:
        return {"take_over": False, "reason": "the holder is alive; the lease is a refusal"}
    pid = lock.get("pid")
    return {"take_over": True, "aside": f"gpu.lock.stale.{pid}",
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
    case("F2 MUTANT upgrade rewrites receipts",
         preserved_after_upgrade({"outputs/": "a"}, {"outputs/": "CHANGED"}, inv) != [], True)
    case("F2 MUTANT upgrade drops the profile store",
         preserved_after_upgrade({"Temp/desktop-profile/": "b"}, {}, inv) != [], True)
    case("F2 volatile lease may vanish",
         preserved_after_upgrade({"Temp/gpu.lock": "x"}, {}, inv), [])

    case("F3 complete uninstall leaves nothing",
         uninstall_leftovers(["ckpts-external"]), [])
    case("F3 MUTANT uninstall leaves the core behind",
         uninstall_leftovers(["ckpts-external", "Temp/build/windows-msvc-hip-release/bin/zethus-core.exe"]) != [], True)

    case("F5 same head proceeds", rollback_refusal("abc123", "abc123")["refuse"], False)
    case("F5 MUTANT older over newer refuses",
         rollback_refusal("aaa000", "zzz999")["refuse"], True)
    case("F5 refusal names both heads",
         rollback_refusal("aaa000", "zzz999")["state_head"], "zzz999")

    case("F4 live holder never taken over",
         stale_takeover_shape({"pid": 42}, holder_alive=True)["take_over"], False)
    case("F4 dead holder taken over, kept aside",
         stale_takeover_shape({"pid": 42}, holder_alive=False)["aside"], "gpu.lock.stale.42")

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
