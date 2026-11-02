"""Z-197 C1's card leg: the staged-text trim, the cache hit and the cache's cap, read off real hybrid jobs.

C1 landed three things (parts 1-3: `27eb8d2`, `143f952`, probe `1c5696d`): the trimmed staged text (only the
real `mask.sum()` rows plus the mask), the in-place stack, and a bounded `Temp/ipc_text_cache/` with LRU
eviction (`ZETHUS_TEXT_CACHE_MB`, default 2,048, an integer). The CPU probe proves the code; this proves the
run, on one gateway with a connected core, in eight jobs (SEQUENCE). Each job's receipt gives

  result.staging.text_hidden_states           shape and bytes the pre-stage staged (the trim's own number)
  result.staging.negative_text_hidden_states  must be absent on the LTX route, whatever the cfg
  result.staging.text_cache                   hit, key, and on a miss: evicted, cap, bytes (the worker's own)
  result.prestage_breakdown                   total_ms and the phases (a hit has no encode_ms, no stage_write_ms)

and after every job the probe measures `<root>/Temp/ipc_text_cache` on disk. The judge replays the cache's own
rules (an entry is a `<family>/<key>/` directory, a hit refreshes it, a commit evicts the least recently used
entries until the directory is within its cap and never evicts the entry it just wrote) over the sizes it
measured, and holds the receipts to that replay, so the expectations come from the cap and the entries and not
from a story told in advance. What it holds each job to:

  * the staged text is the trimmed shape: rows x 3840 x 49 x 4 bytes plus a header and the mask (under 8 KiB),
    rows no more than 100, nothing like the 770,707,624 bytes of an untrimmed 1,024-row entry;
  * a hit where the replay says the entry is there and a miss where it is not, a hit stages the same bytes as the
    miss that wrote it, runs no encode and no stage-write, and leaves the cache directory as it was;
  * on a miss the worker's own cap is the cap the caller says it started with (`--cap-mb`), the worker's own byte
    count is the bytes on disk, the directory is within the cap, the entry just written is on disk, and the entries
    the receipt says were evicted are the ones the replay evicts and are gone from disk;
  * the sweep exercised the cap: at least one eviction, a miss on an evicted entry and a hit on a survivor.

A cap that no entry can sit under, or that the sweep never reaches, is "cannot judge" and fails: a check that
tested nothing must not pass.

Usage (needs the card: a gateway on this tree with a connected core, started with ZETHUS_TEXT_CACHE_MB=<N>,
and `--cap-mb <N>` here from the same place):

    python tools/ops/probe_text_cache_sweep.py --cap-mb 66 --holder cursor --agent Cursor
    python tools/ops/probe_text_cache_sweep.py --self-test        # no card: the judge against mutants

The probe starts no core and no gateway and takes no lease. The lease it looks at is the shared checkout's
`Temp/gpu.lock` (a worktree has none of its own). `--holder NAME` says the caller holds the lease as NAME and the
probe checks the lease file says so; without it any lease file is a refusal.

Exit codes: 0 every check passes, 1 a check failed, 3 refused (a lease that is not the caller's, no runnable
checkpoint, a cache that already holds more than the cap), nothing started.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
RECEIPTS = ROOT / "outputs" / "receipts"
GATEWAY = os.environ.get("ZETHUS_GATEWAY", "http://127.0.0.1:31100")

ROW_BYTES = 3840 * 49 * 4          # one staged LTX text row: [3840, 49] f32
UNTRIMMED_LTX_BYTES = 770_707_624  # the row's own baseline: one 1,024-row entry
MAX_ROWS = 100                     # a short prompt; above it the sweep's prompts are not short and a trim cannot be told from a wide prompt
HEADER_SLACK = 8 * 1024            # the safetensors header and the mask beside the rows
FAMILIES = ("ltx25_distilled", "ltx25_uncensored")

# Four prompts of one structure and about one length (the first is the sessions' own, so a session that has run
# it already holds its entry); a sequence over them that a cap of two and a half entries has to evict from.
PROMPTS = (
    "a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air",
    "a green tram gliding along a wet harbor road at dawn, copper bell chiming once, camera drifting behind, cool soft light, thin mist over the water",
    "a yellow cart rolling across a stone bridge at noon, wooden wheels clattering softly, camera rising above, bright flat light, loose straw in the wind",
    "a blue scooter cutting through a narrow market lane at dusk, small horn sounding twice, camera tilting upward, amber window light, bright steam in the street",
)
# (label, prompt index, seed). The seed is not in the key, so P0 again is a hit. P0's hit after P1 was written makes P0
# the more recently used, so with a cap of two and a half entries P2's commit has to take P1 and not P0 (least recently
# used, not first in first out); P0 is then a hit that survived an eviction; P3's commit takes P2, and P1, evicted at
# P2's commit, is a miss when it comes back.
SEQUENCE = (
    ("P0 first", 0, 1000),
    ("P0 new seed", 0, 1001),
    ("P1", 1, 1002),
    ("P0 new seed, after P1 was written", 0, 1003),
    ("P2 (its commit evicts P1)", 2, 1004),
    ("P0 new seed, survived P2's eviction", 0, 1005),
    ("P3 (its commit evicts P2)", 3, 1006),
    ("P1 again (it was evicted)", 1, 1007),
)


# ------------------------------------------------------------------------------------------------- the judge
def entry_id(path_or_id: str) -> str:
    """`<family>/<key>` from an evicted path (the worker reports the entry directory) or from an id already."""
    parts = pathlib.PureWindowsPath(str(path_or_id)).parts
    return "/".join(parts[-2:]) if len(parts) >= 2 else str(path_or_id)


def replay(keys: list[str], start_order: list[str], entry_bytes: dict, cap: int) -> list[dict]:
    """The cache's own rules over a sequence of entry ids. `start_order` is what the directory held when the sweep
    began, least recently used first; `entry_bytes` maps id -> size on disk. Returns, per step, what the cache
    should have done: {"id", "hit", "evicted": [ids], "total": bytes held after}."""
    age = {k: i for i, k in enumerate(start_order)}
    clock = len(age)
    out = []
    for key in keys:
        clock += 1
        if key in age:
            age[key] = clock
            out.append({"id": key, "hit": True, "evicted": [], "total": sum(entry_bytes[k] for k in age)})
            continue
        age[key] = clock
        evicted: list[str] = []
        total = sum(entry_bytes[k] for k in age)
        if cap:
            for victim in sorted((k for k in age if k != key), key=lambda k: age[k]):
                if total <= cap:
                    break
                total -= entry_bytes[victim]
                del age[victim]
                evicted.append(victim)
        out.append({"id": key, "hit": False, "evicted": evicted, "total": total})
    return out


def judge(steps: list[dict], cap_bytes: int, start: dict, family: str) -> list[dict]:
    """Hold the sweep's measured steps to the receipts' contract. `start` is the cache as the sweep found it:
    {"entries": {id: bytes}, "order": [ids, least recently used first], "disk": bytes under the cache directory}.
    Pure, so the self-test can drive it with a modelled gateway and with mutants of one."""
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    ltx = family in FAMILIES
    check("the family is one the entry formula covers (LTX 2.5: rows x 3840 x 49 x 4)", ltx, family)
    for s in steps:
        if s.get("status") != "completed":
            check(f"{s.get('label')}: the job completed", False, str(s.get("error") or s.get("status")))
    if not steps or any(s.get("status") != "completed" for s in steps):
        return checks
    ids = [s.get("id") for s in steps]
    check("every receipt names its cache key", all(isinstance(i, str) and not i.endswith("/None") and "/" in i for i in ids), json.dumps(ids))
    if not all(isinstance(i, str) and not i.endswith("/None") and "/" in i for i in ids):
        return checks

    first_miss: dict[str, dict] = {}
    for s in steps:
        if s.get("hit") is False and s["id"] not in first_miss:
            first_miss[s["id"]] = s
    entry_bytes = {k: first_miss[k].get("entry_on_disk_bytes") or 0 for k in first_miss}
    entry_bytes.update({k: v for k, v in (start.get("entries") or {}).items() if k not in entry_bytes})
    unknown = sorted({i for i in ids if not entry_bytes.get(i)})
    check("every entry's size on disk is known (measured the moment it was written, or at the start)", not unknown, json.dumps(unknown))
    if unknown:
        return checks
    biggest = max(entry_bytes[i] for i in set(ids))
    judgeable = cap_bytes > 0 and biggest < cap_bytes
    check("the cap can be judged: one entry sits under it (the newest entry is never evicted, so a cap below one entry cannot hold)",
          judgeable, f"cap {cap_bytes} B, largest entry {biggest} B")
    if not judgeable:
        return checks

    order = list(start.get("order") or sorted((start.get("entries") or {})))
    plan = replay(ids, order, entry_bytes, cap_bytes)
    evict_steps = [i for i, p in enumerate(plan) if p["evicted"]]
    touched = {k: -1 for k in order}
    gone: set[str] = set()
    evicted_then_missed = survivor_hit = False
    for i, (s, p) in enumerate(zip(steps, plan)):
        k = p["id"]
        if p["hit"]:
            if any(touched.get(k, i) < j < i for j in evict_steps):
                survivor_hit = True
        elif k in gone:
            evicted_then_missed = True
            gone.discard(k)
        touched[k] = i
        for victim in p["evicted"]:
            gone.add(victim)
            touched.pop(victim, None)
    check("the sweep exercises the cap: the replay evicts at least one entry, misses on an evicted one and hits on a survivor",
          bool(evict_steps) and evicted_then_missed and survivor_hit,
          f"{len(evict_steps)} step(s) with evictions, a miss on an evicted entry {evicted_then_missed}, a hit on a survivor {survivor_hit}; "
          "if the entries are not about two to three to the cap, change --cap-mb and the gateway's ZETHUS_TEXT_CACHE_MB together")

    previous_disk = start.get("disk", sum((start.get("entries") or {}).values()))
    for n, (s, p) in enumerate(zip(steps, plan), start=1):
        label = f"step {n} ({s['label']})"
        check(f"{label}: a {'hit' if p['hit'] else 'miss'}, as the cache's own rules say", s.get("hit") is p["hit"],
              f"receipt hit={s.get('hit')}, replay hit={p['hit']}")
        staged = s.get("staged_bytes")
        shape = s.get("staged_shape") or []
        rows = shape[0] if len(shape) == 3 and list(shape[1:]) == [3840, 49] else None
        formula = None if rows is None else rows * ROW_BYTES
        trimmed = (rows is not None and isinstance(staged, int) and 1 <= rows <= MAX_ROWS
                   and formula <= staged <= formula + HEADER_SLACK and staged < UNTRIMMED_LTX_BYTES // 8)
        check(f"{label}: the staged text is the trimmed shape (rows x {ROW_BYTES} B plus a header and the mask, at most {MAX_ROWS} rows)",
              trimmed, f"shape {shape}, {staged} B, formula {formula} B, an untrimmed entry is {UNTRIMMED_LTX_BYTES} B")
        check(f"{label}: no negative is staged on the LTX route", s.get("negative_bytes") in (None, 0), f"negative bytes {s.get('negative_bytes')}")
        phases = s.get("phases_ms") or {}
        if p["hit"]:
            miss = first_miss.get(p["id"])
            check(f"{label}: a hit stages the bytes the miss wrote", miss is None or miss.get("staged_bytes") == staged,
                  f"{staged} B against {None if miss is None else miss.get('staged_bytes')} B")
            check(f"{label}: a hit runs no encode and no stage-write (the pre-stage's own phases)",
                  "encode_ms" not in phases and "stage_write_ms" not in phases, json.dumps(phases))
            check(f"{label}: a hit leaves the cache directory as it was", s.get("cache_on_disk_bytes") == previous_disk,
                  f"{s.get('cache_on_disk_bytes')} B against {previous_disk} B")
        else:
            check(f"{label}: the worker applied the cap the caller says it started with", s.get("cap") == cap_bytes,
                  f"receipt cap {s.get('cap')} B, the caller's {cap_bytes} B")
            check(f"{label}: the worker's own byte count is the bytes on disk", s.get("receipt_bytes") == s.get("cache_on_disk_bytes"),
                  f"receipt {s.get('receipt_bytes')} B, disk {s.get('cache_on_disk_bytes')} B")
            check(f"{label}: the directory is within the cap", isinstance(s.get("cache_on_disk_bytes"), int) and s["cache_on_disk_bytes"] <= cap_bytes,
                  f"{s.get('cache_on_disk_bytes')} B against {cap_bytes} B")
            check(f"{label}: the entry just written is on disk", s.get("entry_on_disk") is True, f"entry {p['id']}")
            got = sorted(entry_id(x) for x in (s.get("evicted") or []))
            check(f"{label}: the entries evicted are the least recently used the replay names", got == sorted(p["evicted"]),
                  f"receipt {got}, replay {sorted(p['evicted'])}")
            still = sorted(set(s.get("ids_on_disk") or []) & set(got))
            check(f"{label}: the entries the receipt says were evicted are gone from disk", not still, json.dumps(still))
        if isinstance(s.get("cache_on_disk_bytes"), int):
            previous_disk = s["cache_on_disk_bytes"]
    miss_times = [s["prestage_total_ms"] for s in steps if s.get("hit") is False and isinstance(s.get("prestage_total_ms"), (int, float))]
    hit_times = [s["prestage_total_ms"] for s in steps if s.get("hit") is True and isinstance(s.get("prestage_total_ms"), (int, float))]
    if miss_times and hit_times:
        check("a hit's pre-stage is faster than the fastest miss's (the encoder is skipped)", max(hit_times) < min(miss_times),
              f"hits {hit_times} ms, misses {miss_times} ms")
    return checks


# ------------------------------------------------------------------------------------------------- the run
def shared_checkout() -> pathlib.Path:
    """The tree that owns the lease file: the shared checkout, which is the parent of the git common dir (a worktree
    has the same common dir and no Temp/gpu.lock of its own). This tree when git cannot say."""
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], capture_output=True, text=True, timeout=20)
        common = pathlib.Path(out.stdout.strip())
        if out.returncode == 0 and common.name == ".git":
            return (common if common.is_absolute() else (ROOT / common)).resolve().parent
    except (OSError, subprocess.SubprocessError):
        pass
    return ROOT


def lease_state(lease_root: pathlib.Path) -> tuple[str | None, str | None]:
    """(agent, task) of the lease file under `lease_root`, (None, None) when the card is free (the file gpu_lease.py writes)."""
    lock = lease_root / "Temp" / "gpu.lock"
    if not lock.exists():
        return None, None
    try:
        data = json.loads(lock.read_text(encoding="utf-8"))
    except Exception:
        return "unreadable lease", None
    return str(data.get("agent", "?")), str(data.get("task", "?"))


def cache_dir(root: pathlib.Path) -> pathlib.Path:
    return root / "Temp" / "ipc_text_cache"


def cache_bytes(root: pathlib.Path) -> int:
    total = 0
    base = cache_dir(root)
    if base.is_dir():
        for path in base.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
    return total


def entries_on_disk(root: pathlib.Path) -> dict[str, int]:
    """`<family>/<key>` -> bytes for every entry directory of every family, counted the way the worker counts one."""
    found: dict[str, int] = {}
    base = cache_dir(root)
    if base.is_dir():
        for meta in sorted(base.glob("*/*/meta.json")):
            entry = meta.parent
            try:
                found[f"{entry.parent.name}/{entry.name}"] = sum(child.stat().st_size for child in entry.iterdir() if child.is_file())
            except OSError:
                continue
    return found


def entry_order(root: pathlib.Path) -> list[str]:
    """The entry ids, least recently used first, by `meta.json` mtime (the worker's own order)."""
    ranked = []
    base = cache_dir(root)
    if base.is_dir():
        for meta in base.glob("*/*/meta.json"):
            try:
                ranked.append((meta.stat().st_mtime, f"{meta.parent.parent.name}/{meta.parent.name}"))
            except OSError:
                continue
    return [name for _mtime, name in sorted(ranked)]


def post(path: str, body: dict) -> dict:
    request = urllib.request.Request(GATEWAY + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def get(path: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(GATEWAY + path, timeout=timeout) as response:
        return json.loads(response.read())


def run_job(body: dict, timeout_s: float) -> dict:
    job_id = post("/api/v1/generate", body)["job_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(3)
        try:
            record = get(f"/api/v1/jobs/{job_id}")
        except Exception:
            continue
        if record.get("status") in ("completed", "failed", "cancelled"):
            return record
    raise RuntimeError(f"job {job_id} did not end within {timeout_s:.0f} s")


def read_receipt(record: dict) -> dict:
    result = record.get("result") or {}
    staging = result.get("staging") or {}
    hidden = staging.get("text_hidden_states") or {}
    negative = staging.get("negative_text_hidden_states") or {}
    cache = staging.get("text_cache") or {}
    prestage = result.get("prestage_breakdown") or {}
    return {"job_id": record.get("job_id"), "status": record.get("status"), "error": record.get("error"),
            "staged_bytes": hidden.get("bytes"), "staged_shape": hidden.get("shape"), "negative_bytes": negative.get("bytes"),
            "hit": cache.get("hit"), "key": cache.get("key"), "evicted": cache.get("evicted") or [],
            "cap": cache.get("cap"), "receipt_bytes": cache.get("bytes"),
            "phases_ms": prestage.get("phases_ms") or {}, "prestage_total_ms": prestage.get("total_ms"),
            "seconds": result.get("duration_s")}


def run_sweep(args, root: pathlib.Path, model: str) -> list[dict]:
    steps: list[dict] = []
    for label, prompt_index, seed in SEQUENCE:
        body = {"model_id": model, "prompt": PROMPTS[prompt_index], "negative_prompt": "", "steps": args.steps,
                "resolution": args.resolution, "frames": args.frames, "seed": seed, "format": "h264"}
        step = {"label": label, "prompt_index": prompt_index, "seed": seed}
        try:
            step.update(read_receipt(run_job(body, args.timeout_s)))
        except Exception as error:  # noqa: BLE001 - the receipt records the failure
            step.update({"status": "error", "error": str(error)})
        step["id"] = f"{args.family}/{step.get('key')}"
        step["cache_on_disk_bytes"] = cache_bytes(root)
        on_disk = entries_on_disk(root)
        step["ids_on_disk"] = sorted(on_disk)
        step["entry_on_disk"] = step["id"] in on_disk
        step["entry_on_disk_bytes"] = on_disk.get(step["id"], 0)
        steps.append(step)
        print(f"[{label}] {json.dumps({k: v for k, v in step.items() if k != 'ids_on_disk'})}", flush=True)
    return steps


# ------------------------------------------------------------------------------------------------- the self-test
FAKE_FAMILY = "ltx25_distilled"


def _model_sweep(cap: int, rows: int = 37, start_order: list[str] | None = None, entry_extra: int = 260) -> tuple[list[dict], dict]:
    """A modelled gateway that follows the cache's rules to the letter: what a correct worker's receipts would say."""
    size = rows * ROW_BYTES + 900
    entry = size + entry_extra                                    # the entry's files: the staged text and its meta.json
    held: dict[str, int] = {}
    for rank, i in enumerate(start_order or []):
        held[i] = rank
    clock = len(held)
    steps = []
    for label, prompt_index, seed in SEQUENCE:
        clock += 1
        ident = f"{FAKE_FAMILY}/key{prompt_index:02d}"
        step = {"label": label, "prompt_index": prompt_index, "seed": seed, "status": "completed", "job_id": f"j{clock}",
                "staged_bytes": size, "staged_shape": [rows, 3840, 49], "negative_bytes": None, "id": ident,
                "key": ident.split("/")[1], "cap": None, "receipt_bytes": None, "evicted": [], "seconds": 5.0}
        if ident in held:
            held[ident] = clock
            step.update({"hit": True, "phases_ms": {"flush_ms": 40.0}, "prestage_total_ms": 55.0})
        else:
            held[ident] = clock
            evicted = []
            total = entry * len(held)
            for victim in sorted((k for k in held if k != ident), key=lambda k: held[k]):
                if total <= cap:
                    break
                total -= entry
                del held[victim]
                evicted.append(f"S:\\x\\Temp\\ipc_text_cache\\{victim.replace('/', chr(92))}")
            step.update({"hit": False, "phases_ms": {"encode_ms": 9000.0, "stage_write_ms": 30.0, "flush_ms": 40.0},
                         "prestage_total_ms": 9100.0, "evicted": evicted, "cap": cap, "receipt_bytes": total})
        step["cache_on_disk_bytes"] = entry * len(held)
        step["ids_on_disk"] = sorted(held)
        step["entry_on_disk"] = ident in held
        step["entry_on_disk_bytes"] = entry
        steps.append(step)
    names = list(start_order or [])
    return steps, {"entries": {i: entry for i in names}, "order": names, "disk": entry * len(names)}


def self_test() -> int:
    import copy
    ok = True

    def expect(name: str, steps, cap, start, want_pass: bool, family: str = FAKE_FAMILY) -> None:
        nonlocal ok
        checks = judge(steps, cap, start, family)
        failed = [c["name"] for c in checks if not c["pass"]]
        good = (not failed) if want_pass else bool(failed)
        ok = ok and good
        if good:
            tail = "" if want_pass else f"\n         caught by: {failed[0]}"      # the first check that fails, so a mutant caught for the wrong reason shows
        else:
            tail = "  <- failed: " + "; ".join(failed[:3]) if want_pass else "  <- the judge passed it"
        print(f"  [{'PASS' if good else 'FAIL'}] {name}{tail}")

    entry = 37 * ROW_BYTES + 900 + 260
    cap = int(entry * 2.5)
    base, start = _model_sweep(cap)
    expect("a modelled correct gateway passes (eight jobs, three evictions, a hit on a survivor, a miss on an evicted entry)", base, cap, start, True)
    held_steps, held_start = _model_sweep(cap, start_order=[f"{FAKE_FAMILY}/key00"])
    held_steps[0].update({"hit": True, "phases_ms": {"flush_ms": 40.0}, "prestage_total_ms": 55.0, "evicted": [], "cap": None, "receipt_bytes": None})
    expect("a sweep that starts on a cache already holding P0's entry reads its first job as a hit and passes", held_steps, cap, held_start, True)

    def mutant(name, edit, cap_arg=cap, start_arg=None, family=FAKE_FAMILY, steps_from=None):
        steps = copy.deepcopy(base if steps_from is None else steps_from)
        edit(steps)
        expect(name, steps, cap_arg, start if start_arg is None else start_arg, False, family)

    def all_misses(steps):
        return [s for s in steps if s["hit"] is False]

    mutant("no trim (the staged text is the untrimmed 770,707,624 bytes) is caught",
           lambda st: [s.update({"staged_bytes": UNTRIMMED_LTX_BYTES, "staged_shape": [1024, 3840, 49]}) for s in st])
    mutant("a 700 MB entry (what the old probe's 'below untrimmed' let through) is caught",
           lambda st: [s.update({"staged_bytes": 700_000_000, "staged_shape": [930, 3840, 49]}) for s in st])
    mutant("bytes that are not rows x row size plus a header are caught", lambda st: st[0].update({"staged_bytes": st[0]["staged_bytes"] + 40_000}))
    mutant("a shape that is not [rows, 3840, 49] is caught", lambda st: st[0].update({"staged_shape": [37, 3840]}))
    mutant("the first job reporting a hit when the cache was empty is caught", lambda st: st[0].update({"hit": True}))
    mutant("a repeat prompt reporting a miss is caught", lambda st: st[1].update({"hit": False}))
    mutant("a hit that ran the encoder is caught", lambda st: st[3].update({"phases_ms": {"encode_ms": 9000.0}}))
    mutant("a hit that wrote a stage is caught", lambda st: st[3].update({"phases_ms": {"stage_write_ms": 30.0}}))
    mutant("a hit that staged another trimmed entry's bytes is caught",
           lambda st: st[1].update({"staged_bytes": 38 * ROW_BYTES + 900, "staged_shape": [38, 3840, 49]}))
    mutant("a hit that grew the cache directory is caught", lambda st: st[3].update({"cache_on_disk_bytes": st[3]["cache_on_disk_bytes"] + 4096}))
    mutant("a directory over the cap (the worker's count agreeing with the disk) is caught",
           lambda st: st[4].update({"cache_on_disk_bytes": cap + 1, "receipt_bytes": cap + 1}))
    mutant("an eviction the receipt never reported is caught", lambda st: st[4].update({"evicted": []}))
    mutant("first in first out instead of least recently used (a hit that does not refresh: P0 evicted, P1 kept) is caught",
           lambda st: st[4].update({"evicted": [f"S:\\x\\Temp\\ipc_text_cache\\{FAKE_FAMILY}\\key00"]}))
    mutant("an eviction nobody was due is caught", lambda st: st[2].update({"evicted": [f"S:\\x\\Temp\\ipc_text_cache\\{FAKE_FAMILY}\\key00"]}))
    mutant("the newest entry missing from disk is caught", lambda st: st[6].update({"entry_on_disk": False}))
    mutant("an entry the receipt evicted that is still on disk is caught",
           lambda st: st[4].update({"ids_on_disk": sorted(set(st[4]["ids_on_disk"]) | {f"{FAKE_FAMILY}/key01"})}))
    mutant("a worker whose cap is not the caller's (a stale or default cap) is caught",
           lambda st: [s.update({"cap": 2048 * 1024 * 1024}) for s in all_misses(st)])
    mutant("a worker count that is not the bytes on disk is caught", lambda st: st[2].update({"receipt_bytes": st[2]["receipt_bytes"] - 4096}))
    mutant("a worker that reports no count at all is caught", lambda st: st[2].update({"receipt_bytes": None}))
    mutant("a staged negative on the LTX route is caught", lambda st: st[0].update({"negative_bytes": ROW_BYTES}))
    mutant("a job that did not complete is caught", lambda st: st[6].update({"status": "failed", "error": "refused"}))
    mutant("a receipt with no cache key is caught", lambda st: st[2].update({"id": f"{FAKE_FAMILY}/None"}))
    mutant("a hit slower than the fastest miss is caught", lambda st: st[3].update({"prestage_total_ms": 20000.0}))
    mutant("an H3 family (the LTX formula does not cover it) is refused", lambda st: None, family="h3_fasth3_omni")
    big_cap = entry * 40
    big_steps, big_start = _model_sweep(big_cap)
    expect("a cap the sweep never reaches (no eviction) is 'cannot judge' and fails", big_steps, big_cap, big_start, False)
    tiny_cap = entry // 2
    tiny_steps, tiny_start = _model_sweep(tiny_cap)
    expect("a cap below one entry is 'cannot judge' and fails", tiny_steps, tiny_cap, tiny_start, False)
    expect("a cap of 0 (unbounded) is 'cannot judge' and fails", base, 0, start, False)
    # the replay itself: least recently used first, the newest kept, a hit refreshes
    sizes = {"f/a": 10, "f/b": 10, "f/c": 10, "f/d": 10}
    out = replay(["f/a", "f/b", "f/a", "f/c", "f/d"], [], sizes, 25)
    replay_ok = ([p["hit"] for p in out] == [False, False, True, False, False]
                 and out[3]["evicted"] == ["f/b"] and out[4]["evicted"] == ["f/a"] and out[4]["total"] == 20)
    ok = ok and replay_ok
    print(f"  [{'PASS' if replay_ok else 'FAIL'}] the replay evicts the least recently used entry, a hit refreshes it, the newest is never the victim")
    print("self-test:", "all caught" if ok else "A CHECK DID NOT BEHAVE")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-197 C1's card leg: the trim, the hit and the cache's cap")
    parser.add_argument("--family", default="ltx25_distilled", help="the hybrid family to drive (LTX 2.5 only)")
    parser.add_argument("--model", default=None, help="the checkpoint id (default: the family's first runnable)")
    parser.add_argument("--cap-mb", type=int, default=None,
                        help="the cap the gateway was started with (ZETHUS_TEXT_CACHE_MB, an integer): the worker's receipts are held to it")
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--resolution", default="256x192", help="a 64-multiple, the distilled route's own size law")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--gateway", default=None, help="the gateway base URL (default: $ZETHUS_GATEWAY, else 127.0.0.1:31100)")
    parser.add_argument("--root", default=None, help="the tree whose Temp/ipc_text_cache the gateway uses (default: this tree)")
    parser.add_argument("--lease-root", default=None, help="the tree that owns Temp/gpu.lock (default: the shared checkout)")
    parser.add_argument("--holder", default=None, help="the caller holds the lease as this name; the probe checks the lease file says so")
    parser.add_argument("--agent", default=os.environ.get("ZETHUS_AGENT", "unnamed"), help="the name the receipt carries")
    parser.add_argument("--allow-existing", action="store_true",
                        help="run on a cache that already holds more than the cap (the sweep's commits will evict those entries)")
    parser.add_argument("--self-test", action="store_true", help="run the judge against a modelled gateway and its mutants; no card")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    global GATEWAY
    if args.gateway:
        GATEWAY = args.gateway.rstrip("/")
    root = pathlib.Path(args.root).resolve() if args.root else ROOT
    lease_root = pathlib.Path(args.lease_root).resolve() if args.lease_root else shared_checkout()

    if args.family not in FAMILIES:
        print(f"[refused] {args.family}: the sweep judges the LTX 2.5 entry formula; H3's staged text is a fixed size "
              "(probe_hybrid_prestage covers it)", flush=True)
        return 3
    if args.cap_mb is None or args.cap_mb <= 0:
        print("[refused] --cap-mb is required (the integer the gateway was started with as ZETHUS_TEXT_CACHE_MB): "
              "without it the cap check would judge nothing", flush=True)
        return 3
    agent, task = lease_state(lease_root)
    if agent is not None and (args.holder is None or agent != args.holder):
        print(f"[refused] the card is held by {agent} on {task} ({lease_root}): nothing started"
              + ("" if args.holder else " (pass --holder NAME when the lease is the caller's own)"), flush=True)
        return 3
    if args.holder and agent is None:
        print(f"[refused] --holder {args.holder} says the caller holds the lease, and {lease_root}\\Temp\\gpu.lock is not there: nothing started",
              flush=True)
        return 3
    cap = args.cap_mb * 1024 * 1024
    start_entries = entries_on_disk(root)
    start = {"entries": start_entries, "order": entry_order(root), "disk": cache_bytes(root)}
    if not args.allow_existing and start["disk"] > cap:
        print(f"[refused] {cache_dir(root)} holds {start['disk']} B in {len(start_entries)} entries, over the cap ({cap} B): the first "
              "commit would evict other lanes' entries; run on a tree with its own cache or pass --allow-existing", flush=True)
        return 3

    model = args.model
    if model is None:
        for entry in get("/api/v1/models").get("models", []):
            if entry.get("engine_family") == args.family and entry.get("runnable"):
                model = entry["model_id"]
                break
    if model is None:
        print(f"[refused] no runnable checkpoint for {args.family}", flush=True)
        return 3

    steps = run_sweep(args, root, model)
    checks = judge(steps, cap, start, args.family)
    failed = [check for check in checks if not check["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_z197_text_cache_sweep.json"
    receipt.write_text(json.dumps({
        "schema": "zethus.receipt.z197_text_cache_sweep/2", "task": "Z-197 C1 card leg", "agent": args.agent,
        "family": args.family, "model": model, "cap_bytes": cap, "root": str(root), "start": start,
        "verdict": "PASS" if not failed else "FAIL", "checks": checks, "steps": steps}, indent=1), encoding="utf-8")
    for check in failed:
        print(f"[FAIL] {check['name']}: {check['detail']}", flush=True)
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks PASS -> {receipt.name}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
