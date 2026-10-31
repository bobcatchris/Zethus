"""CPU-only: the receipts of a Z-241 release session, held to what makes them evidence that a job's staging directory is gone after the job.

Z-241 (QA, 10:27): the LTX route made `Temp/ipc_staging/<job>/` for the text states it hands the core and never removed it; only the H3
post-stage did. Every cache-off or uncommitted LTX job therefore left a 735 MiB file for good (19 of them, 13.6 GiB, when QA counted). The fix
wraps `dispatch_generate`: the job's own directory is removed when the job ends, a janitor removes the gateway's orphans a day old, and the
result names both (`staging_cleaned`, `staging_released`, `staging_janitor`). The row closes on "a post-fix receipt that shows a job's directory
gone after the job". This file holds one session's receipts to that sentence, and to the ways the sentence could be true by accident.

The session (release_session.ps1) runs three LTX jobs on one core and two gateways, the hybrid route at the production default:

    gateway A   ZETHUS_TEXT_CACHE=off      r1  the frozen workload; nothing links its staged text, so before the fix all of it stayed
    gateway B   the product default        r2  a prompt the cache has never seen: a miss, which links its staged text into the cache
                                           r3  that prompt again: a hit, which links the entry back into its own directory

and, before gateway A starts, three directories planted in Temp/ipc_staging: a `zethus_job_` one three days old (the janitor must remove it), a
hand-named one three days old and a `zethus_job_` one made just now (both must stay). The check reads the disk itself, not only the receipts.

Judged (a red makes the session FAIL; each is a way the receipts would not show what the row asks):

    1. the session names the commit and says the files this fix lives in were as committed and hold the fix; no code moved while it ran;
    2. every job the plan names ran on the gateway the plan names, completed on the hybrid route with the runner's own verdict PASS, on the one
       core; r1 is the frozen LTX workload, r2 differs from it in its prompt only, r3 is r2 again, and no job names an adapter;
    3. each job's result says its directory was removed (staging_cleaned, staging_released naming the directory, its files and bytes and the
       bytes really freed, nothing retained), the directory carries the job's own id, and it is not on the disk;
    4. r1 (the cache off) got all of its staged text back: freed bytes at least the staged text's size;
    5. the cache did what each gateway was set to (r1 and r2 encoded, r3 hit r2's key), r2's entry is on disk with its meta.json and its text
       file whole and linked only by the cache (the job directories' links are gone, the cache's own stays), and r3's latents are r2's bytes;
    6. the janitor, through the live gateway: the planted old `zethus_job_` directory is gone after r1, the hand-named and the young one are
       still there, and r1's result names the janitor with at least one directory removed;
    7. nothing new is left in Temp/ipc_staging, by the script's own listing and by this check's (every `zethus_job_` directory there after the
       session was there before it, and none is one of the session's jobs);
    8. the memory bar held in every job (the core's peak under the cap, judged spill 0.0).

Read, not judged: the table (per job: hit, the staged text, the directory's files and bytes, the bytes freed, the janitor), the bytes the
release returned to the volume, and what the cache's link kept.

With --remove-cache-entry, once the verdict is PASS the check gives back the one thing the session itself left on the volume: r2's text-cache entry
(its prompt carries the session's tag, so nothing hits it again, and the cache has no cap: Z-197). Only r2's own entry, only after a pass, and only
when r2 was a miss; the rules are in remove_session_cache_entry. A FAIL keeps it for whoever reads the failure.

    python release_check.py --legs legs.json [--reference RECEIPT] [--cap-mb 20876] [--remove-cache-entry]
    python release_check.py --self-test        # synthetic receipts and directories: the clean set passes, each fault is caught

Exit 0 only when every judged check passes. The receipt lands in outputs/receipts/<stamp>_z241_release_check_<verdict>.json."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapter_check import DEFAULT_CAP_MB, STAGES, ps_parse_errors  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
LTX_MODEL = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
STUDIO_NEGATIVE = "blurry, low quality, artifacts, watermark"      # frontend/src/store/useSettingsStore.ts DEFAULT_NEGATIVE_PROMPT
FROZEN_SEED = 424242
JOB_PREFIX = "zethus_job_"                                           # backend/app/config.py JOB_ID_PREFIX
TEXT_FILE = "text_hidden_states.safetensors"
FROZEN_PROMPT = ("a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, "
                 "warm rim light, fine dust in the air")
PLAN = {                              # the three jobs, in the order the session runs them
    "r1": {"gw": "cacheoff", "what": "cache off: the leak QA measured (nothing else links the staged text)"},
    "r2": {"gw": "cacheon", "what": "cache on, a prompt the cache has never seen: a miss that links its staged text into the cache"},
    "r3": {"gw": "cacheon", "what": "cache on, the same prompt: a hit that links the entry into its own directory"},
}
PLANT_ORPHAN = "zethus_job_z241_orphan"       # a gateway job directory three days old: the janitor removes it
PLANT_HAND_NAMED = "z241-hand-named"          # a hand-named directory three days old: the janitor leaves it
PLANT_YOUNG = "zethus_job_z241_young"         # a gateway job directory made at the start: too young to touch
PLANT_AGE_HOURS = 72


# ---------------------------------------------------------------------------------------------------- reading the session's files
def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def result_of(receipt: dict) -> dict:
    return receipt.get("result") or {}


def request_of(receipt: dict) -> dict:
    return {k: v for k, v in (receipt.get("request") or {}).items() if k != "loras"}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def facts(receipt: dict) -> dict:
    """One job's staging figures as its receipt carries them (None where a field is absent)."""
    res = result_of(receipt)
    staging = res.get("staging") or {}
    text = staging.get("text_hidden_states") or {}
    cache = staging.get("text_cache") or {}
    released = res.get("staging_released")
    return {
        "job_id": receipt.get("job_id"),
        "dir": staging.get("dir"),
        "family": staging.get("family"),
        "text_bytes": text.get("bytes"),
        "hit": cache.get("hit"),
        "key": cache.get("key"),
        "cleaned": res.get("staging_cleaned"),
        "retained": res.get("staging_retained"),
        "released": released if isinstance(released, dict) else None,
        "janitor": res.get("staging_janitor"),
    }


def candidates(value, roots: list[Path]) -> list[Path]:
    """Where a path a receipt names can be on this machine: itself when absolute, else under each root."""
    path = Path(str(value))
    return [path] if path.is_absolute() else [root / path for root in roots]


def job_dirs(directory: Path) -> set[str]:
    """The gateway-named job directories in one staging root (hand-named ones are not the gateway's)."""
    try:
        return {e.name for e in os.scandir(directory) if e.is_dir(follow_symlinks=False) and e.name.startswith(JOB_PREFIX)}
    except OSError:
        return set()


def cache_entry(family, key, roots: list[Path], cache_roots: list[Path]) -> Path | None:
    for base in list(cache_roots) + [root / "Temp" / "ipc_text_cache" for root in roots]:
        entry = base / str(family) / str(key)
        if family and key and entry.is_dir():
            return entry
    return None


KEY_RE = re.compile(r"^[0-9a-f]{16}$")
FAMILY_RE = re.compile(r"^[a-z0-9_]+$")


def _tree_bytes(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


def remove_session_cache_entry(jobs: list[dict], roots: list[Path], cache_roots: list[Path] | None = None) -> dict:
    """The session's own text-cache entry, given back once the check has passed. r2's prompt carries the session's tag, so its miss wrote an entry that
    nothing will hit again: 735 MiB, in a cache that has no cap (Z-197). It is removed only when all of these hold: r2 is in the session and was a miss
    (a hit means the entry was not this session's to remove), its key is not r1's (r1's prompt is the frozen one, whose entry other sessions hit), the key
    is sixteen hex digits and the family a plain name (so nothing here is a path), and the entry is a real directory directly under <base>/<family> with
    <base> one of the cache roots. Anything else is left where it is, and the answer says why."""
    by_id = {j["id"]: j for j in jobs}
    out = {"removed": False, "path": None, "freed_bytes": 0, "reason": ""}
    if "r2" not in by_id:
        out["reason"] = "no r2 in the session"
        return out
    f2 = facts(by_id["r2"]["receipt"])
    f1 = facts(by_id["r1"]["receipt"]) if "r1" in by_id else {}
    family, key = f2["family"], f2["key"]
    if f2["hit"] is not False:
        out["reason"] = f"r2 was not a miss (hit {f2['hit']!r}): the entry was not this session's to remove"
        return out
    if not (isinstance(key, str) and KEY_RE.match(key) and isinstance(family, str) and FAMILY_RE.match(family)):
        out["reason"] = f"r2's key {key!r} or family {family!r} is not a plain cache name"
        return out
    if f1.get("key") == key:
        out["reason"] = "r2's key is r1's: the frozen prompt's entry stays"
        return out
    for base in list(cache_roots or []) + [root / "Temp" / "ipc_text_cache" for root in roots]:
        entry = base / family / key
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
            if entry.resolve().parent != (base / family).resolve() or (base / family).resolve().parent != base.resolve():
                continue
        except OSError:
            continue
        freed = _tree_bytes(entry)
        try:
            shutil.rmtree(entry)
        except OSError as e:
            out["reason"] = f"{entry}: {e}"
            return out
        gone = not entry.exists()
        out.update(removed=gone, path=str(entry), freed_bytes=freed, reason="" if gone else f"{entry} is still there")
        return out
    out["reason"] = "no cache entry of r2's key on this machine"
    return out


# ---------------------------------------------------------------------------------------------------- the judgement
def judge(jobs: list[dict], session: dict, cap_mb: float, roots: list[Path], reference: dict | None = None,
          cache_roots: list[Path] | None = None) -> tuple[list[tuple[str, bool, str]], dict]:
    """`jobs`: one dict per job that ran - id (r1..r3), gw ('cacheoff' or 'cacheon') and receipt (the loaded receipt). `session`: core_pid, head,
    fix_files_dirty, fix_present, code_changed_during, staging_before and staging_after (the names of the gateway job directories before the
    session planted anything and after it cleaned up), janitor_probe (what the script planted and what was still there after r1). `roots`:
    where a relative path in a receipt can be. `reference`: a receipt of an earlier job of the frozen workload whose latents r1 must reproduce."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    cache_roots = list(cache_roots or [])
    by_id = {j["id"]: j for j in jobs}
    fx = {j["id"]: facts(j["receipt"]) for j in jobs}
    digest = lambda j, s: ((j["receipt"].get("latents") or {}).get(s) or {}).get("sha256")  # noqa: E731

    # 1. the session's own record
    head = str(session.get("head") or "")
    dirty = session.get("fix_files_dirty")
    check("the session records the commit and whether the files this fix lives in were as committed",
          len(head) == 40 and all(c in "0123456789abcdef" for c in head) and isinstance(dirty, bool), f"head {head[:12] or None}, dirty flag {dirty!r}")
    check("the tree the gateway ran holds the Z-241 fix and its files were as committed (the receipts belong to a commit that has it)",
          session.get("fix_present") is True and dirty is False, f"fix present {session.get('fix_present')!r}, files modified {dirty!r}")
    changed = session.get("code_changed_during")
    check("no file under backend/ or native/ changed on the tree while the session ran (a landing would move the code the receipts belong to)",
          isinstance(changed, list) and not changed, f"files changed between the session's start and its end: {changed!r}")

    # 2. the plan, the route, the one core, the workload
    unknown = sorted(set(by_id) - set(PLAN))
    missing = sorted(set(PLAN) - set(by_id))
    mismatch = sorted(i for i in by_id if i in PLAN and by_id[i]["gw"] != PLAN[i]["gw"])
    check("every job the plan names ran, r1 on the cache-off gateway and r2 and r3 on the product default, and no other",
          not unknown and not missing and not mismatch,
          f"ran {sorted(by_id)}" + (f" | unknown {unknown}" if unknown else "") + (f" | missing {missing}" if missing else "")
          + (f" | wrong gateway {mismatch}" if mismatch else ""))
    for j in jobs:
        r = j["receipt"]
        mode = result_of(r).get("execution_mode") or r.get("execution_mode")
        check(f"{j['id']}: completed on the hybrid route with the runner's own verdict PASS",
              r.get("outcome") == "job_completed" and r.get("verdict") == "PASS" and mode == "hybrid",
              f"outcome {r.get('outcome')!r}, verdict {r.get('verdict')!r}, execution_mode {mode!r}")
    pids = {(j["receipt"].get("core_vram") or {}).get("pid") for j in jobs}
    core_pid = session.get("core_pid")
    check("every job ran on the one core process" + (f" the session started (pid {core_pid})" if core_pid else ""),
          len(pids) == 1 and None not in pids and 0 not in pids and (core_pid is None or pids == {core_pid}),
          f"core pids in the receipts: {sorted(p for p in pids if p is not None)}")
    base = request_of(by_id["r1"]["receipt"]) if "r1" in by_id else {}
    frozen = (bool(base) and base.get("model_id") == LTX_MODEL and base.get("seed") == FROZEN_SEED and base.get("negative_prompt") == STUDIO_NEGATIVE
              and base.get("steps") == 8 and base.get("resolution") == "640x384" and base.get("frames") == 17)
    check("r1 is the frozen LTX workload (the LTX model, seed 424242, the Studio's negative prompt, 8 steps, 640x384, 17 frames)", frozen,
          "" if frozen else json.dumps(base, default=str)[:300])
    r2q = request_of(by_id["r2"]["receipt"]) if "r2" in by_id else {}
    r3q = request_of(by_id["r3"]["receipt"]) if "r3" in by_id else {}
    only_prompt = (bool(r2q) and bool(base) and r2q.get("prompt") not in (None, "", base.get("prompt"))
                   and {k: v for k, v in r2q.items() if k != "prompt"} == {k: v for k, v in base.items() if k != "prompt"})
    check("r2 differs from r1 in its prompt only (a prompt the cache cannot already hold)", only_prompt, "" if only_prompt else json.dumps(r2q, default=str)[:300])
    check("r3 is r2 again, field for field (the same prompt, so the same cache key)", bool(r3q) and r3q == r2q, "" if r3q == r2q else json.dumps(r3q, default=str)[:300])
    check("no job names an adapter", not any((j["receipt"].get("request") or {}).get("loras") for j in jobs))

    # 3. each job's directory was removed, and is not on the disk
    gone: dict[str, bool | None] = {}
    for j in jobs:
        f = fx[j["id"]]
        rel = f["released"]
        text_bytes = f["text_bytes"]
        ok = (f["cleaned"] is True and f["retained"] is None and rel is not None and rel.get("removed") is True and rel.get("dir") == f["dir"]
              and is_count(rel.get("files")) and rel["files"] >= 1 and is_number(rel.get("bytes")) and is_number(text_bytes) and rel["bytes"] >= text_bytes
              and is_number(rel.get("freed_bytes")) and 0 <= rel["freed_bytes"] <= rel["bytes"])
        check(f"{j['id']}: the result says the job's staging directory was removed (staging_cleaned, staging_released naming its files, bytes and the bytes really "
              f"freed, nothing retained)", ok, f"cleaned {f['cleaned']!r}, retained {f['retained']!r}, released {f['released']!r}, staged text {text_bytes}")
        name = Path(str(f["dir"])).name if f["dir"] else ""
        check(f"{j['id']}: the removed directory is the job's own (named for its job id)",
              bool(name) and name.startswith(JOB_PREFIX) and name == f["job_id"], f"directory {f['dir']!r}, job id {f['job_id']!r}")
        found = [c for c in candidates(f["dir"], roots) if c.exists()] if f["dir"] else None
        gone[j["id"]] = (not found) if found is not None else None
        check(f"{j['id']}: the directory is not on the disk", found is not None and not found,
              f"{f['dir']!r}" + (f" still exists: {[str(c) for c in found]}" if found else ""))

    # 4. r1: nothing else linked its staged text, so all of it came back
    if "r1" in fx:
        rel = fx["r1"]["released"] or {}
        tb = fx["r1"]["text_bytes"]
        check("r1 (the cache off) got all of its staged text back: bytes freed are at least the staged text's size (before the fix it stayed for good)",
              is_number(rel.get("freed_bytes")) and is_number(tb) and rel["freed_bytes"] >= tb, f"freed {rel.get('freed_bytes')}, staged text {tb}")

    # 5. the cache did what each gateway was set to, and its entry survived the releases
    if {"r1", "r2", "r3"} <= set(fx):
        f1, f2, f3 = fx["r1"], fx["r2"], fx["r3"]
        check("r1 encoded (the cache was off: hit false)", f1["hit"] is False, f"hit {f1['hit']!r}")
        check("r2 was a miss (hit false, a key of its own): the prompt was new to the cache, so its staged text was linked into the cache",
              f2["hit"] is False and bool(f2["key"]) and f2["key"] != f1["key"], f"hit {f2['hit']!r}, key {f2['key']!r} (r1's key {f1['key']!r})")
        check("r3 hit r2's entry (hit true, r2's key): the entry survived r2's release",
              f3["hit"] is True and bool(f3["key"]) and f3["key"] == f2["key"], f"hit {f3['hit']!r}, key {f3['key']!r} (r2's key {f2['key']!r})")
        entry = cache_entry(f2["family"], f2["key"], roots, cache_roots)
        text = entry / TEXT_FILE if entry else None
        try:
            stat = text.stat() if text else None
        except OSError:
            stat = None
        meta = (entry / "meta.json").is_file() if entry else False
        ok = stat is not None and meta and is_number(f2["text_bytes"]) and stat.st_size == f2["text_bytes"] and stat.st_nlink == 1
        check("r2's cache entry is on the disk with its meta.json and its text file whole (the staged size) and linked only by the cache "
              "(the job directories' links are gone, the cache's own stays)", ok,
              f"entry {str(entry) if entry else None}, meta.json {meta}, " + (f"size {stat.st_size} (staged {f2['text_bytes']}), links {stat.st_nlink}" if stat else "no text file"))
        for stage in STAGES:
            a, b = digest(by_id["r2"], stage), digest(by_id["r3"], stage)
            check(f"{stage}: r3's latents are r2's bytes (a hit stages what the miss staged: the release left the entry whole)", bool(a) and a == b,
                  f"r2 {str(a)[:12]} | r3 {str(b)[:12]}")
    if reference is not None and "r1" in by_id:
        ref_req = {k: v for k, v in request_of(reference).items() if k != "negative_prompt"}
        job_req = {k: v for k, v in base.items() if k != "negative_prompt"}
        check("the reference receipt is a job of the frozen workload (model, prompt, seed, steps, resolution, frames; the negative prompt aside: LTX distilled never reads one)",
              bool(job_req) and ref_req == job_req, "" if ref_req == job_req else json.dumps(ref_req, default=str)[:300])
        for stage in STAGES:
            want = ((reference.get("latents") or {}).get(stage) or {}).get("sha256")
            got = digest(by_id["r1"], stage)
            check(f"{stage}: r1's latents equal the reference job's ({str(want)[:12]}), an earlier session's job: the release changed nothing the job produced",
                  bool(want) and got == want, f"r1 {str(got)[:12]}")

    # 6. the janitor, through the live gateway
    jp = session.get("janitor_probe") or {}
    planted = (jp.get("orphan_before") is True and jp.get("hand_named_before") is True and jp.get("young_before") is True
               and is_number(jp.get("orphan_aged_hours")) and jp["orphan_aged_hours"] >= 48)
    check("the janitor's probe was planted: a zethus_job_ directory at least two days old, a hand-named one of the same age and a zethus_job_ one made at the start", planted,
          json.dumps(jp, default=str)[:300])
    check("the old zethus_job_ directory is gone after the first job (the janitor removed it through the live gateway)", planted and jp.get("orphan_after_r1") is False,
          f"orphan still there after r1: {jp.get('orphan_after_r1')!r}")
    check("the hand-named directory and the young zethus_job_ directory were still there after the first job (the janitor spares both)",
          planted and jp.get("hand_named_after_r1") is True and jp.get("young_after_r1") is True,
          f"hand-named {jp.get('hand_named_after_r1')!r}, young {jp.get('young_after_r1')!r}")
    jan = fx["r1"]["janitor"] if "r1" in fx else None
    check("r1's result names the janitor (staging_janitor: at least one directory removed, the bytes freed, nothing failed)",
          isinstance(jan, dict) and is_count(jan.get("removed")) and jan["removed"] >= 1 and is_number(jan.get("freed_bytes")) and not jan.get("failed"), f"{jan!r}")

    # 7. nothing new is left in the staging root
    before = session.get("staging_before")
    after = session.get("staging_after")
    own = {str(fx[i]["job_id"]) for i in fx if fx[i]["job_id"]}
    lists_ok = isinstance(before, list) and isinstance(after, list)
    left = sorted(set(after) - set(before)) if lists_ok else []
    check("by the script's own listing nothing new is left in Temp/ipc_staging: every zethus_job_ directory there after the session was there before it, "
          "and none is one of the session's jobs", lists_ok and not left and not (own & set(after)), f"left behind {left}, own jobs still listed {sorted(own & set(after or []))}")
    live: set[str] = set()
    seen_roots: list[str] = []
    for j in jobs:
        d = fx[j["id"]]["dir"]
        for c in candidates(d, roots) if d else []:
            if c.parent.is_dir() and str(c.parent) not in seen_roots:
                seen_roots.append(str(c.parent))
                live |= job_dirs(c.parent)
    live_left = sorted(live - set(before or []))
    check("by this check's own listing of the same directory nothing new is left either (the disk, not the script's word)",
          lists_ok and bool(seen_roots) and not live_left and not (own & live), f"listed {seen_roots}; new there: {live_left}, own jobs there: {sorted(own & live)}")

    # 8. the memory bar
    for j in jobs:
        r = j["receipt"]
        v, cv, res = r.get("vram") or {}, r.get("core_vram") or {}, result_of(r)
        figures = [x for x in (v.get("peak_dedicated_mb"), cv.get("peak_dedicated_mb"), res.get("vram_dedicated_peak_mb")) if is_number(x)]
        spill = v.get("peak_shared_spill_mb")
        check(f"{j['id']}: the core's peak dedicated memory is under the {cap_mb:.0f} MB cap and the judged shared spill is 0.0",
              len(figures) >= 2 and max(figures) <= cap_mb and is_number(spill) and spill == 0.0,
              f"worker {v.get('peak_dedicated_mb')} | core (receipt) {cv.get('peak_dedicated_mb')} | core result {res.get('vram_dedicated_peak_mb')} MB | judged spill {spill} MB")

    report = {"jobs": [{"id": j["id"], "gateway": j["gw"], "what": PLAN.get(j["id"], {}).get("what"), "receipt": j["receipt"].get("_path"),
                        "directory_gone": gone.get(j["id"]), **fx[j["id"]], "latent_sha256": {st: digest(j, st) for st in STAGES}} for j in jobs],
              "listing": {"before": before, "after": after, "live_new": live_left}}
    report["readings"] = readings(fx, session)
    return checks, report


def readings(fx: dict[str, dict], session: dict) -> dict:
    """What the row's reader wants off the table. Never judged."""
    def mib(value):
        return round(value / 1048576.0, 1) if is_number(value) else None
    per_job = {}
    for i in PLAN:
        if i not in fx:
            continue
        rel = fx[i]["released"] or {}
        per_job[i] = {"hit": fx[i]["hit"], "text_mib": mib(fx[i]["text_bytes"]), "files": rel.get("files"), "dir_mib": mib(rel.get("bytes")),
                      "freed_mib": mib(rel.get("freed_bytes")), "kept_by_a_link_mib": (mib(rel["bytes"] - rel["freed_bytes"])
                                                                                          if is_number(rel.get("bytes")) and is_number(rel.get("freed_bytes")) else None)}
    freed_total = sum(v["freed_mib"] for v in per_job.values() if v["freed_mib"] is not None)
    jan = (fx.get("r1") or {}).get("janitor") or {}
    return {"per_job": per_job, "returned_to_the_volume_mib": round(freed_total, 1), "janitor": {"removed": jan.get("removed"), "freed_mib": mib(jan.get("freed_bytes"))}}


def table(report: dict) -> list[str]:
    def cell(v, width=9):
        return f"{'-':>{width}}" if v is None else (f"{v:>{width}.1f}" if isinstance(v, float) else f"{str(v):>{width}}")
    lines = [f"  {'job':3s} {'gw':8s} {'hit':>5s} {'text MiB':>9s} {'files':>6s} {'dir MiB':>9s} {'freed MiB':>10s} {'linked MiB':>11s}  directory gone  janitor"]
    per = report["readings"]["per_job"]
    for j in report["jobs"]:
        p = per.get(j["id"], {})
        jan = j.get("janitor")
        lines.append(f"  {j['id']:3s} {j['gateway']:8s} {str(j['hit']):>5s} {cell(p.get('text_mib'))} {cell(p.get('files'), 6)} {cell(p.get('dir_mib'))} "
                     f"{cell(p.get('freed_mib'), 10)} {cell(p.get('kept_by_a_link_mib'), 11)}  {str(j['directory_gone']):>14s}  "
                     f"{('removed ' + str(jan.get('removed')) + ', ' + str(round((jan.get('freed_bytes') or 0) / 1048576.0, 1)) + ' MiB') if isinstance(jan, dict) else '-'}")
    lines.append("  (freed = bytes whose only link was the job's directory; linked = bytes the cache entry's own link kept)")
    return lines


def reading_lines(rd: dict) -> list[str]:
    per = rd["per_job"]
    out = []
    if "r1" in per and per["r1"]["freed_mib"] is not None:
        out.append(f"  [READ] the leak, closed: r1's release returned {per['r1']['freed_mib']} MiB to the volume (a cache-off job's staged text; QA counted 735 MiB "
                   f"({770707624 / 1048576.0:.1f} MiB exactly) left behind by each such job before the fix)")
    kept = {i: per[i]["kept_by_a_link_mib"] for i in ("r2", "r3") if i in per}
    out.append(f"  [READ] the cache's own link kept {kept} MiB of the cache-on jobs' directories (r2 a miss, r3 a hit); only their small files were freed")
    out.append(f"  [READ] returned to the volume by the three releases: {rd['returned_to_the_volume_mib']} MiB; the janitor removed {rd['janitor']['removed']} "
               f"directory(ies), {rd['janitor']['freed_mib']} MiB")
    return out


# ---------------------------------------------------------------------------------------------------- the self-test
def _synthetic(root: Path, text_bytes: int = 4096) -> tuple[list[dict], dict, dict]:
    """Three receipts shaped like the runner's, the directories they describe (the staging root with one earlier job directory, r2's cache entry), the
    session record and a reference receipt. Nothing of a job's own directory exists: that is what the fix does."""
    staging = root / "Temp" / "ipc_staging"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "zethus_job_earlier0001").mkdir(exist_ok=True)               # a gateway job directory from before the session: it stays
    keys = {"r1": "1111111111111111", "r2": "2222222222222222"}
    entry = root / "Temp" / "ipc_text_cache" / "ltx25_distilled" / keys["r2"]
    entry.mkdir(parents=True, exist_ok=True)
    (entry / TEXT_FILE).write_bytes(b"\0" * text_bytes)
    (entry / "meta.json").write_text("{}", encoding="utf-8")
    prompts = {"r1": FROZEN_PROMPT, "r2": "a green kayak drifting through morning fog on a still lake (session z241_synthetic)"}
    digests = {"r1": {"stage1": "a1" * 32, "stage2": "a2" * 32}, "r2": {"stage1": "b1" * 32, "stage2": "b2" * 32}}
    jobs: list[dict] = []
    for job_id, plan in PLAN.items():
        prompt = prompts["r1" if job_id == "r1" else "r2"]
        key = keys["r1" if job_id == "r1" else "r2"]
        jid = f"{JOB_PREFIX}{job_id}cafe00000"
        dirpath = str(staging / jid)
        total = text_bytes + 9000
        freed = total if job_id == "r1" else 9000                              # the cache's link keeps the cache-on jobs' text
        result = {"execution_mode": "hybrid", "vram_dedicated_peak_mb": 13246.8,
                  "staging": {"dir": dirpath, "family": "ltx25_distilled", "prompt": prompt,
                              "text_hidden_states": {"shape": [1024, 3840, 49], "bytes": text_bytes, "sha256": "ab", "path": dirpath + "\\" + TEXT_FILE},
                              "text_cache": {"hit": job_id == "r3", "key": key}},
                  "staging_cleaned": True,
                  "staging_released": {"dir": dirpath, "files": 5, "bytes": total, "freed_bytes": freed, "removed": True}}
        if job_id == "r1":
            result["staging_janitor"] = {"removed": 1, "freed_bytes": 4096, "failed": []}
        digest_key = "r1" if job_id == "r1" else "r2"
        receipt = {"receipt": "zethus.generation-proof/v1", "job_id": jid, "outcome": "job_completed", "verdict": "PASS", "execution_mode": "hybrid",
                   "request": {"model_id": LTX_MODEL, "prompt": prompt, "negative_prompt": STUDIO_NEGATIVE, "steps": 8, "resolution": "640x384",
                               "seed": FROZEN_SEED, "format": "h264", "frames": 17},
                   "result": result,
                   "latents": {st: {"file": f"outputs/jobs/{jid}/latent_{st}.safetensors", "sha256": digests[digest_key][st], "bytes": 100, "dtype": "F32"} for st in STAGES},
                   "vram": {"cap_mb": 20876.0, "peak_dedicated_mb": 2612.4, "peak_shared_spill_mb": 0.0},
                   "core_vram": {"pid": 4242, "peak_dedicated_mb": 13246.8, "peak_shared_mb": 108.1},
                   "_path": f"receipt_{job_id}.json"}
        jobs.append({"id": job_id, "gw": plan["gw"], "kind": "ltx", "seed": FROZEN_SEED, "receipt": receipt})
    session = {"core_pid": 4242, "head": "0123456789abcdef0123456789abcdef01234567", "fix_files_dirty": False, "fix_present": True, "code_changed_during": [],
               "staging_before": ["zethus_job_earlier0001"], "staging_after": ["zethus_job_earlier0001"],
               "janitor_probe": {"orphan": PLANT_ORPHAN, "orphan_aged_hours": PLANT_AGE_HOURS, "orphan_before": True, "orphan_after_r1": False,
                                 "hand_named": PLANT_HAND_NAMED, "hand_named_before": True, "hand_named_after_r1": True,
                                 "young": PLANT_YOUNG, "young_before": True, "young_after_r1": True}}
    reference = copy.deepcopy(jobs[0]["receipt"])
    reference["request"]["negative_prompt"] = ""                          # the Z-205 baseline sent none: the bytes must still agree
    return jobs, session, reference


def self_test() -> int:
    failures = 0
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        base_root = Path(tmp)
        counter = [0]

        def case_root() -> Path:
            counter[0] += 1
            return base_root / f"case{counter[0]}"

        def run(what: str, expect_fail: str | None, mutate=None, session_mutate=None, disk=None, ref_mutate=None, reference: bool = True) -> None:
            nonlocal failures
            root = case_root()
            jobs, session, ref = _synthetic(root)
            if mutate:
                mutate({j["id"]: j for j in jobs}, jobs)
            if session_mutate:
                session_mutate(session)
            if ref_mutate:
                ref_mutate(ref)
            if disk:
                disk(root, {j["id"]: j for j in jobs})
            checks, _report = judge(jobs, session, DEFAULT_CAP_MB, [root], ref if reference else None)
            failed = [n for n, ok, _d in checks if not ok]
            good = (not failed) if expect_fail is None else any(expect_fail in n for n in failed)
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- failed checks: {failed[:4]}"))
            failures += 0 if good else 1

        def res(by, i):
            return by[i]["receipt"]["result"]

        run("a clean session passes every check", None)
        run("a clean session passes without a reference receipt too", None, reference=False)

        # the session's own record
        run("a session that never recorded the commit is caught", "the session records the commit", session_mutate=lambda s: s.pop("head"))
        run("a session that never recorded the dirty flag is caught", "the session records the commit", session_mutate=lambda s: s.pop("fix_files_dirty"))
        run("a tree without the fix is caught", "holds the Z-241 fix", session_mutate=lambda s: s.update(fix_present=False))
        run("fix files that were modified when the gateway ran are caught", "holds the Z-241 fix", session_mutate=lambda s: s.update(fix_files_dirty=True))
        run("code that changed on the tree while the session ran is caught", "no file under backend/ or native/ changed",
            session_mutate=lambda s: s.update(code_changed_during=["backend/app/engine/engine_bridge.py"]))
        run("a session that never recorded what changed while it ran is caught", "no file under backend/ or native/ changed", session_mutate=lambda s: s.pop("code_changed_during"))

        # the plan, the route, the core, the workload
        run("a missing job is caught", "every job the plan names ran", lambda by, jobs: jobs.remove(by["r3"]))
        run("a job on the wrong gateway is caught", "every job the plan names ran", lambda by, jobs: by["r2"].update(gw="cacheoff"))
        run("a job the runner itself failed is caught", "r2: completed on the hybrid route", lambda by, jobs: by["r2"]["receipt"].update(verdict="FAIL"))
        run("a job that fell back to the legacy route is caught", "r3: completed on the hybrid route",
            lambda by, jobs: (by["r3"]["receipt"].update(execution_mode="legacy"), res(by, "r3").update(execution_mode="legacy")))
        run("jobs on two core processes are caught", "every job ran on the one core process", lambda by, jobs: by["r3"]["receipt"]["core_vram"].update(pid=777))
        run("jobs on a core other than the session's are caught", "every job ran on the one core process", session_mutate=lambda s: s.update(core_pid=999))
        run("an r1 that is not the frozen seed is caught", "r1 is the frozen LTX workload", lambda by, jobs: by["r1"]["receipt"]["request"].update(seed=7))
        run("an r1 without the Studio's negative prompt is caught", "r1 is the frozen LTX workload", lambda by, jobs: by["r1"]["receipt"]["request"].update(negative_prompt=""))
        run("an r2 with r1's prompt is caught (the cache could already hold it)", "r2 differs from r1 in its prompt only",
            lambda by, jobs: by["r2"]["receipt"]["request"].update(prompt=FROZEN_PROMPT))
        run("an r2 that differs from r1 in more than its prompt is caught", "r2 differs from r1 in its prompt only", lambda by, jobs: by["r2"]["receipt"]["request"].update(steps=4))
        run("an r3 with another prompt than r2's is caught", "r3 is r2 again", lambda by, jobs: by["r3"]["receipt"]["request"].update(prompt="another"))
        run("a job that names an adapter is caught", "no job names an adapter", lambda by, jobs: by["r1"]["receipt"]["request"].update(loras=[{"id": "x", "weight": 1.0}]))

        # each job's directory was removed and is gone
        run("a result with no staging_cleaned is caught", "r1: the result says the job's staging directory was removed", lambda by, jobs: res(by, "r1").pop("staging_cleaned"))
        run("a result whose staging_cleaned is false is caught", "r2: the result says the job's staging directory was removed",
            lambda by, jobs: res(by, "r2").update(staging_cleaned=False))
        run("a result with no staging_released is caught", "r3: the result says the job's staging directory was removed", lambda by, jobs: res(by, "r3").pop("staging_released"))
        run("a release that says removed false is caught", "r2: the result says the job's staging directory was removed",
            lambda by, jobs: res(by, "r2")["staging_released"].update(removed=False))
        run("a release that names another directory is caught", "r1: the result says the job's staging directory was removed",
            lambda by, jobs: res(by, "r1")["staging_released"].update(dir="elsewhere"))
        run("a release smaller than the staged text is caught", "r3: the result says the job's staging directory was removed",
            lambda by, jobs: res(by, "r3")["staging_released"].update(bytes=100))
        run("a release with no files is caught", "r1: the result says the job's staging directory was removed", lambda by, jobs: res(by, "r1")["staging_released"].update(files=0))
        run("freed bytes above the directory's bytes are caught", "r2: the result says the job's staging directory was removed",
            lambda by, jobs: res(by, "r2")["staging_released"].update(freed_bytes=10 ** 9))
        run("a job whose directory was retained (the keep switch) is caught", "r1: the result says the job's staging directory was removed",
            lambda by, jobs: res(by, "r1").update(staging_retained={"reason": "ZETHUS_KEEP_H3_STAGING", "dir": "x"}))
        run("a directory that is not named for its job id is caught", "r2: the removed directory is the job's own", lambda by, jobs: by["r2"]["receipt"].update(job_id="zethus_job_other"))

        def keep_dir(job_id):
            def make(root, by):
                Path(res(by, job_id)["staging"]["dir"]).mkdir(parents=True)
            return make
        run("a job directory still on the disk is caught (r1)", "r1: the directory is not on the disk", disk=keep_dir("r1"))
        run("a job directory still on the disk is caught (r3)", "r3: the directory is not on the disk", disk=keep_dir("r3"))
        run("r1 that freed less than its staged text is caught", "r1 (the cache off) got all of its staged text back",
            lambda by, jobs: res(by, "r1")["staging_released"].update(freed_bytes=100))

        # the cache
        run("an r1 that hit the cache although it was off is caught", "r1 encoded", lambda by, jobs: res(by, "r1")["staging"]["text_cache"].update(hit=True))
        run("an r2 that hit the cache (not a new prompt) is caught", "r2 was a miss", lambda by, jobs: res(by, "r2")["staging"]["text_cache"].update(hit=True))
        run("an r2 with r1's key is caught", "r2 was a miss", lambda by, jobs: res(by, "r2")["staging"]["text_cache"].update(key="1111111111111111"))
        run("an r3 that missed is caught", "r3 hit r2's entry", lambda by, jobs: res(by, "r3")["staging"]["text_cache"].update(hit=False))
        run("an r3 with another key than r2's is caught", "r3 hit r2's entry", lambda by, jobs: res(by, "r3")["staging"]["text_cache"].update(key="3333333333333333"))

        def entry_of(root):
            return root / "Temp" / "ipc_text_cache" / "ltx25_distilled" / "2222222222222222"
        run("a cache entry that is gone is caught", "r2's cache entry is on the disk", disk=lambda root, by: shutil.rmtree(entry_of(root)))
        run("a cache entry without its text file is caught", "r2's cache entry is on the disk", disk=lambda root, by: (entry_of(root) / TEXT_FILE).unlink())
        run("a cache entry without its meta.json is caught", "r2's cache entry is on the disk", disk=lambda root, by: (entry_of(root) / "meta.json").unlink())
        run("a cache entry whose text file is not the staged size is caught", "r2's cache entry is on the disk",
            disk=lambda root, by: (entry_of(root) / TEXT_FILE).write_bytes(b"\0" * 100))

        def link_back(root, by):
            leftover = root / "Temp" / "ipc_staging" / "leftover_link"
            leftover.mkdir(parents=True, exist_ok=True)
            os.link(entry_of(root) / TEXT_FILE, leftover / TEXT_FILE)
        run("a cache entry still linked from a job directory is caught (the release did not run)", "r2's cache entry is on the disk", disk=link_back)

        def digest_of(by, i, stage, value):
            by[i]["receipt"]["latents"][stage]["sha256"] = value
        run("an r3 whose latents are not r2's is caught", "stage2: r3's latents are r2's bytes", lambda by, jobs: digest_of(by, "r3", "stage2", "0" * 64))
        run("an r1 whose latents are not the reference job's is caught", "stage1: r1's latents equal the reference job's", ref_mutate=lambda ref: ref["latents"]["stage1"].update(sha256="0" * 64))
        run("a reference receipt of another workload is caught, not compared", "the reference receipt is a job of the frozen workload", ref_mutate=lambda ref: ref["request"].update(seed=7))

        # the janitor
        run("a janitor probe that was never planted is caught", "the janitor's probe was planted", session_mutate=lambda s: s.pop("janitor_probe"))
        run("an orphan that was not old is caught", "the janitor's probe was planted", session_mutate=lambda s: s["janitor_probe"].update(orphan_aged_hours=1))
        run("an orphan that survived the first job is caught", "the old zethus_job_ directory is gone", session_mutate=lambda s: s["janitor_probe"].update(orphan_after_r1=True))
        run("a hand-named directory the janitor removed is caught", "the hand-named directory and the young zethus_job_ directory", session_mutate=lambda s: s["janitor_probe"].update(hand_named_after_r1=False))
        run("a young job directory the janitor removed is caught", "the hand-named directory and the young zethus_job_ directory", session_mutate=lambda s: s["janitor_probe"].update(young_after_r1=False))
        run("an r1 result that does not name the janitor is caught", "r1's result names the janitor", lambda by, jobs: res(by, "r1").pop("staging_janitor"))
        run("a janitor that removed nothing is caught", "r1's result names the janitor", lambda by, jobs: res(by, "r1")["staging_janitor"].update(removed=0))
        run("a janitor that failed on something is caught", "r1's result names the janitor", lambda by, jobs: res(by, "r1")["staging_janitor"].update(failed=["zethus_job_x"]))

        # nothing new left in the staging root
        run("a job directory the script's own listing still shows is caught", "by the script's own listing nothing new is left",
            session_mutate=lambda s: s["staging_after"].append("zethus_job_r1cafe00000"))
        run("a new directory in the script's listing is caught", "by the script's own listing nothing new is left", session_mutate=lambda s: s["staging_after"].append("zethus_job_stranger"))
        run("a session with no listings is caught", "by the script's own listing nothing new is left", session_mutate=lambda s: s.pop("staging_after"))

        def stranger(root, by):
            (root / "Temp" / "ipc_staging" / "zethus_job_stranger").mkdir()
        run("a new job directory on the disk, which the script's listing missed, is caught", "by this check's own listing", disk=stranger)
        run("a hand-named directory in the staging root is not a leftover", None, disk=lambda root, by: (root / "Temp" / "ipc_staging" / "z241-hand-named").mkdir())

        # the memory bar
        run("a judged spill above zero is caught", "r2: the core's peak dedicated memory", lambda by, jobs: by["r2"]["receipt"]["vram"].update(peak_shared_spill_mb=12.5))
        run("a core peak above the cap is caught", "r3: the core's peak dedicated memory", lambda by, jobs: by["r3"]["receipt"]["core_vram"].update(peak_dedicated_mb=22000.0))

        # the readings, at the sizes of a real job (the receipts say them; no file of that size is made)
        jobs0, session0, _ref0 = _synthetic(case_root())
        for j in jobs0:
            r = j["receipt"]["result"]
            r["staging"]["text_hidden_states"]["bytes"] = 770707624
            r["staging_released"].update(bytes=770707624 + 9000, freed_bytes=(770707624 + 9000) if j["id"] == "r1" else 9000)
        rd = readings({j["id"]: facts(j["receipt"]) for j in jobs0}, session0)

        def verdict(what: str, good: bool, detail: str = "") -> None:
            nonlocal failures
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- {detail}"))
            failures += 0 if good else 1
        verdict("the readings put r1's freed bytes at the whole directory and the cache-on jobs' at their small files",
                rd["per_job"]["r1"]["freed_mib"] > 700 and rd["per_job"]["r2"]["freed_mib"] < 0.1 and rd["per_job"]["r3"]["kept_by_a_link_mib"] > 700, f"{rd['per_job']}")
        verdict("the readings add up what the three releases returned", abs(rd["returned_to_the_volume_mib"] - sum(v["freed_mib"] for v in rd["per_job"].values())) < 0.2, f"{rd}")

        # the command, end to end, over a session folder
        def write_session(folder: Path, root: Path, jobs: list[dict], session: dict) -> Path:
            folder.mkdir(parents=True, exist_ok=True)
            legs = []
            for j in jobs:
                receipt = {k: v for k, v in copy.deepcopy(j["receipt"]).items() if k != "_path"}
                rpath = root / "outputs" / "receipts" / f"{folder.name}_{j['id']}_pass.json"
                rpath.parent.mkdir(parents=True, exist_ok=True)
                rpath.write_text(json.dumps(receipt), encoding="utf-8")
                legs.append({"id": j["id"], "gw": j["gw"], "kind": "ltx", "seed": j["seed"], "tag": f"t_{j['id']}", "receipt": str(rpath),
                             "runlog": str(folder / f"run_{j['id']}.log"), "exit": 0})
            (folder / "legs.json").write_text(json.dumps({"tag": "t", **session, "legs": legs}), encoding="utf-8-sig")
            return folder

        def run_command(what: str, expect_exit: int, folder: Path, root: Path, expect_text: str = "", extra: list[str] | None = None) -> None:
            nonlocal failures
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(folder / "legs.json"), "--no-receipt", "--root", str(root)]
                                  + (extra or []), capture_output=True, text=True, timeout=120)
            good = proc.returncode == expect_exit and expect_text in proc.stdout
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- exit {proc.returncode}: {(proc.stdout + proc.stderr)[-500:]}"))
            failures += 0 if good else 1

        root_ok = case_root()
        jobs_ok, session_ok, ref_ok = _synthetic(root_ok)
        ok_dir = write_session(root_ok / "session_ok", root_ok, jobs_ok, session_ok)
        run_command("the command reads a session folder (legs.json, receipts), prints the table and the readings, and passes it", 0, ok_dir, root_ok, "[READ] the leak, closed")
        run_command("the command passes the clean session", 0, ok_dir, root_ok, "[VERDICT: PASS]")
        root_bad = case_root()
        jobs_bad, session_bad, _r = _synthetic(root_bad)
        jobs_bad[0]["receipt"]["result"]["staging_cleaned"] = False
        run_command("the command fails a session whose result says the directory was not removed", 1, write_session(root_bad / "session_bad", root_bad, jobs_bad, session_bad),
                    root_bad, "[VERDICT: FAIL]")
        root_miss = case_root()
        jobs_miss, session_miss, _r = _synthetic(root_miss)
        folder = write_session(root_miss / "session_missing", root_miss, jobs_miss, session_miss)
        doc = json.loads((folder / "legs.json").read_text(encoding="utf-8-sig"))
        doc["legs"][1]["receipt"] = ""                          # the runner never printed its receipt line
        (folder / "legs.json").write_text(json.dumps(doc), encoding="utf-8")
        run_command("the command fails, naming the job, when a runner left no receipt", 1, folder, root_miss, "no receipt")
        ref_file = root_ok / "reference_receipt.json"
        ref_doc = {k: v for k, v in copy.deepcopy(ref_ok).items() if k != "_path"}
        ref_file.write_text(json.dumps(ref_doc), encoding="utf-8")
        run_command("the command compares r1's latents with a reference receipt's and passes when they are the same bytes", 0, ok_dir, root_ok, "equal the reference job's",
                    ["--reference", str(ref_file)])
        ref_doc["latents"]["stage2"]["sha256"] = "f" * 64
        ref_file.write_text(json.dumps(ref_doc), encoding="utf-8")
        run_command("the command fails a session whose latents are not the reference's", 1, ok_dir, root_ok, "[VERDICT: FAIL]", ["--reference", str(ref_file)])
        landed = base_root / "where_the_receipt_goes"
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(ok_dir / "legs.json"), "--root", str(root_ok), "--receipts-dir", str(landed)],
                              capture_output=True, text=True, timeout=120)
        written = sorted(landed.glob("*_z241_release_check_pass.json")) if landed.is_dir() else []
        good = proc.returncode == 0 and len(written) == 1 and json.loads(written[0].read_text(encoding="utf-8")).get("verdict") == "PASS"
        if good:
            doc = json.loads(written[0].read_text(encoding="utf-8"))
            good = doc.get("schema") == "zethus.release-check/1" and len(doc["jobs"]) == 3 and doc["readings"]["returned_to_the_volume_mib"] >= 0
        print(f"  [{'PASS' if good else 'FAIL'}] the check's own receipt lands in --receipts-dir, named for its verdict, with the table and the readings"
              + ("" if good else f"  -- {proc.stdout[-300:]}"))
        failures += 0 if good else 1

        # the session's own cache entry, given back after a PASS and nothing else: the function over every way it could take what is not its own, then the command
        def cleanup_case(what: str, mutate=None, removed: bool = True, reason: str = "") -> None:
            nonlocal failures
            root = case_root()
            jobs, _s, _r = _synthetic(root)
            by = {j["id"]: j for j in jobs}
            entry = root / "Temp" / "ipc_text_cache" / "ltx25_distilled" / "2222222222222222"
            sibling = root / "Temp" / "ipc_text_cache" / "ltx25_distilled" / "9999999999999999"      # another session's entry, beside it
            sibling.mkdir(parents=True)
            (sibling / TEXT_FILE).write_bytes(b"\0" * 64)
            victim = root / "Temp" / "victim"                                                         # where a path smuggled into a receipt would lead
            victim.mkdir(parents=True)
            (victim / "keep.txt").write_text("x", encoding="utf-8")
            if mutate:
                mutate(by, jobs)
            got = remove_session_cache_entry(jobs, [root])
            good = (got["removed"] is removed and reason in got["reason"] and (not entry.exists()) == removed and sibling.is_dir() and victim.is_dir()
                    and (not removed or got["freed_bytes"] >= 4096))
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- {got}, entry there {entry.exists()}"))
            failures += 0 if good else 1

        def cache_of(by, i):
            return by[i]["receipt"]["result"]["staging"]["text_cache"]

        cleanup_case("the session's own cache entry is removed, and nothing beside it, nothing a path could reach", removed=True)
        cleanup_case("an r2 that hit the cache did not write the entry: nothing is removed", lambda by, jobs: cache_of(by, "r2").update(hit=True), False, "not a miss")
        cleanup_case("an r2 that never said whether it hit removes nothing", lambda by, jobs: cache_of(by, "r2").pop("hit"), False, "not a miss")
        cleanup_case("an r2 whose key is r1's (the frozen prompt's entry, which other sessions hit) removes nothing",
                     lambda by, jobs: cache_of(by, "r2").update(key=cache_of(by, "r1")["key"]), False, "r1")
        cleanup_case("a key that is a path (a backslash climb) is refused, and the directory it leads to stays",
                     lambda by, jobs: cache_of(by, "r2").update(key="..\\..\\victim"), False, "not a plain cache name")
        cleanup_case("a key that is a path (a slash climb) is refused", lambda by, jobs: cache_of(by, "r2").update(key="../../victim"), False, "not a plain cache name")
        cleanup_case("a key that is not sixteen hex digits is refused", lambda by, jobs: cache_of(by, "r2").update(key="2222"), False, "not a plain cache name")
        cleanup_case("a family that is a path is refused", lambda by, jobs: by["r2"]["receipt"]["result"]["staging"].update(family="..\\.."), False, "not a plain cache name")
        cleanup_case("a session with no r2 removes nothing", lambda by, jobs: jobs.remove(by["r2"]), False, "no r2")
        cleanup_case("an r2 key with no entry on the disk removes nothing and says so", lambda by, jobs: cache_of(by, "r2").update(key="3333333333333333"), False, "no cache entry")

        # a cache family directory that is a link leading somewhere else is not followed: what lies behind it is not this check's to remove
        root_link = case_root()
        jobs_l, _s, _r = _synthetic(root_link)
        family_dir = root_link / "Temp" / "ipc_text_cache" / "ltx25_distilled"
        behind = root_link / "Temp" / "elsewhere" / "real_family"
        (behind / "2222222222222222").mkdir(parents=True)
        (behind / "2222222222222222" / TEXT_FILE).write_bytes(b"\0" * 64)
        shutil.rmtree(family_dir)                                       # the synthetic family directory goes, and a link to another place takes its name
        try:
            if os.name == "nt":
                linked = subprocess.run(["cmd", "/c", "mklink", "/J", str(family_dir), str(behind)], capture_output=True, text=True, timeout=30).returncode == 0
            else:
                os.symlink(behind, family_dir, target_is_directory=True)
                linked = True
        except OSError:
            linked = False
        if not linked:
            print("  [SKIP] a cache family directory that is a link to somewhere else is not followed (no link could be made here)")
        else:
            try:
                got = remove_session_cache_entry(jobs_l, [root_link])
                good = got["removed"] is False and (behind / "2222222222222222" / TEXT_FILE).is_file()
                print(f"  [{'PASS' if good else 'FAIL'}] a cache family directory that is a link to somewhere else is not followed: the entry behind it stays"
                      + ("" if good else f"  -- {got}"))
                failures += 0 if good else 1
            finally:
                try:
                    os.rmdir(family_dir)                                # the link only, never what it leads to
                except OSError:
                    pass

        root_clean = case_root()
        jobs_c, session_c, _r = _synthetic(root_clean)
        folder_c = write_session(root_clean / "session_clean", root_clean, jobs_c, session_c)
        entry_c = root_clean / "Temp" / "ipc_text_cache" / "ltx25_distilled" / "2222222222222222"
        landed_c = base_root / "where_the_clean_receipt_goes"
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(folder_c / "legs.json"), "--root", str(root_clean),
                               "--receipts-dir", str(landed_c), "--remove-cache-entry"], capture_output=True, text=True, timeout=120)
        written = sorted(landed_c.glob("*_z241_release_check_pass.json")) if landed_c.is_dir() else []
        recorded = (json.loads(written[0].read_text(encoding="utf-8")).get("cache_cleanup") or {}) if written else {}
        good = (proc.returncode == 0 and "[CLEAN] r2's own cache entry removed" in proc.stdout and not entry_c.exists() and recorded.get("removed") is True
                and (recorded.get("freed_bytes") or 0) >= 4096)
        print(f"  [{'PASS' if good else 'FAIL'}] the command with --remove-cache-entry judges first, then removes r2's entry after the PASS, and the receipt records it"
              + ("" if good else f"  -- exit {proc.returncode}, entry there {entry_c.exists()}, recorded {recorded}: {proc.stdout[-300:]}"))
        failures += 0 if good else 1
        root_keep = case_root()
        jobs_k, session_k, _r = _synthetic(root_keep)
        jobs_k[0]["receipt"]["result"]["staging_cleaned"] = False
        folder_k = write_session(root_keep / "session_keep", root_keep, jobs_k, session_k)
        entry_k = root_keep / "Temp" / "ipc_text_cache" / "ltx25_distilled" / "2222222222222222"
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(folder_k / "legs.json"), "--root", str(root_keep), "--no-receipt",
                               "--remove-cache-entry"], capture_output=True, text=True, timeout=120)
        good = proc.returncode == 1 and "[CLEAN] r2's cache entry kept: the verdict is FAIL" in proc.stdout and entry_k.is_dir()
        print(f"  [{'PASS' if good else 'FAIL'}] the command keeps the entry when the verdict is FAIL (the evidence stays for whoever reads the failure)"
              + ("" if good else f"  -- exit {proc.returncode}, entry there {entry_k.is_dir()}: {proc.stdout[-300:]}"))
        failures += 0 if good else 1
        root_plain = case_root()
        jobs_p, session_p, _r = _synthetic(root_plain)
        folder_p = write_session(root_plain / "session_plain", root_plain, jobs_p, session_p)
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(folder_p / "legs.json"), "--root", str(root_plain), "--no-receipt"],
                              capture_output=True, text=True, timeout=120)
        good = proc.returncode == 0 and "[CLEAN]" not in proc.stdout and (root_plain / "Temp" / "ipc_text_cache" / "ltx25_distilled" / "2222222222222222").is_dir()
        print(f"  [{'PASS' if good else 'FAIL'}] without the flag the command removes nothing" + ("" if good else f"  -- exit {proc.returncode}: {proc.stdout[-300:]}"))
        failures += 0 if good else 1

        # the session script's own plan, from its -DryRun (no lease, no process, no file): the command lines, held to the plan this checker judges
        shell = shutil.which("pwsh") or shutil.which("powershell")

        def dry_run(extra: list[str], env: dict | None = None) -> tuple[int, str]:
            proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "release_session.ps1"),
                                   "-Tag", "dryrun_selftest", "-RunRoot", str(ROOT), "-DryRun"] + extra, capture_output=True, text=True, timeout=180, cwd=str(ROOT),
                                  env={**os.environ, **(env or {})})
            return proc.returncode, proc.stdout

        if shell is None:
            print("  [SKIP] the session script's -DryRun plan (no PowerShell on this machine)")
        else:
            code, out = dry_run([])
            current, header, seen, plant = None, {}, {}, {}
            for line in out.splitlines():
                m = re.match(r"^gateway [AB] \((\w+)\): (.*)$", line)
                if m:
                    current, header[m.group(1)] = m.group(1), m.group(2)
                    continue
                m = re.match(r"^job (\w+) \[seed (\d+)\]: python (.*)$", line)
                if m:
                    seen[m.group(1)] = {"gw": current, "seed": int(m.group(2)), "args": m.group(3)}
                    continue
                m = re.match(r"^plant: (\S+) aged (\d+) h$", line)
                if m:
                    plant[m.group(1)] = int(m.group(2))
            verdict("-DryRun exits 0 and names the three jobs of the plan, each under the gateway the plan names",
                    code == 0 and set(seen) == set(PLAN) and all(seen[i]["gw"] == PLAN[i]["gw"] for i in seen), f"exit {code}, ran {sorted(seen)}, output {out[-300:]!r}")
            verdict("-DryRun runs gateway A with the text cache off and gateway B on the product default, neither keeping a job's staging nor setting the bank budget",
                    header.get("cacheoff", "").startswith("ZETHUS_TEXT_CACHE=off") and "ZETHUS_TEXT_CACHE unset" in header.get("cacheon", "")
                    and all("ZETHUS_NATIVE_RESIDENT_BUDGET_MB unset" in h and "ZETHUS_KEEP_H3_STAGING unset" in h for h in header.values()) and len(header) == 2, f"{header}")
            verdict("-DryRun's every job is the frozen LTX workload at 640x384, 17 frames, 8 steps and seed 424242, with the Studio's negative prompt and the hybrid expectation",
                    bool(seen) and all(f"--model {LTX_MODEL} " in v["args"] and "--resolution 640x384 --frames 17 " in v["args"] and "--steps 8 " in v["args"]
                                       and f"--seed {FROZEN_SEED} " in v["args"] and f"--negative {STUDIO_NEGATIVE} --" in v["args"] and "--expect-engine hybrid" in v["args"]
                                       for v in seen.values()))
            prompts = {i: (re.search(r"--prompt (.*?) --negative ", v["args"]) or [None, None])[1] for i, v in seen.items()}
            verdict("-DryRun gives r1 the frozen prompt, and r2 and r3 one prompt that is not r1's",
                    prompts.get("r1") == FROZEN_PROMPT and prompts.get("r2") and prompts.get("r2") == prompts.get("r3") and prompts.get("r2") != FROZEN_PROMPT, f"{prompts}")
            verdict("-DryRun plants the three directories the check expects, two of them old",
                    plant == {PLANT_ORPHAN: PLANT_AGE_HOURS, PLANT_HAND_NAMED: PLANT_AGE_HOURS, PLANT_YOUNG: 0}, f"{plant}")
            code2, out2 = dry_run([], {"ZETHUS_NATIVE_RESIDENT_BUDGET_MB": "4000", "ZETHUS_TEXT_CACHE": "off", "ZETHUS_KEEP_H3_STAGING": "1"})
            verdict("-DryRun clears a stale export of any of the three switches: gateway B still starts with the cache on, and no gateway keeps a job's staging",
                    code2 == 0 and "ZETHUS_NATIVE_RESIDENT_BUDGET_MB=4000" not in out2 and "ZETHUS_KEEP_H3_STAGING=1" not in out2
                    and re.search(r"gateway B \(cacheon\): ZETHUS_TEXT_CACHE unset", out2) is not None, f"exit {code2}, {out2[:600]!r}")
            verdict("-DryRun writes no file (no session folder appears)", not (ROOT / "Temp" / "gateway_session" / "dryrun_selftest").exists())
            code3, out3 = dry_run(["-KeepCacheEntry"])
            verdict("-DryRun says r2's cache entry is removed once the check passes, and -KeepCacheEntry keeps it",
                    code == 0 and code3 == 0 and re.search(r"^cache entry: r2's is removed once the check passes", out, re.M) is not None
                    and re.search(r"^cache entry: r2's is kept \(-KeepCacheEntry\)", out3, re.M) is not None, f"{out[-200:]!r} | {out3[-200:]!r}")

        # the session's own script: it parses, and the parse check itself is not a rubber stamp
        slip = base_root / "slip.ps1"
        slip.write_text("param([string]$Tag)\nif ($Tag -eq 'x' {\n  Write-Host 'unclosed'\n}\n", encoding="utf-8")
        found = ps_parse_errors(slip)
        if found is None:
            print("  [SKIP] the session's PowerShell script parses (no PowerShell on this machine)")
        else:
            verdict("a script with a syntax slip is caught by the parse check", bool(found))
            errors = ps_parse_errors(HERE / "release_session.ps1")
            verdict("release_session.ps1 parses under PowerShell's own parser", errors == [], f"{(errors or [])[:3]}")
        # a switch the body reads but the param block never declares lands in $args and is ignored without a word (-AllowStaleCore, Z-218, Z-237);
        # one that is declared and never read does nothing: both are caught from the text, with no PowerShell and no machine state
        text = (HERE / "release_session.ps1").read_text(encoding="utf-8")
        block = re.search(r"(?s)\nparam\((.*?)\n\)\r?\n", text)
        declared = set(re.findall(r"\[switch\]\s*\$(\w+)", block.group(1))) if block else set()
        body = text[block.end():] if block else ""
        used = set(re.findall(r"\$((?:Skip|Allow|Ignore|Dry|Preflight|Force|Keep|No)[A-Z]\w*)", body))
        verdict("every switch the script's body reads is declared in its param block, and every declared switch is read",
                bool(block) and bool(declared) and used == declared and all(re.search(rf"\${n}\b", body) for n in declared), f"declared {sorted(declared)}, read {sorted(used)}")
    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------------- the command
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", type=Path, help="legs.json written by release_session.ps1: the core's pid, the commit, the fix flags, the janitor probe, the staging listings "
                                              "and, for every job, its id, gateway, receipt and run log")
    ap.add_argument("--cap-mb", type=float, default=DEFAULT_CAP_MB, help="the dedicated-memory cap (default %(default)s)")
    ap.add_argument("--reference", type=Path, help="a receipt of an earlier job of the frozen LTX workload (Z-205 baseline, Z-094 pass): r1's latent digests must equal its")
    ap.add_argument("--root", type=Path, action="append", default=[], help="a directory a receipt's relative path resolves under (the cache is looked for in <root>/Temp/ipc_text_cache)")
    ap.add_argument("--receipts-dir", type=Path, help="where the check's own receipt goes (default: outputs/receipts of the tree this file is in)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_z241_release_check_<verdict>.json")
    ap.add_argument("--remove-cache-entry", action="store_true", help="after a PASS, remove r2's own text-cache entry (the one thing the session left on the volume)")
    ap.add_argument("--self-test", action="store_true", help="synthetic receipts and directories: the clean set passes, each fault is caught")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.legs:
        ap.error("--legs is needed (or --self-test)")
    doc = load_json(args.legs)
    if not isinstance(doc, dict) or not isinstance(doc.get("legs"), list):
        print("[FAIL] legs.json is not a session record (an object with a legs list)")
        return 1
    jobs = []
    for leg in doc["legs"]:
        receipt_path = Path(str(leg.get("receipt") or ""))
        if not receipt_path.is_file():
            print(f"[FAIL] {leg.get('id')}: no receipt ({leg.get('receipt')!r}); the runner exited {leg.get('exit')}")
            return 1
        receipt = load_json(receipt_path)
        receipt["_path"] = str(receipt_path)
        jobs.append({"id": leg["id"], "gw": leg["gw"], "receipt": receipt})
    session = {k: doc.get(k) for k in ("core_pid", "head", "fix_files_dirty", "fix_present", "code_changed_during", "staging_before", "staging_after", "janitor_probe")}
    roots = list(args.root) + [ROOT] + [Path(j["receipt"]["_path"]).resolve().parents[2] for j in jobs]
    reference = load_json(args.reference) if args.reference else None
    checks, report = judge(jobs, session, args.cap_mb, roots, reference)
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print()
    for line in table(report):
        print(line)
    print()
    for line in reading_lines(report["readings"]):
        print(line)
    ok = all(ok for _n, ok, _d in checks)
    cleanup = None
    if args.remove_cache_entry:
        if ok:
            cleanup = remove_session_cache_entry(jobs, roots)
        else:
            cleanup = {"removed": False, "path": None, "freed_bytes": 0, "reason": "the verdict is FAIL: the entry stays for whoever reads the failure"}
        if cleanup["removed"]:
            print(f"  [CLEAN] r2's own cache entry removed: {cleanup['path']} ({cleanup['freed_bytes'] / 1048576.0:.1f} MiB given back to the volume)")
        else:
            print(f"  [CLEAN] r2's cache entry kept: {cleanup['reason']}")
    report.update({"schema": "zethus.release-check/1", "created": datetime.now().isoformat(timespec="seconds"), "cap_mb": args.cap_mb,
                   "session": {**session, "tag": doc.get("tag")}, "reference": str(args.reference) if args.reference else None,
                   "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks], "verdict": "PASS" if ok else "FAIL", "cache_cleanup": cleanup})
    if not args.no_receipt:
        out = args.receipts_dir or ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_z241_release_check_{report['verdict'].lower()}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {report['verdict']}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
