"""QA probe for tools/ops/attribute_e2e.py (Z-195): the attribution is arithmetic people will quote, so it is held to its own identities.

CPU-only, no GPU, no gateway. Checks, in order:
  A  every decomposition identity holds on 300 seeded synthetic receipts (dispatch + worker wall + post = end-to-end;
     pre-stage + core + other = worker wall; outside-the-core = end-to-end - core)
  B  a stamp the receipt does not carry is None and never raises (missing worker_wall_s, missing breakdown, no result,
     strings / booleans in numeric fields)
  C  compare(): the components sum to the end-to-end change; the baseline-without-breakdown branch states its assumption
     and only that branch does; shares add to 100 %
  D  the CPU-load rule (msg-031): no measured `conditions.cpu_load` stamp (cpu_load.recorded, Z-200) = not quotable for step
     times, and a hollow stamp (schema alone, an error, a missing window) is not a stamp; --require-cpu-load exits 1 / 0
  E  the CLI refuses unreadable input (exit 2): missing file, invalid JSON, a --baseline that is not among the receipts
  F  the Z-112 receipts on disk (skipped, and said so, when outputs/receipts is absent): the numbers behind the Z-195
     attribution, to the digit

Exit: 0 pass; 1 fail. Receipt: outputs/receipts/<stamp>_attribute_e2e_probe.json
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

import attribute_e2e as A  # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
RESULTS: list[dict] = []
NOTES: list[dict] = []
TOOL = HERE / "attribute_e2e.py"


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def note(name: str, detail: str) -> None:
    NOTES.append({"note": name, "detail": detail})
    print(f"[NOTE] {name} - {detail}", flush=True)


def holds(fn) -> tuple[bool, str]:
    try:
        return bool(fn()), ""
    except Exception as exc:                                   # noqa: BLE001 - a raise is a failed check, not an aborted probe
        return False, f"{type(exc).__name__}: {exc}"


def tree_state() -> dict:
    snapshot = ROOT / ".rev"
    if snapshot.exists():
        return {"rev": snapshot.read_text(encoding="utf-8").strip(), "kind": "clean git-archive snapshot", "dirty": []}
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "tools/ops"], cwd=ROOT, capture_output=True,
                               text=True, timeout=30).stdout.splitlines()
        return {"rev": rev, "kind": "shared working tree", "dirty": [line.strip() for line in dirty]}
    except Exception as exc:                                   # noqa: BLE001
        return {"rev": "unknown", "kind": f"git unavailable ({type(exc).__name__})", "dirty": []}


def receipt_of(*, e2e=None, dispatch=None, wall=None, core_ms=None, prestage_ms=None, cache=None, cpu=None,
               steps=None, peak=None, job="job") -> dict:
    timing: dict = {}
    if e2e is not None:
        timing["end_to_end_s"] = e2e
    if dispatch is not None:
        timing["dispatch_to_started_s"] = dispatch
    if wall is not None:
        timing["worker_wall_s"] = wall
    if steps is not None:
        timing["step_times_s"] = steps
    result: dict = {}
    if core_ms is not None:
        result["timing"] = {"total_ms": core_ms}
    if prestage_ms is not None:
        result["prestage_breakdown"] = {"total_ms": prestage_ms}
    if cache is not None:
        result["staging"] = {"text_cache": cache}
    out: dict = {"receipt": "zethus.generation-proof/v1", "job_id": job, "timing": timing, "result": result,
                 "vram": {"peak_dedicated_mb": peak}}
    if cpu is not None:
        out["conditions"] = {"cpu_load": cpu}
    return out


def synthetic(rng: random.Random, *, breakdown=True) -> tuple[dict, dict]:
    dispatch = rng.uniform(0.5, 8.0)
    core = rng.uniform(5.0, 200.0)
    prestage = rng.uniform(0.01, 90.0)
    other = rng.uniform(0.2, 6.0)
    post = rng.uniform(0.0, 3.0)
    wall = prestage + core + other
    e2e = dispatch + wall + post
    receipt = receipt_of(e2e=e2e, dispatch=dispatch, wall=wall, core_ms=core * 1000.0,
                         prestage_ms=prestage * 1000.0 if breakdown else None)
    return receipt, {"dispatch": dispatch, "core": core, "prestage": prestage, "other": other, "post": post,
                     "wall": wall, "e2e": e2e}


def close(a, b, tol=1e-6) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def main() -> int:
    started = time.time()
    tree = tree_state()
    print(f"judging: {tree['kind']} @ {tree['rev']}" + (f" ({len(tree['dirty'])} dirty path(s) under tools/ops)" if tree["dirty"] else ""))
    rng = random.Random(195)

    # ---- A. identities
    bad = []
    for i in range(300):
        receipt, truth = synthetic(rng)

        def one(receipt=receipt, truth=truth) -> bool:
            d = A.decompose(receipt)
            return (close(d["dispatch_s"] + d["worker_wall_s"] + d["post_s"], d["end_to_end_s"], 1e-9)
                    and close(d["prestage_s"] + d["core_s"] + d["worker_other_s"], d["worker_wall_s"], 1e-9)
                    and close(d["outside_core_s"], d["end_to_end_s"] - d["core_s"], 1e-9)
                    and close(d["post_s"], truth["post"], 1e-9) and close(d["worker_other_s"], truth["other"], 1e-9)
                    and close(d["prestage_plus_other_s"], truth["prestage"] + truth["other"], 1e-9))
        if not holds(one)[0]:                                  # a None in the sum is a violation, not a crash
            bad.append(i)
    check("A1 on 300 seeded receipts: dispatch + worker wall + post = end-to-end, pre-stage + core + other = worker wall, "
          "outside-the-core = end-to-end - core, and each part equals the one that built the receipt",
          not bad, f"{len(bad)} violations" + (f" (first at {bad[0]})" if bad else ""))

    receipt, truth = synthetic(rng)
    d = A.decompose(receipt)
    ok, why = holds(lambda: close(A.decompose(receipt_of(e2e=30, dispatch=3, wall=26, core_ms=24158.019, prestage_ms=87.2))["core_s"], 24.158019)
                    and close(A.decompose(receipt_of(e2e=30, dispatch=3, wall=26, core_ms=24158.019, prestage_ms=87.2))["prestage_s"], 0.0872))
    check("A2 the milliseconds -> seconds conversion is by 1000 (a core of 24158.019 ms is 24.158019 s; a pre-stage of 87.2 ms is 0.0872 s)", ok, why)

    # ---- B. what the receipt does not carry
    shapes = {
        "no worker_wall_s": receipt_of(e2e=68.25, dispatch=3.11, core_ms=31003.376),
        "no breakdown": receipt_of(e2e=53.54, dispatch=3.07, wall=49.271, core_ms=29961.312),
        "empty receipt": {},
        "no result, timing only": {"timing": {"end_to_end_s": 10.0}},
        "strings and booleans in numeric fields": receipt_of(e2e="12.5", dispatch=True, wall="x", core_ms=False),
        "null timing": {"timing": None, "result": None},
    }
    outcomes = {}
    for label, shaped in shapes.items():
        ok, why = holds(lambda s=shaped: A.decompose(s) is not None)
        outcomes[label] = (ok, why)
    check("B1 decompose() never raises on a receipt that lacks stamps", all(ok for ok, _ in outcomes.values()),
          "; ".join(f"{k}: {why}" for k, (ok, why) in outcomes.items() if not ok) or f"{len(shapes)} shapes")
    d1 = A.decompose(shapes["no worker_wall_s"])
    d2 = A.decompose(shapes["no breakdown"])
    d3 = A.decompose(shapes["strings and booleans in numeric fields"])
    check("B2 a missing stamp is None, not a guess: no worker_wall_s -> worker wall, post, pre-stage and other are None; "
          "no breakdown -> pre-stage and other are None but (pre-stage + other) = worker wall - core",
          d1["worker_wall_s"] is None and d1["post_s"] is None and d1["prestage_plus_other_s"] is None
          and d2["prestage_s"] is None and d2["worker_other_s"] is None and close(d2["prestage_plus_other_s"], 49.271 - 29.961312)
          and close(d2["post_s"], 53.54 - 3.07 - 49.271))
    check("B3 a string or a boolean in a numeric field is treated as absent (no int(True) = 1.0 second of dispatch)",
          d3["end_to_end_s"] is None and d3["dispatch_s"] is None and d3["worker_wall_s"] is None and d3["core_s"] is None,
          json.dumps({k: d3[k] for k in ("end_to_end_s", "dispatch_s", "worker_wall_s", "core_s")}))

    # ---- C. compare()
    sums_ok, shares_ok, flagged = [], [], []
    for i in range(120):
        base, bt = synthetic(rng)
        other, ot = synthetic(rng)

        def one(base=base, other=other):
            delta = A.compare(A.decompose(base), A.decompose(other))
            comps = delta["components"]
            total = other["timing"]["end_to_end_s"] - base["timing"]["end_to_end_s"]
            parts = sum(comps[k] for k in ("dispatch_s", "prestage_s", "core_s", "worker_other_s", "post_s"))
            return (close(parts, total, 1e-9) and close(delta["end_to_end_s"], total, 1e-9),
                    close(sum(delta["shares_pct"][k] for k in ("dispatch_s", "prestage_s", "core_s", "worker_other_s", "post_s")), 100.0, 1e-6),
                    delta["assumption"] is not None)
        try:
            a, b, c = one()
        except Exception:                                      # noqa: BLE001 - missing keys / None arithmetic = violations
            a, b, c = False, False, False
        sums_ok.append(a)
        shares_ok.append(b)
        flagged.append(c)
    check("C1 both receipts carry the breakdown: dispatch + pre-stage + core + other + post deltas sum to the end-to-end change, "
          "shares sum to 100 %, and no assumption is printed",
          all(sums_ok) and all(shares_ok) and not any(flagged),
          f"{sum(1 for x in sums_ok if not x)} sum violations, {sum(1 for x in shares_ok if not x)} share violations, {sum(flagged)} spurious assumptions")

    sums_ok, flagged, split_ok = [], [], []
    for i in range(120):
        base, _ = synthetic(rng, breakdown=False)
        other, ot = synthetic(rng)

        def one(base=base, other=other, ot=ot):
            delta = A.compare(A.decompose(base), A.decompose(other))
            comps = delta["components"]
            total = other["timing"]["end_to_end_s"] - base["timing"]["end_to_end_s"]
            parts = sum(comps[k] for k in ("dispatch_s", "prestage_plus_other_s", "core_s", "post_s"))
            bd = A.decompose(base)
            assumed_base_prestage = bd["prestage_plus_other_s"] - ot["other"]
            return (close(parts, total, 1e-9),
                    bool(delta["assumption"]) and "ASSUMED" in delta["assumption"],
                    close(comps["prestage_s"], ot["prestage"] - assumed_base_prestage, 1e-9) and comps["worker_other_s"] == 0.0)
        try:
            a, b, c = one()
        except Exception:                                      # noqa: BLE001
            a, b, c = False, False, False
        sums_ok.append(a)
        flagged.append(b)
        split_ok.append(c)
    check("C2 baseline without a breakdown: the (pre-stage + other) delta carries the whole change, the split is shown only under a "
          "stated assumption (worker other equal on both sides), and that split is the arithmetic the sentence says",
          all(sums_ok) and all(flagged) and all(split_ok),
          f"{sum(1 for x in sums_ok if not x)} sum, {sum(1 for x in flagged if not x)} unflagged, {sum(1 for x in split_ok if not x)} split violations")

    old_a, old_b = synthetic(rng, breakdown=False)[0], synthetic(rng, breakdown=False)[0]
    delta = A.compare(A.decompose(old_a), A.decompose(old_b))
    check("C3 two receipts that both predate the breakdown: no pre-stage / other keys and no assumption (nothing to split with)",
          "prestage_s" not in delta["components"] and "worker_other_s" not in delta["components"] and delta["assumption"] is None
          and "prestage_plus_other_s" in delta["components"])
    ok, why = holds(lambda: A.compare(A.decompose({}), A.decompose(old_a))["components"] == {})
    check("C4 a receipt without an end-to-end compares to nothing, without raising", ok, why)

    # ---- D. the CPU-load rule
    good_stamp = {"schema": "zethus.cpu_load/1", "windows": {"before_dispatch": {"n": 3, "mean_pct": 4.0},
                                                             "during_job": {"n": 30, "mean_pct": 21.5}}}
    bare = A.decompose(receipt_of(e2e=10, dispatch=1, wall=8, core_ms=7000))
    stamped = A.decompose(receipt_of(e2e=10, dispatch=1, wall=8, core_ms=7000, cpu=good_stamp))
    check("D1 `conditions.cpu_load` decides quotability for step times: absent = not quotable, a measured stamp = quotable "
          "(and its before/during means ride on the attribution)",
          bare["step_times_quotable"] is False and stamped["step_times_quotable"] is True
          and stamped["cpu_before_during_pct"] == [4.0, 21.5] and bare["cpu_before_during_pct"] is None)
    # Z-200: a stamp is a measurement, not a field. Each of these is something a hurried writer would put there.
    hollow = {"the schema alone": {"schema": "zethus.cpu_load/1"},
              "the pre-Z-200 fixture shape": {"schema": "zethus.cpu_load/1", "baseline": {"mean_pct": 4.0}},
              "an error stamp": {**good_stamp, "error": "cannot read the machine's CPU times"},
              "no during-job window": {"schema": "zethus.cpu_load/1", "windows": {"before_dispatch": {"n": 3, "mean_pct": 4.0}}},
              "a window with no samples": {"schema": "zethus.cpu_load/1", "windows": {"before_dispatch": {"n": 0, "mean_pct": 4.0},
                                                                                       "during_job": {"n": 30, "mean_pct": 21.5}}},
              "a text mean": {"schema": "zethus.cpu_load/1", "windows": {"before_dispatch": {"n": 3, "mean_pct": "4"},
                                                                          "during_job": {"n": 30, "mean_pct": 21.5}}},
              "the wrong schema": {**good_stamp, "schema": "something.else/1"},
              "a bare number": 12.5, "a list": [good_stamp]}
    leaked = [name for name, stamp in hollow.items()
              if A.decompose(receipt_of(e2e=10, dispatch=1, wall=8, core_ms=7000, cpu=stamp))["step_times_quotable"] is not False]
    check("D1b a hollow stamp does not make a receipt quotable (schema alone, the old fixture, an error stamp, a missing job window, "
          "an empty window, a text mean, the wrong schema, a number, a list)", not leaked, f"quotable by mistake: {leaked}")
    ok, why = holds(lambda: A.decompose({"conditions": ["not", "a", "dict"], "timing": {"end_to_end_s": 3}})["step_times_quotable"] is False)
    check("D1c a receipt whose `conditions` is not an object is not quotable and does not raise", ok, why)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None) as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "bare.json").write_text(json.dumps(receipt_of(e2e=10, dispatch=1, wall=8, core_ms=7000, job="")), encoding="utf-8")
        (tmp_path / "stamped.json").write_text(json.dumps(receipt_of(e2e=10, dispatch=1, wall=8, core_ms=7000, job="",
                                                                     cpu=good_stamp)), encoding="utf-8")
        (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")

        def run(*args) -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True, timeout=60)

        r_bare = run(tmp_path / "bare.json", "--require-cpu-load")
        r_stamped = run(tmp_path / "stamped.json", "--require-cpu-load")
        r_plain = run(tmp_path / "bare.json")
        check("D2 --require-cpu-load: exit 1 for a receipt without the condition (and it says NOT QUOTABLE), exit 0 with it, "
              "exit 0 without the flag", r_bare.returncode == 1 and "NOT QUOTABLE" in r_bare.stdout
              and r_stamped.returncode == 0 and "NOT QUOTABLE" not in r_stamped.stdout and r_plain.returncode == 0,
              f"bare {r_bare.returncode} / stamped {r_stamped.returncode} / plain {r_plain.returncode}")

        # ---- E. refusals
        r_missing = run(tmp_path / "does_not_exist.json")
        r_broken = run(tmp_path / "broken.json")
        r_base = run(tmp_path / "bare.json", tmp_path / "stamped.json", "--baseline", tmp_path / "elsewhere.json")
        check("E1 unreadable input is refused with exit 2: a missing file, invalid JSON, and a --baseline that is not among the receipts",
              r_missing.returncode == 2 and r_broken.returncode == 2 and r_base.returncode == 2,
              f"missing {r_missing.returncode} / broken {r_broken.returncode} / baseline {r_base.returncode}")

    # ---- F. the Z-112 receipts, to the digit
    names = {"diag3": "20261030-192056_z112_cancel_diag3_complete_pass.json",
             "quiet": "20261031-020913_z112_ring_quiet_pass.json",
             "void": "20261031-020551_z112_staging_ring_pass.json"}
    present = {k: RECEIPTS / v for k, v in names.items() if (RECEIPTS / v).is_file()}
    if len(present) != len(names):
        note("F skipped", f"outputs/receipts lacks {sorted(set(names) - set(present))}; the Z-112 numbers were not re-checked in this tree")
    else:
        load = {k: A.decompose(json.loads(p.read_text(encoding='utf-8'))) for k, p in present.items()}
        q, o, v = load["quiet"], load["diag3"], load["void"]
        check("F1 the 02:09 receipt (text-cache HIT): dispatch 3.01 s, worker wall 26.237 s, core 24.158 s, pre-stage 0.0872 s, "
              "worker other 1.9928 s, post 0.143 s; the cache field says hit, key f3ea72bad0554d22",
              close(q["dispatch_s"], 3.01) and close(q["worker_wall_s"], 26.237) and close(q["core_s"], 24.158019)
              and close(q["prestage_s"], 0.0872) and close(q["worker_other_s"], 26.237 - 24.158019 - 0.0872, 1e-5)
              and close(q["post_s"], 29.39 - 3.01 - 26.237) and (q["text_cache"] or {}).get("hit") is True
              and (q["text_cache"] or {}).get("key") == "f3ea72bad0554d22", json.dumps({k: q[k] for k in ("dispatch_s", "worker_wall_s", "core_s", "prestage_s", "worker_other_s", "post_s")}, default=str))
        check("F2 the 02:05 receipt (MISS, contended CPU): the encoder ran - pre-stage 88.1168 s inside a worker wall of 242.609 s",
              close(v["prestage_s"], 88.1168) and close(v["worker_wall_s"], 242.609) and (v["text_cache"] or {}).get("hit") is False)
        check("F3 the 10-30 19:20 receipt predates the cache and the breakdown: no cache field, no pre-stage stamp, worker wall 49.271 s, core 29.961 s",
              o["text_cache"] is None and o["prestage_s"] is None and close(o["worker_wall_s"], 49.271) and close(o["core_s"], 29.961312))
        delta = A.compare(o, q)
        shares = delta["shares_pct"]
        check("F4 10-30 19:20 -> 02:09: end-to-end -24.15 s = pre-stage -17.23 s (71.3 %) + core -5.80 s (24.0 %) + terminal-to-stop -1.06 s "
              "(4.4 %) + dispatch -0.06 s (0.2 %)",
              close(delta["end_to_end_s"], -24.15, 0.005) and close(delta["components"]["prestage_s"], -17.23, 0.01)
              and close(delta["components"]["core_s"], -5.80, 0.01) and close(delta["components"]["post_s"], -1.06, 0.01)
              and close(delta["components"]["dispatch_s"], -0.06, 0.01)
              and close(shares["prestage_s"], 71.3, 0.1) and close(shares["core_s"], 24.0, 0.1)
              and close(shares["post_s"], 4.4, 0.1) and close(shares["dispatch_s"], 0.2, 0.1)
              and delta["assumption"] is not None, json.dumps({k: round(x, 2) for k, x in delta["components"].items()}))
        check("F5 neither receipt records the machine's CPU load (msg-031: none of the Z-112 timings is quotable for step times)",
              not o["step_times_quotable"] and not q["step_times_quotable"] and not v["step_times_quotable"])
        digs = {tuple(x["latent_digests"]) for x in load.values()}
        check("F6 the latent digests are the same two 64-hex values in all three receipts",
              len(digs) == 1 and all(len(x) == 64 for x in next(iter(digs))) and len(next(iter(digs))) == 2)

    failed = [r for r in RESULTS if not r["pass"]]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    out = RECEIPTS / f"{stamp}_attribute_e2e_probe.json"
    out.write_text(json.dumps({"probe": "probe_attribute_e2e.py", "task": "Z-195 (outside-core e2e attribution tool)", "tree": tree,
                               "seconds": round(time.time() - started, 1), "passed": len(RESULTS) - len(failed),
                               "failed": len(failed), "results": RESULTS, "notes": NOTES}, indent=2), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed, {len(NOTES)} notes ({time.time() - started:.1f}s) -> {out}")
    for entry in failed:
        print(f"  FAIL {entry['check']} - {entry['detail']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
