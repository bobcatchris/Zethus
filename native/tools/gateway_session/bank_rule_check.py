"""CPU-only: the receipts of a Z-330 bank-rule A/B session, held to the row's gate (no GPU, no lease).

Z-330 makes the resident block bank's budget follow the job's geometry (backend/app/config.py: native_resident_budget_plan). The flat 10,500 MB that ships holds 28 of the
int8 checkpoint's blocks at every size of clip: at 17 frames the card has 6 GB to spare, at 481 frames the 28 blocks are the most that fit under the cap (W5(b), peak 20,780.4 MB), and at
601 frames they do not fit (W7: stage 2 ran through 1.1 to 1.9 GB of shared GPU memory). The rule gives a short clip the owner's 15,273 MB, a 481-frame clip 27 blocks (one under the 28 it was
proven with: the margin below the cap, config.NATIVE_BANK_MARGIN_MB, was 64 MB in the rule's first window and 481 frames kept the 28), and a longer clip fewer. It lands only through
this A/B (Argon msg-148 section 3, msg-149):

    bank_rule_session.ps1 runs the Z-251 cell's frozen geometry (832x512, 8 steps, seed 424242) at each frame count on the int8 distilled checkpoint through the gateway of the tree under
    test, hybrid route, twice: the SHIPPED arm pins the flat figure (ZETHUS_NATIVE_RESIDENT_BUDGET_MB=10500) and the RULE arm leaves the variable unset (the product default, the rule's own
    figure for each job). Each arm has its own core. A cancel at vae_decode:1 runs last in the rule arm, at the geometry whose plan has the most blocks. This holds what it leaves to:

     1. every job completed on the hybrid route with the runner's own verdict PASS, one core per arm (the session's), one workload at the geometry (resolution, frames, steps, seed), no adapter;
     2. the session ran the frame counts the row names (17, 481 and 601) in both arms;
     3. the shipped arm's jobs ran on the flat figure (resident_budget_mb 10,500, bank_plan.rule "flat") and the rule arm's on the rule's: the figure the checker works out itself from the
        tree's config at the cap, the figure the result says the core was handed, the plan the result carries (rule "geometry", the cap, the blocks) - three that agree; the bank holds
        blocks, within the budget, and no more than the plan said;
     4. at every frame count the rule arm's bank differs from the shipped arm's in the direction the plan says (more blocks, the same, or fewer) - the rule did what it was written to do;
     5. the latents are byte-identical between the arms at every frame count, both stages (the bank moves weights, not arithmetic);
     6. the core's own log carries the system's reading of every job (counted, with the operating system's local, budget and shared figures);
     7. on every rule-arm job: the judged core shared spill is exactly 0.0 (cell_check.core_shared_judgement), the headroom is at least +1,024 MB (cell_check.memory_reading: the operating
        system's budget for the core less what it held, at its tightest sample) and the peak dedicated memory is under the cap (the receipt's core, result and worker figures and the
        plugin's count, all under it). The shipped arm's are read and shown, not judged: at 601 frames it is the arm that spills;
     8. one cancel at vae_decode:1 with the largest bank the session held reads at most 250 ms, request to terminal event;
     9. the session read who holds the card before and after every job and every reading is sound, and the machine's CPU load was recorded for every job.

It also reports, without judging, what the rule did to the end-to-end time and the bank at every frame count, against the flat raise's 3.5 s at 17 frames (W5(b)) and W7's 601-frame
readings (1,268.27 s with the old path, 685.29 s with Z-320's release).

And it reads Z-197's card half off the same receipts, with a verdict of its own that does not touch the Z-330 gate and is not touched by it (z197_read): every job of the session carries
one prompt, so the session is the seed sweep the row describes - one miss at most, the first job, writes the entry, and every other job on either core hits it - and each receipt says
what the pre-stage staged (rows x 3840 x 49 x 4 bytes plus a header and the mask, at most 100 rows, nothing like the 770,707,624 bytes of an untrimmed entry, no negative), whether it hit,
and where its time went (a hit has no encode_ms and no stage_write_ms, and is faster than the miss). The cap is not read here: it needs a small cap and eight more jobs (probe_text_cache_sweep.py).

A rerun after the rule moved one geometry (Argon msg-152: 481 frames, one block fewer) does not run what it did not change. The rerun session (bank_rule_session.ps1 -OnlyGroups R
-Frames 17,481 -PriorLegs <the first legs.json> -TakeFromPrior 241,601) runs the rule arm's warm-up, its 17- and 481-frame completions and its cancel, on a core and a gateway of its own;
this read then takes the shipped arm whole from the session before (--prior) and the rule arm's completions at the frame counts --take-from-prior names, and holds every job, from
either session, to the checks above against the tree under test's own plan: a job the first window ran at a plan this tree no longer says fails check 3, so the first window's 481-frame
job cannot stand in for the rerun's. Each session keeps its own core (the pid in every receipt) and its own ledgers; the two ran the same geometry on the same cap, no frame count is taken
from the first that the rerun also ran, and the receipt names both sessions. A receipt whose recorded path is gone (the tree that wrote it was taken down, its receipts kept) is looked
for by file name under --receipts-from.

A second rerun reads THREE sessions (Argon msg-156, window 2a-bis: the 17-frame cancel at the geometry whose plan holds the most blocks, which the first rerun's own frame list did not
name), and --prior may be given more than once, in the order the sessions ran, each with the frame counts read from it (--prior first\\legs.json=241,601 --prior second\\legs.json=481): the first is
tagged "prior", the next "prior2", and so on, and the --legs session is the "rerun". The caller says which session each geometry is read from, and nothing is guessed from who ran it last (the
first session also ran a 481-frame job, at the plan the rule has since left; it is not read). Each frame count is a rule-arm completion that session ran, none is named for two sessions, and none
is one the last session ran again. The shipped arm (every arm the last session did not run) is read whole from the one session before that has it. A rerun arm's warm-up and cancel come only from
the last session, whatever an earlier one ran: a cancel an earlier session ran is not taken, so the one judged cancel is the last session's. Each session keeps its own core, its own ledgers and
its own worker readings. With one --prior the read is the two-session read it always was, line for line (--take-from-prior is that form's list of frame counts; with several --prior it is refused).

    python bank_rule_check.py --legs legs.json [--cap-mb 20876] [--headroom-mb 1024]
    python bank_rule_check.py --legs rerun\\legs.json --prior first\\legs.json --take-from-prior 241,601 [--receipts-from outputs\\receipts]     # a rerun: see above
    python bank_rule_check.py --legs last\\legs.json --prior first\\legs.json=241,601 --prior second\\legs.json=481 [--receipts-from outputs\\receipts]     # a second rerun
    python bank_rule_check.py --self-test        # synthetic receipts, core logs and ledgers: the clean set passes, each fault is caught

Exit 0 only when every check passes. The receipt lands in outputs/receipts/<stamp>_z330_bank_rule_ab_<verdict>.json."""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_check import DEFAULT_CAP_MB, STAGES, cpu_summary, median, ps_parse_errors  # noqa: E402
from bank_check import load_json, request_core, result_of, step_numbers  # noqa: E402
from cell_check import core_shared_judgement, is_number, ledger_faults, memory_reading, parse_core_log  # noqa: E402
from gpu_ledger import build as ledger_build  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

HEADROOM_PIN_MB = 1024.0     # msg-124 R6: the least headroom a bank may leave
CANCEL_MS = 250.0            # the row's cancel line
WORKER_CLEAN_MB = 400.0      # the Python worker's dedicated memory before a job: 195.8 MB on a clean worker; one cold text encode leaves 3,543.0 MB held in it (Z-330 window 2, reproduced by its G4 stage)
FAMILY = "ltx25_distilled"
REQUIRED_FRAMES = (17, 481, 601)
GEOMETRY = {"resolution": "832x512", "steps": 8, "seed": 424242}   # the Z-251 cell's frozen workload, served at the core's multiple of 64 (frames come from the job)
ARMS = ("shipped", "rule")
# reference readings the report sets the rule's against (not judged)
FLAT_RAISE_SAVING_17_S = 3.5                                   # W5(b): the flat 15,273 MB saved 3.5 s a 17-frame job
W7_E2E_S = {"off_481": 332.6, "on_481": 327.99, "off_601": 1268.27, "on_601": 685.29}   # W7: the old path and Z-320's release, the shipped bank


def rule_plan(frames: int, resolution: str, cap_mb: float) -> dict:
    """The plan the tree's own config works out for a job: what the checker holds the rule arm's figure to, and the flat figure the shipped arm is pinned to (read, not typed)."""
    from app import config
    plan = dict(config.native_resident_budget_plan(FAMILY, frames=frames, resolution=resolution, cap_mb=cap_mb))
    plan["flat_mb"] = config.NATIVE_RESIDENT_BUDGET_MB
    plan["reference_blocks"] = config.NATIVE_BANK_REFERENCE_BLOCKS
    return plan


# ---------------------------------------------------------------------------------------------------- the judgement
def judge(jobs: list[dict], ledgers, cores: dict, geometry: dict, cap_mb: float = DEFAULT_CAP_MB, headroom_pin_mb: float = HEADROOM_PIN_MB,
          plan_fn=rule_plan, required_frames=REQUIRED_FRAMES) -> tuple[list[tuple[str, bool, str]], dict]:
    """`jobs`: one dict per job - id, arm ('shipped' or 'rule'), kind ('completion', 'warmup' - a 17-frame job at the start of an arm that is not compared - or 'cancel'), frames, receipt (the loaded receipt) and core (the core's own log for the job:
    parse_core_log's entry, {} when the log has no line for it). `ledgers`: the session's per-boundary ledgers, in the order the jobs ran. `cores`: {arm: the pid of the arm's core} (a read of two or three sessions: each job names its
    'session', `cores` is {arm: {session: pid}} and `ledgers` is {session: [ledgers]}). `geometry`: the request fields every job is held to except its frames. `plan_fn(frames, resolution, cap_mb)`: the plan the tree's config works out."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    done = [j for j in jobs if j["kind"] == "completion"]
    ran = [j for j in jobs if j["kind"] in ("completion", "warmup")]
    cancels = [j for j in jobs if j["kind"] == "cancel"]
    label = lambda j: (f"{j['arm']} {j['frames']} frames" + {"warmup": " (warm-up)", "cancel": " (cancel)"}.get(j["kind"], "")  # noqa: E731
                       + (f" [{j['session']} session]" if j.get("session") else ""))
    from_ = lambda s, r: f" [shipped: {s['session']} session, rule: {r['session']} session]" if s.get("session") and r.get("session") else ""  # noqa: E731
    digest = lambda j, s: ((j["receipt"].get("latents") or {}).get(s) or {}).get("sha256")  # noqa: E731
    dev_of = lambda j: (j.get("core") or {}).get("device") or {}  # noqa: E731
    vram_of = lambda j: j["receipt"].get("core_vram") or {}  # noqa: E731
    memory = {id(j): memory_reading(dev_of(j), vram_of(j)) for j in jobs}
    frames_of = lambda arm: sorted({j["frames"] for j in done if j["arm"] == arm})  # noqa: E731
    at = lambda arm, frames: next((j for j in done if j["arm"] == arm and j["frames"] == frames), None)  # noqa: E731
    plans = {f: plan_fn(f, geometry["resolution"], cap_mb) for f in sorted({j["frames"] for j in jobs})}

    # 1. the session's shape
    check("the session ran the frame counts the row names in both arms (and the rule arm's cancel)",
          all(f in frames_of(a) for f in required_frames for a in ARMS) and len(cancels) >= 1,
          f"shipped {frames_of('shipped')}, rule {frames_of('rule')}, required {list(required_frames)}, cancels {len(cancels)}")
    check("both arms' completions cover the same frame counts, one job each", frames_of("shipped") == frames_of("rule")
          and all(sum(1 for j in done if j["arm"] == a and j["frames"] == f) == 1 for a in ARMS for f in frames_of(a)),
          f"shipped {[j['frames'] for j in done if j['arm'] == 'shipped']}, rule {[j['frames'] for j in done if j['arm'] == 'rule']}")

    # 2. each job completed on the hybrid route, on its arm's core, one workload at the geometry
    for j in ran:
        r = j["receipt"]
        mode = result_of(r).get("execution_mode") or r.get("execution_mode")
        check(f"{label(j)}: completed on the hybrid route with the runner's own verdict PASS",
              r.get("outcome") == "job_completed" and r.get("verdict") == "PASS" and mode == "hybrid",
              f"outcome {r.get('outcome')!r}, verdict {r.get('verdict')!r}, execution_mode {mode!r}")
    sessions_of = lambda arm: sorted({j.get("session", "") for j in jobs if j["arm"] == arm})  # noqa: E731
    core_of = lambda arm, session: cores.get(arm).get(session) if isinstance(cores.get(arm), dict) else cores.get(arm)  # noqa: E731
    for arm in ARMS:
        for session in sessions_of(arm):
            pids = {vram_of(j).get("pid") for j in jobs if j["arm"] == arm and j.get("session", "") == session and j["receipt"]}
            want = core_of(arm, session)
            check(f"every {arm}-arm job ran on the one core process the session started for it" + (f" (pid {want})" if want else "") + (f", the {session} session" if session else ""),
                  len(pids) == 1 and None not in pids and 0 not in pids and (want is None or pids == {want}), f"core pids in the receipts: {sorted(p for p in pids if p is not None)}")
    for j in jobs:
        core = request_core(j["receipt"])
        wanted = {**geometry, "frames": j["frames"]}
        ok = bool(core) and all(str(core.get(k)) == str(v) for k, v in wanted.items()) and not (j["receipt"].get("request") or {}).get("loras")
        check(f"{label(j)}: one workload at the geometry (resolution, frames, steps, seed) and no adapter", ok,
              "" if ok else f"wanted {wanted}; the receipt says {json.dumps(core, default=str)[:240]}")

    # 3. what the results say ran
    for j in done:
        res, plan = result_of(j["receipt"]), plans[j["frames"]]
        asked, blocks, mb, named = res.get("resident_budget_mb"), res.get("blocks_resident"), res.get("vram_resident_blocks_mb"), res.get("bank_plan") or {}
        if j["arm"] == "shipped":
            want = float(plan["flat_mb"])
            plan_ok = named.get("rule") == "flat" and named.get("budget_mb") == want
            held_ok = True
        else:
            want = float(plan["budget_mb"])
            plan_ok = (named.get("rule") == "geometry" and named.get("budget_mb") == want and named.get("blocks") == plan["blocks"] and is_number(named.get("cap_mb"))
                       and float(named["cap_mb"]) == float(cap_mb) and isinstance(blocks, int) and blocks <= plan["blocks"])
            held_ok = True
        ok = (is_number(asked) and asked == want and plan_ok and held_ok and isinstance(blocks, int) and blocks >= 1 and is_number(mb) and 0 < mb <= want)
        check(f"{label(j)}: the bank ran at the arm's budget ({want:g} MB), holding blocks within it, and the result names the plan",
              ok, f"resident_budget_mb {asked}, blocks_resident {blocks}, vram_resident_blocks_mb {mb}, bank_plan {json.dumps(named)[:260]}; the tree's rule says {plan['blocks']} blocks / {plan['budget_mb']} MB"
              + (f" ({round(mb / blocks, 1)} MB a block)" if is_number(mb) and isinstance(blocks, int) and blocks else ""))
    for f in frames_of("rule"):
        s, r_ = at("shipped", f), at("rule", f)
        if s is None or r_ is None:
            continue
        bs, br = result_of(s["receipt"]).get("blocks_resident"), result_of(r_["receipt"]).get("blocks_resident")
        want_blocks, ref = plans[f]["blocks"], plans[f]["reference_blocks"]
        direction = "more" if want_blocks > ref else ("same" if want_blocks == ref else "fewer")
        words = {"more": "more blocks than", "same": "as many blocks as", "fewer": "fewer blocks than"}[direction]
        ok = isinstance(bs, int) and isinstance(br, int) and ((br > bs) if direction == "more" else (br == bs) if direction == "same" else (br < bs))
        check(f"{f} frames: the rule arm's bank holds {words} the shipped arm's (the plan says {want_blocks} against the reference {ref})" + from_(s, r_), ok,
              f"shipped {bs} blocks, rule {br} blocks")

    # 4. the latents, every frame count, both stages
    for f in frames_of("rule"):
        s, r_ = at("shipped", f), at("rule", f)
        if s is None or r_ is None:
            continue
        for stage in STAGES:
            a, b = digest(s, stage), digest(r_, stage)
            check(f"{f} frames, {stage}: byte-identical latents across the arms" + from_(s, r_), bool(a) and a == b, f"shipped {str(a)[:16]}, rule {str(b)[:16]}")

    # 5. the core's own log carries the system's reading
    for j in jobs:
        dev, rows = dev_of(j), dev_of(j).get("timeline") or []
        seen = [row for row in rows if "os_shared_mb" in row]
        check(f"{label(j)}: the core's own log carries the system's reading of the job (counted, with the operating system's local, budget and shared figures)",
              dev.get("counted") is True and dev.get("os") is True and len(seen) >= 3 and len(seen) == len(rows) and not dev.get("malformed_rows"),
              f"counted {dev.get('counted')!r}, os {dev.get('os')!r}, {len(seen)} of {len(rows)} rows carry it" + (f" | {dev['error']}" if dev.get("error") else ""))

    # 6. the three lines on every rule-arm completion
    for j in done:
        if j["arm"] != "rule":
            continue
        r = j["receipt"]
        judged = core_shared_judgement(vram_of(j), dev_of(j))
        check(f"{label(j)}: the judged core shared spill is 0.0", judged["within"] and judged["excess_mb"] == 0.0, judged["detail"])
        m = memory[id(j)]
        low = m.get("headroom_min_at") or {}
        ok = bool(m.get("os")) and is_number(m.get("headroom_min_mb")) and m["headroom_min_mb"] >= headroom_pin_mb
        check(f"{label(j)}: the headroom is at least +{headroom_pin_mb:,.0f} MB", ok,
              (f"{m.get('headroom_min_mb')} MB at {low.get('phase')} step {low.get('step')} (the card's budget for the core {m.get('budget_min_mb')} MB, the most it held there {m.get('local_max_mb')} MB)"
               if m.get("os") else "no system reading, so no headroom to read"))
        figures = [x for x in (vram_of(j).get("peak_dedicated_mb"), result_of(r).get("vram_dedicated_peak_mb"), (r.get("vram") or {}).get("peak_dedicated_mb"),
                               dev_of(j).get("peak_mb")) if is_number(x)]
        check(f"{label(j)}: the core's peak dedicated memory is under the {cap_mb:.0f} MB cap", len(figures) >= 3 and max(figures) <= cap_mb,
              f"core (receipt) {vram_of(j).get('peak_dedicated_mb')} | result {result_of(r).get('vram_dedicated_peak_mb')} | worker {(r.get('vram') or {}).get('peak_dedicated_mb')} "
              f"| plugin count {dev_of(j).get('peak_mb')} MB")

    # 7. the cancel, with the largest bank the session held
    most = max((plans[f]["blocks"] for f in frames_of("rule")), default=None)
    for j in cancels:
        ms = j["receipt"].get("cancel_latency_ms")
        check(f"cancel at vae_decode:1 ({j['frames']} frames, the rule arm): request to terminal event at most {CANCEL_MS:.0f} ms", is_number(ms) and ms <= CANCEL_MS,
              f"{ms} ms; {json.dumps(j['receipt'].get('cancel'), default=str)[:240]}")
        check(f"the cancel ran at the geometry whose plan holds the most blocks ({j['frames']} frames: {plans[j['frames']]['blocks']} blocks, the most is {most})",
              j["arm"] == "rule" and plans[j["frames"]]["blocks"] == most, f"arm {j['arm']}")

    # 8. the desktop and the load
    for arm in ARMS:
        problems, readings = [], 0
        for session in sessions_of(arm):
            leg_ids = [j["id"] for j in jobs if j["arm"] == arm and j.get("session", "") == session]
            source = ledgers.get(session) if isinstance(ledgers, dict) else ledgers
            mine_ledgers = [e for e in (source or []) if isinstance(e, dict) and str(e.get("label", "")).split("_", 1)[-1] in set(leg_ids)] if isinstance(source, list) else source
            problems += [f"{session} session: {p}" if session else p for p in ledger_faults(mine_ledgers, leg_ids, core_of(arm, session))]
            readings += len(mine_ledgers or [])
        check(f"{arm} arm: the session read who holds the card, by process, before and after every job (gpu_ledger.py), and every reading is sound", not problems,
              ("; ".join(problems[:3]) + (f" (and {len(problems) - 3} more)" if len(problems) > 3 else "")) if problems else f"{readings} readings")
    for arm in ARMS:
        residue, seen = [], 0
        for session in sessions_of(arm):
            source = ledgers.get(session) if isinstance(ledgers, dict) else ledgers
            for j in (x for x in jobs if x["arm"] == arm and x.get("session", "") == session):
                entry = next((e for e in (source or []) if isinstance(e, dict) and e.get("label") == f"before_{j['id']}"), None) if isinstance(source, list) else None
                held = (((entry or {}).get("roles") or {}).get("worker") or {}).get("dedicated_mb")
                if not is_number(held):
                    continue
                seen += 1
                if held > WORKER_CLEAN_MB:
                    residue.append(f"{j['id']}{f' ({session} session)' if session else ''}: {held:.1f} MB")
        check(f"{arm} arm: the Python worker held {WORKER_CLEAN_MB:.0f} MB or less dedicated before every job (one cold text encode leaves about 3,543 MB held in it, and the core then runs on a card that much "
              "smaller than the rule was sized for: Z-330 window 2)", not residue and seen > 0,
              ("; ".join(residue[:4]) + (f" (and {len(residue) - 4} more)" if len(residue) > 4 else "")) if residue else (f"{seen} readings, none above the bar" if seen else "no reading of the worker before any job"))
    for j in jobs:
        c = cpu_summary(j["receipt"])
        check(f"{label(j)}: the machine's CPU load was recorded (msg-031)", c["recorded"],
              (f"before dispatch {c['before_mean_pct']}% mean | during the job {c['during_mean_pct']}% mean / {c['during_max_pct']}% max") if c["recorded"]
              else f"not recorded: {c['error'] or 'no windows'}")

    # reported, not judged
    def steady(r: dict) -> float | None:
        steps = step_numbers(r)
        return median(steps[1:]) if len(steps) > 1 else None

    report: dict = {"geometries": [], "jobs": []}
    for f in sorted({j["frames"] for j in done}):
        s, r_ = at("shipped", f), at("rule", f)
        row: dict = {"frames": f, "plan": {k: plans[f].get(k) for k in ("blocks", "budget_mb", "tokens", "reference_peak_mb", "cap_mb")}}
        for arm, j in (("shipped", s), ("rule", r_)):
            if j is None:
                continue
            m, judged, res = memory[id(j)], core_shared_judgement(vram_of(j), dev_of(j)), result_of(j["receipt"])
            row[arm] = {"job": j["id"], **({"session": j["session"]} if j.get("session") else {}), "budget_mb": res.get("resident_budget_mb"), "blocks": res.get("blocks_resident"), "bank_mb": res.get("vram_resident_blocks_mb"),
                        "end_to_end_s": (j["receipt"].get("timing") or {}).get("end_to_end_s"), "step_median_excl_first_s": steady(j["receipt"]),
                        "headroom_min_mb": m.get("headroom_min_mb"), "judged_spill_mb": judged["excess_mb"], "core_peak_dedicated_mb": vram_of(j).get("peak_dedicated_mb"),
                        "plugin_peak_mb": dev_of(j).get("peak_mb"), "receipt": j["receipt"].get("_path")}
        if s is not None and r_ is not None and is_number(row["shipped"]["end_to_end_s"]) and is_number(row["rule"]["end_to_end_s"]):
            row["rule_buys_s"] = round(row["shipped"]["end_to_end_s"] - row["rule"]["end_to_end_s"], 3)
            row["rule_buys_pct"] = round(100.0 * (row["shipped"]["end_to_end_s"] - row["rule"]["end_to_end_s"]) / row["shipped"]["end_to_end_s"], 2)
        report["geometries"].append(row)
    report["references"] = {"flat_raise_buys_17_frames_s": FLAT_RAISE_SAVING_17_S, "w7_end_to_end_s": W7_E2E_S}
    for j in jobs:
        report["jobs"].append({"id": j["id"], "arm": j["arm"], "kind": j["kind"], "frames": j["frames"], "job_id": j["receipt"].get("job_id"), "receipt": j["receipt"].get("_path"),
                               "cancel_latency_ms": j["receipt"].get("cancel_latency_ms"), **({"session": j["session"]} if j.get("session") else {})})
    every_ledger = [e for part in (ledgers.values() if isinstance(ledgers, dict) else [ledgers]) for e in (part or [])]
    first = next((e for e in every_ledger if isinstance(e, dict) and e.get("read_ok") is True and isinstance(e.get("holders"), list)), None)
    report["desktop"] = ({"label": first.get("label"), "tenants": [{"process": h.get("process"), "role": h.get("role"), "dedicated_mb": h.get("dedicated_mb")}
                                                                   for h in first["holders"] if h.get("role") in ("shell", "other")],
                          "total_dedicated_mb": (first.get("total") or {}).get("dedicated_mb")} if first else {"label": None, "tenants": [], "total_dedicated_mb": None})
    return checks, report


# ---------------------------------------------------------------------------------------------------- Z-197's card half, read off the session's receipts
Z197_ROW_BYTES = 3840 * 49 * 4          # one staged LTX text row, [3840, 49] f32
Z197_UNTRIMMED_BYTES = 770_707_624      # the row's own baseline: one 1,024-row entry
Z197_MAX_ROWS = 100                     # a short prompt (the session's has 30 tokens: W7's receipts read 30 rows, 22,579,481 B)
Z197_HEADER_SLACK = 8 * 1024            # the safetensors header and the mask beside the rows


def z197_read(jobs: list[dict]) -> tuple[list[tuple[str, bool, str]], dict]:
    """The staged text and the cache's verdict, read off the receipts of the jobs that ran (completions and warm-ups, in the order they ran). Its own verdict: the Z-330 gate does not
    depend on it and it does not depend on the Z-330 gate. Returns the checks and a summary (verdict, one row per job) for the receipt."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    rows = []
    for j in (j for j in jobs if j["kind"] in ("completion", "warmup")):
        res = result_of(j["receipt"])
        staging = res.get("staging") if isinstance(res.get("staging"), dict) else {}
        hidden = staging.get("text_hidden_states") if isinstance(staging.get("text_hidden_states"), dict) else {}
        cache = staging.get("text_cache") if isinstance(staging.get("text_cache"), dict) else {}
        pre = res.get("prestage_breakdown") if isinstance(res.get("prestage_breakdown"), dict) else {}
        shape = hidden.get("shape") if isinstance(hidden.get("shape"), list) else []
        rows.append({"job": j["id"], "hit": cache.get("hit"), "key": cache.get("key"), "bytes": hidden.get("bytes"), "shape": shape,
                     "rows": shape[0] if len(shape) == 3 and list(shape[1:]) == [3840, 49] else None,
                     "negative_staged": staging.get("negative_text_hidden_states") is not None,
                     "phases_ms": pre.get("phases_ms") if isinstance(pre.get("phases_ms"), dict) else {}, "prestage_ms": pre.get("total_ms")})
    complete = [r for r in rows if r["hit"] in (True, False) and isinstance(r["key"], str) and r["key"] and isinstance(r["bytes"], int) and r["rows"] is not None
                and isinstance(r["prestage_ms"], (int, float))]
    check("every job's receipt carries the staged text, the cache's verdict and key, and the pre-stage breakdown (result.staging, result.prestage_breakdown)",
          bool(rows) and len(complete) == len(rows), f"{len(complete)} of {len(rows)} jobs")
    summary: dict = {"verdict": "FAIL", "jobs": rows, "checks": []}
    if not rows or len(complete) != len(rows):
        summary["checks"] = [{"name": n, "ok": o, "detail": d} for n, o, d in checks]
        return checks, summary
    keys, sizes = {r["key"] for r in rows}, {r["bytes"] for r in rows}
    check("one prompt, one entry: every job read the same cache key and staged the same bytes", len(keys) == 1 and len(sizes) == 1, f"keys {sorted(keys)}, bytes {sorted(sizes)}")
    misses = [n for n, r in enumerate(rows) if r["hit"] is False]
    check("the cache hit as a seed sweep over one prompt should: at most one miss, the first job's, and a hit for every job after it (the entry outlives the first core's gateway)",
          len(misses) <= 1 and (not misses or misses[0] == 0) and all(r["hit"] is True for r in rows[1:]),
          f"misses at job positions {misses} of {len(rows)}" + ("" if misses else " (none: the entry was already there when the session began)"))
    trimmed = [r for r in rows if isinstance(r["rows"], int) and 1 <= r["rows"] <= Z197_MAX_ROWS
               and r["rows"] * Z197_ROW_BYTES <= r["bytes"] <= r["rows"] * Z197_ROW_BYTES + Z197_HEADER_SLACK and r["bytes"] < Z197_UNTRIMMED_BYTES // 8]
    check(f"the staged text is the trimmed shape on every job: rows x {Z197_ROW_BYTES} B plus a header and the mask, at most {Z197_MAX_ROWS} rows, far under an untrimmed {Z197_UNTRIMMED_BYTES} B",
          len(trimmed) == len(rows), f"rows {sorted({r['rows'] for r in rows})}, bytes {sorted(sizes)}")
    check("no negative is staged on the LTX route", not any(r["negative_staged"] for r in rows), f"{sum(1 for r in rows if r['negative_staged'])} job(s) staged one")
    hits = [r for r in rows if r["hit"] is True]
    check("a hit runs no encode and no stage-write (the pre-stage's own phases)", all("encode_ms" not in r["phases_ms"] and "stage_write_ms" not in r["phases_ms"] for r in hits),
          f"{len(hits)} hit(s); phases of the first: {json.dumps(hits[0]['phases_ms']) if hits else 'none'}")
    miss_ms = [r["prestage_ms"] for r in rows if r["hit"] is False]
    if miss_ms and hits:
        check("a hit's pre-stage is faster than the miss's (the encoder is skipped)", max(r["prestage_ms"] for r in hits) < min(miss_ms),
              f"hits up to {max(r['prestage_ms'] for r in hits)} ms, the miss {min(miss_ms)} ms")
    summary["verdict"] = "PASS" if all(ok for _n, ok, _d in checks) else "FAIL"
    summary["checks"] = [{"name": n, "ok": o, "detail": d} for n, o, d in checks]
    return checks, summary


# ---------------------------------------------------------------------------------------------------- reading a session, merging two or three
def read_jobs(doc: dict, logs: dict, session: str = "", receipts_from: Path | None = None) -> tuple[list[dict], str | None]:
    """The jobs of one session's legs.json with each receipt and the core's own lines for the job read: (jobs, None), or ([], why a job cannot be read). `session` tags the jobs
    when more than one session is read. A receipt whose recorded path is gone (the tree that wrote it was taken down and its receipts kept) is looked for by file name in `receipts_from`."""
    jobs: list[dict] = []
    for rec in doc.get("jobs", []):
        receipt_path = Path(str(rec.get("receipt") or ""))
        if not receipt_path.is_file() and receipts_from is not None and receipt_path.name:
            receipt_path = receipts_from / receipt_path.name
        if not receipt_path.is_file():
            return [], f"{rec.get('job')}: no receipt ({rec.get('receipt')!r}); the runner exited {rec.get('runner_exit')}"
        receipt = load_json(receipt_path)
        receipt["_path"] = str(receipt_path)
        stderr = Path(str(rec.get("core_stderr") or ""))
        if str(stderr) not in logs:
            logs[str(stderr)] = parse_core_log(stderr.read_text(encoding="utf-8-sig", errors="replace")) if stderr.is_file() else {}
        job = {"id": rec["job"], "arm": rec["arm"], "kind": rec["kind"], "frames": int(rec["frames"]), "receipt": receipt, "core": logs[str(stderr)].get(str(receipt.get("job_id"))) or {}}
        job["gauge"] = _read_gauge(rec, doc)
        if session:
            job["session"] = session
        jobs.append(job)
    return jobs, None


def prior_tag(index: int) -> str:
    """The tag of the index-th session before the last one (0-based, in the order they ran): "prior", "prior2", "prior3"."""
    return "prior" if index == 0 else f"prior{index + 1}"


def prior_entry(value: str) -> tuple[Path, list[int] | None]:
    """One --prior value: a legs.json path, optionally followed by =<frame counts> (first\\legs.json=241,601): (the path, the frame counts, or None when none are named). The suffix counts only
    when it is digits, commas and spaces, so a path that holds an equals sign for another reason is still a path."""
    m = re.fullmatch(r"(.+)=([0-9,\s]*)", value)
    if not m:
        return Path(value), None
    return Path(m.group(1)), sorted({int(x) for x in re.split(r"[,\s]+", m.group(2)) if x})


def merge_sessions(rerun: dict, prior, take_frames=None) -> tuple[list[dict], dict, dict, list[tuple[str, bool, str]]]:
    """Sessions read as one: a rerun after the rule moved one geometry (two sessions), or a second rerun after that (three, Argon msg-156). `rerun` is the last session. `prior` is the one
    before it, with `take_frames` the frame counts read from it, or the list of those before it in the order they ran, each carrying its own frame counts in "take" (the caller says which
    session each geometry is read from; nothing is guessed from who ran it last). Each is {jobs (each tagged with its session), cores {arm: pid}, ledgers [...], geometry, cap_mb} and may name
    its tag in "session" (default prior_tag: "prior", "prior2", ...). The jobs read are, from every session before, each arm the rerun did not run (the shipped arm, whole) and its rule-arm
    completions at its own frame counts, then the rerun's own: the earlier sessions' come first, in the order they ran, so the first job of the read is still the first job that ran. With one
    session before, every check and every line below is the two-session read's, word for word. Returns (jobs, cores {arm: {session: pid}}, ledgers {session: [...]}, the checks the merge earns)."""
    checks: list[tuple[str, bool, str]] = []
    before = [prior] if isinstance(prior, dict) else list(prior)
    tags = [p.get("session") or prior_tag(i) for i, p in enumerate(before)]
    many = len(before) > 1
    takes = {t: sorted({int(f) for f in ((take_frames or []) if isinstance(prior, dict) else (p.get("take") or []))}) for t, p in zip(tags, before)}
    take = sorted({f for fs in takes.values() for f in fs})
    rerun_arms = {j["arm"] for j in rerun["jobs"]}
    ran_again = {j["frames"] for j in rerun["jobs"] if j["kind"] == "completion" and j["arm"] == "rule"}
    ran_before = {t: {j["frames"] for j in p["jobs"] if j["kind"] == "completion" and j["arm"] == "rule"} for t, p in zip(tags, before)}
    taken = [j for t, p in zip(tags, before) for j in p["jobs"] if j["arm"] not in rerun_arms or (j["kind"] == "completion" and j["frames"] in takes[t])]
    same = all(dict(rerun["geometry"]) == dict(p["geometry"]) and is_number(rerun.get("cap_mb")) and is_number(p.get("cap_mb")) and float(rerun["cap_mb"]) == float(p["cap_mb"]) for p in before)
    seen = ", ".join(f"{t if many else 'before'} {p['geometry']} on {p.get('cap_mb')} MB" for t, p in zip(tags, before))
    checks.append((f"the rerun and {'the sessions before' if many else 'the session before'} it ran the same geometry (resolution, steps, seed) and the same cap", same,
                   f"rerun {rerun['geometry']} on {rerun.get('cap_mb')} MB, {seen}"))
    if many:
        listed = [f for fs in takes.values() for f in fs]
        checks.append(("every frame count taken from a session before is a rule-arm completion that session ran, none is named for two sessions, and none is one the rerun ran again (a geometry is read from one session)",
                       all(f in ran_before[t] and f not in ran_again for t, fs in takes.items() for f in fs) and len(listed) == len(set(listed)),
                       "taken " + ", ".join(f"from {t} {fs} (it ran {sorted(ran_before[t])})" for t, fs in takes.items()) + f", the rerun ran {sorted(ran_again)}"))
        owners = {arm: [t for t, p in zip(tags, before) if any(j["arm"] == arm for j in p["jobs"])] for arm in ARMS if arm not in rerun_arms}
        checks.append(("every arm the rerun did not run is read whole from exactly one of the sessions before (an arm is not read from two)",
                       all(len(o) == 1 for o in owners.values()), f"from {owners}, the rerun ran {sorted(rerun_arms)}"))
        checks.append(("every arm is in one of the sessions (the arms the rerun did not run are one of the sessions before's)",
                       all(any(j["arm"] == arm for j in taken + rerun["jobs"]) for arm in ARMS), f"from the sessions before {sorted({j['arm'] for j in taken})}, from the rerun {sorted(rerun_arms)}"))
    else:
        checks.append(("every frame count taken from the session before is a rule-arm completion it ran, and none is one the rerun ran again (a geometry is read from one session)",
                       all(f in ran_before[tags[0]] and f not in ran_again for f in take), f"taken {take}, the session before ran {sorted(ran_before[tags[0]])}, the rerun ran {sorted(ran_again)}"))
        checks.append(("every arm is in one session or the other (the arms the rerun did not run are the session before's)",
                       all(any(j["arm"] == arm for j in taken + rerun["jobs"]) for arm in ARMS), f"from the session before {sorted({j['arm'] for j in taken})}, from the rerun {sorted(rerun_arms)}"))
    jobs = taken + list(rerun["jobs"])
    cores = {arm: {s: pid for s, pid in [(t, p["cores"].get(arm)) for t, p in zip(tags, before)] + [("rerun", rerun["cores"].get(arm))]
                   if any(j["arm"] == arm and j.get("session") == s for j in jobs)} for arm in ARMS}
    return jobs, cores, {"rerun": rerun["ledgers"], **{t: p["ledgers"] for t, p in zip(tags, before)}}, checks


# ---------------------------------------------------------------------------------------------------- the core's poll gauge (Z-267 F1): read, never judged
# (a job of more than 241 frames whose stretch between two polls is over 5 s in any phase reads a FINDING, not a pass, and still no verdict turns on it)
GAUGE_WRITER = "poll_gauge.hpp"   # the core's header that writes the gauge: native/core/include/zethus/core/ (the self-test holds the reader's field names to it)
LONG_CLIP_FRAMES = 241           # the owner's amendment of 2026-11-02 18:02 (docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md section 4.4): for a job of more than this many frames
LONG_CLIP_STRETCH_MS = 5000.0    # the longest stretch between two cancel polls, in any phase, may be this long; a longer one is a finding (Argon msg-170 section 2), never a pass
GAUGE_FIELDS = ("polls", "job_ms", "max_gap_ms", "by_phase", "cancel", "seen_at_ms", "site", "teardown_ms", "longest", "from", "to", "phase", "steps_done", "in_step_ms")


def _read_gauge(rec: dict, doc: dict) -> dict:
    """The poll gauge of one job, the file ZETHUS_POLL_GAUGE made the core write when the job ended: {"file", "doc"}, or {"why"}. Never raises: a gauge is a reading, and the lack of one is
    a reading too."""
    if not doc.get("poll_gauge_on"):
        return {"why": "the session ran without the poll gauge (-NoPollGauge, or before the session script set it)"}
    names = rec.get("poll_gauge")
    names = [names] if isinstance(names, str) else [n for n in (names or []) if isinstance(n, str)]
    if not names:
        return {"why": "the core wrote no gauge file for this job"}
    path = Path(str(rec.get("poll_gauge_dir") or "")) / names[0]
    try:
        body = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as err:
        return {"why": f"{names[0]} cannot be read ({type(err).__name__})"}
    if not isinstance(body, dict) or not is_number(body.get("polls")) or not is_number(body.get("max_gap_ms")):
        return {"why": f"{names[0]} is not a poll gauge (it has no polls and no max_gap_ms)"}
    return {"file": names[0], "doc": body}


def _ms(value) -> str:
    return f"{float(value):,.1f}" if is_number(value) else "?"


def long_clip_stretches(job: dict) -> dict[str, float]:
    """The phases of a job of more than LONG_CLIP_FRAMES frames whose longest stretch between two cancel polls was over LONG_CLIP_STRETCH_MS, {phase: ms}. Empty for a job of 241 frames or fewer,
    a job without a gauge and a job whose every phase is within the bound (a stretch of exactly 5,000 ms is within it). A gauge whose phase table does not reach its own longest stretch still
    answers for that stretch, under the phase of its longest row."""
    d = (job.get("gauge") or {}).get("doc")
    if not isinstance(d, dict) or not is_number(job.get("frames")) or int(job["frames"]) <= LONG_CLIP_FRAMES:
        return {}
    phases = d.get("by_phase") if isinstance(d.get("by_phase"), dict) else {}
    over = {str(name): float(p["max_gap_ms"]) for name, p in phases.items() if isinstance(p, dict) and is_number(p.get("max_gap_ms")) and float(p["max_gap_ms"]) > LONG_CLIP_STRETCH_MS}
    if is_number(d.get("max_gap_ms")) and float(d["max_gap_ms"]) > LONG_CLIP_STRETCH_MS and max(over.values(), default=0.0) < float(d["max_gap_ms"]):
        top = d["longest"][0] if isinstance(d.get("longest"), list) and d["longest"] and isinstance(d["longest"][0], dict) else {}
        over[str(top.get("phase") or "no phase named")] = float(d["max_gap_ms"])
    return over


def gauge_lines(jobs: list[dict]) -> list[str]:
    """One reading per job: how many times it asked whether it was cancelled, the longest stretch without an ask and the two places it lay between, and for a cancelled job the place the ask
    that said yes was made at and how long the job took to end after it. Nothing here is judged: no line touches a verdict. A job of more than 241 frames with a stretch over 5 s in any phase
    reads `[FINDING]` and names the phase and the figure (the owner's rule, Argon msg-170 section 2); every other line is `[READ]`, and none is ever a PASS."""
    out: list[str] = []
    for j in jobs:
        label = j["id"] + (f" ({j['session']} session)" if j.get("session") else "")
        g = j.get("gauge") or {"why": "no gauge was read for this job"}
        if "doc" not in g:
            out.append(f"[READ] {label}: no poll gauge: {g.get('why')}")
            continue
        d = g["doc"]
        longest = d.get("longest") if isinstance(d.get("longest"), list) and d["longest"] and isinstance(d["longest"][0], dict) else None
        where = ""
        if longest:
            top = longest[0]
            where = f", from \"{top.get('from')}\" to \"{top.get('to')}\" (phase {top.get('phase')}, {top.get('steps_done')} steps done, {_ms(top.get('in_step_ms'))} ms into the step)"
        phases = d.get("by_phase") if isinstance(d.get("by_phase"), dict) else {}
        by_phase = "; ".join(f"{name} {_ms(p.get('max_gap_ms'))} ms" for name, p in phases.items() if isinstance(p, dict))
        cancel = d.get("cancel") if isinstance(d.get("cancel"), dict) else None
        over = long_clip_stretches(j)
        over_text = ", ".join(f"{name} {_ms(ms)} ms" for name, ms in over.items())
        out.append(f"[{'FINDING' if over else 'READ'}] {label}: the core's poll gauge ({g['file']}): {int(d['polls']):,} asks in {_ms(d.get('job_ms'))} ms; the longest stretch without one {_ms(d.get('max_gap_ms'))} ms{where}"
                   + (f"; by phase: {by_phase}" if by_phase else "")
                   + (f"; the cancel was seen {_ms(cancel.get('seen_at_ms'))} ms in, at \"{cancel.get('site')}\", and the job took {_ms(cancel.get('teardown_ms'))} ms more to end" if cancel else "")
                   + (f"; FINDING: {over_text} is over the {LONG_CLIP_STRETCH_MS / 1000:g} s a job of more than {LONG_CLIP_FRAMES} frames may go between two cancel polls in any phase "
                      f"(a finding, not a pass; no verdict turns on it)" if over else ""))
    return out


def gauge_report(jobs: list[dict]) -> list[dict]:
    """The same readings for the receipt: one row per job, the gauge's own numbers or why there is none."""
    rows: list[dict] = []
    for j in jobs:
        g = j.get("gauge") or {}
        row: dict = {"job": j["id"], **({"session": j["session"]} if j.get("session") else {})}
        if "doc" in g:
            d = g["doc"]
            row.update({"file": g["file"], "polls": d.get("polls"), "job_ms": d.get("job_ms"), "max_gap_ms": d.get("max_gap_ms"),
                        "longest": d["longest"][0] if isinstance(d.get("longest"), list) and d["longest"] else None, "by_phase": d.get("by_phase"), "cancel": d.get("cancel"),
                        "frames": j.get("frames"), "over_long_clip_stretch_ms": long_clip_stretches(j)})
        else:
            row["why"] = g.get("why") or "no gauge was read for this job"
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------- the session script's wiring
def session_wiring(script: str) -> list[tuple[str, bool, str]]:
    """What bank_rule_session.ps1 must keep tied together for Z-197's cap group, read off its text (the live run is an hour of card, so a slip here would show only at its end):
    the number the gateway starts with is the number the sweep probe is told, the probe's holder is the agent the lease was taken under (a probe that is not told whose lease it
    is refuses, exit 3), and the A/B judge is read before the cap group's core starts (the cap group runs only after both A/B groups read green)."""
    out: list[tuple[str, bool, str]] = []
    gateway = re.findall(r'\$env:ZETHUS_TEXT_CACHE_MB\s*=\s*"\$(\w+)"', script)
    probe = re.findall(r"'--cap-mb',\s*\"\$(\w+)\"", script)
    out.append(("the cap group's gateway (ZETHUS_TEXT_CACHE_MB) and the sweep probe (--cap-mb) are given the same variable", len(gateway) == 1 and gateway == probe,
                f"gateway {gateway}, probe {probe}"))
    holders = re.findall(r"'--holder',\s*'([^']+)'", script)
    agents = re.findall(r"acquire --agent (\w+)", script)
    out.append(("the sweep probe's --holder is the agent the lease is acquired under", len(holders) == 1 and holders == agents, f"holder {holders}, lease agent {agents}"))
    judged, core_c = script.find('bank_rule_check.py" --legs'), script.find("core_stdout_C.log")
    out.append(("the A/B judge is read before the cap group's core starts", 0 <= judged < core_c, f"judge at {judged}, core C at {core_c}"))
    reads = re.findall(r'bank_rule_check\.py" --legs[^\n]*', script)
    out.append(("both reads of the A/B judge (inside the lease and after it) hand it the session before and where its receipts are", len(reads) == 2 and all("@priorArgs" in r for r in reads),
                f"{len(reads)} reads, {sum('@priorArgs' in r for r in reads)} with @priorArgs"))
    out.append(("those arguments are one --prior for each session -PriorLegs names (in the order given), then --take-from-prior (when -TakeFromPrior is given) and --receipts-from",
                bool(re.search(r"foreach \(\$earlier in \$PriorLegs\) \{ \$priorArgs \+= @\('--prior', \$earlier\) \}", script))
                and bool(re.search(r"if \(@\(\$TakeFromPrior\)\.Count -gt 0\) \{ \$priorArgs \+= @\('--take-from-prior', \(\$TakeFromPrior -join ','\)\) \}", script))
                and bool(re.search(r"\$priorArgs \+= @\('--receipts-from',", script)), ""))
    out.append(("-PriorLegs is a list (a second rerun reads three sessions) and every session it names is a file, refused before anything starts",
                "[string[]]$PriorLegs = @()," in script and bool(re.search(r"Test-Path -LiteralPath \$sessionFile\)\) \{[^}]*exit 2 \}", script)), ""))
    out.append(("several sessions before name the frame counts read from each (none is guessed from who ran a geometry last), and a frame count any of them names that this session runs itself is refused",
                bool(re.search(r"@\(\$PriorLegs\)\.Count -gt 1 -and \(@\(\$TakeFromPrior\)\.Count -gt 0 -or", script)) and "@($namedFrames | Where-Object { @($Frames) -contains $_ })" in script, ""))
    out.append(("a rerun of one group that reads the session before is not denied the cap group", "-lt 2 -and -not $NoCapGroup -and -not $PriorLegs)" in script, ""))
    out.append(("a judged leg does not start while the Python worker holds more than -MaxWorkerMb (a cold text encode leaves 3,543 MB held in it)",
                bool(re.search(r"\$job\.kind -ne 'warmup'", script)) and bool(re.search(r"\.roles\.worker\.dedicated_mb -gt \$MaxWorkerMb", script)) and "[double]$MaxWorkerMb = 400," in script, ""))
    out.append(("a frame list that pwsh -File bound as one number (\"17,481\" read as 17481) is refused before anything starts", "[int]$_ -ge 10000 }" in script and "exit 2" in script, ""))
    start = script.find('Start-Process -FilePath "$bin\\zethus-core.exe"')
    set_at, taken_at = script.find("$env:ZETHUS_POLL_GAUGE = $gaugeDir"), script.find("Remove-Item Env:ZETHUS_POLL_GAUGE")
    out.append(("the poll gauge is set for the A/B core alone: ZETHUS_POLL_GAUGE is set before the core starts and taken out of the session's environment right after it", 
                0 <= set_at < start < taken_at and "-not $NoPollGauge" in script, f"set at {set_at}, core at {start}, taken out at {taken_at}"))
    out.append(("each job's record names its gauge file and the folder it is in, and the legs file says whether the gauge was on",
                "poll_gauge = @($gaugeFiles); poll_gauge_dir = $gaugeDir" in script and "poll_gauge_on = [bool](-not $NoPollGauge)" in script, ""))
    out.append(("a core that is stale by lineage is accepted only when every changed compiled input is named by -AcceptStaleInputs (one more file refuses, exit 5), and the names are recorded",
                all(part in script for part in ("[string[]]$AcceptStaleInputs = @(),", "$AcceptStaleInputs -notcontains $_", "$changedInputs.Count -gt 0 -and $unnamedInputs.Count -eq 0", "Refuse 5",
                                                 "core_stale_accepted = @($staleAccepted)")), ""))
    return out


# ---------------------------------------------------------------------------------------------------- the self-test
CARD_BUDGET_MB = 22400.0     # what the synthetic desktop leaves the core on the 24 GB card (W5(b) and W7 read 22,35x to 22,37x)
BLOCK_MB = 370.0714
# per frame count: the peak (MB) the shipped bank of 28 reaches (W5(b), W7) and the shared spill it runs stage 2 through
SYNTH_SHIPPED_PEAK = {17: 13465.4, 241: 16996.8, 481: 20780.4, 601: 22386.1}
SYNTH_SHIPPED_SPILL = {17: 0.0, 241: 0.0, 481: 0.0, 601: 1907.0}
SYNTH_E2E = {("shipped", 17): 41.0, ("rule", 17): 37.6, ("shipped", 241): 171.0, ("rule", 241): 166.0, ("shipped", 481): 331.0, ("rule", 481): 330.0,
             ("shipped", 601): 690.0, ("rule", 601): 421.0}


def _device_text(job_id: str, local_peak: float, shared_peak: float = 93.7, os_reading: bool = True) -> str:
    """The core's two lines for a completed job (native/core/include/zethus/core/ipc/trace.hpp writes them, cell_check.py's reader holds the grammar): its exit and its device-memory
    timeline (a row of 7 numbers carries the system's reading, a row of 4 the plugin's count alone)."""
    marks = [("setup", 0), ("cold_load", 0), ("text_encode", 0), ("denoise", 0)] + [("denoise", s) for s in range(1, 8)] + [("vae_decode", 7), ("audio_vocoder", 7), ("export", 7), ("end_to_end", 7)]
    rows = []
    for n, (phase, step) in enumerate(marks):
        local = 600.0 + (local_peak - 600.0) * min(1.0, n / 6.0)
        row = [round(0.5 * n, 3), phase, step, round(max(0.0, local - 640.0), 1)]
        if os_reading:
            row += [round(local, 1), CARD_BUDGET_MB, 44.0 if phase == "setup" else (shared_peak if phase == "denoise" and step == 7 else 93.7)]
        rows.append(row)
    body = {"counted": True, "samples": len(rows), "peak_mb": max(row[3] for row in rows), "os": os_reading}
    if os_reading:
        body["adapter"] = "AMD Radeon RX 7900 XTX"
    body["timeline"] = rows
    return (f"[core] job {job_id} exit kind=completed marker_to_returned_ms=306.0 model_free_ms=301.0 model_frees=1832 model_freed_mb=15310.5\n"
            f"[core] job {job_id} device_memory " + json.dumps(body, separators=(",", ":")) + "\n")


def _synthetic_ledgers(core_pid: int, leg_ids: list[str], worker_mb: dict | None = None) -> list[dict]:
    """The ledgers gpu_ledger.py writes (made by its own `build`): the compositor, a browser, the gateway, its worker and the core the session started."""
    shell = {"dwm", "explorer", "winlogon", "csrss"}
    workloads = [{"pid": 3001, "parent": 1, "process": "python", "commandline": "python -m uvicorn app.main:app --port 31100"},
                 {"pid": 3002, "parent": 3001, "process": "python", "commandline": "python -c from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=3001)"}]
    out = []
    for n, label in enumerate(f"{when}_{leg}" for leg in leg_ids for when in ("before", "after")):
        rows = [{"pid": 100, "process": "dwm", "dedicated_mb": 1500.0, "shared_mb": 47.7}, {"pid": 200, "process": "chrome", "dedicated_mb": 700.0 + n, "shared_mb": 45.0},
                {"pid": 300, "process": "explorer", "dedicated_mb": 175.0, "shared_mb": 4.4}, {"pid": 3001, "process": "python", "dedicated_mb": 8.0, "shared_mb": 1.0},
                {"pid": 3002, "process": "python", "dedicated_mb": (worker_mb or {}).get(label, 195.8), "shared_mb": 5.9},
                {"pid": core_pid, "process": "zethus-core", "dedicated_mb": 200.0 + 30.0 * n, "shared_mb": 80.0}, {"pid": 400, "process": "tiny", "dedicated_mb": 3.0, "shared_mb": 0.0}]
        out.append(ledger_build(label, rows, workloads, core_pid, shell, read_ms=2700.0))
    return out


def _synthetic(plan_fn=rule_plan, frames=(17, 241, 481, 601), cap_mb: float = DEFAULT_CAP_MB) -> tuple[list[dict], list[dict], dict, dict]:
    """Both arms at every frame count and the rule arm's cancel, shaped like the runner's receipts, the cores' logs for them and the ledgers of the boundaries."""
    jobs: list[dict] = []
    logs_seen: list[str] = []
    cores = {"shipped": 4242, "rule": 4343}
    logs = {"shipped": "[core] H3 sparse attention: VSA, no file\n", "rule": "[core] H3 sparse attention: VSA, no file\n"}
    plans = {f: plan_fn(f, GEOMETRY["resolution"], cap_mb) for f in frames}
    order = ([("shipped", 17, "warmup")] + [("shipped", f, "completion") for f in frames]
             + [("rule", 17, "warmup")] + [("rule", f, "completion") for f in frames] + [("rule", frames[0], "cancel")])
    for arm, f, kind in order:
        plan = plans[f]
        shipped = arm == "shipped"
        blocks = 28 if shipped else min(plan["blocks"], 38)            # the core's own free-memory stop holds 38 of a 41-block plan at 17 frames
        budget = plan["flat_mb"] if shipped else plan["budget_mb"]
        local_peak = SYNTH_SHIPPED_PEAK[f] + (blocks - 28) * (401.5 if blocks > 28 else BLOCK_MB)
        shared = SYNTH_SHIPPED_SPILL[f] + 93.7 + 256.0 if shipped else 93.7
        suffix = {"warmup": "_warm1", "cancel": "_cancel"}.get(kind, "")
        job_id = f"job_{arm}_{f}{suffix}"
        leg_id = f"{arm}_{f}{suffix}" if kind != "warmup" else f"{arm}_warm1"
        request = {"model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "prompt": "p", "seed": GEOMETRY["seed"], "steps": GEOMETRY["steps"],
                   "resolution": GEOMETRY["resolution"], "frames": f}
        latents = {stage: {"file": f"outputs/jobs/{job_id}/latent_{stage}.safetensors", "sha256": (f"{f:03x}ab" if stage == "stage1" else f"{f:03x}cd") * 12, "bytes": 1000, "dtype": "F32"}
                   for stage in STAGES}
        receipt = {"receipt": "zethus.generation-proof/v1", "job_id": job_id, "outcome": "job_cancelled" if kind == "cancel" else "job_completed",
                   "verdict": "PASS", "request": dict(request),
                   "result": {"execution_mode": "hybrid", "vram_dedicated_peak_mb": local_peak, "resident_budget_mb": int(budget), "blocks_resident": blocks,
                              "vram_resident_blocks_mb": round(blocks * BLOCK_MB, 1),
                              "bank_plan": ({"rule": "flat", "budget_mb": int(budget), "why": "ZETHUS_NATIVE_RESIDENT_BUDGET_MB is set"} if shipped else
                                            {"rule": "geometry", "family": FAMILY, "tokens": plan["tokens"], "reference_peak_mb": plan["reference_peak_mb"], "cap_mb": float(cap_mb),
                                             "blocks": plan["blocks"], "budget_mb": int(plan["budget_mb"]), "why": "the job's own demand against the card's cap"})},
                   "latents": latents,
                   "vram": {"cap_mb": 20876.0, "peak_dedicated_mb": local_peak - 100.0, "peak_shared_spill_mb": 0.0, "peak_shared_process_mb": shared},
                   "core_vram": {"pid": cores[arm], "peak_dedicated_mb": local_peak, "peak_shared_mb": shared},
                   "timing": {"end_to_end_s": SYNTH_E2E[(arm, f)] + (12.0 if kind == "warmup" else 0.0), "denoise_ms": 14300.0, "step_times_s": [None, None, None, 6.0] + [0.6] * 10 + [None] * 4},
                   "conditions": {"cpu_load": {"schema": "zethus.cpu_load/1", "windows": {
                       "before_dispatch": {"n": 5, "mean_pct": 4.0, "max_pct": 9.0}, "during_job": {"n": 20, "mean_pct": 11.0, "max_pct": 30.0}}}},
                   "_path": f"receipt_{leg_id}.json"}
        if kind != "cancel":
            first = not logs_seen
            logs_seen.append(job_id)
            receipt["result"]["staging"] = {"dir": f"Temp/ipc_staging/{job_id}", "text_hidden_states": {"shape": [37, 3840, 49], "sha256": "ab" * 32, "bytes": 37 * 752640 + 900},
                                            "text_cache": {"hit": not first, "key": "0123456789abcdef", **({"evicted": [], "cap": 2147483648, "bytes": 27849660} if first else {})}}
            receipt["result"]["prestage_breakdown"] = {"schema": "zethus.prestage_breakdown/1", "total_ms": 9100.0 if first else 55.0,
                                                       "phases_ms": ({"encode_ms": 9000.0, "flush_ms": 40.0, "stage_write_ms": 30.0} if first else {"flush_ms": 40.0}), "subshares_ms": {}}
        if kind == "cancel":
            receipt["cancel_latency_ms"] = 42.0
            receipt["cancel"] = {"at": "vae_decode:1", "requested_ms": 250}
            receipt["result"] = {}
        logs[arm] += _device_text(job_id, local_peak, shared)
        jobs.append({"id": leg_id, "arm": arm, "kind": kind, "frames": f, "receipt": receipt, "core": {}})
    for arm in ARMS:
        parsed = parse_core_log(logs[arm])
        for job in jobs:
            if job["arm"] == arm:
                job["core"] = parsed.get(job["receipt"]["job_id"], {})
    ledgers: list[dict] = []
    for arm in ARMS:
        ledgers += _synthetic_ledgers(cores[arm], [j["id"] for j in jobs if j["arm"] == arm])
    return jobs, ledgers, cores, logs


def self_test() -> int:
    failures = 0
    clean_jobs, clean_ledgers, clean_cores, clean_logs = _synthetic()

    def run(what: str, expect_fail: str | None, mutate=None, ledgers_mutate=None, cores=None, log_mutate=None, plan_fn=rule_plan, geometry: dict | None = None,
            required=REQUIRED_FRAMES) -> None:
        nonlocal failures
        jobs = copy.deepcopy(clean_jobs)
        ledgers = copy.deepcopy(clean_ledgers)
        if mutate:
            mutate(jobs)
        if ledgers_mutate:
            ledgers = ledgers_mutate(ledgers)
        if log_mutate:
            for arm in ARMS:
                parsed = parse_core_log(log_mutate(arm, clean_logs[arm]))
                for j in jobs:
                    if j["arm"] == arm:
                        j["core"] = parsed.get(j["receipt"]["job_id"], {})
        checks, _report = judge(jobs, ledgers, cores or clean_cores, geometry or GEOMETRY, DEFAULT_CAP_MB, HEADROOM_PIN_MB, plan_fn, required)
        failed = [n for n, ok, _d in checks if not ok]
        good = (not failed) if expect_fail is None else any(expect_fail in n for n in failed)
        print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- failed checks: {failed[:4]}"))
        failures += 0 if good else 1

    def one(jobs, arm, frames, kind="completion"):
        return next(j for j in jobs if j["arm"] == arm and j["frames"] == frames and j["kind"] == kind)

    run("a clean session passes every check (the shipped arm at 601 frames spills and has no headroom, and is read, not judged)", None)

    # the session's shape
    run("a session that never ran 601 frames is caught", "ran the frame counts the row names",
        mutate=lambda jobs: [jobs.remove(j) for j in [j for j in jobs if j["frames"] == 601]])
    run("a session without its cancel is caught", "ran the frame counts the row names", mutate=lambda jobs: jobs.remove(one(jobs, "rule", 17, "cancel")))
    run("a frame count run in one arm only is caught", "cover the same frame counts", mutate=lambda jobs: jobs.remove(one(jobs, "shipped", 241)))

    # what ran
    def m_unpinned(jobs):
        one(jobs, "shipped", 17)["receipt"]["result"]["resident_budget_mb"] = 15273
    run("a shipped arm that was not held to the flat figure (the rule's figure at 17 frames) is caught", "17 frames: the bank ran at the arm's budget", mutate=m_unpinned)

    def m_flat_rule(jobs):
        j = one(jobs, "rule", 601)
        j["receipt"]["result"]["resident_budget_mb"] = 10500
        j["receipt"]["result"]["bank_plan"] = {"rule": "flat", "budget_mb": 10500, "why": "ZETHUS_NATIVE_RESIDENT_BUDGET_MB is set"}
    run("a rule arm that was sent the flat figure at 601 frames (the variable was set) is caught", "rule 601 frames: the bank ran at the arm's budget", mutate=m_flat_rule)

    def m_noplan(jobs):
        del one(jobs, "rule", 481)["receipt"]["result"]["bank_plan"]
    run("a result that does not name the plan is caught", "rule 481 frames: the bank ran at the arm's budget", mutate=m_noplan)

    def m_cap(jobs):
        one(jobs, "rule", 601)["receipt"]["result"]["bank_plan"]["cap_mb"] = 21280.0
    run("a plan worked out against another cap than the judge's 20,876 MB is caught", "rule 601 frames: the bank ran at the arm's budget", mutate=m_cap)

    def m_over_plan(jobs):
        one(jobs, "rule", 601)["receipt"]["result"]["blocks_resident"] = 29
    run("a bank holding more blocks than the plan said is caught", "rule 601 frames: the bank ran at the arm's budget", mutate=m_over_plan)

    def m_wrong_budget(jobs):
        j = one(jobs, "rule", 241)
        j["receipt"]["result"]["resident_budget_mb"] = 13324 + 370
        j["receipt"]["result"]["bank_plan"]["budget_mb"] = 13324 + 370
    run("a figure that is not the tree's own rule is caught", "rule 241 frames: the bank ran at the arm's budget", mutate=m_wrong_budget)

    def m_direction(jobs):
        one(jobs, "rule", 601)["receipt"]["result"]["blocks_resident"] = 28
        one(jobs, "rule", 601)["receipt"]["result"]["vram_resident_blocks_mb"] = round(28 * BLOCK_MB, 1)
    run("a rule arm that holds as many blocks as the shipped one at 601 frames is caught", "601 frames: the rule arm's bank holds fewer blocks than", mutate=m_direction)

    def plan_28_at_481(frames, resolution, cap_mb):
        plan = rule_plan(frames, resolution, cap_mb)
        if frames == 481:
            plan["blocks"], plan["budget_mb"] = 28, 10363                     # the plan at the first window's 64 MB margin: the shipped 28
        return plan

    def m_same(jobs):
        res = one(jobs, "rule", 481)["receipt"]["result"]
        res.update({"resident_budget_mb": 10363, "blocks_resident": 29, "vram_resident_blocks_mb": round(29 * BLOCK_MB, 1)})
        res["bank_plan"].update({"blocks": 28, "budget_mb": 10363})
    run("a rule arm that holds more where the plan is the shipped 28 (481 frames at the first window's 64 MB margin) is caught", "481 frames: the rule arm's bank holds as many blocks as",
        mutate=m_same, plan_fn=plan_28_at_481)

    def m_kept_28(jobs):
        res = one(jobs, "rule", 481)["receipt"]["result"]
        res.update({"blocks_resident": 28, "vram_resident_blocks_mb": round(28 * BLOCK_MB, 1)})
    run("a rule arm that kept the shipped 28 blocks at 481 frames, where the plan says 27, is caught", "481 frames: the rule arm's bank holds fewer blocks than", mutate=m_kept_28)

    # the latents
    def m_latents(jobs):
        one(jobs, "rule", 601)["receipt"]["latents"]["stage2"]["sha256"] = "ee" * 32
    run("a latent that differs between the arms at 601 frames is caught", "601 frames, stage2: byte-identical", mutate=m_latents)

    # the three lines on the rule arm
    def m_spill(jobs):
        one(jobs, "rule", 601)["receipt"]["core_vram"]["peak_shared_mb"] = 93.7 + 400.0
    run("a rule job with a judged core shared spill is caught", "rule 601 frames: the judged core shared spill is 0.0", mutate=m_spill)

    def log_tight(arm, text):
        out = []
        for line in text.splitlines():
            if "job job_rule_481 " in line and "device_memory" in line:
                line = line.replace(str(CARD_BUDGET_MB), str(CARD_BUDGET_MB - 1200.0))
            out.append(line)
        return "\n".join(out) + "\n"
    run("a rule job whose headroom falls under +1,024 MB is caught", "rule 481 frames: the headroom is at least", log_mutate=log_tight)

    def m_over_cap(jobs):
        r = one(jobs, "rule", 241)["receipt"]
        r["core_vram"]["peak_dedicated_mb"] = 21000.0
        r["result"]["vram_dedicated_peak_mb"] = 21000.0
        r["vram"]["peak_dedicated_mb"] = 20900.0
    run("a rule job whose peak is over the cap is caught", "rule 241 frames: the core's peak dedicated memory is under", mutate=m_over_cap)

    def log_shipped_tight(arm, text):
        if arm != "shipped":
            return text
        return "\n".join(line.replace(str(CARD_BUDGET_MB), str(CARD_BUDGET_MB - 9000.0)) if "device_memory" in line else line for line in text.splitlines()) + "\n"
    run("a shipped arm with no headroom at all is read and shown, never judged", None, log_mutate=log_shipped_tight)

    def log_missing(arm, text):
        return "\n".join(line for line in text.splitlines() if "job job_rule_17 " not in line or "device_memory" not in line) + "\n"
    run("a rule job the core's log has no device-memory line for is caught", "rule 17 frames: the core's own log carries", log_mutate=log_missing)

    # the cancel
    def m_cancel(jobs):
        one(jobs, "rule", 17, "cancel")["receipt"]["cancel_latency_ms"] = 300.0
    run("a cancel slower than 250 ms is caught", "request to terminal event at most 250", mutate=m_cancel)

    def m_cancel_small(jobs):
        j = one(jobs, "rule", 17, "cancel")
        j["frames"] = 601
        j["receipt"]["request"]["frames"] = 601
    run("a cancel at a geometry that does not hold the largest bank is caught", "the cancel ran at the geometry whose plan holds the most blocks", mutate=m_cancel_small)

    # who ran what, where
    def m_pid(jobs):
        one(jobs, "rule", 481)["receipt"]["core_vram"]["pid"] = 9999
    run("a job that ran on another core than the arm's is caught", "every rule-arm job ran on the one core process", mutate=m_pid)

    def m_geometry(jobs):
        one(jobs, "shipped", 241)["receipt"]["request"]["seed"] = 7
    run("a job at another seed is caught", "shipped 241 frames: one workload at the geometry", mutate=m_geometry)

    def m_adapter(jobs):
        one(jobs, "rule", 241)["receipt"]["request"]["loras"] = [{"path": "x.safetensors"}]
    run("a job carrying an adapter is caught", "rule 241 frames: one workload at the geometry", mutate=m_adapter)

    def m_failed(jobs):
        one(jobs, "shipped", 481)["receipt"]["verdict"] = "FAIL"
    run("a job whose runner verdict is not PASS is caught", "shipped 481 frames: completed on the hybrid route", mutate=m_failed)

    def m_warm_failed(jobs):
        one(jobs, "rule", 17, "warmup")["receipt"]["outcome"] = "job_failed"
    run("a warm-up that did not complete is caught", "rule 17 frames (warm-up): completed on the hybrid route", mutate=m_warm_failed)

    def m_warm_odd(jobs):
        w = one(jobs, "rule", 17, "warmup")["receipt"]
        w["latents"]["stage1"]["sha256"] = "ff" * 32
        w["result"]["resident_budget_mb"] = 1
    run("a warm-up's own latents and budget are not compared (it is the first load, read for nothing but that it completed)", None, mutate=m_warm_odd)

    def m_ledgers(ledgers):
        return [e for e in ledgers if e.get("label") != "after_rule_481"]
    run("a session that did not read the card after a job is caught", "rule arm: the session read who holds the card", ledgers_mutate=m_ledgers)

    def with_worker(readings: dict):
        """The session's ledgers again, the worker read as `readings` says at the labels it names (a clean worker elsewhere): built by the ledger's own `build`, so they stay sound."""
        out: list[dict] = []
        for arm in ARMS:
            out += _synthetic_ledgers(clean_cores[arm], [j["id"] for j in clean_jobs if j["arm"] == arm], readings)
        return out
    run("a worker that held a cold text encode's 3,543 MB before the rule arm's 481 is caught", "rule arm: the Python worker held",
        ledgers_mutate=lambda _l: with_worker({"before_rule_481": 3543.0}))
    run("a worker that held it before the shipped arm's job is caught in that arm", "shipped arm: the Python worker held",
        ledgers_mutate=lambda _l: with_worker({"before_shipped_241": 3543.0}))
    run("a worker at exactly the bar passes (the bar is 'or less')", None, ledgers_mutate=lambda _l: with_worker({"before_rule_481": WORKER_CLEAN_MB}))
    run("a worker one megabyte over the bar is caught", "rule arm: the Python worker held", ledgers_mutate=lambda _l: with_worker({"before_rule_481": WORKER_CLEAN_MB + 1.0}))
    run("a worker that holds the same residue before every job (a warm-up that was a text-cache miss) is caught in both arms", "shipped arm: the Python worker held",
        ledgers_mutate=lambda _l: with_worker({f"before_{j['id']}": 3543.0 for j in clean_jobs}))

    def m_cpu(jobs):
        one(jobs, "rule", 17)["receipt"]["conditions"] = {}
    run("a job with no CPU load recorded is caught", "rule 17 frames: the machine's CPU load was recorded", mutate=m_cpu)

    # the plan the check holds the rule arm to is the tree's own: a different rule is a different answer
    def other_plan(frames, resolution, cap_mb):
        plan = rule_plan(frames, resolution, cap_mb)
        if frames == 601:
            plan["budget_mb"], plan["blocks"] = 9000, 24
        return plan
    run("a plan function that disagrees with what ran is caught", "rule 601 frames: the bank ran at the arm's budget", plan_fn=other_plan)

    # Z-197's read: the clean set passes it, and each fault is caught by the line meant to catch it
    def run197(what: str, expect_fail: str | None, mutate=None) -> None:
        nonlocal failures
        jobs = copy.deepcopy(clean_jobs)
        if mutate:
            mutate(jobs)
        checks, summary = z197_read(jobs)
        failed = [n for n, ok, _d in checks if not ok]
        good = (not failed and summary["verdict"] == "PASS") if expect_fail is None else any(expect_fail in n for n in failed)
        print(f"  [{'PASS' if good else 'FAIL'}] Z-197 read: {what}" + ("" if good else f"  -- failed checks: {failed[:4]}"))
        failures += 0 if good else 1

    def staged(jobs):
        return [j for j in jobs if j["kind"] != "cancel"]

    run197("a clean session reads as one miss then hits, a trimmed entry, no negative, no encode on a hit", None)
    run197("a receipt without the staging block is caught", "carries the staged text", lambda jobs: staged(jobs)[3]["receipt"]["result"].pop("staging"))
    run197("a receipt without the pre-stage breakdown is caught", "carries the staged text", lambda jobs: staged(jobs)[3]["receipt"]["result"].pop("prestage_breakdown"))
    run197("a second prompt (another key) is caught", "one prompt, one entry",
           lambda jobs: staged(jobs)[4]["receipt"]["result"]["staging"]["text_cache"].update({"key": "fedcba9876543210"}))
    run197("two misses are caught", "at most one miss", lambda jobs: staged(jobs)[5]["receipt"]["result"]["staging"]["text_cache"].update({"hit": False}))

    def m_late_miss(jobs):
        staged(jobs)[0]["receipt"]["result"]["staging"]["text_cache"].update({"hit": True})
        staged(jobs)[5]["receipt"]["result"]["staging"]["text_cache"].update({"hit": False})
    run197("a miss that is not the first job's (an entry that did not outlive the first gateway) is caught", "at most one miss", m_late_miss)

    def m_all_miss(jobs):
        for j in staged(jobs):
            j["receipt"]["result"]["staging"]["text_cache"]["hit"] = False
    run197("a session of misses only (the cache never hit) is caught", "at most one miss", m_all_miss)

    def m_untrimmed(jobs):
        for j in staged(jobs):
            j["receipt"]["result"]["staging"]["text_hidden_states"].update({"shape": [1024, 3840, 49], "bytes": 770707624})
    run197("an untrimmed 770,707,624-byte entry is caught", "trimmed shape", m_untrimmed)

    def m_wide(jobs):
        for j in staged(jobs):
            j["receipt"]["result"]["staging"]["text_hidden_states"].update({"shape": [930, 3840, 49], "bytes": 700000000})
    run197("a 700 MB entry (below the untrimmed figure, far above a short prompt's) is caught", "trimmed shape", m_wide)
    run197("bytes that are not rows x row size plus a header are caught", "trimmed shape",
           lambda jobs: [j["receipt"]["result"]["staging"]["text_hidden_states"].update({"bytes": 37 * 752640 + 50000}) for j in staged(jobs)])
    run197("a staged negative is caught", "no negative",
           lambda jobs: staged(jobs)[2]["receipt"]["result"]["staging"].update({"negative_text_hidden_states": {"shape": [37, 3840, 49], "bytes": 27000000}}))
    run197("a hit that ran the encoder is caught", "no encode", lambda jobs: staged(jobs)[2]["receipt"]["result"]["prestage_breakdown"]["phases_ms"].update({"encode_ms": 9000.0}))
    run197("a hit that wrote a stage is caught", "no encode", lambda jobs: staged(jobs)[2]["receipt"]["result"]["prestage_breakdown"]["phases_ms"].update({"stage_write_ms": 30.0}))
    run197("a hit slower than the miss is caught", "faster than the miss", lambda jobs: staged(jobs)[2]["receipt"]["result"]["prestage_breakdown"].update({"total_ms": 20000.0}))
    # and the Z-330 gate does not move with the read: a red read leaves the gate's verdict alone, and the reverse
    jobs_red = copy.deepcopy(clean_jobs)
    for j in jobs_red:
        if j["kind"] != "cancel":
            j["receipt"]["result"]["staging"]["text_hidden_states"].update({"shape": [1024, 3840, 49], "bytes": 770707624})
    gate, _ = judge(jobs_red, copy.deepcopy(clean_ledgers), clean_cores, GEOMETRY, DEFAULT_CAP_MB, HEADROOM_PIN_MB)
    read_red, _ = z197_read(jobs_red)
    independent = all(ok for _n, ok, _d in gate) and not all(ok for _n, ok, _d in read_red)
    print(f"  [{'PASS' if independent else 'FAIL'}] Z-197 read: an untrimmed entry turns the read red and leaves the Z-330 gate green (the two verdicts are independent)")
    failures += 0 if independent else 1

    # the session script parses under PowerShell's own parser
    session = Path(__file__).resolve().parent / "bank_rule_session.ps1"
    if session.is_file():
        errors = ps_parse_errors(session)
        good = errors == []
        print(f"  [{'PASS' if good else 'FAIL'}] bank_rule_session.ps1 parses under PowerShell's own parser" + ("" if good else f"  -- {(errors or [])[:3]}"))
        failures += 0 if good else 1
    else:
        print("  [FAIL] bank_rule_session.ps1 is not beside this check")
        failures += 1

    # the cap group's wiring, read off the script's text, and the slips that would show only at the end of an hour of card
    if session.is_file():
        script_text = session.read_text(encoding="utf-8")
        wired = session_wiring(script_text)
        good = all(ok for _n, ok, _d in wired)
        print(f"  [{'PASS' if good else 'FAIL'}] bank_rule_session.ps1's cap group is wired as the rules say" + ("" if good else f"  -- {[(n, d) for n, ok, d in wired if not ok]}"))
        failures += 0 if good else 1
        slips = {
            "the probe is given a cap typed in place of the gateway's number": script_text.replace("'--cap-mb', \"$capMbText\"", "'--cap-mb', \"53\""),
            "the probe is told a holder the lease was not taken under": script_text.replace("'--holder', 'cursor'", "'--holder', 'someone'"),
            "the lease is taken under another agent than the probe's holder": script_text.replace("acquire --agent cursor", "acquire --agent other"),
            "the gateway is started on a different variable than the probe's": script_text.replace('$env:ZETHUS_TEXT_CACHE_MB = "$capMbText"', '$env:ZETHUS_TEXT_CACHE_MB = "$capMbOther"'),
            "the A/B judge is read only after the cap group": script_text.replace('bank_rule_check.py" --legs', 'bank_rule_check_first.py" --legs', 1),
            "the judge is not given the session before (the first read)": script_text.replace(" @priorArgs --receipts-dir", " --receipts-dir", 1),
            "a rerun is denied the cap group": script_text.replace(" -and -not $PriorLegs)", ")", 1),
            "the worker's residue is not read before a judged leg": script_text.replace(".roles.worker.dedicated_mb -gt $MaxWorkerMb", ".roles.worker.dedicated_mb -gt 99999", 1),
            "the worker gate is not tied to a parameter": script_text.replace("[double]$MaxWorkerMb = 400", "[double]$MaxWorkerMb = 4000", 1),
            "the receipts' directory is not handed over": script_text.replace("'--receipts-from',", "'--receipts-dir',", 1),
            "-PriorLegs is one string again (a second session before is not read)": script_text.replace("[string[]]$PriorLegs = @(),", "[string]$PriorLegs = \"\",", 1),
            "only the first session of -PriorLegs is handed to the judge": script_text.replace("foreach ($earlier in $PriorLegs) { $priorArgs += @('--prior', $earlier) }", "$priorArgs += @('--prior', @($PriorLegs)[0])", 1),
            "a session of -PriorLegs that is not a file is not refused": script_text.replace("if (-not (Test-Path -LiteralPath $sessionFile))", "if ($false)", 1),
            "several sessions before are read without each naming its frame counts": script_text.replace("@($PriorLegs).Count -gt 1 -and (", "@($PriorLegs).Count -gt 99 -and (", 1),
            "a frame count a named session is read at that this session runs itself is not refused": script_text.replace("@($namedFrames | Where-Object { @($Frames) -contains $_ })", "@($TakeFromPrior | Where-Object { @($Frames) -contains $_ })", 1),
            "a frame list bound as one number is not refused": script_text.replace("[int]$_ -ge 10000", "[int]$_ -ge 10000000000", 1),
            "the poll gauge is never set for the core": script_text.replace("$env:ZETHUS_POLL_GAUGE = $gaugeDir", "$unused = $gaugeDir", 1),
            "the poll gauge stays in the session's environment after the core starts": script_text.replace("Remove-Item Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue", "$unused = 0", 1),
            "a job's record does not name its gauge file": script_text.replace("poll_gauge = @($gaugeFiles); ", "", 1),
            "a stale core is accepted although a changed input is not named": script_text.replace("$changedInputs.Count -gt 0 -and $unnamedInputs.Count -eq 0", "$changedInputs.Count -gt 0", 1),
            "a stale core is accepted and the names are not recorded": script_text.replace("core_stale_accepted = @($staleAccepted); ", "", 1),
            "the accepted names are never compared with the changed inputs": script_text.replace("$AcceptStaleInputs -notcontains $_", "$true", 1),
        }
        for name, mutated in slips.items():
            moved = mutated != script_text
            caught = moved and not all(ok for _n, ok, _d in session_wiring(mutated))
            print(f"  [{'PASS' if caught else 'FAIL'}] session wiring: {name} is caught" + ("" if moved else "  (the mutation did not apply)"))
            failures += 0 if caught else 1

    # the core's poll gauge (Z-267 F1): read, never judged
    import tempfile

    def gauge_fixture(max_gap_ms: float, cancel: dict | None = None) -> dict:
        """A gauge shaped as poll_gauge.hpp writes one."""
        body = {"polls": 6120, "job_ms": 41200.0, "max_gap_ms": max_gap_ms,
                "by_phase": {"denoise": {"polls": 5000, "max_gap_ms": max_gap_ms}, "start": {"polls": 3, "max_gap_ms": 12.5}},
                "between_places": [{"from": "the top of a block", "to": "the top of a block", "count": 5000, "max_ms": max_gap_ms, "mean_ms": 7.0}],
                "longest": [{"gap_ms": max_gap_ms, "from": "the top of a block", "to": "the top of a block", "phase": "denoise", "steps_done": 9, "in_step_ms": 1200.5, "at_ms": 70000.0}]}
        if cancel:
            body["cancel"] = cancel
        return body
    hostile = gauge_fixture(31000.0, {"seen_at_ms": 106520.0, "site": "the top of a block", "teardown_ms": 1251.8})

    def m_hostile_gauge(jobs):
        one(jobs, "rule", 481)["gauge"] = {"file": "poll_gauge_0003.json", "doc": copy.deepcopy(hostile)}
    run("a poll gauge that reads a 31 s stretch without an ask changes no verdict (it is read, never judged)", None, mutate=m_hostile_gauge)

    gauged = copy.deepcopy(clean_jobs)
    m_hostile_gauge(gauged)
    shown = gauge_lines(gauged)
    mine = [x for x in shown if x.startswith("[FINDING] rule_481:")]
    good = (len(shown) == len(gauged) and len(mine) == 1 and sum("no poll gauge" in x for x in shown) == len(gauged) - 1
            and all(part in mine[0] for part in ("31,000.0 ms", '"the top of a block"', "phase denoise", "9 steps done", "106,520.0 ms in", "1,251.8 ms more to end")))
    print(f"  [{'PASS' if good else 'FAIL'}] the gauge's readings name the longest stretch, its two places, its phase and step, the cancel's place and the teardown; a job without a gauge says so" + ("" if good else f"  -- {mine}"))
    failures += 0 if good else 1
    rows = gauge_report(gauged)
    good = len(rows) == len(gauged) and any(r.get("job") == "rule_481" and r.get("max_gap_ms") == 31000.0 and r.get("cancel", {}).get("site") == "the top of a block" for r in rows) and all("why" in r for r in rows if r["job"] != "rule_481")
    print(f"  [{'PASS' if good else 'FAIL'}] the receipt's gauge rows hold the numbers, or why there are none" + ("" if good else f"  -- {rows[:2]}"))
    failures += 0 if good else 1
    good = any(r.get("job") == "rule_481" and r.get("frames") == 481 and r.get("over_long_clip_stretch_ms") == {"denoise": 31000.0} for r in rows)
    print(f"  [{'PASS' if good else 'FAIL'}] the receipt's row for a long clip names the phases over 5 s and their figures" + ("" if good else f"  -- {[r for r in rows if r.get('job') == 'rule_481']}"))
    failures += 0 if good else 1

    # a long clip's stretch over 5 s in any phase is a FINDING (Argon msg-170 section 2): never a PASS, no verdict turns on it, a stretch of exactly 5 s is within the rule
    def two_phase_gauge(cold_ms: float, denoise_ms: float) -> dict:
        g = gauge_fixture(max(cold_ms, denoise_ms))
        g["by_phase"] = {"cold_load": {"polls": 1, "max_gap_ms": cold_ms}, "denoise": {"polls": 5000, "max_gap_ms": denoise_ms}}
        g["longest"][0]["phase"] = "cold_load" if cold_ms >= denoise_ms else "denoise"
        return g

    def long_job(frames: int, doc: dict) -> dict:
        return {"id": f"j{frames}", "frames": frames, "gauge": {"file": "poll_gauge_0001.json", "doc": doc}}

    no_phase_table = two_phase_gauge(7000.0, 100.0)
    del no_phase_table["by_phase"]
    for what, job, expected in [
        ("a job of 481 frames whose cold load went 6,778.9 ms without a poll reads a FINDING that names the cold load and not the denoise",
         long_job(481, two_phase_gauge(6778.9, 1568.8)), lambda x: x.startswith("[FINDING] j481:") and "cold_load 6,778.9 ms is over the 5 s" in x and "denoise 1,568.8 ms is over" not in x),
        ("the same gauge on a job of 241 frames reads [READ]: the 5 s stretch is a long clip's rule", long_job(241, two_phase_gauge(6778.9, 1568.8)),
         lambda x: x.startswith("[READ] j241:") and "FINDING" not in x),
        ("a job of 242 frames, the first over the line, is held to the 5 s", long_job(242, two_phase_gauge(5000.1, 100.0)), lambda x: x.startswith("[FINDING] j242:")),
        ("a job of 721 frames within 5 s in every phase reads [READ], never a pass", long_job(721, two_phase_gauge(4999.9, 1568.8)),
         lambda x: x.startswith("[READ] j721:") and "FINDING" not in x),
        ("a stretch of exactly 5,000 ms is within the rule", long_job(721, two_phase_gauge(5000.0, 100.0)), lambda x: x.startswith("[READ] j721:")),
        ("a gauge with no phase table still answers for its longest stretch (under the phase of its longest row)", long_job(721, no_phase_table),
         lambda x: x.startswith("[FINDING] j721:") and "cold_load 7,000.0 ms is over the 5 s" in x),
    ]:
        shown_one = gauge_lines([job])
        good = len(shown_one) == 1 and bool(expected(shown_one[0])) and not shown_one[0].startswith("[PASS]")
        print(f"  [{'PASS' if good else 'FAIL'}] gauge lines: {what}" + ("" if good else f"  -- {shown_one}"))
        failures += 0 if good else 1

    # the tally sentence (Argon msg-161): the [PASS] lines a read prints are the gate checks that passed and the Z-197 read checks that passed, counted off the lists the lines are printed from
    t_checks, _t_report = judge(copy.deepcopy(clean_jobs), copy.deepcopy(clean_ledgers), clean_cores, GEOMETRY, DEFAULT_CAP_MB, HEADROOM_PIN_MB, rule_plan, REQUIRED_FRAMES)
    t_z, _t_summary = z197_read(copy.deepcopy(clean_jobs))
    printed = sum(1 for x in check_lines(t_checks) + check_lines(t_z) if x.lstrip().startswith("[PASS]"))
    t = tally(t_checks, t_z)
    sentence = tally_sentence(t)
    good = (printed > 0 and t["pass_lines"] == printed and t["gate_checks_passed"] + t["z197_checks_passed"] == printed and t["gate_checks_asked"] == len(t_checks) and t["z197_checks_asked"] == len(t_z)
            and all(f"{n:,}" in sentence for n in (t["pass_lines"], t["gate_checks_passed"], t["gate_checks_asked"], t["z197_checks_passed"], t["z197_checks_asked"])))
    print(f"  [{'PASS' if good else 'FAIL'}] the tally counts the [PASS] lines a read prints: gate checks passed plus Z-197 read checks passed" + ("" if good else f"  -- {t}, printed {printed}"))
    failures += 0 if good else 1
    t_bad = tally([(n, ok and i != 0, d) for i, (n, ok, d) in enumerate(t_checks)], t_z)
    good = t["gate_checks_passed"] == len(t_checks) and t_bad["pass_lines"] == t["pass_lines"] - 1 and t_bad["gate_checks_asked"] == t["gate_checks_asked"]
    print(f"  [{'PASS' if good else 'FAIL'}] a check that fails takes one off the tally and none off the count asked" + ("" if good else f"  -- {t_bad} against {t}"))
    failures += 0 if good else 1

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "poll_gauge_0001.json").write_text(json.dumps(gauge_fixture(12.0)), encoding="utf-8")
        (folder / "poll_gauge_0002.json").write_text("{not json", encoding="utf-8")
        (folder / "poll_gauge_0003.json").write_text("[1, 2]", encoding="utf-8")
        named = lambda *files: {"poll_gauge": list(files), "poll_gauge_dir": str(folder)}  # noqa: E731
        cases = [
            ("a gauge file is read", named("poll_gauge_0001.json"), {"poll_gauge_on": True}, lambda r: r.get("file") == "poll_gauge_0001.json" and r["doc"]["polls"] == 6120),
            ("a file named as one bare string is read", {"poll_gauge": "poll_gauge_0001.json", "poll_gauge_dir": str(folder)}, {"poll_gauge_on": True}, lambda r: "doc" in r),
            ("a file that is gone is a reading, not a crash", named("poll_gauge_0009.json"), {"poll_gauge_on": True}, lambda r: "doc" not in r and "cannot be read" in r["why"]),
            ("a file that is not JSON is a reading, not a crash", named("poll_gauge_0002.json"), {"poll_gauge_on": True}, lambda r: "doc" not in r and "cannot be read" in r["why"]),
            ("a file that is JSON and not a gauge is a reading, not a crash", named("poll_gauge_0003.json"), {"poll_gauge_on": True}, lambda r: "doc" not in r and "not a poll gauge" in r["why"]),
            ("a job with no file named says the core wrote none", named(), {"poll_gauge_on": True}, lambda r: "doc" not in r and "no gauge file" in r["why"]),
            ("a session that ran without the gauge says so", named("poll_gauge_0001.json"), {}, lambda r: "doc" not in r and "without the poll gauge" in r["why"]),
        ]
        for what, rec, legs_doc, expected in cases:
            try:
                good = bool(expected(_read_gauge(rec, legs_doc)))
            except Exception as err:  # noqa: BLE001 - the reader must never raise
                good = False
                what += f"  -- raised {type(err).__name__}: {err}"
            print(f"  [{'PASS' if good else 'FAIL'}] gauge reader: {what}")
            failures += 0 if good else 1

    header = ROOT / "native" / "core" / "include" / "zethus" / "core" / GAUGE_WRITER
    if header.is_file():
        written = set(re.findall(r'\.key\("(\w+)"\)', header.read_text(encoding="utf-8")))
        fixture_keys = set(hostile) | set(hostile["cancel"]) | set(hostile["between_places"][0]) | set(hostile["longest"][0])
        good = set(GAUGE_FIELDS) <= written and fixture_keys <= written
        print(f"  [{'PASS' if good else 'FAIL'}] every field the gauge reader reads, and every field its fixture holds, is one {GAUGE_WRITER} writes"
              + ("" if good else f"  -- missing from the writer: {sorted((set(GAUGE_FIELDS) | fixture_keys) - written)}"))
    else:
        good = False
        print(f"  [FAIL] {GAUGE_WRITER} is not where the check looks ({header})")
    failures += 0 if good else 1

    # a rerun (Argon msg-152): the rule arm's warm-up, its 17- and 481-frame completions and its cancel come from a second session (a core, a gateway and ledgers of its own); the shipped
    # arm and the rule arm's 241 and 601 from the session before, which ran the same geometry on the same cap
    rerun_core = 4444
    in_rerun = lambda j: j["arm"] == "rule" and (j["kind"] in ("warmup", "cancel") or j["frames"] in (17, 481))  # noqa: E731

    def two_sessions():
        every = copy.deepcopy(clean_jobs)
        rerun_jobs = [j for j in copy.deepcopy(clean_jobs) if in_rerun(j)]
        for j in rerun_jobs:
            j["session"] = "rerun"
            j["receipt"]["core_vram"]["pid"] = rerun_core
        for j in every:
            j["session"] = "prior"
        return ({"jobs": rerun_jobs, "cores": {"shipped": None, "rule": rerun_core}, "ledgers": _synthetic_ledgers(rerun_core, [j["id"] for j in rerun_jobs]),
                 "geometry": dict(GEOMETRY), "cap_mb": DEFAULT_CAP_MB},
                {"jobs": every, "cores": dict(clean_cores), "ledgers": copy.deepcopy(clean_ledgers), "geometry": dict(GEOMETRY), "cap_mb": DEFAULT_CAP_MB})

    def run_merged(what: str, expect_fail: str | None, mutate=None, take=(241, 601)) -> None:
        nonlocal failures
        rerun, prior = two_sessions()
        if mutate:
            mutate(rerun, prior)
        jobs, cores, ledgers, merge_checks = merge_sessions(rerun, prior, take)
        checks, _report = judge(jobs, ledgers, cores, GEOMETRY, DEFAULT_CAP_MB, HEADROOM_PIN_MB)
        failed = [n for n, ok, _d in merge_checks + checks if not ok]
        good = (not failed) if expect_fail is None else any(expect_fail in n for n in failed)
        print(f"  [{'PASS' if good else 'FAIL'}] rerun: {what}" + ("" if good else f"  -- failed checks: {failed[:4]}"))
        failures += 0 if good else 1

    rerun0, prior0 = two_sessions()
    merged_jobs, _c, _l, _m = merge_sessions(rerun0, prior0, (241, 601))
    picked = sorted((j["session"], j["id"]) for j in merged_jobs)
    wanted_ids = sorted([("prior", i) for i in ("shipped_warm1", "shipped_17", "shipped_241", "shipped_481", "shipped_601", "rule_241", "rule_601")]
                        + [("rerun", i) for i in ("rule_warm1", "rule_17", "rule_481", "rule_17_cancel")])
    print(f"  [{'PASS' if picked == wanted_ids else 'FAIL'}] rerun: the read takes the shipped arm and the rule arm's 241 and 601 from the session before and the rule arm's warm-up, 17, 481 and cancel "
          "from the rerun, and drops the session before's own copies of those" + ("" if picked == wanted_ids else f"  -- {picked}"))
    failures += 0 if picked == wanted_ids else 1
    run_merged("a rerun that takes the shipped arm and the 241- and 601-frame rule jobs from the session before passes every check", None)

    def m_prior_on_rerun_core(rerun, prior):
        next(j for j in prior["jobs"] if j["arm"] == "rule" and j["frames"] == 241)["receipt"]["core_vram"]["pid"] = rerun_core
    run_merged("a rule job of the session before that names the rerun's core is caught", "every rule-arm job ran on the one core process", m_prior_on_rerun_core)

    def m_rerun_on_prior_core(rerun, prior):
        next(j for j in rerun["jobs"] if j["frames"] == 481)["receipt"]["core_vram"]["pid"] = clean_cores["rule"]
    run_merged("a rerun job that names the session before's core is caught", "every rule-arm job ran on the one core process", m_rerun_on_prior_core)

    def m_rerun_ledgers(rerun, prior):
        for e in rerun["ledgers"]:
            e["core_pid"] = clean_cores["rule"]
    run_merged("ledgers the rerun read for the session before's core are caught", "rule arm: the session read who holds the card", m_rerun_ledgers)

    def m_rerun_residue(rerun, prior):
        # window 2's own read: the warm-up was a text-cache miss, so the worker held 3,543 MB before the rerun's 17- and 481-frame jobs
        rerun["ledgers"] = _synthetic_ledgers(rerun_core, [j["id"] for j in rerun["jobs"]], {"before_rule_17": 3543.0, "before_rule_481": 3543.0})
    run_merged("a rerun whose worker held 3,543 MB before its 17- and 481-frame jobs (window 2's own read) is caught", "rule arm: the Python worker held", m_rerun_residue)

    def m_prior_residue(rerun, prior):
        prior["ledgers"] = [e for arm in ARMS for e in _synthetic_ledgers(clean_cores[arm], [j["id"] for j in prior["jobs"] if j["arm"] == arm],
                                                                           {"before_rule_601": 3543.0})]
    run_merged("a session before whose worker held 3,543 MB before its 601-frame job is caught too", "rule arm: the Python worker held", m_prior_residue)

    detail = ""
    rerun_r, prior_r = two_sessions()
    m_rerun_residue(rerun_r, prior_r)
    jobs_r, cores_r, ledgers_r, _mc = merge_sessions(rerun_r, prior_r, (241, 601))
    for n_, ok_, d_ in judge(jobs_r, ledgers_r, cores_r, GEOMETRY, DEFAULT_CAP_MB, HEADROOM_PIN_MB)[0]:
        if "the Python worker held" in n_ and n_.startswith("rule arm"):
            detail = d_
    named_ok = "rule_17 (rerun session)" in detail and "rule_481 (rerun session)" in detail and "3543.0 MB" in detail
    print(f"  [{'PASS' if named_ok else 'FAIL'}] rerun: the worker line names the jobs and the session it found the residue in" + ("" if named_ok else f"  -- {detail!r}"))
    failures += 0 if named_ok else 1

    def m_prior_ledgers(rerun, prior):
        prior["ledgers"] = [e for e in prior["ledgers"] if e.get("label") != "after_rule_601"]
    run_merged("a missing reading in the session before's ledgers is caught", "rule arm: the session read who holds the card", m_prior_ledgers)

    def m_prior_ledgers_all(rerun, prior):
        prior["ledgers"] = []
    run_merged("a session before that has no ledgers at all is caught (the shipped arm's readings are its)", "shipped arm: the session read who holds the card", m_prior_ledgers_all)
    run_merged("a frame count taken from the session before that the rerun ran again is caught", "taken from the session before", take=(241, 481, 601))
    run_merged("a frame count the session before never ran is caught", "taken from the session before", take=(241, 321, 601))
    run_merged("a rerun that leaves 601 frames to nobody is caught", "ran the frame counts the row names", take=(241,))

    def m_geometry_prior(rerun, prior):
        prior["geometry"] = {**GEOMETRY, "resolution": "640x640"}
    run_merged("a session before on another size is caught", "ran the same geometry", m_geometry_prior)

    def m_cap_prior(rerun, prior):
        prior["cap_mb"] = 21280.0
    run_merged("a session before on another cap is caught", "ran the same geometry", m_cap_prior)

    def m_no_shipped(rerun, prior):
        prior["jobs"] = [j for j in prior["jobs"] if j["arm"] != "shipped"]
    run_merged("a pair of sessions with no shipped arm in either is caught", "every arm is in one session or the other", m_no_shipped)

    def m_first_window_481(rerun, prior):
        rerun["jobs"] = [j for j in rerun["jobs"] if not (j["kind"] == "completion" and j["frames"] == 481)]
        old = next(j for j in prior["jobs"] if j["arm"] == "rule" and j["frames"] == 481)["receipt"]["result"]
        old.update({"resident_budget_mb": 10363, "blocks_resident": 28, "vram_resident_blocks_mb": round(28 * BLOCK_MB, 1)})
        old["bank_plan"].update({"blocks": 28, "budget_mb": 10363})
    run_merged("the first window's 481-frame job (the 28-block plan) taken in the rerun's place is caught by a tree whose rule says 27", "rule 481 frames [prior session]: the bank ran at the arm's budget",
               m_first_window_481, take=(241, 481, 601))

    def m_rerun_old_plan(rerun, prior):
        old = next(j for j in rerun["jobs"] if j["kind"] == "completion" and j["frames"] == 481)["receipt"]["result"]
        old.update({"resident_budget_mb": 10363, "blocks_resident": 28, "vram_resident_blocks_mb": round(28 * BLOCK_MB, 1)})
        old["bank_plan"].update({"blocks": 28, "budget_mb": 10363})
    run_merged("a rerun whose 481-frame job ran the old 28-block plan is caught", "rule 481 frames [rerun session]: the bank ran at the arm's budget", m_rerun_old_plan)

    job_lines = [n for n, _ok, _d in judge(merged_jobs, _l, _c, GEOMETRY, DEFAULT_CAP_MB, HEADROOM_PIN_MB)[0] if "completed on the hybrid route" in n]
    named = bool(job_lines) and all("session]" in n for n in job_lines) and any("[rerun session]" in n for n in job_lines) and any("[prior session]" in n for n in job_lines)
    print(f"  [{'PASS' if named else 'FAIL'}] rerun: every line about a job names the session it came from (msg-153 2(b))" + ("" if named else f"  -- {job_lines[:3]}"))
    failures += 0 if named else 1

    # a second rerun (Argon msg-156, window 2a-bis): THREE sessions. The first ran everything, its own 481-frame job at the plan the rule has since left (28 blocks); the second ran the rule arm's
    # warm-up, its 481-frame completion at this tree's plan and a cancel at 481 frames that came late (window 2's 29.9 s); the last ran the warm-up, the 17-frame completion and the 17-frame
    # cancel. The shipped arm and the rule arm's 241 and 601 are read from the first session, the 481 from the second, the rest from the last: each session names its own frame counts.
    second_core, last_core = 5555, 6666
    in_last = lambda j: j["arm"] == "rule" and (j["kind"] in ("warmup", "cancel") or j["frames"] == 17)  # noqa: E731

    def three_sessions():
        first = copy.deepcopy(clean_jobs)
        for j in first:
            j["session"] = "prior"
        old = next(j for j in first if j["arm"] == "rule" and j["frames"] == 481 and j["kind"] == "completion")["receipt"]["result"]
        old.update({"resident_budget_mb": 10363, "blocks_resident": 28, "vram_resident_blocks_mb": round(28 * BLOCK_MB, 1)})
        old["bank_plan"].update({"blocks": 28, "budget_mb": 10363})
        second = [j for j in copy.deepcopy(clean_jobs) if j["arm"] == "rule" and (j["kind"] == "warmup" or (j["kind"] == "completion" and j["frames"] == 481))]
        slow = copy.deepcopy(next(j for j in clean_jobs if j["kind"] == "cancel"))
        slow.update({"id": "rule_481_cancel", "frames": 481})
        slow["receipt"].update({"job_id": "job_rule_481_cancel", "cancel_latency_ms": 29900.0})
        second.append(slow)
        for j in second:
            j["session"] = "prior2"
            j["receipt"]["core_vram"]["pid"] = second_core
        last = [j for j in copy.deepcopy(clean_jobs) if in_last(j)]
        for j in last:
            j["session"] = "rerun"
            j["receipt"]["core_vram"]["pid"] = last_core
        return ({"jobs": last, "cores": {"shipped": None, "rule": last_core}, "ledgers": _synthetic_ledgers(last_core, [j["id"] for j in last]), "geometry": dict(GEOMETRY), "cap_mb": DEFAULT_CAP_MB},
                {"session": "prior", "jobs": first, "cores": dict(clean_cores), "ledgers": copy.deepcopy(clean_ledgers), "geometry": dict(GEOMETRY), "cap_mb": DEFAULT_CAP_MB, "take": [241, 601]},
                {"session": "prior2", "jobs": second, "cores": {"shipped": None, "rule": second_core}, "ledgers": _synthetic_ledgers(second_core, [j["id"] for j in second]),
                 "geometry": dict(GEOMETRY), "cap_mb": DEFAULT_CAP_MB, "take": [481]})

    def run_three(what: str, expect_fail: str | None, mutate=None) -> None:
        nonlocal failures
        last, first, second = three_sessions()
        if mutate:
            mutate(last, first, second)
        jobs, cores, ledgers, merge_checks = merge_sessions(last, [first, second])
        checks, _report = judge(jobs, ledgers, cores, GEOMETRY, DEFAULT_CAP_MB, HEADROOM_PIN_MB)
        failed = [n for n, ok, _d in merge_checks + checks if not ok]
        good = (not failed) if expect_fail is None else any(expect_fail in n for n in failed)
        print(f"  [{'PASS' if good else 'FAIL'}] second rerun: {what}" + ("" if good else f"  -- failed checks: {failed[:4]}"))
        failures += 0 if good else 1

    last0, first0, second0 = three_sessions()
    three_jobs, three_cores, _tl, _tm = merge_sessions(last0, [first0, second0])
    picked3 = sorted((j["session"], j["id"]) for j in three_jobs)
    wanted3 = sorted([("prior", i) for i in ("shipped_warm1", "shipped_17", "shipped_241", "shipped_481", "shipped_601", "rule_241", "rule_601")] + [("prior2", "rule_481")]
                     + [("rerun", i) for i in ("rule_warm1", "rule_17", "rule_17_cancel")])
    print(f"  [{'PASS' if picked3 == wanted3 else 'FAIL'}] second rerun: the read takes the shipped arm and the rule arm's 241 and 601 from the first session, the 481 from the second and the warm-up, "
          "17 and cancel from the last, and drops the first's own 481 (the old plan), the second's warm-up and its 481-frame cancel" + ("" if picked3 == wanted3 else f"  -- {picked3}"))
    failures += 0 if picked3 == wanted3 else 1
    cores_ok = three_cores["rule"] == {"prior": clean_cores["rule"], "prior2": second_core, "rerun": last_core} and three_cores["shipped"] == {"prior": clean_cores["shipped"]}
    print(f"  [{'PASS' if cores_ok else 'FAIL'}] second rerun: each session keeps its own core (the first's, the second's and the last's, one process each)" + ("" if cores_ok else f"  -- {three_cores}"))
    failures += 0 if cores_ok else 1
    run_three("three sessions that name their own frame counts pass every check (the second's own 481-frame cancel, 29.9 s late, is not taken, and the first's old-plan 481 is not read)", None)

    def m_two_named(last, first, second):
        first["take"] = [241, 481, 601]
    run_three("a frame count named for two sessions is caught", "none is named for two sessions", m_two_named)

    def m_old_481(last, first, second):
        first["take"] = [241, 481, 601]
        second["take"] = []
    run_three("the first session's 481-frame job (the 28-block plan) read in the second's place is caught by a tree whose rule says 27", "rule 481 frames [prior session]: the bank ran at the arm's budget", m_old_481)

    def m_never_ran(last, first, second):
        second["take"] = [481, 321]
    run_three("a frame count a session is named for that it never ran is caught", "taken from a session before", m_never_ran)

    def m_ran_again(last, first, second):
        first["take"] = [17, 241, 601]
    run_three("a frame count the last session ran again, named for an earlier one, is caught", "taken from a session before", m_ran_again)

    def m_second_on_first_core(last, first, second):
        next(j for j in second["jobs"] if j["kind"] == "completion")["receipt"]["core_vram"]["pid"] = clean_cores["rule"]
    run_three("a job of the second session that names the first session's core is caught", "every rule-arm job ran on the one core process", m_second_on_first_core)

    def m_last_on_second_core(last, first, second):
        next(j for j in last["jobs"] if j["kind"] == "completion")["receipt"]["core_vram"]["pid"] = second_core
    run_three("a job of the last session that names the second session's core is caught", "every rule-arm job ran on the one core process", m_last_on_second_core)

    def m_second_ledgers_core(last, first, second):
        for e in second["ledgers"]:
            e["core_pid"] = clean_cores["rule"]
    run_three("ledgers the second session read for the first session's core are caught", "rule arm: the session read who holds the card", m_second_ledgers_core)

    def m_second_missing(last, first, second):
        second["ledgers"] = [e for e in second["ledgers"] if e.get("label") != "after_rule_481"]
    run_three("a missing reading in the second session's ledgers is caught", "rule arm: the session read who holds the card", m_second_missing)

    def m_second_residue(last, first, second):
        second["ledgers"] = _synthetic_ledgers(second_core, [j["id"] for j in second["jobs"]], {"before_rule_481": 3543.0})
    run_three("a second session whose worker held 3,543 MB before its 481-frame job is caught", "rule arm: the Python worker held", m_second_residue)

    detail3 = ""
    last_r, first_r, second_r = three_sessions()
    m_second_residue(last_r, first_r, second_r)
    jobs_r3, cores_r3, ledgers_r3, _mc3 = merge_sessions(last_r, [first_r, second_r])
    for n_, ok_, d_ in judge(jobs_r3, ledgers_r3, cores_r3, GEOMETRY, DEFAULT_CAP_MB, HEADROOM_PIN_MB)[0]:
        if "the Python worker held" in n_ and n_.startswith("rule arm"):
            detail3 = d_
    named3 = "rule_481 (prior2 session)" in detail3 and "3543.0 MB" in detail3
    print(f"  [{'PASS' if named3 else 'FAIL'}] second rerun: the worker line names the job and the session (prior2) it found the residue in" + ("" if named3 else f"  -- {detail3!r}"))
    failures += 0 if named3 else 1

    def m_shipped_twice(last, first, second):
        again = copy.deepcopy(next(j for j in first["jobs"] if j["arm"] == "shipped" and j["frames"] == 17 and j["kind"] == "completion"))
        again["session"] = "prior2"
        second["jobs"].append(again)
    run_three("a shipped arm that two of the sessions before both carry is caught", "read whole from exactly one of the sessions before", m_shipped_twice)

    def m_no_shipped3(last, first, second):
        first["jobs"] = [j for j in first["jobs"] if j["arm"] != "shipped"]
    run_three("three sessions with no shipped arm in any is caught", "every arm is in one of the sessions", m_no_shipped3)

    def m_geometry_second(last, first, second):
        second["geometry"] = {**GEOMETRY, "resolution": "640x640"}
    run_three("a second session on another size is caught", "ran the same geometry", m_geometry_second)

    def m_cap_second(last, first, second):
        second["cap_mb"] = 21280.0
    run_three("a second session on another cap is caught", "ran the same geometry", m_cap_second)

    def m_no_481(last, first, second):
        second["take"] = []
    run_three("a read that names the 481-frame completion for nobody is caught", "ran the frame counts the row names", m_no_481)

    one_dict = merge_sessions(rerun0, prior0, (241, 601))
    one_list = merge_sessions(rerun0, [{**prior0, "take": [241, 601]}])
    same_read = [(n, ok, d) for n, ok, d in one_dict[3]] == [(n, ok, d) for n, ok, d in one_list[3]] and [(j["session"], j["id"]) for j in one_dict[0]] == [(j["session"], j["id"]) for j in one_list[0]]
    print(f"  [{'PASS' if same_read else 'FAIL'}] second rerun: one session before given as a list is the two-session read, line for line")
    failures += 0 if same_read else 1
    parsed_entries = [prior_entry("first\\legs.json=241,601"), prior_entry("first\\legs.json"), prior_entry("first\\legs.json="), prior_entry("a=b\\legs.json"), prior_entry("s:\\x\\y.json=481")]
    wanted_entries = [(Path("first\\legs.json"), [241, 601]), (Path("first\\legs.json"), None), (Path("first\\legs.json"), []), (Path("a=b\\legs.json"), None), (Path("s:\\x\\y.json"), [481])]
    print(f"  [{'PASS' if parsed_entries == wanted_entries else 'FAIL'}] second rerun: --prior path=frames names a session and its frame counts, and an equals sign that is not followed by frame counts stays in the path"
          + ("" if parsed_entries == wanted_entries else f"  -- {parsed_entries}"))
    failures += 0 if parsed_entries == wanted_entries else 1

    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------------- the command
def check_lines(checks: list[tuple[str, bool, str]]) -> list[str]:
    """The lines a read prints for a list of checks, one each: `  [PASS] name  -- detail`."""
    return [f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else "") for name, ok, detail in checks]


def tally(checks: list[tuple[str, bool, str]], z_checks: list[tuple[str, bool, str]]) -> dict:
    """How many `[PASS]` lines a read prints and where they come from (Argon msg-161): the gate checks that passed and the Z-197 read checks that passed, counted off the two lists the lines are
    printed from (check_lines). The `[VERDICT: ...]` and `[Z-197 READ: ...]` lines are verdicts, not checks, and are not counted."""
    gate = sum(1 for _n, ok, _d in checks if ok)
    z197 = sum(1 for _n, ok, _d in z_checks if ok)
    return {"pass_lines": gate + z197, "gate_checks_passed": gate, "gate_checks_asked": len(checks), "z197_checks_passed": z197, "z197_checks_asked": len(z_checks)}


def tally_sentence(t: dict) -> str:
    return (f"tally: {t['pass_lines']:,} [PASS] lines printed above = {t['gate_checks_passed']:,} of the {t['gate_checks_asked']:,} gate checks + {t['z197_checks_passed']:,} of the "
            f"{t['z197_checks_asked']:,} Z-197 read checks (the [VERDICT: ...] and [Z-197 READ: ...] lines are verdicts, not checks, and are not counted)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", type=Path, help="legs.json written by bank_rule_session.ps1: the cores, the geometry, the ledgers and, for every job, its arm, frames and receipt")
    ap.add_argument("--prior", action="append",
                    help="a rerun: the legs.json of the session before, whose shipped arm and whose rule-arm jobs at --take-from-prior's frame counts are read with this session's own; given more than once "
                         "for a second rerun, the sessions in the order they ran (tagged prior, prior2, ...), each with its own frame counts after an equals sign: first\\legs.json=241,601")
    ap.add_argument("--take-from-prior", default="", help="the one-session form: the frame counts whose rule-arm completions come from --prior (comma-separated), ones the rerun did not run: the geometries "
                                                         "its rule change did not move; with several --prior the counts go on each (--prior path=241,601)")
    ap.add_argument("--receipts-from", type=Path, help="where a receipt is looked for by file name when its recorded path is gone (the tree that wrote it was taken down)")
    ap.add_argument("--cap-mb", type=float, default=DEFAULT_CAP_MB, help="the dedicated-memory cap (default %(default)s)")
    ap.add_argument("--headroom-mb", type=float, default=HEADROOM_PIN_MB, help="the least headroom a rule-arm job may leave (default %(default)s)")
    ap.add_argument("--receipts-dir", type=Path, help="where the check's own receipt goes (default: outputs/receipts of the tree this file is in)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_z330_bank_rule_ab_<verdict>.json")
    ap.add_argument("--self-test", action="store_true", help="synthetic receipts, core logs and ledgers: the clean set passes, each fault is caught")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.legs:
        ap.error("--legs is needed (or --self-test)")
    doc = load_json(args.legs)
    pid_of = lambda d: {arm: int((d.get("cores") or {}).get(arm, {}).get("pid") or 0) or None for arm in ARMS}  # noqa: E731
    geometry_of = lambda d: {k: (d.get("geometry") if isinstance(d.get("geometry"), dict) else {}).get(k, GEOMETRY[k]) for k in GEOMETRY}  # noqa: E731
    geometry = geometry_of(doc)
    logs: dict = {}
    sessions: dict = {}
    merge_checks: list[tuple[str, bool, str]] = []
    if args.prior:
        entries = [prior_entry(v) for v in args.prior]
        if len(entries) > 1 and (args.take_from_prior or any(f is None for _path, f in entries)):
            ap.error("with more than one --prior, name the frame counts read from each session on it (--prior first\\legs.json=241,601 --prior second\\legs.json=481; none is guessed from who ran it last), "
                     "and leave --take-from-prior out")
        if len(entries) == 1 and entries[0][1] is not None and args.take_from_prior:
            ap.error("the frame counts are named twice: on --prior and in --take-from-prior")
        listed = sorted({int(x) for x in re.split(r"[,\s]+", args.take_from_prior or "") if x})
        rerun_jobs, why = read_jobs(doc, logs, "rerun", args.receipts_from)
        earlier: list[dict] = []
        for index, (path, named) in enumerate(entries):
            prior_doc = load_json(path)
            prior_jobs, why_prior = ([], None) if why else read_jobs(prior_doc, logs, prior_tag(index), args.receipts_from)
            why = why or why_prior
            earlier.append({"session": prior_tag(index), "doc": prior_doc, "jobs": prior_jobs, "cores": pid_of(prior_doc), "ledgers": prior_doc.get("ledgers") or [],
                            "geometry": geometry_of(prior_doc), "cap_mb": prior_doc.get("cap_mb"), "take": named if named is not None else listed})
        if why:
            print(f"[FAIL] {why}")
            return 1
        rerun_session = {"jobs": rerun_jobs, "cores": pid_of(doc), "ledgers": doc.get("ledgers") or [], "geometry": geometry, "cap_mb": doc.get("cap_mb")}
        jobs, cores, ledgers, merge_checks = (merge_sessions(rerun_session, earlier[0], earlier[0]["take"]) if len(earlier) == 1 else merge_sessions(rerun_session, earlier))
        meta = lambda d: {k: d.get(k) for k in ("tag", "head", "main_head", "worktree")}  # noqa: E731
        take = sorted({f for p in earlier for f in p["take"]})
        sessions = {"rerun": meta(doc), **{p["session"]: meta(p["doc"]) for p in earlier},
                    "taken_from_prior": {"arms_whole": sorted({j["arm"] for j in jobs if j["session"] != "rerun"} - {j["arm"] for j in jobs if j["session"] == "rerun"}), "rule_frames": take,
                                         "rule_frames_by_session": {p["session"]: p["take"] for p in earlier},
                                         "jobs_by_session": {s: [j["id"] for j in jobs if j["session"] == s] for s in [p["session"] for p in earlier] + ["rerun"]}}}
    else:
        jobs, why = read_jobs(doc, logs, "", args.receipts_from)
        if why:
            print(f"[FAIL] {why}")
            return 1
        cores, ledgers = pid_of(doc), doc.get("ledgers") or []
    checks, report = judge(jobs, ledgers, cores, geometry, args.cap_mb, args.headroom_mb)
    checks = merge_checks + checks
    print()
    for line in check_lines(checks):
        print(line)
    print()
    sess = lambda x: f" [{x['session']} session]" if x.get("session") else ""  # noqa: E731
    for row in report["geometries"]:
        s, r = row.get("shipped") or {}, row.get("rule") or {}
        print(f"  {row['frames']:4d} frames | plan {row['plan']['blocks']} blocks / {row['plan']['budget_mb']} MB (tokens {row['plan']['tokens']}) | shipped{sess(s)}: {s.get('blocks')} blocks, "
              f"e2e {s.get('end_to_end_s')} s, headroom {s.get('headroom_min_mb')} MB, judged spill {s.get('judged_spill_mb')} MB, peak {s.get('core_peak_dedicated_mb')} MB | rule{sess(r)}: {r.get('blocks')} blocks, "
              f"e2e {r.get('end_to_end_s')} s, headroom {r.get('headroom_min_mb')} MB, judged spill {r.get('judged_spill_mb')} MB, peak {r.get('core_peak_dedicated_mb')} MB | "
              f"the rule buys {row.get('rule_buys_s')} s ({row.get('rule_buys_pct')} %)")
    print()
    print("  the core's poll gauge (Z-267 F1; read, never judged): how long each job went without asking whether it was cancelled, and where")
    for line in gauge_lines(jobs):
        print(f"  {line}")
    z_checks, z_summary = z197_read(jobs)
    print()
    print("  Z-197 read (its own verdict, off the same receipts; not part of the Z-330 gate): the staged text and the cache")
    for line in check_lines(z_checks):
        print(line)
    print(f"  [Z-197 READ: {z_summary['verdict']}] (the cap is not read here: probe_text_cache_sweep.py reads it with a small cap)")
    print()
    ref = report["references"]
    print(f"  references (not judged): the flat 15,273 MB bought {ref['flat_raise_buys_17_frames_s']} s at 17 frames (W5(b)); W7 at 601 frames: old path {ref['w7_end_to_end_s']['off_601']} s, "
          f"Z-320's release {ref['w7_end_to_end_s']['on_601']} s; at 481: {ref['w7_end_to_end_s']['off_481']} s and {ref['w7_end_to_end_s']['on_481']} s")
    d = report["desktop"]
    print(f"  the desktop, as {d['label']} names it: " + (", ".join(f"{t['process']} {t['dedicated_mb']:.0f} MB" for t in d["tenants"]) or "no other holder of 16 MB or more")
          + f" (all holders {d['total_dedicated_mb']} MB dedicated)")
    ok = all(ok for _n, ok, _d in checks)
    report.update({"schema": "zethus.bank-rule-ab/1", "created": datetime.now().isoformat(timespec="seconds"), "cap_mb": args.cap_mb, "headroom_pin_mb": args.headroom_mb,
                   "cores": cores, "geometry": geometry, "checks": [{"name": n, "ok": o, "detail": dt} for n, o, dt in checks], "verdict": "PASS" if ok else "FAIL",
                   "z197_read": z_summary, "tally": tally(checks, z_checks), "poll_gauge": gauge_report(jobs), **({"sessions": sessions} if sessions else {})})
    print(f"  {tally_sentence(report['tally'])}")
    if not args.no_receipt:
        out = args.receipts_dir or ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_z330_bank_rule_ab_{report['verdict'].lower()}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {report['verdict']}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
