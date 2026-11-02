"""CPU-only: the receipts of a Z-280 bank-cap A/B session, held to the row's gate (no GPU, no lease).

Z-280 raised the resident-bank cap from 10,500 MB to 15,273 MB (`56bed86`), the raise landed before its own A/B was read, and no bank-using family had been judged at it, so
the default went back to 10,500 (`f9ec188`, Argon msg-124 R6) and 15,273 stayed one environment variable away (ZETHUS_NATIVE_RESIDENT_BUDGET_MB). The figure returns only through
the row's own gate, which this file holds a session to (msg-124 section 2, msg-126 section 3):

    an A/B at the cell's geometry, on a bank-using family (the Z-251 cell banks nothing: Q6_K layers are not kept by the bank), with
      - headroom of at least +1,024 MB (the operating system's budget for the core's process less what it holds on the card, at its tightest sample: cell_check.memory_reading's
        headroom_min_mb, read from the core's own device-memory line, which samples at every phase boundary and after every denoise step),
      - judged spill 0.0 (cell_check.core_shared_judgement: the larger of the runner's 5 s counter and the core's own reading, less the 80 MB contract bound and the 256 MiB floor,
        a pass only at exactly 0.0),
      - and the session naming its desktop (gpu_ledger.py: who holds the card, by process, before and after every job; the budget Windows grants the core is what is left after them).

bank_cap_session.ps1 runs the Z-251 cell's frozen geometry (read from tools/baselines/ltx25_uncensored_short.json, rounded up to the core's multiple of 64) on the distilled int8
checkpoint through two gateways, one at the product default budget and one at the raised budget, a warm-up and the measured jobs in each, with the core's stderr kept and a ledger
at every job boundary. This holds what it leaves to:

    1. every job completed on the hybrid route with the runner's own verdict PASS, on the one core process, and they are one workload at the cell's geometry, no adapter;
    2. each arm's results name the budget the gateway sent, blocks_resident above zero and vram_resident_blocks_mb inside the budget; the raised arm holds more blocks than
       the default arm (a raise that changes nothing at this geometry has not qualified);
    3. the latents are byte-identical in every job, both arms, both stages (the bank moves weights, not arithmetic);
    4. the core's own log carries the system's reading of every job (counted, with the operating system's local, budget and shared figures);
    5. the judged core shared spill is exactly 0.0 on every job, both arms;
    6. the headroom is at least +1,024 MB on every job of the raised arm (the default arm's is read and shown, not judged: it has more room by the bank's difference);
    7. the core's peak dedicated memory is under the cap on every job;
    8. the session read who holds the card before and after every job and every reading is sound, and the report names the other tenants (the desktop);
    9. the machine's CPU load was recorded for every job (msg-031).

It also reports, without judging, what the raise did to the step time and the end-to-end time, and the bank each arm held.

    python bank_cap_check.py --legs legs.json --core-log core_stderr.log [--default-mb 10500] [--raised-mb 15273] [--warmups 1] [--cap-mb 20876]
    python bank_cap_check.py --self-test        # synthetic receipts, core log and ledgers: the clean set passes, each fault is caught

Exit 0 only when every check passes. The receipt lands in outputs/receipts/<stamp>_z280_bank_cap_ab_<verdict>.json."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_check import DEFAULT_CAP_MB, STAGES, cpu_summary, median, ps_parse_errors  # noqa: E402
from bank_check import load_json, request_core, result_of, step_numbers  # noqa: E402
from cell_check import core_shared_judgement, is_number, ledger_faults, memory_reading, parse_core_log  # noqa: E402
from gpu_ledger import build as ledger_build  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
HEADROOM_PIN_MB = 1024.0     # msg-124 R6: the least headroom the raised figure may leave (P0-7's own safety margin)
DEFAULT_MB = 10500.0         # config.NATIVE_RESIDENT_BUDGET_MB after f9ec188
RAISED_MB = 15273.0          # the owner's figure (msg-109)
COMMON_GEOMETRY = {"resolution": "832x512", "frames": 17, "steps": 8, "seed": 424242}   # the Z-251 cell's frozen workload, served at the core's multiple of 64 (a session passes its own)
GEOMETRY_KEYS = tuple(COMMON_GEOMETRY)                                                    # the request fields a job is held to


# ---------------------------------------------------------------------------------------------------- the judgement
# --- Z-312: the drift pin ------------------------------------------------------------------
# DEFAULT_MB mirrors config.NATIVE_RESIDENT_BUDGET_MB. If the config moves and this literal does
# not, the A/B compares the raised arm against a default the product no longer ships - and the far
# worse version of that is a run that PASSES because both arms were read at the stale figure. The
# two values are read out of the config text here, so the pin runs where the gate looks (the
# self-test) and not only in a window. The default flip on Z-280's follow-up is the first thing
# this is expected to catch: it changes the config to 15,273 and leaves DEFAULT_MB at 10,500 until
# someone updates it, and this refuses until they do.
_CONFIG_SOURCE = "backend/app/config.py"
_CONFIG_ENV = "ZETHUS_NATIVE_RESIDENT_BUDGET_MB"


def _config_default(sources: tuple | None = None) -> tuple[float | None, str]:
    """The default MB the config ships: the literal fallback in its env lookup, or (None, why)."""
    import re
    paths = sources or (ROOT / _CONFIG_SOURCE,)
    pattern = re.compile(rf'{_CONFIG_ENV}"\s*,\s*"(\d+)"')
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found = pattern.search(text)
        if found:
            return float(found.group(1)), f"{path}:{text[:found.start()].count(chr(10)) + 1}"
    return None, f"no {_CONFIG_ENV} fallback readable in {', '.join(str(p) for p in paths)}"


def pin_config_default(sources: tuple | None = None) -> list[str]:
    """DEFAULT_MB disagreeing with the config, as one line - empty when they agree."""
    shipped, where = _config_default(sources)
    if shipped is None:
        return [f"DEFAULT_MB ({DEFAULT_MB:g}) has no readable source: {where}"]
    if float(shipped) != float(DEFAULT_MB):
        return [f"DEFAULT_MB is {DEFAULT_MB:g} MB but the config ships {shipped:g} at {where}"]
    return []


def judge(jobs: list[dict], ledgers, core_pid: int | None, default_mb: float, raised_mb: float, geometry: dict, cap_mb: float = DEFAULT_CAP_MB,
          headroom_pin_mb: float = HEADROOM_PIN_MB) -> tuple[list[tuple[str, bool, str]], dict]:
    """`jobs`: one dict per job - arm ('default' or 'raised'), index, measured (bool), receipt (the loaded receipt) and core (the core's own log for the job: parse_core_log's entry,
    {} when the log has no line for it). `ledgers`: the session's per-boundary ledgers, in the order the jobs ran. `geometry`: the request fields every job must carry."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    default = [j for j in jobs if j["arm"] == "default"]
    raised = [j for j in jobs if j["arm"] == "raised"]
    label = lambda j: f"{j['arm']} #{j['index']}"  # noqa: E731
    budget = {"default": default_mb, "raised": raised_mb}
    digest = lambda j, s: ((j["receipt"].get("latents") or {}).get(s) or {}).get("sha256")  # noqa: E731
    dev_of = lambda j: (j.get("core") or {}).get("device") or {}  # noqa: E731
    vram_of = lambda j: j["receipt"].get("core_vram") or {}  # noqa: E731
    memory = {id(j): memory_reading(dev_of(j), vram_of(j)) for j in jobs}

    check("the session has jobs in both arms, measured ones too",
          bool(default) and bool(raised) and any(j["measured"] for j in default) and any(j["measured"] for j in raised),
          f"{len(default)} default ({sum(1 for j in default if j['measured'])} measured), {len(raised)} raised ({sum(1 for j in raised if j['measured'])} measured)")
    check("the raised figure is above the default", raised_mb > default_mb > 0, f"default {default_mb:g} MB, raised {raised_mb:g} MB")

    # 1. each job completed on the hybrid route, on the one core, one workload at the cell's geometry
    for j in jobs:
        r = j["receipt"]
        mode = result_of(r).get("execution_mode") or r.get("execution_mode")
        check(f"{label(j)}: completed on the hybrid route with the runner's own verdict PASS",
              r.get("outcome") == "job_completed" and r.get("verdict") == "PASS" and mode == "hybrid",
              f"outcome {r.get('outcome')!r}, verdict {r.get('verdict')!r}, execution_mode {mode!r}")
    pids = {vram_of(j).get("pid") for j in jobs}
    check("every job ran on the one core process" + (f" the session started (pid {core_pid})" if core_pid else ""),
          len(pids) == 1 and None not in pids and 0 not in pids and (core_pid is None or pids == {core_pid}),
          f"core pids in the receipts: {sorted(p for p in pids if p is not None)}")
    cores = [request_core(j["receipt"]) for j in jobs]
    same = bool(cores) and all(c == cores[0] for c in cores) and bool(cores[0])
    at_cell = same and all(str(cores[0].get(k)) == str(v) for k, v in geometry.items())
    check("every job is one workload at the cell's geometry (resolution, frames, steps, seed) and none names an adapter",
          at_cell and not any((j["receipt"].get("request") or {}).get("loras") for j in jobs),
          ("" if at_cell else f"wanted {geometry}; the receipts say {json.dumps(cores, default=str)[:300]}"))

    # 2. what the results say ran
    for j in jobs:
        res = result_of(j["receipt"])
        asked, blocks, mb = res.get("resident_budget_mb"), res.get("blocks_resident"), res.get("vram_resident_blocks_mb")
        want = budget.get(j["arm"])
        ok = (is_number(asked) and is_number(want) and asked == want and isinstance(blocks, int) and blocks >= 1 and is_number(mb) and 0 < mb <= want)
        check(f"{label(j)}: the bank ran at the arm's budget ({want:g} MB), holding blocks within it" if is_number(want) else f"{label(j)}: the bank ran at the arm's budget (an arm this check does not know)", ok,
              f"resident_budget_mb {asked}, blocks_resident {blocks}, vram_resident_blocks_mb {mb}" + (f" ({round(mb / blocks, 1)} MB a block)" if ok else ""))
    held = lambda arm: [result_of(j["receipt"]).get("blocks_resident") for j in jobs if j["arm"] == arm]  # noqa: E731
    d_blocks, r_blocks = [b for b in held("default") if isinstance(b, int)], [b for b in held("raised") if isinstance(b, int)]
    check("the raised arm holds more blocks than the default arm (a raise that changes nothing at this geometry has not qualified)",
          bool(d_blocks) and bool(r_blocks) and min(r_blocks) > max(d_blocks), f"default arm {sorted(set(d_blocks))} blocks, raised arm {sorted(set(r_blocks))} blocks")

    # 3. the latents, every job
    for stage in STAGES:
        values = [digest(j, stage) for j in jobs]
        ok = bool(values) and all(values) and len(set(values)) == 1
        check(f"{stage}: byte-identical latents in every job, both arms ({len(jobs)} jobs)", ok, ", ".join(sorted({str(v)[:16] for v in values})))

    # 4. the core's own log carries the system's reading
    for j in jobs:
        dev, rows = dev_of(j), dev_of(j).get("timeline") or []
        seen = [row for row in rows if "os_shared_mb" in row]
        check(f"{label(j)}: the core's own log carries the system's reading of the job (counted, with the operating system's local, budget and shared figures at each sample)",
              dev.get("counted") is True and dev.get("os") is True and len(seen) >= 6 and len(seen) == len(rows) and not dev.get("malformed_rows"),
              f"counted {dev.get('counted')!r}, os {dev.get('os')!r}, {len(seen)} of {len(rows)} rows carry it" + (f" | {dev['error']}" if dev.get("error") else ""))

    # 5. judged spill, every job
    for j in jobs:
        judged = core_shared_judgement(vram_of(j), dev_of(j))
        check(f"{label(j)}: the judged core shared spill is 0.0", judged["within"] and judged["excess_mb"] == 0.0, judged["detail"])

    # 6. the headroom, every job of the raised arm
    for j in raised:
        m = memory[id(j)]
        low = m.get("headroom_min_at") or {}
        ok = bool(m.get("os")) and is_number(m.get("headroom_min_mb")) and m["headroom_min_mb"] >= headroom_pin_mb
        check(f"{label(j)}: the headroom is at least +{headroom_pin_mb:,.0f} MB", ok,
              (f"{m.get('headroom_min_mb')} MB at {low.get('phase')} step {low.get('step')} (the card's budget for the core {m.get('budget_min_mb')} MB, the most it held there {m.get('local_max_mb')} MB)"
               if m.get("os") else "no system reading, so no headroom to read"))

    # 7. the cap, every job
    for j in jobs:
        r = j["receipt"]
        figures = [x for x in (vram_of(j).get("peak_dedicated_mb"), result_of(r).get("vram_dedicated_peak_mb"), (r.get("vram") or {}).get("peak_dedicated_mb"),
                               dev_of(j).get("peak_mb")) if is_number(x)]
        check(f"{label(j)}: the core's peak dedicated memory is under the {cap_mb:.0f} MB cap", len(figures) >= 3 and max(figures) <= cap_mb,
              f"core (receipt) {vram_of(j).get('peak_dedicated_mb')} | result {result_of(r).get('vram_dedicated_peak_mb')} | worker {(r.get('vram') or {}).get('peak_dedicated_mb')} "
              f"| plugin count {dev_of(j).get('peak_mb')} MB")

    # 8. the desktop: who held the card, before and after every job
    leg_ids = [f"{j['arm']}_{j['index']}" for j in jobs]
    problems = ledger_faults(ledgers, leg_ids, core_pid)
    check("the session read who holds the card, by process, before and after every job (gpu_ledger.py), and every reading is sound", not problems,
          ("; ".join(problems[:4]) + (f" (and {len(problems) - 4} more)" if len(problems) > 4 else "")) if problems else f"{len(ledgers or [])} readings")

    # 9. the machine's load, every job
    for j in jobs:
        c = cpu_summary(j["receipt"])
        check(f"{label(j)}: the machine's CPU load was recorded (msg-031)", c["recorded"],
              (f"before dispatch {c['before_mean_pct']}% mean | during the job {c['during_mean_pct']}% mean / {c['during_max_pct']}% max") if c["recorded"]
              else f"not recorded: {c['error'] or 'no windows'}")

    # reported, not judged
    def steady(r: dict) -> float | None:
        steps = step_numbers(r)
        return median(steps[1:]) if len(steps) > 1 else None

    def stat(arm: str, fn) -> float | None:
        vals = [v for v in (fn(j["receipt"]) for j in jobs if j["arm"] == arm and j["measured"]) if isinstance(v, (int, float))]
        return round(median(vals), 3) if vals else None

    report: dict = {}
    for arm in ("default", "raised"):
        mine = [j for j in jobs if j["arm"] == arm]
        lows = [memory[id(j)].get("headroom_min_mb") for j in mine if is_number(memory[id(j)].get("headroom_min_mb"))]
        report[arm] = {"budget_mb": budget[arm], "jobs": len(mine), "measured_jobs": sum(1 for j in mine if j["measured"]),
                       "blocks_resident": sorted({b for b in held(arm) if isinstance(b, int)}),
                       "step_median_excl_first_s": stat(arm, steady), "first_step_s": stat(arm, lambda r: step_numbers(r)[0] if step_numbers(r) else None),
                       "end_to_end_s": stat(arm, lambda r: (r.get("timing") or {}).get("end_to_end_s")),
                       "denoise_ms": stat(arm, lambda r: (r.get("timing") or {}).get("denoise_ms")),
                       "headroom_min_mb": min(lows) if lows else None}
    a, b = report["default"], report["raised"]
    report["raise_buys_s_per_job"] = round(a["end_to_end_s"] - b["end_to_end_s"], 3) if is_number(a["end_to_end_s"]) and is_number(b["end_to_end_s"]) else None
    report["raise_buys_s_per_step"] = (round(a["step_median_excl_first_s"] - b["step_median_excl_first_s"], 3)
                                       if is_number(a["step_median_excl_first_s"]) and is_number(b["step_median_excl_first_s"]) else None)
    report["jobs"] = []
    for j in jobs:
        m, judged = memory[id(j)], core_shared_judgement(vram_of(j), dev_of(j))
        res = result_of(j["receipt"])
        report["jobs"].append({"arm": j["arm"], "index": j["index"], "measured": j["measured"], "job_id": j["receipt"].get("job_id"), "receipt": j["receipt"].get("_path"),
                               "end_to_end_s": (j["receipt"].get("timing") or {}).get("end_to_end_s"),
                               "step_median_excl_first_s": None if steady(j["receipt"]) is None else round(steady(j["receipt"]), 3),
                               "blocks_resident": res.get("blocks_resident"), "vram_resident_blocks_mb": res.get("vram_resident_blocks_mb"),
                               "headroom_min_mb": m.get("headroom_min_mb"), "headroom_min_at": m.get("headroom_min_at"), "judged_spill_mb": judged["excess_mb"],
                               "core_peak_dedicated_mb": vram_of(j).get("peak_dedicated_mb"), "plugin_peak_mb": dev_of(j).get("peak_mb"),
                               "latent_sha256": {st: digest(j, st) for st in STAGES}})
    report["desktop"] = desktop_of(ledgers)
    return checks, report


def desktop_of(ledgers) -> dict:
    """The other tenants of the card, as the first read ledger names them: the holders of 16 MB or more that are not the session's own core, gateway or worker. The desktop
    is what sets the budget Windows grants the core, so the report names it beside the headroom it produced."""
    first = next((e for e in (ledgers or []) if isinstance(e, dict) and e.get("read_ok") is True and isinstance(e.get("holders"), list)), None)
    if first is None:
        return {"label": None, "tenants": [], "total_dedicated_mb": None}
    tenants = [{"process": h.get("process"), "role": h.get("role"), "dedicated_mb": h.get("dedicated_mb"), "shared_mb": h.get("shared_mb")}
               for h in first["holders"] if h.get("role") in ("shell", "other")]
    return {"label": first.get("label"), "tenants": tenants, "total_dedicated_mb": (first.get("total") or {}).get("dedicated_mb"),
            "roles_dedicated_mb": {name: (first.get("roles") or {}).get(name, {}).get("dedicated_mb") for name in (first.get("roles") or {})}}


# ---------------------------------------------------------------------------------------------------- the self-test
CARD_BUDGET_MB = 20800.0     # what the synthetic desktop leaves the core on the 24 GB card


def _device_text(job_id: str, local_peak: float, os_reading: bool = True) -> str:
    """The core's two lines for a completed job (native/core/include/zethus/core/ipc/trace.hpp writes them, cell_check.py's reader holds the grammar): its exit and its device-memory
    timeline (a row of 7 numbers carries the system's reading, a row of 4 the plugin's count alone)."""
    marks = [("setup", 0), ("cold_load", 0), ("text_encode", 0), ("denoise", 0)] + [("denoise", s) for s in range(1, 8)] + [("vae_decode", 7), ("audio_vocoder", 7), ("export", 7),
                                                                                                                                  ("end_to_end", 7)]
    rows = []
    for n, (phase, step) in enumerate(marks):
        local = 600.0 + (local_peak - 600.0) * min(1.0, n / 6.0)
        row = [round(0.5 * n, 3), phase, step, round(max(0.0, local - 640.0), 1)]
        if os_reading:
            row += [round(local, 1), CARD_BUDGET_MB, 44.0 if phase == "setup" else 93.7]
        rows.append(row)
    body = {"counted": True, "samples": len(rows), "peak_mb": max(row[3] for row in rows), "os": os_reading}
    if os_reading:
        body["adapter"] = "AMD Radeon RX 7900 XTX"
    body["timeline"] = rows
    return (f"[core] job {job_id} exit kind=completed marker_to_returned_ms=306.0 model_free_ms=301.0 model_frees=1832 model_freed_mb=15310.5\n"
            f"[core] job {job_id} device_memory " + json.dumps(body, separators=(",", ":")) + "\n")


def _synthetic_ledgers(core_pid: int, leg_ids: list[str]) -> list[dict]:
    """The ledgers gpu_ledger.py writes (made by its own `build`): the compositor, a browser, the gateway, its worker and the core the session started."""
    shell = {"dwm", "explorer", "winlogon", "csrss"}
    workloads = [{"pid": 3001, "parent": 1, "process": "python", "commandline": "python -m uvicorn app.main:app --port 31100"},
                 {"pid": 3002, "parent": 3001, "process": "python", "commandline": "python -c from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=3001)"}]
    out = []
    for n, label in enumerate(f"{when}_{leg}" for leg in leg_ids for when in ("before", "after")):
        rows = [{"pid": 100, "process": "dwm", "dedicated_mb": 1500.0, "shared_mb": 47.7}, {"pid": 200, "process": "chrome", "dedicated_mb": 700.0 + n, "shared_mb": 45.0},
                {"pid": 300, "process": "explorer", "dedicated_mb": 175.0, "shared_mb": 4.4}, {"pid": 3001, "process": "python", "dedicated_mb": 8.0, "shared_mb": 1.0},
                {"pid": 3002, "process": "python", "dedicated_mb": 196.0 + 600.0 * (n // 2), "shared_mb": 5.9},
                {"pid": core_pid, "process": "zethus-core", "dedicated_mb": 200.0 + 30.0 * n, "shared_mb": 80.0}, {"pid": 400, "process": "tiny", "dedicated_mb": 3.0, "shared_mb": 0.0}]
        out.append(ledger_build(label, rows, workloads, core_pid, shell, read_ms=2700.0))
    return out


def _synthetic(default_mb: float = DEFAULT_MB, raised_mb: float = RAISED_MB, geometry: dict | None = None) -> tuple[list[dict], list[dict], str]:
    """Two arms of three jobs (a warm-up and two measured) shaped like the runner's receipts, the core's log for them and the ledgers of the boundaries."""
    geometry = geometry or COMMON_GEOMETRY
    request = {"model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "prompt": "p", "seed": geometry["seed"], "steps": geometry["steps"],
               "resolution": geometry["resolution"], "frames": geometry["frames"]}
    jobs: list[dict] = []
    log_text = "[core] H3 sparse attention: VSA, no file\n[core] GPU memory as the operating system counts it: read for adapter 'AMD Radeon RX 7900 XTX'\n"
    for arm, budget, blocks, local_peak, step, e2e in (("default", default_mb, 28, 14500.0, 0.62, 41.0), ("raised", raised_mb, 41, 19300.0, 0.55, 39.8)):
        for index in range(3):
            job_id = f"job_{arm}{index}"
            latents = {stage: {"file": f"outputs/jobs/{job_id}/latent_{stage}.safetensors", "sha256": ("ab" if stage == "stage1" else "cd") * 32, "bytes": 1000, "dtype": "F32"}
                       for stage in STAGES}
            receipt = {"receipt": "zethus.generation-proof/v1", "job_id": job_id, "outcome": "job_completed", "verdict": "PASS", "request": dict(request),
                       "result": {"execution_mode": "hybrid", "vram_dedicated_peak_mb": local_peak, "resident_budget_mb": int(budget), "blocks_resident": blocks,
                                  "vram_resident_blocks_mb": round(blocks * 370.1, 1)},
                       "latents": latents,
                       "vram": {"cap_mb": 20876.0, "peak_dedicated_mb": local_peak - 100.0, "peak_shared_spill_mb": 0.0, "peak_shared_process_mb": 93.7},
                       "core_vram": {"pid": 4242, "peak_dedicated_mb": local_peak, "peak_shared_mb": 93.7},
                       "timing": {"end_to_end_s": e2e, "denoise_ms": 14300.0, "step_times_s": [None, None, None, 6.0] + [step] * 10 + [None] * 4},
                       "conditions": {"cpu_load": {"schema": "zethus.cpu_load/1", "windows": {
                           "before_dispatch": {"n": 5, "mean_pct": 4.0, "max_pct": 9.0}, "during_job": {"n": 20, "mean_pct": 11.0, "max_pct": 30.0}}}},
                       "_path": f"receipt_{arm}{index}.json"}
            jobs.append({"arm": arm, "index": index, "measured": index >= 1, "receipt": receipt, "core": {}})
            log_text += _device_text(job_id, local_peak)
    for job in jobs:
        job["core"] = parse_core_log(log_text).get(job["receipt"]["job_id"], {})
    ledgers = _synthetic_ledgers(4242, [f"{j['arm']}_{j['index']}" for j in jobs])
    return jobs, ledgers, log_text


def self_test() -> int:
    failures = 0
    clean_jobs, clean_ledgers, clean_log = _synthetic()

    def run(what: str, expect_fail: str | None, mutate=None, ledgers_mutate=None, core_pid: int | None = 4242, log_mutate=None, geometry: dict | None = None) -> None:
        nonlocal failures
        jobs = copy.deepcopy(clean_jobs)
        ledgers = copy.deepcopy(clean_ledgers)
        if mutate:
            mutate(jobs)
        if ledgers_mutate:
            ledgers = ledgers_mutate(ledgers)
        if log_mutate:
            text = log_mutate(clean_log)
            for j in jobs:
                j["core"] = parse_core_log(text).get(j["receipt"]["job_id"], {})
        checks, _report = judge(jobs, ledgers, core_pid, DEFAULT_MB, RAISED_MB, geometry or COMMON_GEOMETRY)
        failed = [n for n, ok, _d in checks if not ok]
        good = (not failed) if expect_fail is None else any(expect_fail in n for n in failed)
        print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- failed checks: {failed[:4]}"))
        failures += 0 if good else 1

    def of(jobs, arm):
        return [j for j in jobs if j["arm"] == arm]

    run("a clean session passes every check", None)

    # the gate's pins
    def log_tight(text):
        # the raised arm's card budget for the core falls by 600 MB: the headroom at its tightest sample is 900 MB
        out = []
        for line in text.splitlines():
            if "job job_raised" in line and "device_memory" in line:
                line = line.replace(str(CARD_BUDGET_MB), str(CARD_BUDGET_MB - 600.0))
            out.append(line)
        return "\n".join(out) + "\n"
    run("a raised job whose headroom falls under +1,024 MB is caught", "the headroom is at least", log_mutate=log_tight)

    def log_default_tight(text):
        out = []
        for line in text.splitlines():
            if "job job_default" in line and "device_memory" in line:
                line = line.replace(str(CARD_BUDGET_MB), str(CARD_BUDGET_MB - 9000.0))
            out.append(line)
        return "\n".join(out) + "\n"
    run("a default-arm headroom that is low is read and shown, never judged (the raised arm has less room by the bank's difference)", None, log_mutate=log_default_tight)

    def m_spill(jobs):
        of(jobs, "raised")[1]["receipt"]["core_vram"]["peak_shared_mb"] = 93.7 + 400.0
    run("a raised job whose core shared peak is over the floor and the contract bound is caught", "the judged core shared spill is 0.0", m_spill)

    def m_spill_default(jobs):
        of(jobs, "default")[2]["receipt"]["core_vram"]["peak_shared_mb"] = 700.0
    run("a default job with a judged spill is caught as well (the law holds in both arms)", "the judged core shared spill is 0.0", m_spill_default)

    def log_shared(text):
        # the core's own reading (every row's shared figure) reads 900 MB in one raised job, where the runner's counter read 93.7: the larger is judged
        out = []
        for line in text.splitlines():
            if "job job_raised1" in line and "device_memory" in line:
                line = line.replace(",93.7]", ",900.0]")
            out.append(line)
        return "\n".join(out) + "\n"
    run("a shared rise only the core's own reading saw is caught (the larger of the two is judged)", "the judged core shared spill is 0.0", log_mutate=log_shared)

    def log_no_os(text):
        out = []
        for line in text.splitlines():
            if "job job_raised2" in line and "device_memory" in line:
                head, _, body = line.partition("device_memory ")
                doc = json.loads(body)
                doc["os"] = False
                doc["timeline"] = [row[:4] for row in doc["timeline"]]
                line = head + "device_memory " + json.dumps(doc, separators=(",", ":"))
            out.append(line)
        return "\n".join(out) + "\n"
    run("a raised job whose device line carries no system reading is caught (no headroom to read)", "carries the system's reading", log_mutate=log_no_os)
    run("a raised job whose headroom could not be read is caught by the pin too", "the headroom is at least", log_mutate=log_no_os)

    def log_missing(text):
        return "\n".join(line for line in text.splitlines() if "job job_default1" not in line) + "\n"
    run("a job the core's log has no line for is caught", "carries the system's reading", log_mutate=log_missing)

    # the arms and the bank
    def m_budget(jobs):
        of(jobs, "raised")[0]["receipt"]["result"]["resident_budget_mb"] = int(DEFAULT_MB)
    run("a raised job whose result says the raised budget was not applied is caught", "the bank ran at the arm's budget", m_budget)

    def m_same_budget(jobs):
        for j in of(jobs, "default"):
            j["receipt"]["result"]["resident_budget_mb"] = int(RAISED_MB)
    run("a default arm that ran at the raised budget is caught (the arms must differ)", "the bank ran at the arm's budget", m_same_budget)

    def m_blocks(jobs):
        for j in of(jobs, "raised"):
            j["receipt"]["result"]["blocks_resident"] = 28
            j["receipt"]["result"]["vram_resident_blocks_mb"] = 10362.8
    run("a raise that holds no more blocks than the default is caught", "holds more blocks than the default arm", m_blocks)

    def m_no_bank(jobs):
        of(jobs, "default")[0]["receipt"]["result"]["blocks_resident"] = 0
    run("a default job that held no blocks is caught (the family must be a bank-using one)", "the bank ran at the arm's budget", m_no_bank)

    def m_over(jobs):
        of(jobs, "raised")[1]["receipt"]["result"]["vram_resident_blocks_mb"] = 16000.0
    run("a bank that holds more than its budget is caught", "the bank ran at the arm's budget", m_over)

    def m_digest(jobs):
        of(jobs, "raised")[1]["receipt"]["latents"]["stage2"]["sha256"] = "0" * 64
    run("a raised job whose stage-2 latents differ from the others' is caught", "stage2: byte-identical latents", m_digest)

    # the workload, the route, the core
    def m_geometry(jobs):
        for j in jobs:
            j["receipt"]["request"]["resolution"] = "640x384"
    run("jobs that ran at another geometry than the cell's are caught", "at the cell's geometry", m_geometry)

    def m_seed(jobs):
        of(jobs, "default")[1]["receipt"]["request"]["seed"] = 7
    run("jobs that are not one workload are caught", "one workload at the cell's geometry", m_seed)

    def m_adapter(jobs):
        of(jobs, "raised")[0]["receipt"]["request"]["loras"] = [{"id": "x", "weight": 1.0}]
    run("a job that names an adapter is caught", "one workload at the cell's geometry", m_adapter)

    def m_legacy(jobs):
        of(jobs, "raised")[1]["receipt"]["result"]["execution_mode"] = "legacy"
        of(jobs, "raised")[1]["receipt"]["execution_mode"] = "legacy"
    run("a job that fell back to the legacy route is caught", "completed on the hybrid route", m_legacy)

    def m_fail(jobs):
        of(jobs, "default")[0]["receipt"]["verdict"] = "FAIL"
    run("a receipt the runner itself failed is caught", "completed on the hybrid route", m_fail)

    def m_pid(jobs):
        of(jobs, "raised")[0]["receipt"]["core_vram"]["pid"] = 777
    run("jobs on two different core processes are caught", "every job ran on the one core process", m_pid)
    run("jobs on a core other than the one the session started are caught", "every job ran on the one core process", core_pid=999)

    def m_peak(jobs):
        receipt = of(jobs, "raised")[2]["receipt"]
        receipt["core_vram"]["peak_dedicated_mb"] = 22000.0
        receipt["result"]["vram_dedicated_peak_mb"] = 22000.0
        receipt["vram"]["peak_dedicated_mb"] = 22000.0
    run("a core peak above the cap is caught", "the core's peak dedicated memory is under", m_peak)

    def m_one_arm(jobs):
        jobs[:] = of(jobs, "raised")
    run("a session with no default-arm jobs is caught", "both arms", m_one_arm)

    def m_no_measured(jobs):
        for j in of(jobs, "raised"):
            j["measured"] = False
    run("a raised arm with only warm-ups is caught", "both arms", m_no_measured)

    def m_cpu(jobs):
        of(jobs, "raised")[0]["receipt"]["conditions"]["cpu_load"] = {"schema": "zethus.cpu_load/1", "error": "the sampler did not start"}
    run("a missing CPU stamp is caught", "the machine's CPU load was recorded", m_cpu)

    # the desktop
    run("a session with no ledgers is caught", "who holds the card", ledgers_mutate=lambda ledgers: [])
    run("a session that lost one ledger is caught", "who holds the card", ledgers_mutate=lambda ledgers: ledgers[:3] + ledgers[4:])

    def l_unread(ledgers):
        ledgers[2] = {"schema": "zethus.gpu_ledger/1", "label": ledgers[2]["label"], "read_ok": False}
        return ledgers
    run("a ledger the counters could not be read for is caught", "who holds the card", ledgers_mutate=l_unread)

    def l_other_core(ledgers):
        return [dict(e, core_pid=1) for e in ledgers]
    run("ledgers read for another core are caught", "who holds the card", ledgers_mutate=l_other_core)

    # the desktop is named in the report, and the reading shows what the A/B found
    checks, report = judge(copy.deepcopy(clean_jobs), copy.deepcopy(clean_ledgers), 4242, DEFAULT_MB, RAISED_MB, COMMON_GEOMETRY)
    names = {t["process"] for t in report["desktop"]["tenants"]}
    good = {"dwm", "chrome", "explorer"} <= names and report["desktop"]["label"] == "before_default_0" and "zethus-core" not in names
    print(f"  [{'PASS' if good else 'FAIL'}] the report names the desktop from the first ledger: {sorted(names)}")
    failures += 0 if good else 1
    good = (report["default"]["headroom_min_mb"] == 6300.0 and report["raised"]["headroom_min_mb"] == 1500.0 and report["default"]["blocks_resident"] == [28]
            and report["raised"]["blocks_resident"] == [41] and report["raise_buys_s_per_job"] == 1.2)
    print(f"  [{'PASS' if good else 'FAIL'}] the readings are what the synthetic arms were built with: headroom {report['default']['headroom_min_mb']} / "
          f"{report['raised']['headroom_min_mb']} MB, blocks {report['default']['blocks_resident']} / {report['raised']['blocks_resident']}, "
          f"the raise buys {report['raise_buys_s_per_job']} s a job")
    failures += 0 if good else 1

    # the command itself, on files the way the session leaves them: legs.json (with the ledgers), core_stderr.log, receipts
    import subprocess
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        root = Path(tmp)

        def write_session(folder: Path, jobs: list[dict], ledgers: list[dict], log_text: str) -> Path:
            folder.mkdir(parents=True, exist_ok=True)
            legs = []
            for j in jobs:
                receipt = {k: v for k, v in copy.deepcopy(j["receipt"]).items() if k != "_path"}
                rpath = root / "outputs" / "receipts" / f"{folder.name}_{j['arm']}_{j['index']}_pass.json"
                rpath.parent.mkdir(parents=True, exist_ok=True)
                rpath.write_text(json.dumps(receipt), encoding="utf-8")
                legs.append({"arm": j["arm"], "index": j["index"], "tag": f"t_{j['arm']}_{j['index']}", "receipt": str(rpath), "runlog": "", "exit": 0})
            record = {"tag": "t", "core_pid": 4242, "default_budget_mb": DEFAULT_MB, "raised_budget_mb": RAISED_MB, "warmups": 1,
                      "geometry": dict(COMMON_GEOMETRY, baseline="832x480", multiple=64),      # as bank_cap_session.ps1 writes it: the check holds the four request fields
                      "legs": legs, "ledgers": ledgers}
            (folder / "legs.json").write_text(json.dumps(record), encoding="utf-8-sig")
            (folder / "core_stderr.log").write_text(log_text, encoding="utf-8")
            return folder

        def run_command(what: str, expect_exit: int, folder: Path, expect_text: str = "", extra: list[str] | None = None) -> None:
            nonlocal failures
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(folder / "legs.json"), "--core-log", str(folder / "core_stderr.log"),
                                   "--no-receipt"] + (extra or []), capture_output=True, text=True, timeout=120)
            good = proc.returncode == expect_exit and expect_text in proc.stdout
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- exit {proc.returncode}: {(proc.stdout + proc.stderr)[-600:]}"))
            failures += 0 if good else 1

        session_dir = write_session(root / "session_ok", clean_jobs, clean_ledgers, clean_log)
        run_command("the command reads a session folder (legs.json with its ledgers, core_stderr.log, receipts) and passes it", 0, session_dir, "[VERDICT: PASS]")
        tight = "\n".join(line.replace(str(CARD_BUDGET_MB), str(CARD_BUDGET_MB - 600.0)) if "job job_raised" in line and "device_memory" in line else line
                          for line in clean_log.splitlines()) + "\n"
        run_command("the command fails a session whose raised arm has under +1,024 MB of headroom", 1,
                    write_session(root / "session_tight", clean_jobs, clean_ledgers, tight), "[VERDICT: FAIL]")
        missing = write_session(root / "session_missing", clean_jobs, clean_ledgers, clean_log)
        doc = json.loads((missing / "legs.json").read_text(encoding="utf-8-sig"))
        doc["legs"][2]["receipt"] = ""                         # the runner never printed its receipt line
        (missing / "legs.json").write_text(json.dumps(doc), encoding="utf-8")
        run_command("the command fails, naming the job, when a runner left no receipt", 1, missing, "no receipt")
        landed = root / "where_the_receipt_goes"
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(session_dir / "legs.json"), "--core-log", str(session_dir / "core_stderr.log"),
                               "--receipts-dir", str(landed)], capture_output=True, text=True, timeout=120)
        written = sorted(landed.glob("*_z280_bank_cap_ab_pass.json")) if landed.is_dir() else []
        good = proc.returncode == 0 and len(written) == 1 and json.loads(written[0].read_text(encoding="utf-8")).get("verdict") == "PASS"
        print(f"  [{'PASS' if good else 'FAIL'}] the check's own receipt lands in --receipts-dir, named for its verdict" + ("" if good else f"  -- {proc.stdout[-300:]}"))
        failures += 0 if good else 1

        # the session's own script: it parses, and the parse check itself is not a rubber stamp
        slip = root / "slip.ps1"
        slip.write_text("param([string]$Tag)\nif ($Tag -eq 'x' {\n  Write-Host 'unclosed'\n}\n", encoding="utf-8")
        found = ps_parse_errors(slip)
        if found is None:
            print("  [SKIP] the session's PowerShell script parses (no PowerShell on this machine)")
        else:
            good = bool(found)
            print(f"  [{'PASS' if good else 'FAIL'}] a script with a syntax slip is caught by the parse check")
            failures += 0 if good else 1
            errors = ps_parse_errors(Path(__file__).resolve().parent / "bank_cap_session.ps1")
            good = errors == []
            print(f"  [{'PASS' if good else 'FAIL'}] bank_cap_session.ps1 parses under PowerShell's own parser" + ("" if good else f"  -- {(errors or [])[:3]}"))
            failures += 0 if good else 1
    # Z-312: the config pin, three cases - it agrees, it names a changed default, and it says so
    # when the config cannot be read. These run in the gate (this is --self-test), which is the
    # lesson from the placement probe: a pin reachable only from main() reads green until a window.
    # `failures` is a count here, as in every other case: a case that fails is counted and printed,
    # where `.append` on it would raise out of the self-test with no word about which case.
    def pin_case(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"  -- {detail}"))
        failures += 0 if ok else 1

    import tempfile as _tempfile
    _today = pin_config_default()
    pin_case("Z-312 pin: the config's default and DEFAULT_MB agree today", not _today, str(_today))
    with _tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as _tmp:
        _flipped = Path(_tmp) / "config.py"
        _other = int(DEFAULT_MB) + 1000      # not DEFAULT_MB whatever DEFAULT_MB is, so this stays a mutant after the default flip
        _flipped.write_text(
            f'NATIVE_RESIDENT_BUDGET_MB = min(max(0, int(os.environ.get("ZETHUS_NATIVE_RESIDENT_BUDGET_MB", "{_other}"))), 0xFFFFFFFF)\n',
            encoding="utf-8")
        _moved = pin_config_default((_flipped,))
        pin_case(f"Z-312 pin: a changed default ({_other}) is named as drift", bool(_moved) and str(_other) in _moved[0], str(_moved))
        _gone = pin_config_default((Path(_tmp) / "absent.py",))
        pin_case("Z-312 pin: an unreadable config is refused, and says so", bool(_gone) and "no readable source" in _gone[0], str(_gone))

    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------------- the command
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", type=Path, help="legs.json written by bank_cap_session.ps1: the core's pid, the geometry, the ledgers and, for every job, its arm, index and receipt")
    ap.add_argument("--core-log", type=Path, help="core_stderr.log of the session's core (its per-job device-memory lines)")
    ap.add_argument("--default-mb", type=float, default=None, help=f"the budget the gateway's default sends (default: legs.json's, else {DEFAULT_MB:g})")
    ap.add_argument("--raised-mb", type=float, default=None, help=f"the raised budget (default: legs.json's, else {RAISED_MB:g})")
    ap.add_argument("--warmups", type=int, default=None, help="how many jobs at the start of each arm are warm-ups (default: legs.json's, else 1)")
    ap.add_argument("--cap-mb", type=float, default=DEFAULT_CAP_MB, help="the dedicated-memory cap (default %(default)s)")
    ap.add_argument("--headroom-mb", type=float, default=HEADROOM_PIN_MB, help="the least headroom the raised arm may leave (default %(default)s)")
    ap.add_argument("--receipts-dir", type=Path, help="where the check's own receipt goes (default: outputs/receipts of the tree this file is in)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_z280_bank_cap_ab_<verdict>.json")
    ap.add_argument("--self-test", action="store_true", help="synthetic receipts, core log and ledgers: the clean set passes, each fault is caught")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    # Z-312: the numbers below are only about THIS product if DEFAULT_MB still matches the config
    drift = pin_config_default()
    if drift:
        print("this check's default budget has drifted from the config's (Z-312):", file=sys.stderr)
        for line in drift:
            print(f"  - {line}", file=sys.stderr)
        print("refusing: an A/B against a stale default can PASS with both arms misread", file=sys.stderr)
        return 4
    if not (args.legs and args.core_log):
        ap.error("--legs and --core-log are needed (or --self-test)")
    doc = load_json(args.legs)
    legs = doc.get("legs", []) if isinstance(doc, dict) else doc
    record = doc if isinstance(doc, dict) else {}
    core_pid = record.get("core_pid")
    default_mb = args.default_mb if args.default_mb is not None else float(record.get("default_budget_mb") or DEFAULT_MB)
    raised_mb = args.raised_mb if args.raised_mb is not None else float(record.get("raised_budget_mb") or RAISED_MB)
    warmups = args.warmups if args.warmups is not None else int(record.get("warmups") if record.get("warmups") is not None else 1)
    recorded = record.get("geometry") if isinstance(record.get("geometry"), dict) else None
    geometry = {k: recorded.get(k) for k in GEOMETRY_KEYS} if recorded else dict(COMMON_GEOMETRY)   # the record also names the baseline's own size and the core's multiple
    core_text = Path(args.core_log).read_text(encoding="utf-8-sig", errors="replace") if Path(args.core_log).is_file() else ""
    by_job = parse_core_log(core_text)
    jobs = []
    for leg in legs:
        receipt_path = Path(str(leg.get("receipt") or ""))
        if not receipt_path.is_file():
            print(f"[FAIL] {leg.get('arm')} #{leg.get('index')}: no receipt ({leg.get('receipt')!r}); the runner exited {leg.get('exit')}")
            return 1
        receipt = load_json(receipt_path)
        receipt["_path"] = str(receipt_path)
        jobs.append({"arm": leg["arm"], "index": int(leg["index"]), "measured": int(leg["index"]) >= warmups, "receipt": receipt, "core": by_job.get(str(receipt.get("job_id"))) or {}})
    ledgers = record.get("ledgers") or []
    checks, report = judge(jobs, ledgers, core_pid, default_mb, raised_mb, geometry, args.cap_mb, args.headroom_mb)
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print()
    for j in report["jobs"]:
        print(f"  {j['arm']:7s} #{j['index']} {'(measured)' if j['measured'] else '(warm-up) '} job {j['job_id']} | end-to-end {j['end_to_end_s']} s | median step after the first "
              f"{j['step_median_excl_first_s']} s | bank {j['blocks_resident']} blocks, {j['vram_resident_blocks_mb']} MB | headroom {j['headroom_min_mb']} MB | judged spill "
              f"{j['judged_spill_mb']} MB | core peak {j['core_peak_dedicated_mb']} MB")
    for arm in ("default", "raised"):
        c = report[arm]
        print(f"  {arm}: budget {c['budget_mb']:g} MB, {c['measured_jobs']} measured | bank {c['blocks_resident']} blocks | step median after the first {c['step_median_excl_first_s']} s | "
              f"end-to-end {c['end_to_end_s']} s | denoise {c['denoise_ms']} ms | tightest headroom {c['headroom_min_mb']} MB")
    print(f"  the raise buys {report['raise_buys_s_per_job']} s a job, {report['raise_buys_s_per_step']} s a step (reported, not judged)")
    d = report["desktop"]
    print(f"  the desktop, as {d['label']} names it: " + (", ".join(f"{t['process']} {t['dedicated_mb']:.0f} MB" for t in d["tenants"]) or "no other holder of 16 MB or more")
          + f" (all holders {d['total_dedicated_mb']} MB dedicated)")
    ok = all(ok for _n, ok, _d in checks)
    report.update({"schema": "zethus.bank-cap-ab/1", "created": datetime.now().isoformat(timespec="seconds"), "cap_mb": args.cap_mb, "headroom_pin_mb": args.headroom_mb,
                   "default_mb": default_mb, "raised_mb": raised_mb, "core_pid": core_pid, "geometry": geometry,
                   "checks": [{"name": n, "ok": o, "detail": dt} for n, o, dt in checks], "verdict": "PASS" if ok else "FAIL"})
    if not args.no_receipt:
        out = args.receipts_dir or ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_z280_bank_cap_ab_{report['verdict'].lower()}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {report['verdict']}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
