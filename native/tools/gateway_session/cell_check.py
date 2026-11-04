"""CPU-only: the receipts of a cell's first gateway session, held to what the route entry's note says is still owed.

A native family that has passed its own qualification (build, operator, graph, e2e on the core's harness, memory, performance) still routes
to the Python worker until the gateway's hybrid proof exists: the product's own gateway, worker and core; the worker's own text pre-stage; the
shared-memory spill accounting on the job's vram events; the sub-250 ms cancel. native_routes.json says so in the entry's reason ("below the
minimum until its own e2e receipt") and native/qualification/<family>.json says so in its note. Z-251 is that proof for ltx25_uncensored x the
Q6_K GGUF transformer x the hybrid route x windows+gfx1100; the next cell is a row in CELLS and a baseline file. cell_session.ps1 runs it: three
jobs of the frozen workload through one gateway and one core,

    c1  to completion - the first job of a cold gateway, so the worker's own text pre-stage encodes (a text-cache miss)
    c2  cancelled at denoise:3 - the sub-250 ms cancel, on the core
    c3  to completion again - the core still serves after a cancel, and the text-cache hit stages the bytes an encode made

This file does not promote the family and does not decide whether the route entry is raised: that is the gate owner's edit after the receipts
pass. It decides whether the receipts are the proof the entry's note names, and then prints the readings (never judged).

Judged (a red makes the session FAIL; each is a way the claim would not be what it says):

    1. the session names the cell and the commit, the tree was clean under backend/ and native/ and did not move while the session ran, the
       core is the build main describes, the gateway log carries no rehearsal shim;
    2. the route: the gateway read a provisional copy of the repository's table that differs from it in this family's entry (qualification and
       reason) and in nothing else, the repository's table did not change while the session ran - or, after the promotion, the table's own entry
       already reads the minimum;
    3. the cell's plan ran: c1 and c3 completions, c2 the cancel, every runner exiting 0 with its own verdict PASS, each job the baseline's frozen
       request (model, prompt, negative, steps, resolution, seed, frames), one core process for all of them, alive at the end;
    4. every completion ran on the hybrid route on the zethus core for this family, the transformer native and the text encoder in the worker (the
       route entry's own split), the worker's pre-stage staged the encoder's output (shape, rows, finite), the clip is the baseline's geometry and
       audio (width, height, decoded frames, fps, sample rate), and the core's own qualification for the family reads at least e2e_verified;
    5. the worker's own text pre-stage ran: c1 missed the text cache and timed an encode phase (otherwise the first job proves nothing about the
       encoder), c3 hit it, and c1 and c3 have byte-identical latents (a hit stages the bytes an encode makes, before and after a cancel), whose
       files are on disk, match their digests, are finite and not all zero;
    6. the memory bar, every job: the judged shared spill is 0.0 MB with the accounting named and no vram_violation event; the core's OWN counters
       were sampled and show it held the card's memory (an idle core is a third of a gigabyte; the larger of the sampled peak and the
       core's own reported peak is the figure, so a job too short for two samples is judged on the core's own number rather than on the
       counter's cadence), its shared memory inside the standing formula (the
       gateway's spill accounting reads the worker; the core is read here: the larger of the runner's counter and the core's own system reading, less
       the 256 MiB floor and the 80 MB contract bound of its pinned staging, is 0.0 - core_shared_judgement, the one bar this file holds the core to,
       and the one the readings print their judged spill from), and the peak dedicated memory within the baseline's cap;
    7. the cancel: c2 ended cancelled on the requested step, produced no clip, and unwound within the baseline's bound (250 ms), the runner holding
       it to the same bound;
    8. the machine's CPU load and host RAM were recorded around every job;
    9. the core's own log (core_stderr.log, next to legs.json) holds, for every job, the exit line and the device-memory timeline the instruments of Z-267 and
       Z-268 write (native/core/include/zethus/core/ipc/trace.hpp): the exit's figures add up and sit inside the runner's own timing, and the timeline is
       counted, ordered and spans the phases. What they say is read, not judged;
   10. the record's own health: record_errors is empty (a read of the session's that failed is named there, never a silent zero or a lost record), the record
       is the version this check reads, and the session took a ledger of who holds the card, by process (gpu_ledger.py), before and after every job, each one
       read, from the core the session started, and adding up.

Read, not judged: per job the wall, dispatch to started (Z-203's two-receipt read), cold load, pre-stage, denoise, steady step, the core's and the
worker's peaks, the host memory before the dispatch; and the native route against the legacy route's Z-153 receipts on this workload. From the core's own
log: the cancel layer by layer (the runner, the worker, the core's poll and its unwind, the transformer's free) and a completion's tail; and the shared GPU
memory against the plugin's own count at the same instants (how much of a rise is allocations the card could not hold, how much is memory the plugin never asked
for). From the ledgers: who held the card at each boundary (the core, the gateway, its worker, the desktop's shell, everything else), what everything but the core
held when each job was dispatched, and what the worker was left holding after each - the footprint the next job starts against. From the core's poll gauge (the folder
poll_gauge next to legs.json, one file per job): how many times the job asked whether to stop, the longest stretch without an ask and the two places it lay between, and
for a cancel the place of the first yes and how long the run took to end after it, set beside the core's own exit line. From the gateway's health endpoint, taken at every
ledger boundary: the worker's runtime view of the device beside the operating system's counter.

    python cell_check.py --legs legs.json [--receipts-dir DIR]
    python cell_check.py --routes-only --repo-table T --prov-table P --family F [--state e2e_verified]
    python cell_check.py --self-test        # synthetic receipts: the clean session passes, each fault is caught

Exit 0 only when every judged check passes. The receipt lands in outputs/receipts/<stamp>_<ticket>_cell_check_<verdict>.json."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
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
from adapter_check import (STAGES, _write_tensor, cpu_summary, describe, ps_parse_errors,  # noqa: E402
                           read_tensor, sha256_of)
from gpu_ledger import ROLES as LEDGER_ROLES  # noqa: E402
from gpu_ledger import SCHEMA as LEDGER_SCHEMA  # noqa: E402
from gpu_ledger import build as ledger_build  # noqa: E402
from gpu_ledger import summary_line  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
LADDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
          "performance_qualified", "production_enabled")
CORE_SHARED_FLOOR_MB = 256.0       # config.VRAM_SHARED_FLOOR_MB: the runtime's own share of the shared counter (AGENTS.md rule 4)
CORE_PINNED_BOUND_MB = 80.0        # the most pinned host memory the core's own staged transfers hold: the HIP staging ring (4 x 16 MiB) and one piece in flight;
                                   # Z-268's contract bound, not a measurement (the core's device-memory line counts device allocations, not pinned bytes)
PLAN = {"c1": "completion", "c2": "cancel", "c3": "completion", "c4": "cancel"}
# c4: a cancel inside the video VAE decode, a phase in which the core asks nothing yet (Z-267, Argon msg-096 section 2: the 250 ms law names no phase, and no cell verdict claims it
# until a cancel in such a phase reads under it too). Its trigger is the first progress event of the decode; the judge holds the leg to that phase.
VAE_CANCEL_AT = "vae_decode:1"
VAE_CANCEL_PHASE = "vae_decode"
RECORD_VERSION = 2                 # the legs.json cell_session.ps1 writes. 2 added record_errors, ps_host and the ledgers of who holds the card (the Z-267 window's follow-up)
LEDGER_SUM_SLACK_MB = 0.6          # a ledger's roles are each rounded to 0.1 MB: five of them and the total they are added to can differ by this
GAUGE_DIR = "poll_gauge"           # next to legs.json: the folder cell_session.ps1 names in ZETHUS_POLL_GAUGE, one poll_gauge_NNNN.json per core job in the order the jobs began (Z-267, F1)
GAUGE_WRITER = "poll_gauge.hpp"       # the core's header that writes the gauge: native/core/include/zethus/core/ (the self-test holds the judge's field names to it)
GAUGE_LISTED_MS = 10.0             # poll_gauge.hpp lists only the stretches between two asks of this many ms or more (kRecordedMs)
GAUGE_AGREE_MS = 5.0               # the gauge's teardown and the core's exit line's seen_to_returned_ms time the same stretch (the first yes to the end of run()): read as agreeing within this
HEALTH_KEYS = ("vram_dedicated_used_mb", "vram_dedicated_runtime_mb", "vram_dedicated_os_mb", "vram_dedicated_os_source", "vram_dedicated_os_age_s")   # /api/v1/system/health
CELLS = {
    "ltx25_uncensored": {
        "ticket": "Z-251",
        "model": "ltx25_uncensored_v1.1-Q6_K",              # the id the Studio and the Z-153 receipts use; engine_bridge FAMILY_SPECS matches it
        "baseline": "tools/baselines/ltx25_uncensored_short.json",
        "engine": "zethus-core",
        "core_floor_mb": 2000.0,                            # a core that ran the transformer holds far more than an idle one (about 0.3 GB)
    },
}


# ---------------------------------------------------------------------------------------------------- reading the session's files
def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def finite(value) -> bool:
    return is_number(value) and math.isfinite(value)


def result_of(receipt: dict) -> dict:
    return receipt.get("result") or {}


def request_of(receipt: dict) -> dict:
    return {k: v for k, v in (receipt.get("request") or {}).items() if k != "loras"}


def timeline_seconds(receipt: dict, event: str, phase: str | None = None) -> float | None:
    for entry in receipt.get("timeline") or []:
        if entry.get("event") != event:
            continue
        if phase is not None and (entry.get("phase") or entry.get("status")) != phase:
            continue
        value = entry.get("first_s")
        if isinstance(value, (int, float)):
            return float(value)
    return None


def rank(state) -> int:
    return LADDER.index(state) if state in LADDER else -1


# The core serves a two-stage size only (native/core/src/ipc_engine.cpp: "width and height must be nonzero multiples of 64"). The legacy engine snaps to 32 and
# accepts the checkpoint recipe's 832x480; the core refuses it (the first live attempt at this cell was rejected there, after the worker's text pre-stage had
# run, 38 s). The session therefore serves the baseline's geometry rounded UP to the core's multiple (832x480 -> 832x512, the size the direct drive used), says so
# in its record, and the judge holds the request and the clip to that size. The rule is read from the core's own source line by the self-test.
CORE_SIZE_MULTIPLE = 64
CORE_SIZE_RULE = "nonzero multiples of 64"


def states_size_rule(text: str, multiple: int = CORE_SIZE_MULTIPLE, rule: str = CORE_SIZE_RULE) -> bool:
    """Does the core's source still word the size rule the judge rounds to, and does the constant agree with the words?"""
    return rule in text and str(multiple) in rule


def core_size(frozen: dict) -> tuple[int, int]:
    """The geometry the core can serve for the baseline's: each side rounded up to the core's multiple."""
    up = lambda v: -(-int(v) // CORE_SIZE_MULTIPLE) * CORE_SIZE_MULTIPLE  # noqa: E731
    return up(frozen["width"]), up(frozen["height"])


def expected_request(cell: dict, frozen: dict) -> dict:
    """What the baseline freezes, as the runner's receipt spells a request."""
    return {"model_id": cell["model"], "prompt": frozen["prompt"], "negative_prompt": frozen.get("negative_prompt", ""), "steps": frozen["steps"],
            "resolution": "{}x{}".format(*core_size(frozen)), "seed": frozen["seed"], "format": "h264", "frames": frozen["frames"]}


def route_entry(table: dict, family: str) -> dict | None:
    rows = [r for r in (table.get("routes") or []) if r.get("family") == family]
    return rows[0] if len(rows) == 1 else None


def route_diff(repo: dict, prov: dict, family: str, state: str) -> tuple[bool, str]:
    """The provisional copy differs from the repository's table in this family's entry - qualification and reason - and in nothing else."""
    if {k: v for k, v in repo.items() if k != "routes"} != {k: v for k, v in prov.items() if k != "routes"}:
        return False, "the tables differ outside their routes list (version, comment, minimum_qualification or diagnostic routes)"
    a, b = repo.get("routes") or [], prov.get("routes") or []
    if [r.get("family") for r in a] != [r.get("family") for r in b]:
        return False, "the two tables do not list the same families in the same order"
    changed = [(x, y) for x, y in zip(a, b) if x != y]
    if len(changed) != 1:
        return False, f"{len(changed)} entries differ (exactly one - the family's - should)"
    x, y = changed[0]
    if x.get("family") != family:
        return False, f"the entry that differs is {x.get('family')!r}, not {family!r}"
    fields = {k for k in set(x) | set(y) if x.get(k) != y.get(k)}
    if not fields <= {"qualification", "reason"}:
        return False, f"fields other than qualification and reason differ: {sorted(fields)}"
    if y.get("qualification") != state:
        return False, f"the copy reads {y.get('qualification')!r}, not {state!r}"
    if not (rank(x.get("qualification")) < rank(state)):
        return False, f"the repository's entry already reads {x.get('qualification')!r}: nothing was provisional"
    if not str(y.get("reason", "")).startswith(str(x.get("reason", ""))) or "provisional copy" not in str(y.get("reason", "")):
        return False, "the copy's reason is not the entry's own reason followed by the provisional note"
    return True, f"{family}: {x.get('qualification')} -> {state}; fields changed {sorted(fields)}; every other entry and key identical"


def facts(receipt: dict) -> dict:
    """One job's figures as its receipt carries them (None where a field is absent)."""
    res, timing, vram, core = result_of(receipt), receipt.get("timing") or {}, receipt.get("vram") or {}, receipt.get("core_vram") or {}
    phase_ms, breakdown, staging = res.get("phase_ms") or {}, res.get("prestage_breakdown") or {}, res.get("staging") or {}
    cpu = cpu_summary(receipt)
    ram = ((receipt.get("conditions") or {}).get("host_ram") or {})
    return {
        "end_to_end_s": timing.get("end_to_end_s"), "dispatch_to_started_s": timing.get("dispatch_to_started_s"),
        "first_step_after_dispatch_s": timing.get("first_step_after_dispatch_s"), "denoise_span_s": timing.get("denoise_span_s"),
        "steady_step_ms": timing.get("steady_step_ms"), "prestage_ms": timing.get("prestage_ms"),
        "cold_load_ms": phase_ms.get("cold_load"), "text_encode_ms": phase_ms.get("text_encode"), "denoise_ms": phase_ms.get("denoise"),
        "vae_decode_ms": phase_ms.get("vae_decode"), "audio_vocoder_ms": phase_ms.get("audio_vocoder"),
        "hit": (staging.get("text_cache") or {}).get("hit"), "encode_ms": (breakdown.get("phases_ms") or {}).get("encode_ms"),
        "worker_peak_mb": vram.get("peak_dedicated_mb"), "spill_mb": vram.get("peak_shared_spill_mb"),
        "adapter_before_mb": (vram.get("adapter_before") or {}).get("dedicated_mb"), "adapter_after_mb": (vram.get("adapter_after") or {}).get("dedicated_mb"),
        "core_peak_mb": core.get("peak_dedicated_mb"), "core_shared_mb": core.get("peak_shared_mb"), "core_samples": core.get("samples"),
        "result_peak_mb": res.get("vram_dedicated_peak_mb"), "resident_budget_mb": res.get("resident_budget_mb"),
        "blocks_resident": res.get("blocks_resident"), "resident_blocks_mb": res.get("vram_resident_blocks_mb"),
        "cpu_before_pct": cpu["before_mean_pct"] if cpu["recorded"] else None, "cpu_during_pct": cpu["during_mean_pct"] if cpu["recorded"] else None,
        "ram_available_before_mb": (ram.get("before_dispatch") or {}).get("available_mb"), "ram_available_after_mb": (ram.get("after_job") or {}).get("available_mb"),
    }


# ---------------------------------------------------------------------------------------------------- the core's own log (Z-267, Z-268)
# The core writes two lines per family job to its log (native/core/include/zethus/core/ipc/trace.hpp): how the job's exit was spent, and what the plugin held on
# the device at each phase boundary and after each denoise step, with the operating system's own reading of the process beside it where the platform has one.
# A session keeps the log (core_stderr.log, next to legs.json); this reads the lines back. Both sides hold the grammar: the core's own test spells one line of
# each kind as a literal (native/tests/core/ipc_trace_test.cpp), and the self-test here parses those literals with this reader.
CORE_JOB_LINE = re.compile(r"^\[core\] job (?P<job>\S+) (?P<what>exit|device_memory)(?: (?P<rest>.*))?$")
EXIT_COMMON = ("model_free_ms", "model_frees", "model_freed_mb")
EXIT_KEYS = {"cancel": ("flag_to_seen_ms", "seen_to_returned_ms", "flag_to_returned_ms") + EXIT_COMMON,
             "completion": ("marker_to_returned_ms",) + EXIT_COMMON}
EXIT_KIND = {"cancel": "cancelled", "completion": "completed"}
MIN_DEVICE_SAMPLES = 6        # a cancel at denoise:3 still passes the phase boundaries up to the denoise and three steps
ARITHMETIC_SLACK_MS = 0.25    # the line prints one decimal: two rounded figures and their rounded sum can differ by this
LAYER_SLACK_MS = 1.0          # the core's clock and the runner's are one machine's, read in different processes


def _device_of(rest: str) -> dict:
    """The JSON of a device_memory line, with its timeline's rows made into dicts (a row of 4 numbers has the plugin's count alone, a row of 7 the system's reading too)."""
    try:
        raw = json.loads(rest)
    except ValueError:
        return {"error": "the device-memory line is not JSON"}
    if not isinstance(raw, dict):
        return {"error": "the device-memory line is not an object"}
    out: dict = {"counted": raw.get("counted") is True}
    if not out["counted"]:
        return out
    rows, malformed = [], 0
    for row in raw.get("timeline") or []:
        if (isinstance(row, list) and len(row) in (4, 7) and is_number(row[0]) and isinstance(row[1], str) and is_number(row[2])
                and all(is_number(v) for v in row[3:])):
            item = {"t": float(row[0]), "phase": row[1], "step": int(row[2]), "live_mb": float(row[3])}
            if len(row) == 7:
                item.update(os_local_mb=float(row[4]), os_budget_mb=float(row[5]), os_shared_mb=float(row[6]))
            rows.append(item)
        else:
            malformed += 1
    out.update(samples=raw.get("samples"), peak_mb=raw.get("peak_mb"), os=raw.get("os") is True, adapter=raw.get("adapter"), timeline=rows, malformed_rows=malformed)
    return out


def parse_core_log(text: str) -> dict[str, dict]:
    """The core's per-job lines in core_stderr.log -> {job id: {"exit": {kind, key: ms|count|MB}, "device": {...}}}. Any other line of the log is ignored."""
    jobs: dict[str, dict] = {}
    for raw in text.splitlines():
        m = CORE_JOB_LINE.match(raw.strip())
        if not m:
            continue
        entry = jobs.setdefault(m.group("job"), {})
        rest = m.group("rest") or ""
        if m.group("what") == "exit":
            fields: dict = {}
            for word in rest.split():
                key, eq, value = word.partition("=")
                if not eq:
                    continue
                if key == "kind":
                    fields[key] = value
                else:
                    try:
                        fields[key] = float(value)
                    except ValueError:
                        fields[key] = None
            entry["exit"] = fields
        else:
            entry["device"] = _device_of(rest)
    return jobs


def exit_consistency(kind: str, ex: dict, runner_latency_ms) -> tuple[bool, str]:
    """The exit line against itself and, for a cancel, against the runner's own timing: the layers nest (the core's share of a cancel cannot be longer than what the
    runner saw from its request to the terminal event), and the transformer's free is a part of the unwind or the tail it happened in."""
    if not ex:
        return False, "no exit line"
    free = ex.get("model_free_ms")
    if kind == "cancel":
        seen, unwound, total = ex.get("flag_to_seen_ms"), ex.get("seen_to_returned_ms"), ex.get("flag_to_returned_ms")
        if not all(is_number(v) for v in (seen, unwound, total, free)):
            return False, "a figure of the cancel's exit line is missing"
        problems = []
        if abs((seen + unwound) - total) > ARITHMETIC_SLACK_MS:
            problems.append(f"flag->seen {seen} + seen->returned {unwound} is not flag->returned {total}")
        if free > unwound + LAYER_SLACK_MS:
            problems.append(f"the transformer's free ({free}) is longer than the unwind it is part of ({unwound})")
        if not is_number(runner_latency_ms):
            problems.append("the runner's own latency is not in the receipt")
        elif total > runner_latency_ms + LAYER_SLACK_MS:
            problems.append(f"the core's flag->returned ({total}) is longer than the runner's request->terminal event ({runner_latency_ms})")
        return not problems, "; ".join(problems) or f"flag->seen {seen} + seen->returned {unwound} = {total}; free {free} within the unwind; the runner saw {runner_latency_ms}"
    tail = ex.get("marker_to_returned_ms")
    if not all(is_number(v) for v in (tail, free)):
        return False, "a figure of the completion's exit line is missing"
    if free > tail + LAYER_SLACK_MS:
        return False, f"the transformer's free ({free}) is longer than the tail it is part of ({tail})"
    return True, f"the free {free} ms is within the tail {tail} ms"


# ---------------------------------------------------------------------------------------------------- the core's shared GPU memory: one bar (Z-281)
def own_shared_peak(dev: dict | None) -> float | None:
    """The highest shared-GPU-memory figure in the core's own device-memory timeline, the system's reading of the core's process at each phase boundary and after each
    denoise step. None when the line carries no system reading: the platform has no reader, the plugin did not count, or the job has no line."""
    shared = [row["os_shared_mb"] for row in (dev or {}).get("timeline") or [] if is_number(row.get("os_shared_mb"))]
    return max(shared) if shared else None


def core_shared_excess(peak_mb: float) -> float:
    """The standing formula (AGENTS.md rule 4) on the core's process: the shared GPU memory it holds beyond the 256 MiB floor the runtime keeps there and the at most 80 MB of pinned
    host memory its own staged transfers hold. The 80 MB is Z-268's contract bound, not a measurement, and every line that uses it says so. Never negative; a leg passes at exactly 0.0."""
    return max(0.0, peak_mb - CORE_PINNED_BOUND_MB - CORE_SHARED_FLOOR_MB)


def core_shared_judgement(core_vram: dict | None, dev: dict | None) -> dict:
    """The one bar this file holds the core's shared GPU memory to: the leg's check and the reading's judged spill both come from here (Z-281).

    Two measurements of the same process exist and neither hides the other (MAILBOX msg-096 section 4, msg-099 section 1): the runner's counter of the core, read about every 5 s
    (`core_vram.peak_shared_mb`), and the core's own device-memory line, the system's reading taken at each phase boundary and after each denoise step. The core's own samples can
    miss a transient: in the 21:16 window's c1 they peaked at 93.5 MB while the runner's counter read 314.7 MB between them. So the judged peak is the larger of the two, and the
    runner's counter has to be there: without a shared figure from it the larger is unknown, and the core's own reading does not stand in alone. A line with no system reading in it
    (an uninstrumented reading) leaves the counter the whole of it, and the 80 MB bound is named as a contract bound. `excess_mb` is the formula on the judged peak; a leg is `within`
    only at exactly 0.0, so an excess of a hundredth of a megabyte is shown as 0.1 and never as 0.0."""
    sampled = (core_vram or {}).get("peak_shared_mb")
    sampled = float(sampled) if is_number(sampled) else None
    own = own_shared_peak(dev)
    figures = [x for x in (sampled, own) if x is not None]
    peak = max(figures) if figures else None
    source = None if peak is None else ("own" if own is not None and (sampled is None or own >= sampled) else "sampled")
    raw = None if peak is None else core_shared_excess(peak)
    shown = None if raw is None else (0.0 if raw == 0.0 else max(round(raw, 1), 0.1))
    if peak is None:
        basis = "the core's shared GPU memory is unread: the runner's counter carries no shared figure and the core's own line carries no system reading"
    elif own is None:
        basis = f"the runner's 5 s counter, {sampled:.1f} MB (the core's own line carries no system reading: an uninstrumented reading)"
    elif sampled is None:
        basis = (f"the core's own reading, {own:.1f} MB at its phase samples (the runner's counter carries no shared figure, and the core's own samples can miss a transient, "
                 f"so the own reading does not stand in alone)")
    else:
        basis = (f"the larger of the runner's 5 s counter ({sampled:.1f} MB) and the core's own reading ({own:.1f} MB at its phase samples), {peak:.1f} MB, "
                 f"the {'core' if source == 'own' else 'runner'}'s")
    detail = basis if peak is None else (f"{basis}, less the {CORE_PINNED_BOUND_MB:.0f} MB contract bound (Z-268: the HIP staging ring, 4 x 16 MiB, and one piece in flight) "
                                           f"and the {CORE_SHARED_FLOOR_MB:.0f} MiB floor: judged spill {shown:.1f} MB")
    return {"sampled_mb": sampled, "own_mb": own, "peak_mb": peak, "source": source, "excess_mb": shown, "within": sampled is not None and raw == 0.0, "detail": detail}


def ledger_faults(ledgers, leg_ids: list[str], core_pid) -> list[str]:
    """What is wrong with the session's ledgers (gpu_ledger.py documents: who holds the card, by process): one before and one after every job that ran, in the order
    the jobs ran, each read, each from the core this session started, each adding up. Empty when they are sound."""
    if not isinstance(ledgers, list):
        return ["the record carries no list of ledgers"]
    want = [f"{when}_{leg}" for leg in leg_ids for when in ("before", "after")]
    got = [entry.get("label") if isinstance(entry, dict) else None for entry in ledgers]
    problems = [] if got == want else [f"the ledgers are {got}, the jobs that ran call for {want}"]
    for entry in ledgers:
        if not isinstance(entry, dict):
            problems.append(f"a ledger that is not an object: {entry!r}")
            continue
        label = entry.get("label")
        if entry.get("schema") != LEDGER_SCHEMA:
            problems.append(f"{label}: schema {entry.get('schema')!r}, not {LEDGER_SCHEMA!r}")
        if entry.get("read_ok") is not True:
            problems.append(f"{label}: the per-process counters could not be read")
            continue
        if entry.get("core_pid") != core_pid:
            problems.append(f"{label}: read for core pid {entry.get('core_pid')!r}, the session's core is {core_pid!r}")
        roles, total = entry.get("roles") or {}, entry.get("total") or {}
        if set(roles) != set(LEDGER_ROLES) or not all(is_number((roles.get(n) or {}).get(k)) and roles[n][k] >= 0.0 for n in LEDGER_ROLES for k in ("dedicated_mb", "shared_mb")):
            problems.append(f"{label}: the roles are not {list(LEDGER_ROLES)}, each with its dedicated and shared MB")
            continue
        for key in ("dedicated_mb", "shared_mb"):
            added = sum(roles[n][key] for n in LEDGER_ROLES)
            if not is_number(total.get(key)) or abs(added - total[key]) > LEDGER_SUM_SLACK_MB:
                problems.append(f"{label}: the roles' {key} add up to {added:.1f}, the total says {total.get(key)!r}")
        if not (is_number(total.get("dedicated_mb")) and total["dedicated_mb"] > 0.0):
            problems.append(f"{label}: nothing is held on the card at all (the compositor alone holds more): the counters read nothing")
    return problems


# ---------------------------------------------------------------------------------------------------- the judgement
def judge(session: dict, legs: list[dict], baseline: dict, repo_table: dict | None, prov_table: dict | None, roots: list[Path],
          cell_key: str = "ltx25_uncensored", prov_file_sha: str | None = None, core_log: dict | None = None) -> tuple[list[tuple[str, bool, str]], dict]:
    """`session`: the record cell_session.ps1 writes (cell, tag, head, dirty_files, core_pid, core_alive_at_end, core_freshness_exit, allow_stale_core,
    code_changed_during, shim_lines, cancel_at, routes{mode, provisional_sha256, repo_sha256_before, repo_sha256_after, state}, geometry, record_version,
    record_errors, ledgers: the gpu_ledger.py documents, one before and one after every job). `legs`: one dict per job
    that ran - id (c1..c3), kind, exit and receipt (the loaded receipt), job_record (the gateway's own record of the job, when the session could read it).
    `core_log`: parse_core_log() of the session's core_stderr.log; a session with no core log fails the checks that name it."""
    cell = CELLS[cell_key]
    frozen, tol = baseline["frozen"], baseline["tolerances"]
    cap_mb = float(tol["memory"]["vram_dedicated_peak_mb_max"])
    cancel_ms = float(tol["cancel"]["cancel_latency_ms_max"])
    video = tol["video"]
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    by_id = {leg["id"]: leg for leg in legs}
    fx = {leg["id"]: facts(leg["receipt"]) for leg in legs}
    digest = lambda leg, s: ((leg["receipt"].get("latents") or {}).get(s) or {}).get("sha256")  # noqa: E731
    want_request = expected_request(cell, frozen)
    rw, rh = core_size(frozen)
    cancel_at = str(session.get("cancel_at") or "denoise:3")
    vae_cancel_at = str(session.get("vae_cancel_at") or VAE_CANCEL_AT)

    # 1. the session's own record
    head = str(session.get("head") or "")
    check("the session names the cell and the commit",
          session.get("cell") == cell_key and len(head) == 40 and all(c in "0123456789abcdef" for c in head),
          f"cell {session.get('cell')!r}, head {head[:12] or None}")
    dirty = session.get("dirty_files")
    check("the tree was clean under backend/ and native/ when the session began (the numbers belong to a commit)",
          isinstance(dirty, list) and not dirty, f"modified files: {dirty!r}")
    changed = session.get("code_changed_during")
    check("no file under backend/ or native/ changed on the tree while the session ran (a landing would move the code the numbers belong to)",
          isinstance(changed, list) and not changed, f"files changed between the session's start and its end: {changed!r}")
    check("the core is the build main describes (core_freshness.py exit 0, no -AllowStaleCore)",
          session.get("core_freshness_exit") == 0 and session.get("allow_stale_core") is False,
          f"freshness exit {session.get('core_freshness_exit')!r}, allow_stale_core {session.get('allow_stale_core')!r}")
    check("the gateway log carries no [rehearsal-shim] line (an official run injects nothing)", session.get("shim_lines") == 0,
          f"{session.get('shim_lines')!r} line(s)")
    geo = session.get("geometry")
    check("the session served the baseline's geometry rounded up to the core's multiple of 64 and says so in its record",
          geo == {"baseline": f"{frozen['width']}x{frozen['height']}", "requested": f"{rw}x{rh}", "multiple": CORE_SIZE_MULTIPLE},
          f"record {geo!r}; the baseline says {frozen['width']}x{frozen['height']}, the core serves {rw}x{rh}")

    # 2. the route the gateway read
    routes = session.get("routes") or {}
    if routes.get("mode") == "in_tree":
        entry = route_entry(repo_table or {}, cell_key)
        minimum = (repo_table or {}).get("minimum_qualification")
        check("the repository's own route entry already reads at least the table's minimum (the promotion was made; the run is in-tree)",
              bool(entry) and rank(entry.get("qualification")) >= rank(minimum) >= 0 and routes.get("repo_sha256_before") == routes.get("repo_sha256_after"),
              f"entry {entry.get('qualification') if entry else None!r}, minimum {minimum!r}")
    else:
        state = str(routes.get("state") or "e2e_verified")
        ok, why = (route_diff(repo_table, prov_table, cell_key, state) if repo_table and prov_table else (False, "a route table is missing"))
        check("the gateway read a provisional copy of the repository's route table that differs in this family's entry (qualification, reason) and nothing else",
              routes.get("mode") == "provisional" and ok, f"mode {routes.get('mode')!r}: {why}")
        check("the provisional copy the check read is the file the session wrote (its digest)",
              bool(routes.get("provisional_sha256")) and routes.get("provisional_sha256") == prov_file_sha,
              f"session {str(routes.get('provisional_sha256'))[:12]} | file {str(prov_file_sha)[:12]}")
        check("the repository's route table did not change while the session ran (its digest before and after)",
              bool(routes.get("repo_sha256_before")) and routes.get("repo_sha256_before") == routes.get("repo_sha256_after"),
              f"before {str(routes.get('repo_sha256_before'))[:12]} | after {str(routes.get('repo_sha256_after'))[:12]}")

    # 3. the plan, the runners, the request, the one core
    kinds = {i: by_id[i]["kind"] for i in by_id}
    missing = sorted(set(PLAN) - set(by_id))
    unknown = sorted(set(by_id) - set(PLAN))
    wrong = sorted(i for i in by_id if i in PLAN and kinds[i] != PLAN[i])
    check("every job the cell's plan names ran: c1 and c3 completions, c2 the cancel in the denoise, c4 the cancel inside the video VAE decode (a partial session is not the proof)",
          not missing and not unknown and not wrong,
          f"ran {sorted(by_id)}" + (f" | missing {missing}" if missing else "") + (f" | unknown {unknown}" if unknown else "") + (f" | wrong kind {wrong}" if wrong else ""))
    for leg in legs:
        r, i = leg["receipt"], leg["id"]
        check(f"{i}: the runner exited 0 and its own verdict on the receipt is PASS", leg.get("exit") == 0 and r.get("verdict") == "PASS",
              f"runner exit {leg.get('exit')!r}, verdict {r.get('verdict')!r}, outcome {r.get('outcome')!r}")
        got = request_of(r)
        check(f"{i}: the request is the baseline's frozen workload (model, prompt, negative, steps, resolution at the core's size, seed, frames, format)", got == want_request,
              "" if got == want_request else json.dumps({k: [got.get(k), want_request.get(k)] for k in set(got) | set(want_request) if got.get(k) != want_request.get(k)}, default=str)[:420])
    pids = {(leg["receipt"].get("core_vram") or {}).get("pid") for leg in legs}
    core_pid = session.get("core_pid")
    check("every job ran on the one core process the session started, and it was alive when the last job ended",
          len(pids) == 1 and None not in pids and 0 not in pids and pids == {core_pid} and session.get("core_alive_at_end") is True,
          f"core pids in the receipts {sorted(p for p in pids if p is not None)}, session core {core_pid!r}, alive at the end {session.get('core_alive_at_end')!r}")

    # 4. each completion: native hybrid, own text pre-stage, the clip
    entry = route_entry(repo_table or {}, cell_key) or {}
    split = list(entry.get("hybrid_components") or ["text_encoder"])
    completions = [leg for leg in legs if leg["kind"] == "completion"]
    for leg in completions:
        r, i, res = leg["receipt"], leg["id"], result_of(leg["receipt"])
        mode = res.get("execution_mode") or r.get("execution_mode")
        check(f"{i}: completed on the hybrid route, on the zethus core, for this family",
              r.get("outcome") == "job_completed" and mode == "hybrid" and r.get("execution_mode") == "hybrid" and res.get("engine") == cell["engine"]
              and res.get("family") == cell_key and res.get("produced_media") is True,
              f"outcome {r.get('outcome')!r}, execution_mode {mode!r}, engine {res.get('engine')!r}, family {res.get('family')!r}, produced_media {res.get('produced_media')!r}")
        routes_by = r.get("component_routes") or res.get("component_routes") or {}
        kernels = r.get("kernel_ids") or res.get("kernel_ids")
        check(f"{i}: the components ran where the route says (transformer native, text encoder in the worker, the route entry's own split)",
              routes_by.get("transformer") == "native" and routes_by.get("text_encoder") == "python_compatibility"
              and list(res.get("hybrid_components") or []) == split and isinstance(kernels, list) and bool(kernels) and all(str(k).startswith("hip.") for k in kernels),
              f"component_routes {json.dumps(routes_by)[:200]}, hybrid_components {res.get('hybrid_components')!r} (entry {split!r}), kernel_ids {kernels!r}")
        st = r.get("staged_text") or res.get("staged_text") or {}
        hs = st.get("hidden_states") or {}
        shape = hs.get("shape")
        mask = st.get("attention_mask") or {}
        staged = (res.get("staging") or {}).get("text_hidden_states") or {}
        # The admitted shapes are the core's own (ltx25_pipeline.cpp:329-341; the Z-197 trim): the prompt's rows only,
        # their count the mask's (staged_rows == prompt_tokens of a window the mask spans), or the whole window with its
        # mask still attached - the full padded length with NO mask is the one shape the core refuses, so a judge that
        # demanded every row staged was demanding the refused one (rerun 20261101-141130, DeepSeek's msg-123 (b)).
        rows = hs.get("staged_rows")
        check(f"{i}: the worker's text pre-stage staged the encoder's output (the prompt's rows of the [tokens, 3840, 49] window with their mask, or the whole window with its mask, all finite)",
              isinstance(shape, list) and len(shape) == 3 and shape[1:] == [3840, 49]
              and mask.get("tokens") == shape[0] and is_number(mask.get("prompt_tokens")) and 0 < mask["prompt_tokens"] <= shape[0]
              and is_number(rows) and 0 < rows <= shape[0] and (rows == shape[0] or rows == mask.get("prompt_tokens"))
              and staged.get("shape") == [rows, 3840, 49] and hs.get("all_finite") is True and staged.get("sha256"),
              f"shape {shape!r}, staged_rows {rows!r}, mask {mask!r}, staged tensor {staged.get('shape')!r}, all_finite {hs.get('all_finite')!r}")
        media = r.get("media") or {}
        v, a = media.get("video") or {}, media.get("audio") or {}
        geometry = (v.get("width") == rw and v.get("height") == rh and v.get("fps") == video["fps_exact"]
                    and media.get("frames_decoded") == frozen["frames"] and a.get("sample_rate") == video["audio_sample_rate_exact"] and not media.get("decode_errors"))
        check(f"{i}: the clip is the baseline's geometry and audio ({rw}x{rh}: the baseline's {frozen['width']}x{frozen['height']} at the core's size, {frozen['frames']} frames decoded, {video['fps_exact']:g} fps, "
              f"audio {video['audio_sample_rate_exact']} Hz, a clean decode)", geometry, f"video {json.dumps(v)}, audio {json.dumps(a)}, decoded {media.get('frames_decoded')!r}, errors {media.get('decode_errors')!r}")
        check(f"{i}: the core's own qualification for the family reads at least e2e_verified",
              rank(res.get("qualification")) >= rank("e2e_verified"), f"result.qualification {res.get('qualification')!r}")

    # 5. the worker's own text pre-stage, and the cache
    c1, c3 = by_id.get("c1"), by_id.get("c3")
    if c1 is not None:
        f1 = fx["c1"]
        check("c1: the first job encoded - the text cache missed and the encode phase was timed (the worker's own pre-stage ran the encoder)",
              f1["hit"] is False and is_number(f1["encode_ms"]) and f1["encode_ms"] > 0, f"hit {f1['hit']!r}, encode {f1['encode_ms']!r} ms")
    if c3 is not None:
        f3 = fx["c3"]
        check("c3: the text cache hit - no encode phase ran (the bytes staged are the cache's)",
              f3["hit"] is True and f3["encode_ms"] is None, f"hit {f3['hit']!r}, encode {f3['encode_ms']!r} ms")
    for stage in STAGES:
        d1, d3 = (digest(c1, stage) if c1 else None), (digest(c3, stage) if c3 else None)
        check(f"{stage}: c1 and c3 have byte-identical latents (a cache hit stages the bytes an encode makes, and the core is deterministic across a cancel)",
              bool(d1) and d1 == d3, f"c1 {str(d1)[:12]} | c3 {str(d3)[:12]}")

    def find_latent(receipt: dict, stage: str) -> Path | None:
        name = ((receipt.get("latents") or {}).get(stage) or {}).get("file")
        if not name:
            return None
        for root in roots:
            candidate = Path(name) if Path(name).is_absolute() else root / name
            if candidate.is_file():
                return candidate
        return None

    if c1 is not None:
        for stage in STAGES:
            what = f"c1's {stage} latent file is there, matches the digest its receipt names, is finite and not all zero"
            path = find_latent(c1["receipt"], stage)
            if path is None:
                check(what, False, f"no file {((c1['receipt'].get('latents') or {}).get(stage) or {}).get('file')!r}")
                continue
            try:
                values, _entry = read_tensor(path)
            except (OSError, ValueError, KeyError) as exc:
                check(what, False, f"{type(exc).__name__}: {exc}")
                continue
            stats = describe(values)
            actual = sha256_of(path)
            check(what, actual == digest(c1, stage) and stats["finite"] and not stats["all_zero"],
                  f"{stats['count']} values, {stats['nonfinite']} not finite, max |x| {stats['max_abs']:.4g}, file {actual[:12]}")

    # 6. the memory bar, every job
    jobs = core_log or {}
    for leg in legs:
        r, i, res = leg["receipt"], leg["id"], result_of(leg["receipt"])
        v, cv = r.get("vram") or {}, r.get("core_vram") or {}
        events = r.get("event_counts") or {}
        check(f"{i}: the judged shared spill is 0.0 MB, the accounting is named and nothing flagged a violation",
              is_number(v.get("peak_shared_spill_mb")) and v["peak_shared_spill_mb"] == 0.0 and v.get("shared_accounting") == "pinned"
              and r.get("vram_shared_mb") == 0.0 and "vram_violation" not in events and isinstance(v.get("samples"), int) and v["samples"] >= 3,
              f"peak spill {v.get('peak_shared_spill_mb')!r} MB, accounting {v.get('shared_accounting')!r}, vram_shared_mb {r.get('vram_shared_mb')!r}, "
              f"vram_violation events {events.get('vram_violation', 0)}, samples {v.get('samples')!r}")
        # Z-325's c2: the runner's counter samples about every 5 s, so a 7.7 s job can get one sample - taken before the transformer is on the
        # card - while the core's own device_memory rows hold the real figure. Read the larger of the two, as the peak-dedicated line below
        # already reads all three sources: a core that never held the card is still caught, and a short job is not red on the counter's cadence.
        core_sampled_peak = cv.get("peak_dedicated_mb")
        core_reported_peak = res.get("vram_dedicated_peak_mb")
        core_peaks = [x for x in (core_sampled_peak, core_reported_peak) if is_number(x)]
        check(f"{i}: the core's own counters were sampled and show it held the card's memory (past {cell['core_floor_mb']:.0f} MB, an idle core's few hundred)",
              bool(core_peaks) and max(core_peaks) >= cell["core_floor_mb"],
              f"core pid {cv.get('pid')!r}, {cv.get('samples')!r} samples, sampled peak {core_sampled_peak!r} MB, "
              f"the core's own reported peak {core_reported_peak!r} MB")
        shared = core_shared_judgement(cv, (jobs.get(str(r.get("job_id"))) or {}).get("device"))
        check(f"{i}: the core's own shared GPU memory is inside the standing formula (shared - {CORE_PINNED_BOUND_MB:.0f} MB contract bound - {CORE_SHARED_FLOOR_MB:.0f} MiB floor is 0.0)",
              shared["within"], shared["detail"])
        figures = {k: x for k, x in (("worker", v.get("peak_dedicated_mb")), ("core sampled", cv.get("peak_dedicated_mb")), ("core result", res.get("vram_dedicated_peak_mb")))
                   if is_number(x)}
        check(f"{i}: peak dedicated memory is within the baseline's cap ({cap_mb:.0f} MB) - the worker's, the core's sampled and the core's own reported peak",
              "core sampled" in figures and max(figures.values()) <= cap_mb, ", ".join(f"{k} {x}" for k, x in figures.items()) + " MB")

    # 7. the cancels: c2 in the denoise (the phase that asks whether the job was cancelled before every block), c4 inside the video VAE decode (a phase that asks nowhere yet, so a
    # cancel waits for the rest of it). CONFORMANCE.md section 7 names no phase (msg-096): both are held to the same bound, and c4 is held to the phase it names.
    for leg_id, target, phase_rule in (("c2", cancel_at, None), ("c4", vae_cancel_at, VAE_CANCEL_PHASE)):
        cx = by_id.get(leg_id)
        if cx is None:
            continue
        r = cx["receipt"]
        cancel = r.get("cancel") or {}
        trig = cancel.get("trigger") or {}
        want_status, _, want_step = target.partition(":")
        check(f"{leg_id}: the job ended cancelled on the requested step ({target}) and produced no clip",
              r.get("outcome") == "job_cancelled" and cancel.get("requested") == target and trig.get("status") == want_status and (phase_rule is None or want_status == phase_rule)
              and is_number(trig.get("step")) and trig["step"] >= int(want_step or 0) and cancel.get("http") == 200 and not result_of(r).get("produced_media")
              and not r.get("media") and (r.get("event_counts") or {}).get("cancel_ack", 0) >= 1,
              f"outcome {r.get('outcome')!r}, requested {cancel.get('requested')!r}" + (f" (the leg is the {phase_rule} phase's)" if phase_rule else "")
              + f", fired on {json.dumps(trig)}, http {cancel.get('http')!r}, cancel_ack {(r.get('event_counts') or {}).get('cancel_ack', 0)}")
        latency = r.get("cancel_latency_ms")
        wanted = f"cancel unwound within {int(cancel_ms)} ms"
        runner_held = any(c.get("name") == wanted and c.get("ok") is True for c in (r.get("checks") or []))
        check(f"{leg_id}: the cancel unwound within the baseline's bound ({cancel_ms:g} ms), and the runner held it to the same bound",
              is_number(latency) and latency <= cancel_ms and runner_held, f"cancel_latency_ms {latency!r}, the runner's own check {wanted!r} {'present and green' if runner_held else 'missing or red'}")
    c4 = by_id.get("c4")
    if c4 is not None:
        rows = (((core_log or {}).get(str(c4["receipt"].get("job_id"))) or {}).get("device") or {}).get("timeline") or []
        landed = rows[-1]["phase"] if rows else None
        check(f"c4: the cancel landed inside the video VAE decode - the last phase of the core's own device-memory timeline for the job is {VAE_CANCEL_PHASE} (a trigger that fired late, "
              f"in a phase after it, would have timed another phase's cancel)", landed == VAE_CANCEL_PHASE, f"the timeline ends in {landed!r} ({len(rows)} rows)")

    # 8. the machine's conditions
    for leg in legs:
        r, i = leg["receipt"], leg["id"]
        cpu = cpu_summary(r)
        ram = ((r.get("conditions") or {}).get("host_ram") or {})
        before, after = ram.get("before_dispatch") or {}, ram.get("after_job") or {}
        check(f"{i}: the machine's CPU load and host RAM were recorded around the job (msg-031, Z-195)",
              cpu["recorded"] and is_number(before.get("available_mb")) and is_number(after.get("available_mb")),
              (f"cpu before {cpu['before_mean_pct']}% / during {cpu['during_mean_pct']}%" if cpu["recorded"] else f"cpu not recorded: {cpu['error'] or 'no windows'}")
              + f" | RAM available {before.get('available_mb')} -> {after.get('available_mb')} MB")

    # 9. the core's own account of each job (the Z-267 and Z-268 instruments): present, ordered, and consistent with what the runner measured around the core
    for leg in legs:
        r, i = leg["receipt"], leg["id"]
        kind = leg["kind"] if leg["kind"] in EXIT_KEYS else "completion"
        entry = jobs.get(str(r.get("job_id"))) or {}
        ex, dev = entry.get("exit") or {}, entry.get("device") or {}
        want = EXIT_KIND[kind]
        absent = [k for k in EXIT_KEYS[kind] if not is_number(ex.get(k))]
        check(f"{i}: the core's own log reports the job's exit ({want}) with its timings (the instrument is in the build the session ran)",
              ex.get("kind") == want and not absent,
              f"job {r.get('job_id')!r}: exit line {'present' if ex else 'absent'}, kind {ex.get('kind')!r}" + (f", missing {absent}" if ex and absent else ""))
        rows = dev.get("timeline") or []
        times, phases = [row["t"] for row in rows], {row["phase"] for row in rows}
        largest = max((row["live_mb"] for row in rows), default=0.0)
        in_order = times == sorted(times) and all(row["live_mb"] >= 0.0 for row in rows)
        check(f"{i}: the core's own log carries the plugin's device-memory timeline (counted, at least {MIN_DEVICE_SAMPLES} samples across the phases, in time order, a peak no lower than any count)",
              dev.get("counted") is True and not dev.get("malformed_rows") and dev.get("samples") == len(rows) and len(rows) >= MIN_DEVICE_SAMPLES
              and {"cold_load", "denoise"} <= phases and in_order and is_number(dev.get("peak_mb")) and dev["peak_mb"] + 0.1 >= largest,
              f"counted {dev.get('counted')!r}, samples {dev.get('samples')!r} of {len(rows)} rows ({dev.get('malformed_rows', 0)} malformed), phases {sorted(phases)}, "
              f"in order {in_order}, peak {dev.get('peak_mb')!r} MB against a largest count of {largest:.1f} MB" + (f" | {dev['error']}" if dev.get("error") else ""))
        consistent, why = exit_consistency(kind, ex, r.get("cancel_latency_ms"))
        check(f"{i}: the core's exit figures add up and sit inside what the runner measured around them", consistent, why)

    # 10. the record's own health, and who held the card (the ledgers: one before and one after every job)
    errors = session.get("record_errors")
    check("the session's record was written without a failed read (record_errors is empty): a read that failed is named there, never a silent zero",
          isinstance(errors, list) and not errors, f"record_errors {errors!r}")
    check(f"the record is version {RECORD_VERSION}, the one that carries the failed-read list and the ledgers", session.get("record_version") == RECORD_VERSION,
          f"record_version {session.get('record_version')!r}")
    ledger_problems = ledger_faults(session.get("ledgers"), [leg["id"] for leg in legs], session.get("core_pid"))
    check("the session read who holds the card, by process, before and after every job (gpu_ledger.py: the counters the lease reads), and every reading is sound",
          not ledger_problems,
          ("; ".join(ledger_problems[:4]) + (f" (and {len(ledger_problems) - 4} more)" if len(ledger_problems) > 4 else "")) if ledger_problems
          else f"{len(session.get('ledgers') or [])} readings")

    report = {"cell": cell_key, "ticket": cell["ticket"],
              "legs": [{"id": leg["id"], "kind": leg["kind"], "job_id": leg["receipt"].get("job_id"), "receipt": leg["receipt"].get("_path"), **fx[leg["id"]],
                        "host_memory_before": leg.get("host_memory_before"), "latent_sha256": {st: digest(leg, st) for st in STAGES},
                        "job_record": leg.get("job_record"), "core_exit": (jobs.get(str(leg["receipt"].get("job_id"))) or {}).get("exit"),
                        "core_device": (jobs.get(str(leg["receipt"].get("job_id"))) or {}).get("device")} for leg in legs]}
    report["readings"] = readings(fx, baseline)
    report["core_readings"] = core_readings(legs, jobs)
    report["ledger_readings"] = ledger_readings(session.get("ledgers"), fx, [leg["id"] for leg in legs])
    return checks, report


def readings(fx: dict[str, dict], baseline: dict) -> dict:
    """What the session reads off the receipts. Never judged: the legacy route's receipts are of another day and another machine state."""
    runs = ((baseline.get("measured") or {}).get("runs") or [])
    cold = next((r for r in runs if "cold" in str(r.get("note", "")) or "first job" in str(r.get("note", ""))), runs[0] if runs else {})
    warm = next((r for r in runs if r is not cold), {})

    def ratio(a, b):
        return round(a / b, 2) if is_number(a) and is_number(b) and b else None

    c1, c3 = fx.get("c1") or {}, fx.get("c3") or {}
    legacy = {"cold_end_to_end_s": cold.get("end_to_end_s"), "warm_end_to_end_s": warm.get("end_to_end_s"),
              "cold_denoise_s": cold.get("denoise_span_s"), "warm_denoise_s": warm.get("denoise_span_s"),
              "source": "tools/baselines/ltx25_uncensored_short.json measured.runs (the Z-153 receipts of 2026-10-30, execution_mode legacy)"}
    d3 = c3.get("denoise_ms")
    started = [fx[i].get("dispatch_to_started_s") for i in ("c1", "c2", "c3") if i in fx]
    return {"legacy": legacy,
            "c1_end_to_end_speedup_vs_legacy_cold": ratio(legacy["cold_end_to_end_s"], c1.get("end_to_end_s")),
            "c3_end_to_end_speedup_vs_legacy_warm": ratio(legacy["warm_end_to_end_s"], c3.get("end_to_end_s")),
            "c3_denoise_speedup_vs_legacy_warm": ratio(legacy["warm_denoise_s"], d3 / 1000.0 if is_number(d3) else None),
            "dispatch_to_started_s": {i: fx[i].get("dispatch_to_started_s") for i in ("c1", "c2", "c3") if i in fx},
            "first_job_vs_second_started_s": (round(started[0] - started[1], 2) if len(started) >= 2 and all(is_number(s) for s in started[:2]) else None)}


def memory_reading(dev: dict, core_vram: dict) -> dict:
    """What the core's device-memory line says about a job's shared GPU memory, read against the plugin's own count at the same instants.

    Each sample carries the plugin's count of what it asked the device for (live) and, where the platform has a reader, the operating system's account of the
    process at the same moment: what it holds on the card (local), the budget it is granted there, and what it holds in shared GPU memory. The process holds
    `local + shared` on the GPU side; the plugin asked for `live`; the rest, the gap, is the driver's and the runtime's own (a context, kernels, vendor workspaces).
    Between the first sample and the one where the shared figure peaks:

        a rise of the shared figure with the gap unchanged is allocations the plugin asked for that the system placed in system memory (the card could not hold them);
        a rise of the gap is memory the plugin never asked for.

    The split is exact to the sampling points (every phase boundary and every denoise step), not to the runner's 5 s counters."""
    rows = dev.get("timeline") or []
    judged = core_shared_judgement(core_vram, dev)
    out = {"counted": bool(dev.get("counted")), "samples": len(rows), "plugin_peak_mb": dev.get("peak_mb"), "adapter": dev.get("adapter"), "os": False,
           "sampled_core_peak_shared_mb": core_vram.get("peak_shared_mb"), "judged_peak_mb": judged["peak_mb"], "judged_source": judged["source"],
           "judged_spill_mb": judged["excess_mb"], "table": []}
    seen = [row for row in rows if "os_shared_mb" in row]
    if not seen:
        return out
    gap = lambda row: row["os_local_mb"] + row["os_shared_mb"] - row["live_mb"]  # noqa: E731
    base = seen[0]
    peak = max(seen, key=lambda row: row["os_shared_mb"])
    growth = peak["os_shared_mb"] - base["os_shared_mb"]
    gap_growth = gap(peak) - gap(base)
    unrequested = min(max(gap_growth, 0.0), max(growth, 0.0))
    tightest = min(seen, key=lambda row: row["os_budget_mb"] - row["os_local_mb"])
    picked, last_phase = [], None
    for index, row in enumerate(seen):
        if row["phase"] != last_phase or row is peak or index == len(seen) - 1:
            picked.append(row)
        last_phase = row["phase"]
    out.update(os=True, shared_base_mb=base["os_shared_mb"], shared_peak_mb=peak["os_shared_mb"], shared_peak_at={"phase": peak["phase"], "step": peak["step"], "t": peak["t"]},
               shared_growth_mb=round(growth, 1), gap_base_mb=round(gap(base), 1), gap_peak_mb=round(gap(peak), 1), gap_growth_mb=round(gap_growth, 1),
               placed_in_shared_mb=round(max(growth, 0.0) - unrequested, 1), never_asked_for_mb=round(unrequested, 1),
               local_max_mb=max(row["os_local_mb"] for row in seen), budget_min_mb=min(row["os_budget_mb"] for row in seen),
               headroom_min_mb=round(tightest["os_budget_mb"] - tightest["os_local_mb"], 1),
               headroom_min_at={"phase": tightest["phase"], "step": tightest["step"], "t": tightest["t"]},
               table=[{"t": row["t"], "phase": row["phase"], "step": row["step"], "plugin_mb": row["live_mb"], "card_mb": row["os_local_mb"], "budget_mb": row["os_budget_mb"],
                       "shared_mb": row["os_shared_mb"], "gap_mb": round(gap(row), 1)} for row in picked])
    return out


def core_readings(legs: list[dict], jobs: dict[str, dict]) -> dict:
    """Per leg, what the core's own log says, set beside what the other layers measured."""
    out = {}
    for leg in legs:
        r = leg["receipt"]
        entry = jobs.get(str(r.get("job_id"))) or {}
        ex, dev = entry.get("exit") or {}, entry.get("device") or {}
        reading = {"kind": leg["kind"], "exit": dict(ex), "memory": memory_reading(dev, r.get("core_vram") or {})}
        if leg["kind"] == "cancel":
            reading["layers"] = {"runner_ms": r.get("cancel_latency_ms"), "worker_ms": (leg.get("job_record") or {}).get("cancel_latency_ms"),
                                 "core_flag_to_seen_ms": ex.get("flag_to_seen_ms"), "core_seen_to_returned_ms": ex.get("seen_to_returned_ms"),
                                 "core_flag_to_returned_ms": ex.get("flag_to_returned_ms"), "model_free_ms": ex.get("model_free_ms")}
            rows = dev.get("timeline") or []
            # where the cancel found the job: the last row the core's device-memory timeline reached (a row is written at every phase boundary and after every denoise step)
            reading["landed_in"] = {"phase": rows[-1]["phase"], "step": rows[-1]["step"], "t": rows[-1]["t"]} if rows else None
        out[leg["id"]] = reading
    return out


def table(report: dict) -> list[str]:
    def cell(v, width=9, nd=1):
        return f"{'-':>{width}}" if v is None else (f"{v:>{width}.{nd}f}" if isinstance(v, (int, float)) else f"{str(v):>{width}}")
    lines = [f"  {'job':3s} {'kind':10s} {'e2e_s':>8s} {'start_s':>8s} {'coldload':>9s} {'prestage':>9s} {'hit':>5s} {'denoise_s':>9s} {'step_ms':>8s} "
             f"{'core_pk':>9s} {'core_shr':>9s} {'wrk_pk':>8s} {'cpu%':>11s} {'ram_gb b>a':>12s}"]
    for j in report["legs"]:
        cpu = "-" if j["cpu_before_pct"] is None else f"{j['cpu_before_pct']:g}/{j['cpu_during_pct']:g}"
        ram = "-" if not (is_number(j["ram_available_before_mb"]) and is_number(j["ram_available_after_mb"])) else \
            f"{j['ram_available_before_mb'] / 1024:.1f}>{j['ram_available_after_mb'] / 1024:.1f}"
        denoise = j["denoise_ms"] / 1000.0 if is_number(j["denoise_ms"]) else None
        lines.append(f"  {j['id']:3s} {j['kind']:10s} {cell(j['end_to_end_s'], 8)} {cell(j['dispatch_to_started_s'], 8, 2)} {cell(j['cold_load_ms'], 9, 0)} {cell(j['prestage_ms'], 9, 0)} "
                     f"{str(j['hit']):>5s} {cell(denoise, 9)} {cell(j['steady_step_ms'], 8, 0)} {cell(j['core_peak_mb'], 9, 0)} {cell(j['core_shared_mb'], 9, 0)} "
                     f"{cell(j['worker_peak_mb'], 8, 0)} {cpu:>11s} {ram:>12s}")
    lines.append("  (e2e_s and start_s are seconds - start_s is dispatch to started; coldload and prestage are ms; denoise_s is the core's denoise phase; core_pk and core_shr are the "
                 "core process's own sampled peaks, MB, about every 5 s; wrk_pk is the worker's; cpu% is the machine's mean load before the dispatch / during the job; "
                 "ram_gb is the host's available memory before > after the job. Read, never judged.)")
    return lines


def reading_lines(rd: dict) -> list[str]:
    lg = rd["legacy"]
    out = [f"  [READ] legacy route on this workload (Z-153, another day): cold {lg['cold_end_to_end_s']} s end to end, warm {lg['warm_end_to_end_s']} s; denoise {lg['cold_denoise_s']} s cold, {lg['warm_denoise_s']} s warm"]
    out.append(f"  [READ] native hybrid against it: c1 {rd['c1_end_to_end_speedup_vs_legacy_cold']}x the legacy cold wall; c3 {rd['c3_end_to_end_speedup_vs_legacy_warm']}x the legacy warm wall; "
               f"c3's denoise {rd['c3_denoise_speedup_vs_legacy_warm']}x the legacy warm denoise (a reading: the legacy figures are of another machine state)")
    out.append(f"  [READ] dispatch to started, per job: {rd['dispatch_to_started_s']} - first job minus second: {rd['first_job_vs_second_started_s']} s (Z-203 asks the first within 0.5 s of the second)")
    return out


def core_reading_lines(cr: dict) -> list[str]:
    """The readings of what the core's own log says: where the cancel's time went, a completion's tail, and what the shared GPU memory is (Z-267, Z-268)."""
    f1 = lambda v: "-" if not is_number(v) else f"{v:.1f}"  # noqa: E731
    out: list[str] = []
    for leg_id, rd in cr.items():
        ex, mem = rd.get("exit") or {}, rd.get("memory") or {}
        freed = f"the transformer's free {f1(ex.get('model_free_ms'))} ms ({f1(ex.get('model_frees'))} releases, {f1(ex.get('model_freed_mb'))} MB returned)"
        if not ex:
            out.append(f"  [READ] {leg_id} the core's log has no exit line for the job")
        elif rd["kind"] == "cancel":
            ly = rd.get("layers") or {}
            around = (ly["runner_ms"] - ly["core_flag_to_returned_ms"]) if is_number(ly.get("runner_ms")) and is_number(ly.get("core_flag_to_returned_ms")) else None
            out.append(f"  [READ] {leg_id} the cancel, layer by layer (ms): the runner's request -> terminal event {f1(ly.get('runner_ms'))}; the worker's own flag -> unwound {f1(ly.get('worker_ms'))}; "
                       f"the core's flag -> its poll said yes {f1(ly.get('core_flag_to_seen_ms'))}, then -> run() returned {f1(ly.get('core_seen_to_returned_ms'))}, {f1(ly.get('core_flag_to_returned_ms'))} in all, "
                       f"{freed} of it; what the pipes, the worker and the gateway add around the core: {f1(around)}")
            landed = rd.get("landed_in")
            out.append(f"  [READ] {leg_id} the cancel found the job in the {landed['phase']} phase (step {landed['step']}, {landed['t']:.2f} s into the job: the last row of the core's device-memory "
                       f"timeline); the law (CONFORMANCE.md section 7) binds at any moment, so a claim of it needs every phase measured - this leg measures {landed['phase']}"
                       if landed else f"  [READ] {leg_id} the core's timeline has no row, so the phase the cancel found the job in is not known")
        else:
            out.append(f"  [READ] {leg_id} the completion's tail: the end_to_end marker -> run() returned {f1(ex.get('marker_to_returned_ms'))} ms, {freed}")
        if not mem.get("counted"):
            out.append(f"  [READ] {leg_id} memory: the core's log has no counted device-memory timeline for the job (the plugin does not count, or the line is absent)")
            continue
        if not mem.get("os"):
            out.append(f"  [READ] {leg_id} memory: the plugin counts up to {f1(mem.get('plugin_peak_mb'))} MB over {mem.get('samples')} samples; the operating system's reading is not in the line "
                       f"(no reader on this platform or adapter); the runner's sampled core counters read a shared peak of {f1(mem.get('sampled_core_peak_shared_mb'))} MB; the standing formula "
                       f"on that counter (shared - {CORE_SHARED_FLOOR_MB:.0f} floor - at most {CORE_PINNED_BOUND_MB:.0f} pinned, a contract bound on an uninstrumented reading): "
                       f"judged spill {f1(mem.get('judged_spill_mb'))} MB")
            continue
        at, low = mem["shared_peak_at"], mem["headroom_min_at"]
        out.append(f"  [READ] {leg_id} memory, in the core's own process (adapter {mem.get('adapter')}), the plugin's count against the operating system's at the same instants: the plugin counts up to "
                   f"{f1(mem['plugin_peak_mb'])} MB; shared GPU memory {f1(mem['shared_base_mb'])} -> {f1(mem['shared_peak_mb'])} MB at {at['phase']} step {at['step']} (t {at['t']:.2f} s), "
                   f"{f1(ex.get('os_shared_after_free_mb'))} MB after the transformer was freed; on the card at most {f1(mem['local_max_mb'])} MB against a budget as low as {f1(mem['budget_min_mb'])} MB "
                   f"(the least headroom, {f1(mem['headroom_min_mb'])} MB, at {low['phase']} step {low['step']})")
        out.append(f"  [READ] {leg_id} of the {f1(mem['shared_growth_mb'])} MB rise in shared GPU memory: {f1(mem['placed_in_shared_mb'])} MB is allocations the plugin asked for that the system placed "
                   f"in system memory (the card could not hold them); {f1(mem['never_asked_for_mb'])} MB is memory the plugin never asked for (the process's GPU-side total moved "
                   f"{f1(mem['gap_growth_mb'])} MB beyond the plugin's count). The standing formula (shared - {CORE_SHARED_FLOOR_MB:.0f} floor - at most {CORE_PINNED_BOUND_MB:.0f} pinned, a contract bound) "
                   f"on the larger of the runner's 5 s counter ({f1(mem.get('sampled_core_peak_shared_mb'))} MB) and the core's own peak ({f1(mem['shared_peak_mb'])} MB), "
                   f"{f1(mem['judged_peak_mb'])} MB from the {mem['judged_source']}: judged spill {f1(mem['judged_spill_mb'])} MB (the figure the leg's check judges)")
        out.append(f"           {'t_s':>7s} {'phase':<14s} {'step':>4s} {'plugin_MB':>10s} {'card_MB':>9s} {'budget_MB':>10s} {'shared_MB':>10s} {'gap_MB':>8s}")
        for row in mem["table"]:
            out.append(f"           {row['t']:7.2f} {row['phase']:<14s} {row['step']:>4d} {row['plugin_mb']:10.1f} {row['card_mb']:9.1f} {row['budget_mb']:10.1f} {row['shared_mb']:10.1f} {row['gap_mb']:8.1f}")
    return out


def ledger_readings(ledgers, fx: dict[str, dict], leg_ids: list[str]) -> dict:
    """Who held the card at each boundary, as the ledgers say, and what the other tenants held when each job was dispatched. Never judged (the faults are, in ledger_faults)."""
    good = [entry for entry in (ledgers if isinstance(ledgers, list) else []) if isinstance(entry, dict) and entry.get("read_ok") is True and isinstance(entry.get("roles"), dict)
            and isinstance(entry.get("total"), dict) and all(isinstance(entry["roles"].get(n), dict) for n in LEDGER_ROLES)]
    by_label = {entry.get("label"): entry for entry in good}
    rows = [{"label": entry["label"], **{n: entry["roles"][n]["dedicated_mb"] for n in LEDGER_ROLES}, "total_mb": entry["total"].get("dedicated_mb"),
             "shared_mb": entry["total"].get("shared_mb"), "taken": entry.get("taken")} for entry in good]
    others, worker_after, adapter = {}, {}, {}
    for leg in leg_ids:
        before, after = by_label.get(f"before_{leg}"), by_label.get(f"after_{leg}")
        if before and is_number(before["total"].get("dedicated_mb")):
            others[leg] = round(before["total"]["dedicated_mb"] - before["roles"]["core"]["dedicated_mb"], 1)
        if after:
            worker_after[leg] = after["roles"]["worker"]["dedicated_mb"]
        adapter[leg] = (fx.get(leg) or {}).get("adapter_before_mb")
    return {"rows": rows, "others_before_dispatch_mb": others, "worker_after_mb": worker_after, "runner_adapter_before_dispatch_mb": adapter}


def ledger_lines(lr: dict) -> list[str]:
    """The ledgers as readings: a table by role at each boundary, then the figures Z-268 asks of a memory verdict (what the others held at dispatch, what the worker was left with)."""
    f1 = lambda v: "-" if not is_number(v) else f"{v:,.1f}"  # noqa: E731
    if not lr.get("rows"):
        return ["  [READ] who holds the card: the record carries no readable ledger"]
    out = ["  [READ] who holds the card at each boundary (dedicated MB by role; the Windows per-process counters the lease reads, each process named by its part in the session by "
           "gpu_ledger.py; shared MB is the card's total):",
           f"           {'boundary':<11s} " + " ".join(f"{name:>8s}" for name in LEDGER_ROLES) + f" {'total':>9s} {'shared':>8s}"]
    for row in lr["rows"]:
        out.append(f"           {row['label']:<11s} " + " ".join(f"{row[n]:8.0f}" for n in LEDGER_ROLES) + f" {f1(row['total_mb']):>9s} {f1(row['shared_mb']):>8s}")
    cells = lambda d: ", ".join(f"{leg} {f1(v)} MB" for leg, v in d.items()) or "-"  # noqa: E731
    out.append(f"  [READ] everything but the core held at each dispatch: {cells(lr['others_before_dispatch_mb'])} (the runner's adapter-wide counter at dispatch, the core's idle "
               f"footprint included: {cells(lr['runner_adapter_before_dispatch_mb'])}); the worker held after each job: {cells(lr['worker_after_mb'])} (what the next job starts against)")
    return out


def read_gauge(path: Path) -> tuple[dict | None, str]:
    """One job's poll gauge as poll_gauge.hpp writes it, or None and why it is not one. Never raises: a file that is missing, unreadable, not JSON or not a gauge is a reading
    that says so."""
    try:
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
    except OSError as exc:
        return None, f"cannot be read ({type(exc).__name__})"
    try:
        doc = json.loads(text)
    except ValueError:
        return None, "is not JSON"
    if not (isinstance(doc, dict) and finite(doc.get("polls")) and finite(doc.get("job_ms")) and finite(doc.get("max_gap_ms")) and isinstance(doc.get("by_phase"), dict)):
        return None, "is not a poll gauge"
    return doc, ""


def gauge_entry(leg: dict, directory: Path, core: dict) -> dict:
    """What one leg's gauge file says, with the core's own reading of the same job (its entry in core_readings) beside it. A leg's file is the last one its record names."""
    listed = leg.get("poll_gauge")
    names = [n for n in listed if isinstance(n, str) and n and Path(n).name == n] if isinstance(listed, list) else []
    entry: dict = {"kind": leg.get("kind"), "named": names, "file": None, "read": False, "why": "the record names no gauge file for it"}
    if not names:
        return entry
    entry["file"] = names[-1]
    doc, why = read_gauge(directory / names[-1])
    if doc is None:
        entry["why"] = f"{names[-1]} {why}"
        return entry
    entry.update(read=True, why="", polls=int(doc["polls"]), job_ms=doc["job_ms"], max_gap_ms=doc["max_gap_ms"])
    longest = next((g for g in doc.get("longest") or [] if isinstance(g, dict) and finite(g.get("gap_ms"))), None)
    entry["longest"] = {k: longest.get(k) for k in ("gap_ms", "from", "to", "phase", "steps_done", "at_ms")} if longest else None
    entry["by_phase"] = {str(name): {"polls": ph.get("polls"), "max_gap_ms": ph.get("max_gap_ms")} for name, ph in doc["by_phase"].items() if isinstance(ph, dict)}
    cancel = doc.get("cancel")
    entry["cancel"] = ({"seen_at_ms": cancel["seen_at_ms"], "site": str(cancel.get("site", "")), "teardown_ms": cancel["teardown_ms"]}
                       if isinstance(cancel, dict) and finite(cancel.get("seen_at_ms")) and finite(cancel.get("teardown_ms")) else None)
    if entry["kind"] == "cancel":
        layers = core.get("layers") or {}
        landed = (core.get("landed_in") or {}).get("phase")
        in_phase = entry["by_phase"].get(landed) if landed else None
        entry.update(core_seen_to_returned_ms=layers.get("core_seen_to_returned_ms"), core_flag_to_seen_ms=layers.get("core_flag_to_seen_ms"), landed_phase=landed,
                     landed_phase_longest_ms=in_phase.get("max_gap_ms") if in_phase else None)
        if entry["cancel"] and finite(layers.get("core_seen_to_returned_ms")):
            entry["teardown_vs_core_ms"] = round(entry["cancel"]["teardown_ms"] - layers["core_seen_to_returned_ms"], 2)
    return entry


def gauge_readings(legs, directory: Path, core_rd: dict, on=None) -> dict:
    """The core's poll gauge, read per leg (Z-267, F1). `legs` are the records' own entries (id, kind, poll_gauge: the file names), `directory` the folder next to legs.json and
    `core_rd` the core readings of the same legs. Never judged: a file that is not there or is not a gauge is a reading that says so, and the verdict does not move."""
    entries = {}
    for leg in legs if isinstance(legs, list) else []:
        if isinstance(leg, dict) and isinstance(leg.get("id"), str):
            entries[leg["id"]] = gauge_entry(leg, directory, (core_rd or {}).get(leg["id"]) or {})
    named = {n for entry in entries.values() for n in entry["named"]}
    try:
        present = sorted(p.name for p in directory.glob("poll_gauge_*.json")) if directory.is_dir() else []
    except OSError:
        present = []
    return {"on": on if isinstance(on, bool) else None, "directory": str(directory), "legs": entries, "files_present": len(present),
            "unnamed_files": [n for n in present if n not in named]}


def gauge_lines(gr: dict) -> list[str]:
    """The poll gauge as readings: per leg the asks, the longest stretch without one and the two places it lay between, the phases' own, and for a cancel the place of the first
    yes, when it came and how long the run took to end after it, beside the core's own exit line; then the wait for the yes against the longest stretch of the phase it landed in."""
    f1 = lambda v: "-" if not is_number(v) else f"{v:,.1f}"  # noqa: E731
    n0 = lambda v: "-" if not is_number(v) else f"{int(v):,}"  # noqa: E731
    legs = gr.get("legs") or {}
    if gr.get("on") is False:
        return ["  [READ] the core's poll gauge: the session ran with -NoPollGauge, so there is no gauge reading"]
    if not any(entry.get("named") for entry in legs.values()):
        return ["  [READ] the core's poll gauge: the record names no gauge file for any leg (a session that ran without it, or from before it): no gauge reading"]
    out: list[str] = []
    for leg_id, entry in legs.items():
        if not entry.get("read"):
            out.append(f"  [READ] {leg_id} the core's poll gauge: {entry.get('why')}, so there is no gauge reading for this leg")
            continue
        phases = ", ".join(f"{name} {f1(ph.get('max_gap_ms'))} ms over {n0(ph.get('polls'))} asks" for name, ph in (entry.get("by_phase") or {}).items()) or "none"
        long = entry.get("longest")
        if long:
            where = (f"{f1(long.get('gap_ms'))} ms, from " + '"' + str(long.get("from")) + '"' + " to " + '"' + str(long.get("to")) + '"'
                     + f" in the {long.get('phase')} phase (step {long.get('steps_done')}, {f1(long.get('at_ms'))} ms into the job)")
        else:
            where = f"{f1(entry.get('max_gap_ms'))} ms (no stretch of {GAUGE_LISTED_MS:g} ms or more, so none is listed)"
        out.append(f"  [READ] {leg_id} the core's poll gauge ({entry['file']}): {n0(entry.get('polls'))} asks in {f1(entry.get('job_ms'))} ms; the longest stretch without one {where}; by phase: {phases}")
        if entry.get("kind") != "cancel":
            continue
        cancel = entry.get("cancel")
        if not cancel:
            out.append(f"  [READ] {leg_id} the cancel: the gauge saw no yes (no ask of the job's cancel said so before the run ended)")
            continue
        against = ""
        core_ms, apart = entry.get("core_seen_to_returned_ms"), entry.get("teardown_vs_core_ms")
        if is_number(core_ms) and is_number(apart):
            agree = "agree" if abs(apart) <= GAUGE_AGREE_MS else "DISAGREE"
            against = (f"; the core's own exit line has {f1(core_ms)} ms from its poll's yes to run() returning - the two {agree} ({f1(abs(apart))} ms apart; they time the same "
                       f"stretch, and are read as agreeing within {GAUGE_AGREE_MS:g} ms)")
        out.append(f"  [READ] {leg_id} the cancel as the gauge saw it: the first yes was at " + '"' + str(cancel["site"]) + '"'
                   + f", {f1(cancel['seen_at_ms'])} ms into the job, and {f1(cancel['teardown_ms'])} ms from it to the end of the run{against}")
        wait, longest_in = entry.get("core_flag_to_seen_ms"), entry.get("landed_phase_longest_ms")
        if entry.get("landed_phase") and is_number(wait) and is_number(longest_in):
            longer = " - the wait was longer than any stretch the gauge saw there, so the gauge and the core's log do not describe the same asks" if wait > longest_in + GAUGE_AGREE_MS else ""
            out.append(f"  [READ] {leg_id} the wait for that yes: the core's log has the flag raised {f1(wait)} ms before its poll said yes, in a phase ({entry['landed_phase']}) whose longest "
                       f"stretch between two asks was {f1(longest_in)} ms{longer}")
    if gr.get("unnamed_files"):
        out.append(f"  [READ] the gauge folder holds {len(gr['unnamed_files'])} file(s) no leg names: {', '.join(gr['unnamed_files'])} (core jobs that were not legs of this session, or a record that lost a name)")
    return out


def runtime_views(views) -> list[dict]:
    """The health views taken at the ledger boundaries (the gateway's /api/v1/system/health: the worker's runtime view of the device, the operating system's counter, how fresh it is),
    as rows. A view that could not be read is a row that says so; a field that is not a number is None. Never raises."""
    rows = []
    for view in views if isinstance(views, list) else []:
        if not isinstance(view, dict) or not isinstance(view.get("label"), str):
            continue
        ok = view.get("read_ok") is True
        row = {"label": view["label"], "read_ok": ok}
        for key in HEALTH_KEYS:
            value = view.get(key) if ok else None
            if key == "vram_dedicated_os_source":
                row[key] = value if isinstance(value, str) else None
            else:
                row[key] = value if finite(value) else None
        runtime, counter = row["vram_dedicated_runtime_mb"], row["vram_dedicated_os_mb"]
        row["os_minus_runtime_mb"] = round(counter - runtime, 1) if finite(runtime) and finite(counter) else None
        rows.append(row)
    return rows


def runtime_view_lines(rows: list[dict]) -> list[str]:
    """The health views as a table: at each boundary the worker's runtime view, the operating system's counter, the larger of the two the gateway's guard judges, and the difference."""
    if not rows:
        return ["  [READ] the worker's runtime view beside the operating system's counter: the record carries no health view (a session from before it)"]
    f1 = lambda v: "-" if not is_number(v) else f"{v:,.1f}"  # noqa: E731
    out = ["  [READ] the worker's runtime view of the device beside the operating system's counter at each boundary (the gateway's own /api/v1/system/health, MB: runtime is what "
           "the worker's runtime says it holds, os the counter the guard and the lease judge, used the larger of the two; msg-099 section 2):",
           f"           {'boundary':<11s} {'runtime':>9s} {'os':>9s} {'used':>9s} {'os-runtime':>11s}  os counter"]
    for row in rows:
        if not row["read_ok"]:
            out.append(f"           {row['label']:<11s} the health endpoint did not answer")
            continue
        source, age = row.get("vram_dedicated_os_source"), row.get("vram_dedicated_os_age_s")
        counter = (source or "-") + (f" ({age:.1f} s old)" if is_number(age) else "")
        out.append(f"           {row['label']:<11s} {f1(row['vram_dedicated_runtime_mb']):>9s} {f1(row['vram_dedicated_os_mb']):>9s} {f1(row['vram_dedicated_used_mb']):>9s} "
                   f"{f1(row['os_minus_runtime_mb']):>11s}  {counter}")
    return out


# ---------------------------------------------------------------------------------------------------- the self-test
def _synthetic(root: Path, baseline: dict, repo_table: dict, prov_table: dict, prov_sha: str) -> tuple[dict, list[dict]]:
    """Three jobs shaped like the runner's, real latent files for the completions under root/outputs/jobs/, and the session record."""
    cell = CELLS["ltx25_uncensored"]
    frozen = baseline["frozen"]
    request = expected_request(cell, frozen)
    shapes = {"stage1": [2, 3, 2, 2], "stage2": [2, 3, 4, 4]}
    values = {"stage1": [0.1 * ((i % 7) - 3) for i in range(24)], "stage2": [0.05 * ((i % 5) - 2) for i in range(96)]}
    common_vram = {"cap_mb": 20876.0, "shared_limit_mb": 0.0, "shared_accounting": "pinned", "shared_floor_mb": 256.0, "samples": 40, "peak_dedicated_mb": 3900.0,
                   "peak_shared_spill_mb": 0.0, "peak_shared_process_mb": 0.0,
                   "adapter_before": {"dedicated_mb": 2354.9, "shared_mb": 202.5}, "adapter_after": {"dedicated_mb": 5652.0, "shared_mb": 324.1}}
    conditions = {"cpu_load": {"schema": "zethus.cpu_load/1", "windows": {"before_dispatch": {"n": 3, "mean_pct": 4.0, "max_pct": 9.0},
                                                                          "during_job": {"n": 20, "mean_pct": 11.0, "max_pct": 30.0}}},
                  "host_ram": {"before_dispatch": {"total_mb": 65000.0, "available_mb": 38000.0, "used_pct": 41},
                               "after_job": {"total_mb": 65000.0, "available_mb": 30000.0, "used_pct": 53}}}
    legs: list[dict] = []
    for index, (leg_id, kind) in enumerate(PLAN.items()):
        receipt = {"receipt": "zethus.generation-proof/v1", "job_id": f"job_{leg_id}", "request": copy.deepcopy(request), "verdict": "PASS",
                   "vram": copy.deepcopy(common_vram), "vram_shared_mb": 0.0, "conditions": copy.deepcopy(conditions), "_path": f"receipt_{leg_id}.json",
                   "core_vram": {"pid": 4242, "samples": 8, "peak_dedicated_mb": 17400.0 if kind == "completion" else 9800.0,
                              "peak_shared_mb": 314.7 if leg_id == "c1" else 93.7},  # c1: a transient the runner's counter saw between the core's own samples (the 21:16 window)
                   "timing": {"end_to_end_s": 44.0 - 8.0 * index, "dispatch_to_started_s": 0.2 + 0.1 * index},
                   "event_counts": {"snapshot": 1, "job_started": 1, "vram": 16, "step_progress": 18, "job_released": 1}}
        if kind == "completion":
            hit = leg_id == "c3"
            latents = {}
            for stage in STAGES:
                file = Path("outputs") / "jobs" / f"job_{leg_id}" / f"latent_{stage}.safetensors"
                sha = _write_tensor(root / file, values[stage], shapes[stage])
                latents[stage] = {"file": str(file), "sha256": sha, "bytes": (root / file).stat().st_size, "dtype": "F32", "shape": shapes[stage]}
            phases = {"flush_ms": 70.0} if hit else {"encode_ms": 14000.0, "flush_ms": 5.0, "stage_write_ms": 2300.0}
            receipt.update({
                "outcome": "job_completed", "execution_mode": "hybrid", "latents": latents,
                "component_routes": {"transformer": "native", "text_embedding_projection": "native", "video_connector": "native", "audio_connector": "native",
                                     "spatial_upscaler": "native", "video_vae": "native", "audio_vae": "native", "vocoder": "native", "text_encoder": "python_compatibility"},
                "kernel_ids": ["hip.gemm", "hip.ops"],
                "staged_text": {"hidden_states": {"shape": [1024, 3840, 49], "staged_rows": 40, "all_finite": True, "abs_max": 3232}, "attention_mask": {"tokens": 1024, "prompt_tokens": 40}},
                "result": {"family": "ltx25_uncensored", "model_id": cell["model"], "execution_mode": "hybrid", "engine": "zethus-core", "produced_media": True,
                           "qualification": "performance_qualified", "hybrid_components": ["text_encoder"], "vram_dedicated_peak_mb": 17418.0,
                           "phase_ms": {"cold_load": 9000.0, "text_encode": 2000.0, "denoise": 14000.0, "vae_decode": 3900.0, "audio_vocoder": 1700.0, "export": 250.0},
                           "resident_budget_mb": 10500, "blocks_resident": 28, "vram_resident_blocks_mb": 10362.0,
                           "staging": {"text_hidden_states": {"shape": [40, 3840, 49], "sha256": "ab", "bytes": 30105600}, "text_cache": {"hit": hit, "key": "k"}},
                           "prestage_breakdown": {"schema": "zethus.prestage_breakdown/1", "total_ms": 16000.0 if not hit else 80.0, "phases_ms": phases}},
                "media": {"video": {"codec": "h264", "width": core_size(frozen)[0], "height": core_size(frozen)[1], "fps": baseline["tolerances"]["video"]["fps_exact"], "pix_fmt": "yuv420p"},
                          "audio": {"codec": "aac", "sample_rate": baseline["tolerances"]["video"]["audio_sample_rate_exact"], "layout": "stereo"},
                          "duration_s": 0.71, "frames_decoded": frozen["frames"], "decode_errors": []}})
            receipt["timing"].update({"denoise_span_s": 14.5, "steady_step_ms": 1250.0, "prestage_ms": 16000.0 if not hit else 80.0, "first_step_after_dispatch_s": 30.0})
        else:
            requested, trigger = ((VAE_CANCEL_AT, {"status": VAE_CANCEL_PHASE, "step": 11, "total_steps": 11, "phase": VAE_CANCEL_PHASE}) if leg_id == "c4"
                                  else ("denoise:3", {"status": "denoise", "step": 3, "total_steps": 11, "phase": "denoise"}))
            receipt.update({"outcome": "job_cancelled", "result": {}, "media": None,
                            "cancel": {"requested": requested, "trigger": trigger, "http": 200,
                                       "response": "{}", "seconds_to_terminal_event": 0.07},
                            "cancel_latency_ms": 70.0,
                            "checks": [{"name": "cancel unwound within 250 ms", "ok": True, "detail": "70.0 ms"}]})
            receipt["event_counts"].update({"cancel_ack": 2, "job_cancelled": 1})
        legs.append({"id": leg_id, "kind": kind, "exit": 0, "receipt": receipt,
                     "host_memory_before": {"available_gb": 37.1, "free_gb": 3.3, "standby_gb": 33.8, "modified_gb": 0.1}})
    session = {"cell": "ltx25_uncensored", "tag": "t", "head": "0123456789abcdef0123456789abcdef01234567", "dirty_files": [], "core_pid": 4242,
               "core_alive_at_end": True, "core_freshness_exit": 0, "allow_stale_core": False, "code_changed_during": [], "shim_lines": 0, "cancel_at": "denoise:3", "vae_cancel_at": VAE_CANCEL_AT,
               "routes": {"mode": "provisional", "state": "e2e_verified", "provisional_sha256": prov_sha, "repo_sha256_before": "r" * 64, "repo_sha256_after": "r" * 64},
               "geometry": {"baseline": f"{frozen['width']}x{frozen['height']}", "requested": "{}x{}".format(*core_size(frozen)), "multiple": CORE_SIZE_MULTIPLE},
               "record_version": RECORD_VERSION, "record_errors": [], "ledgers": _synthetic_ledgers(4242),
               "ps_host": {"edition": "Desktop", "version": "5.1.26100.9711", "utility_module": "7.0.0.0 c:\\program files\\powershell\\7\\modules\\microsoft.powershell.utility\\x.psd1"}}
    session["health_views"] = _synthetic_health(session["ledgers"])
    session["poll_gauge_on"] = True
    return session, legs


def _synthetic_ledgers(core_pid: int) -> list[dict]:
    """Six ledgers as gpu_ledger.py writes them (made by its own `build`, from rows of the counters), for the synthetic session: the compositor, a browser, the gateway, its
    worker (which grows as jobs run: the residue) and the core the session started."""
    shell = {"dwm", "explorer", "winlogon", "csrss"}
    workloads = [{"pid": 3001, "parent": 1, "process": "python", "commandline": "python -m uvicorn app.main:app --port 31100"},
                 {"pid": 3002, "parent": 3001, "process": "python", "commandline": "python -c from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=3001)"}]
    out = []
    for n, label in enumerate(f"{when}_{leg}" for leg in PLAN for when in ("before", "after")):
        rows = [{"pid": 100, "process": "dwm", "dedicated_mb": 1500.0, "shared_mb": 47.7}, {"pid": 200, "process": "chrome", "dedicated_mb": 700.0 + n, "shared_mb": 45.0},
                {"pid": 300, "process": "explorer", "dedicated_mb": 175.0, "shared_mb": 4.4}, {"pid": 3001, "process": "python", "dedicated_mb": 8.0, "shared_mb": 1.0},
                {"pid": 3002, "process": "python", "dedicated_mb": 196.0 + 600.0 * (n // 2), "shared_mb": 5.9},
                {"pid": core_pid, "process": "zethus-core", "dedicated_mb": 200.0 + 30.0 * n, "shared_mb": 80.0}, {"pid": 400, "process": "tiny", "dedicated_mb": 3.0, "shared_mb": 0.0}]
        out.append(ledger_build(label, rows, workloads, core_pid, shell, read_ms=2700.0))
    return out


def _synthetic_core_text(legs: list[dict], os_reading: bool = True) -> str:
    """The core's log as a session holds it: startup lines a reader must skip, then each job's exit and device-memory lines, shaped as native/core/src/ipc_trace.cpp
    writes them and consistent with the synthetic receipts (a cancel's share in the core, 60 ms, inside the runner's 70)."""
    lines = ["[core] H3 sparse attention (h3_fasth3_omni): VSA, no file; the family's one mode, so 'auto' runs it",
             "[core] GPU memory as the operating system counts it: read for adapter 'AMD Radeon RX 7900 XTX'"]
    for leg in legs:
        jid = leg["receipt"]["job_id"]
        cancel = leg["kind"] == "cancel"
        after = " os_local_after_free_mb=700.0 os_shared_after_free_mb=110.0" if os_reading else ""
        if cancel:
            lines.append(f"[core] job {jid} exit kind=cancelled flag_to_seen_ms=12.0 seen_to_returned_ms=48.0 flag_to_returned_ms=60.0 model_free_ms=30.0 model_frees=900 "
                         f"model_freed_mb=9000.0{after}")
        else:
            lines.append(f"[core] job {jid} exit kind=completed marker_to_returned_ms=306.0 model_free_ms=301.0 model_frees=1832 model_freed_mb=15310.5{after}")
        in_vae = leg["id"] == "c4"      # the cancel inside the video VAE decode: the whole denoise ran, and the timeline ends in the decode's own row
        marks = [("setup", 0), ("cold_load", 0), ("text_encode", 0), ("denoise", 0)] + [("denoise", s) for s in range(1, 4 if cancel and not in_vae else 12)]
        if not cancel:
            marks += [("vae_decode", 11), ("audio_vocoder", 11), ("export", 11), ("end_to_end", 11)]
        elif in_vae:
            marks += [("vae_decode", 11)]
        rows = []
        for n, (phase, step) in enumerate(marks):
            live = 0.0 if phase == "setup" else min(17000.0, 1500.0 * n)
            row = [round(0.5 * n, 3), phase, step, live]
            if os_reading:
                row += [round(640.0 + live, 1), 22800.0, 44.0 if phase == "setup" else 110.0]
            rows.append(row)
        peak = max(row[3] for row in rows)
        body = {"counted": True, "samples": len(rows), "peak_mb": peak, "os": os_reading}
        if os_reading:
            body["adapter"] = "AMD Radeon RX 7900 XTX"
        body["timeline"] = rows
        lines.append(f"[core] job {jid} device_memory " + json.dumps(body, separators=(",", ":")))
    return "\n".join(lines) + "\n"


def _synthetic_gauges(legs: list[dict]) -> dict[str, dict]:
    """The poll gauge's file for each synthetic job, shaped as poll_gauge.hpp writes it (poll_gauge_0001.json ... in the order the jobs ran) and consistent with the synthetic core log:
    a cancel's run ends 48 ms after its first yes, the core's own seen_to_returned_ms."""
    denoise_top = {"gap_ms": 31.2, "from": "the top of a block", "to": "the top of a block", "phase": "denoise", "steps_done": 4, "in_step_ms": 880.0, "at_ms": 8800.0}
    out = {}
    for number, leg in enumerate(legs, 1):
        if leg["kind"] != "cancel":
            first = leg["id"] == "c1"
            body = {"polls": 6120 if first else 6080, "job_ms": 41200.0 if first else 33200.0, "max_gap_ms": 31.2,
                    "by_phase": {"audio_vocoder": {"polls": 250, "max_gap_ms": 12.1}, "denoise": {"polls": 5200, "max_gap_ms": 31.2}, "setup": {"polls": 30, "max_gap_ms": 8.4},
                                 "vae_decode": {"polls": 640, "max_gap_ms": 18.4}},
                    "longest": [denoise_top, {"gap_ms": 18.4, "from": "a block's weights streaming in", "to": "the top of a block", "phase": "vae_decode", "steps_done": 11,
                                              "in_step_ms": 0.0, "at_ms": 30100.0}]}
        elif leg["id"] != "c4":
            body = {"polls": 480, "job_ms": 5230.0, "max_gap_ms": 29.9, "cancel": {"seen_at_ms": 5182.0, "site": "the top of a block", "teardown_ms": 48.0},
                    "by_phase": {"denoise": {"polls": 450, "max_gap_ms": 29.9}, "setup": {"polls": 30, "max_gap_ms": 8.4}},
                    "longest": [{"gap_ms": 29.9, "from": "the top of a block", "to": "the top of a block", "phase": "denoise", "steps_done": 2, "in_step_ms": 640.0, "at_ms": 3100.0}]}
        else:
            body = {"polls": 5900, "job_ms": 21400.0, "max_gap_ms": 31.2, "cancel": {"seen_at_ms": 21352.0, "site": "between the video VAE's tiles", "teardown_ms": 48.0},
                    "by_phase": {"denoise": {"polls": 5200, "max_gap_ms": 31.2}, "setup": {"polls": 30, "max_gap_ms": 8.4}, "vae_decode": {"polls": 120, "max_gap_ms": 16.8}},
                    "longest": [denoise_top, {"gap_ms": 16.8, "from": "between the video VAE's tiles", "to": "between the video VAE's tiles", "phase": "vae_decode", "steps_done": 11,
                                              "in_step_ms": 0.0, "at_ms": 20900.0}]}
        body["between_places"] = [{"from": denoise_top["from"], "to": denoise_top["to"], "count": body["polls"], "max_ms": body["max_gap_ms"], "mean_ms": 7.1}]
        out[f"poll_gauge_{number:04d}.json"] = body
    return out


def _synthetic_health(ledgers: list[dict]) -> list[dict]:
    """The health views the session takes beside each ledger (Get-HealthView): the worker's runtime view grows with its own footprint, the operating system's counter reads 2.4 GB
    above it and a little more at each boundary; the last reading is carried forward from an earlier sample."""
    out = []
    for n, entry in enumerate(ledgers):
        runtime = 196.0 + 600.0 * (n // 2)
        counter = round(runtime + 2400.0 + 30.0 * n, 1)
        last = n == len(ledgers) - 1
        out.append({"label": entry["label"], "read_ok": True, "vram_dedicated_used_mb": counter, "vram_dedicated_runtime_mb": runtime, "vram_dedicated_os_mb": counter,
                    "vram_dedicated_os_source": "last_sample" if last else "live", "vram_dedicated_os_age_s": 12.5 if last else 0.4})
    return out


def _sh() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def self_test(part: str = "all") -> int:
    failures = 0
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    baseline = load_json(ROOT / CELLS["ltx25_uncensored"]["baseline"])
    repo_table_path = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    repo_table = load_json(repo_table_path)
    # Z-530: the route fixtures must not depend on the LIVE qualification of ltx25_uncensored. It read below the floor
    # when these cases were written and reads `e2e_verified` (equal to the minimum) today, so `provisional_routes.py`
    # promoted it to the state it already held, the copy differed from the table in nothing, and route_diff's own guard
    # ("the repository's entry already reads X: nothing was provisional") turned 19 cases red on a clean tree. The
    # fixtures below build their own BELOW-FLOOR entry instead, the Z-296 fix: a fixture that reads the live table
    # breaks every time the table is right.
    FIXTURE_FROM = "build_verified"            # the state the fixtures promote FROM (below e2e_verified on LADDER)
    FIXTURE_TO = "e2e_verified"                # the state they promote TO (the table's minimum)
    base_table = copy.deepcopy(repo_table)
    _entry = route_entry(base_table, "ltx25_uncensored")
    if _entry is not None:
        _entry["qualification"] = FIXTURE_FROM
    repo_table = base_table
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        root = Path(tmp)
        prov_path = root / "native_routes.provisional.json"
        repo_table_path_fixture = root / "native_routes.fixture.json"
        repo_table_path_fixture.write_text(json.dumps(repo_table, indent=2), encoding="utf-8")
        # Z-530: the fixture tree must carry the FIXTURE routes table where the judge looks for it. The judge's CLI
        # door loads `<run_root>/backend/app/engine/ipc/native_routes.json`, and the live table's entry already reads
        # the minimum, so every route comparison failed on a clean tree for a state the fixture never set.
        _rt = root / "backend" / "app" / "engine" / "ipc"
        _rt.mkdir(parents=True, exist_ok=True)
        (_rt / "native_routes.json").write_text(json.dumps(repo_table, indent=2), encoding="utf-8")
        made = subprocess.run([sys.executable, str(HERE / "provisional_routes.py"), "--family", "ltx25_uncensored", "--table", str(repo_table_path_fixture), "--out", str(prov_path)],
                              capture_output=True, text=True)
        prov_table = load_json(prov_path) if prov_path.is_file() else {}
        prov_sha = hashlib.sha256(prov_path.read_bytes()).hexdigest() if prov_path.is_file() else ""
        clean_session, clean_legs = _synthetic(root, baseline, repo_table, prov_table, prov_sha)
        clean_core_text = _synthetic_core_text(clean_legs)

        def verdict(what: str, good: bool, detail: str = "") -> None:
            nonlocal failures
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good or not detail else f"  -- {detail}"))
            failures += 0 if good else 1

        def run(what: str, expect_fail: str | None, mutate=None, session_mutate=None, repo=None, prov=None, prov_sha_override=None, core_mutate=None, core_text=None) -> None:
            legs, session = copy.deepcopy(clean_legs), copy.deepcopy(clean_session)
            if mutate:
                mutate({leg["id"]: leg for leg in legs}, legs)
            if session_mutate:
                session_mutate(session)
            core = parse_core_log(clean_core_text if core_text is None else core_text)
            if core_mutate:
                core_mutate(core)
            checks, _report = judge(session, legs, baseline, repo if repo is not None else repo_table, prov if prov is not None else prov_table, [root],
                                    prov_file_sha=prov_sha if prov_sha_override is None else prov_sha_override, core_log=core)
            failed = [n for n, ok, _d in checks if not ok]
            good = (not failed) if expect_fail is None else any(expect_fail in n for n in failed)
            verdict(what, good, f"failed checks: {failed[:4]}")

        def rcpt(by, i):
            return by[i]["receipt"]

        def res(by, i):
            return by[i]["receipt"]["result"]

        verdict("provisional_routes.py --table writes the copy the judge reads", made.returncode == 0 and bool(prov_table), made.stderr[-200:])
        # --table is honoured: a table that is not this tree's comes back with its own content and one promoted entry
        custom = copy.deepcopy(repo_table)
        custom["comment"] = list(custom.get("comment") or []) + ["self-test marker: a table that is not this tree's"]
        custom_path, custom_out = root / "custom_routes.json", root / "custom_routes.provisional.json"
        custom_path.write_text(json.dumps(custom, indent=2), encoding="utf-8")
        again = subprocess.run([sys.executable, str(HERE / "provisional_routes.py"), "--family", "ltx25_uncensored", "--table", str(custom_path), "--out", str(custom_out)],
                               capture_output=True, text=True)
        copied = load_json(custom_out) if custom_out.is_file() else {}
        verdict("provisional_routes.py --table copies the table it is given, not its own tree's, and promotes one entry in it",
                again.returncode == 0 and "self-test marker" in json.dumps(copied) and route_diff(custom, copied, "ltx25_uncensored", "e2e_verified")[0], again.stderr[-200:])
        run("a clean session passes every check", None)

        # 1. the session's record
        run("a session that names no commit is caught", "names the cell and the commit", session_mutate=lambda s: s.update(head="abc"))
        run("a head that is not a hash is caught", "names the cell and the commit", session_mutate=lambda s: s.update(head="z" * 40))
        run("a session of another cell is caught", "names the cell and the commit", session_mutate=lambda s: s.update(cell="h3_fasth3_omni"))
        run("a dirty tree is caught", "the tree was clean", session_mutate=lambda s: s.update(dirty_files=[" M backend/app/engine/engine_bridge.py"]))
        run("a dirty flag the session never wrote is caught", "the tree was clean", session_mutate=lambda s: s.pop("dirty_files"))
        run("a landing during the session is caught", "changed on the tree while the session ran", session_mutate=lambda s: s.update(code_changed_during=["native/core/src/ltx25_model.cpp"]))
        run("a stale core is caught", "the core is the build main describes", session_mutate=lambda s: s.update(core_freshness_exit=1))
        run("a knowingly stale core is caught", "the core is the build main describes", session_mutate=lambda s: s.update(allow_stale_core=True))
        run("a rehearsal shim in the gateway log is caught", "[rehearsal-shim]", session_mutate=lambda s: s.update(shim_lines=2))

        # 2. the route
        def widen(table):
            t = copy.deepcopy(table)
            t["routes"][0]["reason"] += " edited"
            return t
        run("a provisional copy that changes another entry is caught", "differs in this family's entry", prov=widen(prov_table))
        other = copy.deepcopy(repo_table)
        other_entry = route_entry(other, "h3_fasth3_omni")
        other_entry.update(qualification="e2e_verified", reason=other_entry["reason"] + " [provisional copy for an official run: h3_fasth3_omni read as e2e_verified]")
        run("a provisional copy that promotes another family's entry instead is caught", "differs in this family's entry", prov=other)
        run("a provisional copy that changes the minimum is caught", "differs in this family's entry",
            prov={**prov_table, "minimum_qualification": "build_verified"})
        run("a copy whose entry is not promoted is caught", "differs in this family's entry", prov=repo_table)
        flipped = copy.deepcopy(prov_table)
        route_entry(flipped, "ltx25_uncensored")["mode"] = "native"
        run("a provisional copy that also changes the entry's mode is caught", "differs in this family's entry", prov=flipped)
        lowered = copy.deepcopy(prov_table)
        route_entry(lowered, "ltx25_uncensored")["qualification"] = "graph_verified"
        run("a provisional copy that promotes the entry to a state other than the one named is caught", "differs in this family's entry", prov=lowered)
        reworded = copy.deepcopy(prov_table)
        route_entry(reworded, "ltx25_uncensored")["reason"] = "promoted for a first gateway job (provisional copy)"
        run("a provisional copy whose reason is not the entry's own followed by the note is caught", "differs in this family's entry", prov=reworded)
        unmarked = copy.deepcopy(prov_table)
        route_entry(unmarked, "ltx25_uncensored")["reason"] = route_entry(repo_table, "ltx25_uncensored")["reason"] + " (edited)"
        run("a provisional copy that carries no provisional note is caught", "differs in this family's entry", prov=unmarked)
        shorter = copy.deepcopy(prov_table)
        shorter["routes"] = shorter["routes"][:-1]
        run("a provisional copy that drops an entry is caught", "differs in this family's entry", prov=shorter)
        run("a digest that is not the file's is caught", "the provisional copy the check read is the file", prov_sha_override="0" * 64)
        run("a repository table that changed while the session ran is caught", "did not change while the session ran",
            session_mutate=lambda s: s["routes"].update(repo_sha256_after="s" * 64))
        run("a session whose gateway read no table mode is caught", "differs in this family's entry", session_mutate=lambda s: s["routes"].update(mode="forced"))
        promoted = copy.deepcopy(repo_table)
        entry = route_entry(promoted, "ltx25_uncensored")
        entry["qualification"] = "e2e_verified"
        run("an in-tree session passes once the entry reads the minimum", None, session_mutate=lambda s: s["routes"].update(mode="in_tree"), repo=promoted)
        pre_promoted = copy.deepcopy(promoted)
        route_entry(pre_promoted, "ltx25_uncensored")["reason"] += " [provisional copy for an official run: ltx25_uncensored read as e2e_verified]"
        run("a provisional copy of an entry that already reads the state is caught (nothing was provisional)", "differs in this family's entry", repo=promoted, prov=pre_promoted)
        run("an in-tree session whose entry is below the minimum is caught", "already reads at least the table's minimum",
            session_mutate=lambda s: s["routes"].update(mode="in_tree"))
        run("an in-tree session whose repository table changed while it ran is caught", "already reads at least the table's minimum",
            session_mutate=lambda s: s["routes"].update(mode="in_tree", repo_sha256_after="q" * 64), repo=promoted)

        # 3. the plan, the runners, the request, the core
        run("a session without the cancel leg is caught", "every job the cell's plan names ran", lambda by, legs: legs.remove(by["c2"]))
        run("a session without the repeat is caught", "every job the cell's plan names ran", lambda by, legs: legs.remove(by["c3"]))
        run("a leg of the wrong kind is caught", "every job the cell's plan names ran", lambda by, legs: by["c3"].update(kind="cancel"))
        run("a runner that exited non-zero is caught", "c1: the runner exited 0", lambda by, legs: by["c1"].update(exit=1))
        run("a receipt whose own verdict is FAIL is caught", "c3: the runner exited 0", lambda by, legs: rcpt(by, "c3").update(verdict="FAIL"))
        run("a job of another seed is caught", "c1: the request is the baseline's frozen workload", lambda by, legs: rcpt(by, "c1")["request"].update(seed=1234))
        run("a job of another model is caught", "c3: the request is the baseline's frozen workload", lambda by, legs: rcpt(by, "c3")["request"].update(model_id="ltx-2.5-22b-distilled"))
        run("a job with a negative prompt is caught", "c2: the request is the baseline's frozen workload", lambda by, legs: rcpt(by, "c2")["request"].update(negative_prompt="blurry"))
        run("a job of another geometry is caught", "c1: the request is the baseline's frozen workload", lambda by, legs: rcpt(by, "c1")["request"].update(resolution="640x384"))
        run("a request at the baseline's own, unrounded geometry (the first attempt's, which the core refused) is caught", "c1: the request is the baseline's frozen workload",
            lambda by, legs: rcpt(by, "c1")["request"].update(resolution=f"{baseline['frozen']['width']}x{baseline['frozen']['height']}"))
        run("a record that does not name the geometry rounding is caught", "the session served the baseline's geometry rounded up", session_mutate=lambda s: s.pop("geometry"))
        run("a record that names another served size is caught", "the session served the baseline's geometry rounded up",
            session_mutate=lambda s: s["geometry"].update(requested=f"{baseline['frozen']['width']}x{baseline['frozen']['height']}"))
        run("a job that carries an unknown request field is caught", "c1: the request is the baseline's frozen workload", lambda by, legs: rcpt(by, "c1")["request"].update(preset="fast"))
        run("two core processes are caught", "every job ran on the one core process", lambda by, legs: rcpt(by, "c3")["core_vram"].update(pid=9999))
        run("a core that is gone at the end is caught", "every job ran on the one core process", session_mutate=lambda s: s.update(core_alive_at_end=False))
        run("a core that is not the session's is caught", "every job ran on the one core process", session_mutate=lambda s: s.update(core_pid=1))

        # 4. the completions
        run("a completion on the legacy route is caught", "c1: completed on the hybrid route", lambda by, legs: (rcpt(by, "c1").update(execution_mode="legacy"), res(by, "c1").update(execution_mode="legacy")))
        run("a completion by another engine is caught", "c3: completed on the hybrid route", lambda by, legs: res(by, "c3").update(engine="python"))
        run("a completion of another family is caught", "c1: completed on the hybrid route", lambda by, legs: res(by, "c1").update(family="ltx25_distilled"))
        run("a completion whose outcome is not job_completed is caught", "c3: completed on the hybrid route", lambda by, legs: rcpt(by, "c3").update(outcome="job_failed"))
        run("a receipt that disagrees with its own result about the mode is caught", "c1: completed on the hybrid route", lambda by, legs: rcpt(by, "c1").update(execution_mode="legacy"))
        run("a completion without media is caught", "c1: completed on the hybrid route", lambda by, legs: res(by, "c1").update(produced_media=False))
        run("a transformer that was not native is caught", "c1: the components ran where the route says", lambda by, legs: rcpt(by, "c1")["component_routes"].update(transformer="python_compatibility"))
        run("a text encoder that was not in the worker is caught", "c3: the components ran where the route says", lambda by, legs: rcpt(by, "c3")["component_routes"].update(text_encoder="native"))
        run("a split the route entry does not name is caught", "c1: the components ran where the route says", lambda by, legs: res(by, "c1").update(hybrid_components=["text_encoder", "video_vae"]))
        run("kernel ids that are not the core's are caught", "c1: the components ran where the route says", lambda by, legs: rcpt(by, "c1").update(kernel_ids=["triton.gemm"]))
        run("a staged text of another shape is caught", "c1: the worker's text pre-stage staged", lambda by, legs: rcpt(by, "c1")["staged_text"]["hidden_states"].update(shape=[1024, 4096, 49]))
        run("a staged text whose rows are neither the mask's count nor the window's is caught", "c3: the worker's text pre-stage staged", lambda by, legs: rcpt(by, "c3")["staged_text"]["hidden_states"].update(staged_rows=512))
        run("a staged text with no mask is caught (the full window without one is the shape the core refuses)", "c1: the worker's text pre-stage staged", lambda by, legs: rcpt(by, "c1")["staged_text"].pop("attention_mask"))
        run("a staged text whose mask does not span the window is caught", "c3: the worker's text pre-stage staged", lambda by, legs: rcpt(by, "c3")["staged_text"]["attention_mask"].update(tokens=512))
        run("a staged text whose tensor disagrees with its row count is caught", "c1: the worker's text pre-stage staged", lambda by, legs: res(by, "c1")["staging"]["text_hidden_states"].update(shape=[512, 3840, 49]))
        run("a staged text that is not finite is caught", "c1: the worker's text pre-stage staged", lambda by, legs: rcpt(by, "c1")["staged_text"]["hidden_states"].update(all_finite=False))
        run("a staged text that carries no digest is caught", "c3: the worker's text pre-stage staged", lambda by, legs: res(by, "c3")["staging"]["text_hidden_states"].pop("sha256"))
        run("a clip of the wrong width is caught", "c3: the clip is the baseline's geometry", lambda by, legs: rcpt(by, "c3")["media"]["video"].update(width=640))
        run("a clip at the baseline's own, unrounded height is caught (the core cannot have made it)", "c1: the clip is the baseline's geometry",
            lambda by, legs: rcpt(by, "c1")["media"]["video"].update(height=baseline["frozen"]["height"]))
        run("a clip of the wrong frame count is caught", "c3: the clip is the baseline's geometry", lambda by, legs: rcpt(by, "c3")["media"].update(frames_decoded=16))
        run("a clip of the wrong frame rate is caught", "c1: the clip is the baseline's geometry", lambda by, legs: rcpt(by, "c1")["media"]["video"].update(fps=30.0))
        run("a clip without audio is caught", "c1: the clip is the baseline's geometry", lambda by, legs: rcpt(by, "c1")["media"].update(audio=None))
        run("a clip with the wrong sample rate is caught", "c3: the clip is the baseline's geometry", lambda by, legs: rcpt(by, "c3")["media"]["audio"].update(sample_rate=44100))
        run("a clip that decoded with errors is caught", "c1: the clip is the baseline's geometry", lambda by, legs: rcpt(by, "c1")["media"].update(decode_errors=["x"]))
        run("a family the core reads below e2e_verified is caught", "c1: the core's own qualification", lambda by, legs: res(by, "c1").update(qualification="graph_verified"))

        # 5. the worker's own text pre-stage, and the cache
        def as_hit(by, i):
            res(by, i)["staging"]["text_cache"]["hit"] = True
            res(by, i)["prestage_breakdown"]["phases_ms"].pop("encode_ms", None)
        run("a first job that hit the text cache is caught (the encoder never ran)", "c1: the first job encoded", lambda by, legs: as_hit(by, "c1"))
        run("a first job that says it encoded but timed no encode phase is caught", "c1: the first job encoded",
            lambda by, legs: res(by, "c1")["prestage_breakdown"]["phases_ms"].pop("encode_ms"))
        run("a repeat that missed the text cache is caught", "c3: the text cache hit",
            lambda by, legs: (res(by, "c3")["staging"]["text_cache"].update(hit=False), res(by, "c3")["prestage_breakdown"]["phases_ms"].update(encode_ms=900.0)))
        run("a first job whose cache says hit while an encode was timed is caught", "c1: the first job encoded", lambda by, legs: res(by, "c1")["staging"]["text_cache"].update(hit=True))
        run("a first job whose encode phase timed zero is caught", "c1: the first job encoded", lambda by, legs: res(by, "c1")["prestage_breakdown"]["phases_ms"].update(encode_ms=0.0))
        run("a repeat whose cache says miss while no encode was timed is caught", "c3: the text cache hit", lambda by, legs: res(by, "c3")["staging"]["text_cache"].update(hit=False))
        run("a repeat that hit the cache but still timed an encode is caught", "c3: the text cache hit", lambda by, legs: res(by, "c3")["prestage_breakdown"]["phases_ms"].update(encode_ms=900.0))
        run("stage-1 latents that differ between c1 and c3 are caught", "stage1: c1 and c3 have byte-identical latents",
            lambda by, legs: rcpt(by, "c3")["latents"]["stage1"].update(sha256="f" * 64))
        run("stage-2 latents that differ between c1 and c3 are caught", "stage2: c1 and c3 have byte-identical latents",
            lambda by, legs: rcpt(by, "c3")["latents"]["stage2"].update(sha256="e" * 64))
        run("latents the receipts do not name are caught", "stage1: c1 and c3 have byte-identical latents",
            lambda by, legs: (rcpt(by, "c1")["latents"]["stage1"].pop("sha256"), rcpt(by, "c3")["latents"]["stage1"].pop("sha256")))
        run("a latent file that is missing is caught", "c1's stage2 latent file is there",
            lambda by, legs: rcpt(by, "c1")["latents"]["stage2"].update(file="outputs/jobs/none/latent_stage2.safetensors"))

        def corrupt(by, legs):
            path = root / rcpt(by, "c1")["latents"]["stage1"]["file"]
            data = bytearray(path.read_bytes())
            data[-1] ^= 0xFF
            path.write_bytes(bytes(data))
        # corrupted bytes under the digest the receipt names: run once on the clean copy of the files, then put them back
        saved = {p: p.read_bytes() for p in (root / "outputs" / "jobs").rglob("*.safetensors")}
        run("a latent file whose bytes are not the receipt's digest is caught", "c1's stage1 latent file is there", corrupt)
        for p, data in saved.items():
            p.write_bytes(data)

        def rewrite_stage1(values):
            def mutate(by, legs):
                sha = _write_tensor(root / rcpt(by, "c1")["latents"]["stage1"]["file"], values, [2, 3, 2, 2])
                for leg_id in ("c1", "c3"):
                    rcpt(by, leg_id)["latents"]["stage1"]["sha256"] = sha
            return mutate
        run("a latent of zeros under its own digest is caught", "c1's stage1 latent file is there", rewrite_stage1([0.0] * 24))
        run("a latent holding a NaN under its own digest is caught", "c1's stage1 latent file is there", rewrite_stage1([float("nan")] + [0.1] * 23))
        for p, data in saved.items():
            p.write_bytes(data)

        # 6. the memory bar
        run("a judged spill above zero is caught", "c1: the judged shared spill is 0.0 MB", lambda by, legs: rcpt(by, "c1")["vram"].update(peak_shared_spill_mb=412.0))
        run("a spill on the cancel leg is caught", "c2: the judged shared spill is 0.0 MB", lambda by, legs: rcpt(by, "c2")["vram"].update(peak_shared_spill_mb=300.0))
        run("an accounting that is not the pinned one is caught", "c3: the judged shared spill is 0.0 MB", lambda by, legs: rcpt(by, "c3")["vram"].update(shared_accounting="raw"))
        run("a vram_violation event is caught", "c1: the judged shared spill is 0.0 MB", lambda by, legs: rcpt(by, "c1")["event_counts"].update(vram_violation=1))
        run("a job with a shared-memory total above zero is caught", "c3: the judged shared spill is 0.0 MB", lambda by, legs: rcpt(by, "c3").update(vram_shared_mb=80.0))
        run("a job whose vram was barely sampled is caught", "c1: the judged shared spill is 0.0 MB", lambda by, legs: rcpt(by, "c1")["vram"].update(samples=1))
        run("a core with no counters and no reported peak is caught", "c1: the core's own counters were sampled",
            lambda by, legs: (rcpt(by, "c1").update(core_vram={}), res(by, "c1").update(vram_dedicated_peak_mb=None)))
        run("a core that never held the card's memory is caught", "c2: the core's own counters were sampled",
            lambda by, legs: (rcpt(by, "c2")["core_vram"].update(peak_dedicated_mb=310.0), res(by, "c2").update(vram_dedicated_peak_mb=310.0)))
        # Z-325's c2 shape: one early sample on a 7.7 s job, and the core's own rows carrying 16,574.2 MB. The sampled figure alone reads red; the
        # core's own figure is the evidence the line wants, and dropping it is the mutant that proves the second source is what passes the case.
        run("a short job's one early sample, with the core's own reported peak, passes", None,
            lambda by, legs: (rcpt(by, "c2")["core_vram"].update(samples=1, peak_dedicated_mb=809.1), res(by, "c2").update(vram_dedicated_peak_mb=16574.2)))
        run("the same short job with no reported peak is caught", "c2: the core's own counters were sampled",
            lambda by, legs: (rcpt(by, "c2")["core_vram"].update(samples=1, peak_dedicated_mb=809.1), res(by, "c2").update(vram_dedicated_peak_mb=None)))
        # the core's shared memory is one bar, the standing formula (Z-281): the clean session's c1 already carries the window's shape, a counter of 314.7 MB between the core's own
        # samples (110.0 MB here), which the floor-only bar this replaced called 58.7 MB over and the formula passes at 0.0
        run("a core shared memory above the floor plus the contract bound is caught", "c1: the core's own shared GPU memory", lambda by, legs: rcpt(by, "c1")["core_vram"].update(peak_shared_mb=480.0))
        run("a core shared memory that is unread is caught", "c3: the core's own shared GPU memory", lambda by, legs: rcpt(by, "c3")["core_vram"].pop("peak_shared_mb"))
        run("a core shared memory that is not a number is caught", "c2: the core's own shared GPU memory", lambda by, legs: rcpt(by, "c2")["core_vram"].update(peak_shared_mb=True))
        run("a sampled core peak of exactly the floor plus the contract bound passes (336.0 MB, the formula's 0.0)", None, lambda by, legs: rcpt(by, "c3")["core_vram"].update(peak_shared_mb=336.0))
        run("a sampled core peak a tenth of a megabyte over the formula is caught", "c3: the core's own shared GPU memory", lambda by, legs: rcpt(by, "c3")["core_vram"].update(peak_shared_mb=336.1))
        run("a sampled core peak a hundredth of a megabyte over the formula is caught (the excess is not rounded away)", "c3: the core's own shared GPU memory",
            lambda by, legs: rcpt(by, "c3")["core_vram"].update(peak_shared_mb=336.01))
        run("a core whose own system reading is over the formula is caught though the runner's counter is low", "c2: the core's own shared GPU memory",
            core_mutate=lambda core: core["job_c2"]["device"]["timeline"][5].update(os_shared_mb=420.0))
        run("a core whose own system reading is a tenth over the formula is caught", "c3: the core's own shared GPU memory",
            core_mutate=lambda core: core["job_c3"]["device"]["timeline"][5].update(os_shared_mb=336.1))
        run("a core whose own system reading is the larger of the two and inside the formula passes", None, core_mutate=lambda core: core["job_c3"]["device"]["timeline"][5].update(os_shared_mb=336.0))
        run("a runner's counter over the formula is caught though the core's own reading is low", "c3: the core's own shared GPU memory", lambda by, legs: rcpt(by, "c3")["core_vram"].update(peak_shared_mb=400.0))
        run("a core peak above the baseline's cap is caught", "c1: peak dedicated memory is within", lambda by, legs: rcpt(by, "c1")["core_vram"].update(peak_dedicated_mb=21500.0))
        run("a core's own reported peak above the cap is caught", "c3: peak dedicated memory is within", lambda by, legs: res(by, "c3").update(vram_dedicated_peak_mb=22000.0))
        run("a worker peak above the cap is caught", "c1: peak dedicated memory is within", lambda by, legs: rcpt(by, "c1")["vram"].update(peak_dedicated_mb=21000.0))
        run("a cap judged without the core's own figure is caught", "c2: peak dedicated memory is within", lambda by, legs: rcpt(by, "c2").update(core_vram={"pid": 4242}))

        # 7. the cancel
        run("a cancel that did not end the job is caught", "c2: the job ended cancelled", lambda by, legs: rcpt(by, "c2").update(outcome="job_completed"))
        run("a cancel fired on another step is caught", "c2: the job ended cancelled", lambda by, legs: rcpt(by, "c2")["cancel"]["trigger"].update(step=1))
        run("a cancel fired in another phase is caught", "c2: the job ended cancelled", lambda by, legs: rcpt(by, "c2")["cancel"]["trigger"].update(status="vae_decode"))
        run("a cancel the gateway refused is caught", "c2: the job ended cancelled", lambda by, legs: rcpt(by, "c2")["cancel"].update(http=409))
        run("a cancel request that is not the one the plan fixes is caught", "c2: the job ended cancelled", lambda by, legs: rcpt(by, "c2")["cancel"].update(requested="denoise:5"))
        run("a cancel leg whose result says it produced media is caught", "c2: the job ended cancelled", lambda by, legs: rcpt(by, "c2").update(result={"produced_media": True}))
        run("a cancel that left a clip is caught", "c2: the job ended cancelled", lambda by, legs: rcpt(by, "c2").update(media={"video": {"codec": "h264"}}))
        run("a cancel nobody acknowledged is caught", "c2: the job ended cancelled", lambda by, legs: rcpt(by, "c2")["event_counts"].pop("cancel_ack"))
        run("a cancel at 251 ms is caught", "c2: the cancel unwound within", lambda by, legs: rcpt(by, "c2").update(cancel_latency_ms=251.0))
        run("a cancel latency the receipt does not carry is caught", "c2: the cancel unwound within", lambda by, legs: rcpt(by, "c2").pop("cancel_latency_ms"))
        run("a runner that was not held to the same bound is caught", "c2: the cancel unwound within", lambda by, legs: rcpt(by, "c2").update(checks=[]))
        run("a runner whose bound check was red is caught", "c2: the cancel unwound within",
            lambda by, legs: rcpt(by, "c2").update(checks=[{"name": "cancel unwound within 250 ms", "ok": False, "detail": ""}]))

        # c4: the cancel inside the video VAE decode (the first progress event of the phase, a phase in which the core asks nothing yet), held to the same bound and to the phase it names
        run("a session without the VAE-decode cancel leg is caught", "every job the cell's plan names ran", lambda by, legs: legs.remove(by["c4"]))
        run("a c4 of the wrong kind is caught", "every job the cell's plan names ran", lambda by, legs: by["c4"].update(kind="completion"))
        run("a c4 that did not end the job is caught", "c4: the job ended cancelled", lambda by, legs: rcpt(by, "c4").update(outcome="job_completed"))
        run("a c4 fired in the denoise is caught (it would time the denoise's cancel twice)", "c4: the job ended cancelled",
            lambda by, legs: rcpt(by, "c4")["cancel"]["trigger"].update(status="denoise"))
        run("a c4 request that is not the one the session fixes is caught", "c4: the job ended cancelled", lambda by, legs: rcpt(by, "c4")["cancel"].update(requested="vae_decode:2"))
        run("a session told to cancel c4 in the denoise is caught: the leg is the VAE decode's", "c4: the job ended cancelled",
            lambda by, legs: rcpt(by, "c4")["cancel"].update(requested="denoise:3", trigger={"status": "denoise", "step": 3, "total_steps": 11, "phase": "denoise"}),
            session_mutate=lambda s: s.update(vae_cancel_at="denoise:3"))
        run("a record that does not name c4's trigger falls back to the plan's own and passes", None, session_mutate=lambda s: s.pop("vae_cancel_at"))
        run("a c4 cancelled at another step of the decode, which the record names, passes: the judge reads the record's own trigger", None,
            lambda by, legs: rcpt(by, "c4")["cancel"].update(requested="vae_decode:2", trigger={"status": "vae_decode", "step": 11, "total_steps": 11, "phase": "vae_decode"}),
            session_mutate=lambda s: s.update(vae_cancel_at="vae_decode:2"))
        run("a c4 whose record names a trigger the receipt does not carry is caught", "c4: the job ended cancelled", session_mutate=lambda s: s.update(vae_cancel_at="vae_decode:2"))
        run("a c4 cancel the gateway refused is caught", "c4: the job ended cancelled", lambda by, legs: rcpt(by, "c4")["cancel"].update(http=409))
        run("a c4 that left a clip is caught", "c4: the job ended cancelled", lambda by, legs: rcpt(by, "c4").update(media={"video": {"codec": "h264"}}))
        run("a c4 nobody acknowledged is caught", "c4: the job ended cancelled", lambda by, legs: rcpt(by, "c4")["event_counts"].pop("cancel_ack"))
        run("a c4 at 251 ms is caught", "c4: the cancel unwound within", lambda by, legs: rcpt(by, "c4").update(cancel_latency_ms=251.0))
        run("a c4 at 250 ms, the bound itself, passes", None, lambda by, legs: rcpt(by, "c4").update(cancel_latency_ms=250.0))
        run("a c4 latency the receipt does not carry is caught", "c4: the cancel unwound within", lambda by, legs: rcpt(by, "c4").pop("cancel_latency_ms"))
        run("a c4 whose runner was not held to the same bound is caught", "c4: the cancel unwound within", lambda by, legs: rcpt(by, "c4").update(checks=[]))
        run("a spill on the VAE-decode cancel leg is caught", "c4: the judged shared spill is 0.0 MB", lambda by, legs: rcpt(by, "c4")["vram"].update(peak_shared_spill_mb=300.0))
        run("a job with no host RAM stamp on c4 is caught", "c4: the machine's CPU load and host RAM", lambda by, legs: rcpt(by, "c4")["conditions"].pop("host_ram"))

        # 8. the machine's conditions
        run("a job with no CPU load stamp is caught", "c1: the machine's CPU load and host RAM", lambda by, legs: rcpt(by, "c1")["conditions"].pop("cpu_load"))
        run("a job whose host RAM was only read after the job is caught", "c1: the machine's CPU load and host RAM", lambda by, legs: rcpt(by, "c1")["conditions"]["host_ram"].pop("before_dispatch"))
        run("a job with no host RAM stamp is caught", "c2: the machine's CPU load and host RAM", lambda by, legs: rcpt(by, "c2")["conditions"].pop("host_ram"))
        run("a job whose host RAM was only read before the dispatch is caught", "c3: the machine's CPU load and host RAM", lambda by, legs: rcpt(by, "c3")["conditions"]["host_ram"].pop("after_job"))

        # 9. the core's own log: the exit line, the device-memory timeline, and the layers that nest
        def cexit(core, i):
            return core[f"job_{i}"]["exit"]

        def cdev(core, i):
            return core[f"job_{i}"]["device"]

        run("a session with no core log is caught (the instruments left no trace)", "c1: the core's own log reports the job's exit", core_mutate=lambda core: core.clear())
        run("a job the core's log never mentions is caught", "c2: the core's own log reports the job's exit", core_mutate=lambda core: core.pop("job_c2"))
        run("an exit line of the wrong kind is caught", "c2: the core's own log reports the job's exit", core_mutate=lambda core: cexit(core, "c2").update(kind="completed"))
        run("a completion the core says was cancelled is caught", "c1: the core's own log reports the job's exit", core_mutate=lambda core: cexit(core, "c1").update(kind="cancelled"))
        run("a completion's exit line without its tail is caught", "c3: the core's own log reports the job's exit", core_mutate=lambda core: cexit(core, "c3").pop("marker_to_returned_ms"))
        run("an exit line without the transformer's free is caught", "c1: the core's own log reports the job's exit", core_mutate=lambda core: cexit(core, "c1").pop("model_free_ms"))
        run("a cancel's exit line without the poll's split is caught", "c2: the core's own log reports the job's exit", core_mutate=lambda core: cexit(core, "c2").pop("flag_to_seen_ms"))
        run("a cancel's exit line without the unwind is caught", "c2: the core's own log reports the job's exit", core_mutate=lambda core: cexit(core, "c2").pop("seen_to_returned_ms"))
        run("an exit figure that is not a number is caught", "c3: the core's own log reports the job's exit", core_mutate=lambda core: cexit(core, "c3").update(model_frees=None))
        run("a job with no device-memory line is caught", "c1: the core's own log carries the plugin's device-memory timeline", core_mutate=lambda core: core["job_c1"].pop("device"))
        run("a plugin that did not count is caught", "c2: the core's own log carries the plugin's device-memory timeline", core_mutate=lambda core: core["job_c2"].update(device={"counted": False}))
        run("a timeline of too few samples is caught", "c3: the core's own log carries the plugin's device-memory timeline",
            core_mutate=lambda core: cdev(core, "c3").update(timeline=cdev(core, "c3")["timeline"][:5], samples=5))
        run("a sample count the timeline does not have is caught", "c1: the core's own log carries the plugin's device-memory timeline", core_mutate=lambda core: cdev(core, "c1").update(samples=3))
        run("a timeline whose times run backwards is caught", "c1: the core's own log carries the plugin's device-memory timeline",
            core_mutate=lambda core: cdev(core, "c1")["timeline"][4].update(t=0.1))
        run("a timeline with no denoise is caught", "c2: the core's own log carries the plugin's device-memory timeline",
            core_mutate=lambda core: [row.update(phase="export") for row in cdev(core, "c2")["timeline"] if row["phase"] == "denoise"])
        run("a timeline with no cold load is caught", "c3: the core's own log carries the plugin's device-memory timeline",
            core_mutate=lambda core: [row.update(phase="export") for row in cdev(core, "c3")["timeline"] if row["phase"] == "cold_load"])
        run("a peak below a count the timeline holds is caught", "c1: the core's own log carries the plugin's device-memory timeline", core_mutate=lambda core: cdev(core, "c1").update(peak_mb=100.0))
        run("a peak the line does not carry is caught", "c3: the core's own log carries the plugin's device-memory timeline", core_mutate=lambda core: cdev(core, "c3").pop("peak_mb"))
        run("a count below zero is caught", "c2: the core's own log carries the plugin's device-memory timeline", core_mutate=lambda core: cdev(core, "c2")["timeline"][3].update(live_mb=-5.0))
        run("rows the reader could not read are caught", "c1: the core's own log carries the plugin's device-memory timeline", core_mutate=lambda core: cdev(core, "c1").update(malformed_rows=2))
        run("a cancel whose split does not add up is caught", "c2: the core's exit figures add up", core_mutate=lambda core: cexit(core, "c2").update(flag_to_returned_ms=200.0))
        run("a cancel whose split is half a millisecond off is caught", "c2: the core's exit figures add up", core_mutate=lambda core: cexit(core, "c2").update(flag_to_returned_ms=60.5))
        run("a cancel whose split is off by what one printed decimal rounds to passes", None, core_mutate=lambda core: cexit(core, "c2").update(flag_to_returned_ms=60.1))
        run("a core that says it took longer than the runner saw is caught", "c2: the core's exit figures add up",
            core_mutate=lambda core: cexit(core, "c2").update(seen_to_returned_ms=288.0, flag_to_returned_ms=300.0, model_free_ms=30.0))
        run("a free longer than the unwind it is part of is caught", "c2: the core's exit figures add up", core_mutate=lambda core: cexit(core, "c2").update(model_free_ms=55.0))
        run("a free longer than the tail it is part of is caught", "c1: the core's exit figures add up", core_mutate=lambda core: cexit(core, "c1").update(model_free_ms=420.0))
        run("a cancel whose runner latency is not on the receipt cannot be nested and is caught", "c2: the core's exit figures add up", lambda by, legs: rcpt(by, "c2").pop("cancel_latency_ms"))
        run("a core log of a session with other job ids is caught", "c1: the core's own log reports the job's exit",
            core_mutate=lambda core: [core.update({k + "_other": core.pop(k)}) for k in list(core)])
        # c4's landing: the cancel is held to the phase it names by the core's own timeline, not only by what the runner asked for
        run("a c4 the core's log never mentions is caught", "c4: the core's own log reports the job's exit", core_mutate=lambda core: core.pop("job_c4"))
        run("a c4 whose core timeline ends in the denoise is caught: the trigger fired before the job reached the decode", "c4: the cancel landed inside the video VAE decode",
            core_mutate=lambda core: cdev(core, "c4")["timeline"].pop())

        def goes_on_into(phase):
            def mutate(core):                       # the decode's own row is there, and the job went on into the next phase before the cancel found it
                dev = cdev(core, "c4")
                dev["timeline"].append({**dev["timeline"][-1], "t": dev["timeline"][-1]["t"] + 1.0, "phase": phase})
                dev["samples"] = len(dev["timeline"])
            return mutate

        run("a c4 whose core timeline goes on into the audio vocoder is caught: the trigger fired late and the cancel timed another phase", "c4: the cancel landed inside the video VAE decode",
            core_mutate=goes_on_into("audio_vocoder"))
        run("a c4 whose core timeline goes on into the export is caught", "c4: the cancel landed inside the video VAE decode", core_mutate=goes_on_into("export"))
        run("a c4 whose core timeline goes on to the end of the job is caught", "c4: the cancel landed inside the video VAE decode", core_mutate=goes_on_into("end_to_end"))
        run("a c4 whose core timeline has no rows is caught (the landing is not known)", "c4: the cancel landed inside the video VAE decode",
            core_mutate=lambda core: cdev(core, "c4").update(timeline=[], samples=0))
        run("a c2 whose core timeline ends in the decode is not held to c4's phase (the denoise leg has its own rule)", None,
            core_mutate=lambda core: cdev(core, "c2")["timeline"][-1].update(phase="vae_decode"))
        run("a c4 whose exit line is of the wrong kind is caught", "c4: the core's own log reports the job's exit", core_mutate=lambda core: cexit(core, "c4").update(kind="completed"))
        run("a c4 whose split does not add up is caught", "c4: the core's exit figures add up", core_mutate=lambda core: cexit(core, "c4").update(flag_to_returned_ms=200.0))
        run("a c4 plugin that did not count is caught", "c4: the core's own log carries the plugin's device-memory timeline", core_mutate=lambda core: core["job_c4"].update(device={"counted": False}))
        run("a core that says the cancel took exactly what the runner saw passes (the layers may touch)", None, core_mutate=lambda core: cexit(core, "c2").update(
            flag_to_seen_ms=20.0, seen_to_returned_ms=51.0, flag_to_returned_ms=71.0, model_free_ms=31.0))
        run("a log with the platform's own reading missing passes (the system may not answer)", None, core_text=_synthetic_core_text(clean_legs, os_reading=False))

        # the reader of the log, on the literals the core's own test spells (native/tests/core/ipc_trace_test.cpp), on junk, and on the lines the clean log holds
        trace_test = ROOT / "native" / "tests" / "core" / "ipc_trace_test.cpp"
        trace_text = trace_test.read_text(encoding="utf-8", errors="replace") if trace_test.is_file() else ""

        def literal(name: str) -> str:
            m = re.search(name + r'\s*=\s*"((?:[^"\\]|\\.)*)"', trace_text)
            return m.group(1).replace('\\"', '"').replace("\\\\", "\\") if m else ""

        golden_exit, golden_device = literal("kGoldenExit"), literal("kGoldenDevice")
        verdict("the core's own test spells one exit line and one device-memory line as literals this reader can find", bool(golden_exit) and bool(golden_device), f"{trace_test} has no kGoldenExit / kGoldenDevice")
        parsed = parse_core_log("[core] " + golden_exit + "\n[core] " + golden_device + "\n")
        gx, gd = (parsed.get("abc123") or {}).get("exit") or {}, (parsed.get("abc123") or {}).get("device") or {}
        verdict("the reader parses the core's own exit literal: the kind, every figure as a number, the system's reading after the free",
                gx.get("kind") == "cancelled" and gx.get("flag_to_seen_ms") == 12.0 and gx.get("seen_to_returned_ms") == 508.0 and gx.get("flag_to_returned_ms") == 520.0
                and gx.get("model_free_ms") == 301.0 and gx.get("model_frees") == 1832.0 and gx.get("model_freed_mb") == 15310.5
                and gx.get("os_local_after_free_mb") == 1210.5 and gx.get("os_shared_after_free_mb") == 1180.3, f"{gx!r}")
        verdict("the reader parses the core's own device-memory literal: counted, the samples, the peak, the adapter, and every row with the system's three figures in their places",
                gd.get("counted") is True and gd.get("samples") == 3 and gd.get("peak_mb") == 17890.2 and gd.get("os") is True and gd.get("adapter") == "AMD Radeon RX 7900 XTX"
                and len(gd.get("timeline") or []) == 3 and gd["timeline"][1] == {"t": 12.5, "phase": "denoise", "step": 3, "live_mb": 17000.0, "os_local_mb": 17512.4,
                                                                                    "os_budget_mb": 22700.5, "os_shared_mb": 700.0}
                and gd["timeline"][2]["os_shared_mb"] == 1252.3 and not gd.get("malformed_rows"), f"{gd!r}")
        verdict("the reader parses the core's exit literal through the judge's own consistency rule (a cancel of 520 ms in the core is longer than a runner that saw 479)",
                not exit_consistency("cancel", gx, 479.0)[0] and exit_consistency("cancel", gx, 530.0)[0], f"{exit_consistency('cancel', gx, 479.0)} {exit_consistency('cancel', gx, 530.0)}")
        junk = parse_core_log("garbage\n[core] H3 sparse attention: no Veda predictor\n[core] job x exit kind=failed\n[core] job y device_memory {not json\n[core] job z device_memory [1,2]\n"
                              "[core] job w device_memory {\"counted\":false}\n[core] job v device_memory {\"counted\":true,\"timeline\":[[1,\"a\",0],[2,\"b\",0,5],\"x\"]}\n")
        verdict("the reader ignores lines that are not job lines, reads a bare exit line, and says what is wrong with a device line rather than guessing",
                set(junk) == {"x", "y", "z", "w", "v"} and junk["x"]["exit"] == {"kind": "failed"} and "error" in junk["y"]["device"] and "error" in junk["z"]["device"]
                and junk["w"]["device"] == {"counted": False} and junk["v"]["device"]["malformed_rows"] == 2 and junk["v"]["device"]["timeline"] == [{"t": 2.0, "phase": "b", "step": 0, "live_mb": 5.0}],
                json.dumps(junk)[:400])
        clean_parsed = parse_core_log(clean_core_text)
        verdict("the clean synthetic log parses into one exit line and one device line per job, the four job ids the receipts carry",
                set(clean_parsed) == {"job_c1", "job_c2", "job_c3", "job_c4"} and all("exit" in v and v["device"].get("counted") for v in clean_parsed.values()), str(sorted(clean_parsed)))

        # the core's shared GPU memory is one bar (Z-281): the figure each reading gives, which one judged, and the boundary
        def own_dev(peak: float) -> dict:
            return {"counted": True, "timeline": [{"t": 0.0, "phase": "setup", "step": 0, "live_mb": 0.0, "os_local_mb": 640.0, "os_budget_mb": 22800.0, "os_shared_mb": 44.0},
                                                  {"t": 9.0, "phase": "denoise", "step": 4, "live_mb": 1.0, "os_local_mb": 650.0, "os_budget_mb": 22800.0, "os_shared_mb": peak}]}

        c1_shape = core_shared_judgement({"peak_shared_mb": 314.7}, clean_parsed["job_c1"]["device"])
        verdict("the c1 shape: the runner's counter of 314.7 MB between the core's own samples (110.0 MB) is the judged peak and is 0.0 MB over the formula (the floor-only bar called it 58.7 over)",
                c1_shape["peak_mb"] == 314.7 and c1_shape["source"] == "sampled" and c1_shape["own_mb"] == 110.0 and c1_shape["sampled_mb"] == 314.7 and c1_shape["excess_mb"] == 0.0
                and c1_shape["within"] is True, json.dumps(c1_shape))
        edge = [core_shared_judgement({"peak_shared_mb": p}, {}) for p in (0.0, 255.9, 336.0, 336.1, 400.0)]
        verdict("the formula is the peak less 80 and 256, never below zero, and a leg passes at exactly 0.0: 336.0 passes, 336.1 is 0.1 over, 400 is 64.0 over",
                [j["excess_mb"] for j in edge] == [0.0, 0.0, 0.0, 0.1, 64.0] and [j["within"] for j in edge] == [True, True, True, False, False]
                and [round(core_shared_excess(p), 1) for p in (0.0, 255.9, 336.0, 336.1, 400.0)] == [0.0, 0.0, 0.0, 0.1, 64.0], json.dumps(edge)[:300])
        sliver = core_shared_judgement({"peak_shared_mb": 336.01}, {})
        verdict("a hundredth of a megabyte over the formula is shown as 0.1 and is not within (the bar is not rounded to zero), in the figure and in the detail",
                sliver["excess_mb"] == 0.1 and sliver["within"] is False and "judged spill 0.1 MB" in sliver["detail"], json.dumps(sliver))
        own_over = core_shared_judgement({"peak_shared_mb": 93.7}, own_dev(420.0))
        verdict("the core's own reading is the judged peak when it is the larger: 420 MB against a counter of 93.7 is 84.0 MB over, named as the core's",
                own_over["peak_mb"] == 420.0 and own_over["source"] == "own" and own_over["excess_mb"] == 84.0 and own_over["within"] is False and ", 420.0 MB, the core's," in own_over["detail"], json.dumps(own_over))
        tie = core_shared_judgement({"peak_shared_mb": 110.0}, own_dev(110.0))
        verdict("two equal readings are named as the core's own (the ruling's order: its own figure first)", tie["source"] == "own" and tie["peak_mb"] == 110.0 and tie["within"] is True, json.dumps(tie))
        higher_counter = core_shared_judgement({"peak_shared_mb": 200.0}, own_dev(150.0))
        verdict("a runner's counter above the core's own reading is the judged peak, named as the runner's, and the detail carries both figures",
                higher_counter["peak_mb"] == 200.0 and higher_counter["source"] == "sampled" and "the runner's 5 s counter (200.0 MB)" in higher_counter["detail"]
                and "the core's own reading (150.0 MB at its phase samples)" in higher_counter["detail"] and ", 200.0 MB, the runner's," in higher_counter["detail"], higher_counter["detail"])
        no_os = core_shared_judgement({"peak_shared_mb": 314.7}, {"counted": True, "timeline": [{"t": 0.0, "phase": "setup", "step": 0, "live_mb": 0.0}]})
        verdict("a line with no system reading is judged on the runner's counter under the formula, and the detail says it is an uninstrumented reading and the 80 MB a contract bound",
                no_os["own_mb"] is None and no_os["peak_mb"] == 314.7 and no_os["source"] == "sampled" and no_os["within"] is True and "uninstrumented reading" in no_os["detail"]
                and "80 MB contract bound" in no_os["detail"] and "256 MiB floor" in no_os["detail"] and "judged spill 0.0 MB" in no_os["detail"], no_os["detail"])
        no_counter = core_shared_judgement({"samples": 8}, own_dev(100.0))
        verdict("the core's own reading does not stand in for a counter that gave no shared figure: its peak is read, the leg is not within, and the detail says why",
                no_counter["peak_mb"] == 100.0 and no_counter["source"] == "own" and no_counter["sampled_mb"] is None and no_counter["within"] is False
                and "does not stand in alone" in no_counter["detail"], json.dumps(no_counter))
        unread = core_shared_judgement({}, {})
        verdict("no reading from either is unread, not zero: no peak, no excess, not within, and the detail says unread",
                unread["peak_mb"] is None and unread["excess_mb"] is None and unread["source"] is None and unread["within"] is False and "unread" in unread["detail"], json.dumps(unread))
        verdict("a boolean is not a reading, in the counter or in the core's own timeline",
                core_shared_judgement({"peak_shared_mb": True}, {})["peak_mb"] is None and own_shared_peak({"timeline": [{"os_shared_mb": True}]}) is None
                and own_shared_peak({"timeline": [{"live_mb": 5.0}]}) is None and own_shared_peak({}) is None and own_shared_peak(None) is None
                and own_shared_peak({"timeline": [{"os_shared_mb": 10.0}, {"os_shared_mb": 30.0}, {"os_shared_mb": 20.0}]}) == 30.0)

        def shared_checks(core: dict | None = None, mutate=None) -> dict:
            legs, session = copy.deepcopy(clean_legs), copy.deepcopy(clean_session)
            if mutate:
                mutate({leg["id"]: leg for leg in legs}, legs)
            checks, report = judge(session, legs, baseline, repo_table, prov_table, [root], prov_file_sha=prov_sha, core_log=parse_core_log(clean_core_text) if core is None else core)
            found = {n.split(":")[0]: (ok, d) for n, ok, d in checks if ": the core's own shared GPU memory is inside the standing formula" in n}
            found["report"] = report
            return found

        clean_bar = shared_checks()
        verdict("the clean session's three legs pass the bar, and c1's detail names the two readings, which one judged, the contract bound and the judged spill",
                all(clean_bar[i][0] for i in ("c1", "c2", "c3")) and "the runner's 5 s counter (314.7 MB)" in clean_bar["c1"][1] and "the core's own reading (110.0 MB at its phase samples)" in clean_bar["c1"][1]
                and "80 MB contract bound" in clean_bar["c1"][1] and "256 MiB floor" in clean_bar["c1"][1] and "judged spill 0.0 MB" in clean_bar["c1"][1], clean_bar["c1"][1])
        no_log = shared_checks(core={}, mutate=lambda by, legs: rcpt(by, "c2")["core_vram"].update(peak_shared_mb=480.0))
        verdict("with no core log at all the bar still judges the runner's counter (the absent instrument is section 9's red, not this one's): c1's 314.7 passes under the contract bound, 480 does not",
                no_log["c1"][0] and no_log["c3"][0] and not no_log["c2"][0] and "uninstrumented reading" in no_log["c1"][1] and "judged spill 144.0 MB" in no_log["c2"][1], str(no_log["c2"]))
        over_core = parse_core_log(clean_core_text)
        over_core["job_c2"]["device"]["timeline"][5]["os_shared_mb"] = 400.0
        over_bar = shared_checks(core=over_core)
        over_readings = over_bar["report"].get("core_readings") or {}
        over_reading = (over_readings.get("c2") or {}).get("memory") or {}
        verdict("one bar: for a core whose own reading is 400 MB the leg's check and the reading print the same judged spill, 64.0 MB, from the same peak",
                not over_bar["c2"][0] and "judged spill 64.0 MB" in over_bar["c2"][1] and over_reading.get("judged_spill_mb") == 64.0 and over_reading.get("judged_peak_mb") == 400.0
                and over_reading.get("judged_source") == "own" and "judged spill 64.0 MB (the figure the leg's check judges)" in "\n".join(core_reading_lines(over_readings)),
                over_bar["c2"][1])

        # the readings: where the shared memory came from, told from the same instants of the plugin's count and the system's
        def timeline(rows):
            return {"counted": True, "samples": len(rows), "peak_mb": max(r[3] for r in rows), "os": True, "adapter": "A", "malformed_rows": 0,
                    "timeline": [{"t": r[0], "phase": r[1], "step": r[2], "live_mb": r[3], "os_local_mb": r[4], "os_budget_mb": r[5], "os_shared_mb": r[6]} for r in rows]}

        # the card could not hold what the plugin asked for: the card's share stops at 16,500 MB, the rest is placed in system memory, the process's GPU-side total
        # beyond the plugin's count (the gap) stays at its 684 MB
        spill = memory_reading(timeline([(0.0, "setup", 0, 0.0, 640.0, 22800.0, 44.0), (9.0, "denoise", 4, 12000.0, 12640.0, 22800.0, 44.0),
                                         (20.0, "denoise", 11, 17500.0, 16500.0, 16600.0, 1684.0), (30.0, "vae_decode", 11, 17500.0, 16500.0, 16600.0, 1500.0)]), {"peak_shared_mb": 1300.0})
        verdict("a shared rise with the gap unchanged is read as allocations the card could not hold (1,640 MB placed in system memory, none the plugin never asked for)",
                spill["os"] and spill["shared_growth_mb"] == 1640.0 and spill["placed_in_shared_mb"] == 1640.0 and spill["never_asked_for_mb"] == 0.0 and spill["gap_growth_mb"] == 0.0
                and spill["shared_peak_at"]["phase"] == "denoise" and spill["shared_peak_at"]["step"] == 11 and spill["headroom_min_mb"] == 100.0, json.dumps(spill)[:420])
        # the card holds everything the plugin asked for and the driver took 1,156 MB of shared memory on top
        vendor = memory_reading(timeline([(0.0, "setup", 0, 0.0, 640.0, 22800.0, 44.0), (9.0, "denoise", 4, 12000.0, 12640.0, 22800.0, 44.0),
                                          (20.0, "denoise", 11, 17500.0, 18140.0, 22800.0, 1200.0)]), {})
        verdict("a shared rise with the gap growing by as much is read as memory the plugin never asked for (1,156 MB), none placed by the system",
                vendor["shared_growth_mb"] == 1156.0 and vendor["placed_in_shared_mb"] == 0.0 and vendor["never_asked_for_mb"] == 1156.0 and vendor["gap_growth_mb"] == 1156.0
                and vendor["headroom_min_mb"] == 4660.0, json.dumps(vendor)[:420])
        # a gap that fell while shared rose: the whole rise is placement, and never more than the rise
        fell = memory_reading(timeline([(0.0, "setup", 0, 0.0, 640.0, 22800.0, 44.0), (20.0, "denoise", 11, 17500.0, 15000.0, 15100.0, 1000.0)]), {})
        verdict("a gap that fell while shared rose is read as placement, the whole rise and no more",
                fell["placed_in_shared_mb"] == fell["shared_growth_mb"] == 956.0 and fell["never_asked_for_mb"] == 0.0 and fell["gap_growth_mb"] < 0.0, json.dumps(fell)[:300])
        # a gap that grew by more than the shared figure did (the card's own share grew with it): what the plugin never asked for is at most the shared rise
        beyond = memory_reading(timeline([(0.0, "setup", 0, 0.0, 640.0, 22800.0, 44.0), (20.0, "denoise", 11, 1000.0, 5000.0, 22800.0, 100.0)]), {})
        verdict("a gap that grew by more than the shared figure is read as the shared rise at most: 56 MB never asked for, none placed",
                beyond["shared_growth_mb"] == 56.0 and beyond["gap_growth_mb"] == 3416.0 and beyond["never_asked_for_mb"] == 56.0 and beyond["placed_in_shared_mb"] == 0.0,
                json.dumps(beyond)[:300])
        flat = memory_reading(timeline([(0.0, "setup", 0, 0.0, 640.0, 22800.0, 44.0), (20.0, "denoise", 11, 17500.0, 18140.0, 22800.0, 44.0)]), {})
        verdict("a shared figure that never rose is read as no rise: nothing placed, nothing unrequested",
                flat["shared_growth_mb"] == 0.0 and flat["placed_in_shared_mb"] == 0.0 and flat["never_asked_for_mb"] == 0.0 and flat["judged_spill_mb"] == 0.0, json.dumps(flat)[:300])
        verdict("the reading's judged spill is the standing formula on the larger of the two peaks: here the core's own 1,684 MB against the counter's 1,300, less the floor and the pinned bound",
                spill["judged_peak_mb"] == 1684.0 and spill["judged_source"] == "own" and spill["judged_spill_mb"] == round(1684.0 - CORE_SHARED_FLOOR_MB - CORE_PINNED_BOUND_MB, 1),
                json.dumps({k: spill[k] for k in ("judged_peak_mb", "judged_source", "judged_spill_mb")}))
        c1_shape_reading = memory_reading(timeline([(0.0, "setup", 0, 0.0, 640.0, 22800.0, 44.0), (9.0, "denoise", 4, 12000.0, 12640.0, 22800.0, 93.5)]), {"peak_shared_mb": 314.7})
        verdict("the c1 shape in the reading: the runner's counter of 314.7 MB between the core's own samples, which peak at 93.5 MB, is the judged peak and is 0.0 MB over the formula",
                c1_shape_reading["judged_peak_mb"] == 314.7 and c1_shape_reading["judged_source"] == "sampled" and c1_shape_reading["judged_spill_mb"] == 0.0
                and c1_shape_reading["shared_peak_mb"] == 93.5, json.dumps(c1_shape_reading)[:300])
        counter_over = memory_reading(timeline([(0.0, "setup", 0, 0.0, 640.0, 22800.0, 44.0), (9.0, "denoise", 4, 12000.0, 12640.0, 22800.0, 100.0)]), {"peak_shared_mb": 500.0})
        verdict("a runner's counter over the formula is the judged peak and the spill is the excess: 500 - 80 - 256 = 164.0 MB",
                counter_over["judged_peak_mb"] == 500.0 and counter_over["judged_source"] == "sampled" and counter_over["judged_spill_mb"] == 164.0, json.dumps(counter_over)[:300])
        bare = memory_reading({"counted": True, "timeline": [{"t": 0.0, "phase": "setup", "step": 0, "live_mb": 0.0}], "peak_mb": 0.0}, {"peak_shared_mb": 93.7})
        verdict("a timeline without the system's reading says so and carries the runner's own sampled peak instead", bare["os"] is False and bare["sampled_core_peak_shared_mb"] == 93.7)
        bare_over = memory_reading({"counted": True, "timeline": [{"t": 0.0, "phase": "setup", "step": 0, "live_mb": 0.0}], "peak_mb": 0.0}, {"peak_shared_mb": 400.0})
        verdict("a timeline without the system's reading is judged on the runner's counter under the same formula: 93.7 MB is 0.0 over, 400 MB is 64.0 over",
                bare["judged_peak_mb"] == 93.7 and bare["judged_source"] == "sampled" and bare["judged_spill_mb"] == 0.0 and bare_over["judged_peak_mb"] == 400.0
                and bare_over["judged_source"] == "sampled" and bare_over["judged_spill_mb"] == 64.0, json.dumps([bare, bare_over])[:300])
        tight = memory_reading(timeline([(0.0, "setup", 0, 0.0, 640.0, 22800.0, 44.0), (5.0, "cold_load", 0, 9000.0, 9640.0, 22800.0, 44.0), (9.0, "denoise", 1, 12000.0, 12640.0, 22800.0, 44.0),
                                         (10.0, "denoise", 2, 12000.0, 12640.0, 22800.0, 70.0), (11.0, "denoise", 3, 12000.0, 12640.0, 22800.0, 50.0),
                                         (20.0, "vae_decode", 11, 17500.0, 22700.0, 22800.0, 60.0), (21.0, "vae_decode", 12, 17500.0, 22700.0, 22800.0, 40.0)]), {})
        verdict("the table of a reading lists the first sample of each phase, the shared peak and the last sample, once each (the peak and the last even in the middle of a phase), "
                "and names the first sample where the headroom was least",
                [(row["phase"], row["step"]) for row in tight["table"]] == [("setup", 0), ("cold_load", 0), ("denoise", 1), ("denoise", 2), ("vae_decode", 11), ("vae_decode", 12)]
                and tight["headroom_min_mb"] == 100.0 and tight["headroom_min_at"] == {"phase": "vae_decode", "step": 11, "t": 20.0}
                and tight["shared_peak_at"] == {"phase": "denoise", "step": 2, "t": 10.0}, json.dumps(tight["table"])[:300])
        clean_report = core_readings(copy.deepcopy(clean_legs), clean_parsed)
        text_lines = "\n".join(core_reading_lines(clean_report))
        verdict("the reading lines say, per leg, the cancel layer by layer, each completion's tail and the memory in the core's own process",
                "c2 the cancel, layer by layer" in text_lines and "c1 the completion's tail" in text_lines and "c3 the completion's tail" in text_lines
                and "c1 memory, in the core's own process (adapter AMD Radeon RX 7900 XTX)" in text_lines and "the transformer's free 30.0 ms (900.0 releases, 9000.0 MB returned)" in text_lines
                and "what the pipes, the worker and the gateway add around the core: 10.0" in text_lines
                and "c1 of the 66.0 MB rise in shared GPU memory: 0.0 MB is allocations the plugin asked for that the system placed in system memory" in text_lines
                and "66.0 MB is memory the plugin never asked for" in text_lines
                and "c1 of the 66.0 MB rise" in text_lines
                and "on the larger of the runner's 5 s counter (314.7 MB) and the core's own peak (110.0 MB), 314.7 MB from the sampled: judged spill 0.0 MB (the figure the leg's check judges)" in text_lines,
                text_lines[:600])
        verdict("the reading lines say, per cancel leg, the phase the cancel found the job in (the last row of the core's own timeline), and that the law binds at any moment so a claim of it needs every phase measured",
                "c4 the cancel, layer by layer" in text_lines
                and f"c4 the cancel found the job in the {VAE_CANCEL_PHASE} phase (step 11, " in text_lines and "c2 the cancel found the job in the denoise phase (step 3, " in text_lines
                and f"this leg measures {VAE_CANCEL_PHASE}" in text_lines and "this leg measures denoise" in text_lines and "needs every phase measured" in text_lines
                and "the cancel found the job in" not in "".join(ln for ln in core_reading_lines(core_readings([leg for leg in copy.deepcopy(clean_legs) if leg["kind"] != "cancel"], clean_parsed))),
                text_lines[:900])
        unmarked_lines = "\n".join(core_reading_lines(core_readings(copy.deepcopy(clean_legs), {k: ({**v, "device": {**v["device"], "timeline": []}} if k == "job_c4" else v)
                                                                                                for k, v in clean_parsed.items()})))
        verdict("a cancel whose core timeline has no row says the phase it found the job in is not known, rather than naming one",
                "c4 the core's timeline has no row, so the phase the cancel found the job in is not known" in unmarked_lines
                and "c2 the cancel found the job in the denoise phase" in unmarked_lines, unmarked_lines[:600])
        verdict("a cancel's layers carry the worker's own latency when the session read the gateway's record of the job",
                "the worker's own flag -> unwound 66.5" in "\n".join(core_reading_lines(core_readings([{**leg, "job_record": {"cancel_latency_ms": 66.5}} if leg["kind"] == "cancel" else leg
                                                                                                            for leg in copy.deepcopy(clean_legs)], clean_parsed))))
        verdict("a leg the core's log does not mention is read as missing, not as zeros",
                "c1 the core's log has no exit line for the job" in "\n".join(core_reading_lines(core_readings(copy.deepcopy(clean_legs), {}))))
        bare_lines = "\n".join(core_reading_lines(core_readings(copy.deepcopy(clean_legs), parse_core_log(_synthetic_core_text(clean_legs, os_reading=False)))))
        none_lines = "\n".join(core_reading_lines(core_readings(copy.deepcopy(clean_legs), {k: {**v, "device": {"counted": False}} for k, v in clean_parsed.items()})))
        verdict("a reading says when the system's own figure is not in the line (the plugin's count and the runner's sampled peak instead) and when the plugin did not count at all",
                "c1 memory: the plugin counts up to" in bare_lines and "the operating system's reading is not in the line" in bare_lines and "in the core's own process" not in bare_lines
                and "read a shared peak of 93.7 MB" in bare_lines
                and "a contract bound on an uninstrumented reading): judged spill 0.0 MB" in bare_lines
                and "c1 memory: the core's log has no counted device-memory timeline for the job" in none_lines and "in the core's own process" not in none_lines, bare_lines[:300] + none_lines[:300])

        # 10. the record's own health, and who held the card (the ledgers: gpu_ledger.py, one before and one after every job)
        run("a record that names a failed read is caught", "record_errors is empty",
            session_mutate=lambda s: s.update(record_errors=["no gateway log at x: the shim lines cannot be counted"]))
        run("a record that carries no failed-read list is caught", "record_errors is empty", session_mutate=lambda s: s.pop("record_errors"))
        run("a record of an older version is caught", f"the record is version {RECORD_VERSION}", session_mutate=lambda s: s.update(record_version=1))
        run("a record that names no version is caught", f"the record is version {RECORD_VERSION}", session_mutate=lambda s: s.pop("record_version"))
        who = "the session read who holds the card"

        def empty_card(s):
            for name in LEDGER_ROLES:
                s["ledgers"][2]["roles"][name].update(dedicated_mb=0.0, shared_mb=0.0)
            s["ledgers"][2]["total"].update(dedicated_mb=0.0, shared_mb=0.0)

        run("a session that took no ledgers is caught", who, session_mutate=lambda s: s.pop("ledgers"))
        run("a record whose ledgers are not a list is caught", who, session_mutate=lambda s: s.update(ledgers={"label": "before_c1"}))
        run("a session that took no ledger after the cancel leg is caught", who, session_mutate=lambda s: s["ledgers"].pop(3))
        run("a session that took no ledger after the VAE-decode cancel leg is caught", who, session_mutate=lambda s: s["ledgers"].pop(7))
        run("a session that took no ledger before the VAE-decode cancel leg is caught", who, session_mutate=lambda s: s["ledgers"].pop(6))
        run("a session that took no ledger before the first job is caught", who, session_mutate=lambda s: s["ledgers"].pop(0))
        run("ledgers that come in another order than the jobs are caught", who, session_mutate=lambda s: s["ledgers"].reverse())
        run("a ledger for a job that never ran is caught", who, session_mutate=lambda s: s["ledgers"].append({**s["ledgers"][-1], "label": "after_c5"}))
        run("a ledger that is not an object is caught", who, session_mutate=lambda s: s["ledgers"].__setitem__(1, "after_c1"))
        run("a ledger whose counters could not be read is caught", who, session_mutate=lambda s: s["ledgers"][2].update(read_ok=False))
        run("a ledger read for another core than the session's is caught", who, session_mutate=lambda s: s["ledgers"][0].update(core_pid=1))
        run("a ledger of another schema is caught", who, session_mutate=lambda s: s["ledgers"][1].update(schema="zethus.gpu_ledger/0"))
        run("a ledger whose roles do not add up to its dedicated total is caught", who, session_mutate=lambda s: s["ledgers"][4]["total"].update(dedicated_mb=1.0))
        run("a ledger whose roles do not add up to its shared total is caught", who, session_mutate=lambda s: s["ledgers"][4]["total"].update(shared_mb=9000.0))
        run("a ledger with no total is caught", who, session_mutate=lambda s: s["ledgers"][4].pop("total"))
        run("a ledger with a role missing is caught", who, session_mutate=lambda s: s["ledgers"][5]["roles"].pop("worker"))
        run("a ledger with a role it should not have is caught", who, session_mutate=lambda s: s["ledgers"][5]["roles"].update(extra={"dedicated_mb": 1.0, "shared_mb": 0.0}))
        def below_zero_but_summed(s):
            # the figure goes below zero and another role takes up the difference, so that the roles still add up to the total: only the sign can catch it
            roles = s["ledgers"][3]["roles"]
            old = roles["core"]["shared_mb"]
            roles["core"]["shared_mb"] = -5.0
            roles["other"]["shared_mb"] = round(roles["other"]["shared_mb"] + old + 5.0, 1)

        run("a ledger with a figure below zero is caught", who, session_mutate=below_zero_but_summed)
        run("a ledger with a figure that is not a number is caught", who, session_mutate=lambda s: s["ledgers"][3]["roles"]["core"].update(dedicated_mb="much"))
        run("a ledger of an empty card is caught", who, session_mutate=empty_card)

        def total_off(delta):
            return lambda s: s["ledgers"][4]["total"].update(dedicated_mb=round(s["ledgers"][4]["total"]["dedicated_mb"] + delta, 1))

        run("a ledger whose total is a few MB off its roles is caught", who, session_mutate=total_off(5.0))
        run("a ledger whose total differs from its roles by no more than their rounding passes", None, session_mutate=total_off(0.5))

        # the ledger's own reader: the part a process plays is found by identity, and the totals are the sum of every process the counters list
        shell_names = {"dwm", "explorer", "winlogon", "csrss"}
        workloads = [{"pid": 20, "parent": 1, "process": "python", "commandline": "python -m uvicorn app.main:app --port 31100"},
                     {"pid": 21, "parent": 20, "process": "python", "commandline": "python -c from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=20)"},
                     {"pid": 22, "parent": 1, "process": "python", "commandline": "python -m app.engine.worker"}]
        counters = [{"pid": 10, "process": "hip_runner", "dedicated_mb": 300.0, "shared_mb": 50.0}, {"pid": 11, "process": "zethus-core", "dedicated_mb": 100.0, "shared_mb": 10.0},
                    {"pid": 20, "process": "python", "dedicated_mb": 8.0, "shared_mb": 1.0}, {"pid": 21, "process": "python", "dedicated_mb": 196.0, "shared_mb": 6.0},
                    {"pid": 22, "process": "python", "dedicated_mb": 50.0, "shared_mb": 0.0}, {"pid": 30, "process": "dwm", "dedicated_mb": 1500.0, "shared_mb": 48.0},
                    {"pid": 31, "process": "chrome", "dedicated_mb": 700.0, "shared_mb": 45.0}, {"pid": 32, "process": "python", "dedicated_mb": 120.0, "shared_mb": 2.0},
                    {"pid": 33, "process": "tiny", "dedicated_mb": 15.9, "shared_mb": 0.0}]
        led = ledger_build("before_c1", counters, workloads, 10, shell_names, read_ms=12.0)
        by_role = {n: led["roles"][n]["dedicated_mb"] for n in LEDGER_ROLES}
        verdict("the ledger names a process's part by identity: the pid the session started and any zethus-core are the core, a Zethus python with uvicorn on its command line is the gateway, "
                "any other is the worker, dwm is the shell, and a python the session did not start is another tenant's",
                by_role == {"core": 400.0, "gateway": 8.0, "worker": 246.0, "shell": 1500.0, "other": 835.9}
                and led["roles"]["core"]["processes"] == 2 and led["roles"]["worker"]["processes"] == 2 and led["roles"]["other"]["processes"] == 3, json.dumps(led["roles"]))
        verdict("the ledger's totals are the sum of every process the counters list, the listed holders are those of 16 MB or more largest first, and a ledger that read something says so",
                led["total"] == {"dedicated_mb": 2989.9, "shared_mb": 162.0, "processes": 9} and led["read_ok"] is True and led["core_pid"] == 10
                and [h["pid"] for h in led["holders"]] == [30, 31, 10, 21, 32, 11, 22] and all(h["pid"] not in (20, 33) for h in led["holders"])
                and [h["pid"] for h in ledger_build("s", [{"pid": 7, "process": "x", "dedicated_mb": 5.0, "shared_mb": 40.0}], [], None, shell_names)["holders"]] == [7],
                json.dumps(led["total"]) + str([h["pid"] for h in led["holders"]]))
        verdict("a ledger of no rows, or of rows that hold nothing, says it could not read the counters, and its one line says so",
                ledger_build("x", [], [], None, shell_names)["read_ok"] is False
                and ledger_build("x", [{"pid": 1, "process": "dwm", "dedicated_mb": 0.0, "shared_mb": 0.0}], [], None, shell_names)["read_ok"] is False
                and "could not be read" in summary_line(ledger_build("x", [], [], None, shell_names)) and "before_c1" in summary_line(led) and "core 400" in summary_line(led), summary_line(led))
        many = ledger_build("x", [{"pid": 100 + i, "process": f"p{i}", "dedicated_mb": 20.0 + i, "shared_mb": 0.0} for i in range(30)], [], None, shell_names)
        verdict("a ledger lists at most 24 holders, the largest, says how many it left out, and its totals still count every process",
                len(many["holders"]) == 24 and many["holders_not_listed"] == 6 and many["holders"][0]["pid"] == 129 and many["total"]["processes"] == 30
                and many["total"]["dedicated_mb"] == round(sum(20.0 + i for i in range(30)), 1), json.dumps(many["total"]))
        live_out = root / "ledger_live.json"
        live = subprocess.run([sys.executable, str(HERE / "gpu_ledger.py"), "--label", "selftest", "--out", str(live_out), "--lease", str(ROOT / "tools" / "ops" / "gpu_lease.py")],
                              capture_output=True, text=True, timeout=120)
        reading = load_json(live_out) if live_out.is_file() else {}
        verdict("gpu_ledger.py reads this machine's per-process counters: exit 0, a ledger that read, the compositor's share under the shell, and a document the judge's own check accepts",
                live.returncode == 0 and reading.get("read_ok") is True and reading.get("label") == "selftest" and (reading.get("roles") or {}).get("shell", {}).get("dedicated_mb", 0) > 0
                and (reading.get("total") or {}).get("processes", 0) > 0
                and ledger_faults([{**reading, "label": "before_c1"}, {**reading, "label": "after_c1"}], ["c1"], None) == [],
                f"exit {live.returncode}: {live.stdout[-200:]!r} {live.stderr[-300:]!r}")
        unread = subprocess.run([sys.executable, str(HERE / "gpu_ledger.py"), "--label", "selftest", "--out", str(root / "ledger_unread.json"), "--lease", str(root / "no_such_lease.py")],
                                capture_output=True, text=True, timeout=120)
        verdict("gpu_ledger.py does not hand back a ledger it could not make: pointed at a lease that is not there it ends non-zero with a message, never an empty document that reads as a card with nothing on it",
                unread.returncode != 0 and not (root / "ledger_unread.json").is_file(), f"exit {unread.returncode} {unread.stderr[-200:]!r}")
        led_read = ledger_readings(clean_session["ledgers"], {leg["id"]: facts(leg["receipt"]) for leg in clean_legs}, ["c1", "c2", "c3", "c4"])
        led_text = "\n".join(ledger_lines(led_read))
        verdict("the ledger readings say what everything but the core held at each dispatch, what the worker was left holding after each job, and print one row per boundary",
                led_read["others_before_dispatch_mb"] == {"c1": 2582.0, "c2": 3184.0, "c3": 3786.0, "c4": 4388.0}
                and led_read["worker_after_mb"] == {"c1": 196.0, "c2": 796.0, "c3": 1396.0, "c4": 1996.0}
                and led_read["runner_adapter_before_dispatch_mb"] == {"c1": 2354.9, "c2": 2354.9, "c3": 2354.9, "c4": 2354.9}
                and [row["label"] for row in led_read["rows"]] == ["before_c1", "after_c1", "before_c2", "after_c2", "before_c3", "after_c3", "before_c4", "after_c4"]
                and "everything but the core held at each dispatch: c1 2,582.0 MB, c2 3,184.0 MB, c3 3,786.0 MB, c4 4,388.0 MB" in led_text
                and "the core's idle footprint included: c1 2,354.9 MB" in led_text
                and "the worker held after each job: c1 196.0 MB, c2 796.0 MB, c3 1,396.0 MB, c4 1,996.0 MB" in led_text and led_text.count("before_c") == 4 and led_text.count("after_c") == 4, led_text[:600])
        verdict("a record with no readable ledger is read as missing, not as an empty card",
                "the record carries no readable ledger" in "\n".join(ledger_lines(ledger_readings([], {}, ["c1"]))) and ledger_readings(None, {}, ["c1"])["rows"] == [])

        # the core's poll gauge, one file per job in the folder next to the record (Z-267, F1), and the health views taken at the ledger boundaries: readings, never verdicts
        gauge_docs = _synthetic_gauges(clean_legs)
        gauge_dir = root / "gauge_dir"
        gauge_dir.mkdir()
        for name, body in gauge_docs.items():
            (gauge_dir / name).write_text(json.dumps(body), encoding="utf-8")
        gauge_recs = [{"id": leg["id"], "kind": leg["kind"], "poll_gauge": [f"poll_gauge_{n:04d}.json"]} for n, leg in enumerate(clean_legs, 1)]
        gauge_core = core_readings(copy.deepcopy(clean_legs), clean_parsed)
        # the writer's own field names (native/core/include/zethus/core/poll_gauge.hpp spells each as w.key("...")): what the judge reads from a gauge file must be among them, and the
        # synthetic files above must name no others - a field renamed in the writer would otherwise make every real gauge read as "not a poll gauge" on the card, where nothing here says so
        gauge_hpp = ROOT / "native" / "core" / "include" / "zethus" / "core" / GAUGE_WRITER
        try:
            writer_keys = set(re.findall(r'\.key\("([a-z_]+)"\)', gauge_hpp.read_text(encoding="utf-8", errors="replace"))) if gauge_hpp.is_file() else set()
        except OSError:
            writer_keys = set()
        gauge_read_keys = {"polls", "job_ms", "max_gap_ms", "by_phase", "cancel", "seen_at_ms", "site", "teardown_ms", "longest", "gap_ms", "from", "to", "phase", "steps_done", "at_ms"}
        invented = set()
        try:
            for doc in gauge_docs.values():
                invented |= set(doc) | set(doc.get("cancel") or {})
                for phase_doc in (doc.get("by_phase") or {}).values():
                    invented |= set(phase_doc)
                for listed in ("longest", "between_places"):
                    for item in doc.get(listed) or []:
                        invented |= set(item)
        except (AttributeError, TypeError):
            invented = {"(the synthetic gauge files are not the shape the writer's are)"}
        verdict("every field the judge reads from a poll gauge file is one poll_gauge.hpp writes",
                bool(writer_keys) and gauge_read_keys <= writer_keys, f"the writer names {len(writer_keys)} fields; not among them: {sorted(gauge_read_keys - writer_keys)}")
        verdict("the synthetic gauge files this self-test builds name no field poll_gauge.hpp does not write",
                bool(writer_keys) and invented <= writer_keys, f"not among the writer's fields: {sorted(invented - writer_keys)}")
        try:
            gauge = gauge_readings(gauge_recs, gauge_dir, gauge_core, True)
            gl = gauge["legs"]
            verdict("the gauge readings carry, per leg, the asks, the longest stretch with the two places it lay between, each phase's longest, and for a cancel the place of the first yes, "
                    "when it came and where the run ended after it, with the core's exit line's figures beside them (the synthetic gauge and log agree to the ms)",
                    set(gl) == {"c1", "c2", "c3", "c4"} and all(entry["read"] for entry in gl.values()) and gauge["on"] is True and gauge["files_present"] == 4 and gauge["unnamed_files"] == []
                    and gl["c1"]["polls"] == 6120 and gl["c1"]["job_ms"] == 41200.0 and gl["c1"]["max_gap_ms"] == 31.2
                    and gl["c1"]["longest"] == {"gap_ms": 31.2, "from": "the top of a block", "to": "the top of a block", "phase": "denoise", "steps_done": 4, "at_ms": 8800.0}
                    and gl["c1"]["by_phase"]["vae_decode"] == {"polls": 640, "max_gap_ms": 18.4} and gl["c1"]["cancel"] is None
                    and not any(key in gl[leg] for leg in ("c1", "c3") for key in ("teardown_vs_core_ms", "core_seen_to_returned_ms", "core_flag_to_seen_ms", "landed_phase", "landed_phase_longest_ms"))
                    and gl["c2"]["cancel"] == {"seen_at_ms": 5182.0, "site": "the top of a block", "teardown_ms": 48.0}
                    and gl["c4"]["cancel"] == {"seen_at_ms": 21352.0, "site": "between the video VAE's tiles", "teardown_ms": 48.0}
                    and gl["c2"]["teardown_vs_core_ms"] == 0.0 and gl["c4"]["teardown_vs_core_ms"] == 0.0 and gl["c4"]["core_seen_to_returned_ms"] == 48.0 and gl["c4"]["core_flag_to_seen_ms"] == 12.0
                    and gl["c2"]["landed_phase"] == "denoise" and gl["c2"]["landed_phase_longest_ms"] == 29.9
                    and gl["c4"]["landed_phase"] == VAE_CANCEL_PHASE and gl["c4"]["landed_phase_longest_ms"] == 16.8, json.dumps(gl)[:400])
            gauge_text = "\n".join(gauge_lines(gauge))
            verdict("the gauge lines give each leg's asks and longest stretch with its two places, phase and step, each phase's figures, and for a cancel the place of the first yes, when, "
                    "the run's end after it against the core's exit line, and the wait for the yes against the longest stretch of the phase it landed in",
                    "[READ] c1 the core's poll gauge (poll_gauge_0001.json): 6,120 asks in 41,200.0 ms; the longest stretch without one 31.2 ms, from \"the top of a block\" to \"the top of a block\" "
                    "in the denoise phase (step 4, 8,800.0 ms into the job)" in gauge_text
                    and "by phase: audio_vocoder 12.1 ms over 250 asks, denoise 31.2 ms over 5,200 asks, setup 8.4 ms over 30 asks, vae_decode 18.4 ms over 640 asks" in gauge_text
                    and "[READ] c4 the cancel as the gauge saw it: the first yes was at \"between the video VAE's tiles\", 21,352.0 ms into the job, and 48.0 ms from it to the end of the run; "
                    "the core's own exit line has 48.0 ms from its poll's yes to run() returning - the two agree (0.0 ms apart" in gauge_text
                    and "[READ] c2 the cancel as the gauge saw it: the first yes was at \"the top of a block\", 5,182.0 ms into the job, and 48.0 ms from it to the end of the run" in gauge_text
                    and "[READ] c4 the wait for that yes: the core's log has the flag raised 12.0 ms before its poll said yes, in a phase (vae_decode) whose longest stretch between two asks "
                    "was 16.8 ms" in gauge_text and "[READ] c2 the wait for that yes: the core's log has the flag raised 12.0 ms before its poll said yes, in a phase (denoise)" in gauge_text
                    and gauge_text.count("the cancel as the gauge saw it") == 2 and "c1 the cancel" not in gauge_text and "c3 the cancel" not in gauge_text
                    and "DISAGREE" not in gauge_text and "do not describe the same asks" not in gauge_text and "the gauge folder holds" not in gauge_text, gauge_text[:900])
            far_dir = root / "gauge_far"
            far_dir.mkdir()
            for name, body in gauge_docs.items():
                (far_dir / name).write_text(json.dumps(body), encoding="utf-8")
            slow_body = copy.deepcopy(gauge_docs["poll_gauge_0004.json"])
            slow_body["cancel"]["teardown_ms"] = 60.0
            (far_dir / "poll_gauge_0004.json").write_text(json.dumps(slow_body), encoding="utf-8")
            far_core = core_readings(copy.deepcopy(clean_legs), parse_core_log(clean_core_text.replace("flag_to_seen_ms=12.0", "flag_to_seen_ms=50.0")))
            far = gauge_readings(gauge_recs, far_dir, far_core, True)
            far_text = "\n".join(gauge_lines(far))
            verdict("a gauge whose run ended 12 ms after the core's own figure says the two disagree, and a wait for the yes longer than any stretch the gauge saw in that phase is said not to be "
                    "the same asks (a reading: the verdict does not move)",
                    far["legs"]["c4"]["teardown_vs_core_ms"] == 12.0 and far["legs"]["c2"]["teardown_vs_core_ms"] == 0.0 and "the two DISAGREE (12.0 ms apart" in far_text
                    and far_text.count("DISAGREE") == 1 and far_text.count("the wait was longer than any stretch the gauge saw there, so the gauge and the core's log do not describe the same asks") == 2
                    and far_text.count("the two agree") == 1, far_text[:700])
            broken_dir = root / "gauge_broken"
            broken_dir.mkdir()
            shutil.copyfile(gauge_dir / "poll_gauge_0001.json", broken_dir / "poll_gauge_0001.json")
            good_text = json.dumps(gauge_docs["poll_gauge_0001.json"])
            broken_files = {                                # file number: (what is in it, what the reading says of it; None for one that reads)
                2: ("this is not json", "is not JSON"),
                3: ("[1, 2, 3]", "is not a poll gauge"),
                4: ('{"polls": NaN, "job_ms": 1, "max_gap_ms": 1, "by_phase": {}}', "is not a poll gauge"),
                5: ('{"polls": 1, "job_ms": NaN, "max_gap_ms": 1, "by_phase": {}}', "is not a poll gauge"),
                6: ('{"polls": 1, "job_ms": 1, "max_gap_ms": Infinity, "by_phase": {}}', "is not a poll gauge"),
                7: ('{"polls": 1, "job_ms": 1, "max_gap_ms": 1}', "is not a poll gauge"),
                8: ('{"polls": 1, "job_ms": 1, "max_gap_ms": 1, "by_phase": [1]}', "is not a poll gauge"),
                9: ('{"polls": "6120", "job_ms": 1, "max_gap_ms": 1, "by_phase": {}}', "is not a poll gauge"),
                10: ("\ufeff" + good_text, None),            # a copy with a byte order mark (a file written by Windows PowerShell has one) reads
            }
            for number, (content, _why) in broken_files.items():
                (broken_dir / f"poll_gauge_{number:04d}.json").write_text(content, encoding="utf-8")
            broken_recs = [{"id": f"x{number}", "kind": "completion", "poll_gauge": [f"poll_gauge_{number:04d}.json"]} for number in range(1, 12)]     # 11 is not there
            broken_gauge = gauge_readings(broken_recs, broken_dir, {}, True)
            broken_text = "\n".join(gauge_lines(broken_gauge))
            broken_want = {f"x{n}": (None if why is None else f"poll_gauge_{n:04d}.json {why}") for n, (_c, why) in broken_files.items()}
            broken_want["x1"] = None
            broken_want["x11"] = "poll_gauge_0011.json cannot be read (FileNotFoundError)"
            verdict("a gauge file that is not there, is not JSON, is not an object, lacks one of its four required fields or breaks one (a number that is not finite or not a number, the phases not "
                    "a table) is a reading that says so for that leg and costs the others nothing, and a file with a byte order mark reads",
                    all((broken_gauge["legs"][i]["read"] if w is None else (not broken_gauge["legs"][i]["read"] and broken_gauge["legs"][i]["why"] == w)) for i, w in broken_want.items())
                    and broken_text.count("so there is no gauge reading for this leg") == 9 and "[READ] x1 the core's poll gauge (poll_gauge_0001.json): 6,120 asks" in broken_text
                    and "[READ] x10 the core's poll gauge (poll_gauge_0010.json): 6,120 asks" in broken_text, broken_text[:700])
            unnamed = "\n".join(gauge_lines(gauge_readings([{"id": "c1", "kind": "completion"}], gauge_dir, {}, None)))
            off = gauge_lines(gauge_readings(gauge_recs, gauge_dir, gauge_core, False))
            path_names = gauge_readings([{"id": "c1", "kind": "completion", "poll_gauge": ["sub/poll_gauge_0001.json", str(gauge_dir / "poll_gauge_0001.json"), "", 7]}], gauge_dir, {}, None)
            string_named = gauge_readings([{"id": "c1", "kind": "completion", "poll_gauge": "poll_gauge_0001.json"}], gauge_dir, {}, None)
            verdict("a record that names no gauge file reads nothing and says so in one line, one run with the gauge off says that, a name that is a path is not followed, a name that is not a "
                    "list of names is none, and a record that is not a list of legs does not raise",
                    unnamed == "  [READ] the core's poll gauge: the record names no gauge file for any leg (a session that ran without it, or from before it): no gauge reading"
                    and len(off) == 1 and "ran with -NoPollGauge" in off[0] and path_names["legs"]["c1"]["named"] == [] and not path_names["legs"]["c1"]["read"]
                    and string_named["legs"]["c1"]["named"] == [] and not string_named["legs"]["c1"]["read"]
                    and gauge_readings(None, gauge_dir, None, None)["legs"] == {} and gauge_readings("x", gauge_dir, {}, "yes")["on"] is None and gauge_readings(["x", {"id": 3}], gauge_dir, {}, None)["legs"] == {},
                    f"{unnamed!r} {off!r} {path_names['legs']['c1']!r}")
            multi_dir = root / "gauge_multi"
            multi_dir.mkdir()
            for name, body in gauge_docs.items():
                (multi_dir / name).write_text(json.dumps(body), encoding="utf-8")
            (multi_dir / "poll_gauge_0005.json").write_text(json.dumps(gauge_docs["poll_gauge_0001.json"]), encoding="utf-8")
            (multi_dir / "readme.json").write_text("{}", encoding="utf-8")                    # a file in the folder that is not a gauge's name is not listed
            multi = gauge_readings([{"id": "c1", "kind": "completion", "poll_gauge": ["poll_gauge_0003.json", "poll_gauge_0001.json"]}] + gauge_recs[1:], multi_dir, gauge_core, True)
            verdict("when a leg names two files the last is the one read, and a file in the folder that no leg names is listed",
                    multi["legs"]["c1"]["file"] == "poll_gauge_0001.json" and multi["legs"]["c1"]["named"] == ["poll_gauge_0003.json", "poll_gauge_0001.json"] and multi["legs"]["c1"]["job_ms"] == 41200.0
                    and multi["unnamed_files"] == ["poll_gauge_0005.json"] and multi["files_present"] == 5
                    and "the gauge folder holds 1 file(s) no leg names: poll_gauge_0005.json" in "\n".join(gauge_lines(multi)), json.dumps(multi["unnamed_files"]))
            quiet_dir = root / "gauge_quiet"
            quiet_dir.mkdir()
            quiet_body = copy.deepcopy(gauge_docs["poll_gauge_0001.json"])
            quiet_body["longest"] = []
            quiet_body["max_gap_ms"] = 6.5
            quiet_body["by_phase"] = {}
            (quiet_dir / "poll_gauge_0001.json").write_text(json.dumps(quiet_body), encoding="utf-8")
            quiet = gauge_readings(gauge_recs[:1], quiet_dir, {}, True)
            verdict("a gauge with no stretch long enough to be listed says its longest and that none is listed, not a place it does not have",
                    quiet["legs"]["c1"]["longest"] is None and quiet["legs"]["c1"]["max_gap_ms"] == 6.5
                    and "the longest stretch without one 6.5 ms (no stretch of 10 ms or more, so none is listed); by phase: none" in "\n".join(gauge_lines(quiet)), "\n".join(gauge_lines(quiet))[:300])
            no_yes = copy.deepcopy(gauge_docs["poll_gauge_0002.json"])
            del no_yes["cancel"]
            no_yes_dir = root / "gauge_no_yes"
            no_yes_dir.mkdir()
            (no_yes_dir / "poll_gauge_0002.json").write_text(json.dumps(no_yes), encoding="utf-8")
            no_yes_read = gauge_readings(gauge_recs[1:2], no_yes_dir, gauge_core, True)
            verdict("a cancel leg whose gauge saw no yes says so (the cancel was never seen by an ask), and its other figures are still read",
                    no_yes_read["legs"]["c2"]["cancel"] is None and "teardown_vs_core_ms" not in no_yes_read["legs"]["c2"]
                    and "[READ] c2 the cancel: the gauge saw no yes" in "\n".join(gauge_lines(no_yes_read)) and no_yes_read["legs"]["c2"]["polls"] == 480, "\n".join(gauge_lines(no_yes_read))[:300])
            junk_dir = root / "gauge_junk"
            junk_dir.mkdir()
            junk_base = copy.deepcopy(gauge_docs["poll_gauge_0002.json"])

            def junk_leg(number: int, edit) -> dict:
                body = copy.deepcopy(junk_base)
                edit(body)
                (junk_dir / f"poll_gauge_{number:04d}.json").write_text(json.dumps(body), encoding="utf-8")
                return gauge_readings([{"id": "c2", "kind": "cancel", "poll_gauge": [f"poll_gauge_{number:04d}.json"]}], junk_dir, gauge_core, True)["legs"]["c2"]

            junk_longest = junk_leg(101, lambda b: b.update(longest=["junk", None, {"gap_ms": "x", "from": "no"}, {"gap_ms": float("nan"), "from": "no"}] + b["longest"]))
            junk_phase = junk_leg(102, lambda b: b["by_phase"].update(junk=5, other="x"))
            cancel_text = junk_leg(103, lambda b: b.update(cancel="yes"))
            cancel_nan_at = junk_leg(104, lambda b: b["cancel"].update(seen_at_ms=float("nan")))
            cancel_nan_td = junk_leg(105, lambda b: b["cancel"].update(teardown_ms=float("nan")))
            cancel_no_site = junk_leg(106, lambda b: b["cancel"].pop("site"))
            verdict("what a gauge file holds that is not what the writer writes costs only that figure: stretches that are not objects or have no finite gap are passed over for the first that has "
                    "one, a phase that is not an object is left out, a cancel that is not an object or has no finite time or teardown is no cancel (no yes seen), and a cancel with no site has an "
                    "empty one",
                    junk_longest["read"] and junk_longest["longest"] == {"gap_ms": 29.9, "from": "the top of a block", "to": "the top of a block", "phase": "denoise", "steps_done": 2, "at_ms": 3100.0}
                    and junk_phase["read"] and sorted(junk_phase["by_phase"]) == ["denoise", "setup"]
                    and all(leg["read"] and leg["cancel"] is None and "teardown_vs_core_ms" not in leg for leg in (cancel_text, cancel_nan_at, cancel_nan_td))
                    and cancel_no_site["cancel"] == {"seen_at_ms": 5182.0, "site": "", "teardown_ms": 48.0}, json.dumps([junk_longest, junk_phase, cancel_no_site])[:500])
            no_core = gauge_readings(gauge_recs[:2], gauge_dir, None, True)
            no_core_for_leg = gauge_readings(gauge_recs[1:2], gauge_dir, {}, True)
            mixed = gauge_readings([gauge_recs[0], {"id": "c2", "kind": "cancel"}], gauge_dir, gauge_core, True)
            mixed_lines = gauge_lines(mixed)
            verdict("a gauge is read when the core's log was not (no readings at all, or none for that leg): its own figures stand and nothing is compared; a record that names a file for one leg "
                    "and none for the next gives the one and says so for the other",
                    no_core["legs"]["c1"]["read"] and no_core["legs"]["c2"]["read"] and "teardown_vs_core_ms" not in no_core["legs"]["c2"]
                    and no_core_for_leg["legs"]["c2"]["read"] and no_core_for_leg["legs"]["c2"]["cancel"] is not None and "teardown_vs_core_ms" not in no_core_for_leg["legs"]["c2"]
                    and no_core_for_leg["legs"]["c2"]["landed_phase"] is None
                    and len(mixed_lines) == 3 and mixed_lines[0].startswith("  [READ] c1 the core's poll gauge (poll_gauge_0001.json)")
                    and mixed_lines[1] == "  [READ] c2 the core's poll gauge: the record names no gauge file for it, so there is no gauge reading for this leg"
                    and "no leg names: poll_gauge_0002.json, poll_gauge_0003.json, poll_gauge_0004.json" in mixed_lines[2], "\n".join(mixed_lines)[-500:])
            edge_dir = root / "gauge_edge"
            edge_dir.mkdir()
            edge_rows = {}
            for number, teardown in ((1, 53.0), (2, 53.1), (3, 43.0), (4, 42.9)):       # the core's own figure for c4 is 48.0 ms: 5.0 apart agrees, 5.1 does not, on either side
                body = copy.deepcopy(gauge_docs["poll_gauge_0004.json"])
                body["cancel"]["teardown_ms"] = teardown
                (edge_dir / f"poll_gauge_{number:04d}.json").write_text(json.dumps(body), encoding="utf-8")
                edge_rows[number] = "\n".join(gauge_lines(gauge_readings([{"id": "c4", "kind": "cancel", "poll_gauge": [f"poll_gauge_{number:04d}.json"]}], edge_dir, gauge_core, True)))
            verdict("the gauge and the core's exit line are read as agreeing up to 5 ms apart, on either side, and disagreeing beyond it",
                    [("the two agree" in edge_rows[n], "the two DISAGREE" in edge_rows[n]) for n in (1, 2, 3, 4)] == [(True, False), (False, True), (True, False), (False, True)],
                    json.dumps(edge_rows)[:500])
            wait_rows = []
            for wait_ms in ("21.7", "21.9"):                                            # c4 landed in a phase whose longest stretch was 16.8 ms: 5 ms of slack on top of it
                wait_core = core_readings(copy.deepcopy(clean_legs), parse_core_log(clean_core_text.replace("flag_to_seen_ms=12.0", f"flag_to_seen_ms={wait_ms}")))
                wait_rows.append("do not describe the same asks" in "\n".join(gauge_lines(gauge_readings(gauge_recs, gauge_dir, wait_core, True))))
            verdict("a wait for the yes is said not to be the gauge's asks only when it is longer than the phase's longest stretch by more than 5 ms", wait_rows == [False, True], str(wait_rows))
            health_rows = runtime_views(clean_session["health_views"])
            health_text = "\n".join(runtime_view_lines(health_rows))
            verdict("the health views are read in order, one row per boundary, with the operating system's counter less the runtime view and how fresh the counter was, and print as a table",
                    [r["label"] for r in health_rows] == [entry["label"] for entry in clean_session["ledgers"]] and all(r["read_ok"] for r in health_rows)
                    and health_rows[0]["vram_dedicated_runtime_mb"] == 196.0 and health_rows[0]["vram_dedicated_os_mb"] == 2596.0 and health_rows[0]["vram_dedicated_used_mb"] == 2596.0
                    and health_rows[0]["os_minus_runtime_mb"] == 2400.0 and health_rows[-1]["os_minus_runtime_mb"] == 2610.0
                    and health_rows[-1]["vram_dedicated_os_source"] == "last_sample" and health_rows[-1]["vram_dedicated_os_age_s"] == 12.5
                    and "the worker's runtime view of the device beside the operating system's counter at each boundary" in health_text and health_text.count("before_c") == 4
                    and health_text.count("after_c") == 4 and "last_sample (12.5 s old)" in health_text and "live (0.4 s old)" in health_text
                    and re.search(r"before_c1\s+196\.0\s+2,596\.0\s+2,596\.0\s+2,400\.0\s+live \(0\.4 s old\)", health_text) is not None, health_text[:600])
            unread_rows = runtime_views([{"label": "before_c1", "read_ok": False, "vram_dedicated_os_mb": 99.0},
                                         {"label": "after_c1", "read_ok": True, "vram_dedicated_runtime_mb": "300", "vram_dedicated_os_mb": float("nan"), "vram_dedicated_os_source": 7}, 5, "x",
                                         {"label": 3}, {"read_ok": True}])
            unread_text = "\n".join(runtime_view_lines(unread_rows))
            verdict("a health view that could not be read is a row that says so and keeps none of its figures, a field that is not a finite number (a string, NaN) or a source that is not text is "
                    "a dash, and what is not a view at all is skipped",
                    [r["label"] for r in unread_rows] == ["before_c1", "after_c1"] and unread_rows[0]["read_ok"] is False and unread_rows[0]["vram_dedicated_os_mb"] is None
                    and unread_rows[1]["vram_dedicated_runtime_mb"] is None and unread_rows[1]["vram_dedicated_os_mb"] is None and unread_rows[1]["vram_dedicated_os_source"] is None
                    and unread_rows[1]["os_minus_runtime_mb"] is None and "before_c1   the health endpoint did not answer" in unread_text and runtime_views(None) == []
                    and runtime_views("garbage") == [] and "the record carries no health view" in "\n".join(runtime_view_lines([])), unread_text)

            table_rows = runtime_views([{"label": "t1", "read_ok": True, "vram_dedicated_used_mb": 600.0, "vram_dedicated_runtime_mb": 100.0, "vram_dedicated_os_mb": 500.0,
                                         "vram_dedicated_os_source": "live", "vram_dedicated_os_age_s": 0.4},
                                        {"label": "t2", "read_ok": True, "vram_dedicated_os_mb": 500.0}, {"label": "t3", "read_ok": True, "vram_dedicated_runtime_mb": 100.0},
                                        {"label": "t4", "read_ok": True, "vram_dedicated_runtime_mb": 100.0, "vram_dedicated_os_mb": 500.3, "vram_dedicated_os_source": "unavailable"}])
            table_text = "\n".join(runtime_view_lines(table_rows))
            verdict("the table puts the runtime view, the operating system's counter, the larger of the two and their difference each in its own column; a difference needs both figures and is kept "
                    "to a tenth of a MB; a view that could not be read is one line and no figures",
                    re.search(r"t1\s+100\.0\s+500\.0\s+600\.0\s+400\.0\s+live \(0\.4 s old\)", table_text) is not None
                    and [r["os_minus_runtime_mb"] for r in table_rows] == [400.0, None, None, 400.3]
                    and re.search(r"t2\s+-\s+500\.0\s+-\s+-\s+-", table_text) is not None and re.search(r"t4\s+100\.0\s+500\.3\s+-\s+400\.3\s+unavailable\s*$", table_text, re.M) is not None
                    and unread_text.count("before_c1") == 1, table_text)
        except Exception as exc:                         # a reading that raises is a failed verdict, and the rest of the self-test still runs
            verdict("the gauge and the health readings raise nothing on any shape a record or a file can have", False, f"{type(exc).__name__}: {exc}")

        # the report: it carries every leg and the readings
        _checks, report = judge(copy.deepcopy(clean_session), copy.deepcopy(clean_legs), baseline, repo_table, prov_table, [root], prov_file_sha=prov_sha, core_log=parse_core_log(clean_core_text))
        verdict("the report carries each leg's exit line and device-memory timeline and the readings of the core's own log",
                all(j["core_exit"] and j["core_device"] for j in report["legs"]) and set(report["core_readings"]) == {"c1", "c2", "c3", "c4"}
                and ((report["core_readings"].get("c2") or {}).get("layers") or {}).get("core_flag_to_returned_ms") == 60.0
                and (report["core_readings"].get("c2") or {}).get("landed_in", {}).get("phase") == "denoise"
                and (report["core_readings"].get("c4") or {}).get("landed_in", {}).get("phase") == VAE_CANCEL_PHASE and "landed_in" not in report["core_readings"]["c1"],
                json.dumps(report["core_readings"].get("c2"))[:300])
        verdict("the report carries the ledger readings: what everything but the core held at each dispatch and what the worker held after each job",
                report["ledger_readings"]["others_before_dispatch_mb"] == {"c1": 2582.0, "c2": 3184.0, "c3": 3786.0, "c4": 4388.0}
                and report["ledger_readings"]["worker_after_mb"] == {"c1": 196.0, "c2": 796.0, "c3": 1396.0, "c4": 1996.0}, json.dumps(report["ledger_readings"])[:300])
        verdict("the report lists the four legs with their latents and the readings against the legacy route",
                [j["id"] for j in report["legs"]] == ["c1", "c2", "c3", "c4"] and report["readings"]["legacy"]["cold_end_to_end_s"] == 103.08
                and report["readings"]["c1_end_to_end_speedup_vs_legacy_cold"] is not None and all(report["legs"][0]["latent_sha256"].values()),
                json.dumps(report["readings"])[:300])
        lines = table(report)
        verdict("the table prints one row per leg with the core's peaks", len(lines) == 6 and all(j["id"] in "".join(lines) for j in report["legs"]), "\n".join(lines)[:300])

        # the route diff on its own: the --routes-only door.
        # Z-530: it is given the FIXTURE table (below floor), not the live one - the live entry already reads the
        # minimum, so promoting it produced a copy identical to its source and this door read FAIL on a clean tree.
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--routes-only", "--repo-table", str(repo_table_path_fixture), "--prov-table", str(prov_path),
                               "--family", "ltx25_uncensored"], capture_output=True, text=True)
        verdict("--routes-only passes the tool's own copy", proc.returncode == 0 and "[PASS]" in proc.stdout, proc.stdout[-200:] + proc.stderr[-200:])
        bad = root / "bad_routes.json"
        bad.write_text(json.dumps(widen(prov_table)), encoding="utf-8")
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--routes-only", "--repo-table", str(repo_table_path), "--prov-table", str(bad),
                               "--family", "ltx25_uncensored"], capture_output=True, text=True)
        verdict("--routes-only fails a copy that changed another entry", proc.returncode == 1 and "[FAIL]" in proc.stdout, proc.stdout[-200:])
        # the diff counts the entries that changed, not only the first: a second change after the family's own is found
        two = {"routes": [{"family": "f", "qualification": "build_verified", "reason": "r"}, {"family": "g", "qualification": "build_verified", "reason": "s"}]}
        two_prov = copy.deepcopy(two)
        two_prov["routes"][0].update(qualification="e2e_verified", reason="r [provisional copy x]")
        verdict("a synthetic copy with only the family's entry promoted passes the diff", route_diff(two, two_prov, "f", "e2e_verified")[0])
        two_prov["routes"][1]["reason"] = "s edited"
        verdict("a copy that changes a second entry after the family's own is caught", not route_diff(two, two_prov, "f", "e2e_verified")[0])

        # the command itself: a session record on disk (legs.json, the receipts it names, the baseline and the tables under run_root) -> verdict, receipt file and exit code
        # Z-530: the routes table staged here is the FIXTURE one (below floor), not the live file - staging the live
        # table overwrote the fixture entry above, so the judge compared a table whose entry already read the minimum
        # and every route check failed on a clean tree ("nothing was provisional").
        for rel, src in ((CELLS["ltx25_uncensored"]["baseline"], ROOT / CELLS["ltx25_uncensored"]["baseline"]), ("backend/app/engine/ipc/native_routes.json", repo_table_path_fixture)):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, root / rel)
        sess_dir = root / "session_cmd"
        sess_dir.mkdir()
        shutil.copyfile(prov_path, sess_dir / "native_routes.provisional.json")

        def prepare(tag: str, leg_mod=None, drop_receipt: str | None = None):
            session, legs = copy.deepcopy(clean_session), copy.deepcopy(clean_legs)
            if leg_mod:
                leg_mod({leg["id"]: leg for leg in legs})
            records = []
            for index, leg in enumerate(legs, 1):
                receipt = leg["receipt"]
                receipt.pop("_path", None)
                rel = Path("outputs") / "receipts" / f"{tag}_receipt_{leg['id']}.json"
                if leg["id"] != drop_receipt:
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    (root / rel).write_text(json.dumps(receipt), encoding="utf-8")
                records.append({"id": leg["id"], "kind": leg["kind"], "tag": f"{tag}_{leg['id']}", "receipt": str(rel).replace("\\", "/"), "runlog": "x.log", "exit": leg["exit"],
                                "host_memory_before": leg["host_memory_before"], "poll_gauge": [f"poll_gauge_{index:04d}.json"],
                                "job_record": ({"job_id": receipt.get("job_id"), "status": "cancelled", "cancel_latency_ms": 66.5} if leg["kind"] == "cancel" else None)})
            session["routes"]["provisional_file"] = "native_routes.provisional.json"
            return session, records

        def judge_command(tag: str, legs_json: Path):
            out = root / f"{tag}_receipts_out"
            # Z-530: --root is passed explicitly. The records carry paths relative to the scratch `root`, and without
            # --root the tool resolves them against its OWN tree, so the judge read this repository's real receipts
            # instead of the synthetic ones and four CLI cases went red for figures that belong to another run.
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(legs_json), "--root", str(root), "--receipts-dir", str(out)],
                                  capture_output=True, text=True, cwd=str(root))
            return proc, sorted(out.glob("*.json")) if out.is_dir() else []

        def command(tag: str, leg_mod=None, drop_receipt: str | None = None):
            session, records = prepare(tag, leg_mod, drop_receipt)
            legs_json = sess_dir / f"{tag}_legs.json"
            legs_json.write_text(json.dumps({**session, "ticket": "Z-251", "run_root": str(root), "legs": records}), encoding="utf-8")
            return judge_command(tag, legs_json)

        (sess_dir / "core_stderr.log").write_text(clean_core_text, encoding="utf-8")
        (sess_dir / GAUGE_DIR).mkdir()
        for name, body in gauge_docs.items():
            (sess_dir / GAUGE_DIR / name).write_text(json.dumps(body), encoding="utf-8")
        proc, files = command("cmd_clean")
        written = load_json(files[0]) if len(files) == 1 else {}
        verdict("the command reads a session record and its receipts, judges them, prints PASS, exits 0 and writes the check's own receipt (..._z251_cell_check_pass.json)",
                proc.returncode == 0 and "[VERDICT: PASS]" in proc.stdout and len(files) == 1 and files[0].name.endswith("_z251_cell_check_pass.json")
                and written.get("verdict") == "PASS" and [j["id"] for j in written.get("legs", [])] == ["c1", "c2", "c3", "c4"],
                f"exit {proc.returncode}: {proc.stdout[-300:]!r} {proc.stderr[-200:]!r} files {[f.name for f in files]}")
        verdict("the command reads the core's log next to the session record, prints what it says (the cancel's layers and the phase it found the job in, the tail, the memory) and keeps it in its receipt",
                "[READ] c2 the cancel, layer by layer" in proc.stdout and "[READ] c4 the cancel, layer by layer" in proc.stdout and "[READ] c1 the completion's tail" in proc.stdout
                and "[READ] c3 memory, in the core's own process" in proc.stdout
                and f"[READ] c4 the cancel found the job in the {VAE_CANCEL_PHASE} phase" in proc.stdout and "[READ] c2 the cancel found the job in the denoise phase" in proc.stdout
                and set(written.get("core_readings") or {}) == {"c1", "c2", "c3", "c4"} and (written.get("core_log") or {}).get("present") is True
                and (written.get("core_log") or {}).get("jobs") == ["job_c1", "job_c2", "job_c3", "job_c4"]
                and "the worker's own flag -> unwound 66.5" in proc.stdout and ((written.get("legs") or [{}, {}])[1].get("job_record") or {}).get("cancel_latency_ms") == 66.5,
                f"{proc.stdout[-400:]!r} {json.dumps(written.get('core_log'))}")
        verdict("the command prints who held the card at each boundary and what everything but the core held at each dispatch, and keeps the ledger readings in its receipt",
                "[READ] who holds the card at each boundary" in proc.stdout and "[READ] everything but the core held at each dispatch: c1 2,582.0 MB" in proc.stdout
                and (written.get("ledger_readings") or {}).get("worker_after_mb") == {"c1": 196.0, "c2": 796.0, "c3": 1396.0, "c4": 1996.0}
                and [e.get("label") for e in (written.get("session") or {}).get("ledgers") or []] == [e["label"] for e in clean_session["ledgers"]], f"{proc.stdout[-500:]!r}")
        verdict("the command prints the core's poll gauge per leg and the health views at the boundaries, and keeps both in its receipt",
                "[READ] c1 the core's poll gauge (poll_gauge_0001.json): 6,120 asks" in proc.stdout and "[READ] c4 the cancel as the gauge saw it: the first yes was at \"between the video VAE's tiles\"" in proc.stdout
                and "[READ] c2 the wait for that yes" in proc.stdout and "[READ] the worker's runtime view of the device beside the operating system's counter at each boundary" in proc.stdout
                and ((((written.get("gauge_readings") or {}).get("legs") or {}).get("c4") or {}).get("cancel") or {}).get("site") == "between the video VAE's tiles"
                and (written.get("gauge_readings") or {}).get("on") is True and len(written.get("runtime_views") or []) == 8
                and (written.get("runtime_views") or [{}])[0].get("os_minus_runtime_mb") == 2400.0, f"{proc.stdout[-700:]!r}")
        garbage_dir = root / "session_gauge_garbage"
        garbage_dir.mkdir()
        shutil.copyfile(prov_path, garbage_dir / "native_routes.provisional.json")
        (garbage_dir / "core_stderr.log").write_text(clean_core_text, encoding="utf-8")
        (garbage_dir / GAUGE_DIR).mkdir()
        for n in range(1, 5):
            (garbage_dir / GAUGE_DIR / f"poll_gauge_{n:04d}.json").write_text("{ torn", encoding="utf-8")
        garbage_session, garbage_records = prepare("cmd_gauge_garbage")
        garbage_session["health_views"] = [None, 3, {"label": "before_c1", "read_ok": "yes"}]
        (garbage_dir / "legs.json").write_text(json.dumps({**garbage_session, "ticket": "Z-251", "run_root": str(root), "legs": garbage_records}), encoding="utf-8")
        proc_garbage, files_garbage = judge_command("cmd_gauge_garbage", garbage_dir / "legs.json")
        verdict("a gauge that cannot be read and health views that are not views move nothing the judge decides: the verdict is still PASS with exit 0, and the readings say, per leg, that the "
                "file is not JSON",
                proc_garbage.returncode == 0 and "[VERDICT: PASS]" in proc_garbage.stdout and len(files_garbage) == 1
                and proc_garbage.stdout.count("is not JSON, so there is no gauge reading for this leg") == 4
                and "before_c1   the health endpoint did not answer" in proc_garbage.stdout,
                f"exit {proc_garbage.returncode}: {proc_garbage.stdout[-500:]!r} {proc_garbage.stderr[-300:]!r}")
        off_dir = root / "session_gauge_off"
        off_dir.mkdir()
        shutil.copyfile(prov_path, off_dir / "native_routes.provisional.json")
        (off_dir / "core_stderr.log").write_text(clean_core_text, encoding="utf-8")
        off_session, off_records = prepare("cmd_gauge_off")
        off_session["poll_gauge_on"] = False
        for rec in off_records:
            rec["poll_gauge"] = []
        (off_dir / "legs.json").write_text(json.dumps({**off_session, "ticket": "Z-251", "run_root": str(root), "legs": off_records}), encoding="utf-8")
        proc_off, files_off = judge_command("cmd_gauge_off", off_dir / "legs.json")
        written_off = load_json(files_off[0]) if len(files_off) == 1 else {}
        verdict("a session that ran with -NoPollGauge says so in the judge's readings and keeps that in the receipt, and its verdict is the one it would have had with the gauge",
                proc_off.returncode == 0 and "[VERDICT: PASS]" in proc_off.stdout and "ran with -NoPollGauge, so there is no gauge reading" in proc_off.stdout
                and "[READ] c1 the core's poll gauge (" not in proc_off.stdout and (written_off.get("gauge_readings") or {}).get("on") is False, proc_off.stdout[-500:])
        proc, files = command("cmd_slow_cancel", leg_mod=lambda by: by["c2"]["receipt"].update(cancel_latency_ms=300.0))
        written = load_json(files[0]) if len(files) == 1 else {}
        verdict("the command exits 1, prints FAIL and writes a fail receipt for a session with a red check",
                proc.returncode == 1 and "[VERDICT: FAIL]" in proc.stdout and "[FAIL] c2: the cancel unwound within" in proc.stdout and len(files) == 1
                and files[0].name.endswith("_z251_cell_check_fail.json") and written.get("verdict") == "FAIL" and any(c["ok"] is False for c in written.get("checks", [])),
                f"exit {proc.returncode}: {proc.stdout[-300:]!r} files {[f.name for f in files]}")
        proc, files = command("cmd_no_receipt", drop_receipt="c1")
        verdict("the command exits 1 and names the leg when a receipt the session names is not there",
                proc.returncode == 1 and "no receipt" in proc.stdout and "c1" in proc.stdout and not files, f"exit {proc.returncode}: {proc.stdout[-200:]!r}")

        # a session whose core wrote no log (the file is not next to legs.json) fails the checks that name it
        bare_dir = root / "session_nocore"
        bare_dir.mkdir()
        shutil.copyfile(prov_path, bare_dir / "native_routes.provisional.json")
        bare_session, bare_records = prepare("cmd_nocore")
        (bare_dir / "legs.json").write_text(json.dumps({**bare_session, "ticket": "Z-251", "run_root": str(root), "legs": bare_records}), encoding="utf-8")
        proc, files = judge_command("cmd_nocore", bare_dir / "legs.json")
        written = load_json(files[0]) if len(files) == 1 else {}
        verdict("the command fails a session that has no core log, names the missing exit line of every job and records that the log is absent",
                proc.returncode == 1 and "[VERDICT: FAIL]" in proc.stdout and all(f"[FAIL] {i}: the core's own log reports the job's exit" in proc.stdout for i in ("c1", "c2", "c3", "c4"))
                and (written.get("core_log") or {}).get("present") is False, f"exit {proc.returncode}: {proc.stdout[-300:]!r}")

        core_src = ROOT / "native" / "core" / "src" / "ipc_engine.cpp"
        verdict("the rule the judge rounds to is the one the core states in its own source (ipc_engine.cpp refuses a width or height that is not a nonzero multiple of 64)",
                core_src.is_file() and states_size_rule(core_src.read_text(encoding="utf-8", errors="replace")),
                f"{core_src} no longer says {CORE_SIZE_RULE!r}")
        verdict("the reader of the core's size rule notices a source that words another rule, or none, and a constant that drifted from the words",
                states_size_rule("must be " + CORE_SIZE_RULE)
                and not states_size_rule("must be nonzero multiples of 32")
                and not states_size_rule("")
                and not states_size_rule("must be " + CORE_SIZE_RULE, multiple=128),
                "")
        verdict("core_size rounds each side up to the core's multiple and leaves a size that already fits alone",
                core_size({"width": 832, "height": 480}) == (832, 512) and core_size({"width": 640, "height": 384}) == (640, 384) and core_size({"width": 833, "height": 1}) == (896, 64),
                f"{core_size({'width': 832, 'height': 480})} {core_size({'width': 640, 'height': 384})} {core_size({'width': 833, 'height': 1})}")
        if part == "judge":
            print(f"self-test (judge part): {'all caught' if not failures else str(failures) + ' did not behave'}")
            return 1 if failures else 0
        # the session script: it is the one that makes these receipts, so it is held to what the judge reads
        script = HERE / "cell_session.ps1"
        text = script.read_text(encoding="utf-8") if script.is_file() else ""
        shell = _sh()
        verdict("cell_session.ps1 is next to this check", bool(text))
        if text and shell:
            proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-DryRun", "-Tag", "selftest_dryrun_cell"],
                                  capture_output=True, text=True, timeout=180, cwd=str(ROOT))
            out = proc.stdout
            runner = [ln for ln in out.splitlines() if ln.startswith("leg ")]
            verdict("-DryRun exits 0 and plans the four legs", proc.returncode == 0 and len(runner) == 4, f"exit {proc.returncode}: {out[-300:]!r} {proc.stderr[-200:]!r}")
            cell = CELLS["ltx25_uncensored"]
            fz = baseline["frozen"]
            if len(runner) == 4:
                comp = [ln for ln in runner if "--cancel-at" not in ln]
                canc = [ln for ln in runner if "--cancel-at" in ln]
                want = [f"--model {cell['model']}", f"--resolution {core_size(fz)[0]}x{core_size(fz)[1]}", f"--frames {fz['frames']}", f"--steps {fz['steps']}", f"--seed {fz['seed']}"]
                verdict("every planned runner line carries the baseline's model, geometry, frames, steps and seed",
                        all(all(w in ln for w in want) for ln in runner) and fz["prompt"] in out, out[-300:])
                verdict("the completions expect the hybrid engine and an audio track, the cancel legs neither, and no leg sends a negative prompt the baseline does not freeze",
                        len(comp) == 2 and all("--expect-engine hybrid" in ln and "--expect-audio" in ln for ln in comp)
                        and len(canc) == 2 and all("--expect-engine" not in c and "--expect-audio" not in c for c in canc)
                        and (bool(fz.get("negative_prompt")) or all("--negative" not in ln for ln in runner)),
                        "\n".join(runner)[:500])
                bound = f"--test-cancel-ms {int(baseline['tolerances']['cancel']['cancel_latency_ms_max'])}"
                verdict("c2 cancels at denoise:3 and c4 inside the video VAE decode (the first progress event of the phase), and each holds the bound to the baseline's ms",
                        len(canc) == 2 and "--cancel-at denoise:3 " in canc[0] + " " and f"--cancel-at {VAE_CANCEL_AT} " in canc[1] + " " and all(bound in c for c in canc)
                        and "_c2 " in canc[0] + " " and "_c4 " in canc[1] + " ", "\n".join(canc))
                verdict("the legs run in the plan's order: c1 completion, c2 cancel, c3 completion, c4 cancel",
                        [("cancel" if "--cancel-at" in ln else "completion") for ln in runner] == ["completion", "cancel", "completion", "cancel"]
                        and [re.search(r"--tag (\S+)", ln).group(1).rsplit("_", 1)[-1] for ln in runner] == ["c1", "c2", "c3", "c4"], "\n".join(runner)[:500])
            def dry_legs(*extra):
                p = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-DryRun", "-Tag", "selftest_dryrun_cell", *extra],
                                   capture_output=True, text=True, timeout=180, cwd=str(ROOT))
                lines = [ln for ln in p.stdout.splitlines() if ln.startswith("leg ")]
                return p, lines, [re.search(r"--tag (\S+)", ln).group(1).rsplit("_", 1)[-1] for ln in lines if re.search(r"--tag (\S+)", ln)]

            skipped, skipped_lines, skipped_ids = dry_legs("-NoVaeCancel")
            verdict("-NoVaeCancel leaves c4 out of the plan and nothing else (a debugging run: the judge then fails the session for the missing leg)",
                    skipped.returncode == 0 and skipped_ids == ["c1", "c2", "c3"], f"exit {skipped.returncode}: {skipped_ids} {skipped.stderr[-200:]!r}")
            only_vae, only_vae_lines, only_vae_ids = dry_legs("-NoCancel", "-NoRepeat")
            verdict("-NoCancel and -NoRepeat leave c2 and c3 out and keep c4's own trigger",
                    only_vae.returncode == 0 and only_vae_ids == ["c1", "c4"] and f"--cancel-at {VAE_CANCEL_AT} " in only_vae_lines[-1] + " " if only_vae_lines else False,
                    f"exit {only_vae.returncode}: {only_vae_ids} {only_vae_lines[-1:]!r}")
            moved, moved_lines, moved_ids = dry_legs("-VaeCancelAt", "vae_decode:2", "-CancelAt", "denoise:5")
            verdict("-VaeCancelAt moves c4's trigger and -CancelAt moves c2's, each its own leg's and no other",
                    moved.returncode == 0 and moved_ids == ["c1", "c2", "c3", "c4"] and "--cancel-at denoise:5 " in moved_lines[1] + " " and "--cancel-at vae_decode:2 " in moved_lines[3] + " "
                    and "--cancel-at" not in moved_lines[0] and "--cancel-at" not in moved_lines[2], f"exit {moved.returncode}: {moved_ids} {[ln[-120:] for ln in moved_lines]}")
            gauge_on, _gauge_on_lines, gauge_on_ids = dry_legs()
            gauge_off, _gauge_off_lines, gauge_off_ids = dry_legs("-NoPollGauge")
            verdict("-DryRun says the poll gauge is on by default and that -NoPollGauge turns it off, and neither changes a leg",
                    gauge_on.returncode == 0 and "poll gauge: on, the core writes one file per job into the session's own poll_gauge folder (ZETHUS_POLL_GAUGE)" in gauge_on.stdout
                    and gauge_off.returncode == 0 and "poll gauge: off (-NoPollGauge)" in gauge_off.stdout and "poll gauge: on" not in gauge_off.stdout
                    and gauge_on_ids == gauge_off_ids == ["c1", "c2", "c3", "c4"], f"{gauge_on.stdout[-200:]!r} | {gauge_off.stdout[-120:]!r}")
            arm_zero, _arm_zero_lines, arm_zero_ids = dry_legs("-Q6kArenaMb", "0")
            arm_set, _arm_set_lines, _arm_set_ids = dry_legs("-Q6kArenaMb", "512", "-NoArenaStats")
            arm_bad, _arm_bad_lines, _arm_bad_ids = dry_legs("-Q6kArenaMb", "1g")
            verdict("-DryRun names the Q6_K arena arm and the core's arena readings (the core's default with the readings on; -Q6kArenaMb 0 the baseline arm; a number, its size; -NoArenaStats "
                    "off), no arm changes a leg, and a value that is not a whole number of MiB is refused with exit 2 before anything is planned",
                    "q6k arena arm: the core's default (planned arenas of 1 GiB); the core's arena readings in core_stderr.log: on (ZETHUS_Q6K_ARENA_STATS=1)" in gauge_on.stdout
                    and arm_zero.returncode == 0 and "q6k arena arm: 0 MiB, the baseline arm (64 MiB slabs, first fit, no plan); the core's arena readings in core_stderr.log: on" in arm_zero.stdout
                    and arm_set.returncode == 0 and "q6k arena arm: 512 MiB per arena; the core's arena readings in core_stderr.log: off (-NoArenaStats)" in arm_set.stdout
                    and arm_zero_ids == gauge_on_ids == ["c1", "c2", "c3", "c4"]
                    and arm_bad.returncode == 2 and "takes a whole number of MiB" in arm_bad.stdout,
                    f"{gauge_on.stdout[-200:]!r} | {arm_zero.stdout[-200:]!r} | {arm_set.stdout[-200:]!r} | exit {arm_bad.returncode}: {arm_bad.stdout[-200:]!r}")
            wrote = (ROOT / "Temp" / "gateway_session" / "selftest_dryrun_cell").exists()
            verdict("-DryRun writes no file (no session folder appears)", not wrote)
            errors = ps_parse_errors(script)
            verdict("cell_session.ps1 parses under PowerShell's own parser", errors == [], f"{(errors or [])[:3]}")
            slip = root / "slip.ps1"
            slip.write_text("param([string]$Tag)\nif ($Tag -eq 'x' {\n  Write-Host 'unclosed'\n}\n", encoding="utf-8")
            verdict("a script with a syntax slip is caught by the parse check", bool(ps_parse_errors(slip)))
        code = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("#"))     # a comment is not a behaviour
        # text invariants: a switch the body reads but the param block never declares lands in $args and is ignored without a word (Z-218, Z-237)
        block = re.search(r"(?s)\nparam\((.*?)\n\)\r?\n", text)
        declared = set(re.findall(r"\[switch\]\s*\$(\w+)", block.group(1))) if block else set()
        body = code[code.find("\n)", code.find("param(")) + 2:] if block else ""
        used = set(re.findall(r"\$((?:Skip|Allow|Ignore|Dry|Preflight|Force|No|In)[A-Z]\w*)", body))
        verdict("every switch the script's body reads is declared in its param block, and every declared switch is read",
                bool(block) and bool(declared) and used == declared and all(re.search(rf"\${n}\b", body) for n in declared), f"declared {sorted(declared)}, read {sorted(used)}")
        gate_at, lease_at = code.find("Test-NoZethusPython)"), code.find("acquire --agent")
        verdict("the session starts and stops its gateway through the guard, and refuses a live Zethus python before the lease",
                'gateway_guard.ps1' in code and re.search(r"(?m)^\s*Start-OwnGateway\s", code) is not None and "(Stop-OwnGateway)" in code and 0 <= gate_at < lease_at,
                f"gate at {gate_at}, lease at {lease_at}")
        dirty_gate = re.search(r"(?s)if \(\$dirtyBackend[^\n]*\) \{\r?\n.*?\r?\n\}\r?\n", text)
        verdict("a tree with modified files under backend/ or native/ is refused before the lease with exit 9",
                dirty_gate is not None and "Refuse 9" in dirty_gate.group(0) and 0 <= code.find(dirty_gate.group(0).splitlines()[0]) < lease_at,
                f"gate {'found' if dirty_gate else 'missing'}, lease at {lease_at}")
        verdict("the session never starts the gateway by any road but the guard's (start_backend.ps1 is only looked for, never run; no uvicorn in its code)",
                not [ln for ln in code.splitlines() if "start_backend" in ln and "Test-Path" not in ln] and "uvicorn" not in code, "")
        verdict("the session copies the table from the tree that runs the gateway (provisional_routes.py --table) and writes the copy under its own folder",
                re.search(r"provisional_routes\.py[^\n]*--table[^\n]*--out", code) is not None and "native_routes.provisional.json" in code)
        verdict("the session sweeps the ZETHUS_* variables at its start (Clear-ZethusEnv is defined and called) and names the diagnostic overrides in the sweep",
                code.count("Clear-ZethusEnv") >= 2 and all(n in code for n in ("ZETHUS_FORCE_ROUTE", "ZETHUS_TEXT_CACHE", "ZETHUS_NATIVE_RESIDENT_BUDGET_MB")))
        verdict("the session reads the host memory before each job's runner and records it in the leg as host_memory_before",
                "$memBefore = Get-HostMemory" in code and "host_memory_before = $memBefore" in code and 0 <= code.find("$memBefore = Get-HostMemory") < code.find("$legExit = Invoke-Runner"))
        verdict("each live leg hands the runner the trigger of its own plan entry, and the runner's command line is made from that argument, as the dry run's is (c2's and c4's are not the same)",
                "$legExit = Invoke-Runner $job.kind $jobTag $runLog $job.cancel_at" in code
                and "function Invoke-Runner([string]$kind, [string]$jobTag, [string]$runLog, [string]$trigger)" in code
                and "$runnerArgs = Get-RunnerArgs $kind $jobTag $trigger" in code
                and "function Get-RunnerArgs([string]$kind, [string]$jobTag, [string]$trigger)" in code and "'--cancel-at', $trigger," in code
                and 'Get-RunnerArgs $job.kind "${Tag}_$($job.id)" $job.cancel_at' in code
                and "cancel_at = $VaeCancelAt }" in code and "cancel_at = $CancelAt }" in code,
                "")
        before_at, after_at = code.find('Get-GpuLedger "before_$($job.id)"'), code.find('Get-GpuLedger "after_$($job.id)"')
        verdict("the session takes the card's per-process ledger before each job's runner and straight after it (before the gateway's record of the job is read), and keeps every one in the record",
                "function Get-GpuLedger" in code and "gpu_ledger.py" in code and 0 <= before_at < code.find("$legExit = Invoke-Runner") < after_at < code.find("$jobRecord = Get-JobRecord $receipt")
                and "ledgers = @($ledgers)" in code, f"before at {before_at}, after at {after_at}")
        start_at = code.find('$core = [System.Diagnostics.Process]::Start($coreStart)')
        verdict("the core, and only the core, is started with ZETHUS_POLL_GAUGE: it names the poll_gauge folder under the session's own log, is set after the lease and before the core starts, "
                "and is taken out of this process right after (the gateway and the worker start later and never hold it), and -NoPollGauge is the only way it is left unset",
                f"$gaugeDir = Join-Path $log '{GAUGE_DIR}'" in code and "if (-not $NoPollGauge) {" in code
                and 0 <= lease_at < code.find("$env:ZETHUS_POLL_GAUGE = $gaugeDir") < start_at < code.find("Remove-Item Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue") < code.find("if (-not (Start-Gateway))")
                and "if ($gaugeDir) { $env:ZETHUS_POLL_GAUGE = $gaugeDir }" in code and "Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue" in code[code.rfind("finally {"):],
                f"lease at {lease_at}, start at {start_at}")
        arm_at = code.find("if ($Q6kArenaMb -ne '') { $env:ZETHUS_Q6K_ARENA_MB = $Q6kArenaMb }")
        arm_stats_at = code.find("if (-not $NoArenaStats) { $env:ZETHUS_Q6K_ARENA_STATS = '1' }")
        verdict("the core, and only the core, is started with the Q6_K arm the session was told: ZETHUS_Q6K_ARENA_MB is set only when -Q6kArenaMb was given and ZETHUS_Q6K_ARENA_STATS unless "
                "-NoArenaStats, both after the lease and before the core starts and taken out of this process right after (the gateway and the worker start later and never hold them), "
                "and session_info.json says which arm the session was told",
                0 <= lease_at < arm_at < start_at and 0 <= lease_at < arm_stats_at < start_at
                and start_at < code.find("Remove-Item Env:ZETHUS_Q6K_ARENA_MB, Env:ZETHUS_Q6K_ARENA_STATS -ErrorAction SilentlyContinue") < code.find("if (-not (Start-Gateway))")
                and "q6k_arena_mb = $(if ($Q6kArenaMb -ne '') { $Q6kArenaMb } else { 'default' }); q6k_arena_stats = (-not $NoArenaStats)" in code,
                f"lease at {lease_at}, arm at {arm_at}, stats at {arm_stats_at}, start at {start_at}")
        verdict("each leg's gauge file is whatever the folder holds that it did not hold before the leg, looked for after the runner (and, for a slow disk, a few times), named in the leg's "
                "record as poll_gauge, and the record says whether the gauge was on",
                0 <= code.find("$legExit = Invoke-Runner") < code.find("$gaugeFiles = @()") < code.find("[void]$legs.Add(")
                and "$gaugeFiles = @($gaugeNow | Where-Object { $gaugeSeen -notcontains $_ })" in code and "$gaugeSeen = @($gaugeSeen) + $gaugeFiles" in code
                and "poll_gauge = @($gaugeFiles) })" in code and "poll_gauge_on = [bool]$gaugeDir" in code and "-Filter 'poll_gauge_*.json'" in code
                and "Remove-Item -LiteralPath $stale.FullName" in code, "")
        health_before, health_after = code.find('Get-HealthView "before_$($job.id)"'), code.find('Get-HealthView "after_$($job.id)"')
        verdict("the gateway's health view is taken beside every ledger, under the same label, and kept in the record as health_views",
                "function Get-HealthView([string]$label, [int]$port = 31100)" in code and "/api/v1/system/health" in code
                and 0 <= before_at < health_before < code.find("$legExit = Invoke-Runner") < after_at < health_after < code.find("$jobRecord = Get-JobRecord $receipt")
                and "health_views = @($healthViews)" in code and "$healthViews = New-Object System.Collections.ArrayList" in code,
                f"ledger before at {before_at}, view at {health_before}; ledger after at {after_at}, view at {health_after}")
        verdict("the session digests files through .NET (Get-Sha256Hex) and never through Get-FileHash, which a Windows PowerShell started from PowerShell 7 does not have "
                "(the Z-267 window's statement died inside the try block and took legs.json and the verdict with it)",
                "function Get-Sha256Hex" in code and "Get-FileHash" not in code and code.count("Get-Sha256Hex ") >= 3,
                f"Get-FileHash appears {code.count('Get-FileHash')} time(s), Get-Sha256Hex is called {code.count('Get-Sha256Hex ')} time(s)")
        offenders = []
        for ps1 in sorted((ROOT / "native" / "tools").rglob("*.ps1")):
            for number, line in enumerate(ps1.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
                if "Get-FileHash" in line and not line.lstrip().startswith("#"):
                    offenders.append(f"{ps1.relative_to(ROOT).as_posix()}:{number}")
        verdict("no script under native/tools calls Get-FileHash (the session's two siblings, h3_official.ps1 and run_gpu_gemm_check.ps1, had it too: a Windows PowerShell started "
                "from PowerShell 7 does not have the cmdlet, and the digest goes through .NET)", not offenders, ", ".join(offenders[:6]))
        verdict(f"the record names its own version ({RECORD_VERSION}, the judge's), the failed reads and the PowerShell host",
                f"record_version = {RECORD_VERSION};" in code and "record_errors = @($recordErrors)" in code and "ps_host = $psHost" in code, "")
        verdict("the session reads the gateway's own record of each job after its runner and before the next leg, and keeps it in the leg as job_record "
                "(the worker's cancel latency is nowhere else, and it is the layer between the runner's figure and the core's)",
                "function Get-JobRecord" in code and 0 <= code.find("$legExit = Invoke-Runner") < code.find("$jobRecord = Get-JobRecord $receipt") < code.find("Start-Sleep -Seconds $GapSec")
                and "job_record = $jobRecord" in code and "/api/v1/jobs/$jobId" in code, "the leg loop does not read the job record")
        continue_rule = re.search(r"(?s)if \(\$legExit -ne 0 -or -not \$receipt\) \{\r?\n\s*\$failed = \$true\r?\n.*?"
                                  r"if \(\$job\.kind -eq 'cancel' -and \$receipt -and -not \$core\.HasExited\) \{ \"[^\"]*going on to the repeat[^\"]*\" \}\r?\n\s*"
                                  r"else \{ \"the runner did not end well[^\"]*\"; break \}\r?\n\s*\}", code)
        verdict("a cancel leg that wrote its receipt with the core alive does not end the session (the repeat still has a cache hit and a determinism to show); every other failed leg still does, and the session is failed either way",
                continue_rule is not None, "the leg loop's stop rule is not the one written")
        verdict("the session releases the lease in its finally block",
                re.search(r"(?s)\nfinally \{.*python \$lease release --agent cursor", code) is not None)
        moved_at = code.find("Move-Item -LiteralPath $cacheDir")
        verdict("the session sets the cell's text-cache directory aside (moved, never deleted) after the lease and before the first leg, so an entry an earlier run wrote cannot make c1 a hit",
                moved_at >= 0 and lease_at < moved_at < code.find("$legExit = Invoke-Runner")
                and "Remove-Item -LiteralPath $cacheDir" not in code and "Remove-Item $cacheDir" not in code and "Test-Path -LiteralPath $cacheDir" in code,
                f"move at {moved_at}, lease at {lease_at}")
        record = re.search(r'(?s)Write-Utf8 "\$log\\legs\.json".*?legs = @\(\$legs\)', code)
        record_text = record.group(0) if record else ""
        verdict("the session writes what the judge reads about itself into legs.json (core pid and liveness, how the core ended, freshness, routes digests, dirty files, shim lines, changes during)",
                all(k in record_text for k in ("core_pid", "core_alive_at_end", "core_exit_code", "core_exit_meaning", "core_freshness_exit", "allow_stale_core", "repo_sha256_before", "repo_sha256_after", "provisional_sha256",
                                               "dirty_files", "shim_lines", "code_changed_during", "cancel_at", "head", "geometry", "legs")))
        verdict("the core starts console-less in the soak's shape (msg-122: CreateNoWindow, both streams into the session's files, the started PID the one the teardown stops), "
                "and how it ended is printed with its meaning rather than discovered later",
                "New-Object System.Diagnostics.ProcessStartInfo" in code and "CreateNoWindow = $true" in code
                and "CopyToAsync" in code and "core exit: $($core.ExitCode) - $(Get-CoreExitText $core.ExitCode)" in code
                and "stopped from outside" in code, "the launch shape or the exit-code printing moved")
        verdict("the gateway reads the provisional table: ZETHUS_NATIVE_ROUTES is set before the route check and before the gateway starts, and a failed route check ends the session",
                0 <= code.find("$env:ZETHUS_NATIVE_ROUTES = $provFile") < code.find("route_check.py") < code.find("if (-not (Start-Gateway))")
                and re.search(r"if \(\$routeExit -ne 0\) \{[^}]*exit 1", code) is not None)
        verdict("the judge is run on the session's own record (cell_check.py --legs legs.json), and a red judge fails the session",
                re.search(r'cell_check\.py" --legs "\$log\\legs\.json"', code) is not None and "if ($checkExit -ne 0) { $failed = $true }" in code)

        # the functions the script defines are run as written, in a PowerShell of their own
        def run_ps(source: str, name: str) -> subprocess.CompletedProcess:
            probe = root / name
            probe.write_text(source, encoding="utf-8")
            return subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(probe)], capture_output=True, text=True, timeout=120)

        def last_json(proc: subprocess.CompletedProcess, back: int = 1):
            lines = proc.stdout.strip().splitlines()
            try:
                return json.loads(lines[-back])
            except (IndexError, ValueError):
                return {}

        if shell:
            sweep = re.search(r"(?s)function Clear-ZethusEnv \{.*?\r?\n\}\r?\n", text)
            if sweep is None:
                verdict("Clear-ZethusEnv is defined in the script", False)
            else:
                stale = ("ZETHUS_CORE_PIPE_BASE", "ZETHUS_FORCE_ROUTE", "ZETHUS_GOLDEN_DIR")
                proc = run_ps(sweep.group(0) + "".join(f"$env:{n} = 'x'\n" for n in stale) + "$env:ZETHUS_PYTHON = 'py.exe'\n$r = Clear-ZethusEnv\n"
                              "$left = @(Get-ChildItem Env: | Where-Object { $_.Name -like 'ZETHUS_*' } | ForEach-Object { $_.Name })\n"
                              "ConvertTo-Json -Compress ([ordered]@{ present = @($r.present); cleared = @($r.cleared); left = $left })\n", "probe_env.ps1")
                got = last_json(proc)
                verdict("Clear-ZethusEnv clears every ZETHUS_* name but the interpreter's, says which it cleared and which were present",
                        got.get("left") == ["ZETHUS_PYTHON"] and set(stale) <= set(got.get("cleared") or []) and "ZETHUS_PYTHON" not in (got.get("cleared") or [])
                        and set(stale) | {"ZETHUS_PYTHON"} <= set(got.get("present") or []), f"{got!r} {proc.stderr[-200:]!r}")
            refuse = re.search(r"(?s)function Refuse\(\[int\]\$code, \[string\]\$why\) \{.*?\r?\n\}\r?\n", text)
            if refuse is None:
                verdict("Refuse is defined in the script", False)
            elif dirty_gate is None:
                verdict("the dirty-tree gate is in the script", False)
            else:
                # the gate as written, on a modified tree, a clean one and a modified one the caller chose to look at
                def gate_run(listing: str, allow: bool):
                    source = ("$refusals = New-Object System.Collections.ArrayList\n$PreflightOnly = $true\n" + refuse.group(0)
                              + f"$dirtyBackend = @({listing})\n$AllowDirty = {'$true' if allow else '$false'}\n" + dirty_gate.group(0)
                              + "ConvertTo-Json -Compress -Depth 3 -InputObject @($refusals | ForEach-Object { [ordered]@{ code = $_.code } })\n")
                    done = run_ps(source, "probe_dirty.ps1")
                    return last_json(done), done
                listing = "' M backend/app/engine/engine_bridge.py','?? native/core/src/x.cpp'"
                refused, shown = gate_run(listing, False)
                verdict("the dirty-tree gate refuses a modified tree with exit 9 and names the files it refused over",
                        refused == [{"code": 9}] and "M backend/app/engine/engine_bridge.py" in shown.stdout and "?? native/core/src/x.cpp" in shown.stdout,
                        f"{refused!r} {shown.stdout[-300:]!r} {shown.stderr[-200:]!r}")
                clean, _ = gate_run("", False)
                verdict("the dirty-tree gate lets a clean tree through", clean == [], f"{clean!r}")
                looked, _ = gate_run(listing, True)
                verdict("-AllowDirty is the only way past a modified tree", looked == [], f"{looked!r}")
                setup = "$refusals = New-Object System.Collections.ArrayList\n"
                calls = "Refuse 7 'first'\nRefuse 4 'second'\n"
                kept = run_ps("$PreflightOnly = $true\n" + setup + refuse.group(0) + calls + "\"reached $($refusals.Count)\"\n", "probe_refuse_on.ps1")
                ended = run_ps("$PreflightOnly = $false\n" + setup + refuse.group(0) + calls + "'reached'\n", "probe_refuse_off.ps1")
                verdict("Refuse collects every refusal under -PreflightOnly, and otherwise ends the session at the first with the gate's own exit code",
                        kept.returncode == 0 and "reached 2" in kept.stdout and "first" in kept.stdout and "second" in kept.stdout
                        and ended.returncode == 7 and "first" in ended.stdout and "reached" not in ended.stdout and "second" not in ended.stdout,
                        f"preflight exit {kept.returncode} {kept.stdout[-120:]!r} | live exit {ended.returncode} {ended.stdout[-120:]!r}")
            statement = re.search(r'(?s)Write-Utf8 "\$log\\legs\.json".*?ConvertTo-Json -Depth 6\)', text)
            writer = re.search(r"function Write-Utf8\([^\n]*\n", text)
            if statement is None or writer is None:
                verdict("the legs.json statement and Write-Utf8 are in the script", False)
            else:
                session, records = prepare("cmd_ps")
                log_dir = sess_dir / "ps_log"
                log_dir.mkdir()
                shutil.copyfile(prov_path, log_dir / "native_routes.provisional.json")
                adds = "".join(f"[void]$legs.Add([ordered]@{{ id = '{r['id']}'; kind = '{r['kind']}'; tag = '{r['tag']}'; receipt = '{r['receipt']}'; runlog = 'x.log'; exit = {r['exit']}; "
                               f"host_memory_before = [ordered]@{{ available_gb = 37.1; free_gb = 3.3; standby_gb = 33.8; modified_gb = 0.1 }}; poll_gauge = @('{r['poll_gauge'][0]}') }})\n" for r in records)
                health_adds = "".join(f"[void]$healthViews.Add([ordered]@{{ label = '{h['label']}'; read_ok = $true; vram_dedicated_used_mb = {h['vram_dedicated_used_mb']}; "
                                      f"vram_dedicated_runtime_mb = {h['vram_dedicated_runtime_mb']}; vram_dedicated_os_mb = {h['vram_dedicated_os_mb']}; "
                                      f"vram_dedicated_os_source = '{h['vram_dedicated_os_source']}'; vram_dedicated_os_age_s = {h['vram_dedicated_os_age_s']} }})\n" for h in clean_session["health_views"])
                ledger_adds = ""                    # the ledgers as Get-GpuLedger gives them back: the file gpu_ledger.py wrote, read with Get-Content | ConvertFrom-Json
                for entry in clean_session["ledgers"]:
                    ledger_file = log_dir / f"ledger_{entry['label']}.json"
                    ledger_file.write_text(json.dumps(entry, indent=2), encoding="utf-8")
                    ledger_adds += f"[void]$ledgers.Add((Get-Content -LiteralPath '{ledger_file}' -Raw | ConvertFrom-Json))\n"
                ps = (f"$log = '{log_dir}'\n$Cell = 'ltx25_uncensored'; $def = @{{ ticket = 'Z-251' }}; $Tag = 'cmd_ps'; $root = '{root}'; $head = '{session['head']}'\n"
                      f"$dirtyBackend = @(); $core = [pscustomobject]@{{ Id = {session['core_pid']} }}; $coreStarted = '2026-10-31T17:00:00.0000000+00:00'; $coreAlive = $true\n"
                      "$coreExitCode = -1; $coreExitMeaning = 'stopped from outside: Stop-Process -Force or a .NET Kill() leave -1'\n"
                      "$freshExit = 0; $AllowStaleCore = $false; $changedDuring = @(); $shimLines = 0; $CancelAt = 'denoise:3'; $VaeCancelAt = 'vae_decode:1'; $py = 'py.exe'; $CkptsDir = 'c'; $bin = 'b'\n"
                      f"$geometry = [ordered]@{{ baseline = '{session['geometry']['baseline']}'; requested = '{session['geometry']['requested']}'; multiple = {CORE_SIZE_MULTIPLE} }}\n"
                      f"$zethusCleared = @('ZETHUS_X'); $routeMode = 'provisional'; $provSha = '{prov_sha}'; $repoShaBefore = '{'r' * 64}'; $repoShaAfter = '{'r' * 64}'\n"
                      "$psHost = [ordered]@{ edition = 'Desktop'; version = '5.1'; utility_module = '7.0.0.0 x' }\n$recordErrors = New-Object System.Collections.ArrayList\n"
                      "$legs = New-Object System.Collections.ArrayList\n$ledgers = New-Object System.Collections.ArrayList\n$healthViews = New-Object System.Collections.ArrayList\n"
                      "$gaugeDir = 'S:\\gauge'\n" + adds + ledger_adds + health_adds + writer.group(0) + statement.group(0) + "\n")
                made_json = run_ps(ps, "probe_legs.ps1")
                legs_path = log_dir / "legs.json"
                written = json.loads(legs_path.read_text(encoding="utf-8")) if legs_path.is_file() else {}
                verdict("the legs.json statement, run as written, makes a record of the shapes the judge reads (empty lists are lists, booleans are booleans, four legs, eight ledgers as the session reads them back from their files, both cancel triggers)",
                        made_json.returncode == 0 and written.get("dirty_files") == [] and written.get("code_changed_during") == [] and written.get("core_alive_at_end") is True
                        and written.get("core_exit_code") == -1 and (written.get("core_exit_meaning") or "").startswith("stopped from outside")
                        and written.get("allow_stale_core") is False and written.get("shim_lines") == 0 and written.get("core_pid") == session["core_pid"]
                        and written.get("cancel_at") == "denoise:3" and written.get("vae_cancel_at") == VAE_CANCEL_AT
                        and written.get("zethus_env_cleared") == ["ZETHUS_X"] and len(written.get("legs", [])) == 4 and written.get("head") == session["head"]
                        and written.get("record_version") == RECORD_VERSION and written.get("record_errors") == [] and (written.get("ps_host") or {}).get("edition") == "Desktop"
                        and [e.get("label") for e in written.get("ledgers", [])] == [e["label"] for e in clean_session["ledgers"]]
                        and written["ledgers"][4]["roles"]["worker"]["dedicated_mb"] == clean_session["ledgers"][4]["roles"]["worker"]["dedicated_mb"]
                        and isinstance(written["ledgers"][0]["holders"], list) and written["ledgers"][0]["core_pid"] == session["core_pid"],
                        f"exit {made_json.returncode} {made_json.stderr[-300:]!r} {json.dumps(written)[:300]}")
                verdict("the same statement carries the health views, whether the gauge was on, and each leg's gauge files, as lists and a boolean the judge reads",
                        len(written.get("health_views") or []) == 8 and [h.get("label") for h in written.get("health_views") or []] == [entry["label"] for entry in clean_session["ledgers"]]
                        and (written.get("health_views") or [{}])[0].get("vram_dedicated_runtime_mb") == 196.0 and (written.get("health_views") or [{}])[0].get("read_ok") is True
                        and (written.get("health_views") or [{}])[-1].get("vram_dedicated_os_source") == "last_sample" and written.get("poll_gauge_on") is True
                        and [leg.get("poll_gauge") for leg in written.get("legs", [])] == [[f"poll_gauge_{n:04d}.json"] for n in (1, 2, 3, 4)], json.dumps(written)[:300])
                (log_dir / "core_stderr.log").write_text(clean_core_text, encoding="utf-8")
                proc, files = judge_command("cmd_ps", legs_path)
                verdict("the judge passes the record the script's own statement wrote (PowerShell's JSON, read by the command)",
                        proc.returncode == 0 and "[VERDICT: PASS]" in proc.stdout and len(files) == 1, f"exit {proc.returncode}: {proc.stdout[-400:]!r} {proc.stderr[-200:]!r}")
                # the record's guarded reads, as written, on a machine where every one of them fails: legs.json is still written, the failures are named in it, and the judge still runs
                hasher = re.search(r"(?s)function Get-Sha256Hex.*?\r?\n\}\r?\n", text)
                guard = re.search(r"(?s)(    \$recordErrors = New-Object System\.Collections\.ArrayList\r?\n.*?)\r?\n    if \(\$legs\.Count -gt 0\) \{", text)
                if hasher is None or guard is None:
                    verdict("the record's guarded reads and Get-Sha256Hex are in the script", False, f"hasher {'found' if hasher else 'missing'}, guarded block {'found' if guard else 'missing'}")
                else:
                    head_ps = (f"$log = '{{log}}'\n$Cell = 'ltx25_uncensored'; $def = @{{ ticket = 'Z-251' }}; $Tag = 'rec'; $root = '{root}'; $head = '{session['head']}'\n"
                               "$failed = $false; $dirtyBackend = @(); $core = [pscustomobject]@{ Id = 7; HasExited = $false }; $coreStarted = ''; $freshExit = 0; $AllowStaleCore = $false\n"
                               "$CancelAt = 'denoise:3'; $VaeCancelAt = 'vae_decode:1'; $py = 'py.exe'; $CkptsDir = 'c'; $bin = 'b'; $geometry = [ordered]@{ baseline = 'a'; requested = 'b'; multiple = 64 }\n"
                               "$zethusCleared = @(); $routeMode = 'provisional'; $provSha = 'p'; $repoShaBefore = 'r'; $repoRoutes = 'no_such_routes.json'\n"
                               "$psHost = [ordered]@{ edition = 'Desktop' }\n$legs = New-Object System.Collections.ArrayList\n$ledgers = New-Object System.Collections.ArrayList\n"
                               "$healthViews = New-Object System.Collections.ArrayList\n$gaugeDir = ''\n")
                    fail_dir = sess_dir / "ps_fail_log"
                    fail_dir.mkdir()
                    shutil.copyfile(prov_path, fail_dir / "native_routes.provisional.json")
                    (fail_dir / "core_stderr.log").write_text(clean_core_text, encoding="utf-8")
                    broken = run_ps(head_ps.replace("{log}", str(fail_dir)) + adds + writer.group(0) + hasher.group(0) + guard.group(1) + "\n\"done failed=$failed\"\n", "probe_record_fail.ps1")
                    broken_record = json.loads((fail_dir / "legs.json").read_text(encoding="utf-8")) if (fail_dir / "legs.json").is_file() else {}
                    said = " | ".join(broken_record.get("record_errors") or [])
                    verdict("the record's guarded reads, run where the gateway log, the route table and git all fail, still write legs.json, name each failed read in record_errors "
                            "(the shim count is -1, never a clean 0; the digest is null), mark the session failed and end without an error",
                            broken.returncode == 0 and "done failed=True" in broken.stdout and len(broken_record.get("record_errors") or []) == 3
                            and "no gateway log" in said and "route table could not be read" in said and "git diff exited" in said
                            and broken_record.get("shim_lines") == -1 and broken_record["routes"].get("repo_sha256_after") is None and broken_record.get("core_alive_at_end") is True
                            and len(broken_record.get("legs") or []) == 4 and broken_record.get("poll_gauge_on") is False and broken_record.get("health_views") == [],
                            f"exit {broken.returncode}: {broken.stdout[-200:]!r} {broken.stderr[-300:]!r} {said!r}")
                    judged, judged_files = judge_command("cmd_ps_fail", fail_dir / "legs.json")
                    verdict("the judge runs on that record, fails it, and names the failed reads",
                            judged.returncode == 1 and "[VERDICT: FAIL]" in judged.stdout and "[FAIL] the session's record was written without a failed read" in judged.stdout
                            and len(judged_files) == 1, f"exit {judged.returncode}: {judged.stdout[-300:]!r} {judged.stderr[-200:]!r}")
                    # a record that will not serialize whole: a short one is written in its place, with the reason in it
                    fallback_dir = sess_dir / "ps_fallback_log"
                    fallback_dir.mkdir()
                    shutil.copyfile(prov_path, fallback_dir / "native_routes.provisional.json")
                    (fallback_dir / "core_stderr.log").write_text(clean_core_text, encoding="utf-8")
                    stub = ("$script:writes = 0\nfunction Write-Utf8([string]$path, [string]$text) { $script:writes++; if ($script:writes -eq 1) { throw 'disk full' }; "
                            "[IO.File]::WriteAllText($path, $text) }\n")
                    short = run_ps(head_ps.replace("{log}", str(fallback_dir)) + adds + stub + hasher.group(0) + guard.group(1) + "\n\"done failed=$failed\"\n", "probe_record_short.ps1")
                    short_record = json.loads((fallback_dir / "legs.json").read_text(encoding="utf-8")) if (fallback_dir / "legs.json").is_file() else {}
                    verdict("a record that cannot be written whole is written short, with the reason in record_errors and the legs in it, and the session is marked failed",
                            short.returncode == 0 and "done failed=True" in short.stdout and any("could not be written whole: disk full" in e for e in short_record.get("record_errors") or [])
                            and len(short_record.get("legs") or []) == 4 and short_record.get("record_version") == RECORD_VERSION and short_record.get("cell") == "ltx25_uncensored",
                            f"exit {short.returncode}: {short.stdout[-200:]!r} {short.stderr[-300:]!r} {short_record!r}"[:600])
                    judged, judged_files = judge_command("cmd_ps_short", fallback_dir / "legs.json")
                    verdict("the judge runs on the short record too and fails it",
                            judged.returncode == 1 and "[VERDICT: FAIL]" in judged.stdout and "[FAIL] the session's record was written without a failed read" in judged.stdout,
                            f"exit {judged.returncode}: {judged.stdout[-300:]!r} {judged.stderr[-200:]!r}")
            job_fn = re.search(r"(?s)function Get-JobRecord.*?\r?\n\}\r?\n", text)
            if job_fn is None:
                verdict("Get-JobRecord is defined in the script", False)
            else:
                import http.server
                import threading

                class JobHandler(http.server.BaseHTTPRequestHandler):
                    def do_GET(self):                                   # a gateway that knows one job
                        known = self.path == "/api/v1/jobs/job_c2"
                        body = json.dumps({"job_id": "job_c2", "status": "cancelled", "event": "job_cancelled", "cancel_latency_ms": 66.5, "ts": 1.5,
                                           "result": {"x": "y" * 50}} if known else {"detail": "unknown job_id"}).encode()
                        self.send_response(200 if known else 404)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                    def log_message(self, *_args):
                        pass

                gateway = http.server.ThreadingHTTPServer(("127.0.0.1", 0), JobHandler)
                threading.Thread(target=gateway.serve_forever, daemon=True).start()
                try:
                    for name, doc in (("rec_known", {"job_id": "job_c2"}), ("rec_unknown", {"job_id": "job_zzz"}), ("rec_nojob", {"verdict": "FAIL"})):
                        (root / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
                    port = gateway.server_address[1]
                    probe = run_ps(f"$root = '{root}'\n" + job_fn.group(0)
                                   + f"$a = Get-JobRecord '{root / 'rec_known.json'}' {port}\n$b = Get-JobRecord 'rec_known.json' {port}\n"
                                   + f"$c = Get-JobRecord '{root / 'rec_unknown.json'}' {port}\n$d = Get-JobRecord '{root / 'rec_nojob.json'}' {port}\n"
                                   + f"$e = Get-JobRecord '{root / 'absent.json'}' {port}\n$f = Get-JobRecord '{root / 'rec_known.json'}' 1\n"
                                   + "foreach ($r in @($a, $b, $c, $d, $e, $f)) { if ($null -eq $r) { 'null' } else { ConvertTo-Json -Compress -InputObject $r } }\n", "probe_job_record.ps1")
                    got = [ln.strip() for ln in probe.stdout.strip().splitlines()]
                    want = {"job_id": "job_c2", "status": "cancelled", "event": "job_cancelled", "cancel_latency_ms": 66.5, "ts": 1.5, "error": None}
                    verdict("Get-JobRecord, run as written against a gateway, returns the job's status, event and cancel latency by the id its receipt names (a path relative to $root too), "
                            "and nothing for an unknown job, a receipt without a job id, a missing receipt or a gateway that is not there",
                            len(got) == 6 and json.loads(got[0]) == want and json.loads(got[1]) == want and got[2:] == ["null"] * 4, f"{got!r} {probe.stderr[-200:]!r}")
                finally:
                    gateway.shutdown()
            health_fn = re.search(r"(?s)function Get-HealthView.*?\r?\n\}\r?\n", text)
            if health_fn is None:
                verdict("Get-HealthView is defined in the script", False)
            else:
                import http.server
                import threading

                class HealthHandler(http.server.BaseHTTPRequestHandler):
                    def do_GET(self):                                   # a gateway that publishes the device's health, or one that errors
                        ok = self.path == "/api/v1/system/health" and not getattr(self.server, "broken", False)
                        body = json.dumps({"status": "ok", "vram_dedicated_used_mb": 4606.0, "vram_dedicated_runtime_mb": 1996.0, "vram_dedicated_os_mb": 4606.0,
                                           "vram_dedicated_os_source": "live", "vram_dedicated_os_age_s": 0.4, "other": {"x": 1}} if ok else {"detail": "broken"}).encode()
                        self.send_response(200 if ok else 500)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                    def log_message(self, *_args):
                        pass

                healthy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HealthHandler)
                erring = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HealthHandler)
                erring.broken = True
                for server in (healthy, erring):
                    threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    probe = run_ps(health_fn.group(0) + f"$a = Get-HealthView 'before_c1' {healthy.server_address[1]}\n$b = Get-HealthView 'after_c1' {erring.server_address[1]}\n"
                                   "$c = Get-HealthView 'before_c2' 1\nforeach ($r in @($a, $b, $c)) { ConvertTo-Json -Compress -InputObject $r }\n", "probe_health.ps1")
                    got = []
                    for line in probe.stdout.strip().splitlines()[-3:]:
                        try:
                            got.append(json.loads(line))
                        except ValueError:
                            got.append(None)
                    verdict("Get-HealthView, run as written against a gateway, returns the five figures the endpoint publishes under the boundary's label, and for a gateway that answers with an error "
                            "or is not there a row that says read_ok false and keeps none",
                            got == [{"label": "before_c1", "read_ok": True, "vram_dedicated_used_mb": 4606.0, "vram_dedicated_runtime_mb": 1996.0, "vram_dedicated_os_mb": 4606.0,
                                     "vram_dedicated_os_source": "live", "vram_dedicated_os_age_s": 0.4},
                                    {"label": "after_c1", "read_ok": False}, {"label": "before_c2", "read_ok": False}], f"{got!r} {probe.stderr[-200:]!r}")
                finally:
                    healthy.shutdown()
                    erring.shutdown()
            start_block = re.search(r"(?s)    \$gaugeDir = ''\r?\n    if \(-not \$NoPollGauge\) \{.*?\r?\n    \}\r?\n    \$gaugeSeen = @\(\)\r?\n", text)
            collect_block = re.search(r"(?s)        \$gaugeFiles = @\(\)\r?\n        if \(\$gaugeDir\) \{\r?\n.*?\r?\n        \}\r?\n", text)
            if start_block is None or collect_block is None:
                verdict("the poll gauge's start-up block and its per-leg collection are in the script", False, f"start {'found' if start_block else 'missing'}, collection {'found' if collect_block else 'missing'}")
            else:
                session_log = root / "gauge_session_log"
                (session_log / GAUGE_DIR).mkdir(parents=True)
                (session_log / GAUGE_DIR / "poll_gauge_0001.json").write_text("{}", encoding="utf-8")       # an earlier run's file under this tag
                (session_log / GAUGE_DIR / "notes.txt").write_text("keep", encoding="utf-8")
                tail = "ConvertTo-Json -Compress ([ordered]@{ dir = [string]$gaugeDir; seen = @($gaugeSeen) })\n"
                listing = "@(Get-ChildItem -LiteralPath $gaugeDir -ErrorAction SilentlyContinue | ForEach-Object { $_.Name }) | ForEach-Object { 'FILE=' + $_ }\n"
                started = run_ps(f"$log = '{session_log}'\n$NoPollGauge = $false\n" + start_block.group(0) + tail + listing, "probe_gauge_start.ps1")
                started_lines = started.stdout.strip().splitlines()
                started_doc = last_json(started, 1 + len([ln for ln in started_lines if ln.startswith("FILE=")]))
                fresh_log = root / "gauge_session_fresh"
                fresh_log.mkdir()
                fresh = run_ps(f"$log = '{fresh_log}'\n$NoPollGauge = $false\n" + start_block.group(0) + tail, "probe_gauge_fresh.ps1")
                bare_log = root / "gauge_session_bare"
                bare_log.mkdir()
                skipped = run_ps(f"$log = '{bare_log}'\n$NoPollGauge = $true\n" + start_block.group(0) + tail, "probe_gauge_skip.ps1")
                verdict("the start-up block, run as written, makes the poll_gauge folder under the session's log, takes an earlier run's gauge files out of it (and nothing else), and leaves the "
                        "folder alone and the directory empty under -NoPollGauge",
                        started.returncode == 0 and started_doc.get("dir") == str(session_log / GAUGE_DIR) and started_doc.get("seen") == []
                        and [ln for ln in started_lines if ln.startswith("FILE=")] == ["FILE=notes.txt"]
                        and skipped.returncode == 0 and last_json(skipped).get("dir") == "" and not (bare_log / GAUGE_DIR).exists()
                        and fresh.returncode == 0 and (fresh_log / GAUGE_DIR).is_dir(),
                        f"{started.stdout[-300:]!r} {started.stderr[-200:]!r} | {skipped.stdout[-200:]!r}")
                collect_dir = root / "gauge_collect"
                collect_dir.mkdir()
                put = lambda n: f"Set-Content -LiteralPath '{collect_dir / f'poll_gauge_{n:04d}.json'}' -Value '{{}}'\n"  # noqa: E731
                late = (f"Start-Process -FilePath cmd.exe -ArgumentList '/c', 'ping -n 2 127.0.0.1 >nul & echo {{}}> \"{collect_dir / 'poll_gauge_0002.json'}\"' -WindowStyle Hidden\n")
                block = collect_block.group(0)
                probe = run_ps(f"$gaugeDir = '{collect_dir}'\n$gaugeSeen = @()\n" + put(1) + block + "$one = @($gaugeFiles)\n"       # leg 1: the core's first file
                               + block + "$two = @($gaugeFiles)\n"                                                                      # leg 2: the core wrote none, and the wait ends
                               + late + block + "$three = @($gaugeFiles)\n"                                                             # leg 3: its file lands a second after the run ended
                               + put(3) + put(4) + block + "$four = @($gaugeFiles)\n"                                                   # a leg after which the folder holds two new ones
                               + "$gaugeDir = ''\n" + block + "$off = @($gaugeFiles)\n"                                                 # the gauge off: nothing looked for
                               + "ConvertTo-Json -Compress ([ordered]@{ one = @($one); two = @($two); three = @($three); four = @($four); off = @($off); seen = @($gaugeSeen) })\n",
                               "probe_gauge_collect.ps1")
                got = last_json(probe)
                verdict("the per-leg collection, run as written, names the file each leg's job wrote (whatever the folder did not hold before the leg), waits for one that lands late, names none for a leg "
                        "that wrote none, names two in order when two appeared, and looks for nothing when the gauge is off",
                        probe.returncode == 0 and got == {"one": ["poll_gauge_0001.json"], "two": [], "three": ["poll_gauge_0002.json"], "four": ["poll_gauge_0003.json", "poll_gauge_0004.json"],
                                                          "off": [], "seen": ["poll_gauge_0001.json", "poll_gauge_0002.json", "poll_gauge_0003.json", "poll_gauge_0004.json"]},
                        f"{got!r} {probe.stdout[-300:]!r} {probe.stderr[-300:]!r}")
            memory = re.search(r"(?s)function Get-HostMemory \{.*?\r?\n\}\r?\n", text)
            if memory is None:
                verdict("Get-HostMemory is defined in the script", False)
            else:
                proc = run_ps(memory.group(0) + "ConvertTo-Json -Compress (Get-HostMemory)\n[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)\n", "probe_mem.ps1")
                got, os_free = last_json(proc, 2), (proc.stdout.strip().splitlines() or ["nan"])[-1]
                try:
                    os_free = float(os_free)
                except ValueError:
                    os_free = float("nan")
                verdict("Get-HostMemory returns the four readings in GB, its available figure within 1.5 GB of the operating system's own free physical memory",
                        all(is_number(got.get(k)) for k in ("available_gb", "free_gb", "standby_gb", "modified_gb")) and abs(got["available_gb"] - os_free) <= 1.5
                        and got["available_gb"] >= got["free_gb"], f"{got!r} vs OS {os_free!r}")
            hasher = re.search(r"(?s)function Get-Sha256Hex.*?\r?\n\}\r?\n", text)
            if hasher is None:
                verdict("Get-Sha256Hex is defined in the script", False)
            else:
                # run in a Windows PowerShell that has PowerShell 7's module path in front, as an agent harness starts one: Microsoft.PowerShell.Utility 7.0.0.0 loads there and
                # Get-FileHash is gone. The digest must not need it.
                sample = root / "digest_sample.bin"
                sample.write_bytes(b"zethus " * 5000)
                trapped = dict(os.environ)
                pwsh = shutil.which("pwsh")
                if pwsh:
                    ps7_modules = str(Path(pwsh).resolve().parent / "Modules")
                    if ps7_modules.lower() not in trapped.get("PSModulePath", "").lower():
                        trapped["PSModulePath"] = ps7_modules + os.pathsep + trapped.get("PSModulePath", "")
                probe_file = root / "probe_digest.ps1"
                probe_file.write_text(hasher.group(0) + "'FILEHASH=' + $(if (Get-Command Get-FileHash -ErrorAction SilentlyContinue) { 'present' } else { 'missing' })\n"
                                      f"'DIGEST=' + (Get-Sha256Hex '{sample}')\n'ABSENT=[' + (Get-Sha256Hex '{root / 'no_such_file.bin'}') + ']'\n'FOLDER=[' + (Get-Sha256Hex '{root}') + ']'\n",
                                      encoding="utf-8")
                done = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(probe_file)], capture_output=True, text=True, timeout=120, env=trapped)
                seen = dict(ln.split("=", 1) for ln in done.stdout.splitlines() if "=" in ln)
                verdict("Get-Sha256Hex, run as written under PowerShell 7's module path, returns the file's lower-case SHA-256 and nothing (no error, no text) for a file that is not there or for a folder",
                        done.returncode == 0 and seen.get("DIGEST") == hashlib.sha256(sample.read_bytes()).hexdigest() and seen.get("ABSENT") == "[]" and seen.get("FOLDER") == "[]"
                        and not done.stderr.strip(), f"exit {done.returncode}: {done.stdout[-300:]!r} {done.stderr[-300:]!r}")
                print(f"  [note] in that child Get-FileHash is {seen.get('FILEHASH', '?')}" + ("" if seen.get("FILEHASH") == "missing"
                                                                                                else " (this machine does not reproduce the module-path trap the digest was made to avoid)"))
            ledger_fn = re.search(r"(?s)function Get-GpuLedger.*?\r?\n\}\r?\n", text)
            if ledger_fn is None:
                verdict("Get-GpuLedger is defined in the script", False)
            else:
                shutil.copyfile(HERE / "gpu_ledger.py", root / "gpu_ledger.py")               # $PSScriptRoot is the probe's folder
                led_log = root / "ledger_log"
                led_log.mkdir()
                probe = run_ps(f"$log = '{led_log}'\n$lease = '{ROOT / 'tools' / 'ops' / 'gpu_lease.py'}'\n$core = [pscustomobject]@{{ Id = 4242 }}\n" + ledger_fn.group(0)
                               + "$a = Get-GpuLedger 'before_c1'\n$lease = 'no_such_lease.py'\n$b = Get-GpuLedger 'after_c1'\n"
                               + "ConvertTo-Json -Compress -Depth 6 -InputObject $a\nConvertTo-Json -Compress -Depth 6 -InputObject $b\n", "probe_ledger.ps1")
                got_a, got_b = last_json(probe, 2), last_json(probe, 1)
                verdict("Get-GpuLedger, run as written, gives back the ledger gpu_ledger.py wrote (the label, the session's core pid, the roles), prints its one line, keeps the file under the log folder, "
                        "and for a reading it could not make gives a ledger that says read_ok false instead of an error or nothing",
                        got_a.get("label") == "before_c1" and got_a.get("read_ok") is True and got_a.get("core_pid") == 4242 and set(got_a.get("roles") or {}) == set(LEDGER_ROLES)
                        and (led_log / "ledger_before_c1.json").is_file() and "ledger before_c1:" in probe.stdout
                        and got_b == {"schema": LEDGER_SCHEMA, "label": "after_c1", "read_ok": False} and not (led_log / "ledger_after_c1.json").is_file(),
                        f"{got_a!r:.200} {got_b!r:.200} {probe.stdout[-300:]!r} {probe.stderr[-300:]!r}")
    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------------- the command
def routes_only(args) -> int:
    repo, prov = load_json(args.repo_table), load_json(args.prov_table)
    ok, why = route_diff(repo, prov, args.family, args.state)
    print(f"  [{'PASS' if ok else 'FAIL'}] the provisional copy differs from the repository's table in {args.family}'s entry (qualification, reason) and nothing else  -- {why}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", type=Path, help="legs.json written by cell_session.ps1: the session's record and, for every job, its id, kind, receipt and run log")
    ap.add_argument("--root", type=Path, action="append", default=[], help="a directory the receipts' relative latent paths resolve under")
    ap.add_argument("--receipts-dir", type=Path, help="where the check's own receipt goes (default: outputs/receipts of the tree this file is in)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_<ticket>_cell_check_<verdict>.json")
    ap.add_argument("--routes-only", action="store_true", help="only compare a provisional route table with the repository's (needs --repo-table, --prov-table, --family)")
    ap.add_argument("--repo-table", type=Path)
    ap.add_argument("--prov-table", type=Path)
    ap.add_argument("--family")
    ap.add_argument("--state", default="e2e_verified", choices=LADDER)
    ap.add_argument("--self-test", action="store_true", help="synthetic receipts: the clean session passes, each fault is caught")
    ap.add_argument("--part", choices=("all", "judge", "script"), default="all",
                    help="with --self-test: only the judge's synthetic faults ('judge'), or all of them with the session script's binding too ('script' runs the judge part first)")
    args = ap.parse_args()
    if args.self_test:
        return self_test(args.part)
    if args.routes_only:
        if not (args.repo_table and args.prov_table and args.family):
            ap.error("--routes-only needs --repo-table, --prov-table and --family")
        return routes_only(args)
    if not args.legs:
        ap.error("--legs is needed (or --self-test, or --routes-only)")
    doc = load_json(args.legs)
    if not isinstance(doc, dict) or not isinstance(doc.get("legs"), list) or doc.get("cell") not in CELLS:
        print("[FAIL] legs.json is not a cell session record (an object with a known cell and a legs list)")
        return 1
    cell_key = doc["cell"]
    cell = CELLS[cell_key]
    run_root = Path(doc.get("run_root") or ROOT)
    legs = []
    for leg in doc["legs"]:
        receipt_path = Path(str(leg.get("receipt") or ""))
        if not receipt_path.is_absolute():
            receipt_path = run_root / receipt_path
        if not receipt_path.is_file():
            print(f"[FAIL] {leg.get('id')}: no receipt ({leg.get('receipt')!r}); the runner exited {leg.get('exit')}")
            return 1
        receipt = load_json(receipt_path)
        receipt["_path"] = str(receipt_path)
        legs.append({"id": leg["id"], "kind": leg["kind"], "exit": leg.get("exit"), "receipt": receipt, "host_memory_before": leg.get("host_memory_before"),
                     "job_record": leg.get("job_record")})
    baseline = load_json(run_root / cell["baseline"])
    routes = doc.get("routes") or {}
    session_dir = args.legs.resolve().parent
    core_log_file = session_dir / "core_stderr.log"
    core_log = parse_core_log(core_log_file.read_text(encoding="utf-8", errors="replace")) if core_log_file.is_file() else {}
    repo_table = load_json(run_root / "backend" / "app" / "engine" / "ipc" / "native_routes.json")
    prov_file = session_dir / str(routes.get("provisional_file") or "native_routes.provisional.json")
    prov_table = load_json(prov_file) if prov_file.is_file() else None
    prov_sha = hashlib.sha256(prov_file.read_bytes()).hexdigest() if prov_file.is_file() else None
    session = {k: doc.get(k) for k in ("cell", "tag", "head", "dirty_files", "core_pid", "core_alive_at_end", "core_freshness_exit", "allow_stale_core",
                                       "code_changed_during", "shim_lines", "cancel_at", "routes", "geometry", "record_version", "record_errors", "ledgers", "ps_host")}
    roots = list(args.root) + [run_root, ROOT] + [Path(leg["receipt"]["_path"]).resolve().parents[2] for leg in legs]
    checks, report = judge(session, legs, baseline, repo_table, prov_table, roots, cell_key, prov_file_sha=prov_sha, core_log=core_log)
    report["core_log"] = {"file": str(core_log_file), "present": core_log_file.is_file(), "jobs": sorted(core_log)}
    report["gauge_readings"] = gauge_readings(doc["legs"], session_dir / GAUGE_DIR, report["core_readings"], doc.get("poll_gauge_on"))
    report["runtime_views"] = runtime_views(doc.get("health_views"))
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print()
    for line in table(report):
        print(line)
    print()
    for line in reading_lines(report["readings"]):
        print(line)
    for line in core_reading_lines(report["core_readings"]):
        print(line)
    for line in gauge_lines(report["gauge_readings"]):
        print(line)
    for line in ledger_lines(report["ledger_readings"]):
        print(line)
    for line in runtime_view_lines(report["runtime_views"]):
        print(line)
    ok = all(ok for _n, ok, _d in checks)
    report.update({"schema": "zethus.cell-check/1", "created": datetime.now().isoformat(timespec="seconds"), "session": {**session, "tag": doc.get("tag")},
                   "baseline": cell["baseline"], "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks], "verdict": "PASS" if ok else "FAIL"})
    if not args.no_receipt:
        out = args.receipts_dir or ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_{cell['ticket'].lower().replace('-', '')}_cell_check_{report['verdict'].lower()}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {report['verdict']}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
