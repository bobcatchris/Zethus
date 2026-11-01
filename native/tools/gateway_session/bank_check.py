"""CPU-only: the receipts of a Z-188 bank session, held to the row's job-level proof (no GPU, no lease).

The resident block bank (Z-188) keeps the first blocks of the transformer on the card between the passes of a job instead of
streaming every block every pass. Its device-level proofs ran a block, a stage and the joint model; what has never run is a whole
gateway job. The session runs the Z-094 workload through two gateways, one with the budget off (the core streams every block, the
way every job ran before the Python half) and one on the production default, a warm-up and the measured jobs in each, and this file
holds the receipts, the runner's console logs and a once-a-second sample of the core's own GPU memory to what the row asks:

    1. every job completed on the hybrid route with the runner's own verdict PASS, on the one core process, and they are one workload;
    2. the results say what ran: no bank in the streaming jobs, and in the bank jobs the budget the gateway sent, blocks_resident
       above zero and vram_resident_blocks_mb inside the budget;
    3. the latents are byte-identical in every job, bank on or off, both stages (the bank moves weights, not arithmetic), and, given
       --reference, the bytes an earlier streaming job of this workload (the Z-205 baseline, the Z-094 pass) produced;
    4. the memory bar held for every job: the core's own peak under the cap, judged spill 0.0, the core's shared memory no higher
       than the streaming jobs' (plus the runtime floor);
    5. the bank is really on the card (the core's sampled dedicated memory in the bank jobs' denoise stands about one bank's worth above
       the streaming jobs'), is given back BEFORE the decode (inside the decode window the memory is down by the bank) and is gone
       after the job (the core returns to where the streaming jobs return);
    6. the machine's CPU load was recorded for every job (msg-031).

It also reports, without judging, what the bank did to the step time: the median step after the first, per configuration.

Where a phase starts is read from the receipt's own timeline (the moment the gateway's socket delivered the phase's first event, in
seconds after the POST) added to the time the runner printed its `[dispatch]` line, which the session stamps in epoch milliseconds;
the runner's own `-- phase` lines are only the fallback, because its loop can print one a couple of seconds after the event.

    python bank_check.py --legs legs.json --samples core_samples.jsonl [--budget-mb 15273] [--warmups 1] [--cap-mb 20876] [--reference RECEIPT]
    python bank_check.py --self-test        # synthetic receipts, logs and samples: the clean set passes, each fault is caught

Exit 0 only when every check passes. The receipt lands in outputs/receipts/<stamp>_z188_bank_check_<verdict>.json."""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_check import (DEFAULT_CAP_MB, STAGES, _write_tensor, cpu_summary, describe, median, ps_parse_errors,  # noqa: E402
                           read_tensor, sha256_of)

ROOT = Path(__file__).resolve().parents[3]
PLATEAU_SHARE = 0.7          # the share of one bank's worth of memory the core's reading must stand above the streaming jobs', and fall by at the decode
DENOISE_SETTLE_S = 2.0       # skip the first seconds of the denoise phase: the bank is still filling
RELEASE_FROM_S, RELEASE_TO_S = 0.5, 4.5     # after the decode phase began: where the memory must already be down
AFTER_FROM_S, AFTER_TO_S = 3.0, 12.0        # after the job's last phase began: where the memory must be back
SHARED_FLOOR_MB = 256.0
POST_JOB_SLACK_MB = 1000.0
GATEWAY_BUDGET_MB = 15273.0  # the gateway's default resident budget (config.NATIVE_RESIDENT_BUDGET_MB, Z-280): bank_session.ps1 reads
                             # the live one from the config and passes it, so this is the hand-run fallback and the self-test's session budget


# ---------------------------------------------------------------------------------------------------- reading the session's files
def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_samples(path: Path) -> list[tuple[float, float, float]]:
    """(epoch seconds, dedicated MB, shared MB) rows of the 1 Hz sampler, oldest first; a line that does not parse is skipped."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            rows.append((float(row["t"]), float(row.get("dedicated_mb") or 0.0), float(row.get("shared_mb") or 0.0)))
        except (ValueError, KeyError, TypeError):
            continue
    return sorted(rows)


_STAMPED = re.compile(r"^(\d{12,})\s(.*)$")
_PHASE = re.compile(r"^\s*--\s+(\w+):\s+(\w+)\s*$")


def parse_runlog(path: Path) -> dict:
    """The runner's console as the session stamped it: `<epoch ms> <line>`. The dispatch time (the runner prints `[dispatch]`
    the moment the POST returns), where it printed each phase's name, the time of its last line, and the receipt path it named."""
    out = {"dispatch": None, "phases": {}, "last": None, "receipt": None}
    for raw in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        m = _STAMPED.match(raw)
        if not m:
            continue
        t, text = int(m.group(1)) / 1000.0, m.group(2)
        out["last"] = t
        if text.startswith("[dispatch] job") and out["dispatch"] is None:
            out["dispatch"] = t
        pm = _PHASE.match(text)
        if pm and pm.group(2) not in out["phases"]:
            out["phases"][pm.group(2)] = t
        rm = re.match(r"^\s*receipt:\s*(.+)$", text)
        if rm:
            out["receipt"] = rm.group(1).strip()
    return out


def phases_from_timeline(receipt: dict, dispatch: float | None) -> dict[str, float]:
    """Where each phase began, in epoch seconds: the receipt's timeline says when its first step_progress event arrived (seconds
    after the POST), the console says when the POST was. {} when either is missing."""
    if dispatch is None:
        return {}
    out: dict[str, float] = {}
    for entry in receipt.get("timeline") or []:
        if entry.get("event") != "step_progress" or not isinstance(entry.get("first_s"), (int, float)):
            continue
        name = entry.get("phase") or entry.get("status")
        if name and name not in out:
            out[str(name)] = dispatch + float(entry["first_s"])
    return out


def window(samples: list, a: float, b: float, column: int = 1) -> list[float]:
    """The readings of one column (1 dedicated, 2 shared) taken between a and b (epoch seconds)."""
    return [row[column] for row in samples if a <= row[0] <= b]


# ---------------------------------------------------------------------------------------------------- the judgement
def result_of(receipt: dict) -> dict:
    return receipt.get("result") or {}


def request_core(receipt: dict) -> dict:
    return {k: v for k, v in (receipt.get("request") or {}).items() if k != "loras"}


def step_numbers(receipt: dict) -> list[float]:
    return [s for s in ((receipt.get("timing") or {}).get("step_times_s") or []) if isinstance(s, (int, float))]


def judge(jobs: list[dict], samples: list, budget_mb: float, cap_mb: float, roots: list[Path],
          core_pid: int | None = None, reference: dict | None = None) -> tuple[list[tuple[str, bool, str]], dict]:
    """`jobs`: one dict per job - config ('stream' or 'bank'), index, measured (bool), receipt (the loaded receipt) and log
    (dispatch/last/phases, epoch seconds: the phases from the receipt's timeline where there is one). `reference`: a receipt of an
    earlier streaming job of this workload (the Z-205 baseline, the Z-094 pass), whose latents every job here must reproduce."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    stream = [j for j in jobs if j["config"] == "stream"]
    bank = [j for j in jobs if j["config"] == "bank"]
    label = lambda j: f"{j['config']} #{j['index']}"  # noqa: E731
    digest = lambda j, s: ((j["receipt"].get("latents") or {}).get(s) or {}).get("sha256")  # noqa: E731
    report: dict = {"jobs": []}

    check("the session has jobs in both configurations", bool(stream) and bool(bank), f"{len(stream)} streaming, {len(bank)} bank")

    # 1. each job completed on the hybrid route, on the one core, one workload
    for j in jobs:
        r = j["receipt"]
        mode = result_of(r).get("execution_mode") or r.get("execution_mode")
        check(f"{label(j)}: completed on the hybrid route with the runner's own verdict PASS",
              r.get("outcome") == "job_completed" and r.get("verdict") == "PASS" and mode == "hybrid",
              f"outcome {r.get('outcome')!r}, verdict {r.get('verdict')!r}, execution_mode {mode!r}")
    pids = {(j["receipt"].get("core_vram") or {}).get("pid") for j in jobs}
    check("every job ran on the one core process" + (f" the sampler watched (pid {core_pid})" if core_pid else ""),
          len(pids) == 1 and None not in pids and 0 not in pids and (core_pid is None or pids == {core_pid}),
          f"core pids in the receipts: {sorted(p for p in pids if p is not None)}")
    cores = [request_core(j["receipt"]) for j in jobs]
    same = bool(cores) and all(c == cores[0] for c in cores) and bool(cores[0])
    check("every job is one workload (model, prompt, seed, steps, resolution, frames) and none names an adapter",
          same and not any((j["receipt"].get("request") or {}).get("loras") for j in jobs),
          "" if same else json.dumps(cores, default=str)[:400])

    # 2. what the results say ran
    for j in stream:
        res = result_of(j["receipt"])
        got = (res.get("resident_budget_mb"), res.get("blocks_resident"), res.get("vram_resident_blocks_mb"))
        check(f"{label(j)}: no bank (resident_budget_mb, blocks_resident and vram_resident_blocks_mb all 0)",
              all(isinstance(v, (int, float)) and v == 0 for v in got), f"{got}")
    for j in bank:
        res = result_of(j["receipt"])
        asked, blocks, mb = res.get("resident_budget_mb"), res.get("blocks_resident"), res.get("vram_resident_blocks_mb")
        ok = (isinstance(asked, (int, float)) and asked == budget_mb and isinstance(blocks, int) and blocks >= 1
              and isinstance(mb, (int, float)) and 0 < mb <= budget_mb)
        per = round(mb / blocks, 1) if ok else None
        check(f"{label(j)}: the bank ran at the gateway's budget ({budget_mb:g} MB), holding blocks within it", ok,
              f"resident_budget_mb {asked}, blocks_resident {blocks}, vram_resident_blocks_mb {mb}" + (f" ({per} MB a block)" if per else ""))

    # 3. the latents, every job
    for stage in STAGES:
        values = [digest(j, stage) for j in jobs]
        ok = bool(values) and all(values) and len(set(values)) == 1
        check(f"{stage}: byte-identical latents in every job, bank on and bank off ({len(jobs)} jobs)", ok,
              ", ".join(sorted({str(v)[:16] for v in values})))
    if reference is not None:
        # equal to each other could still be equal to something wrong: an earlier session's streaming job of this workload is the yardstick
        same_work = bool(cores) and request_core(reference) == cores[0]
        check("the reference receipt is a job of this workload (model, prompt, seed, steps, resolution, frames)", same_work,
              "" if same_work else json.dumps(request_core(reference), default=str)[:300])
        for stage in STAGES:
            want = ((reference.get("latents") or {}).get(stage) or {}).get("sha256")
            got = {digest(j, stage) for j in jobs}
            check(f"{stage}: every job's latents equal the reference job's ({str(want)[:16]}), an earlier session's streaming job",
                  bool(want) and got == {want}, ", ".join(sorted(str(v)[:16] for v in got)))

    def find_latent(receipt: dict, stage: str) -> Path | None:
        name = ((receipt.get("latents") or {}).get(stage) or {}).get("file")
        if not name:
            return None
        for root in roots:
            candidate = Path(name) if Path(name).is_absolute() else root / name
            if candidate.is_file():
                return candidate
        return None

    probe_job = next((j for j in reversed(bank) if j["measured"]), bank[-1] if bank else None)
    if probe_job is not None:
        for stage in STAGES:
            path = find_latent(probe_job["receipt"], stage)
            what = f"the bank job's {stage} latent file is there, matches the digest its receipt names, is finite and not all zero"
            if path is None:
                check(what, False, f"no file {((probe_job['receipt'].get('latents') or {}).get(stage) or {}).get('file')!r}")
                continue
            try:
                values, _entry = read_tensor(path)
            except (OSError, ValueError, KeyError) as exc:
                check(what, False, f"{type(exc).__name__}: {exc}")
                continue
            stats = describe(values)
            actual = sha256_of(path)
            check(what, actual == digest(probe_job, stage) and stats["finite"] and not stats["all_zero"],
                  f"{stats['count']} values, {stats['nonfinite']} not finite, max |x| {stats['max_abs']:.4g}, file {actual[:16]}")

    # 4. the memory bar, every job
    for j in jobs:
        r = j["receipt"]
        v, cv, res = r.get("vram") or {}, r.get("core_vram") or {}, result_of(r)
        a, b, c = v.get("peak_dedicated_mb"), cv.get("peak_dedicated_mb"), res.get("vram_dedicated_peak_mb")
        spill = v.get("peak_shared_spill_mb")
        lo, hi = j["log"].get("dispatch"), j["log"].get("last")
        span = (lo, hi + 2.0) if lo and hi else None
        j["sampled_peak"] = max(window(samples, *span), default=None) if span else None
        j["sampled_shared"] = max(window(samples, *span, column=2), default=None) if span else None
        figures = [x for x in (a, b, c, j["sampled_peak"]) if isinstance(x, (int, float))]
        check(f"{label(j)}: the core's peak dedicated memory is under the {cap_mb:.0f} MB cap and the judged shared spill is 0.0",
              len(figures) >= 3 and max(figures) <= cap_mb and isinstance(spill, (int, float)) and spill == 0.0,
              f"worker {a} | core (receipt) {b} | core result {c} | core sampled {j['sampled_peak']} MB | judged spill {spill} MB")

    def shared_of(j: dict) -> float:
        return max([x for x in ((j["receipt"].get("core_vram") or {}).get("peak_shared_mb"), j.get("sampled_shared")) if isinstance(x, (int, float))],
                   default=0.0)

    stream_shared = max([shared_of(j) for j in stream], default=0.0)
    for j in bank:
        check(f"{label(j)}: the core's shared memory is no higher than the streaming jobs' plus the {SHARED_FLOOR_MB:g} MB runtime floor",
              shared_of(j) <= stream_shared + SHARED_FLOOR_MB, f"bank {shared_of(j)} MB | streaming jobs {stream_shared} MB")

    # 5. the bank on the card, given back before the decode, gone after the job (the core's own memory, once a second)
    def plateau(j: dict) -> float | None:
        ph = j["log"]["phases"]
        if "denoise" not in ph or "vae_decode" not in ph:
            return None
        return max(window(samples, ph["denoise"] + DENOISE_SETTLE_S, ph["vae_decode"]), default=None)

    def after_job(j: dict) -> float | None:
        ph = j["log"]["phases"]
        end = ph.get("end_to_end")
        return min(window(samples, end + AFTER_FROM_S, end + AFTER_TO_S), default=None) if end else None

    stream_top = max([p for p in (plateau(j) for j in stream) if p is not None], default=None)
    stream_after = median([p for p in (after_job(j) for j in stream) if p is not None])
    report["sampled"] = {"stream_plateau_mb": stream_top, "stream_after_mb": stream_after, "samples": len(samples)}
    check("the sampler recorded the core through the streaming jobs' denoise and after them",
          stream_top is not None and stream_after is not None,
          f"streaming plateau {stream_top} MB, after the job {stream_after} MB, {len(samples)} samples")
    for j in bank:
        bank_mb = float(result_of(j["receipt"]).get("vram_resident_blocks_mb") or 0.0)
        need = PLATEAU_SHARE * bank_mb
        top = plateau(j)
        up = None if top is None or stream_top is None else round(top - stream_top, 1)
        check(f"{label(j)}: the bank is on the card - the core's sampled denoise memory stands {PLATEAU_SHARE:.0%} of the bank above the streaming jobs'",
              up is not None and up >= need,
              f"bank denoise {top} MB | streaming denoise {stream_top} MB | difference {up} MB, wanted at least {need:.0f} MB (the bank holds {bank_mb:.0f} MB)")
        decode = j["log"]["phases"].get("vae_decode")
        low = min(window(samples, decode + RELEASE_FROM_S, decode + RELEASE_TO_S), default=None) if decode else None
        down = None if top is None or low is None else round(top - low, 1)
        check(f"{label(j)}: the bank is given back before the decode - inside the decode window the core's memory is down by {PLATEAU_SHARE:.0%} of the bank",
              down is not None and down >= need,
              f"denoise plateau {top} MB | lowest in the decode window {low} MB | down {down} MB, wanted at least {need:.0f} MB")
        after = after_job(j)
        check(f"{label(j)}: the bank is gone after the job - the core is back within {POST_JOB_SLACK_MB:.0f} MB of where the streaming jobs leave it",
              after is not None and stream_after is not None and after <= stream_after + POST_JOB_SLACK_MB,
              f"after the job {after} MB | streaming jobs leave {stream_after} MB")
        j["bank_figures"] = {"plateau_mb": top, "decode_window_min_mb": low, "after_mb": after}

    # 6. the machine's load, every job
    for j in jobs:
        c = cpu_summary(j["receipt"])
        check(f"{label(j)}: the machine's CPU load was recorded (msg-031)", c["recorded"],
              (f"before dispatch {c['before_mean_pct']}% mean | during the job {c['during_mean_pct']}% mean / {c['during_max_pct']}% max")
              if c["recorded"] else f"not recorded: {c['error'] or 'no windows'}")

    # reported, not judged: what the bank did to the step time
    def stat(config: str, fn) -> float | None:
        vals = [v for v in (fn(j["receipt"]) for j in jobs if j["config"] == config and j["measured"]) if isinstance(v, (int, float))]
        return round(median(vals), 3) if vals else None

    def steady(r: dict) -> float | None:
        steps = step_numbers(r)
        return median(steps[1:]) if len(steps) > 1 else None

    for config in ("stream", "bank"):
        report[config] = {"measured_jobs": sum(1 for j in jobs if j["config"] == config and j["measured"]),
                          "step_median_excl_first_s": stat(config, steady),
                          "first_step_s": stat(config, lambda r: step_numbers(r)[0] if step_numbers(r) else None),
                          "end_to_end_s": stat(config, lambda r: (r.get("timing") or {}).get("end_to_end_s")),
                          "denoise_ms": stat(config, lambda r: (r.get("timing") or {}).get("denoise_ms"))}
    s, b = report["stream"]["step_median_excl_first_s"], report["bank"]["step_median_excl_first_s"]
    report["step_time_ratio_stream_over_bank"] = round(s / b, 3) if s and b else None
    report["jobs"] = [{"config": j["config"], "index": j["index"], "measured": j["measured"], "job_id": j["receipt"].get("job_id"),
                       "receipt": j["receipt"].get("_path"), "end_to_end_s": (j["receipt"].get("timing") or {}).get("end_to_end_s"),
                       "step_median_excl_first_s": None if steady(j["receipt"]) is None else round(steady(j["receipt"]), 3),
                       "latent_sha256": {st: digest(j, st) for st in STAGES}, "sampled_peak_mb": j.get("sampled_peak"),
                       "sampled_shared_mb": j.get("sampled_shared"), **({"bank": j.get("bank_figures")} if j["config"] == "bank" else {})}
                      for j in jobs]
    return checks, report


# ---------------------------------------------------------------------------------------------------- the self-test
def _synthetic(root: Path, budget_mb: float = GATEWAY_BUDGET_MB, bank_mb: float = 10362.8) -> tuple[list[dict], list]:
    """Three streaming and three bank jobs shaped like the runner's, with real latent files under root/outputs/jobs/, and a
    1 Hz sample series of the core that stands up for the bank's denoise, drops at the decode and is back after the job."""
    request = {"model_id": "m", "prompt": "p", "seed": 424242, "steps": 8, "resolution": "640x384", "frames": 17}
    shapes = {"stage1": [2, 3, 2, 2], "stage2": [2, 3, 4, 4]}
    values = {"stage1": [0.1 * ((i % 7) - 3) for i in range(24)], "stage2": [0.05 * ((i % 5) - 2) for i in range(96)]}
    offsets = {"cold_load": 1.0, "text_encode": 2.0, "denoise": 3.5, "vae_decode": 18.0, "audio_vocoder": 21.0, "export": 22.3, "end_to_end": 22.5}
    jobs: list[dict] = []
    samples: list[tuple[float, float, float]] = []
    clock = 1_793_450_000.0
    for config in ("stream", "bank"):
        for index in range(3):
            dispatch = clock + 5.0
            phases = {name: dispatch + off for name, off in offsets.items()}
            end = phases["end_to_end"]
            for k in range(int(clock), int(end + 22)):          # a reading a second from the job's start to 20 s after its end
                t = k + 0.37
                if t < phases["denoise"]:
                    d = 1100.0
                elif t < phases["vae_decode"] + 0.3:
                    d = 3500.0 + (bank_mb if config == "bank" else 0.0)
                elif t < end + 1.0:
                    d = 3100.0
                else:
                    d = 2900.0
                samples.append((t, d, 93.7))
            log = {"dispatch": dispatch, "phases": phases, "last": end + 3.0, "receipt": None}
            latents = {}
            for stage in STAGES:
                file = Path("outputs") / "jobs" / f"job_{config}{index}" / f"latent_{stage}.safetensors"
                digest = _write_tensor(root / file, values[stage], shapes[stage])
                latents[stage] = {"file": str(file), "sha256": digest, "bytes": (root / file).stat().st_size, "dtype": "F32", "shape": shapes[stage]}
            banked = config == "bank"
            timeline = [{"event": "job_started", "first_s": 1.9, "last_s": 1.9, "n": 1}, {"event": "vram", "first_s": 6.0, "last_s": 20.0, "n": 9}]
            timeline += [{"event": "step_progress", "status": name, "phase": name, "first_s": off, "last_s": off + 0.1, "n": 1} for name, off in offsets.items()]
            receipt = {"receipt": "zethus.generation-proof/v1", "job_id": f"job_{config}{index}", "outcome": "job_completed", "verdict": "PASS",
                       "request": dict(request),
                       "result": {"execution_mode": "hybrid", "vram_dedicated_peak_mb": 3500.0 + (bank_mb if banked else 0.0),
                                  "resident_budget_mb": int(budget_mb) if banked else 0, "blocks_resident": 28 if banked else 0,
                                  "vram_resident_blocks_mb": bank_mb if banked else 0.0},
                       "latents": latents, "timeline": timeline,
                       "vram": {"cap_mb": 20876.0, "peak_dedicated_mb": 3700.0, "peak_shared_spill_mb": 0.0, "peak_shared_process_mb": 93.7},
                       "core_vram": {"pid": 4242, "peak_dedicated_mb": 3500.0 + (bank_mb if banked else 0.0), "peak_shared_mb": 93.7},
                       "timing": {"end_to_end_s": 22.5, "denoise_ms": 14300.0,
                                  "step_times_s": [None, None, None, 6.0 if banked else 1.4] + [0.5 if banked else 0.9] * 10 + [None] * 4},
                       "conditions": {"cpu_load": {"schema": "zethus.cpu_load/1", "windows": {
                           "before_dispatch": {"n": 5, "mean_pct": 4.0, "max_pct": 9.0}, "during_job": {"n": 20, "mean_pct": 11.0, "max_pct": 30.0}}}},
                       "_path": f"receipt_{config}{index}.json"}
            jobs.append({"config": config, "index": index, "measured": index >= 1, "receipt": receipt, "log": log})
            clock = end + 25.0
    samples.sort()
    return jobs, samples


def self_test() -> int:
    import copy
    failures = 0
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        root = Path(tmp)
        clean_jobs, clean_samples = _synthetic(root)

        def run(what: str, expect_fail: str | None, mutate=None, samples_mutate=None, core_pid: int | None = 4242, ref_mutate=None) -> None:
            nonlocal failures
            jobs = copy.deepcopy(clean_jobs)
            samples = list(clean_samples)
            reference = copy.deepcopy(clean_jobs[0]["receipt"])      # an earlier session's streaming job: the same bytes
            if mutate:
                mutate(jobs)
            if samples_mutate:
                samples = samples_mutate(samples, jobs)
            if ref_mutate:
                ref_mutate(reference)
            checks, _report = judge(jobs, samples, GATEWAY_BUDGET_MB, DEFAULT_CAP_MB, [root], core_pid, reference)
            failed = [n for n, ok, _d in checks if not ok]
            good = (not failed) if expect_fail is None else any(expect_fail in n for n in failed)
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- failed checks: {failed[:4]}"))
            failures += 0 if good else 1

        def of(jobs, config):
            return [j for j in jobs if j["config"] == config]

        run("a clean session passes every check", None)

        def m_digest(jobs):
            of(jobs, "bank")[1]["receipt"]["latents"]["stage2"]["sha256"] = "0" * 64
        run("a bank job whose stage-2 latents differ from the streaming jobs' is caught", "stage2: byte-identical latents", m_digest)

        def r_digest(reference):
            reference["latents"]["stage1"]["sha256"] = "0" * 64
        run("jobs that all agree with each other but not with the reference job's bytes are caught", "every job's latents equal the reference job's",
            ref_mutate=r_digest)

        def r_seed(reference):
            reference["request"]["seed"] = 7
        run("a reference receipt of another workload is caught, not compared", "the reference receipt is a job of this workload", ref_mutate=r_seed)

        def m_zero_budget(jobs):
            of(jobs, "bank")[0]["receipt"]["result"]["resident_budget_mb"] = 0
        run("a bank job whose result says the budget was not applied is caught", "the bank ran at the gateway's budget", m_zero_budget)

        def m_no_blocks(jobs):
            of(jobs, "bank")[2]["receipt"]["result"]["blocks_resident"] = 0
        run("a bank job that held no blocks is caught", "the bank ran at the gateway's budget", m_no_blocks)

        def m_over_budget(jobs):
            of(jobs, "bank")[1]["receipt"]["result"]["vram_resident_blocks_mb"] = 16000.0
        run("a bank that holds more than its budget is caught", "the bank ran at the gateway's budget", m_over_budget)

        def m_stream_bank(jobs):
            of(jobs, "stream")[1]["receipt"]["result"]["blocks_resident"] = 12
        run("a streaming job that reports resident blocks is caught", "no bank (resident_budget_mb", m_stream_bank)

        def m_spill(jobs):
            of(jobs, "bank")[0]["receipt"]["vram"]["peak_shared_spill_mb"] = 12.5
        run("a judged spill above zero is caught", "the core's peak dedicated memory is under", m_spill)

        def m_peak(jobs):
            of(jobs, "bank")[2]["receipt"]["core_vram"]["peak_dedicated_mb"] = 22000.0
        run("a core peak above the cap is caught", "the core's peak dedicated memory is under", m_peak)

        def m_shared(jobs):
            of(jobs, "bank")[1]["receipt"]["core_vram"]["peak_shared_mb"] = 93.7 + 400.0
        run("a bank that pushes the core into shared memory is caught", "shared memory is no higher", m_shared)

        def s_shared(samples, jobs):
            j = of(jobs, "bank")[2]
            mid = j["log"]["phases"]["denoise"] + 6.0
            return [(t, d, s + 900.0 if abs(t - mid) < 1.0 else s) for t, d, s in samples]
        run("a shared-memory rise only the once-a-second sampler saw is caught", "shared memory is no higher", samples_mutate=s_shared)

        def s_no_plateau(samples, jobs):
            return [(t, min(d, 3500.0), s) for t, d, s in samples]
        run("a bank that never shows on the card (no memory above the streaming jobs') is caught", "the bank is on the card",
            samples_mutate=s_no_plateau)

        def s_late_release(samples, jobs):
            out = []
            for t, d, s in samples:
                for j in of(jobs, "bank"):
                    ph = j["log"]["phases"]
                    if ph["vae_decode"] <= t < ph["end_to_end"] + 1.0:
                        d = 3500.0 + 10362.8                     # still held through the decode
                out.append((t, d, s))
            return out
        run("a bank released only after the decode is caught", "the bank is given back before the decode", samples_mutate=s_late_release)

        def s_never_released(samples, jobs):
            out = []
            for t, d, s in samples:
                for j in of(jobs, "bank"):
                    if t >= j["log"]["phases"]["vae_decode"] and t < j["log"]["phases"]["end_to_end"] + 20.0:
                        d = 3500.0 + 10362.8                     # never given back
                out.append((t, d, s))
            return out
        run("a bank that is still there after the job is caught", "the bank is gone after the job", samples_mutate=s_never_released)

        run("a session with no samples at all is caught", "the sampler recorded the core", samples_mutate=lambda samples, jobs: [])

        def m_cpu(jobs):
            of(jobs, "bank")[0]["receipt"]["conditions"]["cpu_load"] = {"schema": "zethus.cpu_load/1", "error": "the sampler did not start"}
        run("a missing CPU stamp is caught", "the machine's CPU load was recorded", m_cpu)

        def m_legacy(jobs):
            of(jobs, "bank")[1]["receipt"]["result"]["execution_mode"] = "legacy"
            of(jobs, "bank")[1]["receipt"]["execution_mode"] = "legacy"
        run("a job that fell back to the legacy route is caught", "completed on the hybrid route", m_legacy)

        def m_workload(jobs):
            of(jobs, "stream")[1]["receipt"]["request"]["seed"] = 7
        run("jobs that are not one workload are caught", "every job is one workload", m_workload)

        def m_adapter(jobs):
            of(jobs, "bank")[0]["receipt"]["request"]["loras"] = [{"id": "x", "weight": 1.0}]
        run("a job that names an adapter is caught", "every job is one workload", m_adapter)

        def m_fail(jobs):
            of(jobs, "bank")[0]["receipt"]["verdict"] = "FAIL"
        run("a receipt the runner itself failed is caught", "completed on the hybrid route", m_fail)

        def m_pid(jobs):
            of(jobs, "bank")[0]["receipt"]["core_vram"]["pid"] = 777
        run("jobs on two different core processes are caught", "every job ran on the one core process", m_pid)
        run("jobs on a core other than the one the sampler watched are caught", "every job ran on the one core process", core_pid=999)

        def m_one_config(jobs):
            jobs[:] = of(jobs, "bank")
        run("a session with no streaming jobs is caught", "both configurations", m_one_config)

        def m_missing(jobs):
            (root / of(jobs, "bank")[2]["receipt"]["latents"]["stage1"]["file"]).unlink()
        run("a bank job whose latent file is gone is caught", "the bank job's stage1 latent file", m_missing)
        clean_jobs, clean_samples = _synthetic(root)             # the file above is gone: write the set again

        def m_nan(jobs):
            j = of(jobs, "bank")[2]
            j["receipt"]["latents"]["stage1"]["sha256"] = _write_tensor(root / j["receipt"]["latents"]["stage1"]["file"], [float("nan")] + [0.1] * 23, [2, 3, 2, 2])
        run("NaN in the bank job's latents is caught", "the bank job's stage1 latent file", m_nan)
        clean_jobs, clean_samples = _synthetic(root)             # the file above was overwritten: write the set again

        # a phase the runner printed late must not move the judgement: main() builds the phases from the timeline and the dispatch stamp
        # (the console's own phase lines are the fallback), so the timeline read here must land on the phases the clean series was built with
        probe = clean_jobs[3]
        built = phases_from_timeline(probe["receipt"], probe["log"]["dispatch"])
        good = (set(built) == set(probe["log"]["phases"])
                and all(abs(built[k] - probe["log"]["phases"][k]) < 1e-6 for k in built)
                and phases_from_timeline(probe["receipt"], None) == {} and phases_from_timeline({"timeline": []}, 5.0) == {})
        print(f"  [{'PASS' if good else 'FAIL'}] the phase starts come from the receipt's timeline and the dispatch stamp, and from nothing without them")
        failures += 0 if good else 1

        # the run log: the stamps are read as the session writes them
        log_path = root / "run.log"
        log_path.write_text("1793450005000 [dispatch] job zethus_job_x: {}\n1793450008000   -- denoise: denoise\n1793450023000   -- vae_decode: vae_decode\n"
                            "1793450027500   -- end_to_end: end_to_end\n1793450030000   receipt: S:\\x\\r.json\nnot stamped\n", encoding="utf-8")
        parsed = parse_runlog(log_path)
        good = (parsed["dispatch"] == 1793450005.0 and parsed["phases"] == {"denoise": 1793450008.0, "vae_decode": 1793450023.0, "end_to_end": 1793450027.5}
                and parsed["receipt"] == "S:\\x\\r.json" and parsed["last"] == 1793450030.0)
        print(f"  [{'PASS' if good else 'FAIL'}] the runner's stamped console reads back as its dispatch time, phase starts and receipt: {parsed}")
        failures += 0 if good else 1

        # the sampler's rows: a torn last line and a blank are skipped, the rest read in time order
        sample_path = root / "samples.jsonl"
        sample_path.write_text('{"t": 5.0, "dedicated_mb": 9.5, "shared_mb": 1.0}\n\n{"t": 4.0, "dedicated_mb": 8.5, "shared_mb": 0.5}\n{"t": 6.0, "dedic',
                               encoding="utf-8")
        rows = load_samples(sample_path)
        good = rows == [(4.0, 8.5, 0.5), (5.0, 9.5, 1.0)]
        print(f"  [{'PASS' if good else 'FAIL'}] the sampler's rows read back in time order, a torn line skipped: {rows}")
        failures += 0 if good else 1

        # the command itself, on files the way the session leaves them: legs.json, the runner's stamped console, receipts, the sampler's rows.
        # (the judgement above is tested on dicts; this is the part that reads the folder, and it would otherwise first run at the card)
        import subprocess

        def write_session(folder: Path, jobs: list[dict], samples: list) -> Path:
            folder.mkdir(parents=True, exist_ok=True)
            legs = []
            for j in jobs:
                receipt = {k: v for k, v in copy.deepcopy(j["receipt"]).items() if k != "_path"}
                rpath = root / "outputs" / "receipts" / f"{j['config']}_{j['index']}_pass.json"
                rpath.parent.mkdir(parents=True, exist_ok=True)
                rpath.write_text(json.dumps(receipt), encoding="utf-8")
                lines = [f"{int(j['log']['dispatch'] * 1000)} [dispatch] job {receipt['job_id']}: {{}}"]
                for name, t in j["log"]["phases"].items():       # the runner prints a phase's name late: the stamps here are 2.5 s behind the events
                    lines.append(f"{int((t + 2.5) * 1000)}   -- {name}: {name}")
                lines.append(f"{int(j['log']['last'] * 1000)}   receipt: {rpath}")
                lpath = folder / f"run_{j['config']}_{j['index']}.log"
                lpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
                legs.append({"config": j["config"], "index": j["index"], "tag": f"t_{j['config']}_{j['index']}", "receipt": str(rpath),
                             "runlog": str(lpath), "exit": 0})
            (folder / "legs.json").write_text(json.dumps({"tag": "t", "core_pid": 4242, "legs": legs}), encoding="utf-8-sig")
            (folder / "core_samples.jsonl").write_text("".join(json.dumps({"t": t, "dedicated_mb": d, "shared_mb": s}) + "\n" for t, d, s in samples),
                                                       encoding="utf-8")
            return folder

        def run_command(what: str, expect_exit: int, folder: Path, expect_text: str = "", extra: list[str] | None = None) -> None:
            nonlocal failures
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(folder / "legs.json"), "--samples",
                                   str(folder / "core_samples.jsonl"), "--no-receipt", "--root", str(root)] + (extra or []),
                                  capture_output=True, text=True, timeout=120)
            good = proc.returncode == expect_exit and expect_text in proc.stdout
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- exit {proc.returncode}: {(proc.stdout + proc.stderr)[-500:]}"))
            failures += 0 if good else 1

        session_dir = write_session(root / "session_ok", clean_jobs, clean_samples)
        run_command("the command reads a session folder (legs.json, stamped consoles, receipts, rows) and passes it", 0, session_dir, "[VERDICT: PASS]")
        held = []
        for t, d, s in clean_samples:                           # every bank job keeps its bank through the decode
            for j in of(clean_jobs, "bank"):
                if j["log"]["phases"]["vae_decode"] <= t < j["log"]["phases"]["end_to_end"] + 1.0:
                    d = 3500.0 + 10362.8
            held.append((t, d, s))
        run_command("the command fails a session whose bank is still on the card at the decode", 1,
                    write_session(root / "session_late", clean_jobs, held), "[VERDICT: FAIL]")
        missing = write_session(root / "session_missing", clean_jobs, clean_samples)
        doc = json.loads((missing / "legs.json").read_text(encoding="utf-8-sig"))
        doc["legs"][2]["receipt"] = ""                         # the runner never printed its receipt line
        (missing / "legs.json").write_text(json.dumps(doc), encoding="utf-8")
        run_command("the command fails, naming the job, when a runner left no receipt", 1, missing, "no receipt")
        ref_file = root / "reference_receipt.json"
        ref_doc = {k: v for k, v in copy.deepcopy(clean_jobs[0]["receipt"]).items() if k != "_path"}
        ref_file.write_text(json.dumps(ref_doc), encoding="utf-8")
        run_command("the command compares every job's latents with a reference receipt's and passes when they are the same bytes", 0, session_dir,
                    "equal the reference job's", ["--reference", str(ref_file)])
        ref_doc["latents"]["stage2"]["sha256"] = "f" * 64
        ref_file.write_text(json.dumps(ref_doc), encoding="utf-8")
        run_command("the command fails a session whose latents are not the reference's", 1, session_dir, "[VERDICT: FAIL]", ["--reference", str(ref_file)])
        bare = write_session(root / "session_list", clean_jobs, clean_samples)
        doc = json.loads((bare / "legs.json").read_text(encoding="utf-8-sig"))
        (bare / "legs.json").write_text(json.dumps(doc["legs"]), encoding="utf-8")
        run_command("a legs file that is a bare list is read too (no core pid to compare)", 0, bare, "[VERDICT: PASS]")
        landed = root / "where_the_receipt_goes"
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(session_dir / "legs.json"), "--samples",
                               str(session_dir / "core_samples.jsonl"), "--root", str(root), "--receipts-dir", str(landed)],
                              capture_output=True, text=True, timeout=120)
        written = sorted(landed.glob("*_z188_bank_check_pass.json")) if landed.is_dir() else []
        good = proc.returncode == 0 and len(written) == 1 and json.loads(written[0].read_text(encoding="utf-8")).get("verdict") == "PASS"
        print(f"  [{'PASS' if good else 'FAIL'}] the check's own receipt lands in --receipts-dir, named for its verdict" + ("" if good else f"  -- {proc.stdout[-300:]}"))
        failures += 0 if good else 1

        # the session's own scripts: they parse, and the parse check itself is not a rubber stamp
        slip = root / "slip.ps1"
        slip.write_text("param([string]$Tag)\nif ($Tag -eq 'x' {\n  Write-Host 'unclosed'\n}\n", encoding="utf-8")
        found = ps_parse_errors(slip)
        if found is None:
            print("  [SKIP] the session's PowerShell scripts parse (no PowerShell on this machine)")
        else:
            good = bool(found)
            print(f"  [{'PASS' if good else 'FAIL'}] a script with a syntax slip is caught by the parse check")
            failures += 0 if good else 1
            for script in ("bank_session.ps1", "bank_sampler.ps1"):
                errors = ps_parse_errors(Path(__file__).resolve().parent / script)
                good = errors == []
                print(f"  [{'PASS' if good else 'FAIL'}] {script} parses under PowerShell's own parser" + ("" if good else f"  -- {errors[:3]}"))
                failures += 0 if good else 1
    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------------- the command
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", type=Path, help="legs.json written by bank_session.ps1: the core's pid and, for every job, its config, index, receipt and run log")
    ap.add_argument("--samples", type=Path, help="core_samples.jsonl written by bank_sampler.ps1")
    ap.add_argument("--budget-mb", type=float, default=GATEWAY_BUDGET_MB, help="the budget the gateway's default sends (default %(default)s)")
    ap.add_argument("--warmups", type=int, default=1, help="how many jobs at the start of each configuration are warm-ups (default %(default)s)")
    ap.add_argument("--cap-mb", type=float, default=DEFAULT_CAP_MB, help="the dedicated-memory cap (default %(default)s)")
    ap.add_argument("--reference", type=Path, help="a receipt of an earlier streaming job of this workload (Z-205 baseline, Z-094 pass): "
                    "every job's latent digests must equal its")
    ap.add_argument("--root", type=Path, action="append", default=[], help="a directory the receipts' relative latent paths resolve under")
    ap.add_argument("--receipts-dir", type=Path, help="where the check's own receipt goes (default: outputs/receipts of the tree this file is in)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_z188_bank_check_<verdict>.json")
    ap.add_argument("--self-test", action="store_true", help="synthetic receipts, logs and samples: the clean set passes, each fault is caught")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not (args.legs and args.samples):
        ap.error("--legs and --samples are needed (or --self-test)")
    doc = load_json(args.legs)
    legs = doc.get("legs", []) if isinstance(doc, dict) else doc
    core_pid = doc.get("core_pid") if isinstance(doc, dict) else None
    base = Path(args.legs).resolve().parent
    jobs = []
    for leg in legs:
        receipt_path = Path(str(leg.get("receipt") or ""))
        log_path = Path(str(leg.get("runlog") or ""))
        if not receipt_path.is_file():
            print(f"[FAIL] {leg.get('config')} #{leg.get('index')}: no receipt ({leg.get('receipt')!r}); the runner exited {leg.get('exit')}")
            return 1
        receipt = load_json(receipt_path)
        receipt["_path"] = str(receipt_path)
        log = parse_runlog(log_path if log_path.is_absolute() else base / log_path)
        log["phases"] = phases_from_timeline(receipt, log["dispatch"]) or log["phases"]
        jobs.append({"config": leg["config"], "index": int(leg["index"]), "measured": int(leg["index"]) >= args.warmups,
                     "receipt": receipt, "log": log})
    samples = load_samples(args.samples)
    roots = list(args.root) + [ROOT] + [Path(j["receipt"]["_path"]).resolve().parents[2] for j in jobs]
    reference = load_json(args.reference) if args.reference else None
    checks, report = judge(jobs, samples, args.budget_mb, args.cap_mb, roots, core_pid, reference)
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print()
    for j in report["jobs"]:
        print(f"  {j['config']:6s} #{j['index']} {'(measured)' if j['measured'] else '(warm-up) '} job {j['job_id']} | end-to-end {j['end_to_end_s']} s | "
              f"median step after the first {j['step_median_excl_first_s']} s | core sampled peak {j['sampled_peak_mb']} MB | "
              f"digests {str(j['latent_sha256'].get('stage1'))[:12]} / {str(j['latent_sha256'].get('stage2'))[:12]}")
    for config in ("stream", "bank"):
        c = report[config]
        print(f"  {config}: {c['measured_jobs']} measured | step median after the first {c['step_median_excl_first_s']} s | first step {c['first_step_s']} s | "
              f"end-to-end {c['end_to_end_s']} s | denoise {c['denoise_ms']} ms")
    print(f"  step time, streaming over bank: {report['step_time_ratio_stream_over_bank']} (reported, not judged)")
    ok = all(ok for _n, ok, _d in checks)
    report.update({"schema": "zethus.bank-check/1", "created": datetime.now().isoformat(timespec="seconds"), "cap_mb": args.cap_mb,
                   "budget_mb": args.budget_mb, "core_pid": core_pid, "reference": str(args.reference) if args.reference else None,
                   "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks],
                   "verdict": "PASS" if ok else "FAIL"})
    if not args.no_receipt:
        out = args.receipts_dir or ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_z188_bank_check_{report['verdict'].lower()}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {report['verdict']}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
