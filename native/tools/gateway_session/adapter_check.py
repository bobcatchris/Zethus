"""CPU-only: the three receipts of a Z-205 adapter session, held to the ticket's exit criteria (no GPU, no lease).

A gateway job that names a LoRA adapter has three things to show, and the generation runner's own per-receipt checks
(`--lora`, `--expect-engine`) can only show the first of them, because the others compare jobs with each other:

    adapter-less baseline   the job as Z-094 ran it (no `loras`)
    strength-0 control      the same job naming the adapter at weight 0: opened and checked, contributing nothing
    adapter at strength 1   the same job naming the adapter at weight 1

    1. each job completed on the hybrid route, the runner's own verdict is PASS, and the engine's account names what rode
       (`features.loras_applied`, `result.adapters[]` with merge counts; an adapter of weight 0 is not applied);
    2. the latents of the control are byte-identical to the baseline's (both stages, sha256) and the latents of the
       adapter job are not (both stages): the adapter changed the result *only* when it had weight;
    3. the adapter job's latent files are finite (no NaN, no Inf), not all zero, and match the digests the receipt names;
    4. the job-level memory bar held for every job: peak dedicated <= the cap, judged shared spill 0.0;
    5. the machine's CPU load was recorded for every job (msg-031: a step time without it is not quotable).

It also reports, without judging, how far the adapter moved the latents (relative L2 distance, cosine) and the step times.

    python adapter_check.py --baseline R0.json --control R1.json --adapter R2.json [--cap-mb 20876] [--no-receipt]
    python adapter_check.py --self-test            # synthetic receipts: the clean set passes, each fault is caught;
                                                   # and the session's PowerShell scripts parse (where PowerShell is installed)

Exit 0 only when every check passes. The receipt lands in outputs/receipts/<stamp>_z205_adapter_check.json and is what the
qualification stamp (native/qualification/ltx25_distilled.json) cites beside the three job receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from array import array
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STAGES = ("stage1", "stage2")
DEFAULT_CAP_MB = 20876.0
LEGS = ("baseline", "control", "adapter")


# ---------------------------------------------------------------------------------------------------- the latents
def read_tensor(path: Path) -> tuple[array, dict]:
    """The one tensor of a safetensors file as float32 values, plus its header entry. F32, F16 and BF16 are read;
    anything else raises. No dependency beyond the standard library: the files are small (a latent, not a model)."""
    blob = path.read_bytes()
    if len(blob) < 8:
        raise ValueError("shorter than a safetensors header")
    header_len = int.from_bytes(blob[:8], "little")
    if header_len <= 0 or 8 + header_len > len(blob):
        raise ValueError("the header length does not fit the file")
    header = json.loads(blob[8:8 + header_len])
    names = [k for k in header if k != "__metadata__"]
    if len(names) != 1:
        raise ValueError(f"expected one tensor, found {len(names)}")
    entry = header[names[0]]
    begin, end = entry["data_offsets"]
    raw = blob[8 + header_len + begin:8 + header_len + end]
    dtype = entry["dtype"]
    values = array("f")
    if dtype == "F32":
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
    elif dtype == "F16":
        values.extend(struct.unpack(f"<{len(raw) // 2}e", raw))
    elif dtype == "BF16":
        for (word,) in struct.iter_unpack("<H", raw):
            values.append(struct.unpack("<f", struct.pack("<I", word << 16))[0])
    else:
        raise ValueError(f"dtype {dtype} is not read here")
    shape_count = math.prod(entry["shape"]) if entry.get("shape") else 0
    if shape_count != len(values):
        raise ValueError(f"shape {entry.get('shape')} holds {shape_count} values, the data has {len(values)}")
    return values, entry


def describe(values: array) -> dict:
    """finite?, how many are not, the largest magnitude, the RMS, and whether every value is zero."""
    bad = 0
    top = 0.0
    total = 0.0
    zero = True
    for v in values:
        if not math.isfinite(v):
            bad += 1
            continue
        a = abs(v)
        if a > top:
            top = a
        if v != 0.0:
            zero = False
        total += v * v
    good = len(values) - bad
    return {"count": len(values), "nonfinite": bad, "finite": bad == 0 and len(values) > 0, "max_abs": top,
            "rms": math.sqrt(total / good) if good else None, "all_zero": zero}


def distance(a: array, b: array) -> dict:
    """How far a is from b: relative L2 (to b), cosine, the largest single difference, the share of equal values."""
    if len(a) != len(b):
        return {"error": f"{len(a)} values against {len(b)}"}
    dd = na = nb = ab = 0.0
    largest = 0.0
    same = 0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            return {"error": "a value is not finite"}
        d = x - y
        dd += d * d
        na += x * x
        nb += y * y
        ab += x * y
        if abs(d) > largest:
            largest = abs(d)
        if x == y:
            same += 1
    return {"rel_l2": math.sqrt(dd / nb) if nb else None,
            "cosine": ab / math.sqrt(na * nb) if na and nb else None,
            "max_abs_diff": largest, "equal_fraction": same / len(a)}


# ---------------------------------------------------------------------------------------------------- the receipts
def load(path: Path) -> dict:
    receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    receipt["_path"] = str(path)
    return receipt


def digests(receipt: dict) -> dict:
    latents = receipt.get("latents") or {}
    return {s: (latents.get(s) or {}).get("sha256") for s in STAGES}


def find_latent(receipt: dict, stage: str, roots: list[Path]) -> Path | None:
    name = ((receipt.get("latents") or {}).get(stage) or {}).get("file")
    if not name:
        return None
    for root in roots:
        candidate = Path(name) if Path(name).is_absolute() else root / name
        if candidate.is_file():
            return candidate
    return None


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def median(values: list[float]) -> float | None:
    ordered = sorted(v for v in values if isinstance(v, (int, float)))
    if not ordered:
        return None
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def cpu_summary(receipt: dict) -> dict:
    stamp = ((receipt.get("conditions") or {}).get("cpu_load")) or {}
    windows = stamp.get("windows") or {}
    before, during = windows.get("before_dispatch") or {}, windows.get("during_job") or {}
    recorded = bool(not stamp.get("error") and windows and during.get("n"))
    return {"recorded": recorded, "error": stamp.get("error"),
            "before_mean_pct": before.get("mean_pct"), "before_max_pct": before.get("max_pct"),
            "during_mean_pct": during.get("mean_pct"), "during_max_pct": during.get("max_pct")}


def leg_summary(name: str, receipt: dict) -> dict:
    result = receipt.get("result") or {}
    vram = receipt.get("vram") or {}
    timing = receipt.get("timing") or {}
    steps = [s for s in (timing.get("step_times_s") or []) if isinstance(s, (int, float))]
    return {"leg": name, "receipt": receipt.get("_path"), "job_id": receipt.get("job_id"),
            "outcome": receipt.get("outcome"), "verdict": receipt.get("verdict"),
            "execution_mode": result.get("execution_mode") or receipt.get("execution_mode"),
            "latent_sha256": digests(receipt),
            "peak_dedicated_mb": vram.get("peak_dedicated_mb"), "peak_shared_spill_mb": vram.get("peak_shared_spill_mb"),
            "peak_shared_process_mb": vram.get("peak_shared_process_mb"), "cap_mb": vram.get("cap_mb"),
            "end_to_end_s": timing.get("end_to_end_s"), "step_times_s": steps,
            "step_median_excl_first_s": round(median(steps[1:]), 3) if len(steps) > 1 else None,
            "cpu_load": cpu_summary(receipt)}


def judge(receipts: dict, cap_mb: float, roots: list[Path]) -> tuple[list[tuple[str, bool, str]], dict]:
    """The checks, and the report. `receipts` maps baseline/control/adapter to a loaded receipt."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    base, ctrl, adpt = (receipts[k] for k in LEGS)
    report: dict = {"legs": {k: leg_summary(k, receipts[k]) for k in LEGS}}

    # 1. each job completed on the hybrid route; the engine's account of what rode
    for leg in LEGS:
        r = receipts[leg]
        mode = (r.get("result") or {}).get("execution_mode") or r.get("execution_mode")
        check(f"{leg}: completed on the hybrid route with the runner's own verdict PASS",
              r.get("outcome") == "job_completed" and r.get("verdict") == "PASS" and mode == "hybrid",
              f"outcome {r.get('outcome')!r}, verdict {r.get('verdict')!r}, execution_mode {mode!r}")

    def request_core(r: dict) -> dict:
        return {k: v for k, v in (r.get("request") or {}).items() if k != "loras"}

    same = request_core(base) == request_core(ctrl) == request_core(adpt) and bool(request_core(base))
    check("the three jobs are one workload (model, prompt, seed, steps, resolution, frames); only the adapter list differs",
          same, "" if same else json.dumps({k: request_core(receipts[k]) for k in LEGS}, default=str)[:400])

    def named(r: dict) -> list:
        return [(e.get("id"), e.get("weight")) for e in ((r.get("request") or {}).get("loras") or [])]

    base_named, ctrl_named, adpt_named = named(base), named(ctrl), named(adpt)
    adapter_id = adpt_named[0][0] if len(adpt_named) == 1 else None
    check("the requests name what the session meant: nothing / the adapter at weight 0 / the same adapter at weight 1",
          not base_named and adapter_id is not None and ctrl_named == [(adapter_id, 0.0)] and adpt_named == [(adapter_id, 1.0)],
          f"baseline {base_named} | control {ctrl_named} | adapter {adpt_named}")

    def applied_names(r: dict) -> list:
        feats = (r.get("result") or {}).get("features") or {}
        return [(g.get("name"), g.get("strength")) for g in (feats.get("loras_applied") or []) if isinstance(g, dict)]

    adapters_of = lambda r: [e for e in ((r.get("result") or {}).get("adapters") or []) if isinstance(e, dict)]  # noqa: E731
    entry = next((e for e in adapters_of(adpt) if e.get("name") == adapter_id), None)
    merge = ""
    if entry:
        merge = (f"modules {entry.get('modules')}, applied {entry.get('applied_modules')}, skipped {entry.get('skipped_modules')}, "
                 f"rank {entry.get('rank_min')}-{entry.get('rank_max')}")
        report["adapter_merge"] = {k: entry.get(k) for k in ("name", "strength", "applied", "modules", "applied_modules",
                                                             "skipped_modules", "rank_min", "rank_max")}
    count_ok = bool(entry) and all(isinstance(entry.get(k), int) for k in ("modules", "applied_modules")) \
        and entry["applied_modules"] > 0 and entry["applied_modules"] + (entry.get("skipped_modules") or 0) <= entry["modules"]
    check("adapter job: the engine says the adapter was attached at weight 1 and merged (applied modules above zero, counts add up)",
          adapter_id is not None and applied_names(adpt) == [(adapter_id, 1.0)] and bool(entry) and entry.get("applied") is True and count_ok,
          f"loras_applied {applied_names(adpt)} | {merge or 'no adapters[] entry'}")
    ctrl_entry = next((e for e in adapters_of(ctrl) if e.get("name") == adapter_id), None)
    check("control job: the adapter is named and checked, and the engine says it contributed nothing (not applied, not in loras_applied)",
          adapter_id is not None and not applied_names(ctrl) and (ctrl_entry is None or ctrl_entry.get("applied") is False),
          f"loras_applied {applied_names(ctrl)} | adapters[] {[(e.get('name'), e.get('applied')) for e in adapters_of(ctrl)]}")
    check("baseline job: no adapter attached, none reported",
          not applied_names(base) and not any(e.get("applied") for e in adapters_of(base)),
          f"loras_applied {applied_names(base)} | adapters[] {[(e.get('name'), e.get('applied')) for e in adapters_of(base)]}")
    routes = [(receipts[k].get("result") or {}).get("component_routes") for k in LEGS]
    check("the adapter did not move any component to another route (component_routes equal across the three jobs)",
          routes[0] is not None and routes[0] == routes[1] == routes[2], json.dumps(routes[2], default=str)[:300])

    # 2. digests: equal only at strength 0
    dg = {k: digests(receipts[k]) for k in LEGS}
    for stage in STAGES:
        have = all(dg[k][stage] for k in LEGS)
        check(f"strength 0: the control's {stage} latents are byte-identical to the adapter-less job's",
              have and dg["control"][stage] == dg["baseline"][stage],
              f"baseline {str(dg['baseline'][stage])[:16]} | control {str(dg['control'][stage])[:16]}")
    for stage in STAGES:
        have = all(dg[k][stage] for k in LEGS)
        check(f"strength 1: the adapter job's {stage} latents differ from the adapter-less job's",
              have and dg["adapter"][stage] != dg["baseline"][stage],
              f"baseline {str(dg['baseline'][stage])[:16]} | adapter {str(dg['adapter'][stage])[:16]}")

    # 3. the adapter job's latent files: present, the digests they were published under, finite, not all zero
    tensors: dict = {}
    for leg in ("baseline", "adapter"):
        for stage in STAGES:
            path = find_latent(receipts[leg], stage, roots)
            if path is None:
                tensors[(leg, stage)] = None
                continue
            try:
                tensors[(leg, stage)] = (path, *read_tensor(path))
            except (OSError, ValueError, KeyError, struct.error) as exc:
                tensors[(leg, stage)] = ("error", f"{type(exc).__name__}: {exc}")
    report["latents"] = {}
    for stage in STAGES:
        got = tensors[("adapter", stage)]
        if got is None:
            check(f"strength 1: the adapter job's {stage} latent file is there, matches its digest, is finite and not all zero", False,
                  f"no file {((adpt.get('latents') or {}).get(stage) or {}).get('file')!r} under {[str(r) for r in roots]}")
            continue
        if got[0] == "error":
            check(f"strength 1: the adapter job's {stage} latent file is there, matches its digest, is finite and not all zero", False, got[1])
            continue
        path, values, _entry = got
        stats = describe(values)
        recorded = dg["adapter"][stage]
        actual = sha256_of(path)
        report["latents"][stage] = {"file": str(path), "sha256": actual, **stats}
        check(f"strength 1: the adapter job's {stage} latent file matches the digest its receipt names",
              recorded == actual, f"receipt {str(recorded)[:16]} | file {actual[:16]}")
        check(f"strength 1: the adapter job's {stage} latents are finite and not all zero",
              stats["finite"] and not stats["all_zero"],
              f"{stats['count']} values, {stats['nonfinite']} not finite, max |x| {stats['max_abs']:.4g}, rms {stats['rms'] if stats['rms'] is None else round(stats['rms'], 4)}")
        other = tensors[("baseline", stage)]
        if other and other[0] != "error":
            report["latents"][stage]["against_baseline"] = distance(values, other[1])

    # 4. the job-level memory bar, every job
    for leg in LEGS:
        v = receipts[leg].get("vram") or {}
        peak, spill = v.get("peak_dedicated_mb"), v.get("peak_shared_spill_mb")
        cap = float(v.get("cap_mb") or cap_mb)
        check(f"{leg}: job-level peak dedicated memory is at or under the {cap_mb:.0f} MB cap and the judged shared spill is 0.0",
              isinstance(peak, (int, float)) and isinstance(spill, (int, float)) and peak <= min(cap, cap_mb) and spill == 0.0,
              f"peak dedicated {peak} MB (cap {cap:g}) | judged spill {spill} MB | raw process shared {v.get('peak_shared_process_mb')} MB")

    # 5. the machine's load, every job
    for leg in LEGS:
        c = cpu_summary(receipts[leg])
        check(f"{leg}: the machine's CPU load was recorded (msg-031)", c["recorded"],
              (f"before dispatch {c['before_mean_pct']}% mean / {c['before_max_pct']}% max | during the job {c['during_mean_pct']}% mean / "
               f"{c['during_max_pct']}% max") if c["recorded"] else f"not recorded: {c['error'] or 'no windows'}")
    return checks, report


# ---------------------------------------------------------------------------------------------------- the self-test
def _write_tensor(path: Path, values: list[float], shape: list[int], dtype: str = "F32") -> str:
    raw = array("f", values).tobytes()
    header = json.dumps({"latent": {"dtype": dtype, "shape": shape, "data_offsets": [0, len(raw)]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header).to_bytes(8, "little") + header + raw)
    return sha256_of(path)


def _synthetic(root: Path) -> dict[str, dict]:
    """Three receipts shaped like the runner's, with real latent files under root/outputs/jobs/."""
    request = {"model_id": "m", "prompt": "p", "seed": 424242, "steps": 8, "resolution": "640x384", "frames": 17}
    base_values = {"stage1": [0.1 * ((i % 7) - 3) for i in range(24)], "stage2": [0.05 * ((i % 5) - 2) for i in range(96)]}
    shapes = {"stage1": [2, 3, 2, 2], "stage2": [2, 3, 4, 4]}
    out: dict[str, dict] = {}
    for leg, weight in (("baseline", None), ("control", 0.0), ("adapter", 1.0)):
        latents = {}
        for stage in STAGES:
            values = list(base_values[stage])
            if leg == "adapter":
                values = [v * 1.5 + 0.01 for v in values]
            file = Path("outputs") / "jobs" / f"job_{leg}" / f"latent_{stage}.safetensors"
            digest = _write_tensor(root / file, values, shapes[stage])
            latents[stage] = {"file": str(file), "sha256": digest, "bytes": (root / file).stat().st_size, "dtype": "F32", "shape": shapes[stage]}
        features = {"loras_applied": [{"name": "adapter.safetensors", "strength": 1.0}] if leg == "adapter" else []}
        adapters = ([] if leg == "baseline" else
                    [{"name": "adapter.safetensors", "strength": weight, "applied": weight != 0.0, "modules": 1660,
                      "applied_modules": 1660 if weight else 0, "skipped_modules": 0, "rank_min": 384, "rank_max": 384}])
        out[leg] = {"receipt": "zethus.generation-proof/v1", "job_id": f"job_{leg}", "outcome": "job_completed", "verdict": "PASS",
                    "request": dict(request, **({"loras": [{"id": "adapter.safetensors", "weight": weight}]} if weight is not None else {})),
                    "result": {"execution_mode": "hybrid", "component_routes": {"text_encoder": "legacy", "transformer": "native"},
                               "features": features, "adapters": adapters},
                    "latents": latents,
                    "vram": {"cap_mb": 20876.0, "peak_dedicated_mb": 9000.0, "peak_shared_spill_mb": 0.0, "peak_shared_process_mb": 93.4},
                    "timing": {"end_to_end_s": 100.0, "step_times_s": [12.0, 9.0, 9.1, 9.0]},
                    "conditions": {"cpu_load": {"schema": "zethus.cpu_load/1", "windows": {
                        "before_dispatch": {"n": 5, "mean_pct": 4.0, "max_pct": 9.0}, "during_job": {"n": 90, "mean_pct": 11.0, "max_pct": 30.0}}}}}
    return out


def ps_parse_errors(path: Path) -> list[str] | None:
    """What PowerShell's own parser says about a script, one string per error ([] = it parses); None when no PowerShell is
    installed. The session's scripts run only under a lease, so a syntax slip would otherwise be found at the card, and
    a landing's probes never execute them."""
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        return None
    code = ("$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile($env:ZT_PS_PATH, [ref]$null, [ref]$e); "
            "if ($e) { $e | ForEach-Object { $_.ToString() }; exit 1 }")
    proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", code], env=dict(os.environ, ZT_PS_PATH=str(path)),
                          capture_output=True, text=True, timeout=120)
    return [] if proc.returncode == 0 else [ln for ln in proc.stdout.splitlines() if ln.strip()] or [f"exit {proc.returncode}"]


def self_test() -> int:
    import copy
    failures = 0
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        root = Path(tmp)
        clean = _synthetic(root)

        def run(receipts: dict, label: str, expect_fail: str | None) -> None:
            nonlocal failures
            checks, _report = judge(receipts, DEFAULT_CAP_MB, [root])
            failed = [n for n, ok, _d in checks if not ok]
            if expect_fail is None:
                good = not failed
            else:
                good = any(expect_fail in n for n in failed)
            print(f"  [{'PASS' if good else 'FAIL'}] {label}" + ("" if good else f"  -- failed checks: {failed}"))
            failures += 0 if good else 1

        run(clean, "a clean set passes every check", None)

        m = copy.deepcopy(clean)
        m["control"]["latents"]["stage1"]["sha256"] = "0" * 64
        run(m, "a control whose stage-1 digest differs from the baseline's is caught", "control's stage1 latents are byte-identical")

        m = copy.deepcopy(clean)
        m["adapter"]["latents"]["stage2"] = dict(m["baseline"]["latents"]["stage2"])
        run(m, "an adapter job whose stage-2 digest equals the baseline's is caught", "adapter job's stage2 latents differ")

        m = copy.deepcopy(clean)
        _write_tensor(root / m["adapter"]["latents"]["stage1"]["file"], [float("nan")] + [0.1] * 23, [2, 3, 2, 2])
        run(m, "NaN in the adapter job's latents is caught (and the digest no longer matches)", "stage1 latents are finite")

        m = copy.deepcopy(clean)
        _write_tensor(root / m["adapter"]["latents"]["stage1"]["file"], [0.0] * 24, [2, 3, 2, 2])
        run(m, "an all-zero adapter latent is caught", "stage1 latents are finite and not all zero")
        clean = _synthetic(root)                                      # the files above were overwritten: write them again

        m = copy.deepcopy(clean)
        (root / m["adapter"]["latents"]["stage2"]["file"]).unlink()
        run(m, "a latent file that is gone is caught", "stage2 latent file is there")
        clean = _synthetic(root)

        m = copy.deepcopy(clean)
        m["adapter"]["vram"]["peak_dedicated_mb"] = 22000.0
        run(m, "a peak above the cap is caught", "adapter: job-level peak")

        m = copy.deepcopy(clean)
        m["control"]["vram"]["peak_shared_spill_mb"] = 12.5
        run(m, "a judged spill above zero is caught", "control: job-level peak")

        m = copy.deepcopy(clean)
        m["baseline"]["conditions"]["cpu_load"] = {"schema": "zethus.cpu_load/1", "error": "the sampler did not start"}
        run(m, "a missing CPU stamp is caught", "baseline: the machine's CPU load was recorded")

        m = copy.deepcopy(clean)
        m["adapter"]["result"]["adapters"][0]["applied"] = False
        run(m, "an adapter the engine says it did not apply is caught", "adapter job: the engine says")

        m = copy.deepcopy(clean)
        m["control"]["result"]["features"]["loras_applied"] = [{"name": "adapter.safetensors", "strength": 0.0}]
        run(m, "a weight-0 adapter reported as attached is caught", "control job:")

        m = copy.deepcopy(clean)
        m["adapter"]["result"]["execution_mode"] = "legacy"
        run(m, "a job that fell back to the legacy route is caught", "adapter: completed on the hybrid route")

        m = copy.deepcopy(clean)
        m["control"]["request"]["seed"] = 7
        run(m, "a control that is not the same workload is caught", "the three jobs are one workload")

        m = copy.deepcopy(clean)
        m["adapter"]["request"]["loras"] = [{"id": "adapter.safetensors", "weight": 0.5}]
        run(m, "an adapter job at the wrong weight is caught", "the requests name what the session meant")

        m = copy.deepcopy(clean)
        m["adapter"]["result"]["component_routes"] = {"text_encoder": "legacy", "transformer": "legacy"}
        run(m, "an adapter job that moved a component to another route is caught", "did not move any component")

        m = copy.deepcopy(clean)
        m["adapter"]["verdict"] = "FAIL"
        run(m, "a receipt the runner itself failed is caught", "adapter: completed on the hybrid route")

        # reading: F16 and BF16 files read as the values they hold
        probe = [0.5, -1.0, 2.0, 0.25]
        for dtype, packed in (("F16", struct.pack("<4e", *probe)), ("BF16", b"".join(struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0])[2:] for v in probe))):
            header = json.dumps({"x": {"dtype": dtype, "shape": [4], "data_offsets": [0, len(packed)]}}).encode()
            path = root / f"{dtype}.safetensors"
            path.write_bytes(len(header).to_bytes(8, "little") + header + packed)
            values, _ = read_tensor(path)
            good = list(values) == probe
            print(f"  [{'PASS' if good else 'FAIL'}] a {dtype} tensor reads back as the values it holds")
            failures += 0 if good else 1

        # the session's own scripts: they parse, and the parse check itself is not a rubber stamp (a script with a slip is caught)
        slip = root / "slip.ps1"
        slip.write_text("param([string]$Tag)\nif ($Tag -eq 'x' {\n  Write-Host 'unclosed'\n}\n", encoding="utf-8")
        found = ps_parse_errors(slip)
        if found is None:
            print("  [SKIP] the session's PowerShell scripts parse (no PowerShell on this machine)")
        else:
            good = bool(found)
            print(f"  [{'PASS' if good else 'FAIL'}] a script with a syntax slip is caught by the parse check")
            failures += 0 if good else 1
            for script in ("adapter_session.ps1", "door.ps1"):
                errors = ps_parse_errors(Path(__file__).resolve().parent / script)
                good = errors == []
                print(f"  [{'PASS' if good else 'FAIL'}] {script} parses under PowerShell's own parser" + ("" if good else f"  -- {errors[:3]}"))
                failures += 0 if good else 1
    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------------- the command
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline", type=Path, help="receipt of the adapter-less job")
    ap.add_argument("--control", type=Path, help="receipt of the strength-0 control")
    ap.add_argument("--adapter", type=Path, help="receipt of the job with the adapter at strength 1")
    ap.add_argument("--cap-mb", type=float, default=DEFAULT_CAP_MB, help="the job-level dedicated-memory cap (default %(default)s)")
    ap.add_argument("--root", type=Path, action="append", default=[], help="a directory the receipts' relative latent paths resolve under (default: the receipts' own tree, then this repository)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_z205_adapter_check.json")
    ap.add_argument("--self-test", action="store_true", help="synthetic receipts: the clean set passes, each fault is caught")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not (args.baseline and args.control and args.adapter):
        ap.error("--baseline, --control and --adapter are all needed (or --self-test)")
    receipts = {"baseline": load(args.baseline), "control": load(args.control), "adapter": load(args.adapter)}
    roots = list(args.root) + [Path(args.adapter).resolve().parents[2], ROOT]
    checks, report = judge(receipts, args.cap_mb, roots)
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print()
    for leg in LEGS:
        s = report["legs"][leg]
        print(f"  {leg:8s} job {s['job_id']} | end-to-end {s['end_to_end_s']} s | steps {s['step_times_s']} | median after the first {s['step_median_excl_first_s']} s | "
              f"peak dedicated {s['peak_dedicated_mb']} MB | digests {str((s['latent_sha256'] or {}).get('stage1'))[:12]} / {str((s['latent_sha256'] or {}).get('stage2'))[:12]}")
    for stage, info in (report.get("latents") or {}).items():
        d = info.get("against_baseline") or {}
        if d and "error" not in d:
            print(f"  {stage}: the adapter moved the latents by {d['rel_l2']:.4g} (relative L2 to the adapter-less job's), cosine {d['cosine']:.4f}, "
                  f"largest single change {d['max_abs_diff']:.4g}, {d['equal_fraction'] * 100:.2f}% of the values unchanged")
    ok = all(ok for _n, ok, _d in checks)
    report.update({"schema": "zethus.adapter-check/1", "created": datetime.now().isoformat(timespec="seconds"), "cap_mb": args.cap_mb,
                   "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks], "verdict": "PASS" if ok else "FAIL",
                   "receipts": {k: str(v["_path"]) for k, v in receipts.items()}})
    if not args.no_receipt:
        out = ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_z205_adapter_check_{report['verdict'].lower()}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {report['verdict']}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
