"""Attribute a generation receipt's end-to-end time to the layer that spent it (Z-195).

CPU-only. Reads `zethus.generation-proof/v1` receipts written by `run_generation_test.py` and splits each
end-to-end time using only stamps the receipt itself carries:

    end_to_end_s = dispatch_s + worker_wall_s + post_s
        dispatch_s     POST /generate -> job_started   (gateway handler + worker pick-up; timing.dispatch_to_started_s)
        worker_wall_s  job_started -> terminal event   (the worker's own clock; timing.worker_wall_s)
        post_s         terminal event -> harness stop  (whatever is left)
    worker_wall_s = prestage_s + core_s + worker_other_s
        prestage_s     the Python text pre-stage       (result.prestage_breakdown.total_ms; absent before Z-112 item 4)
        core_s         the native core's own total     (result.timing.total_ms)
        worker_other_s the rest of the worker's job    (handoff, result merge, flush, release)

With two or more receipts the first (or --baseline) is the reference and every other receipt is compared against
it, component by component, as a share of the end-to-end change. A receipt that predates the pre-stage breakdown
cannot split `prestage_s` from `worker_other_s`; the tool then says so and, only when the other side of the
comparison has the breakdown, shows the split under the stated assumption (the worker's other time is the same
on both sides) - an assumption is printed as one, never as a measurement.

It also reports what decides whether a receipt may be quoted: the staged-text cache state (a hit skips the encoder,
so its end-to-end is not a cold run's), the recorded machine CPU load (msg-031: a step-time receipt without it is
not quotable; a stamp counts only when it measured the machine before the dispatch and during the job, see
cpu_load.recorded), the latent digests and the clip's bytes.

    python tools/ops/attribute_e2e.py RECEIPT [RECEIPT ...] [--baseline RECEIPT] [--json OUT] [--require-cpu-load]

Exit 0 normally; 1 when --require-cpu-load is given and a receipt lacks the CPU-load condition; 2 on unreadable input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpu_load import recorded as cpu_recorded  # noqa: E402  (one definition of "the CPU load was recorded", Z-200)


def _num(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _digests(obj, out: list) -> None:
    if isinstance(obj, dict):
        for value in obj.values():
            _digests(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _digests(value, out)
    elif isinstance(obj, str) and len(obj) == 64 and all(c in "0123456789abcdef" for c in obj):
        out.append(obj)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cpu_pair(cpu):
    """(mean machine CPU % before dispatch, during the job) from a recorded zethus.cpu_load/1 stamp, else None."""
    if not cpu_recorded(cpu):
        return None
    windows = cpu["windows"]
    return [windows["before_dispatch"]["mean_pct"], windows["during_job"]["mean_pct"]]


def decompose(receipt: dict) -> dict:
    """The attribution of one receipt. Components that the receipt does not carry are None, never guessed."""
    timing = receipt.get("timing") or {}
    result = receipt.get("result") or {}
    result_timing = result.get("timing") or {}
    breakdown = result.get("prestage_breakdown") or {}
    e2e = _num(timing.get("end_to_end_s"))
    dispatch = _num(timing.get("dispatch_to_started_s"))
    worker_wall = _num(timing.get("worker_wall_s"))
    core_ms = _num(result_timing.get("total_ms"))
    if core_ms is None:
        core_ms = _num(timing.get("total_ms"))
    core = None if core_ms is None else core_ms / 1000.0
    prestage_ms = _num(breakdown.get("total_ms"))
    prestage = None if prestage_ms is None else prestage_ms / 1000.0
    post = None if None in (e2e, dispatch, worker_wall) else e2e - dispatch - worker_wall
    other = None if None in (worker_wall, core, prestage) else worker_wall - core - prestage
    prestage_plus_other = None if None in (worker_wall, core) else worker_wall - core
    steps = [s for s in (timing.get("step_times_s") or []) if isinstance(s, (int, float))]
    later = steps[1:]
    cache = (result.get("staging") or {}).get("text_cache")
    conditions = receipt.get("conditions")
    cpu = conditions.get("cpu_load") if isinstance(conditions, dict) else None
    digests: list = []
    _digests(receipt.get("latents") or result.get("latents"), digests)
    return {
        "created": receipt.get("created"),
        "job_id": receipt.get("job_id"),
        "end_to_end_s": e2e,
        "dispatch_s": dispatch,
        "worker_wall_s": worker_wall,
        "core_s": core,
        "prestage_s": prestage,
        "worker_other_s": other,
        "prestage_plus_other_s": prestage_plus_other,
        "post_s": post,
        "outside_core_s": None if None in (e2e, core) else e2e - core,
        "text_cache": cache,
        "prestage_breakdown": breakdown or None,
        "steps": {"n": len(steps), "first_s": steps[0] if steps else None,
                  "median_later_s": statistics.median(later) if later else None,
                  "cv_later_pct": (statistics.pstdev(later) / statistics.mean(later) * 100.0) if len(later) > 1 else None,
                  "min_later_s": min(later) if later else None, "max_later_s": max(later) if later else None},
        "peak_dedicated_mb": _num((receipt.get("vram") or {}).get("peak_dedicated_mb")),
        "cpu_load": cpu,
        "step_times_quotable": cpu_recorded(cpu),
        "cpu_before_during_pct": _cpu_pair(cpu),
        "latent_digests": sorted(set(digests)),
        "media": receipt.get("media"),
    }


def compare(base: dict, other: dict) -> dict:
    """Component deltas (other - base) and their share of the end-to-end change."""
    keys = ("dispatch_s", "core_s", "post_s")
    delta: dict = {"end_to_end_s": None, "components": {}, "assumption": None}
    if base["end_to_end_s"] is None or other["end_to_end_s"] is None:
        return delta
    total = other["end_to_end_s"] - base["end_to_end_s"]
    delta["end_to_end_s"] = total
    comps: dict = {}
    for key in keys:
        if base[key] is not None and other[key] is not None:
            comps[key] = other[key] - base[key]
    if base["prestage_plus_other_s"] is not None and other["prestage_plus_other_s"] is not None:
        comps["prestage_plus_other_s"] = other["prestage_plus_other_s"] - base["prestage_plus_other_s"]
        if other["prestage_s"] is not None and other["worker_other_s"] is not None and base["prestage_s"] is None:
            # the baseline predates the breakdown: split its (prestage + other) by assuming its worker_other is the
            # other side's. Stated, not measured.
            assumed_other = other["worker_other_s"]
            base_prestage = base["prestage_plus_other_s"] - assumed_other
            comps["prestage_s"] = other["prestage_s"] - base_prestage
            comps["worker_other_s"] = 0.0
            delta["assumption"] = (f"baseline predates prestage_breakdown: its worker_other_s is ASSUMED equal to the "
                                   f"comparison receipt's ({assumed_other:.2f} s), which puts the baseline's Python "
                                   f"pre-stage at {base_prestage:.2f} s")
        elif other["prestage_s"] is not None and base["prestage_s"] is not None:
            comps["prestage_s"] = other["prestage_s"] - base["prestage_s"]
            comps["worker_other_s"] = other["worker_other_s"] - base["worker_other_s"]
    delta["components"] = comps
    delta["shares_pct"] = {k: (v / total * 100.0 if total else None) for k, v in comps.items()}
    return delta


def _fmt(value, spec="{:.2f}", missing="  n/a"):
    return missing if value is None else spec.format(value)


def render(labelled: list[tuple[str, dict]], deltas: list[tuple[str, dict]], base_label: str = "baseline") -> str:
    lines = []
    head = f"{'':28s}" + "".join(f"{label[:17]:>18s}" for label, _ in labelled)
    lines.append(head)
    rows = [("end-to-end (s)", "end_to_end_s"), ("  dispatch -> job_started", "dispatch_s"),
            ("  worker wall", "worker_wall_s"), ("    python pre-stage", "prestage_s"),
            ("    core total", "core_s"), ("    worker other", "worker_other_s"),
            ("    (pre-stage + other)", "prestage_plus_other_s"), ("  terminal -> stop", "post_s"),
            ("outside the core (s)", "outside_core_s")]
    for title, key in rows:
        lines.append(f"{title:28s}" + "".join(f"{_fmt(d[key]):>18s}" for _, d in labelled))
    lines.append(f"{'text cache':28s}" + "".join(
        f"{('hit' if (d['text_cache'] or {}).get('hit') else 'miss') if d['text_cache'] else 'no field':>18s}" for _, d in labelled))
    lines.append(f"{'steps (median later, s)':28s}" + "".join(f"{_fmt(d['steps']['median_later_s'], '{:.3f}'):>18s}" for _, d in labelled))
    lines.append(f"{'steps 2..n CV (%)':28s}" + "".join(f"{_fmt(d['steps']['cv_later_pct'], '{:.1f}'):>18s}" for _, d in labelled))
    lines.append(f"{'peak dedicated (MB)':28s}" + "".join(f"{_fmt(d['peak_dedicated_mb'], '{:.1f}'):>18s}" for _, d in labelled))
    lines.append(f"{'CPU load recorded':28s}" + "".join(f"{'yes' if d['step_times_quotable'] else 'NO':>18s}" for _, d in labelled))
    lines.append(f"{'machine CPU before/during %':28s}" + "".join(
        f"{('%.1f / %.1f' % tuple(d['cpu_before_during_pct'])) if d['cpu_before_during_pct'] else '-':>18s}" for _, d in labelled))
    for label, delta in deltas:
        lines.append("")
        total = delta["end_to_end_s"]
        lines.append(f"{base_label} -> {label}: end-to-end {_fmt(total, '{:+.2f}')} s")
        for key, value in delta["components"].items():
            share = (delta.get("shares_pct") or {}).get(key)
            lines.append(f"    {key:24s} {value:+8.2f} s   {_fmt(share, '{:6.1f}')} % of the change")
        if delta.get("assumption"):
            lines.append(f"    ASSUMPTION: {delta['assumption']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("receipts", nargs="+", help="run_generation_test.py receipts (zethus.generation-proof/v1)")
    parser.add_argument("--baseline", help="the reference receipt (default: the first one)")
    parser.add_argument("--json", help="write the attribution as JSON to this path")
    parser.add_argument("--require-cpu-load", action="store_true",
                        help="exit 1 when a receipt carries no CPU-load condition (msg-031: not quotable for step times)")
    args = parser.parse_args()

    labelled: list[tuple[str, dict]] = []
    for path in [Path(p) for p in args.receipts]:
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"cannot read {path}: {exc}", file=sys.stderr)
            return 2
        entry = decompose(receipt)
        entry["file"] = str(path)
        job = (receipt.get("job_id") or "")
        clip = ROOT / "outputs" / "videos" / f"{job}.mp4"
        entry["clip_sha256"] = _sha256(clip) if job and clip.is_file() else None
        entry["clip_bytes"] = clip.stat().st_size if job and clip.is_file() else None
        labelled.append((path.name.split("_", 1)[0][-13:], entry))

    base = labelled[0][1]
    if args.baseline:
        base = next((e for _, e in labelled if Path(e["file"]).name == Path(args.baseline).name), None)
        if base is None:
            print(f"--baseline {args.baseline} is not among the receipts given", file=sys.stderr)
            return 2
    base_label = next(label for label, e in labelled if e is base)
    deltas = [(label, compare(base, entry)) for label, entry in labelled if entry is not base]
    print(render(labelled, deltas, base_label))

    digest_sets = {tuple(e["latent_digests"]) for _, e in labelled if e["latent_digests"]}
    clips = {e["clip_sha256"] for _, e in labelled if e["clip_sha256"]}
    print("\nlatent digests: " + ("identical in every receipt that carries them" if len(digest_sets) <= 1
                                   else f"DIFFER ({len(digest_sets)} distinct sets)"))
    print("clip bytes: " + ("identical" if len(clips) <= 1 else f"DIFFER ({len(clips)} distinct files)")
          + f" across {sum(1 for _, e in labelled if e['clip_sha256'])} clip(s) on disk")
    missing = [label for label, e in labelled if not e["step_times_quotable"]]
    if missing:
        print("NOT QUOTABLE FOR STEP TIMES (no CPU-load condition recorded, msg-031): " + ", ".join(missing))

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"schema": "zethus.e2e_attribution/1", "receipts": [e for _, e in labelled],
             "comparisons": [{"baseline": base_label, "against": label, **delta} for label, delta in deltas]}, indent=2, default=str), encoding="utf-8")
        print(f"attribution written to {args.json}")
    return 1 if (args.require_cpu_load and missing) else 0


if __name__ == "__main__":
    sys.exit(main())
