"""Z-423 (ZCode-1): what the G3, G4, G6 and G10 judges share. No gate id, so the registry skips this module.

A judge here reads fields of receipts written at or after the freeze (ctx.w4_receipts()); it prints, for each
criterion, the bar, the value it read and the receipt's name; it never counts a file name as evidence. The list of
legs a gate expects is read from the W4 manifest (``Temp/gpu_manifests/proof_w4.json``, the runner's own list), the
set of runnable families from the census receipt, the speed bars from ``tools/baselines/*.json``.

What a judge needs that a receipt does not carry (the picture's variance, the first frame against the conditioning
image) it measures from the clip the receipt names (``media_measure``). A criterion whose value cannot be read is
NO RECEIPT with the field named, never GREEN and never silently skipped.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .context import Criterion, GateContext, GateResult, Receipt, compute_gate_verdict

GENERATION_SCHEMA = "zethus.generation-proof/v1"
CENSUS_SCHEMA = "zethus.census-receipt/1"
MANIFEST_SCHEMA = "zethus.proof-manifest/1"
WALL_FACTOR_ANCHOR = 3.0            # plan G3: wall at or under three times the anchor
SPEED_FACTOR_RECEIPT = 1.10         # plan G10: within 10 percent of its own earlier receipt
DURATION_TOL_S = 0.05               # plan G3: duration equals frames over fps within 0.05 s
AUDIO_FAMILY_PREFIXES = ("ltx", "h3")   # plan G3: audio present for the LTX and H3 families

NR, RED, GREEN = "NO RECEIPT", "RED", "GREEN"


# ---------------------------------------------------------------------------------------------------- small readers
def rget(data: Any, dotted: str, default=None):
    cur = data
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def fmt(x) -> str:
    if x is None:
        return "absent"
    if isinstance(x, float):
        return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"
    return str(x)


def crit(name, bar, value, ok, receipt=None, detail="") -> Criterion:
    """ok True -> GREEN, False -> RED, None -> NO RECEIPT (the value could not be read)."""
    return Criterion(name=name, bar=bar, value=None if value is None else str(value),
                     verdict=GREEN if ok is True else RED if ok is False else NR,
                     receipt=receipt, detail=detail)


def missing(name, bar, why) -> Criterion:
    return Criterion(name=name, bar=bar, value=None, verdict=NR, receipt=None, detail=why)


def result(gate, name, priority, criteria, headline) -> dict:
    verdict = compute_gate_verdict(criteria)
    reds = [c for c in criteria if c.verdict == RED]
    nrs = [c for c in criteria if c.verdict == NR]
    bits = [f"{gate} {verdict}: {headline}"]
    if reds:
        bits.append("RED: " + "; ".join(f"{c.name} ({c.value} against {c.bar}; {c.receipt})" for c in reds[:6])
                    + (f"; and {len(reds) - 6} more" if len(reds) > 6 else ""))
    if nrs:
        bits.append("NO RECEIPT: " + "; ".join(f"{c.name}" for c in nrs[:8])
                    + (f"; and {len(nrs) - 8} more" if len(nrs) > 8 else ""))
    receipts = sorted({c.receipt for c in criteria if c.receipt})
    return GateResult(gate=gate, name=name, priority=priority, verdict=verdict,
                      criteria=[c.to_dict() for c in criteria], detail=" | ".join(bits),
                      receipt=receipts[-1] if receipts else None).to_dict()


# ---------------------------------------------------------------------------------------------------- inputs
def load_manifest(ctx: GateContext) -> dict | None:
    """The W4 manifest: a receipt-shaped item in the context (fixtures), else the runner's file."""
    for r in ctx.receipts:
        if r.schema == MANIFEST_SCHEMA:
            return r.data
    cands = []
    env = os.environ.get("ZETHUS_PROOF_MANIFEST")
    if env:
        cands.append(Path(env))
    cands.append(Path(ctx.shared_root) / "Temp" / "gpu_manifests" / "proof_w4.json")
    for p in cands:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("jobs"):
                return d
        except Exception:
            continue
    return None


def load_baseline(ctx: GateContext, workload: str) -> dict | None:
    d = Path(ctx.shared_root) / "tools" / "baselines"
    for p in sorted(d.glob("*.json")):
        try:
            b = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(b, dict) and b.get("workload") == workload:
            return b
    return None


def baselines(ctx: GateContext) -> list[dict]:
    out = []
    for p in sorted((Path(ctx.shared_root) / "tools" / "baselines").glob("*short.json")):
        try:
            b = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(b, dict) and b.get("family"):
            out.append(b)
    return out


def census_models(r: Receipt) -> list | None:
    """The model list a census-shaped receipt saved: ``responses['/api/v1/models...'].body.models``. None when it holds none."""
    resp = r.data.get("responses")
    if isinstance(resp, dict):
        for k, v in resp.items():
            if str(k).startswith("/api/v1/models") and isinstance(rget(v, "body.models"), list):
                return rget(v, "body.models")
    return None


def latest_census(ctx: GateContext) -> Receipt | None:
    """The newest counted census receipt that holds the model list. Chosen by CONTENT, never by ``name``: the name is the leg's own
    label ('w4_g2_census', as 'w1b1_census' and 'w3d_limits'), and a limits-only receipt of the same schema carries no models.
    (Argon 08:25: the first version required name == 'census', so the real receipt read 'families unknown'.)"""
    c = [r for r in ctx.w4_receipts() if r.schema == CENSUS_SCHEMA and census_models(r) is not None]
    return max(c, key=lambda r: r.timestamp) if c else None


def runnable_families(census: Receipt) -> set[str] | None:
    """Families the census calls runnable: a runnable model that is a checkpoint, by its engine_family."""
    models = census_models(census)
    if not isinstance(models, list):
        return None
    return {m["engine_family"] for m in models
            if isinstance(m, dict) and m.get("runnable") and m.get("role") == "checkpoint" and m.get("engine_family")}


def generation_receipts(ctx: GateContext, counted: bool = True) -> list[Receipt]:
    pool = ctx.w4_receipts() if counted else ctx.receipts
    return [r for r in pool if r.schema == GENERATION_SCHEMA and not r.is_diagnostic]   # Z-486 A: a diagnostic leg is no anchor either


# ---------------------------------------------------------------------------------------------------- matching a leg
COND_KEYS = ("image_b64", "image_end_b64", "guide_mode", "guide_frames")


def job_conditioning(job_request: dict) -> dict:
    return {"image_b64": bool(job_request.get("image_path") or job_request.get("image_b64")),
            "image_end_b64": bool(job_request.get("image_end_path") or job_request.get("image_end_b64")),
            "guide": bool(job_request.get("guide_mode") or job_request.get("guide_frames"))}


def receipt_conditioning(data: dict) -> dict:
    rq = data.get("request") or {}
    return {"image_b64": bool(rq.get("image_b64")), "image_end_b64": bool(rq.get("image_end_b64")),
            "guide": bool(rq.get("guide_mode") or rq.get("guide_frames"))}


def match_leg(ctx: GateContext, job_request: dict) -> list[Receipt]:
    """Counted generation receipts for a manifest request, by fields: model, frames, size, steps, conditioning."""
    want_c = job_conditioning(job_request)
    out = []
    overrides = override_job_ids(ctx)
    for r in generation_receipts(ctx):
        if "cancel" in r.data:                      # a cancel leg (G8) carries a cancel block; its job is not the sweep's
            continue
        if r.data.get("job_id") in overrides:       # a G9 leg that followed a settings PUT has the sweep leg's body but runs under the owner's override (Z-434)
            continue
        rq = r.data.get("request") or {}
        if rq.get("model_id") != job_request.get("model_id"):
            continue
        if rq.get("frames") != job_request.get("frames"):
            continue
        if rq.get("resolution") != job_request.get("resolution"):
            continue
        if job_request.get("steps") is not None and rq.get("steps") != job_request.get("steps"):
            continue
        if receipt_conditioning(r.data) != want_c:
            continue
        out.append(r)
    out.sort(key=lambda r: r.timestamp)
    return out


def receipt_family(data: dict, job: dict | None = None) -> str | None:
    return rget(data, "result.family") or (job or {}).get("family")


def served_shape(data: dict) -> str | None:
    w, h = rget(data, "result.width_out") or rget(data, "result.width"), rget(data, "result.height_out") or rget(data, "result.height")
    f = rget(data, "result.frames")
    return f"{w}x{h}x{f}" if w and h and f is not None else None


def wall_s(data: dict) -> float | None:
    return num(rget(data, "timing.end_to_end_s"))


def dispatch_s(data: dict) -> float:
    """``timing.dispatch_to_started_s``: the time from the POST to job_started. It is ~0.1 s on a warm worker and 14 s when the
    pre-job recycle (Z-412) put a fresh worker in front of the job. 0.0 when the receipt does not carry it."""
    v = num(rget(data, "timing.dispatch_to_started_s"))
    return v if v is not None and v > 0 else 0.0


def job_s(data: dict) -> float | None:
    """The job's own wall: ``end_to_end_s - dispatch_to_started_s``, the time from job_started (plan B19g, Argon 08:10). G10 compares
    this on both sides, so a designed pre-job recycle in front of a job is reported beside it and never counted as the job being slow."""
    e2e = wall_s(data)
    if e2e is None:
        return None
    d = dispatch_s(data)
    return e2e - d if 0.0 <= d < e2e else e2e


def recycled_prejob(data: dict) -> bool:
    return (num(rget(data, "event_counts.worker_recycled_prejob")) or 0) >= 1


def converged_step_s(data: dict) -> float | None:
    """The last denoise step's time: the converged sample the baselines read (h3_cell_check: steps[-1])."""
    steps = rget(data, "timing.denoise_step_times_s")
    if not isinstance(steps, list):
        steps = rget(data, "timing.step_times_s")
    if isinstance(steps, list):
        vals = [num(s) for s in steps if num(s) is not None]
        if vals:
            return vals[-1]
    return None


COLD_FIRST_STEP_RATIO = 8.0     # Argon 08:36: a leg is cold when its first denoise step is at least this times the median of the steps after it


def warmth(data: dict) -> tuple[str | None, float | None, float | None]:
    """(class, first denoise step in s, first step over the median of the rest). The class is 'cold' when the first denoise step is at
    least 8 times the median of the steps after it (kernel warm-up on a fresh worker: 16.97 s against 0.5 s steps, ratio 34), else 'warm'
    (a second job on the same worker: 2.0 s, ratio 3.9). (None, None, None) when the receipt carries no usable step times: its warmth is
    unreadable and G10 keeps its old rule for it. Not read from dispatch_to_started_s or worker_recycled_prejob: a cold job had a
    dispatch of 0.18 s (the 04:52 receipt).

    The steps are read from ``timing.raw_denoise_step_times_ms`` when the receipt carries them (Argon B19q(65), 09:56): the legacy
    receipts' ``denoise_step_times_s`` and ``step_times_s`` are running means (w1b1: 32.43, 17.31, 12.28 ... over raw 32.43, 2.19,
    2.21 s), which flatten a cold first step to a ratio of 4.7 and read it warm; the raw list reads it 14.4, cold. A receipt without
    the raw list falls back to ``denoise_step_times_s``, then ``step_times_s``, as before."""
    raw = rget(data, "timing.raw_denoise_step_times_ms")
    vals = [num(s) / 1000.0 for s in raw if num(s) is not None] if isinstance(raw, list) else []
    if len(vals) < 3:
        steps = rget(data, "timing.denoise_step_times_s")
        if not isinstance(steps, list):
            steps = rget(data, "timing.step_times_s")
        vals = [num(s) for s in steps if num(s) is not None] if isinstance(steps, list) else []
    if len(vals) < 3:
        return None, None, None
    rest = sorted(vals[1:])
    mid = len(rest) // 2
    median = rest[mid] if len(rest) % 2 else (rest[mid - 1] + rest[mid]) / 2
    if median <= 0:
        return None, None, None
    ratio = vals[0] / median
    return ("cold" if ratio >= COLD_FIRST_STEP_RATIO else "warm"), vals[0], ratio


def earlier_measurements(ctx: GateContext, data: dict, before_ts: float, floor_ts: float = 0.0) -> list[Receipt]:
    """Every PASS generation receipt (any date, counted or not) of the same model, shape, route and conditioning older than
    ``before_ts`` that has a wall, oldest first."""
    rq = data.get("request") or {}
    mode = rget(data, "result.execution_mode") or data.get("execution_mode")
    overrides = override_job_ids(ctx)
    recovery = recovery_job_ids(ctx)
    cands = []
    for r in generation_receipts(ctx, counted=False):
        q = r.data.get("request") or {}
        if r.timestamp >= before_ts or r.timestamp < floor_ts or str(r.data.get("verdict")).upper() != "PASS" or "cancel" in r.data:
            continue
        if r.data.get("job_id") in overrides:           # a leg run under an owner override is no anchor (Argon 08:25)
            continue
        if r.data.get("job_id") in recovery:            # a recovery job after a cancel is no anchor (Argon B19q(65))
            continue
        if (q.get("model_id"), q.get("frames"), q.get("resolution")) != (rq.get("model_id"), rq.get("frames"), rq.get("resolution")):
            continue
        # Z-483: Compare only receipts served the same shape
        s_cand = served_shape(r.data) or f"{q.get('resolution')}x{q.get('frames')}"
        s_curr = served_shape(data) or f"{rq.get('resolution')}x{rq.get('frames')}"
        if s_cand != s_curr:
            continue
        if (rget(r.data, "result.execution_mode") or r.data.get("execution_mode")) != mode:
            continue
        if receipt_conditioning(r.data) != receipt_conditioning(data) or job_s(r.data) is None:
            continue
        cands.append(r)
    cands.sort(key=lambda r: r.timestamp)
    return cands


def anchor_floor(ctx: GateContext) -> tuple[float, str]:
    """Where G10's 'earlier receipt' pool starts: ``anchors_from`` in freeze.json (an ISO time) if Argon or Cursor wrote one, else
    the first receipt a window-session receipt lists (the proof windows' own runs: W1 on, so the dev-era receipts before them,
    z251 and z391 among them, are not anchors). (0.0, why) when there is neither."""
    from datetime import datetime
    fz = freeze_info(ctx).get("anchors_from")
    if fz:
        try:
            return datetime.fromisoformat(str(fz).replace("Z", "+00:00")).timestamp(), "freeze.json anchors_from"
        except ValueError:
            pass
    names = set()
    for s in ctx.receipts:
        if s.schema == "zethus.window-session/1":
            for leg in s.data.get("legs") or []:
                if isinstance(leg, dict) and leg.get("receipt"):
                    names.add(str(leg["receipt"]).replace("\\", "/").rsplit("/", 1)[-1])
    stamps = [r.timestamp for r in ctx.receipts if r.filename in names]
    return (min(stamps), "the first receipt a window-session lists") if stamps else (0.0, "no window-session receipt: every earlier receipt is an anchor")


def first_measurement(ctx: GateContext, data: dict, before_ts: float) -> Receipt | None:
    """The earliest PASS generation receipt (any date) of the same model, shape and route, older than ``before_ts``."""
    c = earlier_measurements(ctx, data, before_ts)
    return c[0] if c else None


LAUNCH_SCHEMA = "zethus.g1-launch/1"


def launch_tree(ctx: GateContext, r: Receipt) -> tuple[str, str] | None:
    """Plan B19g(28): the W4 driver writes no window-session receipt, so the tree a W4 leg ran on is the HEAD at the launch: the newest
    counted ``zethus.g1-launch/1`` receipt at or before the leg. Returns (tree_sha, the sentence naming it): 'tree_sha 135a665b from
    launch receipt FILE; product diff against proof-final: none'. The sha is only NAMED, never compared with the freeze (the proof_final
    sha and an empty product diff carry the identity).

    Z-504: the launch is the leg's OWN stack's launch first, by the key the receipts already carry - the ``tree_sha`` on the leg
    itself, or on the window-session receipt that lists the leg (``session_tree_sha``) - and only the newest launch of that tree at
    or before the leg. Time (the newest launch at or before the leg, whatever its tree) is the fallback for a leg whose tree no
    receipt names, because with several stacks in one pack the newest launch can be another stack's."""
    launches = [x for x in ctx.w4_receipts() if x.schema == LAUNCH_SCHEMA and x.data.get("tree_sha")]
    own_sha = r.data.get("tree_sha") or session_tree_sha(ctx, r)
    cands = []
    if own_sha:
        cands = [x for x in launches if str(x.data["tree_sha"]) == str(own_sha) and x.timestamp <= r.timestamp]
    if not cands:
        cands = [x for x in launches if x.timestamp <= r.timestamp]
    if not cands:
        return None
    ln = max(cands, key=lambda x: x.timestamp)
    diff = ln.data.get("product_diff_vs_proof_final")
    if isinstance(diff, list):
        said = "none" if not diff else f"{len(diff)} path(s): {', '.join(str(p) for p in diff[:3])}"
    else:
        said = "not recorded"
    sha = str(ln.data["tree_sha"])
    return sha, f"tree_sha {sha[:8]} from launch receipt {ln.filename}; product diff against proof-final: {said}"


def override_job_ids(ctx: GateContext) -> dict[str, str]:
    """job id -> the settings-put receipt that names it: ``followed_by_job_id`` is the job a PUT /api/v1/settings was followed by, so it
    ran under the owner's override (G9's override still, memory_profile 2) and is no measurement of the default path."""
    out: dict[str, str] = {}
    for x in ctx.receipts:
        j = x.data.get("followed_by_job_id")
        if isinstance(j, str) and j:
            out[j] = x.filename
    return out


RECOVERY_WINDOW_S = 900.0          # a job counts as the recovery of a cancel when it is the first generation receipt within 15 minutes after it
CANCEL_LEG_SCHEMA = "zethus.cancel-leg/1"


def _is_cancel_receipt(r: Receipt) -> bool:
    """A cancel the operator asked for: a cancel leg, a receipt carrying the runner's ``cancel`` block, or a cancelled job with no guard
    violation in its events."""
    d = r.data
    if r.schema == CANCEL_LEG_SCHEMA:
        return True
    if r.schema != GENERATION_SCHEMA:
        return False
    if "cancel" in d:
        return True
    # a job the guard cancelled (vram_violation in its events) was not a cancel the operator asked for: what follows it is no recovery proof
    return str(d.get("outcome")) == "job_cancelled" and not num(rget(d, "event_counts.vram_violation"))


def recovery_job_ids(ctx: GateContext) -> dict[str, str]:
    """job id -> the cancel receipt it followed. Argon B19q(65): a job that follows a cancel exists to prove the worker recovered (G8
    reads it for completion inside its bound); its wall depends on what the cancel left behind, so it is no speed leg and no anchor.
    Only cancel receipts at or after the anchor floor count. The recovery job of a cancel receipt (a ``zethus.cancel-leg/1`` leg, or a generation receipt that was cancelled) is the first
    generation receipt that is not itself a cancel and was written after it, within ``RECOVERY_WINDOW_S``."""
    gens = sorted((r for r in ctx.receipts if r.schema == GENERATION_SCHEMA), key=lambda r: r.timestamp)
    floor = anchor_floor(ctx)[0]                 # the proof windows' own cancels: the dev-era cancel receipts before W1 are not read
    out: dict[str, str] = {}
    for c in ctx.receipts:
        if not _is_cancel_receipt(c) or c.timestamp < floor:
            continue
        for g in gens:
            if g.timestamp <= c.timestamp or _is_cancel_receipt(g):
                continue
            if g.timestamp - c.timestamp <= RECOVERY_WINDOW_S and g.data.get("job_id"):
                out.setdefault(g.data["job_id"], c.filename)
            break
    return out


def session_tree_sha(ctx: GateContext, r: Receipt) -> str | None:
    """A window-session receipt that lists this receipt among its legs carries the tree's sha (the runner writes it)."""
    for s in ctx.receipts:
        if s.schema != "zethus.window-session/1":
            continue
        for leg in s.data.get("legs") or []:
            if isinstance(leg, dict) and str(leg.get("receipt", "")).replace("\\", "/").endswith(r.filename) and s.data.get("tree_sha"):
                return s.data["tree_sha"]
    return None



# ---------------------------------------------------------------------------------------------------- the console's attention line
ATTENTION_WORDS = ("veda", "vsa", "flash", "sage", "sdpa", "auto")
_ATTN_RE = re.compile(r"\battention\s*[:=]?\s*(" + "|".join(ATTENTION_WORDS) + r")\b", re.I)
_JOB_RE = re.compile(r"zethus_job_\w+")


def decode_log(raw: bytes) -> str:
    """Our console logs are mixed encoding (B19a 7): UTF-16 where there is a byte-order mark (or the bytes are mostly NUL),
    UTF-8 otherwise; a bad byte becomes a replacement character, never an error."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8", errors="replace")
    if raw and raw[:4000].count(0) > len(raw[:4000]) // 4:
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def freeze_info(ctx: GateContext) -> dict:
    """``freeze.json`` (Temp/proof): a receipt-shaped item named freeze.json wins (fixtures), else the file."""
    for r in ctx.receipts:
        if r.filename == "freeze.json" and isinstance(r.data, dict):
            return r.data
    try:
        return json.loads((Path(ctx.shared_root) / "Temp" / "proof" / "freeze.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def console_text(ctx: GateContext) -> tuple[str | None, str]:
    """(text, why not): the gateway console log freeze.json names as ``console_log`` (written at the first W4 leg)."""
    path = freeze_info(ctx).get("console_log")
    if not path:
        return None, "freeze.json names no console_log (Cursor writes it at the first W4 leg)"
    p = Path(path)
    if not p.is_absolute():
        p = Path(ctx.shared_root) / p
    try:
        return decode_log(p.read_bytes()), ""
    except OSError as exc:
        return None, f"console_log {path} cannot be read: {exc.__class__.__name__}"


def _loader_note(lines: list[str], first_poll: int, end: int, family: str) -> tuple[str | None, str]:
    """The H3 loader's own line (``h3_fasth3_omni: transformer (attention vsa, ...)``, engine_bridge.py ``load_note``) for ``family``.

    Argon 07:56: a line that names the leg's family INSIDE the leg's own window (the leg's first line to the next job's first line)
    wins, because it printed for THIS leg's load (a cold reload after an attention change prints a fresh line while an older one
    still sits above the poll); only when there is none is it the LAST line naming the family before the leg's first poll (a warm
    reuse: the loaded model still holds that attention). The reply names both lines when both exist."""
    pat = re.compile(re.escape(family) + r"\s*:.*?\(attention\s*[:=]?\s*(" + "|".join(ATTENTION_WORDS) + r")\b", re.I)
    inside = next(((i, m) for i in range(first_poll, end) if (m := pat.search(lines[i]))), None)
    before = next(((i, m) for i in range(first_poll - 1, -1, -1) if (m := pat.search(lines[i]))), None)
    if inside:
        i, m = inside
        older = (f"; the older line {before[0] + 1} before the poll ({before[1].group(1).lower()}) is superseded" if before else "")
        return m.group(1).lower(), (f"loader line {i + 1}, inside the leg's own window (this leg's load; the first poll is line {first_poll + 1}): "
                                    f"{lines[i].strip()[:120]}{older}")
    if before:
        i, m = before
        return m.group(1).lower(), f"loader line {i + 1}, before the leg's first poll at line {first_poll + 1} (a warm reuse): {lines[i].strip()[:120]}"
    return None, ""


def console_attention(ctx: GateContext, d: dict, family: str | None = None) -> tuple[str | None, str]:
    """The attention the gateway console printed for the receipt's job id, and where it was read (B19a 7, Argon 07:53).

    Two readings, in this order: for an ``h3_*`` family the loader's own ``<family>: transformer (attention <mode>...)`` line
    (:func:`_loader_note`); otherwise (and for H3 when no loader line is found) the first ``attention <mode>`` between the leg's
    first console line and the first line that names a different job. (None, why) when there is no log, no job id, no job line
    or no line; the position of the line read goes in the second field so the verdict prints it."""
    text, why = console_text(ctx)
    if text is None:
        return None, why
    job_id = d.get("job_id")
    if not job_id:
        return None, "the receipt has no job_id to find in the console"
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if job_id in ln), None)
    if start is None:
        return None, f"the console log never names {job_id}"
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if any(m != job_id for m in _JOB_RE.findall(lines[i])):
            end = i
            break
    if family and str(family).startswith("h3_"):
        val, where = _loader_note(lines, start, end, str(family))
        if val:
            return val, where
    for i in range(start, end):
        loader = re.match(r"^\W*(?:\[[^\]]*\]\s*)?(\w+_\w+)\s*:\s*transformer", lines[i].strip())
        if loader and family and loader.group(1) != str(family):
            continue                                   # another family's loader line is not this leg's attention
        m = _ATTN_RE.search(lines[i])
        if m:
            return m.group(1).lower(), f"console line {i + 1}: {lines[i].strip()[:120]}"
    return None, f"no attention line for {family or 'the leg'} before the first poll of {job_id} (line {start + 1}) or inside its window"


def attention_unshown(criteria: list[Criterion]) -> list[str]:
    """Labels of the legs whose 'receipt names what ran' row lacks the attention (for the verdict's headline)."""
    out = []
    for c in criteria:
        if c.name.endswith(": receipt names what ran") and c.verdict == NR and "absent:" in (c.value or "") and \
                "attention" in (c.value or "").split("absent:", 1)[1]:
            out.append(c.name.rsplit(": receipt names what ran", 1)[0])
    return out


# ---------------------------------------------------------------------------------------------------- what the worker stamped (Z-434)
STAMP_FIELDS = {"attention": ("attention_resolved", "result.attention_resolved"), "memory_profile": ("memory_profile", "result.memory_profile")}


def started_row(d: dict) -> dict:
    """The receipt's timeline row for ``job_started``: the worker stamps ``attention_resolved``, ``memory_profile`` and ``settings_applied`` on that
    event (``worker.py`` line 1219, Z-132) and ``run_generation_test.event_timeline`` keeps them on that row (Z-434)."""
    for row in d.get("timeline") or []:
        if isinstance(row, dict) and row.get("event") == "job_started":
            return row
    return {}


def _own_stamp(d: dict, key: str):
    """The value in the receipt itself, then in its timeline's job_started row. Returns (value, where)."""
    tl_key, res_key = STAMP_FIELDS[key]
    v = rget(d, res_key)
    if key == "attention" and not isinstance(v, str):
        v = rget(d, "result.attention") if isinstance(rget(d, "result.attention"), str) else None
    if v not in (None, "", "None"):
        return v, "the receipt"
    v = started_row(d).get(tl_key)
    if v not in (None, "", "None"):
        return v, "the receipt's timeline (job_started)"
    return None, ""


def _frames_of(d: dict):
    f = rget(d, "result.frames")
    return f if isinstance(f, int) else (d.get("request") or {}).get("frames")


def _tree_of(ctx: GateContext, r: Receipt):
    own = r.data.get("tree_sha") or rget(r.data, "result.tree_sha")
    if own:
        return own
    launch = launch_tree(ctx, r)
    return (launch[0] if launch else None) or session_tree_sha(ctx, r)


def stamped(ctx: GateContext, r: Receipt, key: str) -> tuple[object, str, str]:
    """What ran, for ``key`` ('attention' or 'memory_profile'), in the order plan B19l(42) names: the receipt, then its timeline copy of the worker's
    ``job_started`` stamp, then the same family's LATER counted PASS on the same tree under default settings (not a leg that followed a settings PUT;
    for the H3 families the same side of the 100-frame sparse gate, since ``auto`` resolves on it). Returns (value, source, why-not)."""
    v, where = _own_stamp(r.data, key)
    if v is not None:
        return v, where, ""
    fam = rget(r.data, "result.family")
    tree = _tree_of(ctx, r)
    if not fam or not tree:
        return None, "", "no family or no tree sha to match a later leg on"
    overrides = override_job_ids(ctx)
    fr = _frames_of(r.data)
    later = sorted((x for x in generation_receipts(ctx) if x.timestamp > r.timestamp and x.filename != r.filename
                    and rget(x.data, "result.family") == fam and str(x.data.get("verdict", "")).upper() == "PASS"
                    and not x.is_failed and "cancel" not in x.data and x.data.get("job_id") not in overrides), key=lambda x: x.timestamp)
    for x in later:
        if _tree_of(ctx, x) != tree:
            continue
        xf = _frames_of(x.data)
        if isinstance(fr, int) and isinstance(xf, int) and (fr >= 100) != (xf >= 100):
            continue
        v, where = _own_stamp(x.data, key)
        if v is not None:
            return v, f"a later counted PASS of {fam} on the same tree under default settings, {x.filename} ({where})", ""
    return None, "", (f"neither the receipt nor its timeline carries it and no later counted PASS of {fam} on tree {str(tree)[:8]} under default settings does ("
                      f"{len(later)} later {fam} receipt(s) looked at)")

# ---------------------------------------------------------------------------------------------------- one generation
def check_generation(ctx: GateContext, r: Receipt, label: str, family: str | None, is_still: bool = False) -> list[Criterion]:
    """The G3 pass conditions for one receipt, each as a criterion with the value read from it."""
    from . import media_measure as mm
    d, fn = r.data, r.filename
    cs: list[Criterion] = []
    verdict = str(d.get("verdict", "")).upper()
    outcome = d.get("outcome")
    cs.append(crit(f"{label}: completed", "outcome job_completed, verdict PASS, no error",
                   f"outcome {fmt(outcome)}, verdict {fmt(d.get('verdict'))}, error {fmt(d.get('error'))}",
                   outcome == "job_completed" and verdict == "PASS" and d.get("error") in (None, "", "None") and not r.is_failed, fn))
    if r.is_failed or verdict != "PASS":
        return cs                                   # a FAIL receipt supports nothing else

    media = d.get("media") or {}
    if not is_still:
        fps, dur = num(rget(media, "video.fps")), num(media.get("duration_s"))
        frames = rget(d, "result.frames")
        if fps and dur is not None and isinstance(frames, int):
            delta = abs(dur - frames / fps)
            cs.append(crit(f"{label}: duration equals frames over fps", f"|duration - frames/fps| <= {DURATION_TOL_S} s",
                           f"{fmt(dur)} s against {frames}/{fmt(fps)} (diff {delta:.4f} s)", delta <= DURATION_TOL_S, fn))
        else:
            cs.append(missing(f"{label}: duration equals frames over fps", f"|duration - frames/fps| <= {DURATION_TOL_S} s",
                              f"{fn}: media.duration_s, media.video.fps or result.frames not in the receipt"))
        dec, errs = media.get("frames_decoded"), media.get("decode_errors")
        cs.append(crit(f"{label}: the file decodes", "frames_decoded equals frames, decode_errors empty",
                       f"decoded {fmt(dec)} of {fmt(frames)}, errors {fmt(errs)}",
                       (dec == frames and errs == []) if dec is not None and errs is not None else None, fn))
        if family and family.startswith(AUDIO_FAMILY_PREFIXES):
            aud = media.get("audio")
            cs.append(crit(f"{label}: audio present", "media.audio is a stream (LTX and H3 families)",
                           f"{rget(media, 'audio.codec')} {rget(media, 'audio.sample_rate')} Hz" if isinstance(aud, dict) else "no audio stream",
                           isinstance(aud, dict) and bool(aud) if "audio" in media else None, fn))
        out = rget(d, "result.output_file")
        if out and Path(out).is_file():
            try:
                c = mm.clip_content(out)
                cs.append(crit(f"{label}: not blank", f"luma variance of a sampled frame >= {mm.BLANK_VARIANCE_FLOOR}",
                               f"max {c['max_variance']:.1f} over {len(c['variances'])} frames of {c['frames_decoded']}", not c["blank"], fn))
            except Exception as exc:
                cs.append(missing(f"{label}: not blank", f"luma variance >= {mm.BLANK_VARIANCE_FLOOR}", f"{fn}: clip unreadable ({exc})"))
        else:
            cs.append(missing(f"{label}: not blank", f"luma variance >= {mm.BLANK_VARIANCE_FLOOR}",
                              f"{fn}: result.output_file {fmt(out)} is not on disk, the picture cannot be measured"))
    else:
        std = num(media.get("std_luma"))
        from . import media_measure as mm2
        floor = mm2.BLANK_VARIANCE_FLOOR ** 0.5
        cs.append(crit(f"{label}: not blank", f"std of luma >= {floor:g} (variance floor {mm2.BLANK_VARIANCE_FLOOR})",
                       f"std_luma {fmt(std)}, mean_luma {fmt(media.get('mean_luma'))}", None if std is None else std >= floor, fn))
        w, h = media.get("width"), media.get("height")
        cs.append(crit(f"{label}: the image decodes", "media.width and media.height read",
                       f"{fmt(w)}x{fmt(h)} {fmt(media.get('format'))}", bool(w and h), fn))

    spill, limit = num(rget(d, "vram.peak_shared_spill_mb")), num(rget(d, "vram.shared_limit_mb"))
    cs.append(crit(f"{label}: judged spill", f"vram.peak_shared_spill_mb <= {fmt(limit if limit is not None else 0.0)} MB",
                   f"{fmt(spill)} MB (worker {fmt(rget(d, 'vram.worker_peak_shared_spill_mb'))})",
                   None if spill is None else spill <= (limit or 0.0), fn))
    cg = d.get("core_guard")
    if isinstance(cg, dict) and isinstance(cg.get("states"), dict):
        over, ticks, worst = rget(cg, "states.over", 0), cg.get("ticks"), num(cg.get("max_judged_excess_mb")) or 0.0
        cs.append(crit(f"{label}: core guard over ticks (reported, B15 item 3)", "reported as a count and a maximum; no pass bar",
                       f"{over} over ticks of {fmt(ticks)}, max judged excess {fmt(worst)} MB", True, fn,
                       detail=("the core's judged figure was above 0.0 MB on those ticks with no cancel; the 0.0 MB law reads that as a defect "
                               "and no tool judges the field, so Argon rules on it" if over else "")))
    cap = num(rget(d, "vram.cap_mb"))
    peaks = {k: num(rget(d, k)) for k in ("vram.peak_dedicated_mb", "core_vram.peak_dedicated_mb", "result.vram_dedicated_peak_mb")}
    have = {k: v for k, v in peaks.items() if v is not None}
    peak = max(have.values()) if have else None
    cs.append(crit(f"{label}: peak dedicated", f"<= vram.cap_mb {fmt(cap)} MB",
                   None if peak is None else f"{fmt(peak)} MB (" + ", ".join(k.split(".")[0] + " " + fmt(v) for k, v in have.items()) + ")",
                   None if peak is None or cap is None else peak <= cap, fn))

    w_s = wall_s(d)
    anchor = first_measurement(ctx, d, r.timestamp)
    if w_s is None:
        cs.append(missing(f"{label}: wall", f"<= {WALL_FACTOR_ANCHOR:g} x the anchor", f"{fn}: timing.end_to_end_s absent"))
    elif anchor is None:
        cs.append(crit(f"{label}: wall", "first measurement of this family, shape and route becomes its anchor",
                       f"{w_s:.1f} s (no earlier receipt of this model, shape and route)", True, fn))
    else:
        a = wall_s(anchor.data)
        cs.append(crit(f"{label}: wall", f"<= {WALL_FACTOR_ANCHOR:g} x first measurement {a:.1f} s ({anchor.filename})",
                       f"{w_s:.1f} s, ratio {w_s / a:.2f}", w_s <= WALL_FACTOR_ANCHOR * a, fn))

    attn, attn_src, stamp_why = stamped(ctx, r, "attention")
    attn_why = ""
    if attn is None:
        attn, attn_why = console_attention(ctx, d, family)
        attn_src = "the gateway console" if attn else None
        attn_why = attn_why or stamp_why
        if not attn:
            attn_why = f"{stamp_why}; the gateway console: {attn_why}" if stamp_why and attn_why != stamp_why else attn_why
    mp, mp_src, mp_why = stamped(ctx, r, "memory_profile")
    own_tree = d.get("tree_sha") or rget(d, "result.tree_sha")
    launch = None if own_tree else launch_tree(ctx, r)
    tree = own_tree or (launch[0] if launch else None) or session_tree_sha(ctx, r)
    carried = {"family": rget(d, "result.family"), "execution_mode": rget(d, "result.execution_mode") or d.get("execution_mode"),
               "attention": attn,
               "memory_profile": mp, "tree_sha": tree}
    absent = [k for k, v in carried.items() if v in (None, "", "None")]
    shown = ", ".join((launch[1] if (k == "tree_sha" and launch) else f"{k} {fmt(v)}") for k, v in carried.items() if v not in (None, "", "None"))
    cs.append(crit(f"{label}: receipt names what ran", "family, execution_mode, attention, memory_profile and tree_sha named (attention and memory_profile: the receipt, else its job_started timeline row, else the family's later counted PASS on the same tree under default settings, else the console; tree_sha: the receipt, else the launch receipt at or before the leg)",
                   shown + (f"; absent: {', '.join(absent)}" if absent else ""),
                   None if absent else True, fn,
                   detail=((("attention: the receipt does not carry it and " + attn_why + "; ") if "attention" in absent else "")
                           + ("the other absent fields are not in the receipt" if [a for a in absent if a != "attention"] else "")).strip("; ")
                   if absent else "; ".join(x for x in (f"attention read from {attn_src}" + (f": {attn_why}" if attn_why else "") if attn_src not in (None, "the receipt") else "",
                                                       f"memory_profile read from {mp_src}" if mp_src not in (None, "", "the receipt") else "") if x)))
    return cs
