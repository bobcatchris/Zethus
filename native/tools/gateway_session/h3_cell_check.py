"""CPU-only: the receipts of the first gateway session of h3_fasth3_omni, held to what the route entry's note says is still owed (Z-253).

FastH3 Omni (the 8-step PDD student, int8 ConvRot transformer, VSA attention) has run natively only through h3_session.ps1, the in-process gateway functions: no gateway, no
worker, no HTTP. Z-253 is the first time the product's own gateway, worker and HIP core serve it, on the hybrid route and the frozen workload of
tools/baselines/h3_fasth3_omni_short.json. h3_cell_session.ps1 runs it: three jobs through one gateway and one core,

    c1  to completion - the first job of a cold gateway, so the worker's own text pre-stage encodes (a text-cache miss)
    c2  cancelled at denoise:3 - the sub-250 ms cancel, on the core
    c3  to completion again - the core still serves after a cancel, and the text-cache hit stages the bytes an encode made

and, with the card released and hidden, the post-steps: the anchor measurement of each completion's own two latents against the Z-148 legacy VSA dump, the Phase 3 gate on the
merged receipt, and the determinism reference of c1 and c3 (post.json). This file does not promote the family and does not decide whether its route entry is raised; that is the gate
owner's edit after the receipts pass. It decides whether the session is the proof the entry's note names, and then prints the readings (never judged).

What the gate (tools/ops/probe_phase3_gate.py, the FastH3 arm of Z-148 and the latent envelope ratified in msg-069) already holds each completion to is not repeated here: the
baseline's tolerances, the cancel receipt's 250 ms law, the determinism arm. This file holds the session to what the gate cannot see, and holds the gate to having run on THIS session's
receipts with THIS baseline and the arms it should have run.

Judged (a red makes the session FAIL; each is a way the claim would not be what it says):

     1. the session names the cell, the ticket and the commit, the tree was clean under backend/ and native/ and did not move while the session ran, the core is the build main
        describes, the gateway log carries no rehearsal shim, the baseline's geometry was served as it is (the core's H3 rule: an even latent grid at the manifest's size snap), the
        output latents were kept;
     2. the route: the gateway read a provisional copy of the repository's table that differs from it in its floor only (lowered to the state this family's entry already reads,
        provisional_floor.py: the entry is not promoted, the core is handed no claim, the receipt is stamped what is true) - or, after the promotion, the table's own entry already
        reads the minimum; the repository's table did not change while the session ran; the decision the repository's own code made against the live core is hybrid, for this cell and
        this split, made by the manifest the session pointed the gateway at - by its recorded name and digest when the decision carries them, so a copied session record is judged by
        identity rather than by where it used to live, or, for a record written before that identity existed, by the manifest's name against the session's own provisional copy and
        its recorded digest - and the gateway's own health names the same manifest at every boundary it was read;
     3. the cell's plan ran: c1 and c3 completions, c2 the cancel, every runner exiting 0 with its own verdict PASS, each job the baseline's frozen request, one core process for all
        of them, alive at the end;
     4. every completion ran on the hybrid route on the zethus core for this family: the transformer native, the text encoder and the two VAEs in the worker (the route entry's split,
        the baseline's claim), the Veda route not used, the core's kernels hip.gemm, hip.ops and hip.vsa, VSA attention ran (the baseline's frozen mode), the core's own steps, frames,
        geometry and grid scale as frozen; the core produced no media itself and the worker's post-stage did: the clip is the baseline's geometry, duration and audio, and the stamp the
        core put on the job is the state a committed claim supports (build_verified when none exists), never above it;
     5. the worker's own text pre-stage ran: c1 missed the text cache and timed an encode phase, c3 hit it (same key, same staged bytes); c1 and c3 have byte-identical output latents,
        whose retained files are on disk, match the digests their receipts name (over the float32 bytes), have the baseline's anchor shapes, are finite and not all zero;
     6. the memory bar, every job: the judged shared spill is 0.0 MB with the accounting named and no vram_violation event; the core's OWN counters were sampled and show it held the
        card's memory, its shared memory inside the standing formula (cell_check.core_shared_judgement: the runner's counter less the 256 MiB floor and the 80 MB contract bound of
        its pinned staging is 0.0), and the peak dedicated memory within the baseline's cap;
     7. the cancel: c2 ended cancelled on the requested step inside the baseline's 8-step denoise, produced no clip and unwound within the baseline's bound (250 ms), the runner holding
        it to the same bound;
     8. the machine's CPU load and host RAM were recorded around every job;
     9. the core's own logs show it started with FastH3's VSA attention (the family's one mode): the ready event on its stdout, the startup line on its stderr;
    10. the record's own health: record_errors is empty, the record is the version this check reads, and the session took a ledger of who holds the card, by process, before and after
        every job, each one read, from the core the session started, and adding up;
    11. the post-steps ran on this session's receipts: none was skipped or failed; the determinism reference was built from c1's and c3's own receipts, its files are the jobs' own
        (latent digests, the mp4), its independent decode of the clip agrees with the runner's, and it reports byte-identical runs; each completion's anchor measurement was made on its
        own retained latents against the baseline's anchor dump and merged into its own receipt, and the Phase 3 gate ran on the merged receipt with the baseline, the anchor, the cancel
        receipt (c1) and the reference, with the arms it should have run (the ratified latent envelope, the anchor, the cancel budget, the determinism arm) and no failure.

Read, not judged: per job the wall, dispatch to started, cold load, the pre-stage by phase, the denoise, the converged step against the baseline's ceiling and the legacy reference's,
the post-stage's decode and mux, the core's and the worker's peaks, the host memory before the dispatch; the measured latent envelope against the anchor beside the ratified bounds; the
baseline's literal core_shared_mb_max (256.0) against the counter, beside the judged formula; who held the card at each boundary; the core's poll gauge; the worker's runtime view
beside the operating system's counter.

    python h3_cell_check.py --legs legs.json --post post.json [--receipts-dir DIR]
    python h3_cell_check.py --self-test [--part judge|script]   # a synthetic session on disk: the clean one passes, each fault is caught

Exit 0 only when every judged check passes. The receipt lands in outputs/receipts/<stamp>_<ticket>_h3_cell_check_<verdict>.json (z253 for the default family).

--family F judges another family's cell (default h3_fasth3_omni, the Z-253 int8 cell, behaviour unchanged). FAMILIES says, per family, the model file, the cell, the frozen workload, the legacy
anchor, the committed claim and the ticket; h3_fasth3_omni_w4a8 is registered for windows+gfx1100 (ticket W4A8-1). What a real session of it still needs that is not in the tree (a frozen
workload, a legacy anchor receipt) is owed(); its self-test runs the judge on a synthetic session built from the int8 family's frozen workload, and says so. The session script
(h3_cell_session.ps1) and the gate binding are the int8 cell's and are not run for another family. Each family's entry is chosen by family AND cell, so a table that names the family on several
cells (it does) no longer breaks this check."""
from __future__ import annotations

import argparse
import concurrent.futures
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
from array import array
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cell_check as lc  # noqa: E402  the LTX cell's judge: its readings, the memory bar and the ledger rules are this cell's too
from adapter_check import _write_tensor, cpu_summary, describe, ps_parse_errors, read_tensor, sha256_of  # noqa: E402
from gpu_ledger import ROLES as LEDGER_ROLES  # noqa: E402,F401
from gpu_ledger import build as ledger_build  # noqa: E402
from provisional_floor import floor_copy, floor_diff  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
KEY = "h3_fasth3_omni"
CELL = {"ticket": "Z-253", "model": "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot", "baseline": "tools/baselines/h3_fasth3_omni_short.json", "engine": "zethus-core",
        "capability_cell": "windows+gfx1100", "core_floor_mb": 1000.0,
        "anchor_receipt": "outputs/receipts/20261029-234000_z148_fasth3_legacy_anchor.json",
        "claim_file": "native/qualification/h3_fasth3_omni.json"}
# core_floor_mb: a core that streamed the transformer holds more of the card than an idle one (234 MB in the Z-147 pair of the sibling family, 2.6 GB while it ran)

# The families this judge reads. The default is the int8 family's Z-253 cell, exactly as before; --family selects another (select_family sets KEY and CELL, which every check reads at the
# time it runs). What a family's entry in this table states is a fact about its cell, each from a file or a committed claim, nothing inferred from the int8 family:
#   h3_fasth3_omni_w4a8 (the first W4A8 session, ticket W4A8-1): the model file the manifest names; the cell windows+gfx1100; the committed claim of THAT cell
#   (native/qualification/h3_fasth3_omni_w4a8_hip_windows_gfx1100.json, build_verified, the pre-registration; the int8 family's claim file is named by the family alone, the
#   W4A8 ones by family, backend, platform and arch); no frozen workload and no legacy anchor exist for it yet, so both are listed in `owed` and a real session is refused until they do.
#   core_floor_mb is the int8 cell's bar kept as a placeholder: no core of this family has been measured on this card.
DEFAULT_FAMILY = KEY
FAMILIES = {KEY: CELL,
            "h3_fasth3_omni_w4a8": {"ticket": "W4A8-1", "model": "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed", "baseline": "tools/baselines/h3_fasth3_omni_w4a8_gfx1100.json",
                                    "engine": "zethus-core", "capability_cell": "windows+gfx1100", "core_floor_mb": 1000.0, "anchor_receipt": "",
                                    "claim_file": "native/qualification/h3_fasth3_omni_w4a8_hip_windows_gfx1100.json"}}


def select_family(name: str) -> None:
    """Point every check at another family's cell. The int8 family stays the default; an unknown name is an error, not the default."""
    global KEY, CELL
    if name not in FAMILIES:
        raise ValueError(f"no cell is registered for {name!r}: {sorted(FAMILIES)}")
    KEY, CELL = name, FAMILIES[name]


def owed(family: str | None = None) -> list[str]:
    """The files a real session of the family needs that are not in the tree yet (a self-test substitutes the int8 family's frozen workload and says so)."""
    cell = FAMILIES[family or KEY]
    return [f"{what}: {path}" for what, path in (("frozen workload", cell["baseline"]), ("legacy anchor receipt", cell["anchor_receipt"]), ("committed claim", cell["claim_file"]))
            if not path or not (ROOT / path).is_file()]


def serves_cell(row: dict) -> bool:
    """This family's entry for this judge's cell, by the router's rule (routing.route_for): an entry with no capability_cell serves every cell, one with a label serves that label."""
    return row.get("family") == KEY and (not row.get("capability_cell") or row.get("capability_cell") == CELL["capability_cell"])


def route_entry(table: dict) -> dict | None:
    """The family's entry on this judge's cell. cell_check.route_entry takes the family's only entry and is None when the table names it more than once, which it does now (an entry per cell)."""
    rows = [r for r in (table.get("routes") or []) if isinstance(r, dict) and serves_cell(r)]
    return rows[0] if len(rows) == 1 else None


# The floor tool (provisional_floor.py) chooses a family's entry by family alone at the commit this judge is cut from; a later one chooses by family and cell. This judge does not depend on which: it hands the
# tool a table narrowed to this cell (the family's entries on OTHER cells taken out of both tables the same way) and checks those entries, and the order of every entry, itself.
def narrowed(table: dict) -> dict:
    out = copy.deepcopy(table)
    out["routes"] = [r for r in (table.get("routes") or []) if not (isinstance(r, dict) and r.get("family") == KEY and not serves_cell(r))]
    return out


def other_cells(table: dict) -> list:
    return [r for r in (table.get("routes") or []) if isinstance(r, dict) and r.get("family") == KEY and not serves_cell(r)]


def floor_copy_cell(repo: dict) -> dict:
    """The repository's table with the floor lowered to this cell's entry: the tool's copy of the narrowed table gives the floor and the comment, and every entry stays the repository's."""
    lowered = floor_copy(narrowed(repo), KEY)
    out = copy.deepcopy(repo)
    out["minimum_qualification"], out["comment"] = lowered["minimum_qualification"], lowered["comment"]
    return out


def floor_diff_cell(repo: dict, prov: dict) -> tuple[bool, str]:
    """The tool's check on both tables narrowed to this cell, plus what the narrowing set aside: the family's other cells identical, and every entry in the same place."""
    ok, why = floor_diff(narrowed(repo), narrowed(prov), KEY)
    if not ok:
        return ok, why
    if other_cells(repo) != other_cells(prov):
        return False, f"the family's entries on other cells differ: a floor copy leaves every entry as the repository has it ({KEY} has {len(other_cells(repo))} besides this cell's)"
    place = lambda t: [(r.get("family"), r.get("capability_cell")) for r in (t.get("routes") or []) if isinstance(r, dict)]  # noqa: E731
    if place(repo) != place(prov):
        return False, "the entries are not the same, in the same order, in the two tables"
    return True, why
RECORD_VERSION = 1                 # the legs.json h3_cell_session.ps1 writes
POST_VERSION = 1                   # the post.json it writes
PLAN = {"c1": "completion", "c2": "cancel", "c3": "completion"}
SCRIPT = "h3_cell_session.ps1"
TEXT_HIDDEN = 5120                 # Qwen3-VL-32B's hidden size: the staged text states are [1, tokens, 5120] (the Z-147 receipt of the sibling family stages the same encoder)
HYBRID_KERNELS = ("hip.gemm", "hip.ops", "hip.vsa")
REFERENCE_SCHEMA = "zethus.native-reference/1"
COMPARE_SCHEMA = "zethus.native.h3_latent_compare/1"
REFERENCE_JOBS = ("gateway_c1", "gateway_c3")
MERGE_KEYS = ("quality", "latent_compare", "cancel_latency_ms", "cancel_receipt")     # what h3_latent_compare.py adds to a receipt it merges into (the rest is the job's own)
GATE_TALLY = re.compile(r"^\[(\d+) PASS / (\d+) FAIL\]$")
VSA_LOG_LINE = "H3 sparse attention (h3_fasth3_omni): VSA"      # native/core/src/cli.cpp, printed once at the core's start when it carries the family's VSA factory
# what the gate prints for each arm (tools/ops/probe_phase3_gate.py; the self-test holds every string to the gate's own source)
GATE_ENVELOPE = "[envelope] status=ratified"
GATE_ANCHOR = "[anchor] the legacy reference converged at"
GATE_CANCEL = "the cancel unwound within the frozen"
GATE_REFERENCE = "the reference's own verdict reports byte-identical runs"
GATE_SPEED = "[speed] converged"


class BundleError(Exception):
    """The session's files cannot be read as a session at all: no verdict is possible, and the check says why."""


# ---------------------------------------------------------------------------------------------------- reading the session's files
def read_text_loose(path: Path) -> str | None:
    """A log as text whatever wrote it: PowerShell 5.1 redirections write UTF-16, Out-File -Encoding utf8 writes UTF-8 with a BOM, the core writes plain bytes. None when unreadable."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace")
    if len(raw) >= 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00":
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def load_json_loose(path: Path):
    try:
        return json.loads(read_text_loose(path) or "")
    except ValueError:
        return None


def last_name(text) -> str:
    return re.split(r"[\\/]", str(text or ""))[-1]


def norm(text) -> str:
    s = str(text)
    return os.path.normcase(os.path.normpath(s)) if re.search(r"[\\/]|^[A-Za-z]:", s) else s


def args_equal(got, want) -> bool:
    got, want = list(got) if isinstance(got, (list, tuple)) else [], list(want)
    return len(got) == len(want) and all(norm(g) == norm(w) for g, w in zip(got, want))


def load_bundle(legs_path: Path, post_path: Path | None, extra_roots: list[Path] | None = None) -> dict:
    """Everything the judge reads, loaded once: the session's record, each leg's receipt, the post-steps' record with the merged receipts, the logs and the reference, the baseline, the
    repository's route table, the manifest, the committed claim (if any) and the core's log."""
    doc = load_json_loose(legs_path)
    if not isinstance(doc, dict) or not isinstance(doc.get("legs"), list) or doc.get("cell") != KEY:
        raise BundleError(f"legs.json is not a session record for {KEY} (an object with that cell and a legs list)")
    run_root = Path(doc.get("run_root") or ROOT)
    session_dir = Path(legs_path).resolve().parent
    legs = []
    for leg in doc["legs"]:
        path = Path(str(leg.get("receipt") or ""))
        if not path.is_absolute():
            path = run_root / path
        if not path.is_file():
            raise BundleError(f"{leg.get('id')}: no receipt ({leg.get('receipt')!r}); the runner exited {leg.get('exit')}")
        receipt = load_json_loose(path)
        if not isinstance(receipt, dict):
            raise BundleError(f"{leg.get('id')}: the receipt {path} is not JSON")
        receipt["_path"] = str(path)
        legs.append({"id": leg.get("id"), "kind": leg.get("kind"), "exit": leg.get("exit"), "receipt": receipt, "host_memory_before": leg.get("host_memory_before"),
                     "job_record": leg.get("job_record")})
    baseline = load_json_loose(run_root / CELL["baseline"])
    repo_table = load_json_loose(run_root / "backend" / "app" / "engine" / "ipc" / "native_routes.json")
    if not isinstance(baseline, dict) or not isinstance(repo_table, dict):
        raise BundleError(f"the baseline ({CELL['baseline']}) or the repository's route table cannot be read under {run_root}")
    routes = doc.get("routes") or {}
    prov_file = session_dir / str(routes.get("provisional_file") or "native_routes.provisional.json")
    manifest = load_json_loose(run_root / str((baseline.get("manifest") or {}).get("path") or ""))
    claim_path = run_root / CELL["claim_file"]
    post = load_json_loose(post_path) if post_path and Path(post_path).is_file() else None
    post = post if isinstance(post, dict) else None
    merged, compare_text, gate_text = {}, {}, {}
    reference = None
    if post:
        for row in post.get("legs") or []:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                continue
            merged[row["id"]] = load_json_loose(Path(row["merged"])) if row.get("merged") and Path(row["merged"]).is_file() else None
            compare_text[row["id"]] = read_text_loose(Path(row["compare_log"])) if row.get("compare_log") else None
            gate_text[row["id"]] = read_text_loose(Path(row["gate_log"])) if row.get("gate_log") else None
        ref = post.get("reference")
        if isinstance(ref, dict) and ref.get("path") and Path(ref["path"]).is_file():
            reference = load_json_loose(Path(ref["path"]))
    roots = list(extra_roots or []) + [run_root, ROOT] + [Path(leg["receipt"]["_path"]).resolve().parents[2] for leg in legs if len(Path(leg["receipt"]["_path"]).resolve().parents) > 2]
    return {"doc": doc, "legs": legs, "post": post, "merged": merged, "compare_text": compare_text, "gate_text": gate_text, "reference": reference if isinstance(reference, dict) else None,
            "baseline": baseline, "repo_table": repo_table, "prov_table": load_json_loose(prov_file) if prov_file.is_file() else None,
            "prov_sha": hashlib.sha256(prov_file.read_bytes()).hexdigest() if prov_file.is_file() else None, "manifest": manifest if isinstance(manifest, dict) else None,
            "claim": load_json_loose(claim_path) if claim_path.is_file() else None, "core_log": read_text_loose(session_dir / "core_stderr.log"),
            "core_out": read_text_loose(session_dir / "core_stdout.log"),
            "run_root": run_root, "session_dir": session_dir, "roots": roots}


def expected_request(frozen: dict) -> dict:
    """What the baseline freezes, as the runner's receipt spells a request."""
    return {"model_id": CELL["model"], "prompt": frozen["prompt"], "negative_prompt": frozen.get("negative_prompt", ""), "steps": frozen["steps"],
            "resolution": f"{frozen['width']}x{frozen['height']}", "seed": frozen["seed"], "format": "h264", "frames": frozen["frames"]}


def expected_geometry(frozen: dict, manifest: dict | None) -> dict | None:
    """The geometry the session serves: the baseline's, as it is. The core's H3 rule is an even latent grid at the manifest's size snap (ceil(size / snap) on each axis)."""
    snap = int((manifest or {}).get("size_snap") or 0)
    if snap <= 0:
        return None
    size = f"{frozen['width']}x{frozen['height']}"
    return {"baseline": size, "requested": size, "snap": snap, "grid": f"{-(-int(frozen['width']) // snap)}x{-(-int(frozen['height']) // snap)}"}


def result_of(receipt: dict) -> dict:
    return receipt.get("result") or {}


def tensor_digest(values: array) -> str:
    """The digest the hybrid receipt, the anchor and h3_latent_compare.py carry: sha256 over the C-order float32 bytes."""
    return hashlib.sha256(values.tobytes()).hexdigest()


def gate_view(text: str | None) -> dict:
    """What a gate log says, as facts: its tally, its failing lines and which arms ran."""
    if text is None:
        return {"read": False}
    lines = [ln.rstrip("\r").strip() for ln in text.splitlines()]
    tally = None
    for ln in lines:
        m = GATE_TALLY.match(ln)
        if m:
            tally = (int(m.group(1)), int(m.group(2)))
    return {"read": True, "tally": tally, "fails": [ln for ln in lines if ln.startswith("FAIL ")], "envelope": any(ln.startswith(GATE_ENVELOPE) for ln in lines),
            "anchor": any(ln.startswith(GATE_ANCHOR) for ln in lines), "cancel": any(ln.startswith("PASS") and GATE_CANCEL in ln for ln in lines),
            "reference": any(ln.startswith("PASS") and GATE_REFERENCE in ln for ln in lines), "speed": next((ln for ln in lines if ln.startswith(GATE_SPEED)), None)}


def h3_facts(receipt: dict) -> dict:
    """One job's figures: cell_check.facts plus the H3 route's own (the converged step, the pre-stage by phase, the post-stage's work)."""
    fx = lc.facts(receipt)
    res, timing = result_of(receipt), receipt.get("timing") or {}
    steps = [s for s in (timing.get("step_times_s") or []) if lc.is_number(s)]
    fx["step_times_s"] = steps
    fx["converged_step_s"] = steps[-1] if steps else None
    if fx.get("steady_step_ms") is None and steps:
        fx["steady_step_ms"] = steps[-1] * 1000.0
    fx["prestage_phases_ms"] = dict(((res.get("prestage_breakdown") or {}).get("phases_ms")) or {})
    fx["vae_decode_ms"], fx["audio_vae_ms"], fx["mux_ms"] = res.get("vae_decode_ms"), res.get("audio_vae_ms"), res.get("mux_ms")
    return fx


# ---------------------------------------------------------------------------------------------------- the judgement
def judge(b: dict) -> tuple[list[tuple[str, bool, str]], dict]:
    """`b` is load_bundle()'s dict. Returns the checks (name, ok, detail) and the report (facts and readings)."""
    doc, legs, baseline = b["doc"], b["legs"], b["baseline"]
    frozen, tol = baseline["frozen"], baseline["tolerances"]
    cap_mb = float(tol["memory"]["vram_dedicated_peak_mb_max"])
    cancel_ms = float(tol["cancel"]["cancel_latency_ms_max"])
    video, audio_tol = tol["video"], tol["audio"]
    anchor_shapes = {"video": (baseline.get("anchor") or {}).get("video_latent_shape"), "audio": (baseline.get("anchor") or {}).get("audio_latent_shape")}
    claim_components = list((baseline.get("claim") or {}).get("requires_hybrid_components") or frozen.get("hybrid_components") or [])
    repo_table, prov_table, run_root, session_dir = b["repo_table"], b["prov_table"], b["run_root"], b["session_dir"]
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    def section(name: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a judge that dies leaves no verdict; a fault in reading the data is a red check that says where
            check(f"{name}: the judge could read the session's data for this section", False, f"{type(exc).__name__}: {exc}")

    by_id = {leg["id"]: leg for leg in legs}
    fx = {leg["id"]: h3_facts(leg["receipt"]) for leg in legs}
    digest = lambda leg, kind: ((leg["receipt"].get("latents") or {}).get(kind) or {}).get("sha256")  # noqa: E731
    want_request = expected_request(frozen)
    cancel_at = str(doc.get("cancel_at") or "denoise:3")
    routes = doc.get("routes") or {}
    entry = route_entry(repo_table or {}) or {}
    split = list(entry.get("hybrid_components") or [])
    in_tree = routes.get("mode") == "in_tree"
    manifest_name = "native_routes.json" if in_tree else str(routes.get("provisional_file") or "native_routes.provisional.json")
    completions = [leg for leg in legs if leg["kind"] == "completion"]
    ledger_legs = [leg["id"] for leg in legs]

    # 1. the session's own record
    def s_record() -> None:
        head = str(doc.get("head") or "")
        check("the session names the cell, the ticket and the commit",
              doc.get("cell") == KEY and doc.get("ticket") == CELL["ticket"] and re.fullmatch(r"[0-9a-f]{40}", head) is not None,
              f"cell {doc.get('cell')!r}, ticket {doc.get('ticket')!r}, head {head[:12] or None}")
        dirty = doc.get("dirty_files")
        check("the tree was clean under backend/ and native/ when the session began (the numbers belong to a commit)", isinstance(dirty, list) and not dirty, f"modified files: {dirty!r}")
        changed = doc.get("code_changed_during")
        check("no file under backend/ or native/ changed on the tree while the session ran (a landing would move the code the numbers belong to)",
              isinstance(changed, list) and not changed, f"files changed between the session's start and its end: {changed!r}")
        check("the core is the build main describes (core_freshness.py exit 0, no -AllowStaleCore)", doc.get("core_freshness_exit") == 0 and doc.get("allow_stale_core") is False,
              f"freshness exit {doc.get('core_freshness_exit')!r}, allow_stale_core {doc.get('allow_stale_core')!r}")
        check("the gateway log carries no [rehearsal-shim] line (an official run injects nothing)", doc.get("shim_lines") == 0, f"{doc.get('shim_lines')!r} line(s)")
        want = expected_geometry(frozen, b.get("manifest"))
        grid = (want or {}).get("grid", "0x0").split("x")
        even = len(grid) == 2 and all(p.isdigit() and int(p) > 0 and int(p) % 2 == 0 for p in grid)
        check("the session served the baseline's geometry as it is (the core's H3 rule: an even latent grid at the manifest's size snap) and says so in its record",
              want is not None and even and doc.get("geometry") == want, f"record {doc.get('geometry')!r}; the baseline and the manifest say {want!r}")
        check("the gateway kept the jobs' output latents (ZETHUS_KEEP_H3_STAGING) and the record says so", doc.get("keep_staging") is True, f"keep_staging {doc.get('keep_staging')!r}")

    # 2. the route the gateway read, and the one the repository's own code decided
    def s_routes() -> None:
        if in_tree:
            minimum = (repo_table or {}).get("minimum_qualification")
            check("the repository's own route entry already reads at least the table's minimum (the promotion was made; the run is in-tree)",
                  bool(entry) and lc.rank(entry.get("qualification")) >= lc.rank(minimum) >= 0, f"entry {entry.get('qualification')!r}, minimum {minimum!r}")
        else:
            ok, why = floor_diff_cell(repo_table, prov_table) if repo_table and prov_table else (False, "a route table is missing")
            check("the gateway read a provisional copy of the repository's route table that differs in its floor only (lowered to this family's own state, the entry not promoted)",
                  routes.get("mode") == "provisional_floor" and ok, f"mode {routes.get('mode')!r}: {why}")
            check("the record's floors and entry state are the tables' own",
                  bool(repo_table and prov_table) and routes.get("repo_floor") == repo_table.get("minimum_qualification") and routes.get("provisional_floor") == prov_table.get("minimum_qualification")
                  and routes.get("entry_state") == entry.get("qualification"),
                  f"record {routes.get('repo_floor')!r} -> {routes.get('provisional_floor')!r}, entry {routes.get('entry_state')!r}; tables {(repo_table or {}).get('minimum_qualification')!r} -> "
                  f"{(prov_table or {}).get('minimum_qualification')!r}, entry {entry.get('qualification')!r}")
            check("the provisional copy the check read is the file the session wrote (its digest)",
                  bool(routes.get("provisional_sha256")) and routes.get("provisional_sha256") == b.get("prov_sha"),
                  f"session {str(routes.get('provisional_sha256'))[:12]} | file {str(b.get('prov_sha'))[:12]}")
        check("the repository's route table did not change while the session ran (its digest before and after)",
              bool(routes.get("repo_sha256_before")) and routes.get("repo_sha256_before") == routes.get("repo_sha256_after"),
              f"before {str(routes.get('repo_sha256_before'))[:12]} | after {str(routes.get('repo_sha256_after'))[:12]}")
        dec = routes.get("decision") if isinstance(routes.get("decision"), dict) else {}
        path = str(dec.get("manifest_path") or "")
        # The manifest that decided, judged by identity rather than by location (Z-253): the producer now records the
        # file's basename and the digest of its bytes beside the path, so a session record copied out of its own folder
        # still names the bytes that decided. A record written before that identity existed carries only the path; it is
        # judged by the path's basename against the session's own provisional copy, whose digest the record already
        # carries and the check above already reads - the same file by name and content, never by where the copy now sits.
        dec_name, dec_sha = str(dec.get("manifest_name") or ""), str(dec.get("manifest_sha256") or "")
        has_identity = bool(dec_name or dec_sha)
        expected_sha = routes.get("repo_sha256_before") if in_tree else routes.get("provisional_sha256")
        identity_ok = has_identity and dec_name == manifest_name and bool(expected_sha) and dec_sha == expected_sha and (in_tree or dec_sha == b.get("prov_sha"))
        legacy_ok = not has_identity and last_name(path) == manifest_name and (in_tree or (bool(routes.get("provisional_sha256")) and routes.get("provisional_sha256") == b.get("prov_sha")))
        check("the decision the repository's own code made against the live core is hybrid for this cell, with the entry's split, not forced",
              dec.get("mode") == "hybrid" and dec.get("family") == KEY and dec.get("cell") == CELL["capability_cell"] == entry.get("capability_cell") and dec.get("forced") is False
              and list(dec.get("hybrid_components") or []) == split == claim_components and bool(split),
              f"decision {json.dumps(dec)[:300]}; the entry's split {split!r}, the baseline's {claim_components!r}")
        check("the decision was made by the manifest the session pointed the gateway at" + (" (named by its content, not by where the record now lives)" if has_identity else " (a pre-identity record: its name against the session's own provisional copy)"),
              identity_ok or legacy_ok,
              f"manifest_path {path!r}, manifest_name {dec_name!r}, manifest_sha256 {dec_sha[:12]!r}; expected {manifest_name!r} with digest {str(expected_sha)[:12]!r}"
              + ("" if in_tree else f", the session's copy reading {str(b.get('prov_sha'))[:12]!r}"))
        views = [v for v in (doc.get("health_views") or []) if isinstance(v, dict) and v.get("read_ok") is True]
        names = {str(v.get("native_routes_manifest")) for v in views}
        check("the gateway's own health names the same manifest at every boundary it was read (and was read at least once)",
              bool(views) and names == {manifest_name}, f"{len(views)} reading(s) name {sorted(names)}, expected {manifest_name!r}")

    # 3. the plan, the runners, the request, the one core
    def s_plan() -> None:
        missing, unknown = sorted(set(PLAN) - set(by_id)), sorted(set(by_id) - set(PLAN))
        wrong = sorted(i for i in by_id if i in PLAN and by_id[i]["kind"] != PLAN[i])
        check("every job the cell's plan names ran: c1 and c3 completions, c2 the cancel (a partial session is not the proof)", not missing and not unknown and not wrong,
              f"ran {sorted(by_id)}" + (f" | missing {missing}" if missing else "") + (f" | unknown {unknown}" if unknown else "") + (f" | wrong kind {wrong}" if wrong else ""))
        for leg in legs:
            r, i = leg["receipt"], leg["id"]
            check(f"{i}: the runner exited 0 and its own verdict on the receipt is PASS", leg.get("exit") == 0 and r.get("verdict") == "PASS",
                  f"runner exit {leg.get('exit')!r}, verdict {r.get('verdict')!r}, outcome {r.get('outcome')!r}")
            got = lc.request_of(r)
            check(f"{i}: the request is the baseline's frozen workload (model, prompt, negative, steps, resolution, seed, frames, format)", got == want_request,
                  "" if got == want_request else json.dumps({k: [got.get(k), want_request.get(k)] for k in set(got) | set(want_request) if got.get(k) != want_request.get(k)}, default=str)[:420])
        pids = {(leg["receipt"].get("core_vram") or {}).get("pid") for leg in legs}
        check("every job ran on the one core process the session started, and it was alive when the last job ended",
              len(pids) == 1 and None not in pids and 0 not in pids and pids == {doc.get("core_pid")} and doc.get("core_alive_at_end") is True,
              f"core pids in the receipts {sorted(p for p in pids if p is not None)}, session core {doc.get('core_pid')!r}, alive at the end {doc.get('core_alive_at_end')!r}")

    # 4. each completion: native hybrid, VSA, the split, the clip, the stamp
    def s_completions() -> None:
        committed = ((b.get("claim") or {}).get("qualification") or (b.get("claim") or {}).get("state")) if b.get("claim") else None
        ceiling = committed if lc.rank(committed) >= 0 else "build_verified"
        for leg in completions:
            r, i, res = leg["receipt"], leg["id"], result_of(leg["receipt"])
            mode = res.get("execution_mode") or r.get("execution_mode")
            check(f"{i}: completed on the hybrid route, on the zethus core, for this family and model",
                  r.get("outcome") == "job_completed" and mode == "hybrid" and r.get("execution_mode") == "hybrid" and res.get("engine") == CELL["engine"]
                  and res.get("family") == KEY and res.get("model_id") == CELL["model"],
                  f"outcome {r.get('outcome')!r}, execution_mode {mode!r}, engine {res.get('engine')!r}, family {res.get('family')!r}, model {res.get('model_id')!r}")
            check(f"{i}: the core produced no media itself and the worker's post-stage did (the core's product is the two latents, the clip is the gateway's)",
                  res.get("produced_media") is False and bool(res.get("output_file")) and bool(res.get("video_url")) and bool(r.get("media")),
                  f"produced_media {res.get('produced_media')!r}, output_file {res.get('output_file')!r}, video_url {res.get('video_url')!r}, media {'present' if r.get('media') else 'absent'}")
            routes_by = r.get("component_routes") or res.get("component_routes") or {}
            kernels = r.get("kernel_ids") or res.get("kernel_ids")
            check(f"{i}: the components ran where the route says (transformer native; text encoder and the two VAEs in the worker, the baseline's claim; the Veda route not used)",
                  routes_by.get("transformer") == "native" and routes_by.get("veda_predictor") == "not_used"
                  and all(routes_by.get(c) == "python_compatibility" for c in claim_components) and bool(claim_components)
                  and list(res.get("hybrid_components") or []) == split == claim_components,
                  f"component_routes {json.dumps(routes_by)[:240]}, hybrid_components {res.get('hybrid_components')!r} (entry {split!r}, baseline {claim_components!r})")
            att = res.get("attention") or {}
            check(f"{i}: VSA attention ran (the baseline's frozen mode) on the core's own VSA kernel, hip.gemm, hip.ops and hip.vsa were the core's kernels",
                  att.get("requested") == "auto" and att.get("ran") == frozen["attention"] == "vsa" and att.get("kernel") == "vsa" and res.get("attention_resolved") == frozen["attention"]
                  and list(kernels or []) == list(HYBRID_KERNELS) and bool(att.get("auto_reason")),
                  f"attention {json.dumps({k: att.get(k) for k in ('requested', 'ran', 'kernel')})}, resolved {res.get('attention_resolved')!r}, kernel_ids {kernels!r}, auto_reason {'present' if att.get('auto_reason') else 'absent'}")
            timing = res.get("timing") or {}
            check(f"{i}: the core ran the frozen sampler: {frozen['steps']} steps (none skipped), {frozen['frames']} frames, {frozen['width']}x{frozen['height']}, the sigma grid scaled by {frozen['grid_max_t']}, "
                  f"a step time for every step",
                  res.get("steps") == res.get("steps_requested") == frozen["steps"] and res.get("frames") == frozen["frames"] and res.get("width") == frozen["width"]
                  and res.get("height") == frozen["height"] and res.get("grid_max_t") == frozen["grid_max_t"] and len(timing.get("step_times_s") or []) == frozen["steps"]
                  and all(lc.is_number(s) and s > 0 for s in timing.get("step_times_s") or []),
                  f"steps {res.get('steps')!r}/{res.get('steps_requested')!r}, frames {res.get('frames')!r}, {res.get('width')!r}x{res.get('height')!r}, grid_max_t {res.get('grid_max_t')!r}, "
                  f"{len(timing.get('step_times_s') or [])} step times")
            vs, au = anchor_shapes["video"] or [], anchor_shapes["audio"] or []
            staged = res.get("staged") or {}
            geo = (res.get("staging") or {}).get("geometry") or {}
            check(f"{i}: the core's own account of the job's geometry is the baseline's anchor lattice (latent frames, grid and audio latents), the gateway staged the same",
                  len(vs) == 5 and len(au) == 4 and staged.get("latent_frames") == vs[2] and staged.get("latent_height") == vs[3] and staged.get("latent_width") == vs[4]
                  and staged.get("audio_latents") == au[3] and geo.get("latent_t") == vs[2] and geo.get("latent_h") == vs[3] and geo.get("latent_w") == vs[4]
                  and geo.get("audio_t") == au[3] and geo.get("frames") == frozen["frames"] and geo.get("fps") == frozen["fps"],
                  f"core {json.dumps({k: staged.get(k) for k in ('latent_frames', 'latent_height', 'latent_width', 'audio_latents')})}, staged {json.dumps(geo)[:200]}, anchor {vs} / {au}")
            hs = (res.get("staging") or {}).get("text_hidden_states") or {}
            shape = hs.get("shape")
            check(f"{i}: the worker's text pre-stage staged the encoder's output (a [1, tokens, {TEXT_HIDDEN}] tensor, digested), and the core read the same number of tokens",
                  isinstance(shape, list) and len(shape) == 3 and shape[0] == 1 and shape[2] == TEXT_HIDDEN and isinstance(shape[1], int) and shape[1] > 0 and bool(hs.get("sha256"))
                  and lc.is_number(hs.get("bytes")) and hs["bytes"] >= 2 * math.prod(shape) and staged.get("text_tokens") == shape[1],
                  f"shape {shape!r}, bytes {hs.get('bytes')!r}, core text_tokens {staged.get('text_tokens')!r}")
            media = r.get("media") or {}
            v, a = media.get("video") or {}, media.get("audio") or {}
            post = res.get("poststage") or {}
            frames_s = frozen["frames"] / frozen["fps"]
            geometry = (v.get("width") == frozen["width"] and v.get("height") == frozen["height"] and v.get("fps") == frozen["fps"] and v.get("codec") == frozen["export"]["codec"]
                        and v.get("pix_fmt") == frozen["export"]["pix_fmt"] and media.get("frames_decoded") == frozen["frames"] and not media.get("decode_errors")
                        and a.get("sample_rate") == audio_tol["sample_rate_exact"] and a.get("layout") == "stereo" and lc.is_number(media.get("duration_s"))
                        and abs(media["duration_s"] - frames_s) <= video["duration_seconds_tolerance"])
            check(f"{i}: the clip is the baseline's geometry, duration and audio ({frozen['width']}x{frozen['height']}, {frozen['frames']} frames decoded, {frozen['fps']:g} fps, "
                  f"{frames_s:.2f} s within {video['duration_seconds_tolerance']} s, {audio_tol['sample_rate_exact']} Hz stereo, a clean decode), and the post-stage says the same",
                  geometry and post.get("frames_decoded") == frozen["frames"] and post.get("audio_sample_rate") == audio_tol["sample_rate_exact"]
                  and lc.is_number(post.get("audio_samples")) and post["audio_samples"] > 0,
                  f"video {json.dumps(v)}, audio {json.dumps(a)}, decoded {media.get('frames_decoded')!r}, duration {media.get('duration_s')!r}, errors {media.get('decode_errors')!r}, poststage {json.dumps(post)}")
            check(f"{i}: the core's stamp on the job is the state a committed claim supports, never above it ({ceiling} here: "
                  f"{'the family has a committed claim' if lc.rank(committed) >= 0 else 'no claim file is committed for the family'})",
                  lc.rank(res.get("qualification")) >= 0 and lc.rank(res.get("qualification")) <= lc.rank(ceiling), f"result.qualification {res.get('qualification')!r}, ceiling {ceiling!r}")
            if in_tree:
                minimum = (repo_table or {}).get("minimum_qualification")
                check(f"{i}: in-tree, the core's stamp reaches the table's minimum (else the gateway would not have routed it)", lc.rank(res.get("qualification")) >= lc.rank(minimum) >= 0,
                      f"result.qualification {res.get('qualification')!r}, minimum {minimum!r}")

    # 5. the worker's own text pre-stage, the cache, the determinism of the two completions, the latent files
    def s_prestage() -> None:
        c1, c3 = by_id.get("c1"), by_id.get("c3")
        key = lambda leg: ((leg["receipt"].get("result") or {}).get("staging") or {}).get("text_cache", {}).get("key")  # noqa: E731
        states = lambda leg: (((leg["receipt"].get("result") or {}).get("staging") or {}).get("text_hidden_states") or {}).get("sha256")  # noqa: E731
        if c1 is not None:
            f1 = fx["c1"]
            check("c1: the first job encoded - the text cache missed and the encode phase was timed (the worker's own pre-stage ran the encoder)",
                  f1["hit"] is False and lc.is_number(f1["prestage_phases_ms"].get("encode_ms")) and f1["prestage_phases_ms"]["encode_ms"] > 0, f"hit {f1['hit']!r}, phases {f1['prestage_phases_ms']!r}")
        if c3 is not None:
            f3 = fx["c3"]
            check("c3: the text cache hit - no encode phase ran (the bytes staged are the cache's)", f3["hit"] is True and "encode_ms" not in f3["prestage_phases_ms"],
                  f"hit {f3['hit']!r}, phases {f3['prestage_phases_ms']!r}")
        if c1 is not None and c3 is not None:
            check("c1 and c3 share the cache key and the staged text bytes (a hit stages what the encode made)",
                  bool(key(c1)) and key(c1) == key(c3) and bool(states(c1)) and states(c1) == states(c3), f"key {str(key(c1))[:12]} | {str(key(c3))[:12]}, states {str(states(c1))[:12]} | {str(states(c3))[:12]}")
        for kind in ("video", "audio"):
            d1, d3 = (digest(c1, kind) if c1 else None), (digest(c3, kind) if c3 else None)
            check(f"{kind}: c1 and c3 have byte-identical output latents (the core is deterministic across a cache hit and a cancel)", bool(d1) and d1 == d3,
                  f"c1 {str(d1)[:12]} | c3 {str(d3)[:12]}")

        def find_latent(receipt: dict, kind: str) -> Path | None:
            res = result_of(receipt)
            names = [((receipt.get("latents") or {}).get(kind) or {}).get("source"), ((res.get("latents") or {}).get(kind) or {}).get("source"),
                     str(Path((res.get("staging_retained") or {}).get("dir") or "") / f"{kind}_latent.safetensors") if (res.get("staging_retained") or {}).get("dir") else None]
            for name in [n for n in names if n]:
                for root in b["roots"]:
                    candidate = Path(name) if Path(name).is_absolute() else root / name
                    if candidate.is_file():
                        return candidate
            return None

        for leg in completions:
            r, i = leg["receipt"], leg["id"]
            retained = (result_of(r).get("staging_retained") or {})
            check(f"{i}: the gateway kept the job's staging directory (ZETHUS_KEEP_H3_STAGING) and names it", bool(retained.get("dir")) and retained.get("reason") == "ZETHUS_KEEP_H3_STAGING",
                  f"staging_retained {json.dumps(retained)}")
            for kind in ("video", "audio"):
                what = f"{i}: the {kind} latent file is there, matches the digest its receipt names (sha256 of its float32 bytes), has the baseline's anchor shape, is finite and not all zero"
                path = find_latent(r, kind)
                if path is None:
                    check(what, False, f"no file for {((r.get('latents') or {}).get(kind) or {}).get('source')!r}")
                    continue
                try:
                    values, header = read_tensor(path)
                except (OSError, ValueError, KeyError) as exc:
                    check(what, False, f"{type(exc).__name__}: {exc}")
                    continue
                stats = describe(values)
                actual = tensor_digest(values)
                named = (r.get("latents") or {}).get(kind) or {}
                inner = ((result_of(r).get("latents") or {}).get(kind) or {})
                check(what, actual == named.get("sha256") == inner.get("sha256") and stats["finite"] and not stats["all_zero"] and list(header.get("shape") or []) == list(anchor_shapes[kind] or [])
                      and named.get("shape") == list(anchor_shapes[kind] or []),
                      f"{stats['count']} values, {stats['nonfinite']} not finite, max |x| {stats['max_abs']:.4g}, shape {header.get('shape')} (anchor {anchor_shapes[kind]}), digest {actual[:12]} vs {str(named.get('sha256'))[:12]}")

    # 6. the memory bar, every job
    def s_memory() -> None:
        for leg in legs:
            r, i, res = leg["receipt"], leg["id"], result_of(leg["receipt"])
            v, cv = r.get("vram") or {}, r.get("core_vram") or {}
            events = r.get("event_counts") or {}
            check(f"{i}: the judged shared spill is 0.0 MB, the accounting is named and nothing flagged a violation",
                  lc.is_number(v.get("peak_shared_spill_mb")) and v["peak_shared_spill_mb"] == 0.0 and v.get("shared_accounting") == "pinned" and r.get("vram_shared_mb") == 0.0
                  and "vram_violation" not in events and isinstance(v.get("samples"), int) and v["samples"] >= 3,
                  f"peak spill {v.get('peak_shared_spill_mb')!r} MB, accounting {v.get('shared_accounting')!r}, vram_shared_mb {r.get('vram_shared_mb')!r}, "
                  f"vram_violation events {events.get('vram_violation', 0)}, samples {v.get('samples')!r}")
            check(f"{i}: the core's own counters were sampled and show it held the card's memory (past {CELL['core_floor_mb']:.0f} MB, an idle core's few hundred)",
                  isinstance(cv.get("samples"), int) and cv["samples"] >= 2 and lc.is_number(cv.get("peak_dedicated_mb")) and cv["peak_dedicated_mb"] >= CELL["core_floor_mb"],
                  f"core pid {cv.get('pid')!r}, {cv.get('samples')!r} samples, peak dedicated {cv.get('peak_dedicated_mb')!r} MB")
            shared = lc.core_shared_judgement(cv, None)
            check(f"{i}: the core's own shared GPU memory is inside the standing formula (shared - {lc.CORE_PINNED_BOUND_MB:.0f} MB contract bound - {lc.CORE_SHARED_FLOOR_MB:.0f} MiB floor is 0.0)",
                  shared["within"], shared["detail"])
            figures = {k: x for k, x in (("worker", v.get("peak_dedicated_mb")), ("core sampled", cv.get("peak_dedicated_mb")), ("core result", res.get("vram_dedicated_peak_mb")))
                       if lc.is_number(x)}
            check(f"{i}: peak dedicated memory is within the baseline's cap ({cap_mb:.0f} MB) - the worker's, the core's sampled and the core's own reported peak",
                  "core sampled" in figures and max(figures.values()) <= cap_mb, ", ".join(f"{k} {x}" for k, x in figures.items()) + " MB")

    # 7. the cancel
    def s_cancel() -> None:
        cx = by_id.get("c2")
        if cx is None:
            return
        r = cx["receipt"]
        cancel = r.get("cancel") or {}
        trig = cancel.get("trigger") or {}
        want_status, _, want_step = cancel_at.partition(":")
        check(f"c2: the job ended cancelled on the requested step ({cancel_at}) inside the frozen {frozen['steps']}-step denoise and produced no clip",
              r.get("outcome") == "job_cancelled" and cancel.get("requested") == cancel_at and trig.get("status") == want_status and lc.is_number(trig.get("step"))
              and trig["step"] >= int(want_step or 0) and trig.get("total_steps") == frozen["steps"] and cancel.get("http") == 200 and not result_of(r).get("produced_media")
              and not r.get("media") and (r.get("event_counts") or {}).get("cancel_ack", 0) >= 1,
              f"outcome {r.get('outcome')!r}, requested {cancel.get('requested')!r}, fired on {json.dumps(trig)}, http {cancel.get('http')!r}, cancel_ack {(r.get('event_counts') or {}).get('cancel_ack', 0)}")
        latency = r.get("cancel_latency_ms")
        wanted = f"cancel unwound within {int(cancel_ms)} ms"
        runner_held = any(c.get("name") == wanted and c.get("ok") is True for c in (r.get("checks") or []))
        check(f"c2: the cancel unwound within the baseline's bound ({cancel_ms:g} ms), and the runner held it to the same bound",
              lc.is_number(latency) and latency <= cancel_ms and runner_held, f"cancel_latency_ms {latency!r}, the runner's own check {wanted!r} {'present and green' if runner_held else 'missing or red'}")

    # 8. the machine's conditions
    def s_conditions() -> None:
        for leg in legs:
            r, i = leg["receipt"], leg["id"]
            cpu = cpu_summary(r)
            ram = ((r.get("conditions") or {}).get("host_ram") or {})
            before, after = ram.get("before_dispatch") or {}, ram.get("after_job") or {}
            check(f"{i}: the machine's CPU load and host RAM were recorded around the job (msg-031, Z-195)",
                  cpu["recorded"] and lc.is_number(before.get("available_mb")) and lc.is_number(after.get("available_mb")),
                  (f"cpu before {cpu['before_mean_pct']}% / during {cpu['during_mean_pct']}%" if cpu["recorded"] else f"cpu not recorded: {cpu['error'] or 'no windows'}")
                  + f" | RAM available {before.get('available_mb')} -> {after.get('available_mb')} MB")

    # 9. the core's own log
    def s_core_log() -> None:
        # the core announces itself with one JSON line on its STDOUT (native/core/src/cli.cpp: out << ready.str()) and prints its startup lines, the VSA one included, on its STDERR
        text, out = b.get("core_log"), b.get("core_out")
        check("the core's own logs (core_stdout.log: the ready event; core_stderr.log: the startup lines; both beside legs.json) show it started with FastH3's VSA attention, the family's one mode",
              text is not None and out is not None and "core_ready" in out and VSA_LOG_LINE in text,
              ("no core stderr log beside legs.json" if text is None else "no core stdout log beside legs.json" if out is None
               else f"stdout: core_ready {'core_ready' in out}; stderr: {len(text.splitlines())} line(s), VSA line {VSA_LOG_LINE in text}"))

    # 10. the record's own health, and who held the card
    def s_health() -> None:
        errors = doc.get("record_errors")
        check("the session's record was written without a failed read (record_errors is empty): a read that failed is named there, never a silent zero",
              isinstance(errors, list) and not errors, f"record_errors {errors!r}")
        check(f"the record is version {RECORD_VERSION}, the one this check reads", doc.get("record_version") == RECORD_VERSION, f"record_version {doc.get('record_version')!r}")
        problems = lc.ledger_faults(doc.get("ledgers"), ledger_legs, doc.get("core_pid"))
        check("the session read who holds the card, by process, before and after every job (gpu_ledger.py: the counters the lease reads), and every reading is sound", not problems,
              ("; ".join(problems[:4]) + (f" (and {len(problems) - 4} more)" if len(problems) > 4 else "")) if problems else f"{len(doc.get('ledgers') or [])} readings")

    # 11. the post-steps: the reference, the anchor measurement, the gate
    def s_post() -> None:
        post, ref = b.get("post"), b.get("reference")
        check(f"the post-steps' record exists, is version {POST_VERSION}, is this session's, and records no failed or skipped step",
              isinstance(post, dict) and post.get("record_version") == POST_VERSION and post.get("cell") == KEY and post.get("tag") == doc.get("tag") and post.get("skipped") is False
              and post.get("errors") == [], "no post.json" if not isinstance(post, dict) else f"version {post.get('record_version')!r}, cell {post.get('cell')!r}, tag {post.get('tag')!r}, skipped {post.get('skipped')!r}, errors {post.get('errors')!r}")
        if not isinstance(post, dict):
            return
        rows = {row.get("id"): row for row in post.get("legs") or [] if isinstance(row, dict)}
        receipts = {leg["id"]: str(Path(leg["receipt"]["_path"])) for leg in legs}
        check("the post-steps ran for every completion the session made, and for no other job", set(rows) == {leg["id"] for leg in completions}, f"post-steps for {sorted(rows)}, completions {sorted(leg['id'] for leg in completions)}")
        reference = post.get("reference") if isinstance(post.get("reference"), dict) else None
        want_ref = ["native\\tools\\h3_native_reference.py", "--job", f"gateway_c1={receipts.get('c1')}", "--job", f"gateway_c3={receipts.get('c3')}", "--tag", f"{doc.get('tag')}_native_reference",
                    "--out", str((reference or {}).get("path"))]
        check("the determinism reference was built from c1's and c3's own receipts (the command line, the exit, the file)",
              reference is not None and args_equal(reference.get("args"), want_ref) and reference.get("exit") == 0 and reference.get("written") is True and isinstance(ref, dict)
              and ref.get("receipt") == REFERENCE_SCHEMA, f"args {reference.get('args') if reference else None!r}, exit {reference.get('exit') if reference else None!r}, written {reference.get('written') if reference else None!r}")
        jobs = (ref or {}).get("jobs") or {}
        verdict = (ref or {}).get("verdict") or {}
        check("the reference compares exactly the two completions, as drive paths gateway_c1 and gateway_c3", sorted(jobs) == sorted(REFERENCE_JOBS), f"jobs {sorted(jobs)}")
        for name, leg_id in zip(REFERENCE_JOBS, ("c1", "c3")):
            job, leg = jobs.get(name) or {}, by_id.get(leg_id)
            if leg is None:
                continue
            r, res = leg["receipt"], result_of(leg["receipt"])
            src = job.get("source") or {}
            clip = res.get("output_file")
            clip_ok = bool(clip) and Path(str(clip)).is_file() and (job.get("mp4") or {}).get("sha256") == sha256_of(Path(str(clip)))
            check(f"{leg_id}: the reference's files are this job's own (its receipt and job id, its two latents by digest of their float32 bytes, its clip by file digest)",
                  src.get("job_id") == r.get("job_id") and norm(src.get("receipt")) == norm(receipts[leg_id]) and (job.get("output_video_latent") or {}).get("data_sha256") == digest(leg, "video")
                  and (job.get("output_audio_latent") or {}).get("data_sha256") == digest(leg, "audio") and clip_ok,
                  f"job {src.get('job_id')!r} vs {r.get('job_id')!r}, video {str((job.get('output_video_latent') or {}).get('data_sha256'))[:12]} vs {str(digest(leg, 'video'))[:12]}, "
                  f"audio {str((job.get('output_audio_latent') or {}).get('data_sha256'))[:12]} vs {str(digest(leg, 'audio'))[:12]}, clip digest {'matches' if clip_ok else 'does not match or the clip is gone'}")
            v, a = job.get("video") or {}, job.get("audio") or {}
            check(f"{leg_id}: the reference's own decode of the clip (ffmpeg, independent of the runner's probe) is the baseline's geometry and audio",
                  v.get("frames") == frozen["frames"] and v.get("width") == frozen["width"] and v.get("height") == frozen["height"] and v.get("fps") == frozen["fps"]
                  and a.get("sample_rate") == audio_tol["sample_rate_exact"] and a.get("layout") == "stereo", f"video {json.dumps({k: v.get(k) for k in ('frames', 'width', 'height', 'fps')})}, audio {json.dumps({k: a.get(k) for k in ('sample_rate', 'layout')})}")
        flags = {k: verdict.get(k) for k in ("latents_finite", "latents_byte_identical", "audio_byte_identical", "frames_byte_identical", "mp4_byte_identical", "byte_identical_runs")}
        check("the reference reports finite latents and byte-identical runs (latents, audio, decoded frames, mp4), as the gate's determinism arm requires",
              verdict.get("latents_finite") is True and verdict.get("byte_identical_runs") is True, json.dumps(flags) + (f" | {verdict.get('note')}" if verdict.get("note") else ""))
        c2 = by_id.get("c2")
        for leg in completions:
            i, r = leg["id"], leg["receipt"]
            row = rows.get(i)
            if row is None:
                continue
            retained = str((result_of(r).get("staging_retained") or {}).get("dir") or "")
            merged = b["merged"].get(i)
            want_cmp = ["native\\tools\\h3_latent_compare.py", "--video", f"{retained}\\video_latent.safetensors", "--audio", f"{retained}\\audio_latent.safetensors", "--anchor", "",
                        "--merge-into", receipts[i], "--out", str(row.get("merged"))]
            got_cmp = list(row.get("compare_args") or [])
            if "--anchor" in got_cmp and got_cmp.index("--anchor") + 1 < len(got_cmp):
                want_cmp[want_cmp.index("--anchor") + 1] = got_cmp[got_cmp.index("--anchor") + 1]
            if i == "c1" and c2 is not None:
                want_cmp += ["--cancel-receipt", receipts["c2"]]
            check(f"{i}: the anchor measurement was made on this job's own retained latents and merged into its own receipt (the command line, the exit)",
                  norm(row.get("retained_dir")) == norm(retained) and args_equal(got_cmp, want_cmp) and row.get("compare_exit") == 0 and last_name(got_cmp[got_cmp.index("--anchor") + 1] if "--anchor" in got_cmp else "") == "h3_fasth3_omni_short_latents.pt",
                  f"retained {row.get('retained_dir')!r} vs {retained!r}, exit {row.get('compare_exit')!r}, args {got_cmp!r}")
            lcmp = (merged or {}).get("latent_compare") or {}
            cand, anc = lcmp.get("candidate") or {}, lcmp.get("anchor") if isinstance(lcmp.get("anchor"), str) else None
            own = {k: v for k, v in r.items() if k not in MERGE_KEYS and k != "_path"}
            theirs = {k: v for k, v in (merged or {}).items() if k not in MERGE_KEYS}
            c2_ms = None
            if c2 is not None and lc.is_number((c2["receipt"].get("cancel") or {}).get("seconds_to_terminal_event")):
                c2_ms = round(float(c2["receipt"]["cancel"]["seconds_to_terminal_event"]) * 1000.0, 1)
            check(f"{i}: the merged receipt is this job's receipt plus the measurement, made on its own latents ({{video, audio}} digests) against the baseline's anchor dump"
                  + (" and carrying c2's cancel latency" if i == "c1" else ""),
                  merged is not None and own == theirs and lcmp.get("schema") == COMPARE_SCHEMA
                  and all((cand.get(k) or {}).get("sha256") == digest(leg, k) and norm((cand.get(k) or {}).get("path")) == norm(f"{retained}\\{k}_latent.safetensors") for k in ("video", "audio"))
                  and bool(anc) and last_name(anc) == "h3_fasth3_omni_short_latents.pt" and (i != "c1" or c2 is None or merged.get("cancel_latency_ms") == c2_ms)
                  and lc.is_number(((merged or {}).get("quality") or {}).get("tensor", {}).get("latent_cosine_video")),
                  "no merged receipt" if merged is None else f"same receipt {own == theirs}, schema {lcmp.get('schema')!r}, candidate digests "
                  f"{[str((cand.get(k) or {}).get('sha256'))[:12] for k in ('video', 'audio')]} vs {[str(digest(leg, k))[:12] for k in ('video', 'audio')]}, anchor {anc!r}, cancel_latency {merged.get('cancel_latency_ms')!r} vs {c2_ms!r}")
            want_gate = ["tools\\ops\\probe_phase3_gate.py", "--baseline", CELL["baseline"], "--receipt", str(row.get("merged")), "--anchor", CELL["anchor_receipt"]]
            if i == "c1" and c2 is not None:
                want_gate += ["--cancel-receipt", receipts["c2"]]
            if reference and reference.get("written"):
                want_gate += ["--native-reference", str(reference.get("path"))]
            gv = gate_view(b["gate_text"].get(i))
            tally = gv.get("tally")
            check(f"{i}: the Phase 3 gate ran on the merged receipt with the baseline, the anchor, " + ("the cancel receipt and " if i == "c1" else "") + "the determinism reference, and passed (no failing line, a tally of zero)",
                  args_equal(row.get("gate_args"), want_gate) and row.get("gate_exit") == 0 and gv.get("read") is True and tally is not None and tally[0] > 0 and tally[1] == 0 and not gv.get("fails"),
                  f"args {row.get('gate_args')!r}, exit {row.get('gate_exit')!r}, tally {tally!r}, failing lines {(gv.get('fails') or [])[:2]!r}" if gv.get("read") else "no gate log")
            arms = {"latent envelope": gv.get("envelope"), "anchor": gv.get("anchor"), "determinism reference": gv.get("reference")}
            if i == "c1":
                arms["cancel budget"] = gv.get("cancel")
            check(f"{i}: the gate's log shows the arms ran - " + ", ".join(arms), gv.get("read") is True and all(arms.values()), ", ".join(f"{k} {'ran' if v else 'MISSING'}" for k, v in arms.items()))

    for name, fn in (("the session's record", s_record), ("the route", s_routes), ("the plan", s_plan), ("the completions", s_completions), ("the pre-stage", s_prestage), ("the memory bar", s_memory),
                     ("the cancel", s_cancel), ("the conditions", s_conditions), ("the core's log", s_core_log), ("the record's health", s_health), ("the post-steps", s_post)):
        section(name, fn)

    report = {"cell": KEY, "ticket": CELL["ticket"],
              "legs": [{"id": leg["id"], "kind": leg["kind"], "job_id": leg["receipt"].get("job_id"), "receipt": leg["receipt"].get("_path"), **fx[leg["id"]],
                        "host_memory_before": leg.get("host_memory_before"), "latent_sha256": {k: digest(leg, k) for k in ("video", "audio")}, "job_record": leg.get("job_record")}
                       for leg in legs]}
    report["readings"] = readings(b, fx)
    report["core_readings"] = core_readings(legs, baseline)
    report["ledger_readings"] = lc.ledger_readings(doc.get("ledgers"), fx, ledger_legs)
    return checks, report


# ---------------------------------------------------------------------------------------------------- the readings (never judged)
def readings(b: dict, fx: dict[str, dict]) -> dict:
    """What the session reads off the receipts and the post-steps' files."""
    baseline = b["baseline"]
    speed = baseline["tolerances"]["speed"]
    anchor = baseline.get("anchor") or {}
    env = baseline["tolerances"].get("latent_envelope") or {}
    ceiling, legacy = speed.get("converged_step_s_max"), anchor.get("legacy_converged_step_s")
    ratio = lambda a, c: round(a / c, 2) if lc.is_number(a) and lc.is_number(c) and c else None  # noqa: E731
    per = {}
    for leg_id, f in fx.items():
        per[leg_id] = {"converged_step_s": f.get("converged_step_s"), "step_times_s": f.get("step_times_s"), "ceiling_ratio": ratio(f.get("converged_step_s"), ceiling),
                       "legacy_ratio": ratio(f.get("converged_step_s"), legacy), "end_to_end_s": f.get("end_to_end_s"), "dispatch_to_started_s": f.get("dispatch_to_started_s"),
                       "prestage_ms": f.get("prestage_ms"), "prestage_phases_ms": f.get("prestage_phases_ms"), "cold_load_ms": f.get("cold_load_ms"), "denoise_ms": f.get("denoise_ms"),
                       "vae_decode_ms": f.get("vae_decode_ms"), "audio_vae_ms": f.get("audio_vae_ms"), "mux_ms": f.get("mux_ms")}
    measured = {}
    for leg_id, merged in (b.get("merged") or {}).items():
        t = ((merged or {}).get("quality") or {}).get("tensor") or {}
        gv = gate_view((b.get("gate_text") or {}).get(leg_id))
        measured[leg_id] = {"video_cosine": t.get("latent_cosine_video"), "audio_cosine": t.get("latent_cosine_audio"), "std_rel_dev": t.get("latent_std_rel_dev"),
                            "abs_max_rel_dev": t.get("latent_abs_max_rel_dev"), "digest_equal_video": t.get("digest_equal_video"), "digest_equal_audio": t.get("digest_equal_audio"),
                            "gate_speed_line": gv.get("speed"), "gate_tally": gv.get("tally")}
    return {"speed_ceiling_s": ceiling, "legacy_converged_step_s": legacy, "per_leg": per, "envelope": {"video_cosine_min": env.get("video_cosine_min"), "audio_cosine_min": env.get("audio_cosine_min"),
            "std_rel_dev_max": env.get("std_rel_dev_max"), "dense_control_cosine_min": env.get("dense_control_cosine_min"), "status": env.get("status")}, "measured": measured}


def core_readings(legs: list[dict], baseline: dict) -> dict:
    """Per leg, the core's own counters (the runner's sampling of its process) beside the baseline's literal core_shared_mb_max and the standing formula the judge holds."""
    literal = (baseline["tolerances"]["memory"] or {}).get("core_shared_mb_max")
    out = {}
    for leg in legs:
        cv = leg["receipt"].get("core_vram") or {}
        judged = lc.core_shared_judgement(cv, None)
        shared = cv.get("peak_shared_mb")
        out[leg["id"]] = {"kind": leg["kind"], "peak_dedicated_mb": cv.get("peak_dedicated_mb"), "peak_shared_mb": shared, "samples": cv.get("samples"), "literal_bar_mb": literal,
                          "above_literal_bar": bool(lc.is_number(shared) and lc.is_number(literal) and shared > literal), "judged_spill_mb": judged["excess_mb"], "judged_within": judged["within"],
                          "allowance_mb": lc.CORE_SHARED_FLOOR_MB + lc.CORE_PINNED_BOUND_MB}
    return out


def table_lines(report: dict) -> list[str]:
    return lc.table({"legs": [dict(j, **{k: j.get(k) for k in ("core_peak_mb", "core_shared_mb")}) for j in report["legs"]]})


def reading_lines(rd: dict) -> list[str]:
    f2 = lambda v: "-" if not lc.is_number(v) else f"{v:,.2f}"  # noqa: E731
    f1 = lambda v: "-" if not lc.is_number(v) else f"{v:,.1f}"  # noqa: E731
    out = [f"  [READ] speed: the baseline's converged-step ceiling is {f2(rd['speed_ceiling_s'])} s/step (the Z-148 legacy VSA reference's, {f2(rd['legacy_converged_step_s'])}); the Phase 3 gate judges it"]
    for leg_id, p in rd["per_leg"].items():
        steps = ", ".join(f"{s:.1f}" for s in p["step_times_s"] or []) or "-"
        out.append(f"  [READ] {leg_id} the core's step times (s): {steps}; the converged step {f2(p['converged_step_s'])} s = {p['ceiling_ratio']}x the ceiling, {p['legacy_ratio']}x the legacy reference; "
                   f"wall {f1(p['end_to_end_s'])} s, dispatch to started {f2(p['dispatch_to_started_s'])} s")
        phases = ", ".join(f"{k} {v:g}" for k, v in (p["prestage_phases_ms"] or {}).items()) or "none (a pre-stage without a breakdown)"
        out.append(f"  [READ] {leg_id} the worker's pre-stage {f1(p['prestage_ms'])} ms by phase (ms): {phases}; the core's cold load {f1(p['cold_load_ms'])} ms, denoise {f1(p['denoise_ms'])} ms; "
                   f"the post-stage: video VAE {f1(p['vae_decode_ms'])} ms, audio VAE {f1(p['audio_vae_ms'])} ms, mux {f1(p['mux_ms'])} ms")
    env = rd["envelope"]
    for leg_id, m in rd["measured"].items():
        out.append(f"  [READ] {leg_id} against the Z-148 legacy VSA anchor: video cosine {m['video_cosine']} (ratified envelope floor {env['video_cosine_min']}), audio cosine {m['audio_cosine']} "
                   f"(floor {env['audio_cosine_min']}), std rel dev {m['std_rel_dev']} (max {env['std_rel_dev_max']}), abs_max rel dev {m['abs_max_rel_dev']} (not judged on this family), "
                   f"digests equal: video {m['digest_equal_video']}, audio {m['digest_equal_audio']}; the gate's tally {m['gate_tally']}" + (f"; {m['gate_speed_line']}" if m["gate_speed_line"] else ""))
    return out


def core_reading_lines(cr: dict) -> list[str]:
    f1 = lambda v: "-" if not lc.is_number(v) else f"{v:,.1f}"  # noqa: E731
    out = []
    for leg_id, c in cr.items():
        above = "ABOVE" if c["above_literal_bar"] else "within"
        out.append(f"  [READ] {leg_id} the core's own counters: peak dedicated {f1(c['peak_dedicated_mb'])} MB over {c['samples']} samples, peak shared {f1(c['peak_shared_mb'])} MB - {above} the baseline's literal "
                   f"core_shared_mb_max ({f1(c['literal_bar_mb'])} MB), which is the raw counter; the judged bar is the standing formula (the allowance {f1(c['allowance_mb'])} MB: the 256 MiB floor and the "
                   f"80 MB pinned contract bound, Z-281) and reads a judged spill of {f1(c['judged_spill_mb'])} MB")
    return out


# ---------------------------------------------------------------------------------------------------- the self-test: a synthetic session on disk
def _synthetic_ledgers(core_pid: int, leg_ids: list[str]) -> list[dict]:
    """Ledgers as gpu_ledger.py writes them (made by its own `build`), one before and one after every job."""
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


def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")


TINY = {"video": [1, 2, 3, 2, 2], "audio": [1, 2, 2, 5]}          # the synthetic session's latent lattice (the judge reads the shapes from the baseline it is given)


def build_synthetic(root: Path, baseline: dict, repo_table: dict, manifest: dict) -> Path:
    """A clean three-job session on disk under `root`: legs.json, post.json, three receipts shaped like the runner's, the retained latents, a clip, the merged receipts, the gate logs,
    the reference, the core's log, the poll gauge, the tables. Returns legs.json's path. The baseline written is the real one with the anchor shapes made tiny."""
    run, session = root / "run", root / "session"
    # The fixture's premise is the family's first native session: an entry below the table's floor, lowered for the one
    # run. The live entry has since earned e2e_verified (msg-119) and floor_copy rightly refuses it, so the copy the
    # fixture writes stamps the entry build_verified - the state that session ran under - whatever the repository's
    # entry reads today (the in-tree scenarios judge the promoted world). Deriving the fixture from the live state is
    # what broke this self-test at the promotion (Z-296, the Z-291 cure).
    repo_table = copy.deepcopy(repo_table)
    route_entry(repo_table)["qualification"] = "build_verified"
    if not other_cells(repo_table):
        repo_table["routes"].insert(2, {
            "family": KEY,
            "capability_cell": "linux+gfx1100",
            "mode": "hybrid",
            "hybrid_components": list(route_entry(repo_table)["hybrid_components"]),
            "accepts": {"kind": "h3_staged"},
            "qualification": "e2e_verified",
            "reason": "synthetic other cell for cell-rule verification",
        })
    bl = copy.deepcopy(baseline)
    bl["anchor"]["video_latent_shape"], bl["anchor"]["audio_latent_shape"] = list(TINY["video"]), list(TINY["audio"])
    frozen = bl["frozen"]
    _write_json(run / CELL["baseline"], bl)
    _write_json(run / "backend" / "app" / "engine" / "ipc" / "native_routes.json", repo_table)
    _write_json(run / str(bl["manifest"]["path"]), manifest)
    prov = floor_copy_cell(repo_table)
    prov_path = session / "native_routes.provisional.json"
    _write_json(prov_path, prov)
    prov_sha = hashlib.sha256(prov_path.read_bytes()).hexdigest()
    split = list(route_entry(repo_table)["hybrid_components"])
    values = {"video": [0.1 * ((i % 7) - 3) for i in range(math.prod(TINY["video"]))], "audio": [0.05 * ((i % 5) - 2) for i in range(math.prod(TINY["audio"]))]}
    cpu = {"schema": "zethus.cpu_load/1", "windows": {"before_dispatch": {"n": 3, "mean_pct": 4.0, "max_pct": 9.0}, "during_job": {"n": 20, "mean_pct": 11.0, "max_pct": 30.0}}}
    ram = {"before_dispatch": {"total_mb": 65000.0, "available_mb": 38000.0, "used_pct": 41}, "after_job": {"total_mb": 65000.0, "available_mb": 30000.0, "used_pct": 53}}
    common_vram = {"cap_mb": 20876.0, "shared_limit_mb": 0.0, "shared_accounting": "pinned", "shared_floor_mb": 256.0, "samples": 40, "peak_dedicated_mb": 15900.0, "peak_shared_spill_mb": 0.0,
                   "peak_shared_process_mb": 0.0, "adapter_before": {"dedicated_mb": 2354.9, "shared_mb": 202.5}, "adapter_after": {"dedicated_mb": 5652.0, "shared_mb": 324.1}}
    request = {"model_id": CELL["model"], "prompt": frozen["prompt"], "negative_prompt": "", "steps": frozen["steps"], "resolution": f"{frozen['width']}x{frozen['height']}",
               "seed": frozen["seed"], "format": "h264", "frames": frozen["frames"]}
    receipts_dir = run / "outputs" / "receipts"
    legs_doc, receipts = [], {}
    for index, (leg_id, kind) in enumerate(PLAN.items()):
        job_id = f"zethus_job_{leg_id}"
        rpath = receipts_dir / f"20261101-0{index}0000_z253_fasth3_{leg_id}.json"
        receipt = {"receipt": "zethus.generation-proof/v1", "job_id": job_id, "request": copy.deepcopy(request), "verdict": "PASS", "vram": copy.deepcopy(common_vram), "vram_shared_mb": 0.0,
                   "conditions": {"cpu_load": copy.deepcopy(cpu), "host_ram": copy.deepcopy(ram)},
                   "core_vram": {"pid": 4242, "samples": 12, "peak_dedicated_mb": 2712.0, "peak_shared_mb": 53.4},
                   "timing": {"end_to_end_s": 190.0 - 30.0 * index, "dispatch_to_started_s": 3.0 + 0.1 * index},
                   "event_counts": {"snapshot": 1, "job_started": 1, "vram": 39, "step_progress": 13, "job_released": 1}}
        if kind == "completion":
            hit = leg_id == "c3"
            staging_dir = run / "Temp" / "ipc_staging" / job_id
            clip = run / "outputs" / "videos" / f"{job_id}_audio.mp4"
            clip.parent.mkdir(parents=True, exist_ok=True)
            clip.write_bytes(b"synthetic mp4 bytes " + job_id.encode())
            latents = {}
            for k in ("video", "audio"):
                file = staging_dir / f"{k}_latent.safetensors"
                _write_tensor(file, values[k], TINY[k])
                arr = array("f", values[k])
                latents[k] = {"sha256": tensor_digest(arr), "shape": list(TINY[k]), "dtype": "F32", "source": str(file), "finite": True, "abs_max": 0.3, "mean": 0.0, "std": 0.2}
            vs, au = TINY["video"], TINY["audio"]
            phases = {"conditioning_ms": 10.0, "noise_draw_ms": 400.0, "stage_write_ms": 90.0, "flush_ms": 120.0} if hit else {"conditioning_ms": 10.0, "encode_ms": 9000.0, "noise_draw_ms": 400.0,
                                                                                                                              "stage_write_ms": 90.0, "flush_ms": 120.0}
            steps = [26.6, 19.1, 16.4, 15.0, 14.3, 13.9, 13.6, 13.4]
            result = {"family": KEY, "model_id": CELL["model"], "seed": frozen["seed"], "steps": frozen["steps"], "steps_requested": frozen["steps"], "frames": frozen["frames"],
                      "width": frozen["width"], "height": frozen["height"], "execution_mode": "hybrid", "engine": "zethus-core", "workload": "fasth3_pdd_euler", "grid_max_t": frozen["grid_max_t"],
                      "pdd_plans": 2, "qualification": "build_verified", "produced_media": False, "backend": {"name": "hip", "vendor": "amd", "version": "0.1.0", "device": True},
                      "kernel_ids": list(HYBRID_KERNELS), "component_routes": {"transformer": "native", "veda_predictor": "not_used", "video_vae": "python_compatibility",
                                                                                 "audio_vae": "python_compatibility", "text_encoder": "python_compatibility"},
                      "activation": "bf16", "attention": {"requested": "auto", "ran": "vsa", "kernel": "vsa", "auto_reason": "this family declares only the sparse attention mode 'vsa'"},
                      "timing": {"prestage_ms": 9700.0, "denoise_ms": 120000.0, "total_ms": 125000.0, "cold_load_ms": 31000.0, "setup_ms": 800.0, "step_times_s": list(steps)},
                      "phase_ms": {"cold_load": 31000.0, "text_encode": 800.0, "denoise": 120000.0, "export": 40.0, "end_to_end": 125000.0}, "vram_dedicated_peak_mb": 2627.4,
                      "latents": copy.deepcopy(latents), "staged": {"text_tokens": 35, "packed_tokens": 9000, "keyframes": 0, "latent_frames": vs[2], "latent_height": vs[3], "latent_width": vs[4],
                                                                    "audio_latents": au[3]},
                      "video_url": f"/outputs/videos/{clip.name}", "output_file": str(clip), "file_size_bytes": clip.stat().st_size, "duration_s": 7.29, "codec": "h264",
                      "vae_decode_ms": 41000.0, "audio_vae_ms": 2500.0, "mux_ms": 900.0,
                      "poststage": {"frames_decoded": frozen["frames"], "audio_samples": 240000, "audio_sample_rate": 32000},
                      "staging_retained": {"reason": "ZETHUS_KEEP_H3_STAGING", "dir": str(staging_dir)}, "hybrid_components": list(split),
                      "staging": {"dir": str(staging_dir), "prompt": frozen["prompt"], "family": KEY, "seed": frozen["seed"],
                                  "geometry": {"frames": frozen["frames"], "fps": frozen["fps"], "latent_t": vs[2], "latent_h": vs[3], "latent_w": vs[4], "audio_t": au[3], "audio_sample_rate": 32000},
                                  "attention_mode": "auto", "attention_requested": "vsa",
                                  "text_hidden_states": {"shape": [1, 35, TEXT_HIDDEN], "sha256": "ab" * 32, "bytes": 35 * TEXT_HIDDEN * 2 + 88},
                                  "text_cache": {"hit": hit, "key": "0123456789abcdef"}},
                      "prestage_breakdown": {"schema": "zethus.prestage_breakdown/1", "total_ms": sum(phases.values()), "phases_ms": phases}, "attention_resolved": "vsa"}
            receipt.update({"outcome": "job_completed", "execution_mode": "hybrid", "component_routes": copy.deepcopy(result["component_routes"]), "kernel_ids": list(HYBRID_KERNELS),
                            "latents": latents, "result": result,
                            "media": {"video": {"codec": "h264", "width": frozen["width"], "height": frozen["height"], "fps": frozen["fps"], "pix_fmt": "yuv420p"},
                                      "audio": {"codec": "aac", "sample_rate": 32000, "layout": "stereo"}, "duration_s": 7.29, "frames_decoded": frozen["frames"], "decode_errors": [], "bytes": 5000},
                            "http": {"gateway": {"get": 200, "range": 206}}})
            receipt["timing"].update({"denoise_span_s": 120.0, "step_times_s": list(steps), "prestage_ms": 9700.0})
        else:
            receipt.update({"outcome": "job_cancelled", "result": {}, "media": None,
                            "cancel": {"requested": "denoise:3", "trigger": {"status": "denoise", "step": 3, "total_steps": frozen["steps"], "phase": "denoise"}, "http": 200, "response": "{}",
                                       "seconds_to_terminal_event": 0.13},
                            "cancel_latency_ms": 130.0, "checks": [{"name": "cancel unwound within 250 ms", "ok": True, "detail": "130.0 ms"}]})
            receipt["event_counts"].update({"cancel_ack": 2, "job_cancelled": 1})
        _write_json(rpath, receipt)
        receipts[leg_id] = (rpath, receipt)
        legs_doc.append({"id": leg_id, "kind": kind, "tag": f"z253_fasth3_{leg_id}", "receipt": str(rpath.relative_to(run)), "runlog": str(session / f"run_{leg_id}.log"), "exit": 0,
                         "host_memory_before": {"available_gb": 37.1, "free_gb": 3.3, "standby_gb": 33.8, "modified_gb": 0.1}, "job_record": {"job_id": job_id, "status": "completed"},
                         "poll_gauge": [f"poll_gauge_{index + 1:04d}.json"]})
    # the post-steps: the reference, then per completion the anchor measurement and the gate
    anchor = bl["anchor"]
    refjobs = {}
    for name, leg_id in zip(REFERENCE_JOBS, ("c1", "c3")):
        rpath, receipt = receipts[leg_id]
        res = receipt["result"]
        sdir = Path(res["staging_retained"]["dir"])
        clip = Path(res["output_file"])
        refjobs[name] = {"source": {"receipt": str(rpath), "job_id": receipt["job_id"], "staging": str(sdir), "clip": str(clip)},
                         **{f"output_{k}_latent": {"file_sha256": sha256_of(sdir / f"{k}_latent.safetensors"), "tensor": "latent", "shape": TINY[k], "data_sha256": receipt["latents"][k]["sha256"], "finite": True}
                            for k in ("video", "audio")},
                         "mp4": {"sha256": hashlib.sha256(clip.read_bytes()).hexdigest(), "bytes": clip.stat().st_size},
                         "video": {"file_sha256": "f" * 64, "width": frozen["width"], "height": frozen["height"], "frames": frozen["frames"], "codec": "h264", "fps": frozen["fps"]},
                         "audio": {"file_sha256": "a" * 64, "sample_rate": 32000, "codec": "aac", "layout": "stereo", "pcm_bytes": 100}}
    reference_path = receipts_dir / "20261101-050000_z253_fasth3_native_reference.json"
    _write_json(reference_path, {"receipt": REFERENCE_SCHEMA, "workload": "h3-short", "jobs": refjobs,
                                 "verdict": {"latents_finite": True, "latents_byte_identical": True, "audio_byte_identical": True, "frames_byte_identical": True, "mp4_byte_identical": True,
                                             "byte_identical_runs": True}})
    post_legs = []
    for leg_id in ("c1", "c3"):
        rpath, receipt = receipts[leg_id]
        sdir = receipt["result"]["staging_retained"]["dir"]
        merged_path = receipts_dir / f"{rpath.name[:15]}_z253_fasth3_{leg_id}_merged.json"
        merged = {k: v for k, v in copy.deepcopy(receipt).items()}
        tensor = {"latent_cosine": 0.93, "latent_cosine_video": 0.93, "latent_cosine_audio": 0.995, "latent_std_rel_dev": 0.004, "latent_abs_max_rel_dev": 0.05, "digest_equal_video": False, "digest_equal_audio": False}
        merged["quality"] = {"tensor": tensor}
        merged["latent_compare"] = {"schema": COMPARE_SCHEMA, "anchor": str(root / "golden" / "h3_fasth3_omni_short_latents.pt"),
                                    "candidate": {k: {"path": f"{sdir}\\{k}_latent.safetensors", "tensor": "latent", "sha256": receipt["latents"][k]["sha256"]} for k in ("video", "audio")},
                                    "created": "2026-11-01T05:00:00+00:00"}
        if leg_id == "c1":
            merged["cancel_latency_ms"] = 130.0
            merged["cancel_receipt"] = {"path": str(receipts["c2"][0]), "outcome": "job_cancelled", "requested": "denoise:3"}
        _write_json(merged_path, merged)
        cmp_log, gate_log = session / f"anchor_measurement_{leg_id}.log", session / f"phase3_gate_{leg_id}.log"
        cmp_log.parent.mkdir(parents=True, exist_ok=True)
        cmp_log.write_text("latent_cosine 0.93\nwrote x\n", encoding="utf-8-sig")
        gate_lines = ["PASS  the baseline file exists", f"{GATE_ENVELOPE}: the sparse pair is judged against the measured envelope", f"{GATE_ANCHOR} 14.2958 s/step (synthetic)",
                      "[speed] converged 13.4 s/step vs the 14.2958 s/step stretch target", f"PASS  {GATE_REFERENCE}", "PASS  the receipt's outcome is a completed job"]
        if leg_id == "c1":
            gate_lines.insert(4, f"PASS  {GATE_CANCEL} 250 ms budget")
        gate_lines.append(f"\n[{len(gate_lines) - 3} PASS / 0 FAIL]")
        gate_log.write_text("\n".join(gate_lines) + "\n", encoding="utf-8-sig")
        cancel = ["--cancel-receipt", str(receipts["c2"][0])] if leg_id == "c1" else []
        post_legs.append({"id": leg_id, "receipt": str(rpath), "retained_dir": sdir, "merged": str(merged_path),
                          "compare_args": ["native\\tools\\h3_latent_compare.py", "--video", f"{sdir}\\video_latent.safetensors", "--audio", f"{sdir}\\audio_latent.safetensors", "--anchor",
                                           str(root / "golden" / "h3_fasth3_omni_short_latents.pt"), "--merge-into", str(rpath), "--out", str(merged_path)] + cancel,
                          "compare_exit": 0, "compare_log": str(cmp_log),
                          "gate_args": ["tools\\ops\\probe_phase3_gate.py", "--baseline", CELL["baseline"], "--receipt", str(merged_path), "--anchor", CELL["anchor_receipt"]] + cancel
                          + ["--native-reference", str(reference_path)], "gate_exit": 0, "gate_log": str(gate_log)})
    tag = "z253_fasth3"
    post = {"record_version": POST_VERSION, "cell": KEY, "tag": tag, "skipped": False,
            "reference": {"path": str(reference_path), "args": ["native\\tools\\h3_native_reference.py", "--job", f"gateway_c1={receipts['c1'][0]}", "--job", f"gateway_c3={receipts['c3'][0]}",
                                                                "--tag", f"{tag}_native_reference", "--out", str(reference_path)], "exit": 0, "log": str(session / "native_reference.log"), "written": True},
            "legs": post_legs, "errors": []}
    _write_json(session / "post.json", post)
    ledgers = _synthetic_ledgers(4242, list(PLAN))
    health = lc._synthetic_health(ledgers)
    for row in health:
        row["native_routes_manifest"], row["native_routes_core_connected"] = "native_routes.provisional.json", True
    repo_sha = hashlib.sha256((run / "backend" / "app" / "engine" / "ipc" / "native_routes.json").read_bytes()).hexdigest()
    decision = {"mode": "hybrid", "reason": "FastH3 Omni 8-step hybrid pre-registration", "forced": False, "family": KEY, "cell": CELL["capability_cell"], "qualification": "build_verified",
                "manifest_path": str(prov_path), "manifest_name": prov_path.name, "manifest_sha256": prov_sha, "hybrid_components": list(split)}
    doc = {"record_version": RECORD_VERSION, "cell": KEY, "ticket": CELL["ticket"], "tag": tag, "run_root": str(run), "head": "0123456789abcdef0123456789abcdef01234567", "dirty_files": [],
           "core_pid": 4242, "core_started": "2026-11-01T04:00:00", "core_alive_at_end": True, "core_freshness_exit": 0, "allow_stale_core": False, "code_changed_during": [], "shim_lines": 0,
           "cancel_at": "denoise:3", "python": "python", "ckpts": "G:\\ckpts", "bin": "bin", "zethus_env_cleared": [],
           "geometry": expected_geometry(frozen, manifest), "keep_staging": True,
           "ps_host": {"edition": "Desktop", "version": "5.1.26100.9711", "utility_module": "3.1.0.0 C:\\WINDOWS\\system32\\x.psd1"}, "record_errors": [],
           "routes": {"mode": "provisional_floor", "repo_floor": repo_table["minimum_qualification"], "provisional_floor": prov["minimum_qualification"],
                      "entry_state": route_entry(repo_table)["qualification"], "provisional_file": "native_routes.provisional.json", "provisional_sha256": prov_sha,
                      "repo_sha256_before": repo_sha, "repo_sha256_after": repo_sha, "decision": decision},
           "ledgers": ledgers, "health_views": health, "poll_gauge_on": True, "legs": legs_doc}
    _write_json(session / "legs.json", doc)
    (session / "core_stdout.log").write_text('{"event":"core_ready","engine_kind":"native_core","protocol":"1.0","pid":4242,"backend":"hip","families":["' + KEY + '"]}\n', encoding="utf-8")
    (session / "core_stderr.log").write_text("[core] H3 sparse attention (h3_fasth3_omni): VSA, no file; the family's one mode, so 'auto' runs it\n"
                                             "[core] GPU memory as the operating system counts it: read for adapter 'AMD Radeon RX 7900 XTX'\n", encoding="utf-8")
    gauges = lc._synthetic_gauges([{"id": leg["id"], "kind": leg["kind"]} for leg in legs_doc])
    for name, body in gauges.items():
        _write_json(session / "poll_gauge" / name, body)
    return session / "legs.json"


def gate_source_binding() -> list[tuple[str, bool, str]]:
    """The strings this judge looks for in a gate log, held to the gate's own source: a gate that rewords an arm would otherwise turn every session red, or worse, blind."""
    text = (ROOT / "tools" / "ops" / "probe_phase3_gate.py").read_text(encoding="utf-8")
    out = []
    for what, needle in (("the envelope arm's line", "[envelope] status={env_mode}"), ("the anchor arm's line", GATE_ANCHOR), ("the cancel arm's label", GATE_CANCEL),
                         ("the determinism arm's label", GATE_REFERENCE), ("the speed line", GATE_SPEED), ("the tally line", "[{PASS} PASS / {FAIL} FAIL]"), ("the failing line prefix", 'print(f"FAIL  {label}"')):
        out.append((f"the gate's source still words {what}", needle in text, needle))
    out.append(("the ratified envelope's status is the string the judge looks for", GATE_ENVELOPE.endswith("ratified"), GATE_ENVELOPE))
    # the strings the synthetic session and the judge share would agree with each other whatever they were: hold each to the source that prints it
    core = (ROOT / "native" / "core" / "src" / "cli.cpp").read_text(encoding="utf-8")
    engine = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8")
    out.append(("the core's source still prints the VSA line this judge looks for when it starts", VSA_LOG_LINE in core, VSA_LOG_LINE))
    out.append(("the core's source still announces itself with the 'core_ready' event this judge looks for, on its stdout", 'value("core_ready")' in core and "out << ready.str()" in core, "core_ready, out << ready.str()"))
    out.append(("the core's source still prints its startup lines on its stderr", 'err << "[core] H3 sparse attention (h3_fasth3_omni)' in core, "err << \"[core] H3 sparse attention (h3_fasth3_omni)"))
    out.append((f"the core's result still names its engine {CELL['engine']!r}", f'key("engine").value("{CELL["engine"]}")' in engine, CELL["engine"]))
    out.append(("the native reference tool still writes the schema this judge reads",
                f'SCHEMA = "{REFERENCE_SCHEMA}"' in (ROOT / "native" / "tools" / "h3_native_reference.py").read_text(encoding="utf-8"), REFERENCE_SCHEMA))
    compare = (ROOT / "native" / "tools" / "h3_latent_compare.py").read_text(encoding="utf-8")
    out.append(("the latent comparison tool still writes the schema this judge reads", f'SCHEMA = "{COMPARE_SCHEMA}"' in compare, COMPARE_SCHEMA))
    out.append(("the latent comparison tool still adds exactly the keys this judge takes away to recover the receipt's own",
                MERGE_KEYS == ("quality", "latent_compare", "cancel_latency_ms", "cancel_receipt")
                and all(s in compare for s in ('receipt.setdefault("quality"', 'receipt["latent_compare"]', 'receipt["cancel_latency_ms"]', 'receipt["cancel_receipt"]')), str(MERGE_KEYS)))
    runner = (ROOT / "tools" / "ops" / "run_generation_test.py").read_text(encoding="utf-8")
    out.append(("the runner's receipt still records the format its default names (h264), which is the format the baseline's request is judged against",
                'ap.add_argument("--format", default="h264"' in runner and expected_request({"prompt": "", "steps": 1, "width": 2, "height": 2, "seed": 1, "frames": 1})["format"] == "h264", "format h264"))
    out.append(("the runner's default negative prompt is the empty one, which is what a baseline that names none freezes",
                'ap.add_argument("--negative", default="")' in runner
                and expected_request({"prompt": "", "steps": 1, "width": 2, "height": 2, "seed": 1, "frames": 1})["negative_prompt"] == "", "negative prompt ''"))
    # the kernels the hybrid job reports are composed by the core, not written out: the backend's gemm and ops, then the attention module's own kernel name
    vsa_module = (ROOT / "native" / "core" / "include" / "zethus" / "core" / "h3_vsa.hpp").read_text(encoding="utf-8")
    emitter = re.search(r'w\.key\("kernel_ids"\)\.begin_array\(\)((?:\.value\(config_\.backend \+ "\.\w+"\))+)\.value\(config_\.backend \+ "\." \+ done->kernel\)\.end_array\(\)', engine)
    attention = re.search(r'std::string kernel\(\) const override \{ return "(\w+)"; \}', vsa_module)
    derived = tuple(f"hip.{n}" for n in re.findall(r'"\.(\w+)"', emitter.group(1))) + (f"hip.{attention.group(1)}",) if emitter and attention else None
    out.append(("the core's hybrid result still composes the kernel ids this judge requires (the backend's gemm and ops, then the VSA module's own kernel name)", derived == HYBRID_KERNELS,
                f"{derived} against {HYBRID_KERNELS}"))
    out.append(("the core still reads the committed claims from the directory beside the manifests (native/manifests -> native/qualification), where this judge looks for the family's",
                'manifest_dir->parent_path() / "qualification"' in core, "manifest_dir->parent_path() / \"qualification\""))
    return out


def self_test(part: str = "all") -> int:
    failures = 0
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    fixture_baseline = CELL["baseline"] if (ROOT / CELL["baseline"]).is_file() else FAMILIES[DEFAULT_FAMILY]["baseline"]
    if fixture_baseline != CELL["baseline"]:
        print(f"  [note] {KEY} has no frozen workload yet ({CELL['baseline']}): the synthetic session uses {fixture_baseline}'s, as a fixture for the judge; owed: {owed()}")
    baseline = lc.load_json(ROOT / fixture_baseline)
    repo_table = lc.load_json(ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json")
    manifest = lc.load_json(ROOT / str(baseline["manifest"]["path"]))

    def verdict(what: str, good: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good or not detail else f"  -- {detail}"))
        failures += 0 if good else 1

    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        root = Path(tmp)
        legs_path = build_synthetic(root, baseline, repo_table, manifest)
        if part == "binding":      # only the session script held to the judge: the synthetic session is built for its record's keys, nothing else runs
            failures += script_binding(baseline, json.loads(legs_path.read_text(encoding="utf-8")), json.loads((legs_path.parent / "post.json").read_text(encoding="utf-8")))
            print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
            return 1 if failures else 0
        try:
            clean = load_bundle(legs_path, legs_path.parent / "post.json")
        except BundleError as exc:       # a loader that cannot read the synthetic session is a red row, not a self-test that dies
            verdict("the clean synthetic session loads as a bundle", False, str(exc)[:300])
            print(f"self-test: {failures} did not behave")
            return 1
        checks, report = judge(clean)
        failed = [n for n, ok, _d in checks if not ok]
        verdict("the clean synthetic session passes every judged check", not failed, f"failed: {failed[:5]}")
        verdict("the clean session has judged checks of every section (a judge that judges nothing passes anything)", len(checks) >= 80, f"{len(checks)} checks")
        verdict("the readings of the clean session are all there", bool(report["readings"]["per_leg"]) and bool(report["core_readings"]) and bool(report["ledger_readings"]["rows"]),
                f"{sorted(report['readings'])}")
        for what, ok, detail in gate_source_binding():
            verdict(what, ok, detail)
        run_root, session = clean["run_root"], clean["session_dir"]

        def run(what: str, expect_fail, mutate=None, files=None) -> None:
            """expect_fail: None (the session must pass), one substring (a check with it in its name must be red) or a tuple of them (every one must be)."""
            b = copy.deepcopy(clean)
            undo = []
            if files:
                undo = files(b) or []
            try:
                if mutate:
                    mutate(b)
                checks_, _r = judge(b)
            finally:
                for path, data in undo:
                    path.write_bytes(data)
            bad = [n for n, ok, _d in checks_ if not ok]
            wanted = () if expect_fail is None else ((expect_fail,) if isinstance(expect_fail, str) else tuple(expect_fail))
            good = (not bad) if not wanted else all(any(w in n for n in bad) for w in wanted)
            verdict(what, good, f"failed checks: {[n[:70] for n in bad[:4]]}")

        legs = lambda b: {leg["id"]: leg for leg in b["legs"]}  # noqa: E731
        res = lambda b, i: legs(b)[i]["receipt"]["result"]  # noqa: E731
        doc = lambda b: b["doc"]  # noqa: E731

        def set_(obj, path, value):
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value

        def drop(obj, path):
            for key in path[:-1]:
                obj = obj[key]
            obj.pop(path[-1], None)

        def latent_edit(leg_id: str, kind: str, edit):
            """Rewrite one retained latent file for the length of one run; the bytes are put back after."""
            def go(b):
                path = Path(res(b, leg_id)["latents"][kind]["source"])
                original = path.read_bytes()
                edit(path, original)
                return [(path, original)]
            return go

        def tensor_file(path: Path, values: list[float], shape: list[int]) -> None:
            _write_tensor(path, values, shape)

        def no_split(b):
            """The entry, the decision, the baseline's claim and the jobs all name an empty split: every list agrees, and none of them is a hybrid route."""
            for table in (b["repo_table"], b["prov_table"]):
                for row in table["routes"]:
                    if row["family"] == KEY and row.get("capability_cell") == CELL["capability_cell"]:
                        row["hybrid_components"] = []
            b["baseline"]["claim"]["requires_hybrid_components"] = []
            b["baseline"]["frozen"]["hybrid_components"] = []
            doc(b)["routes"]["decision"]["hybrid_components"] = []
            for i in ("c1", "c3"):
                res(b, i)["hybrid_components"] = []

        def latent_with_digest(leg_id: str, kind: str, make_values):
            """Rewrite one retained latent file and make both digests the receipt carries name the new bytes: only the file's own content is then wrong."""
            def go(b):
                receipt = legs(b)[leg_id]["receipt"]
                path = Path(receipt["latents"][kind]["source"])
                original = path.read_bytes()
                values = make_values(list(read_tensor(path)[0]))
                tensor_file(path, values, TINY[kind])
                new = tensor_digest(array("f", values))
                receipt["latents"][kind]["sha256"] = new
                receipt["result"]["latents"][kind]["sha256"] = new
                return [(path, original)]
            return go

        def reshaped_latent(leg_id: str, kind: str, shape: list[int]):
            """Rewrite one retained latent file with the same values under another header shape (the digest over the bytes is unchanged)."""
            def go(b):
                path = Path(legs(b)[leg_id]["receipt"]["latents"][kind]["source"])
                original = path.read_bytes()
                tensor_file(path, list(read_tensor(path)[0]), shape)
                return [(path, original)]
            return go

        text_states = lambda b, i="c1": res(b, i)["staging"]["text_hidden_states"]  # noqa: E731

        def copied_identity(b):
            doc(b)["routes"]["decision"]["manifest_path"] = "C:\\copied-session\\native_routes.provisional.json"

        def copied_legacy(b):
            dec = doc(b)["routes"]["decision"]
            dec["manifest_path"] = "C:\\copied-session\\native_routes.provisional.json"
            dec.pop("manifest_name", None)
            dec.pop("manifest_sha256", None)

        run("a copied identity-bearing record still passes when its manifest path names the folder it was copied from", None, copied_identity)
        run("a copied pre-identity record still passes on its basename against the session's own provisional copy", None, copied_legacy)

        faults = [
            # 1. the record
            ("a record of another cell", "names the cell", lambda b: set_(doc(b), ["cell"], "ltx25_uncensored")),
            ("a record of another ticket", "names the cell", lambda b: set_(doc(b), ["ticket"], "Z-251")),
            ("a head that is not a commit", "names the cell", lambda b: set_(doc(b), ["head"], "abc")),
            ("a dirty tree", "tree was clean", lambda b: set_(doc(b), ["dirty_files"], [" M backend/app/x.py"])),
            ("a dirty-file list that is missing", "tree was clean under", lambda b: drop(doc(b), ["dirty_files"])),
            ("code that changed during the session", "changed on the tree", lambda b: set_(doc(b), ["code_changed_during"], ["native/core/src/x.cpp"])),
            ("a changed-file list that is missing", "no file under backend/ or native/ changed", lambda b: drop(doc(b), ["code_changed_during"])),
            ("a stale core", "core is the build main describes", lambda b: set_(doc(b), ["core_freshness_exit"], 1)),
            ("an allowed stale core", "core is the build main describes", lambda b: set_(doc(b), ["allow_stale_core"], True)),
            ("a rehearsal shim line", "rehearsal-shim", lambda b: set_(doc(b), ["shim_lines"], 2)),
            ("a shim count that could not be read", "rehearsal-shim", lambda b: set_(doc(b), ["shim_lines"], -1)),
            ("geometry served other than the baseline's", "served the baseline's geometry", lambda b: set_(doc(b), ["geometry", "requested"], "832x512")),
            ("a record with no geometry", "served the baseline's geometry", lambda b: drop(doc(b), ["geometry"])),
            ("an odd latent grid in the record", "served the baseline's geometry", lambda b: set_(doc(b), ["geometry", "grid"], "51x30")),
            ("a manifest whose snap makes the latent grid odd, served as it is", "served the baseline's geometry",
             lambda b: (set_(b["manifest"], ["size_snap"], 32), set_(doc(b), ["geometry"], expected_geometry(b["baseline"]["frozen"], b["manifest"])))),
            ("staging not kept", "kept the jobs' output latents", lambda b: set_(doc(b), ["keep_staging"], False)),
            # 2. the routes
            ("a floor copy that also promoted the entry", "differs in its floor only", lambda b: set_(b["prov_table"], ["routes", [i for i, r in enumerate(b["prov_table"]["routes"]) if r["family"] == KEY and r.get("capability_cell") == CELL["capability_cell"]][0], "qualification"], "e2e_verified")),
            ("a floor copy whose floor was never lowered", "differs in its floor only", lambda b: set_(b["prov_table"], ["minimum_qualification"], b["repo_table"]["minimum_qualification"])),
            ("a copy that changed another entry", "differs in its floor only", lambda b: set_(b["prov_table"], ["routes", 0, "reason"], "other")),
            ("a missing provisional table", ("differs in its floor only", "floors and entry state"), lambda b: set_(b, ["prov_table"], None)),
            ("a record whose mode is the old promotion", "differs in its floor only", lambda b: set_(doc(b), ["routes", "mode"], "provisional")),
            ("a record whose floors are not the tables'", "floors and entry state", lambda b: set_(doc(b), ["routes", "provisional_floor"], "e2e_verified")),
            ("a record whose repository floor is not the table's", "floors and entry state", lambda b: set_(doc(b), ["routes", "repo_floor"], "graph_verified")),
            ("a record whose entry state is not the table's", "floors and entry state", lambda b: set_(doc(b), ["routes", "entry_state"], "e2e_verified")),
            ("a digest of another provisional file", "digest", lambda b: set_(b, ["prov_sha"], "0" * 64)),
            ("a record with no provisional digest and no provisional file to read", "provisional copy the check read is the file",
             lambda b: (set_(doc(b), ["routes", "provisional_sha256"], None), set_(b, ["prov_sha"], None))),
            ("a repository table that changed during the session", "did not change while", lambda b: set_(doc(b), ["routes", "repo_sha256_after"], "1" * 64)),
            ("a repository table digest that was never taken", "did not change while", lambda b: set_(doc(b), ["routes", "repo_sha256_before"], "")),
            ("a record with no repository digest at all", "did not change while", lambda b: (set_(doc(b), ["routes", "repo_sha256_before"], None), set_(doc(b), ["routes", "repo_sha256_after"], None))),
            ("no split anywhere (the entry, the decision, the baseline and the jobs all empty)", ("decision the repository's own code made", "components ran where the route says"), no_split),
            ("a decision that is legacy", "decision the repository's own code made", lambda b: set_(doc(b), ["routes", "decision", "mode"], "legacy")),
            ("a decision for another family", "decision the repository's own code made", lambda b: set_(doc(b), ["routes", "decision", "family"], "h3_fl2va")),
            ("a decision for another cell", "decision the repository's own code made", lambda b: set_(doc(b), ["routes", "decision", "cell"], "windows+gfx1201")),
            ("a forced decision", "decision the repository's own code made", lambda b: set_(doc(b), ["routes", "decision", "forced"], True)),
            ("a decision with another split", "decision the repository's own code made", lambda b: set_(doc(b), ["routes", "decision", "hybrid_components"], ["text_encoder"])),
            ("no decision at all", "decision the repository's own code made", lambda b: drop(doc(b), ["routes", "decision"])),
            ("a decision made by the repository's own table", "made by the manifest the session pointed",
             lambda b: (set_(doc(b), ["routes", "decision", "manifest_path"], str(b["run_root"] / "backend/app/engine/ipc/native_routes.json")),
                        set_(doc(b), ["routes", "decision", "manifest_name"], "native_routes.json"),
                        set_(doc(b), ["routes", "decision", "manifest_sha256"], doc(b)["routes"]["repo_sha256_before"]))),
            ("a decision whose manifest identity names another file", "made by the manifest the session pointed", lambda b: set_(doc(b), ["routes", "decision", "manifest_name"], "native_routes.json")),
            ("a decision whose manifest identity digests other bytes", "made by the manifest the session pointed", lambda b: set_(doc(b), ["routes", "decision", "manifest_sha256"], "0" * 64)),
            ("a decision whose manifest identity is only half recorded", "made by the manifest the session pointed", lambda b: drop(doc(b), ["routes", "decision", "manifest_sha256"])),
            ("a pre-identity decision made by another manifest", "made by the manifest the session pointed",
             lambda b: (drop(doc(b), ["routes", "decision", "manifest_name"]), drop(doc(b), ["routes", "decision", "manifest_sha256"]),
                        set_(doc(b), ["routes", "decision", "manifest_path"], "C:\\copied-session\\native_routes.json"))),
            ("a pre-identity record whose provisional digest is not the session copy's", "made by the manifest the session pointed",
             lambda b: (drop(doc(b), ["routes", "decision", "manifest_name"]), drop(doc(b), ["routes", "decision", "manifest_sha256"]),
                        set_(doc(b), ["routes", "provisional_sha256"], "0" * 64))),
            ("a health that names the repository's manifest", "health names the same manifest", lambda b: [v.__setitem__("native_routes_manifest", "native_routes.json") for v in doc(b)["health_views"]]),
            ("a health reading that never named a manifest", "health names the same manifest", lambda b: [v.pop("native_routes_manifest", None) for v in doc(b)["health_views"]]),
            ("health that could not be read once", "health names the same manifest", lambda b: [v.__setitem__("read_ok", False) for v in doc(b)["health_views"]]),
            # 3. the plan
            ("a session without the cancel", "every job the cell's plan names ran", lambda b: set_(b, ["legs"], [leg for leg in b["legs"] if leg["id"] != "c2"])),
            ("a session without the repeat", "every job the cell's plan names ran", lambda b: set_(b, ["legs"], [leg for leg in b["legs"] if leg["id"] != "c3"])),
            ("a fourth job", "every job the cell's plan names ran", lambda b: b["legs"].append(dict(copy.deepcopy(b["legs"][0]), id="c4"))),
            ("a cancel that is a completion", "every job the cell's plan names ran", lambda b: legs(b)["c2"].__setitem__("kind", "completion")),
            ("a runner that exited 1", "runner exited 0", lambda b: legs(b)["c1"].__setitem__("exit", 1)),
            ("a runner verdict that is FAIL", "runner exited 0", lambda b: legs(b)["c3"]["receipt"].__setitem__("verdict", "FAIL")),
            ("another model", "request is the baseline's frozen workload", lambda b: set_(legs(b)["c1"]["receipt"], ["request", "model_id"], "MiniMax-H3-FL2VA_int8_convrot")),
            ("another prompt", "request is the baseline's frozen workload", lambda b: set_(legs(b)["c3"]["receipt"], ["request", "prompt"], "a cat")),
            ("another seed", "request is the baseline's frozen workload", lambda b: set_(legs(b)["c1"]["receipt"], ["request", "seed"], 7)),
            ("another step count", "request is the baseline's frozen workload", lambda b: set_(legs(b)["c1"]["receipt"], ["request", "steps"], 4)),
            ("another frame count", "request is the baseline's frozen workload", lambda b: set_(legs(b)["c2"]["receipt"], ["request", "frames"], 121)),
            ("another resolution", "request is the baseline's frozen workload", lambda b: set_(legs(b)["c1"]["receipt"], ["request", "resolution"], "832x512")),
            ("a second core process", "one core process", lambda b: set_(legs(b)["c3"]["receipt"], ["core_vram", "pid"], 777)),
            ("a core that was not the session's", "one core process", lambda b: set_(doc(b), ["core_pid"], 1)),
            ("a core that died", "one core process", lambda b: set_(doc(b), ["core_alive_at_end"], False)),
            ("no core pid anywhere", "one core process", lambda b: (set_(doc(b), ["core_pid"], None), [set_(leg["receipt"], ["core_vram", "pid"], None) for leg in b["legs"]])),
            ("a core pid of zero everywhere", "one core process", lambda b: (set_(doc(b), ["core_pid"], 0), [set_(leg["receipt"], ["core_vram", "pid"], 0) for leg in b["legs"]])),
            # 4. the completions
            ("a completion that ended otherwise", "completed on the hybrid route", lambda b: set_(legs(b)["c1"]["receipt"], ["outcome"], "job_failed")),
            ("a legacy completion", "completed on the hybrid route", lambda b: set_(res(b, "c1"), ["execution_mode"], "legacy")),
            ("a receipt that disagrees with its own result about the mode", "completed on the hybrid route", lambda b: set_(legs(b)["c1"]["receipt"], ["execution_mode"], "legacy")),
            ("a legacy engine", "completed on the hybrid route", lambda b: set_(res(b, "c1"), ["engine"], "python")),
            ("another family's result", "completed on the hybrid route", lambda b: set_(res(b, "c3"), ["family"], "h3_fl2va")),
            ("another model's result", "completed on the hybrid route", lambda b: set_(res(b, "c3"), ["model_id"], "x")),
            ("a core that claims to have produced media", "core produced no media itself", lambda b: set_(res(b, "c1"), ["produced_media"], True)),
            ("a completion with no clip file named", "core produced no media itself", lambda b: drop(res(b, "c1"), ["output_file"])),
            ("a completion with no video url", "core produced no media itself", lambda b: drop(res(b, "c1"), ["video_url"])),
            ("a completion with no media block", "core produced no media itself", lambda b: set_(legs(b)["c3"]["receipt"], ["media"], None)),
            ("a transformer in the worker", "components ran where the route says", lambda b: set_(legs(b)["c1"]["receipt"], ["component_routes", "transformer"], "python_compatibility")),
            ("a text encoder on the core", "components ran where the route says", lambda b: set_(legs(b)["c1"]["receipt"], ["component_routes", "text_encoder"], "native")),
            ("a video VAE on the core", "components ran where the route says", lambda b: set_(legs(b)["c1"]["receipt"], ["component_routes", "video_vae"], "native")),
            ("an audio VAE on the core", "components ran where the route says", lambda b: set_(legs(b)["c3"]["receipt"], ["component_routes", "audio_vae"], "native")),
            ("a Veda route that ran", "components ran where the route says", lambda b: set_(legs(b)["c1"]["receipt"], ["component_routes", "veda_predictor"], "native")),
            ("a split of the text encoder alone", "components ran where the route says", lambda b: set_(res(b, "c1"), ["hybrid_components"], ["text_encoder"])),
            ("flash attention that ran", "VSA attention ran", lambda b: set_(res(b, "c1"), ["attention", "ran"], "flash")),
            ("a flash kernel", "VSA attention ran", lambda b: set_(res(b, "c1"), ["attention", "kernel"], "flash")),
            ("a request for dense attention", "VSA attention ran", lambda b: set_(res(b, "c1"), ["attention", "requested"], "flash")),
            ("an attention resolved to flash", "VSA attention ran", lambda b: set_(res(b, "c3"), ["attention_resolved"], "flash")),
            ("kernels without hip.vsa", "VSA attention ran", lambda b: set_(legs(b)["c1"]["receipt"], ["kernel_ids"], ["hip.gemm", "hip.ops", "hip.flash"])),
            ("kernels of the cpu backend", "VSA attention ran", lambda b: set_(legs(b)["c3"]["receipt"], ["kernel_ids"], ["cpu.gemm", "cpu.ops", "cpu.vsa"])),
            ("an attention with no stated reason", "VSA attention ran", lambda b: drop(res(b, "c1"), ["attention", "auto_reason"])),
            ("fewer steps than frozen", "core ran the frozen sampler", lambda b: set_(res(b, "c1"), ["steps"], 4)),
            ("steps requested that differ", "core ran the frozen sampler", lambda b: set_(res(b, "c1"), ["steps_requested"], 20)),
            ("another frame count in the result", "core ran the frozen sampler", lambda b: set_(res(b, "c1"), ["frames"], 121)),
            ("another width in the result", "core ran the frozen sampler", lambda b: set_(res(b, "c3"), ["width"], 640)),
            ("another height in the result", "core ran the frozen sampler", lambda b: set_(res(b, "c3"), ["height"], 512)),
            ("an unscaled sigma grid", "core ran the frozen sampler", lambda b: set_(res(b, "c1"), ["grid_max_t"], 1.0)),
            ("a missing step time", "core ran the frozen sampler", lambda b: res(b, "c1")["timing"]["step_times_s"].pop()),
            ("a step time of zero", "core ran the frozen sampler", lambda b: res(b, "c1")["timing"]["step_times_s"].__setitem__(2, 0.0)),
            ("a latent lattice that is not the anchor's", "core's own account of the job's geometry", lambda b: set_(res(b, "c1"), ["staged", "latent_frames"], 7)),
            ("a staged geometry that is not the anchor's", "core's own account of the job's geometry", lambda b: set_(res(b, "c3"), ["staging", "geometry", "latent_w"], 99)),
            ("an audio lattice that is not the anchor's", "core's own account of the job's geometry", lambda b: set_(res(b, "c1"), ["staged", "audio_latents"], 42)),
            ("a staged fps that is not frozen", "core's own account of the job's geometry", lambda b: set_(res(b, "c1"), ["staging", "geometry", "fps"], 25.0)),
            ("an anchor video lattice of the wrong rank", "core's own account of the job's geometry", lambda b: set_(b["baseline"], ["anchor", "video_latent_shape"], [1, 2, 3, 2])),
            ("an anchor audio lattice of the wrong rank", "core's own account of the job's geometry", lambda b: set_(b["baseline"], ["anchor", "audio_latent_shape"], [1, 2, 5])),
            ("a staged latent height that is not the anchor's", "core's own account of the job's geometry", lambda b: set_(res(b, "c1"), ["staged", "latent_height"], 31)),
            ("a staged latent width that is not the anchor's", "core's own account of the job's geometry", lambda b: set_(res(b, "c3"), ["staged", "latent_width"], 53)),
            ("a gateway lattice of other frames", "core's own account of the job's geometry", lambda b: set_(res(b, "c1"), ["staging", "geometry", "latent_t"], 9)),
            ("a gateway lattice of another height", "core's own account of the job's geometry", lambda b: set_(res(b, "c3"), ["staging", "geometry", "latent_h"], 31)),
            ("a gateway audio length that is not the anchor's", "core's own account of the job's geometry", lambda b: set_(res(b, "c1"), ["staging", "geometry", "audio_t"], 300)),
            ("a gateway frame count that is not frozen", "core's own account of the job's geometry", lambda b: set_(res(b, "c3"), ["staging", "geometry", "frames"], 121)),
            ("staged text of another width", "text pre-stage staged the encoder's output", lambda b: set_(res(b, "c1"), ["staging", "text_hidden_states", "shape"], [1, 35, 4096])),
            ("staged text with no digest", "text pre-stage staged the encoder's output", lambda b: drop(res(b, "c1"), ["staging", "text_hidden_states", "sha256"])),
            ("staged text the core read otherwise", "text pre-stage staged the encoder's output", lambda b: set_(res(b, "c1"), ["staged", "text_tokens"], 12)),
            ("a staged text with no shape", "text pre-stage staged the encoder's output", lambda b: set_(text_states(b), ["shape"], None)),
            ("a staged text of two dimensions", "text pre-stage staged the encoder's output", lambda b: set_(text_states(b), ["shape"], [1, 35])),
            ("a staged text of a batch of two", "text pre-stage staged the encoder's output",
             lambda b: (set_(text_states(b), ["shape"], [2, 35, TEXT_HIDDEN]), set_(text_states(b), ["bytes"], 2 * 35 * TEXT_HIDDEN * 2 + 88))),
            ("a staged text whose token count is not a number", "text pre-stage staged the encoder's output", lambda b: set_(text_states(b), ["shape"], [1, "35", TEXT_HIDDEN])),
            ("a staged text of no tokens", "text pre-stage staged the encoder's output",
             lambda b: (set_(text_states(b), ["shape"], [1, 0, TEXT_HIDDEN]), set_(text_states(b), ["bytes"], 88), set_(res(b, "c1"), ["staged", "text_tokens"], 0))),
            ("a staged text with no byte count", "text pre-stage staged the encoder's output", lambda b: drop(text_states(b), ["bytes"])),
            ("a staged text of fewer bytes than its elements need", "text pre-stage staged the encoder's output", lambda b: set_(text_states(b), ["bytes"], 2 * 35 * TEXT_HIDDEN - 1)),
            ("a clip of another width", "clip is the baseline's geometry", lambda b: set_(legs(b)["c1"]["receipt"], ["media", "video", "width"], 640)),
            ("a clip of another frame rate", "clip is the baseline's geometry", lambda b: set_(legs(b)["c1"]["receipt"], ["media", "video", "fps"], 30.0)),
            ("a clip with missing frames", "clip is the baseline's geometry", lambda b: set_(legs(b)["c3"]["receipt"], ["media", "frames_decoded"], 170)),
            ("a clip with another sample rate", "clip is the baseline's geometry", lambda b: set_(legs(b)["c1"]["receipt"], ["media", "audio", "sample_rate"], 48000)),
            ("a clip with decode errors", "clip is the baseline's geometry", lambda b: set_(legs(b)["c1"]["receipt"], ["media", "decode_errors"], ["x"])),
            ("a clip of the wrong length", "clip is the baseline's geometry", lambda b: set_(legs(b)["c1"]["receipt"], ["media", "duration_s"], 5.0)),
            ("a clip that is mono", "clip is the baseline's geometry", lambda b: set_(legs(b)["c1"]["receipt"], ["media", "audio", "layout"], "mono")),
            ("a post-stage that decoded other frames", "clip is the baseline's geometry", lambda b: set_(res(b, "c1"), ["poststage", "frames_decoded"], 100)),
            ("a post-stage with no audio samples", "clip is the baseline's geometry", lambda b: set_(res(b, "c1"), ["poststage", "audio_samples"], 0)),
            ("a post-stage with no sample count", "clip is the baseline's geometry", lambda b: drop(res(b, "c1"), ["poststage", "audio_samples"])),
            ("a post-stage that decoded audio at another rate", "clip is the baseline's geometry", lambda b: set_(res(b, "c1"), ["poststage", "audio_sample_rate"], 44100)),
            ("a stamp above the committed claim", "stamp on the job is the state a committed claim supports", lambda b: set_(res(b, "c1"), ["qualification"], "e2e_verified")),
            ("a stamp that is not a state", "stamp on the job is the state a committed claim supports", lambda b: set_(res(b, "c3"), ["qualification"], "great")),
            ("a missing stamp", "stamp on the job is the state a committed claim supports", lambda b: drop(res(b, "c1"), ["qualification"])),
            # 5. the pre-stage, the cache, the latents
            ("a first job that hit the cache", "c1: the first job encoded", lambda b: set_(res(b, "c1"), ["staging", "text_cache", "hit"], True)),
            ("a first job with no encode time", "c1: the first job encoded", lambda b: res(b, "c1")["prestage_breakdown"]["phases_ms"].pop("encode_ms")),
            ("a first job that encoded for no time", "c1: the first job encoded", lambda b: res(b, "c1")["prestage_breakdown"]["phases_ms"].__setitem__("encode_ms", 0.0)),
            ("a repeat that missed the cache", "c3: the text cache hit", lambda b: set_(res(b, "c3"), ["staging", "text_cache", "hit"], False)),
            ("a repeat that encoded", "c3: the text cache hit", lambda b: res(b, "c3")["prestage_breakdown"]["phases_ms"].__setitem__("encode_ms", 9000.0)),
            ("a repeat with another cache key", "share the cache key", lambda b: set_(res(b, "c3"), ["staging", "text_cache", "key"], "fedcba9876543210")),
            ("a repeat with other staged text bytes", "share the cache key", lambda b: set_(res(b, "c3"), ["staging", "text_hidden_states", "sha256"], "cd" * 32)),
            ("both jobs with no cache key", "share the cache key", lambda b: [drop(res(b, i), ["staging", "text_cache", "key"]) for i in ("c1", "c3")]),
            ("both jobs with no staged text digest", "share the cache key", lambda b: [drop(res(b, i), ["staging", "text_hidden_states", "sha256"]) for i in ("c1", "c3")]),
            ("both jobs with no video latent digest", "byte-identical output latents", lambda b: [drop(legs(b)[i]["receipt"], ["latents", "video", "sha256"]) for i in ("c1", "c3")]),
            ("video latents that differ between c1 and c3", "byte-identical output latents", lambda b: set_(legs(b)["c3"]["receipt"], ["latents", "video", "sha256"], "9" * 64)),
            ("audio latents that differ between c1 and c3", "byte-identical output latents", lambda b: set_(legs(b)["c3"]["receipt"], ["latents", "audio", "sha256"], "8" * 64)),
            ("a job with no kept staging directory", "kept the job's staging directory", lambda b: drop(res(b, "c1"), ["staging_retained", "dir"])),
            ("a job whose staging was kept for another reason", "kept the job's staging directory", lambda b: set_(res(b, "c3"), ["staging_retained", "reason"], "other")),

            ("a latent file that is gone with its directory", "video latent file is there", lambda b: (set_(legs(b)["c1"]["receipt"], ["latents", "video", "source"], "none.safetensors"),
                                                                                                     set_(res(b, "c1"), ["latents", "video", "source"], "none.safetensors"), set_(res(b, "c1"), ["staging_retained", "dir"], "Temp/none")), None),
            ("a latent file with other values", "audio latent file is there", None,
             latent_edit("c1", "audio", lambda p, o: tensor_file(p, [0.2] * math.prod(TINY["audio"]), TINY["audio"]))),
            ("a latent file of all zeros", "video latent file is there", None, latent_edit("c1", "video", lambda p, o: tensor_file(p, [0.0] * math.prod(TINY["video"]), TINY["video"]))),
            ("a latent file with a NaN", "video latent file is there", None,
             latent_edit("c3", "video", lambda p, o: tensor_file(p, [float("nan")] + [0.1] * (math.prod(TINY["video"]) - 1), TINY["video"]))),
            ("a latent file of another shape", "audio latent file is there", None, latent_edit("c1", "audio", lambda p, o: tensor_file(p, [0.1] * 12, [1, 2, 2, 3]))),
            ("a latent file that is not safetensors", "video latent file is there", None, latent_edit("c3", "video", lambda p, o: p.write_bytes(b"garbage"))),
            ("a latent file with a NaN whose digest the receipts carry", "video latent file is there", None,
             latent_with_digest("c3", "video", lambda values: [float("nan")] + values[1:])),
            ("a latent file of zeros whose digest the receipts carry", "audio latent file is there", None, latent_with_digest("c1", "audio", lambda values: [0.0] * len(values))),
            ("a latent file whose header shape is not the anchor's though its bytes are the receipt's", "audio latent file is there", None, reshaped_latent("c1", "audio", [1, 2, 5, 2])),
            ("a receipt whose latent shape is not the anchor's", "video latent file is there", lambda b: (set_(legs(b)["c1"]["receipt"], ["latents", "video", "shape"], [1, 24, 7, 30, 52]))),
            # 6. memory
            ("a spill of one megabyte", "judged shared spill is 0.0 MB", lambda b: set_(legs(b)["c1"]["receipt"], ["vram", "peak_shared_spill_mb"], 1.0)),
            ("a shared figure on the receipt", "judged shared spill is 0.0 MB", lambda b: set_(legs(b)["c3"]["receipt"], ["vram_shared_mb"], 12.0)),
            ("an accounting that is not named", "judged shared spill is 0.0 MB", lambda b: drop(legs(b)["c1"]["receipt"], ["vram", "shared_accounting"])),
            ("a violation event", "judged shared spill is 0.0 MB", lambda b: set_(legs(b)["c1"]["receipt"], ["event_counts", "vram_violation"], 1)),
            ("a leg with no vram samples", "judged shared spill is 0.0 MB", lambda b: set_(legs(b)["c2"]["receipt"], ["vram", "samples"], 1)),
            ("a leg whose vram samples are not a count", "judged shared spill is 0.0 MB", lambda b: set_(legs(b)["c2"]["receipt"], ["vram", "samples"], None)),
            ("a receipt with no judged spill figure", "judged shared spill is 0.0 MB", lambda b: drop(legs(b)["c1"]["receipt"], ["vram", "peak_shared_spill_mb"])),
            ("a cancel with a spill", "judged shared spill is 0.0 MB", lambda b: set_(legs(b)["c2"]["receipt"], ["vram", "peak_shared_spill_mb"], 0.4)),
            ("an unsampled core", "core's own counters were sampled", lambda b: set_(legs(b)["c1"]["receipt"], ["core_vram", "samples"], 1)),
            ("a core whose samples are not a count", "core's own counters were sampled", lambda b: set_(legs(b)["c1"]["receipt"], ["core_vram", "samples"], None)),
            ("a core that held nothing", "core's own counters were sampled", lambda b: set_(legs(b)["c1"]["receipt"], ["core_vram", "peak_dedicated_mb"], 300.0)),
            ("a core shared figure above the formula", "inside the standing formula", lambda b: set_(legs(b)["c3"]["receipt"], ["core_vram", "peak_shared_mb"], 400.0)),
            ("no core shared figure", "inside the standing formula", lambda b: drop(legs(b)["c1"]["receipt"], ["core_vram", "peak_shared_mb"])),
            ("a worker peak over the cap", "within the baseline's cap", lambda b: set_(legs(b)["c1"]["receipt"], ["vram", "peak_dedicated_mb"], 21000.0)),
            ("a core result over the cap", "within the baseline's cap", lambda b: set_(res(b, "c1"), ["vram_dedicated_peak_mb"], 25000.0)),
            ("a leg with no core sampling at all", "within the baseline's cap", lambda b: drop(legs(b)["c2"]["receipt"], ["core_vram", "peak_dedicated_mb"])),
            # 7. the cancel
            ("a cancel that ended as a completion", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["outcome"], "job_completed")),
            ("a cancel on another trigger", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["cancel", "requested"], "denoise:5")),
            ("a cancel that fired before its step", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["cancel", "trigger", "step"], 1)),
            ("a cancel in another phase", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["cancel", "trigger", "status"], "cold_load")),
            ("a cancel in another step count", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["cancel", "trigger", "total_steps"], 20)),
            ("a cancel the gateway refused", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["cancel", "http"], 409)),
            ("a cancel that produced media", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["media"], {"video": {}})),
            ("a cancel with no acknowledgement", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["event_counts", "cancel_ack"], 0)),
            ("a cancel trigger with no step", "c2: the job ended cancelled", lambda b: drop(legs(b)["c2"]["receipt"], ["cancel", "trigger", "step"])),
            ("a cancel whose result says it produced media", "c2: the job ended cancelled", lambda b: set_(legs(b)["c2"]["receipt"], ["result"], {"produced_media": True})),
            ("a cancel of 251 ms", "unwound within the baseline's bound", lambda b: set_(legs(b)["c2"]["receipt"], ["cancel_latency_ms"], 251.0)),
            ("a cancel with no latency", "unwound within the baseline's bound", lambda b: drop(legs(b)["c2"]["receipt"], ["cancel_latency_ms"])),
            ("a cancel the runner did not check", "unwound within the baseline's bound", lambda b: set_(legs(b)["c2"]["receipt"], ["checks"], [])),
            ("a cancel the runner failed", "unwound within the baseline's bound", lambda b: set_(legs(b)["c2"]["receipt"], ["checks", 0, "ok"], False)),
            # 8. conditions
            ("a leg with no cpu record", "CPU load and host RAM were recorded", lambda b: drop(legs(b)["c1"]["receipt"], ["conditions", "cpu_load"])),
            ("a leg with no RAM record", "CPU load and host RAM were recorded", lambda b: drop(legs(b)["c3"]["receipt"], ["conditions", "host_ram", "after_job"])),
            ("a leg with no RAM reading before the dispatch", "CPU load and host RAM were recorded", lambda b: drop(legs(b)["c1"]["receipt"], ["conditions", "host_ram", "before_dispatch"])),
            # 9. the core's log
            ("no core stderr log", "core's own logs", lambda b: set_(b, ["core_log"], None)),
            ("no core stdout log", "core's own logs", lambda b: set_(b, ["core_out"], None)),
            ("a core stderr log without the VSA line", "core's own logs", lambda b: set_(b, ["core_log"], "[core] GPU memory as the operating system counts it: no reader\n")),
            ("a core stdout without the ready event", "core's own logs", lambda b: set_(b, ["core_out"], "{}\n")),
            ("the ready event on stderr only", "core's own logs", lambda b: (set_(b, ["core_out"], ""), set_(b, ["core_log"], b["core_log"] + '{"event":"core_ready"}\n'))),
            ("the VSA line on stdout only", "core's own logs", lambda b: (set_(b, ["core_out"], b["core_out"] + f"[core] {VSA_LOG_LINE}\n"), set_(b, ["core_log"], ""))),
            ("a core that started with the Veda predictor instead", "core's own logs", lambda b: set_(b, ["core_log"], "[core] H3 sparse attention: the Veda predictor 'p.safetensors'\n")),
            ("a core log that names VSA, but not as the family's attention", "core's own logs", lambda b: set_(b, ["core_log"], "[core] H3 sparse attention (h3_fasth3_omni): dense, no VSA\n")),
            # 10. the record's health
            ("a failed read in the record", "written without a failed read", lambda b: set_(doc(b), ["record_errors"], ["gateway log missing"])),
            ("a record with no record_errors list", "written without a failed read", lambda b: set_(doc(b), ["record_errors"], None)),
            ("a record of another version", "the record is version", lambda b: set_(doc(b), ["record_version"], 2)),
            ("no ledgers", "who holds the card", lambda b: drop(doc(b), ["ledgers"])),
            ("a ledger missing", "who holds the card", lambda b: doc(b)["ledgers"].pop(3)),
            ("a ledger that could not be read", "who holds the card", lambda b: doc(b)["ledgers"][2].__setitem__("read_ok", False)),
            ("a ledger of another core", "who holds the card", lambda b: doc(b)["ledgers"][1].__setitem__("core_pid", 9)),
            ("a ledger that does not add up", "who holds the card", lambda b: doc(b)["ledgers"][0]["total"].__setitem__("dedicated_mb", 1.0)),
            # 11. the post-steps
            ("no post-steps' record", "post-steps' record exists", lambda b: set_(b, ["post"], None)),
            ("post-steps that were skipped", "post-steps' record exists", lambda b: set_(b["post"], ["skipped"], True)),
            ("post-steps with a failed step", "post-steps' record exists", lambda b: set_(b["post"], ["errors"], ["c1: the job's output latents were not retained"])),
            ("post-steps of another session", "post-steps' record exists", lambda b: set_(b["post"], ["tag"], "other")),
            ("post-steps of another version", "post-steps' record exists", lambda b: set_(b["post"], ["record_version"], 2)),
            ("post-steps of another cell", "post-steps' record exists", lambda b: set_(b["post"], ["cell"], "ltx25_uncensored")),
            ("a post record with no reference step", "built from c1's and c3's own receipts", lambda b: set_(b["post"], ["reference"], None)),
            ("a reference whose jobs are not an object (the judge cannot read it)", "judge could read the session's data", lambda b: set_(b["reference"], ["jobs"], 5)),
            ("post-steps for a cancel too", "post-steps ran for every completion", lambda b: b["post"]["legs"].append(dict(copy.deepcopy(b["post"]["legs"][0]), id="c2"))),
            ("post-steps for one completion only", "post-steps ran for every completion", lambda b: b["post"]["legs"].pop()),
            ("a reference built from other receipts", "built from c1's and c3's own receipts", lambda b: set_(b["post"], ["reference", "args", 2], "gateway_c1=C:\\old\\c1.json")),
            ("a reference that exited 1", "built from c1's and c3's own receipts", lambda b: set_(b["post"], ["reference", "exit"], 1)),
            ("a reference built with an extra argument", "built from c1's and c3's own receipts", lambda b: b["post"]["reference"]["args"].append("--lenient")),
            ("a reference that was not written", "built from c1's and c3's own receipts", lambda b: set_(b["post"], ["reference", "written"], False)),
            ("a reference of another schema", "built from c1's and c3's own receipts", lambda b: set_(b["reference"], ["receipt"], "zethus.other/1")),
            ("no reference at all", "built from c1's and c3's own receipts", lambda b: set_(b, ["reference"], None)),
            ("a reference with a third job", "compares exactly the two completions", lambda b: b["reference"]["jobs"].__setitem__("extra", {})),
            ("a reference with misnamed jobs", "compares exactly the two completions", lambda b: b["reference"]["jobs"].__setitem__("gateway_c2", b["reference"]["jobs"].pop("gateway_c3"))),
            ("a reference of another job", "reference's files are this job's own", lambda b: set_(b["reference"], ["jobs", "gateway_c1", "source", "job_id"], "zethus_job_other")),
            ("a reference of another receipt", "reference's files are this job's own", lambda b: set_(b["reference"], ["jobs", "gateway_c1", "source", "receipt"], "C:\\other\\receipt.json")),
            ("a reference of other latents", "reference's files are this job's own", lambda b: set_(b["reference"], ["jobs", "gateway_c3", "output_video_latent", "data_sha256"], "7" * 64)),
            ("a reference of another audio latent", "reference's files are this job's own", lambda b: set_(b["reference"], ["jobs", "gateway_c1", "output_audio_latent", "data_sha256"], "6" * 64)),
            ("a reference of another clip", "reference's files are this job's own", lambda b: set_(b["reference"], ["jobs", "gateway_c1", "mp4", "sha256"], "5" * 64)),
            ("a reference whose clip is gone", "reference's files are this job's own", lambda b: set_(res(b, "c3"), ["output_file"], "S:\\none\\gone.mp4")),
            ("a reference whose decode finds other frames", "reference's own decode of the clip", lambda b: set_(b["reference"], ["jobs", "gateway_c1", "video", "frames"], 150)),
            ("a reference whose decode finds another size", "reference's own decode of the clip", lambda b: set_(b["reference"], ["jobs", "gateway_c3", "video", "width"], 640)),
            ("a reference whose decode finds another height", "reference's own decode of the clip", lambda b: set_(b["reference"], ["jobs", "gateway_c1", "video", "height"], 720)),
            ("a reference whose decode finds another frame rate", "reference's own decode of the clip", lambda b: set_(b["reference"], ["jobs", "gateway_c3", "video", "fps"], 30.0)),
            ("a reference whose decode finds mono audio", "reference's own decode of the clip", lambda b: set_(b["reference"], ["jobs", "gateway_c1", "audio", "layout"], "mono")),
            ("a reference whose decode finds another sample rate", "reference's own decode of the clip", lambda b: set_(b["reference"], ["jobs", "gateway_c1", "audio", "sample_rate"], 44100)),
            ("a reference whose runs differ", "reports finite latents and byte-identical runs", lambda b: set_(b["reference"], ["verdict", "byte_identical_runs"], False)),
            ("a reference whose latents are not finite", "reports finite latents and byte-identical runs", lambda b: set_(b["reference"], ["verdict", "latents_finite"], False)),
            ("a measurement that exited 1", "anchor measurement was made on this job's own", lambda b: set_(b["post"], ["legs", 0, "compare_exit"], 1)),
            ("a measurement with an extra argument", "anchor measurement was made on this job's own", lambda b: b["post"]["legs"][1]["compare_args"].append("--force")),
            ("a measurement of other latents", "anchor measurement was made on this job's own",
             lambda b: set_(b["post"], ["legs", 1, "compare_args", 2], "C:\\other\\video_latent.safetensors")),
            ("a measurement without the cancel receipt", "anchor measurement was made on this job's own", lambda b: b["post"]["legs"][0]["compare_args"].__delitem__(slice(-2, None))),
            ("a measurement against another anchor", "anchor measurement was made on this job's own", lambda b: set_(b["post"], ["legs", 0, "compare_args", 6], "C:\\other\\dump.pt")),
            ("a measurement into another receipt", "anchor measurement was made on this job's own", lambda b: set_(b["post"], ["legs", 1, "compare_args", 8], "C:\\old\\receipt.json")),
            ("a measurement with another retained directory", "anchor measurement was made on this job's own", lambda b: set_(b["post"], ["legs", 0, "retained_dir"], "C:\\other")),
            ("no merged receipt", "merged receipt is this job's receipt plus the measurement", lambda b: set_(b["merged"], ["c1"], None)),
            ("a merged receipt of another job", "merged receipt is this job's receipt plus the measurement", lambda b: set_(b["merged"]["c3"], ["job_id"], "zethus_job_other")),
            ("a merged receipt measured on other latents", "merged receipt is this job's receipt plus the measurement",
             lambda b: set_(b["merged"]["c1"], ["latent_compare", "candidate", "video", "sha256"], "4" * 64)),
            ("a merged receipt measured on another file", "merged receipt is this job's receipt plus the measurement",
             lambda b: set_(b["merged"]["c3"], ["latent_compare", "candidate", "audio", "path"], "C:\\other\\audio_latent.safetensors")),
            ("a merged receipt of another schema", "merged receipt is this job's receipt plus the measurement", lambda b: set_(b["merged"]["c1"], ["latent_compare", "schema"], "x/1")),
            ("a merged receipt with another anchor dump", "merged receipt is this job's receipt plus the measurement", lambda b: set_(b["merged"]["c1"], ["latent_compare", "anchor"], "C:\\other\\dump.pt")),
            ("a merged receipt with no measurement", "merged receipt is this job's receipt plus the measurement", lambda b: b["merged"]["c3"].pop("quality")),
            ("a merged receipt that carries another cancel latency", "merged receipt is this job's receipt plus the measurement", lambda b: set_(b["merged"]["c1"], ["cancel_latency_ms"], 60.0)),
            ("a gate that exited 1", "Phase 3 gate ran on the merged receipt", lambda b: set_(b["post"], ["legs", 0, "gate_exit"], 1)),
            ("a gate run with an extra argument", "Phase 3 gate ran on the merged receipt", lambda b: b["post"]["legs"][0]["gate_args"].append("--allow-missing")),
            ("a gate run on another baseline", "Phase 3 gate ran on the merged receipt", lambda b: set_(b["post"], ["legs", 1, "gate_args", 2], "tools/baselines/h3_short.json")),
            ("a gate run without the anchor", "Phase 3 gate ran on the merged receipt", lambda b: b["post"]["legs"][1]["gate_args"].__delitem__(slice(5, 7))),
            ("a gate run without the cancel receipt", "Phase 3 gate ran on the merged receipt", lambda b: b["post"]["legs"][0]["gate_args"].__delitem__(slice(7, 9))),
            ("a gate run without the reference", "Phase 3 gate ran on the merged receipt", lambda b: b["post"]["legs"][1]["gate_args"].__delitem__(slice(-2, None))),
            ("a gate run on an unmerged receipt", "Phase 3 gate ran on the merged receipt", lambda b: set_(b["post"], ["legs", 0, "gate_args", 4], "C:\\old\\raw.json")),
            ("a gate with a failing line", "Phase 3 gate ran on the merged receipt",
             lambda b: set_(b["gate_text"], ["c1"], b["gate_text"]["c1"].replace("PASS  the receipt's outcome is a completed job", "FAIL  the receipt's outcome is a completed job  [x]"))),
            ("a gate with a failing tally", "Phase 3 gate ran on the merged receipt", lambda b: set_(b["gate_text"], ["c3"], re.sub(r"\[(\d+) PASS / 0 FAIL\]", r"[\1 PASS / 2 FAIL]", b["gate_text"]["c3"]))),
            ("a gate with no tally", "Phase 3 gate ran on the merged receipt", lambda b: set_(b["gate_text"], ["c3"], b["gate_text"]["c3"].split("\n[")[0] + "\n")),
            ("a gate with a tally of nothing", "Phase 3 gate ran on the merged receipt", lambda b: set_(b["gate_text"], ["c3"], re.sub(r"\[(\d+) PASS / 0 FAIL\]", "[0 PASS / 0 FAIL]", b["gate_text"]["c3"]))),
            ("no gate log", "Phase 3 gate ran on the merged receipt", lambda b: set_(b["gate_text"], ["c1"], None)),
            ("a gate that skipped the envelope", "gate's log shows the arms ran", lambda b: set_(b["gate_text"], ["c1"], b["gate_text"]["c1"].replace(GATE_ENVELOPE, "[envelope] the run resolved to 'flash', not a sparse mode"))),
            ("a gate that skipped the anchor", "gate's log shows the arms ran", lambda b: set_(b["gate_text"], ["c3"], b["gate_text"]["c3"].replace(GATE_ANCHOR, "[anchor] none"))),
            ("a gate that skipped the cancel arm", "gate's log shows the arms ran", lambda b: set_(b["gate_text"], ["c1"], b["gate_text"]["c1"].replace(GATE_CANCEL, "cancel was not looked at"))),
            ("a gate that skipped the determinism arm", "gate's log shows the arms ran", lambda b: set_(b["gate_text"], ["c3"], b["gate_text"]["c3"].replace(GATE_REFERENCE, "no reference"))),
        ]
        for entry in faults:
            what, expect, mutate = entry[0], entry[1], entry[2]
            files = entry[3] if len(entry) > 3 else None
            run(f"caught: {what}", expect, mutate, files)
        # a promoted session: in-tree mode against a table that already grants, and one that does not
        promoted = copy.deepcopy(repo_table)
        for r in promoted["routes"]:
            if r["family"] == KEY and r.get("capability_cell") == CELL["capability_cell"]:
                r["qualification"] = "e2e_verified"

        def to_in_tree(b, table, stamp="e2e_verified"):
            b["repo_table"] = table
            doc(b)["routes"].update(mode="in_tree", provisional_floor="", provisional_sha256="")
            doc(b)["routes"]["decision"]["manifest_path"] = str(b["run_root"] / "backend/app/engine/ipc/native_routes.json")
            doc(b)["routes"]["decision"]["manifest_name"] = "native_routes.json"
            doc(b)["routes"]["decision"]["manifest_sha256"] = doc(b)["routes"]["repo_sha256_before"]
            for v in doc(b)["health_views"]:
                v["native_routes_manifest"] = "native_routes.json"
            for i in ("c1", "c3"):
                res(b, i)["qualification"] = stamp
                b["merged"][i]["result"]["qualification"] = stamp
            b["claim"] = {"qualification": stamp}

        floor0 = copy.deepcopy(repo_table)
        floor0["minimum_qualification"] = "build_verified"        # a table whose floor is the bottom rung: nothing to promote, every stamp reaches it
        unpromoted = copy.deepcopy(repo_table)
        for r in unpromoted["routes"]:
            if r["family"] == KEY and r.get("capability_cell") == CELL["capability_cell"]:
                r["qualification"] = "build_verified"             # the entry before it earned the floor (msg-119's world is `promoted` above; the live table no longer supplies this premise, Z-296)
        run("in-tree after the promotion (the entry, the claim and the stamp all e2e_verified) passes", None, lambda b: to_in_tree(b, promoted))
        run("in-tree with the floor at build_verified and an entry that reads it passes", None, lambda b: to_in_tree(b, floor0, "build_verified"))
        run("caught: in-tree before the promotion", "already reads at least the table's minimum", lambda b: to_in_tree(b, unpromoted))
        run("caught: in-tree with a core stamp below the table's minimum", "in-tree, the core's stamp reaches the table's minimum",
            lambda b: (to_in_tree(b, promoted), [(res(b, i).__setitem__("qualification", "build_verified"), b["merged"][i]["result"].__setitem__("qualification", "build_verified")) for i in ("c1", "c3")]))
        # the edges a rule allows: a session that sits exactly on a bound passes (a bound moved one notch is a rule changed)
        cap = float(clean["baseline"]["tolerances"]["memory"]["vram_dedicated_peak_mb_max"])
        bound = float(clean["baseline"]["tolerances"]["cancel"]["cancel_latency_ms_max"])
        def both(b, leg_id, path, value):
            """One edit of a completion's receipt, made on its merged copy too (the merged receipt is the receipt plus the measurement, and the judge holds it to that)."""
            set_(legs(b)[leg_id]["receipt"], path, value)
            set_(b["merged"][leg_id], path, value)

        # the family parameter: the entry is this family's entry on THIS cell, whatever else the table holds for the family, and nothing of the other family is taken for this one
        other = next((i for i, r in enumerate(clean["repo_table"]["routes"]) if r.get("family") == KEY and not serves_cell(r)), None)
        if other is None:
            verdict(f"{KEY} has an entry on another cell to hold the cell rules against", False, "the table names the family on one cell only: the cell vectors would test nothing")
        else:
            run("the family's entry on another cell moving in BOTH tables does not move the verdict", None,
                lambda b: [t["routes"][other].__setitem__("reason", "another cell's note") for t in (b["repo_table"], b["prov_table"])])
            run("a floor copy that changed the family's entry on another cell", "differs in its floor only", lambda b: set_(b["prov_table"], ["routes", other, "reason"], "other"))
            run("a floor copy that promoted the family's entry on another cell", "differs in its floor only", lambda b: set_(b["prov_table"], ["routes", other, "qualification"], "production_enabled"))
            run("a floor copy that dropped the family's entry on another cell", "differs in its floor only", lambda b: b["prov_table"]["routes"].pop(other))
            run("a floor copy that moved the family's entry on another cell to the end of the table", "differs in its floor only",
                lambda b: b["prov_table"]["routes"].append(b["prov_table"]["routes"].pop(other)))
            if other > 0:      # the order among the family's other cells and among everything else is kept: only the entry's place in the table moves
                run("a floor copy that moved the family's first entry on another cell to the front of the table", "differs in its floor only",
                    lambda b: b["prov_table"]["routes"].insert(0, b["prov_table"]["routes"].pop(other)))
        stranger = next(k for k in FAMILIES if k != KEY)

        def red(what: str, mutate) -> None:
            """A fault of the family parameter: at least one judged check must go red (the names are printed so a reader can see which)."""
            b = copy.deepcopy(clean)
            mutate(b)
            checks_, _r = judge(b)
            bad = [n for n, ok, _d in checks_ if not ok]
            verdict(what, bool(bad), f"no check went red; {len(checks_)} checks ran")
            print(f"        red: {[n[:60] for n in bad[:3]]}")

        red(f"a job whose result names {stranger} as its family", lambda b: set_(res(b, "c1"), ["family"], stranger))
        red(f"a job whose result names {stranger}'s model file", lambda b: set_(res(b, "c1"), ["model_id"], FAMILIES[stranger]["model"]))
        red(f"a route decision that names {stranger}", lambda b: set_(doc(b), ["routes", "decision", "family"], stranger))
        red("a route decision on another cell", lambda b: set_(doc(b), ["routes", "decision", "cell"], "linux+gfx1201"))
        red("a route decision that is not hybrid (the family routed to the worker)", lambda b: set_(doc(b), ["routes", "decision", "mode"], "legacy"))
        for what, edge in (("a staged text of exactly the bytes its elements need", lambda b: both(b, "c1", ["result", "staging", "text_hidden_states", "bytes"], 2 * 35 * TEXT_HIDDEN)),
                           ("a job with exactly three vram samples", lambda b: set_(legs(b)["c2"]["receipt"], ["vram", "samples"], 3)),
                           ("a core sampled exactly twice", lambda b: both(b, "c1", ["core_vram", "samples"], 2)),
                           ("a core that held exactly the floor of the card's memory", lambda b: both(b, "c1", ["core_vram", "peak_dedicated_mb"], CELL["core_floor_mb"])),
                           ("a worker peak of exactly the cap", lambda b: both(b, "c1", ["vram", "peak_dedicated_mb"], cap)),
                           ("a decision path written with forward slashes", lambda b: set_(doc(b), ["routes", "decision", "manifest_path"], doc(b)["routes"]["decision"]["manifest_path"].replace("\\", "/"))),
                           ("a retained directory spelled in another case", lambda b: set_(b["post"], ["legs", 0, "retained_dir"], b["post"]["legs"][0]["retained_dir"].upper())),
                           ("a cancel with exactly one acknowledgement", lambda b: set_(legs(b)["c2"]["receipt"], ["event_counts", "cancel_ack"], 1)),
                           ("a cancel of exactly the bound", lambda b: set_(legs(b)["c2"]["receipt"], ["cancel_latency_ms"], bound))):
            run(f"{what} passes", None, edge)
        run("a record with no cancel_at is held to the default trigger (denoise:3), which the cancel leg's receipt names", None, lambda b: drop(doc(b), ["cancel_at"]))
        run("a record whose cancel_at is empty is held to the default trigger too", None, lambda b: set_(doc(b), ["cancel_at"], ""))
        # the readings and the loader
        verdict("a bundle whose legs.json is another cell's is refused by the loader", _refuses(lambda: load_bundle(_write_other_cell(root, legs_path), None)))
        verdict("a bundle with a missing receipt is refused by the loader", _refuses(lambda: load_bundle(_write_missing_receipt(root, legs_path), None)))
        text_ok = read_text_loose(session / "phase3_gate_c1.log")
        for name, encoding, bom in (("UTF-8 with a BOM", "utf-8", b"\xef\xbb\xbf"), ("UTF-16 with a BOM", "utf-16", b""), ("UTF-16LE without a BOM", "utf-16-le", b""),
                                    ("UTF-16BE with a BOM", "utf-16-be", b"\xfe\xff")):
            probe = root / "decode_probe.log"
            probe.write_bytes(bom + (text_ok or "").encode(encoding))
            verdict(f"a gate log in {name} reads back as the same text", text_ok is not None and read_text_loose(probe) == text_ok, name)
        for name, raw_bytes in (("a NUL as its second byte only", b"a\x00bcd tail"), ("a NUL as its fourth byte only", b"abc\x00d tail")):
            probe = root / "decode_probe.log"
            probe.write_bytes(raw_bytes)
            verdict(f"a log with {name} is the UTF-8 it is, not a guessed UTF-16 (both of the first two even bytes must be NULs to guess)", read_text_loose(probe) == raw_bytes.decode("utf-8"), name)
        verdict("a log that cannot be read reads as None, not as empty text", read_text_loose(root / "no_such.log") is None)
        verdict("a bundle with a receipt that is not JSON is refused by the loader", _refuses(lambda: load_bundle(_write_garbage_receipt(root, legs_path), None)))
        verdict("the geometry the session serves is the baseline's size over the manifest's snap, rounded up (a vector worked by hand)",
                _attempt(expected_geometry, {"width": 832, "height": 480}, {"size_snap": 16}) == {"baseline": "832x480", "requested": "832x480", "snap": 16, "grid": "52x30"}
                and _attempt(expected_geometry, {"width": 833, "height": 481}, {"size_snap": 16}) == {"baseline": "833x481", "requested": "833x481", "snap": 16, "grid": "53x31"})
        verdict("a manifest with no size snap, a snap of zero or a negative one serves no geometry (and no division by zero)",
                all(_attempt(expected_geometry, {"width": 832, "height": 480}, m) is None for m in ({}, None, {"size_snap": 0}, {"size_snap": -16})))
        # the committed claim is read from native/qualification/<family>.json under the session's run root (the core's own directory beside its manifests), whatever name the state is under
        claim_file = run_root / CELL["claim_file"]
        claim_dir = claim_file.parent
        claim_dir.mkdir(parents=True, exist_ok=True)
        claim_file.write_text(json.dumps({"schema": "zethus.qualification/1", "family": KEY, "state": "e2e_verified", "backend": "hip"}), encoding="utf-8")
        try:
            loaded = _attempt(load_bundle, legs_path, session / "post.json")
        finally:
            claim_file.unlink()
            claim_dir.rmdir()
        verdict("the loader reads the family's committed claim from native/qualification/<family>.json under the session's run root",
                isinstance(loaded, dict) and (loaded.get("claim") or {}).get("state") == "e2e_verified", f"{loaded if not isinstance(loaded, dict) else loaded.get('claim')}")
        verdict("a session with no committed claim file has no claim", clean["claim"] is None, f"{clean['claim']}")
        # the gate log's reader, on vectors worked by hand (the synthetic session writes its logs in the shape the reader looks for, so only a fixed vector can notice a reader that is
        # looser or stricter than the gate's own lines)
        def reads(text, key, want) -> bool:
            got = _attempt(gate_view, text)
            return isinstance(got, dict) and got.get(key) == want
        arms = "\n".join([f"PASS  {GATE_CANCEL} 250 ms budget", f"PASS  {GATE_REFERENCE}", "[speed] stretch target 14.2958 s/step", "[speed] converged 13.4 s/step vs the target",
                          "[3 PASS / 0 FAIL]", "[2 PASS / 1 FAIL]"])
        verdict("a gate log that cannot be read says so", reads(None, "read", False))
        verdict("a gate log's tally is the LAST tally line it prints", reads(arms, "tally", (2, 1)))
        verdict("the speed line is the first line that starts with the converged label (a '[speed]' line of another kind is not it)", reads(arms, "speed", "[speed] converged 13.4 s/step vs the target"))
        verdict("the speed line is None when the gate prints none that starts with the converged label", reads("[speed] stretch target 14.2958 s/step\n", "speed", None))
        verdict("a PASS line for the cancel arm and one for the determinism arm are arms that ran", reads(arms, "cancel", True) and reads(arms, "reference", True))
        for what, text, key in (("a FAILED cancel arm", f"FAIL  {GATE_CANCEL} 250 ms budget", "cancel"), ("a FAILED determinism arm", f"FAIL  {GATE_REFERENCE}", "reference"),
                                ("a cancel arm only mentioned in a note", f"note: {GATE_CANCEL}", "cancel"), ("a determinism arm only mentioned in a note", f"note: {GATE_REFERENCE}", "reference"),
                                ("an anchor line only mentioned in a note", f"note: {GATE_ANCHOR} 14.2958", "anchor"), ("a proposed envelope", "[envelope] status=proposed: x", "envelope")):
            verdict(f"{what} is not an arm that ran", reads(text, key, False))
        verdict("the anchor arm and the ratified envelope arm are the lines that start with their text", reads(f"{GATE_ANCHOR} 14.2958 s/step", "anchor", True) and reads(f"{GATE_ENVELOPE}: x", "envelope", True))
        for what, text in (("a tally with text after it", "[3 PASS / 0 FAIL] and more"), ("a tally with text before it", "see [3 PASS / 0 FAIL]"), ("a tally with no digits", "[ PASS /  FAIL]"),
                           ("a tally with one number", "[3 PASS]")):
            verdict(f"{what} is no tally", reads(text, "tally", None))
        verdict("a tally is read through the carriage return and the indentation a Windows log carries", reads("   [4 PASS / 0 FAIL]  \r\n", "tally", (4, 0)))
        verdict("the failing lines are the lines that start with 'FAIL ' (a line that only begins with the word is not one)", reads("PASS  a\nFAIL  b\nFAILURE c\nFAIL d\n", "fails", ["FAIL  b", "FAIL d"]))
        # one job's figures from its receipt: the step times kept are the numbers, the converged step is the last of them, the steady step is that in milliseconds unless the receipt says it
        def figures(timing):
            got = _attempt(h3_facts, {"timing": timing})
            return got if isinstance(got, dict) else {}
        shown = figures({"step_times_s": [26.6, 19.1, "x", True, None, 14.0]})
        verdict("the step times kept are the numbers (a string, a boolean and a null are not step times)", shown.get("step_times_s") == [26.6, 19.1, 14.0], f"{shown.get('step_times_s')}")
        verdict("the converged step is the last step time, and the steady step is that in milliseconds", shown.get("converged_step_s") == 14.0 and shown.get("steady_step_ms") == 14000.0,
                f"{shown.get('converged_step_s')}, {shown.get('steady_step_ms')}")
        shown = figures({"step_times_s": [26.6, "x"]})
        verdict("a last entry that is not a number is not the converged step", shown.get("converged_step_s") == 26.6, f"{shown.get('converged_step_s')}")
        shown = figures({"step_times_s": [1.0, 2.0], "steady_step_ms": 1234.0})
        verdict("a steady step the receipt itself reports is kept", shown.get("steady_step_ms") == 1234.0, f"{shown.get('steady_step_ms')}")
        shown = figures({})
        verdict("a receipt with no step times has no converged step and no steady step", shown.get("step_times_s") == [] and shown.get("converged_step_s") is None and shown.get("steady_step_ms") is None,
                f"{shown}")
        lines = reading_lines(report["readings"]) + core_reading_lines(report["core_readings"]) + table_lines(report)
        verdict("the readings print for every job", sum("[READ]" in ln for ln in lines) >= 8 and any("literal" in ln for ln in lines), f"{len(lines)} lines")
        # the digest the receipts, the anchor and the comparison tool carry, against a vector worked by hand (the synthetic session writes its digests with the same function, so only
        # a fixed vector can notice that function being wrong): 1.0, -2.0 and 0.5 as little-endian float32 are 00 00 80 3f | 00 00 00 c0 | 00 00 00 3f
        known = hashlib.sha256(bytes.fromhex("0000803f" "000000c0" "0000003f")).hexdigest()
        verdict("the tensor digest is sha256 over the C-order float32 bytes (a vector worked by hand)", tensor_digest(array("f", [1.0, -2.0, 0.5])) == known, tensor_digest(array("f", [1.0, -2.0, 0.5])))
        # the command line, end to end on the synthetic session: its exit code is the verdict, its receipt is written under the verdict's name, and a fault turns both red
        post_path, cli_dir = session / "post.json", root / "cli_receipts"
        proc = _cli("--legs", str(legs_path), "--post", str(post_path), "--receipts-dir", str(cli_dir))
        passed = sorted(cli_dir.glob(f"*_{CELL['ticket'].lower().replace('-', '')}_h3_cell_check_pass.json")) if cli_dir.is_dir() else []
        verdict("the command line passes the clean session: exit 0, [VERDICT: PASS], one receipt named for the pass",
                proc.returncode == 0 and "[VERDICT: PASS]" in proc.stdout and len(passed) == 1, f"exit {proc.returncode}, {len(passed)} receipt(s), tail {proc.stdout[-160:]!r}")
        if passed:
            body = json.loads(passed[0].read_text(encoding="utf-8"))
            verdict("the receipt the command line wrote is this check's schema, passes, and lists every check the judge ran",
                    body.get("schema") == "zethus.h3-cell-check/1" and body.get("verdict") == "PASS" and len(body.get("checks") or []) == len(checks) and all(c.get("ok") for c in body["checks"])
                    and body.get("baseline") == CELL["baseline"] and (body.get("session") or {}).get("cell") == KEY, f"{sorted(body)[:12]}")
        dirty = json.loads(legs_path.read_text(encoding="utf-8"))
        dirty["dirty_files"] = ["backend/app/x.py"]
        dirty_path = session / "dirty_legs.json"
        dirty_path.write_text(json.dumps(dirty), encoding="utf-8")
        proc = _cli("--legs", str(dirty_path), "--post", str(post_path), "--receipts-dir", str(cli_dir))
        failed_receipts = sorted(cli_dir.glob(f"*_{CELL['ticket'].lower().replace('-', '')}_h3_cell_check_fail.json")) if cli_dir.is_dir() else []
        verdict("the command line fails a dirty tree: exit 1, [VERDICT: FAIL], a receipt named for the fail",
                proc.returncode == 1 and "[VERDICT: FAIL]" in proc.stdout and "[FAIL] " in proc.stdout and len(failed_receipts) == 1, f"exit {proc.returncode}, {len(failed_receipts)} receipt(s)")
        proc = _cli("--legs", str(legs_path), "--post", str(post_path), "--no-receipt", "--receipts-dir", str(root / "no_receipt"))
        verdict("--no-receipt writes no receipt", proc.returncode == 0 and not (root / "no_receipt").exists(), f"exit {proc.returncode}")
        proc = _cli("--legs", str(_write_other_cell(root, legs_path)), "--post", str(post_path), "--receipts-dir", str(root / "refused"))
        verdict("a record of another cell is refused by the command line: exit 1 and a [FAIL] line, no receipt", proc.returncode == 1 and "[FAIL]" in proc.stdout and not (root / "refused").exists(), f"exit {proc.returncode}")
        proc = _cli("--legs", str(legs_path), "--post", str(root / "no_such_post.json"), "--no-receipt")
        verdict("a session whose post-steps' record is missing fails on the command line", proc.returncode == 1 and "[VERDICT: FAIL]" in proc.stdout, f"exit {proc.returncode}")
        if part in ("all", "script") and KEY != DEFAULT_FAMILY:
            print(f"  [note] the session script (h3_cell_session.ps1) and the gate binding are the {DEFAULT_FAMILY} cell's: not run for {KEY}")
        if part in ("all", "script") and KEY == DEFAULT_FAMILY:
            failures += script_binding(baseline, json.loads(legs_path.read_text(encoding="utf-8")), json.loads(post_path.read_text(encoding="utf-8")))
    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def _cli(*args: str) -> subprocess.CompletedProcess:
    """This file's own command line, run as a user would (a child process in the tree's root)."""
    return subprocess.run([sys.executable, str(Path(__file__).resolve()), "--family", KEY, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, cwd=str(ROOT))


def _refuses(fn) -> bool:
    """True when `fn` raises BundleError: the loader's own refusal. Any other exception is a loader that broke, not one that refused."""
    try:
        fn()
    except BundleError:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


def _attempt(fn, *args):
    """`fn(*args)`, or the exception it raised. A vector states what a function returns for an input; a function that dies on it has not returned that, and the row says so instead of the
    self-test dying with it."""
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001
        return exc


def _write_other_cell(root: Path, legs_path: Path) -> Path:
    doc = json.loads(legs_path.read_text(encoding="utf-8"))
    doc["cell"] = "ltx25_uncensored"
    out = root / "other_cell_legs.json"
    out.write_text(json.dumps(doc), encoding="utf-8")
    return out


def _write_garbage_receipt(root: Path, legs_path: Path) -> Path:
    doc = json.loads(legs_path.read_text(encoding="utf-8"))
    bad = root / "garbage_receipt.json"
    bad.write_text("this is not json", encoding="utf-8")
    doc["legs"][0]["receipt"] = str(bad)
    out = legs_path.parent / "garbage_receipt_legs.json"
    out.write_text(json.dumps(doc), encoding="utf-8")
    return out


def _write_missing_receipt(root: Path, legs_path: Path) -> Path:
    doc = json.loads(legs_path.read_text(encoding="utf-8"))
    doc["legs"][0]["receipt"] = "outputs/receipts/none.json"
    out = legs_path.parent / "missing_receipt_legs.json"
    out.write_text(json.dumps(doc), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------------------------------- the session script, held to this judge
# Three ways, none of which needs the card. (1) -DryRun, with every switch that changes the plan: the command lines it prints are the baseline's frozen request and the post-steps this
# judge holds the record to, worked out here from the baseline and the tools' own option names. (2) The records: the statements of every hashtable the script writes into legs.json and
# post.json, key by key and expression by expression (a PowerShell hashtable read as text: strings and nesting are known, so a nested table is a value and never a key of its own).
# (3) The lines the session's behaviour rests on, and the order they run in, as literals: what no synthetic session reaches, because it needs the lease, the card and the live machine.
# A script that moves on makes these tables move with it; the check says which line changed.
_SAME = ...          # in a record table: the value is a nested table, held by its own entry

RECORD_TABLES = (
    ("legs.json", r'Write-Utf8 "\$log\\legs\.json" \(\(\[ordered\]@\{',
     {"record_version": "1", "cell": "$Cell", "ticket": "$def.ticket", "tag": "$Tag", "run_root": "$root", "head": "$head", "dirty_files": "@($dirtyBackend)", "core_pid": "$core.Id",
      "core_started": "$coreStarted", "core_alive_at_end": "$coreAlive", "core_freshness_exit": "$freshExit", "allow_stale_core": "[bool]$AllowStaleCore",
      "code_changed_during": "@($changedDuring)", "shim_lines": "$shimLines", "cancel_at": "$CancelAt", "python": "$py", "ckpts": "$CkptsDir", "bin": "$bin",
      "zethus_env_cleared": "@($zethusCleared)", "geometry": "$geometry", "keep_staging": "$true", "ps_host": "$psHost", "record_errors": "@($recordErrors)", "routes": _SAME,
      "ledgers": "@($ledgers)", "health_views": "@($healthViews)", "poll_gauge_on": "[bool]$gaugeDir", "legs": "@($legs)"}),
    ("legs.json's routes", r'routes = \[ordered\]@\{',
     {"mode": "$routeMode", "repo_floor": "$repoFloor", "provisional_floor": "$provFloor", "entry_state": "$entryState", "provisional_file": "'native_routes.provisional.json'",
      "provisional_sha256": "$provSha", "repo_sha256_before": "$repoShaBefore", "repo_sha256_after": "$repoShaAfter", "decision": "$routeDecision"}),
    ("legs.json, the short record written when the whole one will not serialize",
     r'Write-Utf8 "\$log\\legs\.json" \(\(\[ordered\]@\{(?=\s*record_version = 1; cell = \$Cell; ticket = \$def\.ticket; tag = \$Tag; run_root = \$root; head = \$head\s*\n)',
     {"record_version": "1", "cell": "$Cell", "ticket": "$def.ticket", "tag": "$Tag", "run_root": "$root", "head": "$head", "record_errors": "@($recordErrors)", "legs": "@($legs)"}),
    ("a leg's row", r'\[void\]\$legs\.Add\(\[ordered\]@\{',
     {"id": "$job.id", "kind": "$job.kind", "tag": "$jobTag", "receipt": "$receipt", "runlog": "$runLog", "exit": "$legExit", "host_memory_before": "$memBefore", "job_record": "$jobRecord",
      "poll_gauge": "@($gaugeFiles)"}),
    ("post.json", r'Write-Utf8 "\$log\\post\.json" \(\(\[ordered\]@\{',
     {"record_version": "1", "cell": "$Cell", "tag": "$Tag", "skipped": "[bool]$NoPost", "reference": "$referenceRecord", "legs": "@($postLegs)", "errors": "@($postErrors)"}),
    ("post.json's reference", r'\$referenceRecord = \[ordered\]@\{',
     {"path": "$referencePath", "args": "@($refArgs)", "exit": "$refExit", "log": "$refLog", "written": "[bool](Test-Path -LiteralPath $referencePath)"}),
    ("a post-step row", r'\$row = \[ordered\]@\{(?=\s*id = \$id;)',
     {"id": "$id", "receipt": "$paths[$id]", "retained_dir": "''", "merged": "''", "compare_args": "@()", "compare_exit": "$null", "compare_log": "''", "gate_args": "@()",
      "gate_exit": "$null", "gate_log": "''"}),
)

# the lines (exact text, once unless a count is given) that the session's behaviour rests on: the refusals and their exit codes, the environment it sets and clears, the processes it starts, the
# leg loop, the record's reads, the teardown, the post-steps and the judge's own call. (what it does, the line, how many times)
SCRIPT_LINES = (
    ("a filed daemon job refuses the session with 7", 'if ($pending.Count -gt 0 -and -not $IgnorePending) { Refuse 7 "', 1),
    ("a running core refuses it with 4", 'if (Get-Process zethus-core -ErrorAction SilentlyContinue) { Refuse 4 "a zethus-core is already running', 1),
    ("a listener on 31100 is looked for", 'if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) {', 1),
    ("a listener on 31100 refuses it with 4", 'Refuse 4 "something already listens on 31100', 1),
    ("a live Zethus python refuses it with 4", 'if (-not (Test-NoZethusPython)) { Refuse 4 "a Zethus gateway or worker python is alive', 1),
    ("a build or a test running refuses it with 8", 'if (-not $IgnoreBusy) { Refuse 8 "a timing taken against a loaded machine is not a baseline', 1),
    ("a stale core is looked for", 'if ($freshExit -ne 0 -and -not $AllowStaleCore) {', 1),
    ("a stale core refuses it with 5", 'Refuse 5 "the core is not fresh against main', 1),
    ("too little host RAM refuses it with 6", 'if ($freeRamGb -lt $MinFreeRamGb) { Refuse 6 "not enough available host RAM', 1),
    ("a store that is not the baseline's refuses it with 2", 'if ($missingFiles.Count -gt 0) { Refuse 2 "the checkpoint store does not match the baseline', 1),
    ("a geometry the core would not serve refuses it with 2", 'if (-not $geometryServable) { Refuse 2 "the baseline', 1),
    ("a missing anchor refuses it with 2", 'if ($anchorMissing.Count -gt 0 -and -not $NoPost) { Refuse 2 "the anchor the post-steps measure against is not on disk', 1),
    ("a route table with no digest refuses it with 2", 'if (-not $repoShaBefore) { Refuse 2 "the repository', 1),
    ("a floor copy that could not be written refuses it with 2", 'if ($LASTEXITCODE -ne 0) { Refuse 2 "could not write the provisional route table', 1),
    ("a floor copy with no digest refuses it with 2", 'if (-not $provSha) { Refuse 2 "the provisional route table cannot be read for its digest', 1),
    ("a floor copy that is not the repository's refuses it with 2", 'if ($routesExit -ne 0) { Refuse 2 "the provisional route table is not the repository', 1),
    ("route tables that cannot be read refuse it with 2", '} catch { Refuse 2 "the route tables cannot be read for their floors', 1),
    ("a dirty tree is looked for", 'if ($dirtyBackend.Count -gt 0 -and -not $AllowDirty) {', 1),
    ("a dirty tree refuses it with 9", 'Refuse 9 "the tree the session runs from has', 1),
    ("a lease that is not free ends it with 3", 'if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }', 1),
    ("-PreflightOnly keeps the refusal and goes on", 'if ($PreflightOnly) { [void]$refusals.Add([ordered]@{ code = $code; why = $why }); return }', 1),
    ("a live session exits with the refusal's own code", "    exit $code\n", 1),
    ("-PreflightOnly exits with the first refusal's code", 'exit ([int]$refusals[0].code)', 1),
    ("the grid is the baseline's size over the manifest's snap", '$gridW = [int][math]::Ceiling([double]$fz.width / [double]$snap); $gridH = [int][math]::Ceiling([double]$fz.height / [double]$snap)', 1),
    ("the core serves a grid that is even on each axis", '$geometryServable = ($snap -gt 0 -and $gridW -gt 0 -and $gridH -gt 0 -and $gridW % 2 -eq 0 -and $gridH % 2 -eq 0)', 1),
    ("the cancel bound is the baseline's", '$cancelMs = [int]$base.tolerances.cancel.cancel_latency_ms_max', 1),
    ("the RAM the session wants is 12 GB", '[double]$MinFreeRamGb = 12,', 1),
    ("the gap between jobs is 5 s", '[int]$GapSec = 5,', 1),
    ("a job times out at 1500 s", '[int]$TimeoutSec = 1500,', 1),
    ("the lease lasts 60 minutes", '[int]$LeaseTtlMin = 60', 1),
    ("c2 is cancelled at denoise:3 by default", '[string]$CancelAt = "denoise:3",', 1),
    ("the core's freshness is judged against main's tree", "$fresh = & python (Join-Path $mainRoot 'tools\\ops\\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $mainRoot 2>&1", 1),
    ("a component of another size than the manifest's is a fault", 'elseif ((Get-Item -LiteralPath $p).Length -ne [int64]$c.file_size)', 1),
    ("the weights gate reads the store the core and the worker use", '$missingFiles = @(Get-StoreFaults $CkptsDir)', 1),
    ("the anchor dump is the Z-148 legacy VSA dump", "anchorDump = 'Temp\\golden\\h3_fasth3_omni_short_latents.pt'", 1),
    ("the lease asks for the cell's dedicated memory", "minDedicatedMb = 16000", 1),
    ("the text cache is the engine's own directory for the family", '$cacheDir = Join-Path $root "Temp\\ipc_text_cache\\$Cell"', 1),
    ("the text cache is set aside, never deleted", 'Move-Item -LiteralPath $cacheDir -Destination $textCacheAside -ErrorAction Stop', 1),
    ("the tree's own changes are looked for under backend, native, the build file and the runner", "git -C $root status --porcelain -- backend native CMakeLists.txt tools/ops/run_generation_test.py", 1),
    ("code that moved during the session is looked for under the same paths", "git -C $root diff --name-only $head HEAD -- backend native CMakeLists.txt tools/ops/run_generation_test.py", 1),
    ("the floor copy is written by the floor tool from the repository's table", '& $py "$PSScriptRoot\\provisional_floor.py" --family $Cell --table $repoRoutes --out $provFile *> "$log\\provisional_floor.log"', 1),
    ("the floor copy is checked against the repository's table", '$routesCheck = @(& $py "$PSScriptRoot\\provisional_floor.py" --check --repo-table $repoRoutes --prov-table $provFile --family $Cell 2>&1)', 1),
    ("the floor copy is skipped for an in-tree session", "if (-not $InTreeRoutes) {\n    & $py", 1),
    ("the lease is taken with the cell's memory and a ttl", 'python $lease acquire --agent cursor --task "$($def.ticket) first gateway hybrid job on $Cell ($Tag)" --min-dedicated-mb $def.minDedicatedMb --min-shared-mb 3200 --ttl $LeaseTtlMin', 1),
    ("the session clears the variables that would make it another experiment", 'Remove-Item Env:ZETHUS_FORCE_ROUTE, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_TEXT_CACHE, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue', 1),
    ("and keeps the interpreter's name", "$cleared = @($present | Where-Object { $_ -ne 'ZETHUS_PYTHON' })", 1),
    ("the card is visible while the session runs", 'Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue', 1),
    ("the lease is marked as held for the runner", "$env:ZETHUS_GPU_LEASE_HELD = '1'", 1),
    ("one checkpoint root for the core and the worker", '$env:ZETHUS_CKPTS_DIR = $CkptsDir', 1),
    ("the gauge folder is the session's own", "$gaugeDir = Join-Path $log 'poll_gauge'", 1),
    ("an earlier run's gauge files are removed, and a leg's own are the ones that are new", "-Filter 'poll_gauge_*.json'", 2),
    ("a leg's gauge files are the ones the folder did not hold before", '$gaugeFiles = @($gaugeNow | Where-Object { $gaugeSeen -notcontains $_ })', 1),
    ("an earlier run's gauge files are removed", 'Remove-Item -LiteralPath $stale.FullName -Force -ErrorAction SilentlyContinue', 1),
    ("a leg's gauge files are remembered for the next leg", '$gaugeSeen = @($gaugeSeen) + $gaugeFiles', 1),
    ("the gauge file is waited for", 'for ($attempt = 0; $attempt -lt 6 -and $gaugeFiles.Count -eq 0; $attempt++) {', 1),
    ("the core is waited for 60 s", 'for ($i = 0; $i -lt 60; $i++) {', 1),
    ("a core that exited early is noticed", 'if ($core.HasExited) { "core exited early: $($core.ExitCode)"; break }', 1),
    ("a core that did not become ready stops the session", 'if (-not $ready) { "core did not become ready"; Get-Content "$log\\core_stderr.log" -Tail 10; $failed = $true; exit 1 }', 1),
    ("the core's ready line is printed", """(Get-Content "$log\\core_stdout.log" | Select-String 'core_ready' | Select-Object -First 1).Line""", 1),
    ("the core is told where the gauge is", 'if ($gaugeDir) { $env:ZETHUS_POLL_GAUGE = $gaugeDir }', 1),
    ("the core serves on the HIP backend from the build's own plugin folder", "-ArgumentList @('serve', '--backend', 'hip', '--plugin-dir', $bin)", 1),
    ("the core's two streams are kept apart", '-RedirectStandardOutput "$log\\core_stdout.log" -RedirectStandardError "$log\\core_stderr.log" -PassThru -WindowStyle Hidden', 1),
    ("the core is ready when its stdout says so", """if ((Get-Content "$log\\core_stdout.log" -ErrorAction SilentlyContinue | Select-String 'core_ready')) { $ready = $true; break }""", 1),
    ("the gateway reads the floor copy unless the session is in-tree", 'if (-not $InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }', 1),
    ("the route is checked by the repository's own code against the live core", '& $py "$PSScriptRoot\\route_check.py" --model $def.model *> "$log\\route_check.log"', 1),
    ("a route that is not hybrid stops the session", 'if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid for $($def.model)"; $failed = $true; exit 1 }', 1),
    ("the gateway starts", 'if (-not (Start-Gateway)) { "gateway did not become healthy"; $failed = $true; exit 1 }', 1),
    ("a core that is gone stops the legs", 'if ($core.HasExited) { "the core is gone ($($core.ExitCode)): stopping"; $failed = $true; break }', 1),
    ("a leg is run by the runner on the gateway", '$legExit = Invoke-Runner $job.kind $jobTag $runLog $job.cancel_at', 1),
    ("the runner's lines arrive as they are printed", "$env:PYTHONUNBUFFERED = '1'", 1),
    ("the runner is run with the arguments the one builder makes", '& $py @runnerArgs 2>&1 | ForEach-Object {', 1),
    ("a leg that failed or left no receipt is a failure", 'if ($legExit -ne 0 -or -not $receipt) {', 1),
    ("a cancel leg that missed but wrote its receipt lets the repeat go on", "if ($job.kind -eq 'cancel' -and $receipt -and -not $core.HasExited) {", 1),
    ("the jobs are spaced", 'Start-Sleep -Seconds $GapSec', 1),
    ("the gateway is stopped by the guard, which stops only what this session started", 'return (Stop-OwnGateway)', 1),
    ("the core is stopped", 'if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }', 1),
    ("the gateway's log is kept", "Copy-Item (Join-Path $root 'backend\\logs\\backend-31100.log') \"$log\\gateway.log\" -ErrorAction SilentlyContinue", 1),
    ("the lease is released by the agent that took it", 'python $lease release --agent cursor', 1),
    ("what the session set is removed again", 'Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_POLL_GAUGE, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue', 1),
    ("the post-steps hide the card", "$env:HIP_VISIBLE_DEVICES = '-1'; $env:CUDA_VISIBLE_DEVICES = '-1'", 1),
    ("the post-steps run on whatever completions were left", 'if ($legs.Count -gt 0 -and -not $NoPost) {', 1),
    ("the reference needs both completions", "if ($paths['c1'] -and $paths['c3']) {", 1),
    ("the reference's path", "$referencePath = Join-Path $root ('outputs\\receipts\\{0}_{1}_native_reference.json' -f (Get-Date -Format 'yyyyMMdd-HHmmss'), $Tag)", 1),
    ("the reference is made by the one builder", '$refArgs = Get-ReferenceArgs $paths[\'c1\'] $paths[\'c3\'] $referencePath', 1),
    ("the reference's log is read back", '& $py @refArgs 2>&1 | Out-File -LiteralPath $refLog -Encoding utf8', 1),
    ("a measurement is made of each completion", "foreach ($leg in @($legs | Where-Object { $_.kind -eq 'completion' })) {", 1),
    ("the retained latents are the job's own staging directory", "if ($doc.result -and $doc.result.staging_retained -and $doc.result.staging_retained.dir) { $dir = [string]$doc.result.staging_retained.dir }", 1),
    ("the video latent", "$video = if ($dir) { Join-Path $dir 'video_latent.safetensors' } else { '' }", 1),
    ("the audio latent", "$audio = if ($dir) { Join-Path $dir 'audio_latent.safetensors' } else { '' }", 1),
    ("the merged receipt's name carries the receipt's own stamp", '$stampPart = (Split-Path $paths[$id] -Leaf).Substring(0, 15)', 1),
    ("the merged receipt's path", "$merged = Join-Path $root ('outputs\\receipts\\{0}_{1}_{2}_merged.json' -f $stampPart, $Tag, $id)", 1),
    ("only c1 carries the cancel receipt", "$cancelHere = if ($id -eq 'c1') { $paths['c2'] } else { '' }", 1),
    ("the measurement is made by the one builder", '$cmpArgs = Get-CompareArgs $video $audio $paths[$id] $merged $cancelHere', 1),
    ("the measurement's merged receipt and log are recorded", '$row.merged = $merged; $row.compare_args = @($cmpArgs); $row.compare_log = "$log\\anchor_measurement_$id.log"', 1),
    ("the measurement's log is read back", '& $py @cmpArgs 2>&1 | Out-File -LiteralPath $row.compare_log -Encoding utf8', 1),
    ("the measurement's exit is recorded", '$row.compare_exit = $LASTEXITCODE', 1),
    ("the gate is run on the merged receipt by the one builder", '$gateArgs = Get-GateArgs $merged $cancelHere $referencePath', 1),
    ("the gate's arguments and log are recorded", '$row.gate_args = @($gateArgs); $row.gate_log = "$log\\phase3_gate_$id.log"', 1),
    ("the gate's log is read back", '& $py @gateArgs 2>&1 | Out-File -LiteralPath $row.gate_log -Encoding utf8', 1),
    ("the gate's exit is recorded", '$row.gate_exit = $LASTEXITCODE', 1),
    ("a retained directory is recorded", '$row.retained_dir = $dir', 1),
    ("a failing measurement or gate fails the session", 'if ($row.compare_exit -ne 0 -or $row.gate_exit -ne 0) { $failed = $true }', 1),
    ("the judge is run on the two records", '& $py "$PSScriptRoot\\h3_cell_check.py" --legs "$log\\legs.json" --post "$log\\post.json" --receipts-dir (Join-Path $root \'outputs\\receipts\') 2>&1 | Out-File -LiteralPath "$log\\h3_cell_check.log" -Encoding utf8', 1),
    ("a judge that fails fails the session", 'if ($checkExit -ne 0) { $failed = $true }', 1),
    ("a session that ran no job is a failure", '} else { "no job ran: h3_cell_check not run"; $failed = $true }', 1),
    ("a failed session exits 1", 'if ($failed) { exit 1 }', 1),
    ("the health view reads the gateway's own endpoint", 'Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/v1/system/health" -TimeoutSec 10 -ErrorAction Stop', 1),
    ("the health view keeps the worker's runtime view beside the counter", "foreach ($key in 'vram_dedicated_used_mb', 'vram_dedicated_runtime_mb', 'vram_dedicated_os_mb', 'vram_dedicated_os_source', 'vram_dedicated_os_age_s') { $row[$key] = $health.$key }", 1),
    ("the health view names the manifest in force", "$row['native_routes_manifest'] = $health.native_routes.manifest", 1),
    ("the health view says whether a core is connected", "$row['native_routes_core_connected'] = $health.native_routes.core_connected", 1),
    ("the job's own record is read from the gateway", 'Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/v1/jobs/$jobId" -TimeoutSec 5 -ErrorAction Stop', 1),
    ("the card's ledger is read through the ledger tool, with the core's pid and this lease", "$said = @(python (Join-Path $PSScriptRoot 'gpu_ledger.py') --label $label --out $file --core-pid ([int]$core.Id) --lease $lease 2>&1)", 1),
    ("the runner's receipt line is read from the leg's log", "$line = Select-String -Path $runLog -Pattern '^\\d+\\s+\\s*receipt:\\s*(.+)$' -ErrorAction SilentlyContinue | Select-Object -Last 1", 1),
    ("the route decision is read from the route check's log", """$decisionLine = Select-String -Path "$log\\route_check.log" -Pattern '^route decision:\\s*(\\{.*\\})\\s*$' -ErrorAction Stop | Select-Object -Last 1""", 1),
)

# the order the session does things in (what it guarantees, the lines that have to come in this order)
SCRIPT_ORDER = (
    ("the floor copy is written, then checked, before the lease is taken",
     ('provisional_floor.py" --family $Cell --table', 'provisional_floor.py" --check --repo-table', "python $lease acquire")),
    ("the preflight ends before the lease is taken", ("--- preflight only: every check before the lease passed", "python $lease acquire")),
    ("the lease is taken before the core starts, and the core before the gateway", ("python $lease acquire", 'Start-Process -FilePath "$bin\\zethus-core.exe"', "if (-not (Start-Gateway))")),
    ("the gauge variable is set for the core and removed once it has started",
     ('if ($gaugeDir) { $env:ZETHUS_POLL_GAUGE = $gaugeDir }', 'Start-Process -FilePath "$bin\\zethus-core.exe"', "Remove-Item Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue")),
    ("the text cache is set aside before the core starts, so that c1 misses", ("Move-Item -LiteralPath $cacheDir", 'Start-Process -FilePath "$bin\\zethus-core.exe"')),
    ("the floor copy is the gateway's table before the route is checked and before the gateway starts",
     ('if (-not $InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }', '& $py "$PSScriptRoot\\route_check.py" --model', "if (-not (Start-Gateway))")),
    ("the staging is kept from the moment the gateway starts", ("$env:ZETHUS_KEEP_H3_STAGING = '1'", "if (-not (Start-Gateway))")),
    ("each leg reads the ledger and the health view before the runner and again after it",
     ('Get-GpuLedger "before_$($job.id)"', 'Get-HealthView "before_$($job.id)"', "$legExit = Invoke-Runner", 'Get-GpuLedger "after_$($job.id)"', 'Get-HealthView "after_$($job.id)"')),
    ("the record is written after the legs and before the teardown", ('$jobTag = "${Tag}_$($job.id)"', 'Write-Utf8 "$log\\legs.json"', '"--- teardown"')),
    ("the teardown stops the gateway, then the core, then releases the lease, then clears the environment",
     ("[void](Stop-Gateway)", "Stop-Process -Id $core.Id -Force", "python $lease release --agent cursor", "Remove-Item Env:ZETHUS_GPU_LEASE_HELD")),
    ("the card is hidden only after the lease is released", ("python $lease release --agent cursor", "$env:HIP_VISIBLE_DEVICES = '-1'")),
    ("the reference is made before the measurements and the gates that read it", ("$refArgs = Get-ReferenceArgs", "$cmpArgs = Get-CompareArgs", "$gateArgs = Get-GateArgs")),
    ("the post-steps' record is written before the judge reads it", ('Write-Utf8 "$log\\post.json"', 'h3_cell_check.py" --legs')),
)

# the options the script hands to the tools it calls, held to the tools' own sources: (the tool's source, the options and words it must still carry, and the script must still use)
TOOL_OPTIONS = (
    ("tools/ops/gpu_lease.py", ("acquire", "release", "status", "--agent", "--task", "--min-dedicated-mb", "--min-shared-mb", "--ttl")),
    ("tools/ops/core_freshness.py", ("--repo",)),
    ("native/tools/gateway_session/gpu_ledger.py", ("--label", "--out", "--core-pid", "--lease")),
    ("native/tools/gateway_session/route_check.py", ("--model",)),
    ("native/tools/gateway_session/provisional_floor.py", ("--family", "--table", "--out", "--check", "--repo-table", "--prov-table")),
    ("tools/ops/run_generation_test.py", ("--model", "--prompt", "--resolution", "--frames", "--steps", "--seed", "--timeout", "--negative", "--cancel-at", "--test-cancel-ms", "--expect-engine",
                                          "--expect-audio", "--tag")),
    ("native/tools/h3_native_reference.py", ("--job", "--tag", "--out")),
    ("native/tools/h3_latent_compare.py", ("--video", "--audio", "--anchor", "--merge-into", "--out", "--cancel-receipt")),
    ("tools/ops/probe_phase3_gate.py", ("--baseline", "--receipt", "--anchor", "--cancel-receipt", "--native-reference")),
)


def ps_table(text: str, rx: str) -> dict[str, str] | None:
    """The statements of the first PowerShell hashtable literal whose opening `@{` ends the match of `rx`: {key: its expression, whitespace squeezed}. The scan knows quoted strings (a doubled
    quote is a quote) and nesting, so a nested table or a parenthesised expression is part of its key's value. None when `rx` is not in the text or the table never closes."""
    found = re.search(rx, text)
    if found is None:
        return None
    statements: list[str] = []
    depth, start, quote, i = 1, found.end(), "", found.end()
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "`" and quote == '"':
                i += 1
            elif ch == quote:
                if text[i + 1:i + 2] == quote:
                    i += 1
                else:
                    quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch in "{(":
            depth += 1
        elif ch in "})":
            depth -= 1
            if depth == 0:
                statements.append(text[start:i])
                break
        elif ch in ";\n" and depth == 1:
            statements.append(text[start:i])
            start = i + 1
        i += 1
    else:
        return None
    table: dict[str, str] = {}
    for statement in statements:
        part = re.match(r"\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$", statement, re.S)
        if part is None:
            if statement.strip():
                table[f"<unreadable: {statement.strip()[:40]}>"] = ""
            continue
        table[part.group(1)] = re.sub(r"\s+", " ", part.group(2))
    return table


DRY_BANNER = "--- dry run: nothing is started, no lease is taken, no file is written"


def dry_expectations(baseline: dict, *, tag: str = "z253_fasth3", cancel_at: str = "denoise:3", timeout: int = 1500, no_cancel: bool = False, no_repeat: bool = False, no_post: bool = False,
                     no_gauge: bool = False, in_tree: bool = False) -> list[tuple[str, str]]:
    """What -DryRun has to print for a set of switches, worked out from the baseline and the tools' own option names: every line between its banner and the judge's own line, in order, as
    (name, the exact line). A line the plan does not have is a line the dry run must not print."""
    frozen = baseline["frozen"]
    size = f"{frozen['width']}x{frozen['height']}"
    common = (f"python tools/ops/run_generation_test.py --model {CELL['model']} --prompt {frozen['prompt']} --resolution {size} --frames {frozen['frames']} --steps {frozen['steps']} "
              f"--seed {frozen['seed']} --timeout {timeout}")
    cancel_ms = int(baseline["tolerances"]["cancel"]["cancel_latency_ms_max"])
    table = "the repository's own (in-tree)" if in_tree else "a provisional copy with the floor lowered to the family's own state"
    manifest = lc.load_json(ROOT / str(baseline["manifest"]["path"]))
    geometry = expected_geometry(frozen, manifest) or {}
    # in the order the dry run prints them: the geometry the session serves, the banner, the header, the legs, the gauge and staging lines, then the post-steps
    have = [("the geometry line", f"geometry: the baseline says {geometry.get('baseline')}; served as it is (the core's H3 size rule: the latent grid ceil(size / {geometry.get('snap')}) is even on each "
                                  f"axis: {geometry.get('grid')})"),
            ("the banner", DRY_BANNER),
            ("the plan's header", f"cell {KEY} ({CELL['ticket']}), tag {tag}, route table: {table}"),
            ("c1's command line", f"leg c1 [completion]: {common} --expect-engine hybrid --expect-audio --tag {tag}_c1")]
    if not no_cancel:
        have.append(("c2's command line", f"leg c2 [cancel]: {common} --cancel-at {cancel_at} --test-cancel-ms {cancel_ms} --tag {tag}_c2"))
    if not no_repeat:
        have.append(("c3's command line", f"leg c3 [completion]: {common} --expect-engine hybrid --expect-audio --tag {tag}_c3"))
    have.append(("the gauge line", "poll gauge: off (-NoPollGauge)" if no_gauge else "poll gauge: on, the core writes one file per job into the session's own poll_gauge folder (ZETHUS_POLL_GAUGE)"))
    have.append(("the staging line", "staging: the gateway is started with ZETHUS_KEEP_H3_STAGING=1 (the hybrid job keeps its two output latents for the anchor measurement); nothing else is set for it"))
    if no_post:
        have.append(("the post-steps' line", "post-steps: off (-NoPost)"))
        return have
    cancel = "" if no_cancel else " --cancel-receipt <c2 receipt>"
    reference = "" if no_repeat else " --native-reference <reference>"
    if not no_repeat:
        have.append(("the reference step", f"post-step reference: python native\\tools\\h3_native_reference.py --job gateway_c1=<c1 receipt> --job gateway_c3=<c3 receipt> --tag {tag}_native_reference --out <reference>"))
    for leg_id in ("c1", "c3") if not no_repeat else ("c1",):
        own = cancel if leg_id == "c1" else ""
        have.append((f"{leg_id}'s measurement step",
                     f"post-step {leg_id} anchor measurement: python native\\tools\\h3_latent_compare.py --video <{leg_id} retained dir>\\video_latent.safetensors "
                     f"--audio <{leg_id} retained dir>\\audio_latent.safetensors --anchor <dump> --merge-into <{leg_id} receipt> --out <{leg_id} merged>{own}"))
        have.append((f"{leg_id}'s gate step",
                     f"post-step {leg_id} gate: python tools\\ops\\probe_phase3_gate.py --baseline {CELL['baseline']} --receipt <{leg_id} merged> --anchor {CELL['anchor_receipt']}{own}{reference}"))
    return have


# the dry runs: the plan as the switches change it (name, the switches, the expectation's keywords)
DRY_RUNS = (
    ("by default", (), {}),
    ("with -NoCancel", ("-NoCancel",), {"no_cancel": True}),
    ("with -NoRepeat", ("-NoRepeat",), {"no_repeat": True}),
    ("with -NoCancel -NoRepeat", ("-NoCancel", "-NoRepeat"), {"no_cancel": True, "no_repeat": True}),
    ("with -NoPost", ("-NoPost",), {"no_post": True}),
    ("with -NoPollGauge", ("-NoPollGauge",), {"no_gauge": True}),
    ("with -InTreeRoutes", ("-InTreeRoutes",), {"in_tree": True}),
    ("with -CancelAt denoise:5", ("-CancelAt", "denoise:5"), {"cancel_at": "denoise:5"}),
    ("with -Tag z253_other -TimeoutSec 900", ("-Tag", "z253_other", "-TimeoutSec", "900"), {"tag": "z253_other", "timeout": 900}),
)


def script_binding(baseline: dict, legs_doc: dict, post_doc: dict) -> int:
    """The session script against this judge: it parses; its dry runs print the baseline's own command lines and the post-steps this judge holds the record to; the hashtables it writes into
    legs.json and post.json are the judge's record, key by key; and the lines its behaviour rests on are there, in order, calling the tools by options they still carry."""
    failures = 0
    script = HERE / SCRIPT

    def verdict(what: str, good: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good or not detail else f"  -- {detail}"))
        failures += 0 if good else 1

    errors = ps_parse_errors(script)
    verdict(f"{SCRIPT} parses (PowerShell's own parser)", errors == [] or errors is None, "; ".join(errors or [])[:300])
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if shell is None:
        verdict(f"{SCRIPT} -DryRun could be run (a PowerShell is installed)", False, "no powershell on PATH")
        return failures

    def dry(*switches: str) -> subprocess.CompletedProcess:
        return subprocess.run([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-DryRun", *switches], capture_output=True, text=True, timeout=180, cwd=str(ROOT))

    anchor = re.compile(r"--anchor \S*h3_fasth3_omni_short_latents\.pt")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(DRY_RUNS)) as pool:
        futures = [(name, pool.submit(dry, *switches), kw) for name, switches, kw in DRY_RUNS]
        runs = [(name, f.result(), kw) for name, f, kw in futures]
    judge_rx = re.compile(r"^judge: python .*h3_cell_check\.py --legs <log>\\legs\.json --post <log>\\post\.json --receipts-dir <root>\\outputs\\receipts$")
    for name, proc, kw in runs:
        out = [anchor.sub("--anchor <dump>", ln.rstrip()) for ln in proc.stdout.splitlines()]
        have = dry_expectations(baseline, **kw)
        wanted = [line for _what, line in have]
        at = [out.index(line) if line in out else -1 for _what, line in have]
        in_order = all(a >= 0 for a in at) and at == sorted(at)
        body = out[:-1]
        exact = proc.returncode == 0 and len(out) >= 1 and body == wanted and judge_rx.match(out[-1]) is not None
        missing = [what for what, line in have if line not in out]
        extra = [ln[:100] for ln in body if ln not in wanted]
        if name == "by default":
            verdict(f"{SCRIPT} -DryRun exits 0 and starts nothing", proc.returncode == 0 and any("dry run: nothing is started" in ln for ln in proc.stdout.splitlines()),
                    f"exit {proc.returncode}: {(proc.stderr or proc.stdout)[-300:]!r}")
            for what, line in have:
                verdict(f"the dry run's {what} is the baseline's own, built independently here", line in out, f"wanted {line[:160]}...")
            verdict("the dry run prints the legs in the plan's order (c1, c2, c3) and the post-steps after them", in_order, f"positions {at}")
            judge_line = next((ln for ln in out if ln.startswith("judge: ")), "")
            verdict("the dry run names this judge with the record and the post-steps' record",
                    bool(re.search(r"h3_cell_check\.py --legs <log>\\legs\.json --post <log>\\post\.json --receipts-dir <root>\\outputs\\receipts$", judge_line)), judge_line)
        verdict(f"the dry run {name} prints exactly the plan that follows from it: the geometry line, the banner, each of the plan's lines once and in order, the judge's line, and nothing else", exact,
                f"exit {proc.returncode}; missing {missing}; printed what it should not: {extra}; in order {in_order}; {len(out)} line(s), {len(wanted) + 2} wanted")
    text = script.read_text(encoding="utf-8")
    plan_rows = re.findall(r"@\{ id = '(\w+)'; kind = '(\w+)'; cancel_at = ", text)
    verdict("the script's plan is this judge's: c1 a completion, c2 the cancel, c3 a completion, in that order", plan_rows == list(PLAN.items()), f"the script plans {plan_rows}, the judge {list(PLAN.items())}")
    ref_jobs = tuple(re.findall(r'"(gateway_c\d)=\$c\dReceipt"', text))
    verdict("the script names the reference's two drive paths as the judge does", ref_jobs == REFERENCE_JOBS, f"the script names {ref_jobs}, the judge {REFERENCE_JOBS}")
    # the scanner that reads the script's hashtables, on a table written to hold every case it has to know: a nested table and a parenthesised expression (their separators are theirs), strings
    # holding separators, a doubled quote and an escaped one, a statement ended by a line break instead of a semicolon
    sample = ("t = @{ a = 1; b = @{ c = 2; d = 3 }; e = (f -x 1; 4)\n"
              "    g = 'q;r'; h = \"s;`\"t\"; i = 'it''s; fine'\n"
              "    j = $u.v }\n")
    want = {"a": "1", "b": "@{ c = 2; d = 3 }", "e": "(f -x 1; 4)", "g": "'q;r'", "h": "\"s;`\"t\"", "i": "'it''s; fine'", "j": "$u.v"}
    got = _attempt(ps_table, sample, r"t = @\{")
    verdict("the hashtable scanner reads a table as its statements say (a nested table and a parenthesised expression are one value; a string's separators and quotes are text)", got == want,
            f"{got}")
    verdict("the hashtable scanner finds no table where there is none, and none where it never closes",
            _attempt(ps_table, "nothing here", r"t = @\{") is None and _attempt(ps_table, "t = @{ a = 1", r"t = @\{") is None)
    unread = _attempt(ps_table, "t = @{ a = 1; oops }", r"t = @\{")
    verdict("the hashtable scanner reports a statement that is not 'key = expression' instead of dropping it", isinstance(unread, dict) and unread.get("a") == "1" and "<unreadable: oops>" in unread,
            f"{unread}")
    for what, rx, expect in RECORD_TABLES:
        table = ps_table(text, rx)
        if table is None:
            verdict(f"the script writes {what}", False, "no such table in the script")
            continue
        wrong = {k: (table.get(k), v) for k, v in expect.items() if v is not _SAME and table.get(k) != v}
        missing = sorted(set(expect) - set(table))
        extra = sorted(set(table) - set(expect))
        verdict(f"the script writes {what} key by key as the judge's record has it", not wrong and not missing and not extra, f"wrong {wrong}; missing {missing}; not in the judge's table {extra}")
    shapes = {"legs.json": legs_doc, "legs.json's routes": legs_doc.get("routes"), "a leg's row": (legs_doc.get("legs") or [None])[0], "post.json": post_doc,
              "post.json's reference": post_doc.get("reference"), "a post-step row": (post_doc.get("legs") or [None])[0]}
    for what, rx, expect in RECORD_TABLES:
        if what in shapes:
            sample = shapes[what]
            verdict(f"the synthetic session's {what} is made of the keys the script's table lists", isinstance(sample, dict) and set(sample) == set(expect),
                    f"synthetic has {sorted(set(sample or {}) - set(expect))} the table lacks, the table has {sorted(set(expect) - set(sample or {}))} the synthetic lacks")
    for what, line, count in SCRIPT_LINES:
        got = text.count(line)
        verdict(f"the script: {what}", got == count, f"{got} time(s), wanted {count}: {line[:130]!r}")
    for what, parts in SCRIPT_ORDER:
        at = [text.find(p) for p in parts]
        verdict(f"the script runs in this order: {what}", all(a >= 0 for a in at) and at == sorted(set(at)), f"first positions {at} for {[p[:40] for p in parts]}")
    for tool, words in TOOL_OPTIONS:
        source = (ROOT / tool).read_text(encoding="utf-8")
        lost = [w for w in words if f'"{w}"' not in source]
        unused = [w for w in words if w not in text]
        verdict(f"{tool} still carries the options and words the script hands it", not lost, f"gone from the tool: {lost}")
        verdict(f"the script still hands {tool} every one of them", not unused, f"no longer in the script: {unused}")
    # the two patterns the script reads its logs with, on the very lines the tools print (the runner's `  receipt: <path>`, the route check's `route decision: <json>`)
    receipt_rx = re.search(r"Select-String -Path \$runLog -Pattern '([^']+)'", text)
    decision_rx = re.search(r'Select-String -Path "\$log\\route_check\.log" -Pattern \'([^\']+)\'', text)
    sample_path = "outputs\\receipts\\20261101-120000_z253_fasth3_c1.json"
    stamped = f"1793534400000 {'  receipt: ' + sample_path}"
    got = re.match(receipt_rx.group(1), stamped) if receipt_rx else None
    verdict("the script's receipt pattern reads the path out of a runner line as the script's own writer stamps it", got is not None and got.group(1).strip() == sample_path, str(receipt_rx and receipt_rx.group(1)))
    decision_line = "route decision: " + json.dumps({"mode": "hybrid", "manifest_path": "x", "hybrid_components": ["text_encoder"]})
    got = re.match(decision_rx.group(1), decision_line) if decision_rx else None
    verdict("the script's decision pattern reads the decision's JSON out of the route check's line", got is not None and json.loads(got.group(1)).get("mode") == "hybrid", str(decision_rx and decision_rx.group(1)))
    runner_text = (ROOT / "tools" / "ops" / "run_generation_test.py").read_text(encoding="utf-8")
    check_text = (HERE / "route_check.py").read_text(encoding="utf-8")
    verdict("the runner still prints the receipt line the script reads", 'print(f"  receipt: {path}")' in runner_text, "receipt: {path}")
    verdict("the route check still prints the decision line the script reads", 'print("route decision:", json.dumps(decision.as_dict()))' in check_text, "route decision:")
    return failures


# ---------------------------------------------------------------------------------------------------- the command
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", type=Path, help="legs.json written by h3_cell_session.ps1: the session's record and, for every job, its id, kind, receipt and run log")
    ap.add_argument("--post", type=Path, help="post.json written beside it: the post-steps' record (the reference, the anchor measurements, the gate runs)")
    ap.add_argument("--root", type=Path, action="append", default=[], help="a directory the receipts' relative latent paths resolve under")
    ap.add_argument("--receipts-dir", type=Path, help="where the check's own receipt goes (default: outputs/receipts of the tree this file is in)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_z253_h3_cell_check_<verdict>.json")
    ap.add_argument("--self-test", action="store_true", help="a synthetic session on disk: the clean one passes, each fault is caught")
    ap.add_argument("--part", choices=("all", "judge", "script", "binding"), default="all",
                    help="with --self-test: only the judge's synthetic faults ('judge'), the session script held to the judge ('binding'), or both ('script' runs the judge part first)")
    ap.add_argument("--family", default=DEFAULT_FAMILY, choices=sorted(FAMILIES), help="the family whose cell is judged (default: the int8 family, the Z-253 cell)")
    args = ap.parse_args()
    select_family(args.family)
    if args.self_test:
        return self_test(args.part)
    if not args.legs:
        ap.error("--legs is needed (or --self-test)")
    post = args.post or (args.legs.resolve().parent / "post.json")
    try:
        bundle = load_bundle(args.legs, post if post.is_file() else None, list(args.root))
    except BundleError as exc:
        print(f"[FAIL] {exc}")
        return 1
    checks, report = judge(bundle)
    doc = bundle["doc"]
    report["gauge_readings"] = lc.gauge_readings(doc["legs"], bundle["session_dir"] / lc.GAUGE_DIR, {}, doc.get("poll_gauge_on"))
    report["runtime_views"] = lc.runtime_views(doc.get("health_views"))
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print()
    for line in table_lines(report):
        print(line)
    print()
    for line in reading_lines(report["readings"]):
        print(line)
    for line in core_reading_lines(report["core_readings"]):
        print(line)
    for line in lc.gauge_lines(report["gauge_readings"]):
        print(line)
    for line in lc.ledger_lines(report["ledger_readings"]):
        print(line)
    for line in lc.runtime_view_lines(report["runtime_views"]):
        print(line)
    ok = all(ok for _n, ok, _d in checks)
    report.update({"schema": "zethus.h3-cell-check/1", "created": datetime.now().isoformat(timespec="seconds"), "session": {k: doc.get(k) for k in ("cell", "ticket", "tag", "head", "core_pid", "routes", "geometry")},
                   "baseline": CELL["baseline"], "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks], "verdict": "PASS" if ok else "FAIL"})
    if not args.no_receipt:
        out = args.receipts_dir or ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_{CELL['ticket'].lower().replace('-', '')}_h3_cell_check_{report['verdict'].lower()}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {report['verdict']}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
