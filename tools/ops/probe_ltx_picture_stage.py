"""Commit 1B (LTX): a requested, admitted first/last picture goes to the core through its own picture stage.

``ltx.first_frame`` and ``ltx.last_frame`` alone only say the core consumes a latent something else encoded. Nothing on this side
encodes a picture any more, so an admitted picture needs the connected core's ``ltx.picture_encode`` (IPC 1.7): the gateway does the
image work (upright, RGB, resized, normalised - Pillow and numpy) and the core's video VAE encoder makes the latents.

  A  the route, on the Linux row that declares both pictures, adapters and the camera move:
       a core that claims the picture stage takes first, last and both; a core that carries only the latent stages does not, and its
       reason names the stage it lacks; a claim below the minimum is not taken unless the owner asks for the stage by name; the
       latent stages' own word cannot take a picture any more; the owner's off words keep the pictures off the core; a text-only job
       is granted as before; a LoRA beside a picture stays what the route always said (each is qualified alone); and what else the
       route says about a job with a picture, carried over from the retired stage's probes (partial strength, cfg, mask, guide frames,
       a camera move, stored pictures, the flags the page is given, and this host's own Windows row)
  B  the dispatch, through the real seam over a mock core: first, last and both travel as prepared pixels with no staged latent;
       text-only with an adapter runs too (that combination is qualified); a picture beside an adapter ends by the route's reason;
       a core without the picture stage ends the job by name with nothing staged and nothing handed to any core
  C  nothing here encodes a picture: the worker's latent-child stage is never entered, and the seam no longer calls it
  D  the LTX 2.5 text path the core already ran is untouched: the prompt rides as token ids, and the 2.3/Sulphur sentinel stays

CPU only: a mock core on a private pipe base, a fixture tokenizer and a fixture adapter, no checkpoint, no card, no lease.
Writes its receipt under outputs/receipts unless given --no-receipt (the CI stage's mode).

    python tools/ops/probe_ltx_picture_stage.py [--no-receipt]
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

NO_RECEIPT = "--no-receipt" in sys.argv[1:]
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-ltx-picture-{os.getpid()}-{os.urandom(3).hex()}"
ROUTE_VARS = ("ZETHUS_FORCE_ROUTE", "ZETHUS_NATIVE_ROUTES", "ZETHUS_PICTURE_CORE", "ZETHUS_FIRST_FRAME_CORE", "ZETHUS_LAST_FRAME_CORE",
              "ZETHUS_GEMMA_CORE")
for _var in ROUTE_VARS:
    os.environ.pop(_var, None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import mock_core, protocol as P, routing      # noqa: E402

# the mock core must never be started beside a live one on the production pipe name: the private base above is read when the ipc
# package is imported, so it only holds if nothing imported that package first
assert P.PIPE_BASE.startswith("zethus-ltx-picture-"), f"this probe's mock core would share the pipe name {P.PIPE_BASE!r}"

FAMILY = "ltx25_distilled"
MODEL_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
CELL = "linux+sm120+single"                                             # a real row of the shipped table: first_frame, last_frame, adapters
LINUX = {"vendor": "NVIDIA", "backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "gpu": "NVIDIA GeForce RTX 5070 Ti",
         "arch": "sm_120", "total_vram_mb": 16303.0}
STAGE = routing.PICTURE_ENCODE_CAPABILITY
FIRST, LAST = routing.FIRST_FRAME_CAPABILITY, routing.LAST_FRAME_CAPABILITY
FAMILY_CAPS = {f"model.{FAMILY}": "e2e_verified"}
PIXEL_CORE = {**FAMILY_CAPS, STAGE: "e2e_verified", "text.gemma4": "e2e_verified", FIRST: "e2e_verified", LAST: "e2e_verified"}
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


class _Env:
    """Environment variables set for a block and put back as they were."""

    def __init__(self, **values):
        self.values = {k: v for k, v in values.items() if v is not None}

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in self.values}
        os.environ.update(self.values)
        return self

    def __exit__(self, *exc) -> None:
        for key, was in self.saved.items():
            if was is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = was


class _Cell:
    """Pin the capability cell the route table is read at, whatever this host is (one row under test is a Linux one, the other the Windows AMD one)."""

    def __init__(self, cell: str = CELL):
        self.cell = cell

    def __enter__(self):
        self.real = routing.capability_cell
        routing.capability_cell = lambda hardware=None: self.cell
        return self

    def __exit__(self, *exc) -> None:
        routing.capability_cell = self.real


class Tripwires:
    """The worker's latent-child stage is deleted (handoff 2026-12-20): its doors are named here, and none may be back on the tree. While the
    tree still had one each was wrapped to raise and count (C2 keeps reading ``hits``)."""

    GONE = (("bridge", "first_frame_prestage"), ("bridge", "last_frame_prestage"), ("bridge", "_encode_picture_via_child"),
            ("bridge", "_encode_picture_only"))
    CHILD_MODULE = "app.engine.encode_child"        # the child's two sides (run_child, child_main) went with the module

    def __enter__(self):
        import app.engine.engine_bridge as bridge
        self.modules = {"bridge": bridge}
        self.hits: list[str] = []
        self.back = [f"{owner}.{name}" for owner, name in self.GONE if hasattr(self.modules[owner], name)]
        if importlib.util.find_spec(self.CHILD_MODULE) is not None:
            self.back.append(self.CHILD_MODULE)
        return self

    def __exit__(self, *exc) -> None:
        pass

def png(width: int = 48, height: int = 32, seed: int = 7) -> bytes:
    from PIL import Image
    image = Image.frombytes("RGB", (width, height), bytes((seed + i * 7) % 256 for i in range(width * height * 3)))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def decide(inputs: dict, caps: dict) -> routing.RouteDecision:
    return routing.route_for(MODEL_ID, FAMILY, hardware=LINUX, core_capabilities=caps, inputs=routing.job_inputs(inputs))


def make_fixture() -> Path:
    """What the LTX 2.5 text path and an adapter resolve by name: a tokenizer beside the encoder's file, and one adapter in the LoRA store."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    fixture = Path(tempfile.mkdtemp(prefix="ltx_picture_stage_", dir=str(ROOT / "Temp")))
    encoder = fixture / "gemma4-12b-ltx-v1"
    encoder.mkdir()
    (encoder / "gemma4-12b-ltx-v1_int8_convrot.safetensors").write_bytes(b"fixture: the core encodes the prompt; nothing reads this file")
    tokenizer = Tokenizer(models.WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "a": 4, "lighthouse": 5, "in": 6, "fog": 7},
                                           unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(encoder / "tokenizer.json"))
    (fixture / "loras").mkdir()
    (fixture / "loras" / "probe_adapter.safetensors").write_bytes(b"fixture: the mock core reads no adapter")
    return fixture


def section_route() -> None:
    both = {"image_b64": b64(png()), "image_end_b64": b64(png(seed=9))}
    first_only, last_only = {"image_b64": both["image_b64"]}, {"image_end_b64": both["image_end_b64"]}
    taken = {**FAMILY_CAPS, STAGE: "e2e_verified"}
    for label, pictures, wants in (("a first picture", first_only, ("first_frame",)), ("a last picture", last_only, ("last_frame",)),
                                   ("both pictures", both, ("first_frame", "last_frame"))):
        d = decide(pictures, taken)
        # the decision's two flags say what the ROUTE takes on this core (both, when the picture stage is taken), not what this job carries
        check(f"A1 the connected core claims the picture stage: {label} is taken by the route",
              d.mode == "hybrid" and d.first_frame is True and d.last_frame is True, d.reason[:150])
    latent_only = {**FAMILY_CAPS, FIRST: "e2e_verified", LAST: "e2e_verified"}
    for label, caps in (("only the latent stages (ltx.first_frame and ltx.last_frame at the minimum)", latent_only),
                        ("no picture stage at all", FAMILY_CAPS)):
        for pictures, name, refused, latent_stage in ((first_only, "a first picture", "image_start", FIRST), (last_only, "a last picture", "image_end", LAST),
                                                      (both, "both pictures", "image_start", FIRST)):
            d = decide(pictures, caps)
            check(f"A2 a core that advertises {label} is not handed {name}: the route does not take it and names the stage it lacks",
                  d.mode == "legacy" and d.reason == f"{FAMILY}: the request carries {routing.INPUT_LABELS[refused]}, which the native route does not define "
                  f"(the core would refuse it: conditioning inputs (images, guides, mask) are not defined by this route; the connected core does not "
                  f"advertise {STAGE}, the only stage that takes a picture ({latent_stage} alone consumes a latent nothing here encodes))", d.reason[:300])
    with _Env(ZETHUS_FIRST_FRAME_CORE="1", ZETHUS_LAST_FRAME_CORE="1"):
        d = decide(both, latent_only)
        check("A3 the latent stages' own word (ZETHUS_FIRST_FRAME_CORE=1 / LAST) cannot take a picture any more: nothing here encodes one",
              d.mode == "legacy" and STAGE in d.reason, d.reason[:200])
    short = {**FAMILY_CAPS, STAGE: "build_verified"}
    d = decide(both, short)
    check("A4 a picture stage one rung short of the minimum is not taken, and the reason names the word that takes it anyway",
          d.mode == "legacy" and "below the required" in d.reason and "ZETHUS_PICTURE_CORE=1" in d.reason, d.reason[:200])
    with _Env(ZETHUS_PICTURE_CORE="1"):
        check("A4 ...and the owner's word takes it", decide(both, short).mode == "hybrid")
    with _Env(ZETHUS_FIRST_FRAME_CORE="0"):
        d = decide(both, taken)
        check("A5 the owner's off word for a picture keeps it off the core, and no reason speaks of a worker any more",
              d.mode == "legacy" and "ZETHUS_FIRST_FRAME_CORE=0" in d.reason and "worker" not in d.reason, d.reason[:200])
    with _Env(ZETHUS_PICTURE_CORE="0"):
        d = decide(both, taken)
        check("A5 ...as the picture stage's own off word does", d.mode == "legacy" and "ZETHUS_PICTURE_CORE=0" in d.reason and "worker" not in d.reason,
              d.reason[:200])
    d = decide({}, taken)
    d_none = routing.route_for(MODEL_ID, FAMILY, hardware=LINUX, core_capabilities=taken)
    check("A6 a text-only job is granted as before (the picture rule changes nothing for it), with or without its inputs spelled out",
          d.mode == "hybrid" and d_none.mode == "hybrid", f"{d.reason[:110]} / {d_none.reason[:110]}")
    d = decide({**both, "loras": [{"id": "probe_adapter.safetensors", "weight": 1.0}]}, taken)
    check("A7 a LoRA beside a picture is what the route always said it is: not defined (each is qualified alone) - not expanded here",
          d.mode == "legacy" and "a LoRA together with a first or last picture is not defined by this route" in d.reason, d.reason[:200])
    d = decide({"loras": [{"id": "probe_adapter.safetensors", "weight": 1.0}]}, taken)
    check("A7 ...while text-only with a LoRA is a qualified combination on this row", d.mode == "hybrid", d.reason[:150])

    # carried over from the probes of the retired staged-latent stage (probe_first_frame, probe_last_frame): what else the route says
    # about a job that carries a picture, on the row that declares both pictures, adapters and the camera move
    def beside(extra: dict, caps: dict = taken) -> routing.RouteDecision:
        return decide({**first_only, **extra}, caps)

    check("A8 a partial denoising strength with a picture is the strength the picture is held at: the job is taken (0.6, 1.0, 0 and unset)",
          all(beside({"denoising_strength": v}).mode == "hybrid" for v in (0.6, 1.0, 0.0, None)))
    cfg = beside({"cfg": 3.5})
    check("A8 a cfg beside a picture is named for the cfg (the core checks it first), and carries no word about the picture stage",
          cfg.mode == "legacy" and "a cfg of 3.5" in cfg.reason and STAGE not in cfg.reason, cfg.reason[:170])
    for label, extra, word in (("a mask", {"mask_png": b64(png(seed=3))}, "mask"), ("guide frames", {"guide_frames": [b64(png(seed=4))]}, "guide frames")):
        got = beside(extra)
        check(f"A9 {label} beside a picture is not defined by the route, naming it", got.mode == "legacy" and word in got.reason, got.reason[:170])
    moved = beside({"camera_motion": "pan_left"})
    check("A9 a camera move beside a picture is taken as words in the prompt (this row declares it), and the decision says the route holds both",
          moved.mode == "hybrid" and moved.first_frame is True and moved.camera_motion is True, moved.reason[:150])
    check("A10 the stored pictures are pictures too: image_path and image_end_path",
          decide({"image_path": "/outputs/a.png"}, taken).mode == "hybrid" and decide({"image_path": "/outputs/a.png"}, FAMILY_CAPS).mode == "legacy"
          and decide({"image_end_path": "/outputs/b.png"}, taken).mode == "hybrid" and decide({"image_end_path": "/outputs/b.png"}, FAMILY_CAPS).mode == "legacy")
    check("A11 the catalogue's call carries no inputs and is granted as before, and publishes the two flags only when the stage is taken",
          decide(None, taken).as_dict().get("first_frame") is True and decide(None, taken).as_dict().get("last_frame") is True
          and "first_frame" not in decide(None, FAMILY_CAPS).as_dict() and "last_frame" not in decide(None, FAMILY_CAPS).as_dict())


def section_route_windows_row() -> None:
    """The Windows AMD row (M4's own cell) declares no picture: whatever a core advertises, it is not sent one, and the reason is the row's own."""
    amd = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX", "gpu": "AMD Radeon RX 7900 XTX", "arch": "gfx1100"}
    with _Cell("windows+gfx1100"):
        d = routing.route_for(MODEL_ID, FAMILY, hardware=amd, core_capabilities=PIXEL_CORE, inputs=routing.job_inputs({"image_b64": b64(png())}))
    check("A12 the Windows AMD row declares no picture: even a core that claims the picture stage is not sent one, the reason is the row's own, "
          "and no flag is published",
          d.mode == "legacy" and "the request carries a first frame" in d.reason and STAGE not in d.reason
          and "first_frame" not in d.as_dict() and "last_frame" not in d.as_dict(), d.reason[:220])


def section_dispatch(fixture: Path) -> None:
    import app.engine.engine_bridge as bridge
    from app import config
    from app.engine import picture_pixels as pixels
    from app.engine.ipc import staging

    first_png, last_png = png(), png(seed=9)
    base = {"model_id": MODEL_ID, "prompt": "a lighthouse in fog", "resolution": "640x384", "steps": 2}
    jobs = {"a first picture": {**base, "image_b64": b64(first_png)},
            "a last picture": {**base, "image_end_b64": b64(last_png)},
            "both pictures": {**base, "image_b64": b64(first_png), "image_end_b64": b64(last_png)}}
    adapter = [{"id": "probe_adapter.safetensors", "weight": 1.0}]

    def run(caps: dict, job: dict, **env) -> dict:
        """One job through the real seam over a mock core that advertises ``caps``: what came back, the route, the specs, the end."""
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=caps, steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        job_id = f"lp_{len(results)}"
        try:
            with _Env(**env):
                events: list = []
                out = {"result": None, "exc": None, "job_id": job_id}
                try:
                    out["result"] = bridge.dispatch_generate({**job, "job_id": job_id}, emit=events.append, hardware=LINUX)
                except Exception as exc:                              # noqa: BLE001 - the end is the point
                    out["exc"] = exc
                out["route"] = next((e for e in events if e.get("event") == "route_selected"), {}).get("route", {})
                out["specs"] = [dict(s) for s in mock.received_specs]
                out["names"] = [e.get("event") for e in events]
                return out
        finally:
            mock.stop()

    def pixels_of(spec: dict, key: str, file: str) -> bool:
        return bool((spec.get(key) or {}).get("path")) and os.path.basename(spec[key]["path"]) == file

    real_store = config.CKPTS_DIR
    config.CKPTS_DIR = fixture
    try:
        for label, job in jobs.items():
            got = run(PIXEL_CORE, job)
            spec = got["specs"][0] if got["specs"] else {}
            res = got["result"] or {}
            wants = [k for k, present in (("first", "image_b64" in job), ("last", "image_end_b64" in job)) if present]
            check(f"B1 {label}: admitted by the route, handed to the core once, and the job comes back finished",
                  got["exc"] is None and got["route"].get("mode") == "hybrid" and len(got["specs"]) == 1
                  and "job_released" in got["names"] and isinstance(res, dict),
                  f"{type(got['exc']).__name__ if got['exc'] else 'ok'} {got['route'].get('reason', '')[:110]}")
            check(f"B1 {label}: the pictures travel as the core's prepared pixels - "
                  + ("first_frame_pixels" if "first" in wants else "no first_frame_pixels") + ", "
                  + ("end_frame_pixels" if "last" in wants else "no end_frame_pixels") + " - and never as a staged latent",
                  ("first" not in wants or pixels_of(spec, "first_frame_pixels", pixels.FIRST_FRAME_PIXELS_FILE))
                  and ("last" not in wants or pixels_of(spec, "end_frame_pixels", pixels.END_FRAME_PIXELS_FILE))
                  and ("first" in wants or "first_frame_pixels" not in spec) and ("last" in wants or "end_frame_pixels" not in spec)
                  and "first_frame_latent" not in spec and "end_frame_latent" not in spec, str(sorted(spec)))
            check(f"B1 {label}: the receipt names the core's picture stage as what made the picture, and the prompt rode as token ids",
                  ("first" not in wants or (res.get("first_frame_stage") or {}).get("source") == "core_pixels")
                  and ("last" not in wants or (res.get("last_frame_stage") or {}).get("source") == "core_pixels")
                  and (res.get("staging") or {}).get("text_stage") == "core_gemma4"
                  and isinstance(spec.get("text_token_ids"), dict) and "inline_bytes" in spec["text_token_ids"]
                  and "text_hidden_states" not in spec,
                  json.dumps({"first": (res.get("first_frame_stage") or {}).get("source"), "last": (res.get("last_frame_stage") or {}).get("source"),
                              "text_stage": (res.get("staging") or {}).get("text_stage")})[:200])
            check(f"B1 {label}: the job's staging is gone when the job ends",
                  res.get("staging_cleaned") is True and not staging.stage_dir(ROOT, got["job_id"]).exists(), str(res.get("staging_cleaned")))

        got = run(PIXEL_CORE, {**base, "loras": adapter})
        spec = got["specs"][0] if got["specs"] else {}
        check("B2 text-only with an adapter (a qualified combination): runs on the core and the adapter rides the spec",
              got["exc"] is None and len(got["specs"]) == 1 and spec.get("loras"), f"{type(got['exc']).__name__ if got['exc'] else 'ok'} {str(spec.get('loras'))[:120]}")
        got = run(PIXEL_CORE, {**jobs["both pictures"], "loras": adapter})
        check("B2 pictures with an adapter (not a qualified combination): the job ends at the dispatch by the route's reason, "
              "and nothing is staged or handed to a core",
              isinstance(got["exc"], P.NativeCoreUnavailable) and "a LoRA together with a first or last picture" in str(got["exc"])
              and not got["specs"] and got["route"].get("mode") == "legacy", f"{type(got['exc']).__name__}: {str(got['exc'])[:170]}")

        latent_core = {**FAMILY_CAPS, "text.gemma4": "e2e_verified", FIRST: "e2e_verified", LAST: "e2e_verified"}
        for label, caps in (("advertises only the latent stages", latent_core), ("advertises no picture stage at all", {**FAMILY_CAPS, "text.gemma4": "e2e_verified"})):
            got = run(caps, jobs["both pictures"])
            check(f"B3 a core that {label}: the picture job ends by the route's reason, naming the picture stage, with nothing staged "
                  "and nothing handed to any core",
                  isinstance(got["exc"], P.NativeCoreUnavailable) and STAGE in str(got["exc"]) and not got["specs"]
                  and got["route"].get("mode") == "legacy", f"{type(got['exc']).__name__}: {str(got['exc'])[:200]}")
        short = {**PIXEL_CORE, STAGE: "build_verified"}
        got = run(short, jobs["both pictures"])
        check("B4 a picture stage one rung short of the minimum is not taken by default: the job ends by name",
              isinstance(got["exc"], P.NativeCoreUnavailable) and "below the required" in str(got["exc"]) and not got["specs"],
              f"{type(got['exc']).__name__}: {str(got['exc'])[:170]}")
        got = run(short, jobs["both pictures"], ZETHUS_PICTURE_CORE="1")
        spec = got["specs"][0] if got["specs"] else {}
        check("B4 ...and the owner's word takes the stage anyway: the pictures travel as pixels",
              got["exc"] is None and len(got["specs"]) == 1 and pixels_of(spec, "first_frame_pixels", pixels.FIRST_FRAME_PIXELS_FILE)
              and pixels_of(spec, "end_frame_pixels", pixels.END_FRAME_PIXELS_FILE), f"{type(got['exc']).__name__ if got['exc'] else 'ok'} {str(sorted(spec))[:120]}")
    finally:
        config.CKPTS_DIR = real_store


def section_sources() -> None:
    bridge_src = (BACKEND / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    start = bridge_src.index("def _dispatch_generate(")
    end = bridge_src.find("\ndef ", start + 1)                      # the seam is the file's last function: to the end when nothing follows
    seam = bridge_src[start:end if end >= 0 else len(bridge_src)]
    check("C1 the seam no longer calls the worker's latent-child stage (no first_frame_prestage / last_frame_prestage call)",
          "first_frame_prestage(job, emit=emit)" not in seam and "last_frame_prestage(job, emit=emit)" not in seam
          and "first_frame_wanted(job, family, core_capabilities)" not in seam and "last_frame_wanted(job, family, core_capabilities)" not in seam)
    check("C1 ...and still stages the pictures as the core's pixels",
          "first_frame_pixels_prestage(job, emit=emit)" in seam and "last_frame_pixels_prestage(job, emit=emit)" in seam)
    check("D1 the LTX 2.5 text path is the core's (the prompt as token ids) and the 2.3/Sulphur sentinel is kept",
          'staged = core_text_prestage(job, emit=emit)' in seam and '"text_hidden_states_path": "native"' in seam
          and 'family in ("ltx25_distilled", "ltx25_uncensored")' in seam)
    check("D1 ...and the seam asks the route for the pictures before it stages any, never a loader table",
          "if core_pictures_wanted(job, family, core_capabilities):" in seam and "and family not in _LOADERS:" not in seam)


def main() -> int:
    started = time.time()
    print(f"== commit 1B (LTX): an admitted picture needs the core's own picture stage ({STAGE}) ==")
    (ROOT / "Temp").mkdir(exist_ok=True)
    fixture = make_fixture()
    wires = None
    try:
        section_route_windows_row()
        with _Cell():
            print("\n-- A. the route")
            section_route()
            print("\n-- B. the dispatch")
            with Tripwires() as wires:
                section_dispatch(fixture)
        check("C2 the worker's picture encoder was never entered anywhere in this probe, and the stage that could enter it is gone from the tree",
              not wires.hits and not wires.back, json.dumps({"hits": wires.hits, "back": wires.back}))
        print("\n-- C/D. source")
        section_sources()
    finally:
        shutil.rmtree(fixture, ignore_errors=True)
    failed = [r for r in results if not r["pass"]]
    if NO_RECEIPT:
        print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> no receipt (--no-receipt)")
        return 1 if failed else 0
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_ltx_picture_stage.json"
    receipt.write_text(json.dumps({"task": "commit 1B (LTX): an admitted first/last picture needs ltx.picture_encode",
                                   "verdict": "PASS" if not failed else "FAIL", "checks": len(results), "failed": len(failed),
                                   "tripwires": wires.hits if wires else [], "back": wires.back if wires else [],
                                   "duration_s": round(time.time() - started, 2),
                                   "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
