"""Z-102 probe: production native dispatch, without ZETHUS_FORCE_ROUTE.

The Coordinator's three cases plus the discipline the plan requires:

  a. native route when a qualified core is connected (no env override)
  b. nothing connected: the job ends at the dispatch, by the route's own reason
  c. ZETHUS_FORCE_ROUTE override still wins (priority 1)
  d. a connected core BELOW the manifest's qualification floor does not get
     promoted (the flat "family: native" form would have promoted it)
  e. rollback: the manifest line removed ends the job by the route's own reason

CPU only, in-process mock core, no GPU, no lease.

Run:  python tools/ops/probe_native_dispatch.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-dispatch-{os.getpid()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import mock_core, protocol as P, routing      # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
FAMILY = "ltx25_distilled"
MODEL_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
HARDWARE = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def fixture_manifest(qualification: str) -> Path:
    path = ROOT / "Temp" / "dispatch_routes.json"
    path.parent.mkdir(parents=True, exist_ok=True)      # a fresh worktree has no Temp/ (it is gitignored)
    path.write_text(json.dumps({
        "version": 1, "minimum_qualification": "e2e_verified",
        "routes": [{"family": FAMILY, "capability_cell": "windows+gfx1100",
                    "qualification": qualification,
                    "reason": "dispatch probe fixture"}],
        "diagnostic_routes": [],
    }), encoding="utf-8")
    return path


def gateway_probe_settled(gateway) -> None:
    """Make the gateway's cached core probe answer for what is up NOW (Z-414).

    ``main._core_probe_now`` is Z-297's cached read: it answers from the last reading (a reading
    stays good for 5 s) and refreshes in a background thread. This probe walks nothing-answering
    and then a-core-answering inside a few seconds, so the second ``_native_core_live`` call read
    the first stage's "no core" reading, a correct answer for the state it had been taken in.
    Ageing the reading and waiting for the refresh makes the overlay checks judge the state they
    name, not the clock."""
    gateway._core_probe["checked_at"] = 0.0
    gateway._core_probe_now()                 # starts the refresh when the reading is stale
    deadline = time.monotonic() + 5.0
    while gateway._core_probe["refreshing"] and time.monotonic() < deadline:
        time.sleep(0.02)


def ended_at_dispatch(engine_bridge, job: dict, emit) -> str:
    """One dispatch whose decision the core cannot take: the reason the job ended with.

    The core is the only executor, so a ``legacy`` decision ends the job inside the dispatch
    (``NativeCoreUnavailable`` carrying the route's own reason). An empty string means it returned
    instead, which no path does any more."""
    try:
        engine_bridge.dispatch_generate(job, emit=emit, hardware=HARDWARE)
    except P.NativeCoreUnavailable as exc:
        return str(exc)
    return ""


def wan22_staging_probe() -> None:
    import base64
    import io
    import subprocess
    import threading

    import numpy as np
    from PIL import Image, ImageOps
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    from app.engine import engine_bridge
    from app.engine.ipc import staging, ZethusCoreClient

    fixture = ROOT / "Temp" / "wan22_dispatch_fixture" / "umt5-xxl"
    fixture.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2,
        "a": 3, "red": 4, "kite": 5, "&": 6}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tokenizer.save(str(fixture / "tokenizer.json"))
    old_roots = engine_bridge.checkpoint_search_roots
    old_force = os.environ.get("ZETHUS_FORCE_ROUTE")
    engine_bridge.checkpoint_search_roots = lambda: [str(fixture.parent)]
    pixels = np.arange(9 * 5 * 4, dtype=np.uint8).reshape(5, 9, 4)
    picture = Image.fromarray(pixels)
    buf = io.BytesIO()
    picture.save(buf, format="PNG")
    job = {"job_id": "wan22_dispatch_probe", "model_id": "wan2.2_image2video_14B_high_quanto_mbf16_int8",
           "prompt": "  a\nred   kite &amp;amp;  ", "negative_prompt": "", "resolution": "19x34",
           "steps": 16, "frames": 5, "image_b64": base64.b64encode(buf.getvalue()).decode("ascii")}
    try:
        served = {**job, "resolution": "16x32"}
        staged = engine_bridge._native_wan22_prestage(served)
        positive = staging.read_safetensors(staged["text_hidden_states_path"])
        negative = staging.read_safetensors(staged["negative_text_hidden_states_path"])
        actual = staging.read_safetensors(staged["image_start_path"])["pixel_values"]
        expected = np.asarray(picture.convert("RGB").resize((16, 32)), dtype=np.float32) / np.float32(127.5) - np.float32(1.0)
        child = subprocess.run([sys.executable, "-c",
            "import json,sys; sys.path.insert(0,sys.argv[1]); from app.engine import engine_bridge; "
            "assert 'torch' not in sys.modules; engine_bridge.checkpoint_search_roots=lambda:[sys.argv[2]]; "
            "engine_bridge._native_wan22_prestage(json.loads(sys.stdin.read())); assert 'torch' not in sys.modules",
            str(BACKEND), str(fixture.parent)], input=json.dumps(served), text=True, capture_output=True, timeout=30)
        check("Wan staging is torch-free in a fresh interpreter", child.returncode == 0, child.stderr[-300:])
        check("Wan cleaned prompt IDs and fixed padding are exact",
              positive["input_ids"].tolist() == [3, 4, 5, 6, 1] + [0] * 507
              and positive["attention_mask"].tolist() == [1] * 5 + [0] * 507)
        check("Wan empty negative is encoded EOS, not zero hidden states",
              negative["input_ids"].tolist() == [1] + [0] * 511
              and negative["attention_mask"].tolist() == [1] + [0] * 511)
        check("Wan RGB resize/normalization stages exact F32 NCHW",
              actual.shape == (1, 3, 32, 16) and actual.dtype == np.dtype("<f4")
              and np.array_equal(actual, expected.transpose(2, 0, 1)[None]))
        client = object.__new__(ZethusCoreClient)
        spec = client._generate_spec({**served, **staged, "camera_motion": "pan"})
        check("Wan wire uses staged image ahead of original inline bytes and preserves unsupported camera",
              spec["image_start"] == {"path": staged["image_start_path"]}
              and spec["negative_text_hidden_states"] == {"path": staged["negative_text_hidden_states_path"]}
              and spec["camera_motion"] == "pan")
        staging.remove_stage_dir(ROOT, job["job_id"])
        long_stage = engine_bridge._native_wan22_prestage({**served, "prompt": " ".join(["red"] * 700),
                                                         "negative_prompt": "kite"})
        long_ids = staging.read_safetensors(long_stage["text_hidden_states_path"])
        nonempty_negative = staging.read_safetensors(long_stage["negative_text_hidden_states_path"])
        check("Wan truncation keeps EOS and nonempty negative IDs are staged",
              long_ids["input_ids"].tolist() == [4] * 511 + [1]
              and long_ids["attention_mask"].tolist() == [1] * 512
              and nonempty_negative["input_ids"].tolist() == [5, 1] + [0] * 510)
        staging.remove_stage_dir(ROOT, job["job_id"])

        jpeg = io.BytesIO()
        exif = picture.getexif()
        exif[274] = 6
        picture.convert("RGB").save(jpeg, format="JPEG", exif=exif)
        oriented = {**served, "image_b64": base64.b64encode(jpeg.getvalue()).decode("ascii")}
        orientation_stage = engine_bridge._native_wan22_prestage(oriented)
        with Image.open(io.BytesIO(jpeg.getvalue())) as decoded:
            upright = ImageOps.exif_transpose(decoded).convert("RGB").resize((16, 32))
            expected_orientation = np.asarray(upright, dtype=np.float32) / np.float32(127.5) - np.float32(1.0)
        check("Wan staging keeps EXIF-tagged pictures upright",
              np.array_equal(staging.read_safetensors(orientation_stage["image_start_path"])["pixel_values"],
                             expected_orientation.transpose(2, 0, 1)[None]))
        staging.remove_stage_dir(ROOT, job["job_id"])
        for bad in ({**served, "job_id": "../escape"}, {**served, "image_b64": "", "image_path": None}):
            try:
                engine_bridge._native_wan22_prestage(bad)
                check("Wan invalid staging input refuses before handoff", False)
            except ValueError:
                check("Wan invalid staging input refuses before handoff", True)
        cancel = threading.Event()
        cancel.set()
        try:
            engine_bridge._native_wan22_prestage(served, cancel)
            check("Wan cancelled input staging refuses before writes", False)
        except engine_bridge.GenerationCancelled:
            check("Wan cancelled input staging refuses before writes", not staging.stage_dir(ROOT, job["job_id"]).exists())

        os.environ["ZETHUS_FORCE_ROUTE"] = "native"
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(),
            capabilities={"model.wan22": "build_verified"}, steps=1, step_seconds=0.03)
        received = {}
        original = mock._on_generate
        def capture(wire, env):
            received.update(wire)
            received["negative_ids"] = staging.read_safetensors(wire["negative_text_hidden_states"]["path"])["input_ids"].tolist()
            original(wire, env)
        mock._on_generate = capture
        mock.start()
        try:
            result = engine_bridge.dispatch_generate(dict(job), emit=lambda event: None, hardware=HARDWARE)
            check("Wan native dispatch stages snapped inputs before real mock IPC handoff",
                  received.get("width") == 16 and received.get("height") == 32
                  and received.get("negative_ids") == [1] + [0] * 511
                  and received.get("image_start", {}).get("path", "").endswith("image_start.safetensors"),
                  json.dumps({k: received.get(k) for k in ("width", "height", "image_start", "negative_ids")})[:250])
            check("Wan native receipt names staging and cleans it after release",
                  result["staging"]["negative_tokens"] == 1 and result["staging_cleaned"] is True
                  and result["prestage_breakdown"]["total_ms"] >= 0
                  and not staging.stage_dir(ROOT, job["job_id"]).exists())
        finally:
            mock.stop()
        try:
            engine_bridge.dispatch_generate(dict(job), emit=lambda event: None, hardware=HARDWARE)
            check("Wan failed connection cleans staged inputs", False)
        except P.NativeCoreUnavailable:
            check("Wan failed connection cleans staged inputs", not staging.stage_dir(ROOT, job["job_id"]).exists())
        cancel.clear()
        original_write = staging.write_safetensors
        def cancel_after_write(*args, **kwargs):
            written = original_write(*args, **kwargs)
            cancel.set()
            return written
        staging.write_safetensors = cancel_after_write
        try:
            engine_bridge.dispatch_generate(dict(job), emit=lambda event: None, hardware=HARDWARE, cancel_flag=cancel)
            check("Wan cancellation after staging writes cleans all files", False)
        except engine_bridge.GenerationCancelled:
            check("Wan cancellation after staging writes cleans all files", not staging.stage_dir(ROOT, job["job_id"]).exists())
        finally:
            staging.write_safetensors = original_write
        os.environ["ZETHUS_FORCE_ROUTE"] = "legacy"
        ended = ended_at_dispatch(engine_bridge, dict(job), lambda event: None)
        check("Wan forced-legacy dispatch neither tokenizes nor stages, and ends by the route's reason",
              bool(ended) and not staging.stage_dir(ROOT, job["job_id"]).exists(), ended[:160])
    finally:
        staging.remove_stage_dir(ROOT, job["job_id"])
        engine_bridge.checkpoint_search_roots = old_roots
        if old_force is None:
            os.environ.pop("ZETHUS_FORCE_ROUTE", None)
        else:
            os.environ["ZETHUS_FORCE_ROUTE"] = old_force


def main() -> int:
    started = time.time()
    print("== Z-102 native dispatch probe (no FORCE_ROUTE) ==")
    from app.engine import engine_bridge

    manifest = fixture_manifest("e2e_verified")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    job = {"job_id": "dispatch_1", "model_id": MODEL_ID, "prompt": "p",
           "resolution": "640x384", "steps": 3}
    legacy_calls: list = []
    # the Python generator is deleted (handoff 2026-12-20): the bridge has no ``generate`` to call. The name is planted as a tripwire all the
    # same, so every "the legacy generator was never invoked" check below keeps its meaning and a returning call site would trip it.
    check("the bridge carries no Python generator (engine_bridge.generate is deleted)", not hasattr(engine_bridge, "generate"))
    engine_bridge.generate = lambda *a, **k: legacy_calls.append(1) or {"legacy": True}

    try:
        # ---- b. nothing connected: the job ends at the dispatch, reason names the absence ---------------
        routing.connected_core_capabilities(refresh=True)          # prime: nothing is up
        events: list[dict] = []
        ended = ended_at_dispatch(engine_bridge, job, events.append)
        route = next(e for e in events if e.get("event") == "route_selected")["route"]
        check("b. no core connected -> the job ends at the dispatch by the route's own reason, which names the absence; "
              "nothing else is asked to run it",
              bool(ended) and ended == route["reason"] and route["mode"] == "legacy" and route["forced"] is False
              and "no connected core" in route["reason"] and not legacy_calls, route["reason"][:110])
        _down = engine_bridge.native_execution_report(HARDWARE)["native_core"]
        check("Z-100: with nothing answering, native_core.connected is false and names no family",
              _down.get("connected") is False and not _down.get("families"), json.dumps(_down))
        # Z-100 overlay (msg-123 section 5): health corrects the worker-start snapshot with the
        # live probe, so a stale TRUE snapshot must come back false when nothing answers.
        from app import main as _gateway
        gateway_probe_settled(_gateway)
        _stale_true = _gateway._native_core_live({"connected": True, "families": ["model.ghost"]})
        check("Z-100 overlay: nothing answering corrects a stale TRUE snapshot to false",
              _stale_true.get("connected") is False and _stale_true.get("snapshot_connected") is True
              and not _stale_true.get("families"), json.dumps(_stale_true)[:150])

        # ---- provenance: the decision names the file it was read from (Z-253 precondition) --
        # A session raises a family's entry for one window by pointing the gateway at its own
        # manifest through ZETHUS_NATIVE_ROUTES. The receipt carries `route_selected`, so the
        # grant must name that file - otherwise the qualification is on the record but the
        # manifest that granted it is only in a letter.
        check("the decision names the session manifest that decided it",
              route.get("manifest_path") == str(manifest), route.get("manifest_path", "<absent>"))
        saved_override = os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        try:
            canonical = routing.route_for(MODEL_ID, FAMILY, hardware=HARDWARE).as_dict()
        finally:
            if saved_override is not None:
                os.environ["ZETHUS_NATIVE_ROUTES"] = saved_override
        check("...and the canonical file when no override is set",
              canonical.get("manifest_path") == str(routing.MANIFEST_PATH),
              canonical.get("manifest_path", "<absent>"))

        # ---- provenance that survives a copy (Z-253: a copied record must re-judge) --------
        # The judge requires the recorded path to sit inside the session dir
        # (h3_cell_check.py:335-342), so a record copied elsewhere fails on location alone even
        # though the bytes that decided are identical. The decision now carries the file's
        # identity as well as its location: name plus a digest of the bytes.
        import hashlib
        import shutil
        sha = hashlib.sha256(Path(str(manifest)).read_bytes()).hexdigest()
        check("the decision carries the deciding file's identity, not only its path",
              route.get("manifest_name") == Path(str(manifest)).name
              and route.get("manifest_sha256") == sha,
              f"{route.get('manifest_name')} / {str(route.get('manifest_sha256'))[:12]}")
        elsewhere = ROOT / "Temp" / "provenance_copy"
        elsewhere.mkdir(parents=True, exist_ok=True)
        copy = elsewhere / Path(str(manifest)).name
        shutil.copy2(str(manifest), str(copy))
        try:
            moved = routing.route_for(MODEL_ID, FAMILY, hardware=HARDWARE,
                                      manifest_path=str(copy)).as_dict()
        finally:
            copy.unlink(missing_ok=True)
        check("...and the same identity from a copy in another directory: the name and digest "
              "travel, only the path differs",
              moved.get("manifest_name") == route.get("manifest_name")
              and moved.get("manifest_sha256") == route.get("manifest_sha256")
              and moved.get("manifest_path") != route.get("manifest_path"),
              f"{moved.get('manifest_name')} / {str(moved.get('manifest_sha256'))[:12]} "
              f"from {moved.get('manifest_path')}")

        # ---- a. a qualified core connected: native, no env override ------------------------
        ctl, evt = P.control_endpoint(), P.event_endpoint()
        mock = mock_core.MockZethusCore(ctl, evt,
                                        capabilities={f"model.{FAMILY}": "e2e_verified"},
                                        steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        try:
            routing.connected_core_capabilities(refresh=True)      # the core is up now
            # Z-100: the health block's own account must agree with the probe, not be a constant
            report = engine_bridge.native_execution_report(HARDWARE)["native_core"]
            check("Z-100: with a core up, native_core.connected is true and names the families it "
                  "advertises (it was a hardcoded False until now)",
                  report.get("connected") is True
                  and f"model.{FAMILY}" in (report.get("families") or []),
                  f"connected {report.get('connected')!r}, families {report.get('families')}")
            # ...and the overlay corrects a stale snapshot the other way: a worker that started
            # before the core came up says False, and health must say true and name the family.
            from app import main as _gateway
            gateway_probe_settled(_gateway)
            _stale_false = _gateway._native_core_live({"connected": False})
            check("Z-100 overlay: a core answering corrects a stale FALSE snapshot to true and "
                  "names the family it advertises",
                  _stale_false.get("connected") is True
                  and _stale_false.get("snapshot_connected") is False
                  and f"model.{FAMILY}" in (_stale_false.get("families") or []),
                  json.dumps(_stale_false)[:150])
            events.clear()
            result = engine_bridge.dispatch_generate(job, emit=events.append, hardware=HARDWARE)
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            names = [e.get("event") for e in events]
            check("a. a qualified connected core is used with no FORCE_ROUTE",
                  result is not None and result.get("execution_mode") == "native"
                  and route["mode"] == "native" and route["forced"] is False
                  and "job_released" in names,
                  f"{route['mode']} / {route['reason'][:60]} / {names[:4]}")
            check("a. the legacy generator was never invoked on the native leg", not legacy_calls)
            connected = routing.connected_core_capabilities()
            check("the connected-core check reports the core it saw",
                  connected is not None and connected.get(f"model.{FAMILY}") == "e2e_verified",
                  json.dumps(connected or {})[:120])
        finally:
            mock.stop()

        # ---- d. a connected core below the floor is NOT promoted ---------------------------
        low = mock_core.MockZethusCore(ctl, evt,
                                       capabilities={f"model.{FAMILY}": "build_verified"},
                                       steps=1, step_seconds=0.02)
        low.start()
        time.sleep(0.2)
        try:
            routing.connected_core_capabilities(refresh=True)
            events.clear()
            ended = ended_at_dispatch(engine_bridge, job, events.append)
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            check("d. a core below the qualification floor does not get promoted: the job ends at the dispatch by the route's reason",
                  bool(ended) and ended == route["reason"] and route["mode"] == "legacy"
                  and "below the required" in route["reason"] and not legacy_calls, route["reason"][:110])
        finally:
            low.stop()

        # ---- c. FORCE_ROUTE still wins (priority 1) ----------------------------------------
        os.environ["ZETHUS_FORCE_ROUTE"] = "native"
        try:
            routing.connected_core_capabilities(refresh=True)      # nothing is up
            events.clear()
            try:
                engine_bridge.dispatch_generate(job, emit=events.append, hardware=HARDWARE)
                check("c. FORCE_ROUTE override still wins", False, "returned")
            except Exception as exc:
                route = next(e for e in events if e.get("event") == "route_selected")["route"]
                check("c. FORCE_ROUTE override still wins (native despite no core, failing loudly)",
                      route["mode"] == "native" and route["forced"] is True
                      and type(exc).__name__ == "NativeCoreUnavailable",
                      f"{route['mode']} forced={route['forced']} -> {type(exc).__name__}")
        finally:
            os.environ.pop("ZETHUS_FORCE_ROUTE", None)

        # ---- e. rollback: the manifest line removed ----------------------------------------
        rolled_back = ROOT / "Temp" / "dispatch_routes_empty.json"
        rolled_back.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                           "routes": []}), encoding="utf-8")
        os.environ["ZETHUS_NATIVE_ROUTES"] = str(rolled_back)
        routing.connected_core_capabilities(refresh=True)
        events.clear()
        ended = ended_at_dispatch(engine_bridge, job, events.append)
        route = next(e for e in events if e.get("event") == "route_selected")["route"]
        check("e. rollback (line removed) ends the job at the dispatch by the route's reason",
              bool(ended) and ended == route["reason"] and route["mode"] == "legacy"
              and "no native qualification" in route["reason"] and not legacy_calls, route["reason"][:110])
        rolled_back.unlink(missing_ok=True)

        # ---- the wiring is visible in health ------------------------------------------------
        from app import main as gateway
        summary = gateway._native_routes_summary()
        check("health publishes the dispatch wiring (routes, floor, core state)",
              isinstance(summary.get("routes"), int)
              and summary.get("minimum_qualification") == "e2e_verified"
              and "core_connected" in summary, json.dumps(summary)[:150])
        in_force = os.path.basename(os.environ["ZETHUS_NATIVE_ROUTES"])
        check("health names the manifest in force, not the canonical file (session override)",
              summary.get("manifest") == in_force, f"{summary.get('manifest')} vs {in_force}")
        wan22_staging_probe()
    finally:
        del engine_bridge.generate
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        manifest.unlink(missing_ok=True)

    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_native_dispatch.json"
    receipt.write_text(json.dumps({
        "task": "Z-102", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
