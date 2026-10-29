"""Z-110 probe: IPC v1.1 + the explicit hybrid text pre-stage.

Proves, on the CPU with no torch and no model (the encoder and the VRAM flush
are injected, exactly as the design allows):

  A. protocol v1.1 - the new GenerateSpec fields encode/decode, and an older
     peer's frames still decode (minor-additive)
  B. staging - safetensors written with a header the reader (and the core's own
     reader) understands, plus a manifest naming the job
  C. ORDER - the states are staged and the resident pipeline is released with
     gc.collect() before any handoff; the release reaches the worker's cache
     through the PipelineCache registry, not by editing worker.py
  D. hybrid routing + receipt - a manifest entry with mode "hybrid" routes the
     job, the spec carries the staged refs and the camera/LoRA fields, and the
     returned receipt says execution_mode "hybrid" with hybrid_components
  E. benchmark refusal - a benchmark/strict job is refused, not hybridised

Run:  python tools/ops/probe_hybrid_prestage.py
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

os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-hybrid-{os.getpid()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import messages, protocol as P, staging, wire     # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def section_protocol() -> None:
    check("protocol minor is 1 (v1.1)", P.PROTOCOL_MINOR == 1, str(P.PROTOCOL_MINOR))
    spec = {"model_id": "ltx", "prompt": "p", "text_hidden_states": {"path": "S:/staged/a.safetensors"},
            "negative_text_hidden_states": {"path": "S:/staged/b.safetensors"},
            "camera_motion": "zoomin", "loras": [{"name": "x.safetensors", "strength": 0.8},
                                                 {"name": "y.safetensors", "strength": -0.25}]}
    encoded = wire.encode_message(messages.REGISTRY, "GenerateSpec", spec)
    decoded = wire.decode_message(messages.REGISTRY, "GenerateSpec", encoded)
    check("v1.1 fields round-trip (staged refs, camera motion, LoRA stack)",
          decoded.get("text_hidden_states", {}).get("path") == "S:/staged/a.safetensors"
          and decoded.get("negative_text_hidden_states", {}).get("path") == "S:/staged/b.safetensors"
          and decoded.get("camera_motion") == "zoomin"
          and [entry["strength"] for entry in decoded.get("loras", [])] == [0.8, -0.25],
          json.dumps(decoded, default=str)[:160])
    # a v1.0 peer's frame (no v1.1 fields) still decodes: the change is additive
    old_spec = {"model_id": "ltx", "prompt": "p", "steps": 8}
    old = wire.encode_message(messages.REGISTRY, "GenerateSpec", old_spec)
    back = wire.decode_message(messages.REGISTRY, "GenerateSpec", old)
    check("a v1.0 frame still decodes (minor-additive)",
          back.get("model_id") == "ltx" and "text_hidden_states" not in back, json.dumps(back))


def section_real_contract() -> None:
    """Z-110 follow-up: the staged block is the reference engine's own material for the text
    conditioning head - 49 states of [1, tokens, 3840] stacked to [tokens, 3840, 49] plus the
    0/1 mask - so the core can do the projection itself (its Z-091)."""
    import numpy as np
    from app.engine import engine_bridge

    class Raw:
        def __init__(self, tokens):
            self.hidden_states = tuple(np.zeros((1, tokens, 3840), dtype="<f4") + i
                                       for i in range(49))
            self.attention_mask = np.ones((1, tokens), dtype="<f4")

    stacked, mask = engine_bridge.stack_text_states(Raw(7))
    check("49 Gemma states stack to [tokens, 3840, 49] float32 with the batch axis dropped",
          stacked.shape == (7, 3840, 49) and stacked.dtype.str.endswith("f4"),
          f"shape {stacked.shape} dtype {stacked.dtype}")
    check("the attention mask rides beside the states as 0/1",
          mask is not None and mask.shape == (7,) and float(mask.sum()) == 7.0,
          f"mask shape {None if mask is None else mask.shape}")
    check("the constants match the feature extractor (3840 x 49)",
          engine_bridge.TEXT_STATE_EMBED_DIM == 3840
          and engine_bridge.TEXT_STATE_LAYERS_PLUS_EMBED == 49)
    # a wrong layer count or width is refused, not staged
    class WrongLayers:
        hidden_states = tuple(np.zeros((1, 4, 3840), dtype="<f4") for _ in range(20))
        attention_mask = np.ones((1, 4), dtype="<f4")

    class WrongDim:
        hidden_states = tuple(np.zeros((1, 4, 512), dtype="<f4") for _ in range(49))
        attention_mask = np.ones((1, 4), dtype="<f4")

    for label, raw in (("20 states", WrongLayers()), ("a 512-wide state", WrongDim())):
        try:
            engine_bridge.stack_text_states(raw)
            check(f"{label} is refused rather than staged", False, "no error")
        except RuntimeError as exc:
            check(f"{label} is refused rather than staged", True, str(exc)[:80])


def section_staging() -> None:
    import numpy as np
    directory = staging.stage_dir(ROOT, "probe_staging")
    written = staging.write_safetensors(directory / "probe.safetensors",
                                        {"hidden_states": np.zeros((2, 3, 4), dtype="<f4")})
    header, data_start = staging.read_safetensors_header(written["path"])
    entry = header["hidden_states"]
    check("the safetensors header carries dtype, shape and offsets",
          entry["dtype"] == "F32" and entry["shape"] == [2, 3, 4]
          and entry["data_offsets"] == [0, 96] and data_start == 8 + len(json.dumps(
              header, separators=(",", ":")).encode()),
          json.dumps(entry))
    decoded = staging.read_safetensors(written["path"])
    check("the staged tensor reads back byte-exact",
          decoded["hidden_states"].shape == (2, 3, 4)
          and decoded["hidden_states"].dtype.str.endswith("f4")
          and float(decoded["hidden_states"].sum()) == 0.0)
    # a truncated file is refused, not guessed
    truncated = directory / "truncated.safetensors"
    blob = Path(written["path"]).read_bytes()
    truncated.write_bytes(blob[:len(blob) // 2])
    try:
        staging.read_safetensors_header(truncated)
        check("a truncated staged file is refused", False, "no error raised")
    except ValueError as exc:
        check("a truncated staged file is refused", True, str(exc)[:80])


def section_order_and_dispatch() -> None:
    import numpy as np
    import tempfile
    from app.engine import engine_bridge
    from app.engine.ipc import mock_core

    # Z-114: the fixture's adapter name is now validated against ckpts/loras, so give it a
    # real (temporary) store entry rather than a name that does not exist
    store = Path(tempfile.mkdtemp(prefix="hybrid_lora_", dir=str(ROOT / "Temp")))
    (store / "x.safetensors").write_bytes(b"stub")
    original_lora_dir = engine_bridge.lora_dir
    engine_bridge.lora_dir = lambda: store

    order: list[str] = []

    def fake_encode(job, note=None):
        order.append("encode")
        return {"text_hidden_states": np.ones((1, 4, 8), dtype="<f4"),
                "negative_text_hidden_states": np.zeros((1, 4, 8), dtype="<f4"),
                "prompt": job.get("prompt"), "family": "ltx25_distilled"}

    class FakeCache:
        def __init__(self):
            self.key = "ltx25_distilled"
            self.handle = object()

        def release(self):
            order.append("release")
            self.key, self.handle = None, None

    original_instances = engine_bridge.PipelineCache._instances
    engine_bridge.PipelineCache._instances = {FakeCache()}
    try:
        def fake_flush(note=None):
            order.append("flush")
            return {"pipelines_released": 1, "gc_collected": True, "cache_emptied": False}

        job = {"job_id": "hybrid_1", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
               "prompt": "a lighthouse", "negative_prompt": "blurry",
               "resolution": "640x384", "steps": 2, "camera_motion": "zoomin",
               "loras": [{"name": "x.safetensors", "strength": 0.8}]}
        staged = engine_bridge.hybrid_prestage(job, emit=lambda e: None, encode=fake_encode,
                                               flush=fake_flush, staging_root=ROOT)
        check("the pre-stage encodes, then flushes - in that order",
              order == ["encode", "flush"], str(order))
        # the release lives inside the REAL flush: assert it reaches the registry's caches
        cached = FakeCache()
        engine_bridge.PipelineCache._instances = {cached}
        facts = engine_bridge._flush_worker_vram()
        check("the real flush releases every registered pipeline and collects",
              facts["pipelines_released"] == 1 and facts["gc_collected"] is True
              and cached.key is None,
              json.dumps(facts))
        check("the staged file and the job manifest exist",
              Path(staged["text_hidden_states_path"]).is_file()
              and Path(staged["staging"]["dir"], "manifest.json").is_file()
              and staged["staging"]["text_hidden_states"]["shape"] == [1, 4, 8],
              str(staged["text_hidden_states_path"]))
        check("the negative prompt is staged too when one exists",
              "negative_text_hidden_states_path" in staged,
              str(staged.get("negative_text_hidden_states_path")))

        # the handoff spec carries everything the core needs
        client = engine_bridge.ZethusCoreClient if hasattr(engine_bridge, "ZethusCoreClient") else None
        from app.engine.ipc.native_client import ZethusCoreClient
        spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient),
                                              {**job, **staged})
        check("the handoff spec carries the staged refs, the camera preset and the LoRAs",
              spec.get("text_hidden_states", {}).get("path") == staged["text_hidden_states_path"]
              and spec.get("negative_text_hidden_states", {}).get("path")
              == staged["negative_text_hidden_states_path"]
              and spec.get("camera_motion") == "zoomin"
              and spec.get("loras") == [{"name": "x.safetensors", "strength": 0.8}],
              json.dumps(spec, default=str)[:170])

        # benchmark refusal
        try:
            engine_bridge.hybrid_prestage({**job, "benchmark": True}, emit=lambda e: None,
                                          encode=fake_encode, flush=fake_flush, staging_root=ROOT)
            check("a benchmark job is refused the hybrid route", False, "not refused")
        except engine_bridge.HybridStagingRefused as exc:
            check("a benchmark job is refused the hybrid route", True, str(exc)[:90])

        # the full dispatch through a live mock core, routed by a hybrid manifest entry
        manifest = ROOT / "Temp" / "hybrid_routes.json"
        manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                        "routes": [{"family": "ltx25_distilled",
                                                    "capability_cell": "windows+gfx1100",
                                                    "mode": "hybrid",
                                                    "hybrid_components": ["text_encoder"],
                                                    "qualification": "e2e_verified",
                                                    "reason": "probe hybrid"}]}), encoding="utf-8")
        os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
        real_prestage = engine_bridge.hybrid_prestage
        engine_bridge.hybrid_prestage = lambda job, *, emit: real_prestage(
            job, emit=emit, encode=fake_encode, flush=fake_flush, staging_root=ROOT)
        try:
            ctl, evt = P.control_endpoint(), P.event_endpoint()
            mock = mock_core.MockZethusCore(ctl, evt,
                                            capabilities={"model.ltx25_distilled": "e2e_verified"},
                                            steps=2, step_seconds=0.03)
            mock.start()
            time.sleep(0.2)
            try:
                order.clear()                      # only the dispatch call's ordering matters here
                events: list[dict] = []
                result = engine_bridge.dispatch_generate(job, emit=events.append,
                                                        hardware={"vendor": "AMD", "backend": "rocm",
                                                                  "device": "AMD Radeon RX 7900 XTX"})
                route = next(e for e in events if e.get("event") == "route_selected")["route"]
                check("a hybrid manifest entry routes the job (mode hybrid, reason names the component)",
                      route["mode"] == "hybrid" and "text_encoder" in route["reason"],
                      route["reason"][:110])
                check("the receipt says hybrid and names the component route",
                      result is not None and result.get("execution_mode") == "hybrid"
                      and result.get("hybrid_components") == ["text_encoder"]
                      and result.get("component_routes", {}).get("text_encoder")
                      == "python_compatibility",
                      json.dumps({k: result.get(k) for k in ("execution_mode", "hybrid_components",
                                                             "component_routes")})[:170])
                check("the pre-stage ran before the core was handed the job",
                      order == ["encode", "flush"], str(order))
            finally:
                mock.stop()
        finally:
            engine_bridge.hybrid_prestage = real_prestage
            os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
            manifest.unlink(missing_ok=True)
    finally:
        engine_bridge.PipelineCache._instances = original_instances
        engine_bridge.lora_dir = original_lora_dir
        engine_bridge.set_pending_loras([])
        for leftover in store.glob("*"):
            leftover.unlink()
        store.rmdir()


def main() -> int:
    started = time.time()
    print("== Z-110 hybrid pre-stage probe ==")
    section_protocol()
    section_real_contract()
    section_staging()
    section_order_and_dispatch()
    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_hybrid_prestage.json"
    receipt.write_text(json.dumps({
        "task": "Z-110", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
