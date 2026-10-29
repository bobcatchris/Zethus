"""Z-094 REHEARSAL SHIM. Not product code: it lives in native/tools/gateway_session/ and is injected only
through PYTHONPATH (session.ps1 -WithShim does it). `_encode_text_only` is also the tested REFERENCE for
Z-136: the text-only encode the product's hybrid pre-stage needs when no pipeline is resident.

The defect it routes around (reported in MAILBOX.md, 2026-10-29 07:36):
engine_bridge._encode_text_hidden_states_worker needs a RESIDENT PipelineCache handle, but the hybrid
path never makes one resident (worker.py calls dispatch_generate before any load; the legacy
PipelineCache.ensure that would load it comes after dispatch returns None). On a fresh worker the
product function therefore raises "hybrid pre-stage needs a resident <family> pipeline to encode with".

What this does: wraps the product function. The product path runs first, untouched. ONLY when it raises
that exact RuntimeError does the shim build the family's text encoder alone, exactly as the LTX2 loader
builds it (the same weights file from the family spec, the folder beside it as the side-files root, bf16),
apply the engine's one memory profile (_profile_pipe, Profile 4, pinnedMemory False), encode with
padding_side="left" like the product function, stack with the product's own stack_text_states, and free
the encoder before returning so hybrid_prestage's flush hands the native core an empty card.

If the product path is fixed, it stops raising and this shim is never reached. Every action prints a line
prefixed [rehearsal-shim], so a log shows whether the product path or the shim produced the staged states.
"""
from __future__ import annotations

import gc
import sys
import time

MARK = "[rehearsal-shim]"
NEEDLE = "needs a resident"


def _say(message: str) -> None:
    print(f"{MARK} {message}", flush=True)


def _encode_text_only(eb, job: dict, note) -> dict:
    import torch
    from pathlib import Path

    from app import config

    note = note or (lambda _message: None)
    family = eb.resolve_family(job.get("model_id") or "")
    spec = eb.FAMILY_SPECS[family]
    gemma_file = eb._ck(spec["files"]["text_encoder"])
    started = time.time()

    eb.prepare_environment()
    config.set_profile_for_kind(spec.get("kind", "video"))
    from models.ltx2.ltx_core.text_encoders.gemma.encoders.base_encoder import build_gemma_text_encoder

    note(f"{family}: gemma text encoder (text-only load)")
    previous_device = torch.get_default_device()
    torch.set_default_device(None)          # the reference loads weights with a CPU default, as ensure() does
    try:
        encoder = build_gemma_text_encoder(gemma_file, default_dtype=torch.bfloat16,
                                           side_files_root=str(Path(gemma_file).parent))
    finally:
        torch.set_default_device(previous_device)
    encoder.eval().requires_grad_(False)
    built = time.time()
    offload = eb._profile_pipe({"text_encoder": encoder}, None)
    profiled = time.time()

    prompt = job.get("prompt") or ""
    negative = job.get("negative_prompt") or ""
    try:
        with torch.no_grad():
            positive, mask = eb.stack_text_states(encoder.encode_raw(prompt, padding_side="left"))
            negative_pair = (eb.stack_text_states(encoder.encode_raw(negative, padding_side="left"))
                             if negative else (None, None))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        peak_mb = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None
    finally:
        try:
            offload.release()
        except Exception as exc:            # a failed release must not hide the encode's own outcome
            _say(f"offload release raised {exc!r}")
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _say(f"text-only encode of {family} done in {time.time() - started:.1f} s "
         f"(build {built - started:.1f} s, profile {profiled - built:.1f} s, encode {time.time() - profiled:.1f} s); "
         f"states {tuple(positive.shape)} peak allocated {peak_mb} MB; encoder released")
    return {"text_hidden_states": positive, "text_attention_mask": mask,
            "negative_text_hidden_states": negative_pair[0],
            "negative_text_attention_mask": negative_pair[1],
            "prompt": prompt, "negative_prompt": negative, "family": family}


def _jsonable(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"_bytes": len(value)}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def install_event_tap() -> None:
    """Record every event the native client relays (what the core sent, before the gateway touches it) as JSON lines.

    Only active when ZETHUS_REHEARSAL_EVENT_TAP names a file. The tap sits in front of the client's own emit and
    changes nothing it does: a failed write is ignored, the event is passed on unchanged."""
    import json
    import os

    path = os.environ.get("ZETHUS_REHEARSAL_EVENT_TAP")
    if not path:
        return
    try:
        from app.engine.ipc import native_client as nc
    except Exception as exc:                               # pragma: no cover - reported, never fatal
        _say(f"event tap not installed: {exc!r}")
        return
    original = nc.ZethusCoreClient.pump_until
    if getattr(original, "_rehearsal_tapped", False):
        return

    def tapped(self, predicate, *, emit=None, timeout_s, timeout_message):
        def recording_emit(event):
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"t": time.time(), "event": _jsonable(event)}, default=str) + "\n")
            except Exception:
                pass
            if emit is not None:
                emit(event)

        return original(self, predicate, emit=recording_emit, timeout_s=timeout_s, timeout_message=timeout_message)

    tapped._rehearsal_tapped = True
    nc.ZethusCoreClient.pump_until = tapped
    _say(f"event tap on ZethusCoreClient.pump_until -> {path}")


def install(eb, encode_text_only=None) -> None:
    original = eb._encode_text_hidden_states_worker
    if getattr(original, "_rehearsal_wrapped", False):
        return
    install_event_tap()
    fallback = encode_text_only or _encode_text_only

    def wrapped(job, note=None):
        try:
            return original(job, note)
        except RuntimeError as exc:
            if NEEDLE not in str(exc):
                raise
            _say(f"the product pre-stage raised '{exc}'; building the text encoder alone")
        return fallback(eb, job, note)

    wrapped._rehearsal_wrapped = True
    eb._encode_text_hidden_states_worker = wrapped
    _say("wrapped engine_bridge._encode_text_hidden_states_worker (product path first, shim only on 'needs a resident')")


def _self_test() -> int:
    """CPU only: the wrapper falls through on exactly the one error and on nothing else."""
    import types

    calls: list[str] = []
    eb = types.SimpleNamespace()

    def product(job, note=None):
        calls.append("product")
        raise RuntimeError("hybrid pre-stage needs a resident ltx25_distilled pipeline to encode with")

    eb._encode_text_hidden_states_worker = product
    install(eb, lambda _eb, job, note: calls.append("shim") or {"family": "stub"})
    result = eb._encode_text_hidden_states_worker({"model_id": "x"})
    ok = result == {"family": "stub"} and calls == ["product", "shim"]
    print("falls through on 'needs a resident':", "ok" if ok else "FAIL")

    def other(job, note=None):
        raise RuntimeError("something else broke")

    eb2 = types.SimpleNamespace(_encode_text_hidden_states_worker=other)
    install(eb2, lambda *_a: {"family": "stub"})
    try:
        eb2._encode_text_hidden_states_worker({})
        other_ok = False
    except RuntimeError as exc:
        other_ok = "something else" in str(exc)
    print("any other error propagates:", "ok" if other_ok else "FAIL")

    def fixed(job, note=None):
        return {"family": "product"}

    eb3 = types.SimpleNamespace(_encode_text_hidden_states_worker=fixed)
    install(eb3, lambda *_a: {"family": "stub"})
    fixed_ok = eb3._encode_text_hidden_states_worker({}) == {"family": "product"}
    print("a fixed product path is used untouched:", "ok" if fixed_ok else "FAIL")
    return 0 if (ok and other_ok and fixed_ok) else 1


if __name__ == "__main__":
    sys.exit(_self_test())
