"""Z-248, QA's edge table: the preset record at its boundaries (OpenCode, Agent-Lead-QA).

The author's probe (probe_preset_record.py, 20 checks) proves the record's values on the happy
shapes. This one walks the edges a receipt will actually meet, torch-free, no core, no store:

  E  the word itself: case and whitespace are normalised; an empty word is no word; a word that
     is not a string is refused, not coerced silently; the refusals reach the dispatch and leave
     the job untouched (no steps set, no record, no route emitted)
  F  the request's opinions at their exact edges: steps 0 and cfg 0.0 are "no opinion" (the
      recipe wins), one opinion kept while the other is set, the steps-only family (h3_eros),
      a steps-only recipe whose value the request already holds (applied: false - the recipe
      contributed nothing, and the record says so), and a family whose fast recipe was removed
      (sulphur: its distilled LoRA is not in the weight store, so 8 undistilled steps collapse
      detail; the gate refuses fast instead of running it)
  G  the merged adapter set the profile is handed: the recipe pair plus one user adapter is the
     cap (MAX_LORAS 3); one more is refused; a traversal name is refused; an out-of-range
     strength is refused - all against the real resolver, pointed at a scratch store
  H  record hygiene: exactly {name, strength} per adapter (no store path leaks onto a receipt),
     the record is JSON, the recipe table is not mutated by expanding or by editing the record,
     and expand_preset does not mutate the job it reads
  W  the worker seam: worker.run_job stamps the record on its result at the one line both the
     native and the legacy result pass (wiring, read from the source; the stamp itself is the
     author's section C, the dispatch ends are the author's section B)

Run:  python tools/ops/probe_preset_record_qa.py [--no-receipt]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ.pop("ZETHUS_FORCE_ROUTE", None)
SCRATCH = ROOT / "Temp" / "qa_scratch" / "preset_record_qa"

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else ""), flush=True)
    return bool(ok)


class _Decision:
    def __init__(self, mode: str):
        self.mode = mode
        self.reason = "probe"
        self.hybrid_components = ()
        self.camera_motion = None

    def as_dict(self) -> dict:
        return {"mode": self.mode, "reason": self.reason, "hybrid_components": []}


def _fake_resolver(entries):
    resolved = []
    for entry in entries or []:
        entry = entry or {}
        name = str(entry.get("name") or entry.get("id") or "")
        resolved.append({"name": name, "strength": float(entry.get("strength", entry.get("weight", 0.0))),
                         "path": f"<store>/{name}"})
    return resolved


def dispatch(job: dict, mode: str = "legacy", fake_resolve: bool = True):
    """One _dispatch_generate with the route forced; returns (result, events, raised)."""
    from app.engine import engine_bridge

    real_resolve, real_route = engine_bridge.resolve_loras, engine_bridge.route_for
    events: list[dict] = []
    try:
        if fake_resolve:
            engine_bridge.resolve_loras = _fake_resolver
        engine_bridge.route_for = lambda *a, **kw: _Decision(mode)
        from app.engine.ipc.protocol import NativeCoreUnavailable
        try:
            return engine_bridge._dispatch_generate(job, emit=events.append,
                                                    core_capabilities={"model.wan22": "e2e_verified"}), events, None
        except NativeCoreUnavailable:
            # the route's own end: the core is the only executor, so a legacy decision ends the job here - after the
            # expansion these cases read off the job (the refusals they look for raise before any route does)
            return None, events, None
        except Exception as exc:  # noqa: BLE001 - the edge is that it raises, and what it leaves behind
            return None, events, exc
    finally:
        engine_bridge.resolve_loras, engine_bridge.route_for = real_resolve, real_route
        engine_bridge.set_pending_loras([])


class _FakeClient:
    def __init__(self):
        self.jobs: list[dict] = []

    def run_generate(self, job, emit=None, cancel_flag=None, resident_budget_mb=None):
        self.jobs.append(dict(job))
        return {"family": "wan22", "execution_mode": "native"}

    def close(self):
        pass


class _FakeClientFactory:
    @staticmethod
    def connect():
        return _FakeClient()


_NATIVE_FIXTURE: tuple[str, str] | None = None


def _native_wan_inputs() -> tuple[str, str]:
    """(a fixture root holding umt5-xxl/tokenizer.json, a tiny PNG's base64).

    Since Z-832 the native Wan leg pre-stages its inputs inside _dispatch_generate: an
    image-to-video job without a start picture is refused at the gateway, and the tokenizer is
    looked up under checkpoint_search_roots. The preset record is what this probe pins, so the
    native edge gets a hermetic tokenizer and a real (tiny) image rather than a weakened gate."""
    global _NATIVE_FIXTURE
    if _NATIVE_FIXTURE is None:
        import base64
        import io

        import numpy as np
        from PIL import Image
        from tokenizers import Tokenizer, models, pre_tokenizers, processors

        fixture = SCRATCH / "native_inputs" / "umt5-xxl"
        fixture.mkdir(parents=True, exist_ok=True)
        tokenizer = Tokenizer(models.WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2}, unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
        tokenizer.save(str(fixture / "tokenizer.json"))
        buf = io.BytesIO()
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(buf, format="PNG")
        _NATIVE_FIXTURE = (str(fixture.parent), base64.b64encode(buf.getvalue()).decode("ascii"))
    return _NATIVE_FIXTURE


def dispatch_native(job: dict):
    """One native _dispatch_generate against a fake core client; returns (result, raised)."""
    from app.engine import engine_bridge, ipc as engine_ipc

    real_resolve, real_route, real_client = engine_bridge.resolve_loras, engine_bridge.route_for, engine_ipc.ZethusCoreClient
    fixture_root, image_b64 = _native_wan_inputs()
    real_roots = engine_bridge.checkpoint_search_roots
    job.setdefault("image_b64", image_b64)
    try:
        engine_bridge.resolve_loras = _fake_resolver
        engine_bridge.route_for = lambda *a, **kw: _Decision("native")
        engine_ipc.ZethusCoreClient = _FakeClientFactory
        engine_bridge.checkpoint_search_roots = lambda: [fixture_root]
        try:
            return engine_bridge._dispatch_generate(job, emit=lambda e: None,
                                                    core_capabilities={"model.wan22": "e2e_verified"}), None
        except Exception as exc:  # noqa: BLE001
            return None, exc
    finally:
        engine_bridge.resolve_loras, engine_bridge.route_for = real_resolve, real_route
        engine_ipc.ZethusCoreClient = real_client
        engine_bridge.checkpoint_search_roots = real_roots
        engine_bridge.set_pending_loras([])
        # the outer dispatch_generate releases a job's staging; this probe drives the inner
        # seam, so it releases what the native leg staged itself
        from app import config as _config
        from app.engine.ipc import staging as _staging
        job_id = job.get("job_id")
        if isinstance(job_id, str) and _staging._plain_name(job_id):
            _staging.remove_stage_dir(_config.WORKSPACE_ROOT, job_id)


def wan_job(**kw) -> dict:
    job = {"job_id": "qa_preset", "model_id": "wan2.2_image2video_14B_high", "prompt": "p",
           "resolution": "832x480", "steps": None, "cfg": None}
    job.update(kw)
    return job


def section_word() -> None:
    print("\n== E  the word itself")
    for word in ("FAST", " Fast ", "fast"):
        job = wan_job(preset=word)
        _, _, raised = dispatch(job)
        rec = job.get("_preset_record") or {}
        check(f"E[{word!r}] the word is normalised: the record says 'fast' and the recipe ran",
              raised is None and rec.get("name") == "fast" and rec.get("steps") == 4, json.dumps(rec))
    job = wan_job(preset="")
    _, _, raised = dispatch(job)
    check("E[''] an empty word is no word: no record is written on the job",
          raised is None and "_preset_record" not in job and job.get("steps") is None)
    job = wan_job(preset="")
    result, raised = dispatch_native(job)
    check("E['' native] and the native result stamps preset: null, not an invented quality record",
          raised is None and isinstance(result, dict) and result.get("preset", "missing") is None, json.dumps(result)[:160])
    job = wan_job(preset="turbo")
    before = dict(job)
    _, events, raised = dispatch(job)
    check("E[turbo] an unknown word is refused by the dispatch, naming the published presets",
          isinstance(raised, ValueError) and "published: fast, quality" in str(raised), str(raised))
    check("E[turbo] and the refusal leaves the job untouched: no steps set, no record, no route emitted",
          job.get("steps") is None and "_preset_record" not in job and events == [] and job.get("_attached_loras", "unset") == "unset")
    job = wan_job(preset="fast", model_id="ltx-2.3_distilled")
    _, _, raised = dispatch(job)
    check("E[fast on a family with no recipe] refused, naming what is published (quality)",
          isinstance(raised, ValueError) and "no fast recipe" in str(raised) and "published: quality" in str(raised), str(raised))
    job = wan_job(preset=123)
    _, _, raised = dispatch(job)
    check("E[123] a preset that is not a string is refused as unknown, not coerced into a choice",
          isinstance(raised, ValueError) and "unknown preset" in str(raised), str(raised))


def section_opinions() -> None:
    print("\n== F  the request's opinions at their edges")
    job = wan_job(preset="fast", steps=0, cfg=0.0)
    dispatch(job)
    rec = job.get("_preset_record") or {}
    check("F[steps 0, cfg 0.0] zero is no opinion: the recipe's 4 and 1.0 ran and are recorded",
          (job.get("steps"), job.get("cfg")) == (4, 1.0) and rec.get("steps") == 4 and rec.get("cfg") == 1.0, json.dumps(rec))
    job = wan_job(preset="fast", steps=0, cfg=3.5)
    dispatch(job)
    rec = job.get("_preset_record") or {}
    check("F[steps 0, cfg 3.5] one zero and one opinion: steps set by the recipe, cfg kept and recorded null",
          job.get("steps") == 4 and job.get("cfg") == 3.5 and rec.get("steps") == 4 and rec.get("cfg") is None
          and any("3.5 kept" in n for n in rec.get("notes", [])), json.dumps(rec))
    from app.engine import studio_presets as sp
    exp = sp.expand_preset("h3_eros", "fast", {"steps": None, "cfg": None})
    rec = sp.expansion_record("fast", exp)
    check("F[h3_eros] a steps-only recipe records steps 8, no adapters, no cfg, one note",
          rec == {"name": "fast", "applied": True, "notes": ["preset fast: steps 8"], "loras": [], "steps": 8, "cfg": None},
          json.dumps(rec))
    exp = sp.expand_preset("h3_eros", "fast", {"steps": 8, "cfg": None})
    rec = sp.expansion_record("fast", exp)
    check("F[h3_eros, request already at 8] the recipe contributed nothing: applied false, steps null, the note says kept",
          rec["applied"] is False and rec["steps"] is None and rec["notes"] == ["preset fast: steps 8 kept (request had its own)"],
          json.dumps(rec))
    # sulphur's fast recipe is gone (the distilled LoRA it pinned the steps for is not in the
    # weight store; 8 steps on the undistilled checkpoint collapse detail): the gate refuses the
    # mode instead of silently running the collapsed schedule.
    exp, rec, raised = None, None, None
    try:
        exp = sp.expand_preset("sulphur", "fast", {"steps": None, "cfg": None})
        rec = sp.expansion_record("fast", exp)
    except ValueError as error:
        raised = error
    check("F[sulphur] no fast recipe is published: the gate refuses the mode, naming what is published (quality)",
          exp is None and rec is None and raised is not None
          and "no fast recipe" in str(raised) and "published: quality" in str(raised), str(raised))
    check("F[sulphur] publishes quality only",
          sp.presets_for("sulphur") == ["quality"], json.dumps(sp.presets_for("sulphur")))
    exp = sp.expand_preset("h3_eros", "fast", {"steps": None, "cfg": 7.0})
    rec = sp.expansion_record("fast", exp)
    check("F[h3_eros] a family whose recipe has no cfg: the request's cfg is not the recipe's business (record cfg null, no cfg note)",
          rec["steps"] == 8 and rec["cfg"] is None and all("cfg" not in n for n in rec["notes"]), json.dumps(rec))


def section_merged() -> None:
    print("\n== G  the merged adapter set (the real resolver, a scratch store)")
    from app.engine import engine_bridge

    store = SCRATCH / "loras"
    store.mkdir(parents=True, exist_ok=True)
    names = ["wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
             "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors",
             "user_a.safetensors", "user_b.safetensors"]
    for n in names:
        (store / n).write_bytes(b"qa")
    real_dir = engine_bridge.lora_dir
    engine_bridge.lora_dir = lambda: store
    try:
        job = wan_job(preset="fast", loras=[{"id": "user_a", "weight": 0.7}, {"id": "user_b", "weight": 0.5}])
        _, _, raised = dispatch(job, fake_resolve=False)
        check("G[pair + 2 users] the merged set over MAX_LORAS (3) is refused, not trimmed silently",
              raised is not None and "at most 3 adapters" in str(raised), str(raised))
        job = wan_job(preset="fast", loras=[{"id": "../user_a", "weight": 0.7}])
        _, _, raised = dispatch(job, fake_resolve=False)
        check("G[traversal] a user adapter named as a path is refused by name",
              raised is not None and "plain filename" in str(raised), str(raised))
        job = wan_job(preset="fast", loras=[{"id": "user_a", "weight": 99.0}])
        _, _, raised = dispatch(job, fake_resolve=False)
        check("G[strength 99] a strength outside the range is refused with the range named",
              raised is not None and "strength" in str(raised) and "outside" in str(raised), str(raised))
        job = wan_job(preset="fast", loras=[{"name": "user_a.safetensors", "strength": 0.25}])
        _, _, raised = dispatch(job, fake_resolve=False)
        attached = job.get("_attached_loras") or []
        check("G[IPC spelling] a user adapter in {name, strength} spelling attaches after the pair with its strength",
              raised is None and [e["name"] for e in attached] == names[:2] + ["user_a.safetensors"]
              and attached[-1]["strength"] == 0.25, json.dumps(attached))
    finally:
        engine_bridge.lora_dir = real_dir
        engine_bridge.set_pending_loras([])


def section_hygiene() -> None:
    print("\n== H  record hygiene")
    from app.engine import studio_presets as sp

    recipes_before = copy.deepcopy(sp.FAMILY_PRESETS)
    expansion = sp.expand_preset("wan22", "fast", {"steps": None, "cfg": None})
    attached = [{"name": "a.safetensors", "strength": 1.0, "path": "/secret/store/a.safetensors"},
                {"name": "b.safetensors", "strength": 0.5, "path": "/secret/store/b.safetensors"}]
    rec = sp.expansion_record("fast", expansion, attached)
    check("H[no path] the record's adapters are exactly {name, strength}: no store path reaches a receipt",
          all(set(e) == {"name", "strength"} for e in rec["loras"]) and "/secret" not in json.dumps(rec), json.dumps(rec["loras"]))
    check("H[json] the record is plain JSON data", json.loads(json.dumps(rec)) == rec)
    rec["loras"][0]["strength"] = 9.9
    expansion["loras"][0]["strength"] = 9.9
    check("H[recipe untouched] editing the record or the expansion does not reach back into the recipe table",
          sp.FAMILY_PRESETS == recipes_before)
    job = {"steps": 12, "cfg": 3.5}
    sp.expand_preset("wan22", "fast", job)
    check("H[pure] expand_preset does not mutate the job it reads", job == {"steps": 12, "cfg": 3.5})


def section_worker() -> None:
    print("\n== W  the worker seam (wiring, read from the source)")
    src = (BACKEND / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
    line = "engine_bridge.stamp_preset_record(result, job)"
    check("W[one seam] worker.run_job stamps the record on its result exactly once", src.count(line) == 1)
    i = src.index(line)
    check("W[after the result] the stamp sits after the core's result is in hand, behind the guard on a missing one, and no "
          "Python result is built any more",
          src.index("result = native", 0, i) < i and src.index("if native is None:", 0, i) < i
          and "self._real_generate_job(job, flag, family)" not in src)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-receipt", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    section_word()
    section_opinions()
    section_merged()
    section_hygiene()
    section_worker()
    failed = [r for r in results if not r["pass"]]
    print(f"\n[{len(results) - len(failed)} PASS / {len(failed)} FAIL]  ({time.time() - t0:.1f} s)")
    if not args.no_receipt:
        out = ROOT / "outputs" / "receipts" / f"{time.strftime('%Y%m%d-%H%M%S')}_preset_record_qa.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"receipt": "zethus.preset-record-qa/v1", "pass": len(results) - len(failed),
                                   "fail": len(failed), "results": results}, indent=2), encoding="utf-8")
        print(f"receipt: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
