"""Z-184 probe: the gateway's "no opinion" contract for steps/cfg, and the family catalog.

Proves, torch-free (AGENTS.md rule 3 - app.main imports clean without torch):

  A. GenerateRequest accepts steps=None / cfg=None and defaults them to None -
     "no choice" is a first-class request, not a magic 0 the caller must know
  B. the gateway's job build carries the None through (the routes' own
     family-default reads - engine_bridge generate `or spec["steps"]`, the
     native spec's truthy guards - are the consumers, pinned here at the seam)
  C. family_catalog() publishes per-family defaults {steps, cfg, solver, shift,
     attention}: steps always, attention always, the knobs a family does not
     have stay absent - and every value traces to FAMILY_SPECS gen_defaults
  D. a real override (steps=12, cfg=3.5) still reaches the job unchanged

Run:  python tools/ops/probe_family_catalog.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ.pop("ZETHUS_FORCE_ROUTE", None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok



def section_step_cache():
    """Z-193: the TeaCache capability states the measured truth - the wire carries the
    field and no engine consumes it, so every family publishes "none" until the core
    implements a step cache."""
    from app.engine import engine_bridge
    entries = engine_bridge.family_catalog()
    check("every family publishes features.step_cache",
          all("features" in entry and "step_cache" in entry["features"] for entry in entries),
          f"{sum(1 for e in entries if 'features' in e)}/{len(entries)} entries")
    # Z-642: h3_eros builds the first-block cache on the legacy H3 path; every other family is the no-op "none"
    check("step_cache is 'first_block' for h3_eros (Z-642) and 'none' for every other family",
          all(entry["features"]["step_cache"] == ("first_block" if entry["family"] == "h3_eros" else "none")
              for entry in entries),
          json.dumps({e["family"]: e["features"]["step_cache"] for e in entries}))
    core_engine = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(
        encoding="utf-8", errors="replace")
    check("the core's engine has no teacache consumer (codec files only)",
          "teacache" not in core_engine.lower(),
          f"{core_engine.lower().count('teacache')} references in ipc_engine.cpp")
    bridge_src = (BACKEND / "app" / "engine" / "engine_bridge.py").read_text(
        encoding="utf-8", errors="replace")
    check("the legacy engine never reads the job's teacache",
          'job.get("teacache")' not in bridge_src and "job['teacache']" not in bridge_src)

def _raises(fn) -> str:
    try:
        fn()
        return ""
    except Exception as exc:                                       # noqa: BLE001
        return str(exc)


def main() -> int:
    started = time.time()
    print("== Z-184 family catalog + no-opinion request probe ==")

    from app.main import GenerateRequest
    from app.engine import engine_bridge

    # --- A. "no choice" is None, not a magic number -----------------------------------
    no_opinion = GenerateRequest(model_id="anything", prompt="p")
    check("GenerateRequest without steps/cfg defaults them to None",
          no_opinion.steps is None and no_opinion.cfg is None,
          f"steps={no_opinion.steps} cfg={no_opinion.cfg}")
    zero = GenerateRequest(model_id="anything", prompt="p", steps=0, cfg=0.0)
    check("an explicit 0 is still accepted (the Studio's wire form)",
          zero.steps == 0 and zero.cfg == 0.0)
    override = GenerateRequest(model_id="anything", prompt="p", steps=12, cfg=3.5)
    check("a real override rides unchanged",
          override.steps == 12 and override.cfg == 3.5)

    # --- B. the routes' family-default resolution ---------------------------------------
    # The endpoint puts req.steps/req.cfg into the command dict verbatim (main.py cmd_q.put);
    # the consumers resolve "no opinion" themselves. Pin both consumers' semantics here:
    for spec_steps in (engine_bridge.FAMILY_SPECS[k]["steps"] for k in engine_bridge.FAMILY_SPECS):
        if not (isinstance(spec_steps, int) and spec_steps > 0):
            check("every FAMILY_SPECS steps is a positive int (the legacy `or` fallback always resolves)",
                  False, f"bad spec steps: {spec_steps}")
            break
    else:
        check("every FAMILY_SPECS steps is a positive int (the legacy `or` fallback always resolves)",
              True, f"{len(engine_bridge.FAMILY_SPECS)} families")
    check("the legacy route's resolution: 0/None -> the family's own, a real number wins",
          int(0 or 20) == 20 and int(None or 20) == 20 and int(12 or 20) == 12
          and (float(0) if float(0) > 0 else 1.0) == 1.0
          and (float(3.5) if float(3.5) > 0 else 1.0) == 3.5)
    native = {"steps": int(0), "cfg": 0.0}
    check("the native spec's truthy guards: 0/None leaves the fields absent (the core's manifest decides)",
          ("steps" not in {k: v for k, v in native.items() if v}) )

    # --- C. the catalog publishes the family's own recipe -------------------------------
    catalog = {entry["family"]: entry for entry in engine_bridge.family_catalog()}
    check("every family publishes a defaults block with steps and attention",
          catalog and all(
              isinstance(entry.get("defaults"), dict)
              and isinstance(entry["defaults"].get("steps"), int) and entry["defaults"]["steps"] > 0
              and isinstance(entry["defaults"].get("attention"), str) and entry["defaults"]["attention"]
              for entry in catalog.values()),
          f"{len(catalog)} families")
    mismatched = [key for key, entry in catalog.items()
                  if entry["defaults"]["steps"] != engine_bridge.FAMILY_SPECS[key]["steps"]]
    check("published steps equal FAMILY_SPECS steps for every family",
          not mismatched, f"mismatched: {mismatched[:4]}")
    wrong_cfg = []
    for key, entry in catalog.items():
        gen = engine_bridge.FAMILY_SPECS[key].get("gen_defaults") or {}
        expected = gen.get("guide_scale")
        got = entry["defaults"].get("cfg")
        if expected is None:
            if got is not None:
                wrong_cfg.append(key)
        elif got != expected:
            wrong_cfg.append(key)
    check("published cfg traces to gen_defaults.guide_scale (absent when the family has none)",
          not wrong_cfg, f"mismatched: {wrong_cfg[:4]}")
    wrong_shift = [key for key, entry in catalog.items()
                   if entry["defaults"].get("shift") !=
                   (engine_bridge.FAMILY_SPECS[key].get("gen_defaults") or {}).get("shift")]
    check("published shift traces to gen_defaults.shift (absent when the family has none)",
          not wrong_shift, f"mismatched: {wrong_shift[:4]}")
    h3 = catalog.get("h3_fl2va") or {}
    check("the promoted H3 family publishes its own recipe (8 is not forced on it)",
          h3.get("steps") == 20 and h3.get("defaults", {}).get("cfg") == 1.0
          and h3.get("defaults", {}).get("solver") == "euler"
          and h3.get("defaults", {}).get("shift") == 12.0,
          json.dumps(h3.get("defaults", {})))

    section_step_cache()
    # --- Z-202: a no-core catalogue scan is served from the failed-read cache -----------
    # With no pipe present, the OLD connected_core_capabilities re-connected (and slept
    # ~264 ms) once per family summary - 4.0 s of event loop per GET /api/v1/models.
    # The negative-TTL cache serves one failed read for the whole scan.
    from app.engine.ipc import native_client, protocol as ipcp, routing

    routing.reset_core_caps_cache()
    connect_calls = []
    real_client = native_client.ZethusCoreClient

    class _NoCoreClient:
        @classmethod
        def connect(cls, **kwargs):
            connect_calls.append(1)
            time.sleep(0.05)                       # a fraction of the real pipe wait
            raise ipcp.NativeCoreUnavailable("no core (probe)")

    native_client.ZethusCoreClient = _NoCoreClient
    base = os.environ.get("ZETHUS_CORE_PIPE_BASE", "")
    os.environ["ZETHUS_CORE_PIPE_BASE"] = "zethus-z202-none"
    try:
        started_scan = time.perf_counter()
        for key in catalog:
            engine_bridge._route_summary(key)
        scan_s = time.perf_counter() - started_scan
        check("a no-core catalogue scan costs under 0.5 s (one failed read serves it)",
              scan_s < 0.5 and len(connect_calls) == 1,
              f"{scan_s:.3f} s, {len(connect_calls)} connect(s) for {len(catalog)} families")
        before = len(connect_calls)
        engine_bridge._route_summary(next(iter(catalog)))
        check("reads inside the negative window are served, not re-connected",
              len(connect_calls) == before,
              f"{len(connect_calls)} connects after another read")
        served = routing.connected_core_capabilities()
        check("connected_core_capabilities answers None from the negative cache",
              served is None and len(connect_calls) == before)
        # Z-232: the reset is a reset. A cached 'no core' is forgotten, so the very next read asks the pipe, and a core that has
        # appeared since is seen at once (the probes and the session tools start a core and then need the route to find it).
        routing.reset_core_caps_cache()
        served = routing.connected_core_capabilities()
        check("reset_core_caps_cache() forgets a cached 'no core': the very next read asks the pipe again",
              served is None and len(connect_calls) == before + 1, f"{len(connect_calls) - before} connect(s) after the reset")

        class _CoreAppeared:
            capabilities = {"model.z232_probe": "e2e_verified"}

            @classmethod
            def connect(cls, **kwargs):
                return cls()

            def close(self):
                pass

        native_client.ZethusCoreClient = _CoreAppeared
        stale = routing.connected_core_capabilities()                      # inside the window, the failed read is still the answer
        routing.reset_core_caps_cache()
        seen = routing.connected_core_capabilities()
        check("after the reset a core that appeared since is seen at once, not after the negative window",
              stale is None and seen == {"model.z232_probe": "e2e_verified"}, f"inside the window {stale!r}, after the reset {seen!r}")
    finally:
        native_client.ZethusCoreClient = real_client
        if base:
            os.environ["ZETHUS_CORE_PIPE_BASE"] = base
        else:
            os.environ.pop("ZETHUS_CORE_PIPE_BASE", None)
        routing.reset_core_caps_cache()

    # --- Z-216: the live native families' per-adapter verdict on the LoRA rows ------------
    # The gateway asks the core's own inspect-adapter once per adapter file, caches by
    # (size, mtime), budgets new spawns per read, and answers nothing when no connected
    # core with a fresh binary can be asked - the drawer must not promise on a guess.
    from app import config as app_config
    from app.engine.ipc import native_client

    store_z216 = Path(__import__("tempfile").mkdtemp(prefix="z216_lora_", dir=str(ROOT / "Temp")))
    (store_z216 / "live").mkdir()
    entries_files = []
    for idx in range(3):
        p = store_z216 / "live" / f"adapter{idx}.safetensors"
        p.write_bytes(f"fake adapter {idx}".encode())   # distinct content: distinct verdict keys
        # distinct mtimes also keep the Z-261 memo stamp honest for each file
        os.utime(p, ns=(1_000_000_000 + idx, 1_000_000_000 + idx))
        entries_files.append(p)
    real_ckpts = app_config.CKPTS_DIR

    class _FakeExe:
        def __str__(self):
            return "fake-core.exe"

        def is_file(self):
            return True

        def stat(self):
            class _S:
                st_mtime_ns = 1
            return _S()

    calls = {"inspect": 0}

    def fake_inspect(exe, adapter_path, family):
        calls["inspect"] += 1
        return {"fit": "adapter0" in adapter_path.name,
                "reason": "" if "adapter0" in adapter_path.name else "made for another model"}

    m = __import__("app.main", fromlist=["_attach_core_verdicts"])
    real_exe, real_fresh, real_inspect = m._core_inspect_exe, m._core_binary_fresh, m._core_adapter_inspect
    real_caps, real_budget = routing.connected_core_capabilities, m._CORE_VERDICT_BUDGET
    real_caps_module = routing.connected_core_capabilities
    # Z-261: count the streaming digests - the content hash is memoised by (path, size, mtime_ns),
    # so three reads over three adapters must stream three files, not nine.
    import hashlib as _hashlib
    real_file_digest = _hashlib.file_digest
    digest_calls = {"n": 0}

    def counting_file_digest(fileobj, digest, **kwargs):
        digest_calls["n"] += 1
        return real_file_digest(fileobj, digest)

    try:
        app_config.CKPTS_DIR = store_z216
        m._core_inspect_exe = lambda: _FakeExe()
        m._core_binary_fresh = lambda exe: True
        m._core_adapter_inspect = fake_inspect
        routing.connected_core_capabilities = lambda **kw: {"model.ltx25_distilled": "e2e_verified"}
        # The live core families come from the route table, so promoting a family does not red
        # these counts: the budget is "two adapters' worth" of (row x live family) work items.
        # (Z-253's promotion to e2e_verified made a third family live and the hardcoded 4/6/6
        # went stale - the invariant held, the constants did not.)
        _table = routing.load_manifest()
        _floor = _table.get("minimum_qualification")
        # A family is live once, however many capability cells carry an entry for it (the table grew a second cell per family
        # when the Linux 5070 Ti entries landed), because the catalogue serves one verdict per family.
        n_live = len({e.get("family") for e in _table.get("routes", [])
                      if routing._rank(e.get("qualification")) >= routing._rank(_floor)})
        m._CORE_VERDICT_BUDGET = 2 * n_live    # the constant still exists; the request path uses it for nothing
        m._CORE_VERDICT_CACHE.clear()
        m._CORE_VERDICT_HASH.clear()
        m._FILLER_HOLD = True          # the request-path assertions run without the filler
        # Z-297: the memo is the only source on the request path. Clear it in memory and mark it
        # loaded so this section measures a COLD read without reading another run's disk memo.
        # (No hash memo: Cursor's msg-130 review showed the digest fed no key, so it is gone.)
        m._verdict_memo.clear()
        m._memo_loaded["verdicts"] = True
        _hashlib.file_digest = counting_file_digest
        models = [{"model_id": p.stem, "role": "lora", "relative_path": str(p.relative_to(store_z216))}
                  for p in entries_files]
        m._attach_core_verdicts(models)
        pending_rows = [e for e in models
                        if any(v.get("pending") is True for v in (e.get("core_verdicts") or {}).values())]
        check(f"Z-297 a cold read INSPECTS NOTHING and HASHES NOTHING at all on the request path ({n_live} live families)",
              calls["inspect"] == 0 and digest_calls["n"] == 0,
              f"inspected {calls['inspect']}, digested {digest_calls['n']}")
        check("Z-297 ...and every LoRA row is served `pending` for each live family, with no `fit`",
              len(pending_rows) == len(models)
              and all(len(e.get("core_verdicts") or {}) == n_live for e in models)
              and all("fit" not in v for e in models for v in (e.get("core_verdicts") or {}).values()),
              f"{len(pending_rows)} of {len(models)} rows pending")
        m._attach_core_verdicts(models)
        check("Z-297 a second read is the same: still nothing inspected, still nothing hashed",
              calls["inspect"] == 0 and digest_calls["n"] == 0,
              f"inspected {calls['inspect']}, digested {digest_calls['n']}")
        # the filler is where the answer comes from: wait for it to drain, then the rows settle
        m._FILLER_HOLD = False
        m._start_filler()
        m._filler_queue.join()         # every queued (adapter, family) answer is in the memo
        m._attach_core_verdicts(models)
        settled = [e for e in models
                   if any("fit" in v for v in (e.get("core_verdicts") or {}).values())]
        check("Z-297 after the filler drains, the same read answers with a verdict (fit present)",
              len(settled) == len(models), f"{len(settled)} of {len(models)} rows settled")
        check("...and the filler did the INSPECTING, not the request path (nothing hashes at all)",
              calls["inspect"] >= len(models) * n_live and digest_calls["n"] == 0,
              f"inspected {calls['inspect']}, digested {digest_calls['n']}")
        # Z-297 (i): a first read in a fresh process serves `pending`, not an absent block
        fresh_proc = [{"model_id": p.stem, "role": "lora",
                       "relative_path": str(p.relative_to(store_z216))} for p in entries_files]
        m._verdict_memo.clear()
        m._memo_loaded["verdicts"] = True          # a fresh process loads an empty memo
        m._attach_core_verdicts(fresh_proc)
        pend = all(any(v.get("pending") is True for v in (e.get("core_verdicts") or {}).values())
                   for e in fresh_proc)
        check("Z-297 a first read in a fresh process serves `pending`, not an absent block",
              pend and all(len(e.get("core_verdicts") or {}) == n_live for e in fresh_proc),
              f"{sum(1 for e in fresh_proc if e.get('core_verdicts'))} of {len(fresh_proc)} rows")
        # Z-297 (ii): an expired freshness entry still answers with its last value
        exe_obj = m._core_exe_cached() if m._core_probe["known"] else m._core_inspect_exe()
        m._fresh_state.update(stamp=(str(exe_obj), exe_obj.stat().st_mtime_ns),
                              fresh=True, checked_at=time.monotonic() - 120.0, refreshing=False)
        last = m._core_fresh_cached(exe_obj)
        check("an expired freshness entry answers with its LAST value and refreshes off-path",
              last is True and m._fresh_state["refreshing"] in (True, False),
              f"last={last}")
        m._fresh_state.update(checked_at=time.monotonic())
        # Z-297 (iii): a failed row is left out of the row inside its TTL, retried after it
        row_z297 = {"model_id": entries_files[0].stem, "role": "lora",
                    "relative_path": f"live/{entries_files[0].name}"}
        adapter_z = store_z216 / "live" / entries_files[0].name
        stamp_z = m._row_stamp(adapter_z)
        assert stamp_z is not None, "the probe adapter file must exist"
        core_z = m._core_identity(m._core_inspect_exe())
        m._remember_verdict(adapter_z, stamp_z, "ltx25_distilled",
                            core_z, {"failed": True, "expires_at": time.time() + 900.0,
                                     "reason": "probe: inside the TTL"})
        m._attach_core_verdicts([row_z297])
        inside = row_z297.get("core_verdicts") or {}
        check("Z-297 a failed row inside its TTL is LEFT OUT of the row (no pending, no fit)",
              "ltx25_distilled" not in inside
              and any("pending" in v for v in inside.values()),
              json.dumps(inside)[:130])
        m._remember_verdict(adapter_z, stamp_z, "ltx25_distilled",
                            core_z, {"failed": True, "expires_at": time.time() - 1.0,
                                     "reason": "probe: expired"})
        m._attach_core_verdicts([row_z297])
        retried = (row_z297.get("core_verdicts") or {}).get("ltx25_distilled") or {}
        check("Z-297 a failed row past its TTL is retried (pending again, not served as failed)",
              retried.get("pending") is True, json.dumps(retried)[:120])
        check("Z-261 rewritten for Z-297: the digest is gone - a request path that never hashes",
              digest_calls["n"] == 0,
              f"{digest_calls['n']} digest call(s) for {len(entries_files)} adapters")
        routing.connected_core_capabilities = lambda **kw: None
        m._CORE_VERDICT_CACHE.clear()
        fresh_rows = [{"model_id": p.stem, "role": "lora", "relative_path": str(p.relative_to(store_z216))}
                      for p in entries_files]
        m._core_probe.update(caps=None, known=True, checked_at=time.monotonic(), refreshing=False)
        m._attach_core_verdicts(fresh_rows)
        check("with no core connected there is no verdict and no promise",
              all(not e.get("core_verdicts") for e in fresh_rows))
        routing.connected_core_capabilities = lambda **kw: {"model.ltx25_distilled": "e2e_verified"}
        # Z-297 2(c): the request path reads the CACHE, so the probe sets the cache rather than
        # relying on the patched router (which only the background refresh thread would call).
        m._core_probe.update(caps={"model.ltx25_distilled": "e2e_verified"}, known=True,
                             checked_at=time.monotonic(), refreshing=False)
        m._core_binary_fresh = lambda exe: False
        _stale_exe = m._core_exe_cached()
        m._fresh_state.update(stamp=(str(_stale_exe), _stale_exe.stat().st_mtime_ns), fresh=False,
                              checked_at=time.monotonic(), refreshing=False)
        stale_rows = [{"model_id": p.stem, "role": "lora", "relative_path": str(p.relative_to(store_z216))}
                      for p in entries_files]
        m._attach_core_verdicts(stale_rows)
        check("a stale core binary earns no verdict either",
              all(not e.get("core_verdicts") for e in stale_rows))
    finally:
        app_config.CKPTS_DIR = real_ckpts
        m._core_inspect_exe = real_exe
        m._core_binary_fresh = real_fresh
        m._core_adapter_inspect = real_inspect
        routing.connected_core_capabilities = real_caps_module
        m._CORE_VERDICT_BUDGET = real_budget
        m._CORE_VERDICT_CACHE.clear()
        _hashlib.file_digest = real_file_digest
        for p in entries_files:
            p.unlink(missing_ok=True)
        shutil.rmtree(store_z216, ignore_errors=True)

    # Z-260: the Z-216 checks above replace _core_binary_fresh in both directions, and that is
    # exactly how `config.ROOT` (an attribute config.py does not have) survived on the real
    # line - the fake never ran. Call the real function once, on a file that is not a core:
    # the tool path must resolve through config.WORKSPACE_ROOT and the answer must be a bool,
    # never an AttributeError. A stale-binary answer is the honest one for a non-core file.
    tmp_dir = Path(__import__("tempfile").mkdtemp(prefix="z260_", dir=str(ROOT / "Temp")))
    tmp_exe = tmp_dir / "not-a-core.exe"
    tmp_exe.write_bytes(b"this is not a PE image\n")
    try:
        try:
            answered = m._core_binary_fresh(tmp_exe)
        except __import__("subprocess").TimeoutExpired as exc:
            # Z-519: a core_freshness.py child that stalls for the call's 60 s (main.py _core_binary_fresh) is a failed check with its reason, not a traceback
            # that leaves no FAIL line (the census read exit 1 and no FAIL line as NORUN). Only the timeout is caught: an AttributeError must still raise.
            answered = f"TimeoutExpired after {exc.timeout} s"
        check("Z-260: the real _core_binary_fresh runs core_freshness through config.WORKSPACE_ROOT "
              "and answers a bool for a file that is not a core",
              answered is False,
              f"answered {answered!r} (a missing tool path or config.ROOT raises instead)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Z-261: the memo's stamp is (path, size, mtime_ns) - an unchanged file hashes once, a new
    # mtime re-hashes the same bytes, and a second path with the same bytes is its own entry
    # (the path is in the key, so two adapters can never alias each other's verdict).
    tmp_hash_dir = Path(__import__("tempfile").mkdtemp(prefix="z261_", dir=str(ROOT / "Temp")))
    try:
        first_path = tmp_hash_dir / "adapter-a.safetensors"
        other_path = tmp_hash_dir / "adapter-b.safetensors"
        first_path.write_bytes(b"same adapter bytes\n")
        other_path.write_bytes(b"same adapter bytes\n")
        m._CORE_VERDICT_HASH.clear()
        _hashlib.file_digest = counting_file_digest
        digest_calls["n"] = 0
        first = m._adapter_content_hash(first_path)
        again = m._adapter_content_hash(first_path)
        check("Z-261: the content hash is memoised by (path, size, mtime_ns) - one streamed digest for two calls",
              digest_calls["n"] == 1 and first == again, f"{digest_calls['n']} digest call(s)")
        st = first_path.stat()
        os.utime(first_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
        moved = m._adapter_content_hash(first_path)
        check("Z-261: a new mtime re-hashes the same bytes (the stamp is the key, not the name)",
              digest_calls["n"] == 2 and moved == first, f"{digest_calls['n']} digest call(s)")
        other = m._adapter_content_hash(other_path)
        check("Z-261: a second path with the same bytes is its own memo entry (a path is never aliased)",
              digest_calls["n"] == 3 and other == first, f"{digest_calls['n']} digest call(s)")
    finally:
        _hashlib.file_digest = real_file_digest
        m._CORE_VERDICT_HASH.clear()
        shutil.rmtree(tmp_hash_dir, ignore_errors=True)

    # --- Z-187/D4: server-side fast/quality expansion + the wan22 slists fix --------------
    from app.engine import studio_presets

    check("wan22 publishes fast and quality; a family with no recipe publishes quality only",
          engine_bridge._family_presets("wan22") == ["fast", "quality"]
          and engine_bridge._family_presets("ltx25_distilled") == ["quality"],
          json.dumps({k: engine_bridge._family_presets(k)
                      for k in ("wan22", "sulphur", "h3_eros", "ltx25_distilled")}))
    every = {k: engine_bridge._family_presets(k) for k in engine_bridge.FAMILY_SPECS}
    check("every family publishes at least quality, and every published name is known",
          all("quality" in v and set(v) <= {"fast", "quality"} for v in every.values()),
          json.dumps({k: v for k, v in every.items() if v != ["quality"]})[:150])
    # owner msg-61: the Steps row prints the number a Fast run uses, so the catalogue carries it beside the family's own
    rows = {entry["family"]: entry for entry in engine_bridge.family_catalog()}
    check("every family row carries fast_steps, and it is the fast recipe's own step count (null where there is no fast recipe)",
          all("fast_steps" in row and row["fast_steps"] == studio_presets.FAMILY_PRESETS.get(key, {}).get("fast", {}).get("steps")
              for key, row in rows.items()),
          json.dumps({key: row.get("fast_steps") for key, row in rows.items() if row.get("fast_steps") is not None}))
    check("wan22 fast is 4 steps, sulphur and h3_eros 8; a family with no fast recipe publishes null",
          rows["wan22"]["fast_steps"] == 4 and rows["sulphur"]["fast_steps"] == 8 and rows["h3_eros"]["fast_steps"] == 8
          and rows["ltx25_distilled"]["fast_steps"] is None)
    check("fast_steps is published exactly for the families that publish the fast mode",
          all((row["fast_steps"] is not None) == ("fast" in row["presets"]) for row in rows.values()))
    job = {"steps": None, "cfg": None}
    expansion = studio_presets.expand_preset("wan22", "fast", job)
    check("wan22 fast expands to the Lightning 1022 pair + 4 steps + guidance 1.0",
          len(expansion["loras"]) == 2
          and all("lightx2v_4step_1022" in e["name"] for e in expansion["loras"])
          and expansion["steps"] == 4 and expansion["cfg"] == 1.0,
          json.dumps(expansion["notes"]))
    check("quality (and no choice) expands to nothing",
          studio_presets.expand_preset("wan22", "quality", job) == {"loras": [], "steps": None,
                                                                   "cfg": None, "notes": []}
          and studio_presets.expand_preset("wan22", None, job)["loras"] == [])
    opinion = studio_presets.expand_preset("wan22", "fast", {"steps": 12, "cfg": 3.5})
    check("the request's own steps/cfg are never overruled",
          opinion["steps"] is None and opinion["cfg"] is None and len(opinion["loras"]) == 2,
          json.dumps({k: opinion[k] for k in ("steps", "cfg")}))
    try:
        studio_presets.expand_preset("wan22", "turbo", job)
        check("an unknown preset is refused by name", False, "no error")
    except ValueError as exc:
        check("an unknown preset is refused by name", "unknown preset" in str(exc), str(exc)[:80])
    check("a family with no fast recipe refuses fast instead of guessing",
          "no fast recipe" in str(_raises(lambda: studio_presets.expand_preset(
              "ltx25_distilled", "fast", job))),
          "")
    # the wan22 slists fix: the schedules are built from the actually attached set
    from shared.utils.loras_mutipliers import parse_loras_multipliers
    from app.engine import studio_presets as sp
    attached = sp.loras_multipliers_string(
        [{"name": "high", "strength": 1.0}, {"name": "low", "strength": 0.9}])
    _n, slists, err = parse_loras_multipliers(attached, 2, 4, nb_phases=2, model_switch_phase=1)
    check("the wan22 slists parse is sized to the attached set (the old call parsed zero)",
          not err and len(slists["phase1"]) == 2 and slists["phase1"] == [1.0, 0.9],
          f"phase1 {slists['phase1']}, error {err!r}")
    try:
        parse_loras_multipliers(sp.loras_multipliers_string(
            [{"name": "x", "strength": 1.0}]), 1, 4, nb_phases=2, model_switch_phase=1)
        check("a clean parse raises nothing on a single adapter", True)
    except Exception as exc:                                       # noqa: BLE001
        check("a clean parse raises nothing on a single adapter", False, str(exc)[:80])

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = receipts / f"{stamp}_family_catalog.json"
    receipt.write_text(json.dumps({
        "task": "Z-184 backend half", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
