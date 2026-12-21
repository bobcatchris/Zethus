"""Z-819 / Z-820: Probe for Worker Host-RAM Unstack, Fast-Routes Wiring, and Tier Profiles.

Pins the 4 core guarantees ordered by RULING 921 and RULING 922:
  (a) no host weight retention: every pre-stage asks the flush for the full policy (the hybrid flush
      policy that used to answer this went with the worker's pre-stages, 2026-12-20).
  (b) unstack_host_ram_before_core collects and empties the working set before
      ZethusCoreClient.connect, releases no pipeline (none is resident: the legacy generator
      and its cache are deleted) and names no memory manager (handoff 2026-12-20).
  (c) gpu_tier_for_vram(total_mb) maps:
      8192 -> '8GB', 12288 -> '12GB', 16384 -> '16GB', 24576 -> '24GB'.
  (d) byte_reduction 'w4' and gpu_tier pass through native_client._generate_spec.

Usage:
  python tools/ops/probe_z819_ram_unstack.py [--self-test]
"""

from __future__ import annotations

import argparse
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))


def test_section_a(eb_module=None, quiet=False) -> bool:
    """(a) no pre-stage retains host weights: each one asks the flush for the full policy (RULING 921/922).

    ``eb_module`` is the pre-stages' source as a stand-in (the self-test's mutant); None reads the tree's own."""
    if eb_module is None:
        from app.engine import engine_bridge, h3_hybrid

        source = Path(engine_bridge.__file__).read_text(encoding="utf-8") + Path(h3_hybrid.__file__).read_text(encoding="utf-8")
    else:
        source = str(eb_module)
    asked = re.findall(r"_flush_worker_vram\(note,\s*policy=(\"\w+\"|'\w+')\)", source)
    if len(asked) < 2 or set(asked) != {'"full"'} or "_hybrid_flush_policy" in source:
        if not quiet:
            print(f"  [FAIL] a pre-stage asks the flush for something other than the full policy, or a policy of its own survives: {asked}")
        return False
    if not quiet:
        print("  [PASS] (a) every pre-stage asks the flush for the full policy, and no pre-stage keeps a policy of its own")
    return True


def test_section_b(eb_module=None, quiet=False) -> bool:
    """(b) unstack_host_ram_before_core gcs and empties the working set, releases no pipeline, names no memory
    manager, and is placed before ZethusCoreClient.connect."""
    eb = eb_module
    if eb is None:
        from app.engine import engine_bridge as eb

    # Check function exists and callable
    if not hasattr(eb, "unstack_host_ram_before_core"):
        if not quiet:
            print("  [FAIL] unstack_host_ram_before_core missing in engine_bridge")
        return False

    # Check implementation calls the required functions
    fn_src = inspect.getsource(eb.unstack_host_ram_before_core)
    required_calls = [
        "gc.collect",
        "EmptyWorkingSet",
    ]
    for call in required_calls:
        if call not in fn_src:
            if not quiet:
                print(f"  [FAIL] unstack_host_ram_before_core missing call: {call}")
            return False
    # nothing Python maps a weight or holds a pipeline any more: the memory manager's view close and the pipeline release went
    # with the legacy generator (handoff 2026-12-20)
    for gone in ("safetensors2", "close_all", "mmgp", "PipelineCache"):
        if gone in fn_src:
            if not quiet:
                print(f"  [FAIL] unstack_host_ram_before_core still names the Python memory manager: {gone}")
            return False

    # Check dispatch_generate calls unstack before ZethusCoreClient.connect
    disp_src = inspect.getsource(eb._dispatch_generate if hasattr(eb, "_dispatch_generate") else eb.dispatch_generate)
    idx_unstack = disp_src.find("unstack_host_ram_before_core")
    idx_connect = disp_src.find("ZethusCoreClient.connect")
    if idx_unstack == -1 or idx_connect == -1 or idx_unstack >= idx_connect:
        if not quiet:
            print(f"  [FAIL] unstack ({idx_unstack}) must precede core connect ({idx_connect}) in dispatch_generate")
        return False

    if not quiet:
        print("  [PASS] (b) unstack_host_ram_before_core teardown verified and precedes ZethusCoreClient.connect")
    return True


def test_section_c(cfg_module=None, quiet=False) -> bool:
    """(c) gpu_tier_for_vram(total_mb) mapping:
    8192 -> '8GB', 12288 -> '12GB', 16384 -> '16GB', 24576 -> '24GB'."""
    cfg = cfg_module
    if cfg is None:
        from app import config as cfg

    mapping_cases = [
        (8192, "8GB"),
        (12288, "12GB"),
        (16384, "16GB"),
        (24576, "24GB"),
    ]
    for mb, expected_tier in mapping_cases:
        tier = cfg.gpu_tier_for_vram(mb)
        if tier != expected_tier:
            if not quiet:
                print(f"  [FAIL] gpu_tier_for_vram({mb}) = {tier!r}, expected {expected_tier!r}")
            return False

    if not quiet:
        print("  [PASS] (c) gpu_tier_for_vram mappings 8GB/12GB/16GB/24GB exact")
    return True


def test_section_d(nc_module=None, quiet=False) -> bool:
    """(d) byte_reduction 'w4' and gpu_tier pass through native_client._generate_spec."""
    nc = nc_module
    if nc is None:
        from app.engine.ipc import native_client as nc

    client = object.__new__(nc.ZethusCoreClient)
    sample_job = {
        "byte_reduction": "w4",
        "gpu_tier": "16GB",
        "cfg": 1.0,
        "denoising_strength": 1.0,
        "frames": 25,
        "camera_motion": "static",
    }
    spec = nc.ZethusCoreClient._generate_spec(client, sample_job)
    if spec.get("byte_reduction") != "w4":
        if not quiet:
            print(f"  [FAIL] spec byte_reduction is {spec.get('byte_reduction')!r}, expected 'w4'")
        return False
    if spec.get("gpu_tier") != "16GB":
        if not quiet:
            print(f"  [FAIL] spec gpu_tier is {spec.get('gpu_tier')!r}, expected '16GB'")
        return False

    # Check default omission
    default_job = {
        "cfg": 1.0,
        "denoising_strength": 1.0,
        "frames": 25,
        "camera_motion": "static",
    }
    default_spec = nc.ZethusCoreClient._generate_spec(client, default_job)
    if "byte_reduction" in default_spec:
        if not quiet:
            print(f"  [FAIL] default spec must omit byte_reduction, got {default_spec.get('byte_reduction')!r}")
        return False

    if not quiet:
        print("  [PASS] (d) byte_reduction 'w4' and gpu_tier pass through native_client._generate_spec")
    return True


def test_section_e(stage_sim=None, quiet=False) -> bool:
    """(e) Strict per-stage host-RAM unloading and accounting: peak dip <= 8.0 GB bar."""
    import importlib.util
    probe_path = ROOT / "tools" / "ops" / "probe_z819_per_stage_unload.py"
    spec = importlib.util.spec_from_file_location("probe_z819_per_stage_unload", probe_path)
    if spec is None or spec.loader is None:
        return False
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.test_per_stage_accounting(stage_sim=stage_sim, quiet=quiet)


def run_probe(quiet=False) -> bool:
    """Run normal probe across sections a, b, c, d, e."""
    ok_a = test_section_a(quiet=quiet)
    ok_b = test_section_b(quiet=quiet)
    ok_c = test_section_c(quiet=quiet)
    ok_d = test_section_d(quiet=quiet)
    ok_e = test_section_e(quiet=quiet)
    return ok_a and ok_b and ok_c and ok_d and ok_e


def self_test() -> int:
    """Run self-test with normal pass and 6 required mutants turning RED."""
    print("=== probe_z819_ram_unstack: self-test starting ===")
    normal_ok = run_probe(quiet=False)
    if not normal_ok:
        print("SELF-TEST FAILED: normal probe did not pass cleanly")
        return 1

    print("\n--- Running 6 Mutants: each must turn RED ---")
    failures: list[str] = []

    # Mutant 1: a pre-stage asks the flush for 'demote' (host weights kept for the next job of the same family)
    mutant_source_a = 'staged["flush"] = engine_bridge._flush_worker_vram(note, policy="full")\n' \
                      'facts = flush(note) if flush is not None else _flush_worker_vram(note, policy="demote")\n'
    red_a = not test_section_a(eb_module=mutant_source_a, quiet=True)
    print(f"  {'PASS' if red_a else 'FAIL'} [MUTANT 1] a pre-stage asking the flush for 'demote' caught RED: {red_a}")
    if not red_a:
        failures.append("Mutant 1 not caught")

    # Mutant 2: unstack_host_ram_before_core omits EmptyWorkingSet
    class MutantEbB:
        @staticmethod
        def unstack_host_ram_before_core():
            # Missing EmptyWorkingSet
            return {"pipelines_released": 0, "gc.collect": True}

        @staticmethod
        def _dispatch_generate():
            pass

    red_b = not test_section_b(eb_module=MutantEbB, quiet=True)
    print(f"  {'PASS' if red_b else 'FAIL'} [MUTANT 2] unstack omitting EmptyWorkingSet caught RED: {red_b}")
    if not red_b:
        failures.append("Mutant 2 not caught")

    # Mutant 2b: unstack_host_ram_before_core closes the memory manager's views again
    class MutantEbB2:
        @staticmethod
        def unstack_host_ram_before_core():
            from engine.mmgp import safetensors2    # never executed: the pin reads the source
            safetensors2.close_all()
            "gc.collect"          # the words the pin requires; bare names would fail the undefined-name gate
            "EmptyWorkingSet"

        @staticmethod
        def _dispatch_generate():
            unstack = "unstack_host_ram_before_core()"
            client = "ZethusCoreClient.connect()"
            return unstack + client

    red_b2 = not test_section_b(eb_module=MutantEbB2, quiet=True)
    print(f"  {'PASS' if red_b2 else 'FAIL'} [MUTANT 2b] unstack closing the memory manager's views caught RED: {red_b2}")
    if not red_b2:
        failures.append("Mutant 2b not caught")

    # Mutant 3: gpu_tier_for_vram maps 16384 to '24GB' instead of '16GB'
    class MutantCfgC:
        @staticmethod
        def gpu_tier_for_vram(total_mb):
            if total_mb >= 16000:
                return "24GB"  # Bad tier threshold
            return "8GB"

    red_c = not test_section_c(cfg_module=MutantCfgC, quiet=True)
    print(f"  {'PASS' if red_c else 'FAIL'} [MUTANT 3] incorrect gpu_tier_for_vram mapping caught RED: {red_c}")
    if not red_c:
        failures.append("Mutant 3 not caught")

    # Mutant 4: _generate_spec drops byte_reduction
    class MutantNcD:
        class ZethusCoreClient:
            def _generate_spec(self, job):
                # Drops byte_reduction
                return {"gpu_tier": job.get("gpu_tier")}

    red_d = not test_section_d(nc_module=MutantNcD, quiet=True)
    print(f"  {'PASS' if red_d else 'FAIL'} [MUTANT 4] _generate_spec dropping byte_reduction caught RED: {red_d}")
    if not red_d:
        failures.append("Mutant 4 not caught")

    # Mutant 5: host-RAM dip exceeds 8.0 GB bar (14.5 GB)
    mutant_sim_5 = [{"stage": "text_encoder", "alloc_gb": 14.5, "unmapped_before_next": True}]
    red_e = not test_section_e(stage_sim=mutant_sim_5, quiet=True)
    print(f"  {'PASS' if red_e else 'FAIL'} [MUTANT 5] host-RAM dip > 8.0 GB caught RED: {red_e}")
    if not red_e:
        failures.append("Mutant 5 not caught")

    if failures:
        print(f"\nSELF-TEST FAILED: {failures}")
        return 1

    print("\nself-test: all caught, 5/5 mutants RED, normal probe GREEN")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe for Z-819/Z-820 host-RAM unstack and tier profiles")
    parser.add_argument("--self-test", action="store_true", help="Run internal self-test with 4 mutants")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    ok = run_probe(quiet=False)
    if ok:
        print("PROBE RESULT: PASS")
        return 0
    else:
        print("PROBE RESULT: FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
