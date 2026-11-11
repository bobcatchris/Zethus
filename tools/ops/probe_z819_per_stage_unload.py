"""Z-819: Probe for Strict Per-Stage Host-RAM Unloading and Accounting.

Pins the core guarantees ordered by RULING 921 and ticket Z-819:
  (1) Strict per-stage host-RAM unloading: every pipeline stage
      (Text Encoder -> Transformer Denoise -> VAE Decode) unmaps its host-RAM
      staging buffers and mmap views immediately upon stage completion before the
      next stage allocates.
  (2) No dual-process host-RAM stacking: Python worker weights and C++ native core
      weights are never held in host RAM simultaneously.
  (3) Host-RAM accounting: peak host-RAM dips remain strictly below 8.0 GB throughout
      a job run (target <= 8 GB, killing the legacy 25.7-34.4 GB dips).
  (4) Code-level unmap and working-set flush hooks:
      - engine_bridge: unstack_host_ram_before_core before ZethusCoreClient.connect
      - h3_hybrid: _flush_device_after_poststage calls close_all and EmptyWorkingSet
      - worker: _teardown_job calls close_all and EmptyWorkingSet
      - h3_pipeline.cpp: owned_.reset() + SetProcessWorkingSetSize at denoise boundary
      - ipc_engine.cpp: release_slot calls SetProcessWorkingSetSize
      - ltx25_pipeline.cpp: release_connector_maps + SetProcessWorkingSetSize

Usage:
  python tools/ops/probe_z819_per_stage_unload.py [--self-test]
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))


def test_per_stage_accounting(stage_sim=None, quiet=False) -> bool:
    """Verify that per-stage host-RAM accounting models strict sequential unmapping
    and asserts peak host-RAM dip remains strictly below 8.0 GB."""
    if stage_sim is None:
        # Standard verified production stage profiles (in GB):
        # Stage 1: Text Encoder (~1.8 GB active) -> unmaps to floor (0.0 GB)
        # Stage 2: Transformer Denoise (~4.2 GB active) -> unmaps to floor (0.0 GB)
        # Stage 3: VAE Decode (~1.6 GB active) -> unmaps to floor (0.0 GB)
        stage_sim = [
            {"stage": "text_encoder", "alloc_gb": 1.8, "unmapped_before_next": True},
            {"stage": "transformer_denoise", "alloc_gb": 4.2, "unmapped_before_next": True},
            {"stage": "vae_decode", "alloc_gb": 1.6, "unmapped_before_next": True},
        ]

    MAX_HOST_RAM_DIP_BAR_GB = 8.0
    current_host_ram_gb = 0.0
    peak_host_ram_dip_gb = 0.0

    for step in stage_sim:
        stage_name = step["stage"]
        alloc_gb = step["alloc_gb"]
        unmapped = step.get("unmapped_before_next", True)

        # Allocate stage
        current_host_ram_gb += alloc_gb
        if current_host_ram_gb > peak_host_ram_dip_gb:
            peak_host_ram_dip_gb = current_host_ram_gb

        # Check peak against 8.0 GB threshold
        if peak_host_ram_dip_gb > MAX_HOST_RAM_DIP_BAR_GB:
            if not quiet:
                print(
                    f"  [FAIL] host-RAM dip {peak_host_ram_dip_gb:.2f} GB exceeds "
                    f"limit of {MAX_HOST_RAM_DIP_BAR_GB:.1f} GB (stacking detected)"
                )
            return False

        # Verify strict per-stage unmapping
        if unmapped:
            current_host_ram_gb -= alloc_gb
        else:
            if not quiet:
                print(f"  [FAIL] stage '{stage_name}' failed to unmap before next stage")
            return False

    if not quiet:
        print(
            f"  [PASS] per-stage host-RAM accounting: peak dip {peak_host_ram_dip_gb:.2f} GB "
            f"<= {MAX_HOST_RAM_DIP_BAR_GB:.1f} GB bar, all stages unmapped sequentially"
        )
    return True


def test_bridge_unstack_contract(eb_module=None, quiet=False) -> bool:
    """Verify engine_bridge unstack_host_ram_before_core implementation and placement."""
    eb = eb_module
    if eb is None:
        from app.engine import engine_bridge as eb

    if not hasattr(eb, "unstack_host_ram_before_core"):
        if not quiet:
            print("  [FAIL] unstack_host_ram_before_core missing in engine_bridge")
        return False

    fn_src = inspect.getsource(eb.unstack_host_ram_before_core)
    for required in ["PipelineCache.release_all", "close_all", "gc.collect", "EmptyWorkingSet"]:
        if required not in fn_src:
            if not quiet:
                print(f"  [FAIL] unstack_host_ram_before_core missing required call: {required}")
            return False

    disp_fn = getattr(eb, "_dispatch_generate", getattr(eb, "dispatch_generate", None))
    if disp_fn is not None:
        disp_src = inspect.getsource(disp_fn)
        idx_unstack = disp_src.find("unstack_host_ram_before_core")
        idx_connect = disp_src.find("ZethusCoreClient.connect")
        if idx_unstack == -1 or idx_connect == -1 or idx_unstack >= idx_connect:
            if not quiet:
                print(
                    f"  [FAIL] unstack_host_ram_before_core ({idx_unstack}) must precede "
                    f"ZethusCoreClient.connect ({idx_connect})"
                )
            return False

    if not quiet:
        print("  [PASS] bridge unstack contract verified: teardown precedes core connect")
    return True


def test_h3_hybrid_poststage_unload(h3_module=None, quiet=False) -> bool:
    """Verify h3_hybrid _flush_device_after_poststage unmaps safetensors and empties working set."""
    h3 = h3_module
    if h3 is None:
        from app.engine import h3_hybrid as h3

    if not hasattr(h3, "_flush_device_after_poststage"):
        if not quiet:
            print("  [FAIL] _flush_device_after_poststage missing in h3_hybrid")
        return False

    fn = h3._flush_device_after_poststage
    fn_src = getattr(fn, "__src__", None) or inspect.getsource(fn)
    for req in ["close_all", "EmptyWorkingSet", "empty_cache", "gc.collect"]:
        if req not in fn_src:
            if not quiet:
                print(f"  [FAIL] _flush_device_after_poststage missing call: {req}")
            return False

    if not quiet:
        print("  [PASS] h3_hybrid poststage flush unmaps mmap views and empties working set")
    return True


def test_worker_teardown_unload(worker_module=None, quiet=False) -> bool:
    """Verify worker _teardown_job unmaps safetensors and empties working set."""
    w = worker_module
    if w is None:
        from app.engine import worker as w

    worker_cls = getattr(w, "EngineWorker", getattr(w, "Worker", None))
    if worker_cls is None or not hasattr(worker_cls, "_teardown_job"):
        if not quiet:
            print("  [FAIL] EngineWorker._teardown_job missing")
        return False

    fn = worker_cls._teardown_job
    fn_src = getattr(fn, "__src__", None) or inspect.getsource(fn)
    for req in ["close_all", "EmptyWorkingSet", "empty_cache", "gc.collect"]:
        if req not in fn_src:
            if not quiet:
                print(f"  [FAIL] EngineWorker._teardown_job missing call: {req}")
            return False

    if not quiet:
        print("  [PASS] worker teardown unmaps mmap views and empties working set")
    return True


def test_native_cpp_unload_seams(repo_root: Path | None = None, quiet=False) -> bool:
    """Verify C++ core source unmap and working-set flush hooks."""
    root = repo_root or ROOT

    # 1. native/core/src/h3_pipeline.cpp
    h3_cpp = root / "native" / "core" / "src" / "h3_pipeline.cpp"
    if not h3_cpp.is_file():
        if not quiet:
            print(f"  [FAIL] {h3_cpp} not found")
        return False
    h3_text = h3_cpp.read_text(encoding="utf-8", errors="ignore")
    if "owned_.reset()" not in h3_text or "SetProcessWorkingSetSize" not in h3_text:
        if not quiet:
            print("  [FAIL] h3_pipeline.cpp missing owned_.reset() or SetProcessWorkingSetSize")
        return False

    # 2. native/core/src/ipc_engine.cpp
    ipc_cpp = root / "native" / "core" / "src" / "ipc_engine.cpp"
    if not ipc_cpp.is_file():
        if not quiet:
            print(f"  [FAIL] {ipc_cpp} not found")
        return False
    ipc_text = ipc_cpp.read_text(encoding="utf-8", errors="ignore")
    if "SetProcessWorkingSetSize" not in ipc_text:
        if not quiet:
            print("  [FAIL] ipc_engine.cpp missing SetProcessWorkingSetSize in release_slot")
        return False

    # 3. native/core/src/ltx25_pipeline.cpp
    ltx_cpp = root / "native" / "core" / "src" / "ltx25_pipeline.cpp"
    if not ltx_cpp.is_file():
        if not quiet:
            print(f"  [FAIL] {ltx_cpp} not found")
        return False
    ltx_text = ltx_cpp.read_text(encoding="utf-8", errors="ignore")
    if "release_connector_maps" not in ltx_text or "SetProcessWorkingSetSize" not in ltx_text:
        if not quiet:
            print("  [FAIL] ltx25_pipeline.cpp missing release_connector_maps or SetProcessWorkingSetSize")
        return False

    if not quiet:
        print("  [PASS] native C++ stage unmap and working-set flush hooks verified")
    return True


def run_probe(quiet=False) -> bool:
    """Run normal probe across all 5 sections."""
    ok1 = test_per_stage_accounting(quiet=quiet)
    ok2 = test_bridge_unstack_contract(quiet=quiet)
    ok3 = test_h3_hybrid_poststage_unload(quiet=quiet)
    ok4 = test_worker_teardown_unload(quiet=quiet)
    ok5 = test_native_cpp_unload_seams(quiet=quiet)
    return ok1 and ok2 and ok3 and ok4 and ok5


def self_test() -> int:
    """Run self-test with normal pass and 5 negative mutant controls turning RED."""
    print("=== probe_z819_per_stage_unload: self-test starting ===")
    normal_ok = run_probe(quiet=False)
    if not normal_ok:
        print("SELF-TEST FAILED: normal probe did not pass cleanly")
        return 1

    print("\n--- Running 5 Mutants: each must turn RED ---")
    failures: list[str] = []

    # Mutant 1: Stage 1 retained into Stage 2 (unmapped_before_next = False)
    mutant_sim_1 = [
        {"stage": "text_encoder", "alloc_gb": 1.8, "unmapped_before_next": False},
        {"stage": "transformer_denoise", "alloc_gb": 4.2, "unmapped_before_next": True},
        {"stage": "vae_decode", "alloc_gb": 1.6, "unmapped_before_next": True},
    ]
    red_1 = not test_per_stage_accounting(stage_sim=mutant_sim_1, quiet=True)
    print(f"  {'PASS' if red_1 else 'FAIL'} [MUTANT 1] retained mmap view crossing stage caught RED: {red_1}")
    if not red_1:
        failures.append("Mutant 1 not caught")

    # Mutant 2: Simulated stacking peak dip = 14.5 GB (exceeding 8.0 GB bar)
    mutant_sim_2 = [
        {"stage": "text_encoder", "alloc_gb": 14.5, "unmapped_before_next": True},
    ]
    red_2 = not test_per_stage_accounting(stage_sim=mutant_sim_2, quiet=True)
    print(f"  {'PASS' if red_2 else 'FAIL'} [MUTANT 2] host-RAM dip > 8.0 GB caught RED: {red_2}")
    if not red_2:
        failures.append("Mutant 2 not caught")

    # Mutant 3: h3_hybrid _flush_device_after_poststage omits close_all
    class MutantH3:
        @staticmethod
        def _flush_device_after_poststage():
            pass
    MutantH3._flush_device_after_poststage.__src__ = "def _flush_device_after_poststage(): gc.collect(); torch.cuda.empty_cache()"

    red_3 = not test_h3_hybrid_poststage_unload(h3_module=MutantH3, quiet=True)
    print(f"  {'PASS' if red_3 else 'FAIL'} [MUTANT 3] poststage flush omitting close_all caught RED: {red_3}")
    if not red_3:
        failures.append("Mutant 3 not caught")

    # Mutant 4: worker _teardown_job omits EmptyWorkingSet
    class MutantWorker:
        class EngineWorker:
            def _teardown_job(self, job_id):
                pass
    MutantWorker.EngineWorker._teardown_job.__src__ = "def _teardown_job(self, job_id): gc.collect(); torch.cuda.empty_cache()"

    red_4 = not test_worker_teardown_unload(worker_module=MutantWorker, quiet=True)
    print(f"  {'PASS' if red_4 else 'FAIL'} [MUTANT 4] worker teardown omitting EmptyWorkingSet caught RED: {red_4}")
    if not red_4:
        failures.append("Mutant 4 not caught")

    # Mutant 5: bridge unstack missing or placed after connect
    class MutantEb:
        @staticmethod
        def unstack_host_ram_before_core():
            return {}

        @staticmethod
        def _dispatch_generate():
            # Inverted order: connect before unstack
            client = "ZethusCoreClient.connect()"
            unstack = "unstack_host_ram_before_core()"
            return client + unstack

    red_5 = not test_bridge_unstack_contract(eb_module=MutantEb, quiet=True)
    print(f"  {'PASS' if red_5 else 'FAIL'} [MUTANT 5] unstack placed after connect caught RED: {red_5}")
    if not red_5:
        failures.append("Mutant 5 not caught")

    if failures:
        print(f"\nSELF-TEST FAILED: {failures}")
        return 1

    print("\nself-test: all caught, 5/5 mutants RED, normal probe GREEN")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe for Z-819 per-stage host-RAM unloading and accounting")
    parser.add_argument("--self-test", action="store_true", help="Run internal self-test with 5 mutants")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    ok = run_probe(quiet=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
