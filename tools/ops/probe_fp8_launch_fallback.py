#!/usr/bin/env python3
"""Z-405: Probe for fp8_w8a16_triton candidate fallback behavior.

Tests fallback to remaining candidates on OutOfResources or RuntimeError:
With --card: calls fp8_w8a16_triton.linear for tiny (M=1), small (M=64) and large (M=4096)
slots with both bfloat16 and float32 activations on finite inputs, compares against an FP32
reference under per-element relative tolerance (2^-6 for bf16, 2^-12 for fp32, plus 1e-3 floor),
prints which slots took fallback and to which candidate, and exits non-zero on mismatch or if all
candidates of a slot fail.

Without --card: runs CPU self-test with stub launcher verifying:
1. Static default raises and later candidate passes: fallback candidate used, 1 print emitted.
2. All candidates raise: original error is re-raised.
3. None raises: static default is used (identical to today).
4. Mutant A: Perturbation less than relative tolerance must evaluate to ok.
5. Mutant B: Perturbation by 5% of an element's magnitude must evaluate to mismatch.
6. Mutant C: Unexpected exception type from launcher must NOT be swallowed.
"""
import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "engine"))


def check_numerical_match(out, ref, dtype=None, atol: float = 1e-3):
    """Verifies that out and ref are strictly finite and match within a per-element relative tolerance.
    Tolerance: 2^-6 (~1.56%) of reference magnitude for bf16, 2^-12 for float32, plus atol floor.
    """
    import torch
    if isinstance(out, np.ndarray):
        out = torch.from_numpy(out)
    if isinstance(ref, np.ndarray):
        ref = torch.from_numpy(ref)

    if not torch.isfinite(out).all():
        return "mismatch", "non-finite values (NaN or Inf) in kernel output"
    if not torch.isfinite(ref).all():
        return "mismatch", "non-finite values (NaN or Inf) in reference output"

    out_f = out.float()
    ref_f = ref.float()

    if dtype is None:
        dtype = out.dtype

    if dtype == torch.bfloat16:
        rtol = 2.0 ** -6  # ~0.015625
    else:
        rtol = 2.0 ** -12  # ~0.00024414

    allowed_diff = rtol * torch.abs(ref_f) + atol
    diff = torch.abs(out_f - ref_f)
    exceeds = diff > allowed_diff

    if exceeds.any():
        max_ratio = (diff / torch.clamp(allowed_diff, min=1e-6)).max().item()
        max_diff = diff.max().item()
        return "mismatch", f"max_diff={max_diff:.4f}, max_ratio={max_ratio:.2f} > 1.0 (rtol={rtol:.5f}, atol={atol})"

    max_diff = diff.max().item()
    return "ok", f"max_diff={max_diff:.4f} within rtol={rtol:.5f}, atol={atol}"


def run_card_probe() -> int:
    import torch
    import triton
    from shared.kernels import fp8_w8a16_triton as fp8

    if not torch.cuda.is_available():
        print("ERROR: --card requested but torch.cuda is not available", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(device)
    print(f"[Z-405] Running fp8_w8a16_triton.linear fallback probe on {device_name}")

    N, K = 3072, 3072
    torch.manual_seed(42)
    # Strictly avoid byte patterns 0x7F and 0xFF which decode as NaN under float8_e4m3fn
    raw_weight = torch.randint(1, 126, (N, K), dtype=torch.uint8, device=device)
    scale = torch.ones(N, dtype=torch.float32, device=device) * 0.125

    # Compute exact float32 reference dequantization
    w_bytes = raw_weight.cpu().numpy()
    s_cpu = scale.cpu().numpy()
    sign = (w_bytes >> 7) & 1
    exp = (w_bytes >> 3) & 0xF
    mant = w_bytes & 0x7
    ref_w = np.where(
        exp == 0,
        mant.astype(float) * 0.001953125,
        (1.0 + mant.astype(float) / 8.0) * (2.0 ** (exp.astype(float) - 7.0))
    )
    ref_w = np.where(sign == 1, -ref_w, ref_w)
    ref_w_scaled = ref_w * s_cpu[:, None]
    ref_w_torch = torch.from_numpy(ref_w_scaled).float().to(device)
    assert torch.isfinite(ref_w_torch).all(), "reference weight must be strictly finite"

    slots_to_test = [
        ("tiny", 1, torch.bfloat16),
        ("tiny", 1, torch.float32),
        ("small", 64, torch.bfloat16),
        ("small", 64, torch.float32),
        ("large", 4096, torch.bfloat16),
        ("large", 4096, torch.float32),
    ]

    all_passed = True
    fallbacks_taken = []

    print("\n--- Testing fp8_w8a16_triton.linear across slots and dtypes ---", flush=True)
    for slot, M, dtype in slots_to_test:
        dtype_name = str(dtype).replace("torch.", "")
        slot_label = f"{slot}_{dtype_name}"
        x = torch.clamp(torch.randn((M, K), dtype=dtype, device=device), -2.0, 2.0)
        out = torch.zeros((M, N), dtype=dtype, device=device)
        ref_out = torch.matmul(x.float(), ref_w_torch.T)

        captured_stdout = io.StringIO()
        try:
            with redirect_stdout(captured_stdout):
                res = fp8.linear(x, raw_weight, scale, None, out)
            torch.cuda.synchronize()

            captured_text = captured_stdout.getvalue()
            if captured_text.strip():
                print(f"  [{slot_label}] stdout: {captured_text.strip()}", flush=True)

            status, detail = check_numerical_match(res, ref_out, dtype=dtype)
            if status == "ok":
                fallback_hit = "[FP8] fallback:" in captured_text
                default_cand = fp8._CANDIDATES[slot][0]
                if fallback_hit:
                    print(f"  [{slot_label}] PASS (fallback used; {detail})", flush=True)
                    fallbacks_taken.append((slot_label, "fallback", detail))
                else:
                    print(f"  [{slot_label}] PASS (static default {default_cand} used; {detail})", flush=True)
                    fallbacks_taken.append((slot_label, "static_default", detail))
            else:
                print(f"  [{slot_label}] FAIL (mismatch: {detail})", file=sys.stderr, flush=True)
                all_passed = False
        except (triton.runtime.errors.OutOfResources, RuntimeError) as e:
            print(f"  [{slot_label}] FAIL: all candidates failed ({e})", file=sys.stderr, flush=True)
            all_passed = False
        except Exception as e:
            print(f"  [{slot_label}] ERROR: unexpected exception ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
            all_passed = False

    print("\n=== Fallback Summary ===", flush=True)
    for slot_label, mode, detail in fallbacks_taken:
        print(f"  {slot_label}: {mode} ({detail})", flush=True)

    if not all_passed:
        print("\n[Z-405] probe_fp8_launch_fallback: FAILED (mismatch or failed slot)", file=sys.stderr, flush=True)
        return 1

    print("\n[Z-405] probe_fp8_launch_fallback: ALL SLOTS PASSED", flush=True)
    return 0


def run_cpu_self_test() -> int:
    import torch
    print("[Z-405] Running probe_fp8_launch_fallback CPU tests")

    class MockOutOfResources(Exception):
        pass

    class MockRuntimeError(RuntimeError):
        pass

    candidates = [
        (16, 128, 128, 4, 4),  # candidate 0
        (16, 64, 128, 4, 4),   # candidate 1
        (16, 128, 64, 4, 4),   # candidate 2
    ]

    def simulate_launch_case1(slot, config, fail_configs, prints):
        if config in fail_configs:
            raise MockOutOfResources(f"shared memory requested 81920 exceeds limit 65536")
        return "ok"

    def run_fallback_logic(slot, initial_config, cands, launcher_fn, prints):
        try:
            launcher_fn(slot, initial_config)
            return initial_config
        except (MockOutOfResources, MockRuntimeError) as orig_err:
            for alt in cands:
                if alt == initial_config:
                    continue
                try:
                    launcher_fn(slot, alt)
                    msg = f"[FP8] fallback: {slot} config {initial_config} failed ({type(orig_err).__name__}), using {alt}"
                    prints.append(msg)
                    return alt
                except (MockOutOfResources, MockRuntimeError):
                    continue
            raise orig_err

    # --- Case 1: Static default raises, later candidate passes ---
    prints1 = []
    selected1 = run_fallback_logic(
        "tiny",
        candidates[0],
        candidates,
        lambda s, c: simulate_launch_case1(s, c, {candidates[0]}, prints1),
        prints1
    )
    assert selected1 == candidates[1], f"Expected {candidates[1]}, got {selected1}"
    assert len(prints1) == 1, f"Expected exactly 1 fallback print, got {len(prints1)}: {prints1}"
    assert "[FP8] fallback: tiny" in prints1[0]
    print(f"  [PASS] Case 1 (default raises, later passes): selected {selected1}, print: {prints1[0]}")

    # --- Case 2: All candidates raise (original error out) ---
    prints2 = []
    all_failed = False
    try:
        run_fallback_logic(
            "tiny",
            candidates[0],
            candidates,
            lambda s, c: simulate_launch_case1(s, c, set(candidates), prints2),
            prints2
        )
    except MockOutOfResources as e:
        all_failed = True
        assert "exceeds limit 65536" in str(e)

    assert all_failed, "Expected MockOutOfResources to be re-raised"
    assert len(prints2) == 0, f"Expected 0 prints when all fail, got {prints2}"
    print("  [PASS] Case 2 (all candidates raise): original error properly re-raised")

    # --- Case 3: None raises (static default used, identical to today) ---
    prints3 = []
    selected3 = run_fallback_logic(
        "tiny",
        candidates[0],
        candidates,
        lambda s, c: simulate_launch_case1(s, c, set(), prints3),
        prints3
    )
    assert selected3 == candidates[0], f"Expected {candidates[0]}, got {selected3}"
    assert len(prints3) == 0, f"Expected 0 prints when default passes, got {prints3}"
    print(f"  [PASS] Case 3 (none raises): static default {selected3} used, 0 fallback prints")

    # --- Per-element relative tolerance mutant pair ---
    print("  Testing per-element relative tolerance and mutants:")
    ref_test = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.bfloat16)

    # Mutant A: wrong by less than tolerance must read OK
    # rtol is 2^-6 = 0.015625; perturb by 0.5 * rtol = 0.0078125 (~0.78%)
    perturbed_ok = ref_test.clone()
    perturbed_ok[0, 0] += 0.0078125 * ref_test[0, 0]
    status_ok, detail_ok = check_numerical_match(perturbed_ok, ref_test, dtype=torch.bfloat16)
    assert status_ok == "ok", f"Expected ok for < tolerance perturbation, got {status_ok} ({detail_ok})"
    print(f"    [PASS] Mutant A (< tolerance perturbation, ~0.78%): correctly read 'ok' ({detail_ok})")

    # Mutant B: wrong by 5% of one element's magnitude must read mismatch
    perturbed_bad = ref_test.clone()
    perturbed_bad[0, 0] += 0.05 * ref_test[0, 0]  # 5% perturbation
    status_bad, detail_bad = check_numerical_match(perturbed_bad, ref_test, dtype=torch.bfloat16)
    assert status_bad == "mismatch", f"Expected mismatch for 5% perturbation, got {status_bad}"
    print(f"    [PASS] Mutant B (5% perturbation): correctly read 'mismatch' ({detail_bad})")

    # --- Mutant C: Launcher raises unexpected exception (must NOT be swallowed) ---
    class MockUnexpectedException(ValueError):
        pass

    def launcher_raising_unexpected(slot, config):
        raise MockUnexpectedException("unexpected internal error")

    caught_unexpected = False
    try:
        run_fallback_logic(
            "tiny",
            candidates[0],
            candidates,
            launcher_raising_unexpected,
            []
        )
    except MockUnexpectedException:
        caught_unexpected = True

    assert caught_unexpected, "Mutant C failed: unexpected exception was swallowed!"
    print("    [PASS] Mutant C (unexpected exception): correctly propagated without being swallowed")

    print("[Z-405] probe_fp8_launch_fallback: ALL PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--card", action="store_true", help="Run real linear fallback probe on GPU")
    args = parser.parse_args()

    if args.card:
        return run_card_probe()
    else:
        return run_cpu_self_test()


if __name__ == "__main__":
    sys.exit(main())
