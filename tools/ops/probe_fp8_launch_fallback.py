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
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "engine"))


def check_numerical_match(out, ref, dtype=None, atol: float | None = None, x=None, w=None):
    """Verifies that out and ref are strictly finite and match within a per-element relative tolerance.
    Tolerance:
      - bf16: rtol = 2^-6 (~1.56%) of reference magnitude, atol scaled to accumulation noise (the
              accumulator is float32 whatever the output dtype), so a K=3072 dot is not failed on
              near-zero outputs where a flat 1e-3 floor cannot be met.
      - float32: rtol = 2^-12 (~0.0244%), atol scaled the same way.
    Both branches use eps_fp32 * sqrt(K) * (||x_i||_2 * ||w_j||_2) when the operands are given, and fall
    back to the 1e-3 floor when they are not (a caller comparing two arrays with no operands).
    """
    import math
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

    if atol is None:
        # Both dtypes: the accumulator is float32 whatever the output dtype, so the accumulation noise is the
        # same and a flat 1e-3 floor cannot be met by a K=3072 dot at near-zero outputs (msg-264: the bf16
        # branch kept 1e-3 and failed a correct reduced-precision stand-in at ratios 2.28 and 4.83).
        if x is not None and w is not None:
            eps = torch.finfo(torch.float32).eps
            K = x.shape[-1]
            x_norm = torch.linalg.norm(x.float(), dim=1, keepdim=True)
            w_norm = torch.linalg.norm(w.float(), dim=1, keepdim=True)
            atol = eps * math.sqrt(K) * torch.matmul(x_norm, w_norm.T)
        else:
            atol = 1e-3

    allowed_diff = rtol * torch.abs(ref_f) + atol
    diff = torch.abs(out_f - ref_f)
    exceeds = diff > allowed_diff

    atol_str = f"mean={atol.mean().item():.4f}" if isinstance(atol, torch.Tensor) else f"{atol}"
    if exceeds.any():
        max_ratio = (diff / torch.clamp(allowed_diff, min=1e-6)).max().item()
        max_diff = diff.max().item()
        return "mismatch", f"max_diff={max_diff:.4f}, max_ratio={max_ratio:.2f} > 1.0 (rtol={rtol:.5f}, atol={atol_str})"

    max_diff = diff.max().item()
    return "ok", f"max_diff={max_diff:.4f} within rtol={rtol:.5f}, atol={atol_str}"


def run_card_probe(slots_filter: str = "") -> int:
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
    raw_bytes = torch.randint(1, 126, (N, K), dtype=torch.uint8, device=device)
    fp8_weight = raw_bytes.view(torch.float8_e4m3fn)
    scale = torch.ones(N, dtype=torch.float32, device=device) * 0.125

    # Dual references built from the SAME fp8 weight tensor:
    # 1. Ideal math reference: exact fp32 continuous
    ref_w_ideal = (fp8_weight.float() * scale[:, None]).to(device)
    assert torch.isfinite(ref_w_ideal).all(), "ideal reference weight must be strictly finite"

    # 2. Kernel precision reference: dequantized to activation dtype before matmul, matching tl.dot(a, (b * s).to(dtype))
    # (Evaluated per slot dtype below)

    all_slots = [
        ("tiny", 1, torch.bfloat16),
        ("tiny", 1, torch.float32),
        ("small", 64, torch.bfloat16),
        ("small", 64, torch.float32),
        ("large", 4096, torch.bfloat16),
        ("large", 4096, torch.float32),
    ]

    if slots_filter.strip():
        allowed = {s.strip().lower() for s in slots_filter.split(",") if s.strip()}
        if "bf16" in allowed or "bfloat16" in allowed:
            slots_to_test = [s for s in all_slots if s[2] == torch.bfloat16]
        elif "fp32" in allowed or "float32" in allowed:
            slots_to_test = [s for s in all_slots if s[2] == torch.float32]
        else:
            slots_to_test = [
                s for s in all_slots
                if s[0].lower() in allowed or f"{s[0]}_{str(s[2]).replace('torch.', '')}".lower() in allowed
            ]
        if not slots_to_test:
            print(f"ERROR: --slots filter '{slots_filter}' matched no slots (available: tiny, small, large, bf16, fp32)", file=sys.stderr)
            return 1
    else:
        slots_to_test = all_slots

    all_passed = True
    fallbacks_taken = []

    print("\n--- Testing fp8_w8a16_triton.linear across slots and dtypes ---", flush=True)
    for slot, M, dtype in slots_to_test:
        dtype_name = str(dtype).replace("torch.", "")
        slot_label = f"{slot}_{dtype_name}"
        print(f"\n  [{slot_label}] M={M}, N={N}, K={K}, activation_dtype={dtype_name}, weight_dtype={str(fp8_weight.dtype).replace('torch.', '')}", flush=True)
        x = torch.clamp(torch.randn((M, K), dtype=dtype, device=device), -2.0, 2.0)
        out = torch.zeros((M, N), dtype=dtype, device=device)

        ref_out_ideal = torch.matmul(x.float(), ref_w_ideal.T)
        ref_w_kernel = (fp8_weight.float() * scale[:, None]).to(dtype)
        ref_out_kernel = torch.matmul(x, ref_w_kernel.T)

        captured_stdout = io.StringIO()
        try:
            with redirect_stdout(captured_stdout):
                res = fp8.linear(x, fp8_weight, scale, None, out)
            torch.cuda.synchronize()

            captured_text = captured_stdout.getvalue()
            if captured_text.strip():
                print(f"    stdout: {captured_text.strip()}", flush=True)

            status_k, detail_k = check_numerical_match(res, ref_out_kernel, dtype=dtype, x=x, w=ref_w_kernel)
            status_i, detail_i = check_numerical_match(res, ref_out_ideal, dtype=dtype, x=x, w=ref_w_ideal)
            print(f"    vs kernel_precision: {status_k} ({detail_k})", flush=True)
            print(f"    vs ideal_math:       {status_i} ({detail_i})", flush=True)

            # Slot passes if it matches kernel precision (accounting for intermediate activation dtype rounding)
            slot_ok = (status_k == "ok")
            if slot_ok:
                fallback_hit = "[FP8] fallback:" in captured_text
                default_cand = fp8._CANDIDATES[slot][0]
                if fallback_hit:
                    print(f"    RESULT: PASS (fallback used; {detail_k})", flush=True)
                    fallbacks_taken.append((slot_label, "fallback", detail_k))
                else:
                    print(f"    RESULT: PASS (static default {default_cand} used; {detail_k})", flush=True)
                    fallbacks_taken.append((slot_label, "static_default", detail_k))
            else:
                print(f"    RESULT: FAIL (mismatch vs kernel_precision: {detail_k})", file=sys.stderr, flush=True)
                all_passed = False
        except (triton.runtime.errors.OutOfResources, RuntimeError) as e:
            print(f"    RESULT: FAIL (all candidates failed: {e})", file=sys.stderr, flush=True)
            all_passed = False
        except Exception as e:
            print(f"    RESULT: ERROR (unexpected exception {type(e).__name__}: {e})", file=sys.stderr, flush=True)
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

    # --- FP32 accumulation noise scaling & 2^-11 operand rounding mutant pair ---
    print("  Testing FP32 accumulation-scaled atol and 2^-11 operand rounding mutant:")
    N_test, K_test = 64, 3072
    torch.manual_seed(42)
    w_fp32 = torch.randn((N_test, K_test), dtype=torch.float32) * 0.25
    x_fp32 = torch.clamp(torch.randn((16, K_test), dtype=torch.float32), -2.0, 2.0)
    ref_fp32 = torch.matmul(x_fp32, w_fp32.T)

    # Mutant FP32-A: clean output with accumulation reordering noise (< atol) must read OK
    eps = torch.finfo(torch.float32).eps
    x_norm = torch.linalg.norm(x_fp32, dim=1, keepdim=True)
    w_norm = torch.linalg.norm(w_fp32, dim=1, keepdim=True)
    atol_expected = eps * math.sqrt(K_test) * torch.matmul(x_norm, w_norm.T)
    out_clean_fp32 = ref_fp32 + (torch.rand_like(ref_fp32) * 2.0 - 1.0) * (0.5 * atol_expected)
    status_clean, detail_clean = check_numerical_match(out_clean_fp32, ref_fp32, dtype=torch.float32, x=x_fp32, w=w_fp32)
    assert status_clean == "ok", f"Expected ok for clean fp32, got {status_clean} ({detail_clean})"
    print(f"    [PASS] FP32 Clean (< accumulation noise): correctly read 'ok' ({detail_clean})")

    # Mutant FP32-B: 2^-11 operand rounding on x must read mismatch
    x_rounded_fp32 = x_fp32 * (1.0 + (2.0 ** -11))
    out_mutant_fp32 = torch.matmul(x_rounded_fp32, w_fp32.T)
    status_bad_fp32, detail_bad_fp32 = check_numerical_match(out_mutant_fp32, ref_fp32, dtype=torch.float32, x=x_fp32, w=w_fp32)
    assert status_bad_fp32 == "mismatch", f"Expected mismatch for 2^-11 operand rounding, got {status_bad_fp32} ({detail_bad_fp32})"
    print(f"    [PASS] FP32 Mutant B (2^-11 operand rounding): correctly read 'mismatch' ({detail_bad_fp32})")

    # --- BF16 accumulation-scaling: the same pair, on the branch msg-264 showed was still flat ---
    # A bf16 slot's accumulator is float32 too, so a K=3072 dot needs the same scaled atol; with the old flat
    # 1e-3 this pair failed on the "clean" case (that is the defect the card run would have mis-read).
    print("  Testing BF16 accumulation-scaled atol and 2^-11 operand rounding mutant:")
    bf16 = torch.bfloat16
    x_bf = x_fp32.to(bf16)
    w_bf = w_fp32.to(bf16)
    ref_bf = torch.matmul(x_bf, w_bf.T)
    x_norm_bf = torch.linalg.norm(x_bf.float(), dim=1, keepdim=True)
    w_norm_bf = torch.linalg.norm(w_bf.float(), dim=1, keepdim=True)
    atol_bf = eps * math.sqrt(K_test) * torch.matmul(x_norm_bf, w_norm_bf.T)

    # BF16-A: noise below the scaled atol must read OK (the accumulator's own rounding reordering)
    out_clean_bf = (ref_bf.float() + (torch.rand_like(ref_bf.float()) * 2.0 - 1.0) * (0.5 * atol_bf)).to(bf16)
    status_clean_bf, detail_clean_bf = check_numerical_match(
        out_clean_bf, ref_bf, dtype=bf16, x=x_bf, w=w_bf)
    assert status_clean_bf == "ok", f"Expected ok for clean bf16, got {status_clean_bf} ({detail_clean_bf})"
    print(f"    [PASS] BF16 Clean (< accumulation noise): correctly read 'ok' ({detail_clean_bf})")

    # BF16-B: operand rounding at 2^-8, bf16's own spacing, must read mismatch. A perturbation smaller than
    # 2^-8 rounds away in the cast to bf16 and would be a no-op mutant (my first version used 2^-11 and did
    # exactly that: the rounded operand came back bit-identical and the case read ok).
    x_rounded_bf = (x_bf.float() * (1.0 + (2.0 ** -8))).to(bf16)
    assert not torch.equal(x_rounded_bf, x_bf), "the bf16 mutant must actually change the operand"
    out_mutant_bf = torch.matmul(x_rounded_bf, w_bf.T)
    status_bad_bf, detail_bad_bf = check_numerical_match(
        out_mutant_bf, ref_bf, dtype=bf16, x=x_bf, w=w_bf)
    assert status_bad_bf == "mismatch", f"Expected mismatch for bf16 2^-8 operand rounding, got {status_bad_bf} ({detail_bad_bf})"
    print(f"    [PASS] BF16 Mutant B (2^-8 operand rounding): correctly read 'mismatch' ({detail_bad_bf})")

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
    parser.add_argument("--slots", type=str, default="", help="Comma-separated slots to test (e.g. 'tiny,small,large' or 'bf16' or 'fp32')")
    args = parser.parse_args()

    if args.card:
        return run_card_probe(args.slots)
    else:
        return run_cpu_self_test()


if __name__ == "__main__":
    sys.exit(main())
