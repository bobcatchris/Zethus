# Z-278 / Plan A.3 H-2 — byte reduction of the streamed blocks: design brief

**Status:** design only. No code, no kernel, no format change is proposed for landing by this document.
**Owner ruling it answers:** msg-109 (2026-11-01 10:38) — quality-for-speed reduction is **approved provided it
is optional**: off by default, user-selectable. msg-120 splits the work: this brief is the engine half;
the Studio switch and request field are WorkBuddy's.
**Row:** Z-278, `docs/VIDEO_OPTIMIZATION_PLAN.md` A.3 H-2.

---

## 1. The question this has to answer

H-2 asks *which format halves the streamed payload and what it costs in quality*. It is a research question,
not an implementation, and the plan gates it twice: the owner's ruling on quality (now given, conditionally)
and H-1's measurement of how much time is actually reachable at stage 2.

## 2. What is streamed today, measured

| fact | value | provenance |
|---|---|---|
| payload per block | **443 MB** | Z-277 host counter, `c856e92`: 37.34 GB staged over the session at 28.3 GB/s |
| exchange per block (`e`) | **17.4 ms** | H-1 pre-registration, `docs/VIDEO_OPTIMIZATION_PLAN.md` A.3 |
| host memcpy share of it | **~15.7 ms** | Z-277: the copy dominates; the mark wait is 34.1 ms across the **whole session**, i.e. free per block |
| resident-bank peak at *R* = 28 | 12,893.5 MB | H-1 pre-registration, six Z-188 jobs |
| transfer's share of a pass today | **6%** | plan A.3 H-2 |
| derived upper bound on the win | **~1.9 s per job** | plan A.3 H-2 (`h` ∝ bytes, `e` unchanged) |

At 443 MB per block the payload is essentially the weight count, and the byte width depends on which storage
the family streams:/n/n- **int8 ConvRot** (the distilled families): ~1.00 B/weight, so a block is ~443 M weights;
- **Q6_K** (the GGUF families, `ltx25_uncensored`): 210 bytes per 256 weights = **~0.82 B/weight**, so the same
  block is ~540 M weights.

That difference matters to the arithmetic below: halving int8 and halving Q6_K are not the same win.

## 3. Which format halves it — and the two that do not

Halving 1 byte per weight means **4 bits per weight**. There is no lossless shortcut hiding here, and it is
worth saying so plainly before anyone spends a day on one:

- **Entropy coding / LZ4 on the wire.** Quantized weights are close to incompressible; the rotation already
  removed the structure that a codec would find. Expect single-digit percent, not 50%. Rejected as a
  halving strategy, though it could ride along free.
- **fp8 (e4m3) instead of int8.** Same byte width, no transfer win, plus a new numeric path. Rejected.
- **w4 (4-bit weights, per-group scales, keeping the rotation).** The only candidate that gets to 0.5 B/weight.
  On the int8 path that is a **halving**; on the Q6_K path it is 0.82 -> 0.5 B/weight, a **1.6x** reduction, not 2x.
  The plan's ~1.9 s upper bound assumes the payload halves, so on a GGUF family the realistic ceiling is ~1.2 s.
  Cost is real and named in §4.

So the answer to H-2's question is: **w4 with per-group scales over the existing rotation**, and the rest of
this brief is about what that would have to prove before it is worth building.

## 4. What it would cost

1. **Quality.** 4-bit weights on a diffusion transformer are the largest quality risk in this plan. It is not
   the same trade as sparse attention (§9.1), where the latents stay dense-derived: here every block's weights
   change, so *every* step inherits the error, and error compounds over 8–20 steps.
2. **Decode compute on the device.** w4 saves transfer and *adds* unpacking and scaling work per block. The
   exchange is asynchronous and overlaps compute today; the unpack does not overlap anything, it sits in the
   critical path. A 17.4 ms exchange halved to ~8.7 ms is only a win if the unpack costs less than 8.7 ms per
   block. **That is the number to measure first**, and it can be measured on one block before any format is
   built.
### 4.1 The unpack's floor, so the measurement has a target

The unpack is bandwidth-bound before it is anything else, and that gives a floor to compare a measurement
against rather than a number to hope for. On this card's measured 685 GB/s (`da9d9fd`), for one 443 MB block:

| storage | weights | w4 read | fused into the GEMM's load (read only) | materialised int8 buffer (read + write) |
|---|---|---|---|---|
| int8 ConvRot | ~465 M | 221.5 MB | **0.32 ms** | **0.95 ms** |
| Q6_K | ~566 M | 270.1 MB | **0.39 ms** | **1.16 ms** |

So the budget of 8.7 ms (section 7) is 7x to 27x the traffic floor. That reframes the measurement: if a
prototype comes in near 8 ms, the finding is *this kernel is traffic-inefficient*, not *the idea cannot pay*.
The interesting question is only whether the unpack can be fused into the load path the way Q6_K's device
decode already is - if it can, the cost is a fraction of a millisecond and H-2 is worth building; if it must
materialise, ~1 ms per block is still inside the 8.7 ms the exchange gives back.

Both figures are floors derived from bandwidth, not measurements. A real kernel also pays instruction issue
and any per-group scale loads (a scale per 32 or 64 weights is 2 bytes per group: ~29 MB more at group 32,
inside the rounding of the table above).


3. **A second weight format to maintain.** The core already carries Q6_K, int8 and the adapter branch. A fourth
   path is a fourth set of tests, and the one thing this repo has learned repeatedly is that a format path
   without a pin rots.

## 5. The quality gate, named before any code

The row's done-when says the gate is named before implementation. It is this, and it is deliberately stricter
than §9.1's because the mechanism is different:

**Reference.** The family's canonical Quality recipe at a frozen seed, full precision, on the frozen workload
(832×480→512, 17f, seed 1234 for `ltx25_uncensored`; the Z-153 Stage 1 pair is the template).

**A/B.** Same seed, same workload, `byte_reduction=w4` on versus off, one process, one lease, both receipts
naming the same binary and commit.

**Gate — all must pass, 3 prompts:**

- **video latent cosine** (`native/tools/h3_latent_compare.py`): mean ≥ 0.995, per-frame min ≥ 0.99. Tighter
  than §9.1's 0.99/0.97 because this is a quantization, not a reordering: it should perturb far less than
  sparse attention does, and if it does not, that is the finding.
- **decoded frames** (ffmpeg `psnr`/`ssim`, already in the mux path): SSIM mean ≥ 0.98, PSNR mean ≥ 36 dB —
  above §9.1's 30 dB for the same reason.
- **structural**: exact frame count and rate, audio sample rate per family.
- **the error must not compound**: the last frame's cosine may not be worse than the first frame's by more
  than 0.002. A quantization that starts clean and drifts is the failure mode a mean hides.
- **human panel**: 5 prompts, two reviewers, on fine motion and text/face fidelity; owner breaks ties. §9.1
  keeps a panel because SSIM does not see pose drift, and the same reason applies here.

**A gate that fails is a finding, not a setback.** If w4 lands at PSNR 31 dB with drift, the honest output is
"w4 is a quality-for-speed option at PSNR 31, owner may choose it" or "w4 is out" — either is a result.

## 6. The optionality contract (the owner's condition)

Off by default is not a comment in a docstring; it has to be checkable:

1. **Default payload byte-identical.** With the switch unset, the bytes on the wire, the staged files and the
   latents must be **byte-identical** to today's. A probe pins it: run the frozen workload with the field absent
   and compare every receipt digest and the block payload's sha256 against a recorded baseline.
2. **User-selectable, per job.** A request field (`byte_reduction`: `off` | `w4`, default `off`) carried
   through the gateway the way the other per-job options are, plus a Studio Settings switch that is WorkBuddy's
   half. A family whose gate has not passed opens at `off` regardless of the setting — the §9.2 precedent.
3. **Named in the receipt.** `result.byte_reduction` says which path ran, so a clip can never be misattributed
   to the wrong format later.
4. **Revertible without a rebuild.** Unset the field; nothing else changes. If that is not true, the design is
   wrong.

## 7. What would kill it — before any code

- **The unpack costs more than it saves.** If unpacking a w4 block costs >= 8.7 ms on this card, halving the
  exchange buys nothing and the row closes unopened. Section 4.1 puts the traffic floor at 0.32-1.16 ms, so
  that outcome would mean the kernel is wrong rather than the idea - worth knowing before it is reported as
  a verdict on byte reduction. Measurable on one block, on the card, in one afternoon.
- **H-1 shows transfer is not reachable.** The plan's own condition: open H-2 only if stage 2 still has
  transfer-reachable time. H-1's DMA-active share (predicted 61–78%) is the number that decides it.
- **The gate fails at drift.** A format that starts clean and compounds is worse than no option, because it
  will be selected for long clips — exactly where the drift is worst.

## 8. Recommendation

**Do not build the format yet.** Measure two numbers first, both cheap and both on the card:

1. **the unpack cost** of a w4 block on this hardware (one block, one kernel prototype, no integration), and
2. **H-1's DMA-active share**, which says whether the exchange is on the critical path at all.

If unpack < 8.7 ms and DMA share is high, H-2 is worth a real implementation row with §5's gate attached. If
either fails, it closes with the measurement recorded, and the plan's 1.9 s upper bound is shown to be
unreachable rather than merely unclaimed.

That is the honest shape of this lever: **a ~1.9 s upper bound on a ~12 s/step job, bought with output
quality, gated behind an option almost nobody will turn on.** It is worth doing only if it is cheap; the
measurements above are what say whether it is.
