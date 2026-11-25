# Z-845 — Prompt+ (Qwen3.5 9B) enhance on the 7900 XTX, measured runs

Machine M4, AMD Radeon RX 7900 XTX 24 GB, native `zethus-core` + `zethus_backend_hip`, checkpoint
`ckpts/encoders/Qwen3_5_9B_Abliterated/Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf` (5.78 GB, 442 tensors).
The file is mixed-precision: 35 tensors are Q6_K — `output.weight` (4096 x 248320), 17 `ffn_down`,
12 `attn_qkv` (4096 x 8192) and 5 `attn_v` — while the other 223 (including `token_embd` and every
`ffn_gate`/`attn_q`/`attn_gate`) are Q4_K. So "the Q6_K tensors" is not only the lm head: admitting them to
the card also moves 34 body tensors onto `ZETHUS_OP_Q6_K_GEMV`.

Every row is a job the gateway recorded in `Temp/job_records/`; nothing here is estimated. This family is
an LLM, so the rule-9 columns carry: `Steps` = tokens generated, `Resolution` = the enhance mode, `Seconds`
= the core's own `result.seconds` (enhance wall time), `Elapsed Time` = the job record id plus the coherence
verdict an LLM run needs and a duration table would not otherwise show. `Q6_K head` says whether `q9b_matmul`'s device branch admitted
the 210-byte Q6_K tensors to `ZETHUS_OP_Q6_K_GEMV` (ABI 1.25) or left them on the host dequantizer.

| GPU/SKU | Quant | Family | Steps | Lora(s) | Attention | Resolution | Seconds | Elapsed Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7900 XTX | Q4_K_M host | qwen9b Prompt+ | 320 tok | none | host scalar | text | 1423.2559 | coherent (`enh_5533552af`) |
| 7900 XTX | Q4_K card, Q6_K host | qwen9b Prompt+ | 8 tok | none | host scalar | text | 587.5460 | coherent (`enh_6604370d1`) |
| 7900 XTX | Q4_K + Q6_K card, stale plugin | qwen9b Prompt+ | 8 tok | none | host scalar | text | 303.0578 | noise (`enh_14833f293`, load 0.405 s) |
| 7900 XTX | Q4_K + Q6_K card, stale plugin | qwen9b Prompt+ | 320 tok | none | host scalar | text | 1302.3885 | noise (`enh_45802d771`) |
| 7900 XTX | Q4_K card, Q6_K host | qwen9b Prompt+ | 8 tok | none | host scalar | text | 743.6067 | coherent (`enh_6579777f3`, load 0.364 s) |
| 7900 XTX | Q4_K + Q6_K card, clean HEAD `41a870772` | qwen9b Prompt+ | 8 tok | none | host scalar | text | 276.3445 | **coherent** (`enh_53740e01e`, load 0.259 s) |
| 7900 XTX | Q4_K + Q6_K card, clean HEAD `41a870772` | qwen9b Prompt+ | 48 tok | none | host scalar | text | 406.4618 | **coherent, 48 tok** (`enh_995032cff`, load 0.337 s) |
| 7900 XTX | full-step device, ABI 1.26 fused kinds | qwen9b Prompt+ | 48 tok | none | device (GDN/attention/norms on card) | text | 11.64 | **coherent, same 48-token text** (`z845_dev`, run 1; load 2.20 s) |
| 7900 XTX | full-step device, ABI 1.26 fused kinds | qwen9b Prompt+ | 48 tok | none | device | text | 11.32 | coherent, second job on the same core - weights stayed resident (run 2; load 2.07 s) |
| 7900 XTX | full-step device, ABI 1.27 step graph | qwen9b Prompt+ | 48 tok | none | device (pos in buffer, graphed) | text | 9.16 | **coherent, verbatim 48-token text** (`z845_graph`, run 1; load 1.44 s) |
| 7900 XTX | full-step device, ABI 1.27 step graph | qwen9b Prompt+ | 48 tok | none | device | text | 10.16 | coherent, second job same core - resident weights (run 2; load 2.16 s) |
| 7900 XTX | full-step device, ABI 1.27 + fast nucleus | qwen9b Prompt+ | 48 tok | none | device (pos in buffer, graphed) | text | 6.43 | **coherent, verbatim 48-token text; 65.3 tok/s decode** (`z845_dev`, run 1; load 1.42 s) |
| 7900 XTX | full-step device, ABI 1.27 + fast nucleus | qwen9b Prompt+ | 48 tok | none | device | text | 7.20 | coherent, second job same core - resident weights; 65.3 tok/s (run 2; load 1.92 s) |

## One submission per step: ABI 1.27 step graphs (2026-11-24 evening, commit `5078485b0`)

The decode step is captured once (on the second T=1 step) into a `hipGraphExec_t` and replayed with a
single `hipGraphLaunch` per token. Two ABI changes make the capture legal: `QWEN_ATTN_PREP`/`ATTN_CORE`
take the position in an F32 device buffer instead of `desc.scalar` (scalar must be 0), and the backend
table gains `graph_begin/end/play/destroy` (sizeof 16+23*8, MINOR 27). The replay is ordered **after**
the token's embedding-row and position uploads on the same stream - playing before them replayed the
previous token's inputs and produced incoherent text (caught and fixed before banking). The split
matvec kinds also now serve every decode row: the old `rows >= 2048` gate left 32-row SSM projections
on 32 threads in the batch walk.

Measured decode: **mean 25.34 ms/token over 96 steps (2 jobs x 48) = 39.5 tok/s**, against 38.1 ms
(26.2 tok/s) for the direct-submission stage-D build and 3.25 s/token for the host-stage baseline
(**128x**). Job walls 9.16 / 10.16 s; both answers are the host baseline's verbatim 48-token text;
spill stayed under the 256 MiB floor; the second job uploaded embedding rows only (residency holds).
Per-step receipts: `2026-11-24-z845-step-graph-timing.txt` (upload ~0.8 ms + sync ~24.9 ms per step).

Steady-state kernel costs on this build (`2026-11-24-z845-kernel-cost-table.txt`, tight-loop
microbench, 300 iters, one sync - per-call-sync profiles idle the clocks and inflate ~8x):

```
q4 gate/up 12288x4096   0.071-0.088 ms   321-397 GB/s
q4 ffn_down 4096x12288  0.082-0.088 ms   ~346 GB/s
q6 ffn_down 4096x12288  0.090-0.101 ms   408-462 GB/s
q6 qkv     8192x4096    0.060-0.061 ms   ~450 GB/s
q6 head    248320x4096  2.106-2.129 ms   ~395 GB/s
graph node 1.2 us vs direct submission 6.8 us; fused+elementwise subtotal 2.54-2.72 ms/token
```

Attribution at 25.3 ms: GEMVs ~14 ms (latency-bound at 320-460 GB/s vs the card's ~960 GB/s peak),
fused+elementwise ~2.6 ms, ~470 graph nodes ~0.6 ms, uploads ~0.8 ms; ~5 ms still unattributed.
The gap to the 60 tok/s target (16.7 ms) is kernel bandwidth/latency, not dispatch anymore. A
4-rows-per-warp rewrite aimed at amortizing x re-reads regressed (q6 ffn_down 99 -> 266 us: fewer
warps = less latency hiding) and was reverted; parity stayed green throughout, which is how a stale
embedded code object masqueraded as a kernel regression for one build cycle - the DLL relink, not the
source, was the fix.

## Closing the gap to 60 tok/s: the sampling sort was downclocking the card (2026-11-24 night)

The ABI 1.27 step graph left decode at 25.34 ms (39.5 tok/s) with ~5 ms unattributed. The attribution
was wrong in two places, and fixing both landed the target:

1. **The synthetic step model counted half the ops.** It modeled 248 matvecs; a real decode step submits
   **474 ops** — gate and up are separate matmuls (64, not 32, across the 32 layers), plus the Q6_K body
   tensors. Corrected to the real per-kind counts (`hip_qwen_stage_test.cpp`,
   `what_a_realistic_step_graph_costs`), the synthetic reproduces the live graph bench exactly:
   13.81 ms vs 13.8 ms. The graph itself was never the missing 5 ms.

2. **The host sampler idled the GPU between steps.** Nucleus sampling did a full `std::sort` of all
   248,320 temperature-scaled logits every token — ~57 ms of host CPU work with the card idle. RDNA3
   drops clocks after ~50 ms idle, so the next step's 13.6 ms graph stretched to 18.7 ms. A synthetic
   idle-gap sweep nails it: 2/5/8/12 ms gaps keep sync at 13.3-13.4 ms; a 50 ms gap (50 rounds) pushes
   sync to 18.76 ms — the live 18.73 ms exactly. The "unattributed 5 ms" was a downclock penalty paid
   on the GPU because the host sorted too long.

**The fix** (`detail::nucleus_pick`, `native/core/src/qwen9b_text.cpp`): order only the nucleus prefix.
The top-p mass sits in a tiny fraction of the vocab, so `nth_element` to k=4096 + `sort` of that prefix
replaces the full-vocab sort; the softmax denominator is summed in index order (double rounding differs
only in the last bits, far below the cut threshold). A flat distribution whose nucleus exceeds k falls
back to a full sort, keeping that case exact. The ranking buffer is reused across tokens.

Measured on the final build (`Temp/z845/bench_66_final.log`, `core_serve.log`, 2 jobs x 48 = 96 steps):
**sample 8.59 ms, sync 13.75 ms, upload 0.69 ms, step mean 15.33 ms = 65.3 tok/s** (an earlier window
read 15.05 ms = 66.4 tok/s; run-to-run variance, both above the 60 target). Job walls 6.43 / 7.20 s;
both answers are the host baseline's verbatim 48-token text; the second job uploaded embedding rows only
(residency holds). Spill stays under the 256 MiB floor — the resident arenas are unchanged from the
stage-D run (11.7-13.5 MB shared, `VRAM_SHARED_LIMIT_MB = 0.0` respected) and the sampler's ranking
buffer is unpinned host RAM, not GPU shared memory.

**CI-linked guard (red-light/green-light):** `qwen9b_text.fast_nucleus_matches_full_sort_reference`
asserts the fast picker chooses the identical token to a reference full-sort nucleus across 28 cases —
vocab 64 / 5000 / 248320, temp 0.85 / 1.0 / 1.3, top-p 0.5 / 0.9 / 0.99, plus the flat-distribution
fallback — same RNG stream. The optimization changed speed, never the sampled support or choice.

Ruled out with measurements along the way: data values / denormals (random byte fill, no change),
allocation locality (separate per-weight buffers, no change), upload-before-play ordering, attention
position scaling (~0.2 ms), and a `hipDeviceScheduleSpin` flag (reverted — no effect on the idle gap).

## The whole-step device forward (stage D, 2026-11-24 late)

ABI 1.26 carries the seven kinds this path submits (`Q4_K_GEMM`, `Q6_K_GEMM`, `SILU_MUL`, `QWEN_GDN_CONV`,
`QWEN_GDN_HEADS`, `QWEN_ATTN_PREP`, `QWEN_ATTN_CORE`, `Q4_K_GEMV_SPLIT`, `Q6_K_GEMV_SPLIT`); the engine
(`q9b_dev_step`) allocates four resident arenas - work, per-layer F32 params, GDN conv/rec + KV state,
one logit row - and enqueues the whole step against them: one submission series per position-batch, no
per-op download, no per-op synchronize, one `synchronize` + one logits read per token. The decode step
runs **mean 38.1 ms (n=96, min 30.5 / max 50.0) = 26.2 tok/s**; the 82-position prefill runs as one
T=82 pass in ~3.9 s (batch GEMMs + the two fused GDN ops + prep/core over the whole prompt). The 48-token
enhancement lands 11.3-11.6 s end to end against the 406.46 s host-stage baseline (**36x**), and the answer
is the host baseline's verbatim: `A pristine, snow-laden forest clearing at dawn, where soft, directional
golden sunlight filters through a canopy of frosted pine branches, casting long, sharp shadows across a
thick blanket of undisturbed white snow. At the center, a`.

Spill meter during the run: `zethus-core` 5,712 MB dedicated / **11.7-13.5 MB shared** (below the 256 MB
runtime floor; `VRAM_SHARED_LIMIT_MB = 0.0` respected). Residency across jobs (handoff §4.1): the op
profile over two consecutive 48-token jobs on the same core shows 311 uploads / 5.13 GB once - the second
job uploaded embedding rows only.

Where the remaining 38 ms/token goes (`2026-11-24-z845-op-profile-device-stage-8tok.txt`, host wall per
call, 2 runs x 8+1 tokens): split matvecs `q6 4096x12288` 6.2 ms + `q4 12288x4096` 5.3 ms + `q4 4096x4096`
3.5 ms + head `q6 248320` 2.6 ms; the launch-rate-limited small ops (row_norm x34 3.7 ms, add x32 3.6 ms,
silu x16 2.6 ms, the two GDN stages 3.3 ms) are the next cut - the ~500-op step pays ~7-10 us each in
launch/scheduling the fused megakernel work would remove.

The two kernel regressions caught on the card during this increment and red-light-fixed: a warp-blocked
batch GEMM that dropped rows past 32 blocks per row (incoherent `for` answers, reverted), and the
ATTN_CORE gating with `gate*sigmoid(gate)` instead of `sigmoid(gate)` (caught by the one-hot
probability probe `probe_attn_core_deterministic`).

The last two rows are the same build and prompt at two token budgets. The 48-token answer is the
8-token one extended verbatim - `A pristine, snow-laden forest clearing at dawn, where soft, directional
golden sunlight filters through a canopy of frosted pine branches, casting long, sharp shadows across a
thick blanket of undisturbed white snow. At the center, a` - cut only by the budget, so generation is
coherent and deterministic on the device path. Fitting the pair, `T = 250.3 s + 3.25 s x tokens`: ~250 s
is the 82-position prompt prefill and the card path costs **3.25 s per token after that**.

The last two rows are the same eight tokens. The clean-HEAD build with every Q4_K and Q6_K tensor on the
card returns the identical sentence the host-head build returns - `A pristine, snow-laden forest clearing` -
2.69x faster, with `Temp/q9b_device_probe.txt` reading `Q4_K_GEMV + Q6_K_GEMV device path ON`.

The two noise rows are explained: they ran against a HIP plugin older than the kernel source. The leased
window that "proved" the kernel wrong (`native_gpu_gemm_check_20261124-050300.json`, 4 failures, worst
relative miss 1.778e+03) records `native_plugin_older_than_sources: true`, so it tested a stale code
object; the same suite built from HEAD passes 7/7 (`native_gpu_gemm_check_20261124-123500.json`) and the
checkpoint's own tensors agree with the host reference to 1.5e-05 absolute (`output.weight`
248320 x 4096), 1.1e-05 (`blk.0.attn_qkv` 8192 x 4096) and 1.9e-05 (`blk.0.ffn_down` 4096 x 12288) with
identical top-1 and top-5.

## llama.cpp reference on the same card and file (§3 step 0)

| GPU/SKU | Quant | Family | Steps | Lora(s) | Attention | Resolution | Seconds | Elapsed Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7900 XTX | Q4_K_M | qwen35 9B (llama.cpp ROCm) | 48 tok | none | device | tg48 | 0.522 | 91.89 ± 3.39 tok/s, pp82 1393.63 ± 618.09, build `dfdfca2`, `-ngl 99` (`Temp/z845/llama_bench_reference.log`) |

Same 5.37 GiB `Q4_K - Medium` tensor set (llama-bench reads the GGUF's own quant marks; the `-p 82 -n 48`
shape mirrors the enhance job's 82-position prompt and 48-token budget). This is the target's floor: the
card sustains ~92 tok/s decode and ~1394 tok/s prefill for this exact file, so 60 tok/s for the native
engine is a dispatch-and-stage-efficiency question, not a compute one. The Zethus baseline for the same
work is 3.25 s/token with the card 94.5% idle (table below) - a ~300x gap that lives entirely in how the
step is submitted, which is what the device kernels (§4.3) close.

## Where the remaining time goes

The 48-token coherent run on the device path (406.46 s, `2026-11-24-z845-op-profile-device-48tok.txt`):

```
total 22.168294 s over 14 kinds
  5.923091 s     32622 calls  5,708,432,738 bytes  upload
  3.509019 s        130 calls                     op q6_k_gemv rows=248320 cols=4096  (the lm head)
  2.980739 s     32370 calls    871,137,280 bytes  download
  2.367730 s      2080 calls                     op q6_k_gemv rows=4096  cols=12288
  2.140214 s      8320 calls                     op q4_k_gemv rows=12288 cols=4096
  1.464233 s      7280 calls                     op q4_k_gemv rows=4096  cols=4096
```

**The whole device bill is 22.17 s of a 406.46 s job - 5.5%.** The 130 head calls confirm the position
count read off the timings: 48 generated tokens + 82 prompt-prefill positions, one head matvec each,
27 ms apiece. Everything else follows the same shape - 680 uploads per token, because the engine hands
the card one weight row at a time and synchronizes after each, and that round-trip traffic is only
8.90 s of the job. 384 s (94.5%) is host-side math the GEMVs do not touch: the hybrid SSM scan and the
attention stage in `native/core/src/qwen9b_text.cpp`. **That is why this is not fast yet: the card is idle
94.5% of the job.** The fix is the whole step on the card - weights resident once at load, one submission
per step, device kernels for the scan/attention/norms/RoPE - scoped in
`docs/HANDOFF_2026-11-24_ENHANCER_ALL_ON_GPU.md`. Adding more per-row GEMV dispatch to this scheme is not
the lever; the per-row + per-synchronize scheme itself is.

The host-head build (743.6 s for the same 8 tokens) says the same thing from the other side: the card
removed 467.3 s, which is ~5.2 s for each of the 90 lm-head positions that run needs (8 generated + 82
prefill), because the host dequantizer walks 834 MB of Q6_K blocks per position. The head, not the body,
is the 2.69x.

For comparison, the same `ZETHUS_OP_PROFILE` on the host-head build
(`2026-11-24-z845-op-profile-host-head.txt`) - no `q6_k_gemv` rows at all, since only Q4_K was admitted:

```
total 66.470487 s over 9 kinds
 22.847783 s     19658 calls      3568436368 bytes  upload
 20.198317 s     19440 calls       453242880 bytes  download
  7.166619 s      5760 calls  op q4_k_gemv rows=12288 cols=4096
  5.931737 s      5040 calls  op q4_k_gemv rows=4096  cols=4096
  4.776527 s      4320 calls  op q4_k_gemv rows=32    cols=4096
  2.246773 s      1800 calls  op q4_k_gemv rows=8192  cols=4096
  2.064859 s      1440 calls  op q4_k_gemv rows=4096  cols=12288
  1.228188 s      1080 calls  op q4_k_gemv rows=1024  cols=4096
```

66.47 s of that 743.6 s job is device work and 43.05 s of it is the `upload` + `download` round trip
(19,658 calls each way), i.e. the headless build was already paying the round-trip tax without getting
the head's benefit. The isolated Q6_K matvec is not the cost either way - 20.9 ms for the head shape
(`31040 x 4096` measured at 2.615 ms and 48.6 GMAC/s, extrapolated), so 8 head matvecs cost ~0.17 s while
the host dequantizer behind them costs ~467 s.

## Device op accuracy on the card (leased runs, receipts in `outputs/receipts/`)

| GPU/SKU | Quant | Family | Steps | Lora(s) | Attention | Resolution | Seconds | Elapsed Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7900 XTX | Q4_K | q4_k_gemv vs host op | 5 cases | none | n/a | to 1024 x 2048 | 03:20:31 | PASS (`native_gpu_gemm_check_20261124-032031.json`) |
| 7900 XTX | Q6_K | q6_k_gemv vs host op | 6 cases | none | n/a | to 248320 x 4096 | 05:03:00 | void: `native_plugin_older_than_sources=true` (`...-050300.json`) |
| 7900 XTX | Q6_K | q6_k_gemv vs host op | 6 cases | none | n/a | to 248320 x 4096 | 12:22:58 | FAIL 1/6: synthetic head, 1.434e-03 on a cancelled row (`...-122258.json`) |
| 7900 XTX | Q6_K | q6_k_gemv, checkpoint bytes | 7 cases | none | n/a | head + 2 body tensors | 12:32:27 | PASS, worst slip 1.5e-05 (`...-123227.json`) |
| 7900 XTX | Q6_K | q6_k_gemv vs host op | 7 cases | none | n/a | to 248320 x 4096 | 12:35:00 | **PASS 7/7** (`...-123500.json`) |

The 12:22:58 failure was the fixture, not the kernel, and it was fixed by making the bound see the row's
own magnitude instead of guessing at it: the synthetic 210-byte blocks are random bytes, so their logits
range from a cancelled 0.15 to 1305, and float32 accumulation over 4096 terms drifts by ~5e-06 of the
magnitude carried - three orders below the ~1.0 one mis-read scale byte moves an output by, which is what
the bound still catches.

The 303 s profile from the stale-plugin run stands on its own terms and is kept here for the byte counts:
22662 uploads moved 5,503,305,058 bytes in 9.607 s, 22410 downloads moved 603,095,040 bytes in 2.112 s,
and the whole device bill was 21.29 s of the 303.06 s job. `load_seconds` (0.259 to 0.405 s) is metadata
only: `Qwen9bEngine::load` reads the header and probes the op kinds, while the packed blocks upload lazily
inside the first forward and are billed to generation, not to load.
