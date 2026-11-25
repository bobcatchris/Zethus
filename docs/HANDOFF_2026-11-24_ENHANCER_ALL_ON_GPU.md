# HANDOFF — get Prompt+ (Qwen3.5 9B enhancer) fully onto the GPU

Written 2026-11-24 by m4-agent on M4. Card: **Z-845** (stays in Ready to Land). Machine:
`windows+gfx1100`, AMD Radeon RX 7900 XTX 24 GB. Owner directive: the enhancer runs **on the card** at
**~60 tokens/s** (16.7 ms/token — a 48-token enhancement in well under a second of generation, prefill
included) on this checkpoint. It does not today: **3.25 s/token marginal with ~250 s fixed** and the GPU
busy **5.5%** of the wall time. Do not close this card on a percentage improvement — the whole step goes to
the device or the work is unfinished.

---

## 0. Do this first — CI is RED on the current HEAD (repo rule 11)

`python tools/ops/ci_check.py` on `ca6b756b1` (HEAD) → **[VERDICT: RED]**, one failing item:

```
[FAIL] probe_device_counters.py --mutants: exit 1
  [FAIL] MUTANT [stamped-allocated] turns A2 red - exit 3221225477, 0 FAIL line(s); A2 did not fail,
         6 attempts (5 crash re-run(s)); the child crashed on every attempt
         (exits [3221225477 x6])
  [PASS] the other five mutants (allocated-miscalculated, inactive-defaults-to-zero, manager-assumed-clear,
         counters-off-the-read, flush-without-the-read)
```

`3221225477` = `0xC0000005` access violation in the probe's child core, on every attempt. The same probe
was **6 of 6 killed** in the run at 12:32 (`Temp/ci_z845_revert.log` line 98) and **nothing in `native/`
changed between the two runs** — the only commits in between are docs and benchmark files
(`6fa134ce6`, `e21fe2ae0`, `6b89a584b`, `ca6b756b1`). So either the crash is environment-sensitive (the CI
run started ~15 s after `-Stop` tore down the stack that was holding the lease: stale
`Temp/native_core/zethus-sup-*.pid.json`, the card still winding down), or something on disk moved under
it. Logs: `Temp/z845_ci_final.log` (RED), `Temp/ci_z845_revert.log` (GREEN).

**Red-light/green-light, in this order:**
1. ~~Re-run alone on an idle card.~~ **DONE, and it is environment-sensitive:** on the idle card at ~12:58
   the probe is **[PASS] mutants: 6 of 6 killed** (`stamped-allocated` killed with 6 FAIL lines on the first
   attempt). Note that even the green run needed one crash re-run for `counters-off-the-event`, so the
   child's `0xC0000005` is a known flake that `stamped-allocated` happened to hit 6/6 times — because that
   CI run started ~15 s after `-Stop` tore down the stack that held the lease (card still winding down,
   stale `Temp/native_core/zethus-sup-*.pid.json` on disk).
2. So the fixture fix is the child's startup handshake, not the retry count: before launching a core,
   `probe_device_counters.py` must (a) confirm the pipe base `zethus-core` is free and the lease is
   acquirable, (b) discard pid files whose process is gone, and (c) settle/wait for the device to report
   idle rather than crash-re-run blind. A crash on every attempt must read as **"environment refused"**,
   not as a killed or surviving mutant — those are different verdicts and conflating them hides real
   faults. Do not weaken the assertion itself, and do not paper over a genuine access violation with more
   retries: get the child's stack under the sanitizer target in `native/tests/CMakeLists.txt` if the crash
   ever reproduces on an idle, lease-free card.
3. Re-run `python tools/ops/ci_check.py` after that fix; Z-845 needs a full GREEN on its own final HEAD.

Nothing else lands while this is red.

---

## 1. Measured baseline (use these numbers, do not re-derive them)

Same prompt (`"a fox in the snow"`, mode `text`), same build, two token budgets:

| build | tokens | seconds | fit |
| --- | --- | --- | --- |
| Q4_K on card, Q6_K head on host | 8 | 743.6067 | — |
| Q4_K + Q6_K on card (`41a870772`) | 8 | 276.3445 | `T = 250.32 s + 3.2529 s x tok` |
| Q4_K + Q6_K on card (`41a870772`) | 48 | 406.4618 | (from the pair above) |
| fully on host | 320 | 1423.2559 | 4.45 s/token |

`ZETHUS_OP_PROFILE` for the 48-token device run
([`benchmarks/7900 XTX/2026-11-24-z845-op-profile-device-48tok.txt`](file:///S:/Zethus/benchmarks/7900%20XTX/2026-11-24-z845-op-profile-device-48tok.txt)):

```
total  22.168294 s over 14 kinds        <- of a 406.462 s job = 5.5%
   5.923091 s   32622 calls  5,708,432,738 bytes  upload
   3.509019 s      130 calls  op q6_k_gemv rows=248320 cols=4096   (lm head, 27 ms each)
   2.980739 s   32370 calls    871,137,280 bytes  download
   2.367730 s     2080 calls  op q6_k_gemv rows=4096  cols=12288
   2.140214 s     8320 calls  op q4_k_gemv rows=12288 cols=4096
   1.464233 s     7280 calls  op q4_k_gemv rows=4096  cols=4096
   1.072673 s     6240 calls  op q4_k_gemv rows=32    cols=4096
```

130 head calls = 48 generated tokens + **82 prompt-prefill positions** — one position per head call, which
is what the timing fit independently gives. 680 uploads and 674 downloads **per token**.

**Where the 384 s of host time is:** everything except the weight matvecs, in
[`native/core/src/qwen9b_text.cpp`](file:///S:/Zethus/native/core/src/qwen9b_text.cpp) — token embedding,
the GDN/SSM recurrence, the full-attention stage, the MLP nonlinearity, the norms, RoPE, the bf16 weight
cache path (§"weight cache", line 226), the host `matmul` (line 442) and the sampler. Only two ops leave the
host today: `ZETHUS_OP_Q4_K_GEMV` (38) and `ZETHUS_OP_Q6_K_GEMV` (39), dispatched at
[qwen9b_text.cpp:381](file:///S:/Zethus/native/core/src/qwen9b_text.cpp#L381).

---

## 2. Why it is slow, stated exactly

Read the code before repeating my first wrong theory. **Every quantized rank-2 weight is already resident on
the card**: `q9b_matmul`'s device branch allocates a device buffer per tensor and uploads it once, keyed in
`impl.device_weights` ([qwen9b_text.cpp:353-360](file:///S:/Zethus/native/core/src/qwen9b_text.cpp#L353)).
The 32,622 `upload` calls are **not** weight traffic — they are the 16 KB activation vector of each of the
~32,390 op calls (≈249 op calls per position × 130 positions). Weights-in-VRAM is done; do not go build it again.

The job is slow for two reasons, and only one of them is on the card:

1. **~384 s (94.5%) is the host stage between the matvecs**, in
   [`native/core/src/qwen9b_text.cpp`](file:///S:/Zethus/native/core/src/qwen9b_text.cpp) — pure scalar C++,
   mostly `double`, with libm in the inner loop. At ~92 ms per layer per position, the pieces are:
   the 32-head GDN recurrence and its conv/state math (lines
   [749-865](file:///S:/Zethus/native/core/src/qwen9b_text.cpp#L749)), the tiled-head shuffles via
   `v_head_tiled` (409-415), `q9b_rms_norm_impl` / `l2norm_rows`
   ([422-460](file:///S:/Zethus/native/core/src/qwen9b_text.cpp#L422), double accumulators over 4096), the
   dense-f32 `matmul` (line 442) used off the quantized path, and the attention stage whose inner loops walk
   the whole context per position (`for t <= pos`,
   [934-956](file:///S:/Zethus/native/core/src/qwen9b_text.cpp#L934)) for 32 query heads. **This is where the
   20x lives.** Nothing about it is on the GPU, so no amount of added GEMV dispatch moves it.
2. **The card is used one op at a time, and every op is host-synchronized** (`impl.context->op` → upload x →
   launch → download y → return; the profile header states the synchronize). That costs 8.90 s of 406 — small
   today, but it is what prevents the card from ever being saturated once the stage math moves over, and it
   is why prefill runs as 82 single-position walks instead of one pass.

So the fix is ordered: **device kernels for the host stage (§4.3), prefill as matrix ops (§4.4), then remove
the per-op synchronization (§4.2).** Resident weights (§4.1) are already in the tree.

---

## 3. The target

Bandwidth-bound decode of this checkpoint: 5.78 GB of packed blocks at the 7900 XTX's ~960 GB/s ≈ **6 ms
per token ideal (~160 tok/s)**; a realistic ROCm GEMV decode is half of that, **~30–60 tok/s**, which is
what llama.cpp's ROCm/HIP backend gets on gfx1100 for a Q4_K_M of this size. **Acceptance is a tokens/s
number on this exact file, with spill 0.0 MB.** A 48-token enhance must land in single-digit seconds, not
406.

Reference to beat, measured on this machine before writing kernel code:

```bash
llama-bench -m ckpts/encoders/Qwen3_5_9B_Abliterated/Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf \
            -ngl 99 -p 82 -n 48        # or llama-cli -t … --mllama off, ROCm build
```

**llama.cpp is not installed on M4** (no `llama-bench`, `llama-cli` or `llama-server` on PATH; nothing
vendored in the repo — the `ggml_*` pages in `graph-vault/` are notes from a removed experiment, and
`Temp/comfy_llama.py` is an unrelated ComfyUI shim). So §3 step 0 is: clone and build it for gfx1100 under
`S:\Zethus\Temp\llama-rocm` (never C:, rule 2) with `-DGGML_HIP=ON --offload-amd-dir` or the prebuilt ROCm
7-zip for `gfx1100`, then run that command and file the numbers as the reference row. The owner's figure is
the target either way — **~60 tok/s for the enhancer on this checkpoint** — the llama.cpp run only tells us
how much of the gap is the memory-resident weights plus the one-submission-per-step discipline versus the
kernels themselves, so the work gets ordered by evidence instead of guesswork.

**~60 tok/s is the target for this card** and the acceptance row in `benchmarks/7900 XTX/` is written in
those units. `benchmarks/` (lanes `5070 Ti/`, `7900 XTX/`, `9070 XT/`) has no Prompt+ speed row faster than
the 3.25 s/token above, so the reference run is the first thing to bank — it says how much of the gap is
resident weights plus one-submission-per-step and how much is our kernels.

If llama.cpp's HIP path is at ~60 tok/s on this file, the architecture below is reachable on this card; the
job is to match it with our tuned Q4_K/Q6_K kernels, not to argue about it. Record that number in
`benchmarks/7900 XTX/` as the reference row.

---

## 4. The architecture change (this is the work)

### 4.1 Weights resident — already implemented, keep it that way

`q9b_matmul`'s device branch (lines 341-391) allocates and uploads each Q4_K/Q6_K tensor **once** into
`impl.device_weights`, on the card's 24 GB against 5.78 GB of blocks (~18 GB free for activations and KV),
staged through the pinned host buffers, which is legal under rule 4 — pinned host bytes are accounted in
`backend/app/engine/shared_accounting.py`, and a resident GPU allocation is not shared memory. What is **not**
yet proven is that residency survives across enhance jobs: check whether the engine and its HIP context are
cached between requests or rebuilt (compare the `upload` totals of two jobs in one server life) and make the
weight buffers, plus the activation arenas of §4.2, live for the whole engine rather than the job. The bytes
must stay **dedicated** VRAM — `probe_shared_accounting.py` and the lease receipts are the gate.

### 4.2 One submission per step, no synchronize in the inner loop

Today each op call is `upload x → launch → synchronize → download y` around `impl.context->op`, so the host
and the card alternate instead of overlapping. Change it to **one command buffer per forward step**:

- activations live permanently in device buffers (a small arena: hidden 4096, per-layer buffers, the KV and
  SSM state) instead of being allocated and refilled per call
  (`impl.device_x` / `impl.device_y`, lines 365-377);
- the step's kernels are enqueued back-to-back and the host waits **once per token**, or once per k tokens if
  the sampler allows;
- the GEMV ops take a batch dimension so prefill and multi-token steps are one launch, not 249.

That removes the 8.90 s of round trips and, more importantly, stops the card idling between ops once §4.3
moves the stage math over. Do it after §4.3's first kernel, not before — with the stage still on the host
there is nothing to overlap.

### 4.3 The rest of the step goes to the card (new HIP ops) — this is the 20x

The ABI is `native/abi/` (currently 1.25, kinds 31–39 in use). Add device ops and dispatch them from
`native/backends/hip/src/ops.cpp` + `native/backends/common/src/ops.cpp`:

| new op | replaces | note |
| --- | --- | --- |
| `Q4_K_GEMM` / `Q6_K_GEMM` (rows × batch) | the per-row GEMV | prefill and multi-token: same block layout, one workgroup per output row-group, float `d`/scale reads as in `zethus_q6_k_gemv_f32` |
| `RMS_NORM` | the host norm loops | 4096-wide, one block per row |
| `ROPE_QK` | host RoPE | the interleaved `[q|gate]` per-head layout — the layout bug fixed in the parity work is exactly the thing a kernel must encode; keep the host test as the oracle |
| `SILU_MUL` | the gate/up activation | elementwise |
| `SOFTMAX_ROWS` + `ATTN_STEP` (or `KV_APPEND` + `ATTN_GEMMs`) | the full-attention stage | KV in VRAM, causal mask |
| `GDN_SCAN` | the GDN/SSM recurrence | **the hard one.** It is sequential over positions. Ship it as a device kernel that owns the recurrent state (state stays in VRAM across tokens), and, for prefill, a chunked scan so 82 positions cost ~one pass, not 82. |
| `EMBED_LOOKUP` | token embedding | rows of `token_embd` |
| `SAMPLE_TOP_P` (optional, later) | sampler | logits are 248320-wide; a device top-k/top-p avoids shipping them back |

Every one of these lands the same way: **host reference in the core (already there), device kernel, and a
leased `native/tests/backends/hip_<op>_test.cpp` that checks card-vs-host on the checkpoint's real bytes**
(the pattern `hip_q6_k_gemv_test.cpp` now sets, including `the_checkpoint_tensors_match_the_host_matmul`).
Register the family host tests per rule 7 (globbed fragments), never a central list.

### 4.4 Prefill is a separate win, take it early

82 positions × ~3.1 s is 250 s of the 406 s job — prefill costs more than the 48 tokens do, because the same
single-position walk is repeated. Once `GEMM` and `GDN_SCAN` exist, prefill is one pass of matrix ops and the
fixed cost should fall from ~250 s to well under a second. Order the work by size: **the GDN scan, the
attention stage and `GEMM` (§4.3) come before the elementwise ops** — that is where the order of magnitude is.
Resident weights (§4.1) are already in the tree, and §4.2 only pays off after the first stage kernel exists.

### 4.5 Interim, only if the device work needs days: make the host stage honest code

The host stage is scalar C++ with `double` accumulators and libm in the inner loop (`matmul` line 442,
`q9b_rms_norm_impl` line 422, `l2norm_rows` line 455, the head loops at 749-956). Vectorizing those and
parallelizing over heads/layers with OpenMP is a known 5-20x on its own. It is **not** what the owner asked
for and it must not be presented as the GPU path — do it only as a labeled interim measurement (a row in the
benchmark table marked `host-simd`), never as the deliverable, and never let it become the reason the device
kernels get postponed.

---

## 5. How to measure it (do not skip)

- The card is only touched under the lease: acquire with `--min-dedicated-mb 3000`, release with `--agent`.
- Scrub `*_proxy` from the environment before launching the gateway/worker (known failure at worker init).
- Launch through the repo launcher, not the desktop shim: `tools/ops/start_zethus.ps1 -Port 31100` with
  `ZETHUS_QWEN9B_MAX_TOKENS=48 ZETHUS_OP_PROFILE=1`. **Rebuild both presets and copy
  `zethus-core.exe`, `zethus_backend_mock.dll`, `zethus_backend_hip.dll` into `Temp\cores\hip-main\` in
  that order** so the plugin mtime is ≥ the core's — the last false "kernel is broken" receipt
  (`native_gpu_gemm_check_20261124-050300.json`) came from a stale plugin
  (`native_plugin_older_than_sources: true`), and the launcher's stamp guard refuses a dirty build.
- `Temp/q9b_device_probe.txt` must read `Q4_K_GEMV + Q6_K_GEMV device path ON` (plus the new ops once they
  exist) before any seconds are quoted.
- Read the job record (`Temp/job_records/zethus_job_enh_*.json`) for `seconds`, `tokens`, `load_seconds`,
  `execution_mode: native`; the profile file for the per-op attribution. **Name every new op kind in
  `op_label`** (`native/core/src/backend_host.cpp`, the pattern `eede5bc52` set for kinds 31-39) or its rows
  print `op?` and the receipt is unreadable. **Report tokens/s, and put the
  rule-9 table in `benchmarks/7900 XTX/`** — the `Seconds` column is the core's `result.seconds`; add the
  profile's device-share line so nobody mistakes a fast card for a fast pipeline again.
- Spill must stay under the 256 MiB floor (rule 4). A resident 5.78 GB allocation must show as
  **dedicated**, never shared — if `vram` events show shared climbing, that is paging, and the job must be
  cancelled, not tuned around.
- Gate: `tools/ops/ci_check.py` (all stages) + `tools/ops/native_suite.py` (27/0 on the last run,
  `Temp/z845_native_suite.log`, 117.5 s) + the new leased `hip_*` device tests. Coherence gate: the
  48-token enhancement must still read like the current one — `A pristine, snow-laden forest clearing at
  dawn, where soft, directional golden sunlight filters …` — same top-1 ids, before any speed is claimed.

---

## 6. What is already true (do not redo it)

- The Q4_K/Q6_K kernels are **correct**: `hip_q6_k_gemv_test` 7/7 under lease
  (`native_gpu_gemm_check_20261124-123500.json`), and the checkpoint's own tensors agree with the host
  reference to 1.5e-05 (`output.weight` 248320×4096), 1.1e-05 (`blk.0.attn_qkv`), 1.9e-05
  (`blk.0.ffn_down`) with identical top-1 and top-5 (`...-123227.json`).
- The device path is live and 2.69× faster than the host head (743.6 → 276.3 s for 8 tokens), text
  identical, `Temp/q9b_device_probe.txt` ON.
- The truncated-UTF-8 empty-result bug is fixed red-light/green-light
  (`tokenizer.qwen_decode_never_returns_truncated_utf8`, 24/24;
  `tools/ops/probe_enhance_payload_integrity.py` in ci stage 15) — budget-truncated answers arrive whole.
- Decoder parity was proven against the real engine earlier (hidden/logits cos 0.9998, same top-5); the
  three stage bugs found there (transposed GDN read, Q-RoPE slicing, untied `output.weight`) are fixed.
  **Those semantics are the spec for the kernels in 4.3** — a device rewrite that changes them is wrong,
  even if it is fast.
- Commits on local `main` only: `54ad77129` (Q4_K GEMV), `8f0c0f29e`/`035de95b2` (probe naming),
  `eede5bc52` (profile names kinds 31–39), `41a870772` (Q6_K admitted, kernel proven), `6fa134ce6`,
  `e21fe2ae0`, `6b89a584b`, `ca6b756b1`. **Nothing is pushed. Only the owner moves a card to Done.**

## 7. Open question for the owner — RESOLVED 2026-11-24

**Owner decision: the acceptance model is the Qwen3.8 9B** —
`ckpts/encoders/Qwen3_5_9B_Abliterated/Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf` (5.78 GB, vocab
248320, `QWEN38_9B_TEXT_GGUF_FILENAME` in
[`backend/engine/shared/prompt_enhancer/assets.py`](file:///S:/Zethus/backend/engine/shared/prompt_enhancer/assets.py)).
The directory name `Qwen3_5_9B_Abliterated` is stale — the file inside is the Qwen3.8 9B, and that is
the model the native device path was measured on: **65.3 tok/s decode (15.33 ms/step, n=96), verbatim
48-token coherence x2** (commit `0240e2b39`, `benchmarks/7900 XTX/2026-11-24-z845-gpu-prompt-plus.md`).
The 60 tok/s target is met against the acceptance model, so no 4B reference run is required.

Not the acceptance model: the 4B on disk
(`ckpts/encoders/Qwen3_5_4B_Abliterated/Qwen3.5-4B-Abliterated-text-Q4_K_M.gguf`, 2.72 GB,
`QWEN35_VARIANT_4B`) is a different family (Qwen3.5, not 3.8) and was not requested. The Qwen3.8 **27B**
(`QWEN38_27B_*` in assets.py) is filename-only — no 27B gguf is present on M4 — and is out of scope.
