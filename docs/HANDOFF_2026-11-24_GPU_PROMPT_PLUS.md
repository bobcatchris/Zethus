# HANDOFF — 2026-11-24 — Prompt+ must run on the GPU (unfinished)

## 0. The one thing to know first

Prompt+ still runs on the **CPU** (~3 s/token, ~23 min per full rewrite). The GPU work was started but
**never actually executed**: every attempt to test it was blocked by the launcher's plugin-freshness
guard, so the last measured enhance (1423 s) used the old host-scalar core. Do not claim the GPU path
works. Do not tell the owner it works.

## 1. What is landed (local `main` only; nothing pushed)

- `9d9834e94` — the whole all-native chain (Z-843/844/845): Prompt+ native + `prompt.enhancer`
  e2e_verified, pictures.h3 e2e_verified for image_refs, judged receipts, desktop launcher wired to
  `S:\Zethus`. Card Z-845 is in Ready to Land.
- `54ad77129` — ABI 1.24 `ZETHUS_OP_Q4_K_GEMV` (kind 38): packed Q4_K blocks stay in device memory,
  a fused device dot dequantizes on the fly. Files: `native/abi/include/zethus/abi/backend.h`,
  `native/abi/check/abi_c_check.c`, `native/backends/common/include/zethus/backend/ops.hpp`,
  `native/backends/common/src/ops.cpp`, `native/backends/common/src/host_ops.cpp`,
  `backend/app/kernels/src/zethus_ops_kernels.hip`, `backend/app/kernels/src/zethus_ops_hip.cpp`,
  `backend/app/kernels/src/zethus_ops_cuda.cpp`, `native/core/src/qwen9b_text.cpp`,
  `native/core/src/ipc_engine.cpp`.
  `qwen9b_text.cpp` uploads each Q4_K weight once, calls the op per token, keeps the host cache only
  for the Q6_K output head and legacy backends; `ipc_engine.cpp` finally gives the enhance job a real
  backend context.
- `8f0c0f29e`, `035de95b2` — diagnostics: on load the core writes
  `[qwen9b] Q4_K_GEMV device path ON` or the exact refusal to stderr **and**
  `Temp/q9b_device_probe.txt`.

## 2. Why no measurement exists

The desktop launcher refuses to start when the HIP plugin file is older than the core file. I rebuilt
only the core after the last ABI change, so the launcher printed:

```
stale plugin zethus_backend_hip.dll: built 08:54:42Z, 10 minutes before the core (09:04:57Z)
nothing is left running: the core and the gateway this script started are being stopped
```

`Temp/q9b_device_probe.txt` does not exist. Port 31100 is free. That is the whole reason the owner
still sees the 23-minute CPU behaviour.

## 3. Exact next steps (copy/paste; do not skip a step)

```powershell
cd S:\Zethus
powershell -File native/tools/build.ps1 -Preset windows-msvc-release
powershell -File native/tools/build.ps1 -Preset windows-msvc-hip-release
Copy-Item Temp\build\windows-msvc-release\bin\zethus-core.exe        Temp\cores\hip-main\ -Force
Copy-Item Temp\build\windows-msvc-release\bin\zethus_backend_mock.dll Temp\cores\hip-main\ -Force
Copy-Item Temp\build\windows-msvc-hip-release\bin\zethus_backend_hip.dll Temp\cores\hip-main\ -Force
```

Then, for a short test, start the desktop launcher with the token budget cut (the env is inherited by
the core):

```powershell
$env:ZETHUS_QWEN9B_MAX_TOKENS = "8"
Start-Process powershell -ArgumentList "-NoProfile","-ExecutionPolicy","Bypass",`
  "-File","C:\Users\Christian\Desktop\Start-Zethus.ps1","-NoBrowser"
```

Fire one enhance (`POST /api/v1/prompt/enhance`, `prompt: "a fox in the snow"`, `mode: "text"`,
`model_id: "qwen-image-2.1-turbo-int8-convrot"`) and read:

1. `Temp/q9b_device_probe.txt` — must say `Q4_K_GEMV device path ON`. If it names a refusal, the
   cause is in the op registration (`zethus_ops_hip.cpp` kernel name / `supports`) or the ABI minor
   check in the freshly copied plugin.
2. The job's seconds. ON should be orders of magnitude faster than 1423 s. Actually ~3 s/token
   means the op is still not being called from `q9b_matmul`.

## 4. Known remaining work after the probe is ON

- The GGUF's `output.weight` is Q6_K, not Q4_K, so the 248k-vocab lm head still uses the host bf16
  cache (~1 s/token). Add a device path for it (reuse `DEQUANT_Q6_K` + the existing GEMM op, or a
  fused Q6_K GEMV) before quoting any tokens/s.
- Upload of ~5 GB of packed blocks is one-time but slow; measure it separately and report it as load
  time, not per-token time.
- Re-run `tools/ops/ci_check.py` and `tools/ops/native_suite.py` after the ABI bump — they have NOT
  been re-run since `54ad77129`. `qualification_test` has pre-existing receipt-path failures from
  other lanes' receipts missing in this worktree.
- Add a native test that checks the Q4_K GEMV device result against the host op (abi 1.24) before
  raising any claim or moving the card to Done.

## 5. Owner state

Angry and waiting for a working GPU enhancer; do not spend time on launcher auto-restart tricks —
the owner can launch the server personally. Keep changes local until he asks to push. Z-845 stays in
Ready to Land; the owner moves cards to Done.

## 6. What actually happened on 2026-11-24 (supersedes §0 and §2)

Both presets were rebuilt, `zethus-core.exe` + `zethus_backend_mock.dll` (windows-msvc-release) and
`zethus_backend_hip.dll` (windows-msvc-hip-release) were copied to `Temp\cores\hip-main\`, and the
launcher started against the HIP backend. `Temp\q9b_device_probe.txt` now reads
`Q4_K_GEMV + Q6_K_GEMV device path ON`. §2's stale-plugin block is gone. **The GPU enhancer still does
not work**, for two separate reasons, both measured:

**a) The answer could vanish (fixed).** A 320-token enhance (`zethus_job_enh_384386d26`, 04:21) came back
`completed` with `seconds 0.0` and the caller's own prompt echoed as the enhancement, after 1254 s of
wall time. Root cause: byte-level BPE keeps one UTF-8 byte per token, so an answer cut by the token
budget can end inside a multi-byte character. `Tokenizer::decode` handed those raw bytes back, the core
wrote them into the `result_json` payload, the gateway could not decode it, and
`messages._outcome_dict` swallowed the `UnicodeDecodeError`, so the completion arrived with no `result`.
Fixed red-light/green-light (`d226e328f`): `drop_incomplete_tail` in `native/tokenizers/src/tokenizer.cpp`
(the new `qwen_decode_never_returns_truncated_utf8` case in `native/tests/core/tokenizer_test.cpp` is the
red light), and the gateway now fails the job instead of answering with the prompt
(`native_client.run_enhance_prompt`, `worker._enhance_prompt_body`;
`tools/ops/probe_enhance_payload_integrity.py`, wired as stage 15 `0c3` of `ci_check.py`, pins both).

**b) The device path emits noise (open).** The same 8-token prompt produced
`A pristine, snow-laden forest clearing` on the 03:24 core (Q4_K on the card, lm head still on the host)
and `Gewinner Chơiかつouce éves chốn閱狸` on the 04:54 core, whose only difference is that the Q6_K output
head moved to the card (`f1c213be4`). A 320-token run on that core (`zethus_job_enh_45802d771`, 1302.39 s)
is the same noise. So the Q6_K head is the bisect point, and `hip_q6_k_gemv_test` never saw it: its
accuracy shapes stopped at 1024 x 2048 while the head is 248320 x 4096, and the whole-head case that did
run measured only time. `the_whole_head_matches_the_host_reference` now holds the real shape against the
host reference. Until that passes, do not tell the owner the GPU path works.

**c) Where the time actually goes (measured, and it is not the matvecs).** `ff2cc0ec2` puts
`load_seconds` beside `seconds` in the enhance result and resets/flushes `ZETHUS_OP_PROFILE` around the
enhancer. The 8-token profile (warm file cache) breaks a 303.06 s job down as **21.29 s of device work**:

```
9.607 s   22662 calls  5,503,305,058 bytes  upload
2.492 s      90 calls                        op rows=248320 cols=4096   (the Q6_K head)
2.278 s    2880 calls                        op rows=4096  cols=12288
2.112 s   22410 calls    603,095,040 bytes   download
1.615 s    5760 calls                        op rows=12288 cols=4096
```

Two things follow. `load_seconds` is 0.405 s because `Qwen9bEngine::load` only reads metadata and probes
the two op kinds — the 5.5 GB of packed blocks is uploaded lazily inside the first forward, so §4's "upload
is one-time, report it as load time" is true of the bytes but they are billed to generation, not to load.
And ~282 s of the job is host-side math that the Q4_K/Q6_K GEMVs do not touch (the hybrid SSM scan and the
attention stage in `qwen9b_text.cpp`), which is why putting the weights on the card changed the wall time
of a token by almost nothing: 4.45 s/token on the host core, ~4.5 s/step on the card. **Prompt+ being slow
is not a weight-dequant problem.** Moving the matvecs was necessary but is not the lever; the next card
should profile the host stage of one step before optimizing anything.


## 7. The GPU path works — §0's guardrail is retired (2026-11-24, later same day)

`commit 41a870772` re-admits the Q6_K tensors to the card and `commit 6fa134ce6` files the receipts.
The two open items in §6 close as follows.

**b) closed — the device path was never emitting noise from the kernel.** Both §6 b) rows (303.06 s and
1302.39 s of noise) ran against a HIP plugin older than the kernel source: the leased receipt that
"proved" `zethus_q6_k_gemv_f32` wrong, `outputs/receipts/native_gpu_gemm_check_20261124-050300.json`,
carries `native_plugin_older_than_sources: true`. It tested a stale code object and is void. Three pieces
of evidence replace it:

- `hip_q6_k_gemv_test` built from HEAD passes **7/7** under lease (`...-123500.json`).
- The same suite against the **checkpoint's real bytes** passes: `output.weight` (248320 x 4096),
  `blk.0.attn_qkv` (8192 x 4096) and `blk.0.ffn_down` (4096 x 12288) agree with the host reference to
  1.5e-05, 1.1e-05, 1.9e-05 absolute with identical top-1 and top-5 (`...-123227.json`).
- A live enhance on that build, `zethus_job_enh_53740e01e`, returns the identical sentence the host-head
  build returns — `A pristine, snow-laden forest clearing` — in **276.3445 s for 8 tokens** (load 0.259 s)
  with `Temp/q9b_device_probe.txt` = `Q4_K_GEMV + Q6_K_GEMV device path ON`. Same 8 tokens on the
  host-head build: 743.6067 s (`enh_6579777f3`). **2.69x faster, same text.**
- A 48-token run on the same build, `zethus_job_enh_995032cff` (406.4618 s, load 0.337 s), returns that
  sentence extended verbatim into a full cinematic description and stops only at the budget:
  *"...at dawn, where soft, directional golden sunlight filters through a canopy of frosted pine branches,
  casting long, sharp shadows across a thick blanket of undisturbed white snow. At the center, a"*.
  Generation is coherent and deterministic on the device path, not just the first token.

One fixture was corrected on the way, per the owner's standing rule (fix the fixture, never weaken the
gate): `the_whole_head_matches_the_host_reference` compared against an absolute bound while the synthetic
210-byte blocks are random bytes whose logits range from a cancelled 0.15 to 1305. `gguf_matmul`
(`qwen9b_text.cpp:171-203`) accumulates in **double**, so the card's float32 accumulator legitimately
drifts by ~5e-06 of a row's magnitude. The bound is now scale-aware
(`bound = 1e-5 * max(1, row range)`) and still catches the failure it was written for — a single mis-read
scale byte moves an output by ~1.0, three orders above it.

**§0's instruction ("do not claim the GPU path works") is discharged** for the kernel and the device path.
`tools/ops/ci_check.py` was GREEN end-to-end at 12:32 (`Temp/ci_z845_revert.log`), stage 14 included, and
the suite ran standalone again on the final tree — but the CI re-run **on final HEAD came back
[VERDICT: RED]** on one item that had been green 15 minutes earlier (`probe_device_counters.py --mutants`,
child crash 0xC0000005 x6; `Temp/z845_ci_final.log`). Only docs and benchmark files landed in between, and
`tools/ops/native_suite.py` standalone was 27 passed / 0 failed on the same native sources
(`Temp/z845_native_suite.log`). That crash is triaged in **§0 of
`docs/HANDOFF_2026-11-24_ENHANCER_ALL_ON_GPU.md`** and it blocks landing.

**c) refined — the device is 5.5% of the job; the host stage is the whole remaining cost.** The 48-token
device-path run profiles at **22.168 s of device work in a 406.462 s job**
(`benchmarks/7900 XTX/2026-11-24-z845-op-profile-device-48tok.txt`): 5.923 s / 32,622 calls of upload
(5.71 GB) and 2.981 s / 32,370 calls of download — 8.90 s of round trips, because the engine hands the card
one weight row at a time and synchronizes after each — and 130 `q6_k_gemv rows=248320 cols=4096` head calls
in 3.509 s (27 ms apiece). Those 130 calls are the position count: 48 generated tokens + 82 prompt-prefill
positions, which is what the timing fit says too (`T = 250.3 s + 3.25 s x tokens`). The host-head build
agrees from the other side: 66.47 s of a 743.6 s job
(`...-op-profile-host-head.txt`), and the 467.3 s the card removed is ~5.2 s for each of that run's 90
lm-head positions — the host dequantizer walks 834 MB of Q6_K blocks per position, which is why the head,
not the body, was the 2.69x.

That host stage is the whole remaining cost, and the fix is **not** "tune the host loop": it is to put the
step on the card — weights resident in VRAM once at load, one command-buffer submission per step with no
synchronize between matvecs, and device kernels for the GDN scan, attention, norms, RoPE and the gate/up
activation. That is scoped in **`docs/HANDOFF_2026-11-24_ENHANCER_ALL_ON_GPU.md`** (target: llama.cpp-class
~30-60 tok/s on this file, prefill in one pass instead of 82 single-position walks). Adding more per-row
GEMV dispatch to the current scheme is not a lever — it is the scheme that is wrong.

**§4's QA gate, half closed:** `tools/ops/native_suite.py` standalone — **27 passed, 0 failed, build ok,
117.5 s** (`Temp/z845_native_suite.log`; the two `NOT IN THIS TREE` names are other lanes' LTX cards, not
failures). `tools/ops/ci_check.py` was GREEN at 12:32 (stage 14 included) but **RED on final HEAD** on
`probe_device_counters.py --mutants` — see the paragraph above, and §0 of the new handoff.
The stack is stopped and the GPU lease is released.

**Still open:** Z-845 stays in Ready to Land — only the owner moves a card to Done; nothing is pushed.
The host-stage optimization (above) is new work, not this card.
