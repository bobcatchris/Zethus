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

## Where the remaining time goes

`ZETHUS_OP_PROFILE` for the 743.6 s host-head run (`2026-11-24-z845-op-profile-host-head.txt`):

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

66.47 s of a 743.6 s job is device work, and 43.05 s of that is the per-matvec `upload` + `download`
round trip (19658 calls each way: the engine hands one weight row at a time and synchronizes after each).
The Q6_K matvec itself is not the cost - the isolated head is 20.9 ms (`31040 x 4096` measured at 2.615 ms
and 48.6 GMAC/s, extrapolated) - so 8 head matvecs cost ~0.17 s while the host dequantizer behind them
costs hundreds. What is left after the device work is the host-side hybrid SSM scan and attention stage in
`native/core/src/qwen9b_text.cpp`, which no GEMV touches: that, plus ~5.4 s/token of round-trip overhead,
is the next optimization target, not more weights on the card.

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
