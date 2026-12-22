# 7900 XTX (M4) — Krea2 on the native-only branch: device A/B, cancel, LoRA, Prompt+ (2026-12-21)

Night of 2026-12-21 to 2026-12-22. Branch `work/native-fallback-removal-krea-prompt-plus` (`5b2ce3b09`, 56 commits over
public `main` `492c6142b`), HIP preset `windows-msvc-hip-release`, Studio stack through
`tools/ops/start_zethus.ps1 -Backend hip` under its own lease, one job at a time.

Held fixed for every generation: prompt "a red cube on a white table, studio lighting", seed 42, 8 steps, 1024x1024, no
preset, Prompt+ off. Guided Raw adds cfg 3.5 and the negative "blurry, low quality, distorted".

Every generation went through `tools/ops/run_generation_test.py` and was judged by `tools/ops/native_receipt_judge.py`
without `--allow-staged-text`. The exceptions are the two reference jobs and the first Studio picture (job records only, see
"Not verified"). The raw rows are the three files beside this record: `_runs.jsonl` (every judged run),
`_prompt-plus.jsonl`, `_reference-jobs.jsonl`.

## Metric table

| GPU/SKU | Quant | Family | Steps | Lora(s) | Attention | Resolution | Seconds | Elapsed Time |
|---|---|---|---|---|---|---|---|---|
| 7900 XTX | quanto_bf16_int8 | krea2_turbo | 8 | | sdpa | 1024x1024 | - | 19.4 s warm; 28.5-29.6 s fresh core, model file cached; 46.8 s after other models |
| 7900 XTX | int8_convrot | krea_noct | 8 | | sdpa | 1024x1024 | - | 54.7 s, first load |
| 7900 XTX | quanto_bf16_int8 | krea2_raw | 8 | | sdpa | 1024x1024 | - | 50.2 s, first load |
| 7900 XTX | quanto_bf16_int8 | krea2_raw | 8 | | sdpa | 1024x1024 | - | 46.9-51.3 s fresh core (guided); 38.2 s warm |
| 7900 XTX | quanto_bf16_int8 | krea2_raw | 8 | | sdpa | 1024x1024 | - | 45.3-46.3 s fresh core, staged tail on (diagnostic) |
| 7900 XTX | quanto_bf16_int8 | krea2_turbo | 8 | Krea2_TextFusion_Refusal_Reduction 1.0 | sdpa | 1024x1024 | - | 49.8 s first load; 22.3 s warm |
| 7900 XTX | quanto_bf16_int8 | krea2_turbo | 8 | | sdpa | 832x512 | - | 32.1 s with one reference picture |
| 7900 XTX | quanto_bf16_int8 | krea2_turbo | 8 | krea2_style_reference 1.0 | sdpa | 832x512 | - | 37.9 s with one reference picture |
| 7900 XTX | quanto_bf16_int8 | krea2_turbo | 8 | | sdpa | 1024x1024 | - | 31.6 s warm with Prompt+ inline; 46.1 s with the image model loaded after it |
| 7900 XTX | GGUF Q4_K_M (Qwen3.8-9B Heretic) | Prompt+ | - | | - | text only | - | 10.1-10.4 s a rewrite with no thinking; 12.2-12.4 s with Brief (64) |

Elapsed Time is dispatch to the finished event as the receipt runner times it. Warm means the model was still loaded from
the job before (the core's one model-cache slot); fresh core means a new process with the model file still in the OS file
cache; first load means the file came from disk. The first job of a fresh stack is slower still (the Studio's first picture
took 47.5 s for Turbo), and the first run on a freshly built binary carries about 20 s of warm-up in its first steps
(`tailfix_A1`: 70.6 s end to end, 3.89 s median step).

## Steady step time

Medians of steps 2 to 8, the number the A/B series compare.

| Run | Blocks resident / streamed | Steady step |
|---|---|---|
| krea2_turbo, plain | 28 / 0 | 1.48-1.57 s |
| krea_noct | 28 / 0 | 1.57 s |
| krea2_raw, own recipe (one leg) | 28 / 0 | 1.50 s |
| krea2_raw, guided: two legs | 26 / 3 | 3.85-3.97 s |
| krea2_turbo with the TextFusion LoRA | 26 / 3 | 1.91-1.94 s |
| krea2_turbo with one reference picture, 832x512 | 28 / 0 | 2.95 s (denoise phase over 8) |
| the same with the style_reference LoRA | 23 / 5 | 3.35 s (denoise phase over 8) |

## Invariant readings

- **Shared GPU spill: 0.0 MB** on all 45 judged receipts, against the 0.0 MB limit (`AGENTS.md` rule 4). The core's raw
  shared counter (188.5 MB on an inline Prompt+ job) is its pinned host memory plus the runtime's floor, which the guard
  subtracts.
- **Peak dedicated memory**, the receipt runner's own OS sample of the core process: 17464-19263 MB against the 20876 MB
  cap. The highest reading is an inline Prompt+ job (the writer and the image model hand over); guided Raw reads 18836 MB,
  Turbo 18402-18622 MB, the staged tail 18030-18836 MB. The smallest headroom seen is 1613 MB.
- **Memory profile 4** (the model layer) on every job.

## The three diagnostics

Each series is A A B A B A B on a fresh core for every run, so no arm is warmer than the other. A pair is B against the A
just before it. The picture's bytes were identical in every arm of every series.

**`ZETHUS_VECTOR_PACK=packed`** (one copy for a block's four norm vectors), Turbo, fully resident.

| Pair | A (off), step | B (on), step | B against A |
|---|---|---|---|
| A1, A2 | 1.4849, 1.4932 | | +0.56% (A/A noise) |
| A2, B1 | 1.4932 | 1.5064 | +0.88% |
| A3, B2 | 1.4943 | 1.4754 | -1.26% |
| A4, B3 | 1.4836 | 1.4895 | +0.40% |

Median +0.40%, inside the A/A noise. The HIP fixture shows the copy count drop as designed (four uploads 15.4 us; the pack
1.4 us and one upload 5.7 us), which is about 10 us a block against a 1.5 s step. No gain to ship: it stays off.

**`ZETHUS_CFG_BLOCK_MAJOR=1`** (a guided step's two legs block-major, each streamed block loaded once a step), guided Raw.

| Pair | A (off), step | B (on), step | B against A |
|---|---|---|---|
| A1, A2 | 3.8616, 3.9063 | | +1.16% (A/A noise) |
| A2, B1 | 3.9063 | 5.0018 | +28.0% |
| A3, B2 | 3.9748 | 4.9204 | +23.8% |
| A4, B3 | 3.8891 | 4.9605 | +27.5% |

The physical reload count halves as designed (47 tail reloads a job down to 23), and the step gets slower anyway: median
+27.5%. The cause is `H3Block::Impl::ensure_scratch`: it synchronizes the device and rebuilds a block's scratch set every
time the token count changes, and two legs of different lengths change it 56 times a step. With two legs of the same length
(the negative prompt set equal to the positive, one pair) the same switch reads 3.7441 s to 3.3560 s, **-10.4%**. It stays
off; a second scratch slot in `H3Block` is the follow-up that would make it pay on real prompts.

**`ZETHUS_TAIL_PREFETCH=1`** (the Krea tail staged ahead of its run), guided Raw.

As built at `0bc3caca1` it staged every block, the pinned ones too (431 staged blocks for a three-block tail, eight steps):

| Pair | A (off), step | B (on), step | B against A |
|---|---|---|---|
| A1, A2 | 3.8959, 3.8828 | | -0.34% (A/A noise) |
| A2, B1 | 3.8828 | 5.4854 | +41.3% |
| A3, B2 | 3.9092 | 5.5488 | +41.9% |
| A4, B3 | 3.8509 | 5.4519 | +41.6% |

After `5b2ce3b09` (47 staged blocks, the tail's own; 0 serial reloads):

| Pair | A (off), step | B (on), step | B against A |
|---|---|---|---|
| A1, A2 | 3.8855, 3.8840 | | -0.04% (A/A noise) |
| A2, B1 | 3.8840 | 3.3996 | -12.5% |
| A3, B2 | 3.8604 | 3.3459 | -13.3% |
| A4, B3 | 3.8538 | 3.3395 | -13.3% |

Median **-13.3%** on a guided step. The denoise phase goes from 40.1-40.4 s to 36.0-36.7 s and a fresh-core job from
49.5-50.1 s to 45.3-46.3 s end to end (`tailfix_A1` left out: the first run on the new binary). It costs one standby block of
memory (the core's own device peak 18469 MB to 18938 MB). This is the only diagnostic with a measured gain, and only on this
card and this route; it is still off by default and the decision is the owner's.

## Two bugs the device run found

- **`d82dbd95b`, HIP copy counters.** On the card, `hip_transfer_test` and the adapter disagreed: a synchronous upload was
  counted as an asynchronous call as well, so `copy_stats()` was refused as contradictory ("4 submissions and 0 copies for 8
  successful uploads"). `hip_async_upload_test`: 10 run, 2 failed at `0bc3caca1`; 10 run, 0 failed after the fix.
- **`5b2ce3b09`, the staged tail.** As above: it staged pinned blocks. Mock test red (5 staged against 3), then green; the
  strict Krea DiT suite 18 run, 0 failed, 640 s; its time limit is 900 s now.

## Cancel, then a healthy next job

| Job | Cancel asked | Acknowledged | Job ended | The next job |
|---|---|---|---|---|
| guided Raw, serial tail | step 3 of 8 | 0.7 ms | `job_cancelled` 3.843 s after the trigger, one terminal event | judged native pass, warm, 3.98 s a step, 38.2 s |
| guided Raw, staged tail | step 3 of 8 | 0.5 ms | `job_cancelled` 3.344 s after the trigger, one terminal event | judged native pass, warm, 3.31 s a step, 32.9 s |
| Prompt+ standalone, in prefill (5.0 s in, no token yet) | | 0.6 ms | `job_cancelled` 1.24 s later; the call answered 504 `job_cancelled` | two calls after it, both the same rewrites as before (13.7 s, 11.6 s) |
| Prompt+ standalone, in the thinking decode (11.0 s in, token 204) | | 0.5 ms | `job_cancelled` 0.80 s later, no token after it; the call answered 504 | two inline Prompt+ jobs and a plain Turbo job: all judged native passes, the plain picture the earlier plain picture's bytes |

A first cancel attempt used the word `denoising:3`, which the core never reports; the job ran to the end and the runner
rightly marked it FAIL (the one "NOT NATIVE" verdict in the count). The runner's help names the core's phase words now.

## LoRA, cold against warm

`Krea2_TextFusion_Refusal_Reduction:1.0` on Turbo: 26 blocks resident, 3 streamed. Cold 49.8 s and 1.94 s a step; warm
22.3 s and 1.91 s a step. Both pictures have the same bytes (`2ca8820029b13bd7`), so the adapter is folded exactly once on a
warm hit.

## Prompt+

Writer: the native Qwen 9B text decoder on the device (`decoder: device`). The weights are re-read for every standalone
call, so each time below includes that load. All three Krea2 families share one instruction sheet: the same prompt gives
the same rewrite on Turbo, Noct and Raw.

**Standalone route, zero against Brief 64, interleaved, Turbo** (`POST /api/v1/prompt/enhance`):

| Pair | Zero: thought / answer / end | seconds | Brief 64: thought / answer / end | seconds | Brief costs |
|---|---|---|---|---|---|
| 1 | 0 / 187 / none | 10.14 | 64 / 223 / capped | 12.18 | +2.04 s |
| 2 | 0 / 187 / none | 10.20 | 64 / 223 / capped | 12.18 | +1.97 s |
| 3 | 0 / 187 / none | 10.21 | 64 / 223 / capped | 12.27 | +2.06 s |

Leaving the control out gives exactly the zero result (0 / 187 / none, the same rewrite), so the Krea2 default is No thinking.
Noct and Raw read the same (zero 10.26 and 10.33 s; Brief 12.27 and 12.26 s). Every zero call returned one text and every
Brief call another, across the whole night.

**Prefill and decode** (the live socket's own timestamps; the route reports only a total):

| Arm | Load and prefill (announced to first token) | Decode (first token to job end) | Tokens | Per token |
|---|---|---|---|---|
| zero, twice | 7.57 s, 7.17 s | 4.53 s, 4.55 s | 187 | 19.55, 19.74 ms |
| Brief 64, twice | 7.08 s, 7.15 s | 6.57 s, 6.64 s | 287 | 19.77, 19.95 ms |

Brief 64 changes neither the load nor the prefill nor the token rate; it adds 100 tokens (64 of thought, 36 more of
answer), which is the 2 s.

**The two rewrites**, for judging quality (the route never returns the thought):

Zero:

> A single red cube sits centered on a smooth white table under soft studio lighting that casts a gentle shadow beneath it.
> The cube has a matte red surface with subtle reflections from the surrounding environment. The white table surface is
> clean and uncluttered, showing faint texture where the cube meets the edge. Behind the cube, a softly blurred background
> suggests a neutral gray backdrop typical of a studio setting. Overhead lighting creates a warm glow on the top face of the
> cube while the left and right sides show slight gradients of lighter and darker red tones. The bottom edge where the cube
> meets the table forms a crisp dark line defining its depth. No other objects or text appear in the frame. The composition
> is minimalist and balanced with the cube occupying the central third of the image. The overall palette is dominated by red
> and white with hints of gray and warm highlights. The image has a clean, professional look with smooth focus and even
> exposure throughout.

Brief 64:

> A small red cube rests centered on a clean white table, captured in a well-lit studio environment. The scene features a
> stark white tabletop surface that reflects subtle soft highlights from the surrounding light sources, while the red cube
> stands out with a saturated matte finish. Three-point studio lighting illuminates the object from the front and top,
> casting gentle, diffuse shadows beneath the cube that ground it firmly on the surface. The background is a seamless white
> void that blends into the table edge, creating a minimalist composition with no distractions or surrounding objects. The
> camera angle is eye-level and straight-on, offering a clear frontal view of the geometric form. The atmosphere is clinical
> and precise, with a neutral color temperature that enhances the vibrancy of the red object against the monochromatic
> surroundings. Soft shadows fall to the right side of the cube, indicating the primary light source direction. No
> additional props, textures, or secondary objects clutter the frame, maintaining a sense of isolation and focus on the
> singular subject. The image quality is sharp and clean, emphasizing the smooth geometry and solid color without any
> visible imperfections or digital noise.

**H3 still family** (`minimax_h3_image`, same short prompt): the control left out gives 0 thought / 153 answer / none in
10.31 s (the model opened no thought on this prompt); explicit 512 gives 187 thought / 180 answer / natural in 14.75 s, so an
explicit allowance above 128 is honoured and not clamped. Earlier the same night, with a longer prompt (rows not kept), the
left-out control stopped at exactly 128 (`capped`) and 512 ran to 153 (`natural`).

**Inline** (`prompt_enhancer: "T"` on a Turbo job): three job records at 31.0-33.0 s wall (the rewrite 10.1 s with no
thinking, 12.3 s with Brief 64; the generation itself 18.4-18.7 s), then two judged receipts: 31.6 s warm against 19.4 s
without Prompt+, 46.1 s when the image model had to be loaded after the writer. `prompt_enhancer_applied: true` on each. The
inline job record carries no thinking counts.

No thought text appeared in any response or on the socket.

## HIP fixtures, separately from Studio, under a lease

At `0bc3caca1`, then the async upload suite again at `d82dbd95b`:

| Fixture | Result |
|---|---|
| `hip_transfer_test` | 2 run, 0 failed (29.5 s); 576 MiB at 24.8 GB/s up, 16.6 GB/s down |
| `hip_memory_counter_test` | 5 run, 0 failed |
| `dit2d_gpu_test` | 9 run, 0 failed (290 s) |
| `hip_async_upload_test` | 10 run, 2 failed at `0bc3caca1`; 10 run, 0 failed at `d82dbd95b` |

## Not verified

- This card only (RX 7900 XTX, HIP, Windows). Nothing here was measured on a Linux or CUDA host.
- The staged tail's gain is measured on guided Raw at 1024x1024 only. A LoRA job (three streamed blocks, one leg), other
  sizes, 1.5K and reference jobs (five streamed) are unmeasured with it on.
- Block-major at equal leg lengths is one pair.
- The two reference jobs and the first Studio picture are job records, not judged receipts: the receipt runner has no
  option for a reference picture, and the job endpoint carries no memory readings. Their peak dedicated figures (15624 and
  16776 MB; 17871 MB) are the core's own.
- Prompt+: the prefill/decode split is read off the socket, not a core timer. Cancellation was exercised in prefill and in
  the thinking decode on the standalone route, not during the writer's load and not on the inline route. Image input ran
  once and described the cube poorly; it was not compared with `main`. The H3 long-prompt figures are not kept as rows.
- The Krea2 Brief default is not promoted: Brief costs about 2 s a rewrite, and which rewrite is better is the owner's call.
- No video family ran in this series.
