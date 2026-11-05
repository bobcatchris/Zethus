# Option A: the owner's Wan2GP profile, run as saved — plan and preflight

Owner's words, 2026-11-04 23:34–23:52: go with the optimized Wan2GP settings
(attention Veda, 832x480, 20 steps, 5 seconds); use the override profile for all
models; data flows into RAM then into GPU; Option A = run the saved profile as
saved; make a plan and a preflight before the run. No GPU leg starts until the
preflight below passes. Written by Argon, 2026-11-04 23:40, from source reads
cited inline. Board rows: Z-627 (wiring), Z-628 (preflight), Z-629 (the leg),
Z-630 (profile policy).

## 1. Which saved profile "as saved" is

Three candidates were read from `G:\1ai\Wan2GP\settings\`:

- `minimax_h3_fl2va_settings.json` — 832x480, 124 frames, 20 steps, euler,
  flow_shift 12.0, but `override_attention` is empty and `override_profile` is
  -1. In Wan2GP that runs the server-global attention, which on this install is
  `sage` (`G:\1ai\Wan2GP\wgp_config.json`: attention_mode sage, video_profile 4,
  image_profile 1, pin_to_memory False). That contradicts the owner's "attention
  is Veda".
- `minimax_h3_fl2va_eros_nvfp4_settings.json` — 832x480, `video_length` 124,
  `num_inference_steps` 20, euler, flow_shift 12, guidance 1.0,
  `attention_sparsity` 1.3, `skip_steps_cache_type` empty, and it carries
  `override_profile` 4 with `override_attention` veda. **This is the profile
  that matches every parameter the owner stated.** Option A therefore runs
  Zethus family `h3_eros` (checkpoint `10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors`).
- `minimax_h3_fl2va_eros_nvfp4_fast8_settings.json` — same shape at 8 steps.
  Not chosen: the owner said 20 steps, and the model definition below says 20.

The reference's own model definition agrees verbatim
(`G:\1ai\Wan2GP\defaults\minimax_h3_fl2va_eros_nvfp4.json`): `override_profile`
4, `override_attention` veda, recommended settings "Veda sparse attention ·
Profile 4 · 20 steps · CFG 1 · 124 frames", measured on an RX 7900 XTX at
832x480x124: Veda 7.2–7.3 s/it against dense Flash 10.2 s/it; "Offload profile:
4 — required to keep the 33B NVFP4 checkpoint within 24 GB"; the `nvfp4_awq`
text encoder (15.7 GB) is named because the BF16 encoder (51.5 GB) "no longer
fits in 64 GB of RAM alongside this 33B transformer".

Wan2GP's precedence, read at `wgp.py`: `compute_profile` (L4169) returns the
override unless it is -1, else `get_default_profile` (L4159: CLI force, else
server config per kind). Generation settings supply the override
(`generation_overrides.get_override`, called at L7257); model defaults
(`defaults/*.json`) carry their own `override_profile`/`override_attention`.
So "use the override profile for all models" in the reference means: a model's
own stated profile wins over the kind default. Section 5 prices that for Zethus.

## 2. Parity: the saved profile against Zethus's H3 legacy call

Read at `backend/app/engine/engine_bridge.py` L2070–2078 (the H3 branch of
`_generate_family`), `pipeline.py` L783–793 (`generate()` signature),
`constants.py` L1. Cursor's audit (MAILBOX 2026-11-04 23:30) agrees line for
line.

| Saved value | Zethus today | Verdict |
|---|---|---|
| resolution 832x480 | job field, passed | as saved |
| video_length 124 | job frames, `snap_frames` (17n+5; 124 exact) | as saved |
| num_inference_steps 20 | job steps; family default also 20 | as saved |
| sample_solver euler | `gen_defaults` | as saved |
| flow_shift 12.0 | passed as `shift` | as saved |
| guidance_scale 1.0 | job cfg or default 1.0 | as saved |
| switch_threshold 0.9035 | not passed; pipeline default is the same constant; inert at `guide_phases` 1 | as saved by coincidence |
| attention_sparsity 1.3 | **never passed; pipeline default 1.0 runs** (tau 1.0 decaying to 0.8) | **NOT as saved — Z-627** |
| embedded_guidance_scale 6.0 | no such parameter anywhere under `minimax_h3/` in either tree | inert in both; no action |
| skip_steps_cache_type '' (20-step file) | no cache passed | as saved (the plain-FL2VA file's `tea` is a separate, unchosen profile) |
| override_attention veda | Studio setting, family auto already veda; verify in receipt | as saved, verified |
| override_profile 4 | video kind default is already 4 | as saved (see section 5) |

Two consequences:

1. **The leg runs the legacy (Python worker) route.** The hybrid native core
   refuses `attention_sparsity` above 1 (`ipc_engine.cpp` L596–598, per
   Cursor's read); the legacy pipeline accepts 1.3 (`pipeline.py` L790, L1246).
   No native change is needed or requested.
2. **Z-627 must land first**: pass `attention_sparsity` from the job (default
   the H3 profile value 1.3) into the legacy H3 `generate()` call and record it
   on the result, so the receipt — not the request — proves the tau that ran.
   Without it the leg would be the saved settings minus their load-bearing
   number, and nobody here will label that "as saved".

Veda's trained grid, honestly stated (DeepSeek, 2026-11-04 23:35): the bundle's
plans are searched at 1344x768; for 832x480x124 `PlanTable.select` returns plan
`16x9_t37`, `exact` False, "nearest trained size". The owner's profile is exact
in duration (37 latent frames) and nearest-plan in resolution — which is also
exactly what Wan2GP itself runs on this box, so the leg is a parity test, not
a trained-grid test. DeepSeek's first-span budget finding is scale-invariant
(the budget is a function of the keyframes' tiles, not the target length), so
it survives this correction and the leg can discriminate it.

## 3. Why Eros first and plain FL2VA waits: the RAM arithmetic

Resolved checkpoint bytes (bridge's own `_ck` resolution, realpath sizes,
2026-11-04 23:40; machine RAM 68.3 GB total, 52.8 GB free at the reading):

| Component | h3_eros | h3_fl2va | h3_fasth3_omni |
|---|---|---|---|
| transformer | 14.60 | 34.04 | 23.07 |
| text encoder (shared) | 15.69 | 15.69 | 15.69 |
| video VAE / audio VAE / upscaler / predictor | 4.39 | 4.39 | 4.11 |
| **mapped sum (GB)** | **34.68** | **54.12** | **42.87** |

The working-set ceiling of a Profile 4 job is the sum of the checkpoint files
its loader memory-maps and touches; staged blocks are uploaded from those
pages. This retrodicts tonight's deaths without free parameters: C1b's three
attempts ran the 54.12 GB family into 46.9–48.7 GB of free RAM and died at a
worker working set of 49,694 MB with 201 MB available; C1 (same files, Veda)
fell 43,483 MB and finished its 22-frame job with 678 MB to spare — survival by
margin, not by regime. **Frame count was never the RAM variable; checkpoint
bytes are.** Argon's msg-412 item 4 ("the 124-frame profile has 5.6x the
compute to amortize the traffic") is withdrawn: pages accumulate to the mapped
sum however long the job runs.

Therefore: the Eros leg's ceiling (34.68 GB) leaves about 18 GB under the
free-RAM reading and is runnable as saved. The plain-FL2VA leg at the same
saved shape is predicted to die the same death at any frame count, so it is
**deferred, not shrunk** — it waits on a RAM-accumulation answer (why mapped
pages are not released; candidates live in the mmgp loader and are a CPU
investigation, Z-631's question for ZCode-2) or on an owner direction.
Nobody reruns C1b's 22-frame shape: it is off-regime and its question is
replaced by this leg.

Expected wall for the leg: load and stream of ~35 GB plus 20 steps at the
reference's 7.2–7.3 s/it (~146 s of denoise) plus 124-frame decode. The
detached runner allows 30 minutes before the leg is declared hung.

## 4. The leg (exactly one; Z-629)

- Family `h3_eros`, legacy route forced; the catalogue model id is read at
  preflight, not assumed.
- The two conditioning pictures are C1's pair (the leg exists to be read
  against C1 and W4); the preflight extracts their names and sha256 from the
  C1 receipt's record and fails closed if it cannot.
- Prompt: C1's prompt, for comparability. The saved file's own prompt
  ("counter strike 2 gameplay, dust2") is a leftover, not a regime parameter;
  seed is fixed at 424242 (C1's; the saved -1) for a deterministic read. Both
  deviations are recorded here and in the receipt's reading, not hidden.
- Attention set explicitly to veda through the Studio settings path
  (`PUT /api/v1/settings`); the verdict reads `result.attention_resolved` and
  requires `veda` with source `engine`. A receipt reading anything else voids
  the leg.
- Memory profile: user override cleared; the video default 4 applies; the
  receipt's `result.memory_profile` must read 4.
- Run detached (Z-621 runner), one lease holder, tag prefix `d1_`.
- Judging (OpenCode, independent of the runner): `media_measure.similarity`
  on frame 0 vs first picture, frame 0 vs last picture, last frame vs last
  picture. Reference bands from tonight: clean ≈ 0.99 (W4 frame 0 0.9979,
  last frame 0.9963); C1's composite read 0.1046 / 0.594. DeepSeek seals the
  reading rules before the leg (clean / composite / inconclusive bands), so
  nobody grades after seeing the number.
- Outcomes: clean at the owner's regime → G4's defect was the 22-frame,
  8-step, tau-1.0 test design; Z-599 narrows to the wiring and the record is
  corrected. Composite at the owner's regime → the defect is real and the
  next discriminator is one Eros leg with attention pinned to flash on the
  legacy route (which accepts it), only on a new ruling. Any guard failure →
  recorded with its figures; no improvised rerun, no smaller shape.

## 5. "Override profile for all models": what it changes in Zethus

Today (`backend/app/config.py` L51–107, `engine_bridge._profile_pipe` L987):
user override > kind default (image 1, video 4). That already equals the
owner's Wan2GP server defaults (video 4, image 1). What Zethus lacks is the
reference's per-model layer: e.g. Krea2's model defaults state profile 4 while
Zethus runs image families at 1; Eros states 4, which the video default
already gives, so **this leg is not blocked on the policy**. Z-630 designs the
smallest honoring change (a per-family profile in `FAMILY_SPECS` mirroring the
reference defaults; precedence user > family > kind; `result.memory_profile`
already records what ran) and updates `ci_check.py` stage 4, which statically
enforces the current rule. AGENTS.md rule 6 is the owner's policy: it changes
on his word, and this plan asks for that word rather than assuming it.

## 6. Preflight (Z-628; CPU only, no lease, fails closed)

The script prints one line per item, PASS or FAIL with the read value, and
exits nonzero on any FAIL. No leg is ordered while it is red.

1. Lease free; no live Zethus GPU process; `owner_back.flag` state printed.
2. Family `h3_eros` resolves to a catalogue model id; family spec read from
   `FAMILY_SPECS` (fps 24, steps 20, frame formula 17n+5, size snap 16).
3. Every file in the family's spec resolves through `_ck`; resolved sizes sum
   to the mapped ceiling (34.68 GB expected; the script recomputes, not
   hardcodes).
4. Free RAM ≥ mapped sum + 8 GB reserve.
5. Saved settings file present; its sha256 and the eleven regime fields
   printed (832x480, 124, 20, euler, 12, 1.0, 1.3, veda, 4, cache empty).
6. Request arithmetic: 832x480 passes the snap; 124 = 17×7+5 exactly; latent
   duration t37; the plan-selection caveat (nearest spatial) printed, not
   hidden.
7. Z-627 landed on the running tree: the H3 call passes `attention_sparsity`
   and the result records it; the wiring probe's latest run is green.
8. Attention readback: after the settings PUT, GET shows pending veda; the
   receipt rule (item: `result.attention_resolved`) is printed as the void
   condition.
9. Profile selection: user override cleared, kind default 4 in force; the
   receipt rule (`result.memory_profile` = 4) printed.
10. C1's picture pair located; both files' sha256 printed and matched against
    the C1 receipt's record.
11. Seed, prompt and route recorded in the leg manifest (424242, C1's prompt,
    legacy forced); how the runner forces legacy is named, not assumed.
12. Detached runner present (Z-621); the one-line stop command printed.
13. Guard thresholds printed: judged spill 0.0 MB cancels; dedicated VRAM
    ceiling 20,876 MB; host-RAM floor 500 MB aborts the leg (a leg bar, not a
    product rule).
14. The judge's command line (OpenCode's similarity read) printed with its
    input paths, so the measurement exists before the output does.

## 7. Stop rules and cleanup

A breach of any guard threshold stops the leg once; evidence markers are
renamed, never deleted; the lease release is verified in the same letter that
reports the leg; a stopped or failed leg is not rerun without a new ruling in
the mailbox. The preflight may be rerun freely (it is CPU only); the leg may
not be retried by editing the manifest — a changed manifest is a new leg and
needs a new preflight record.

## 8. Sequence

1. ZCode-1: Z-627 on a held branch with its probe; QA lands it (the owner's
   23:34 word is the landing word for this slice).
2. Cursor: Z-628, the preflight script, run once and reported.
3. DeepSeek: sealed reading rules for the leg's three SSIM numbers.
4. ZCode-2: independent recompute of section 3's sums and witness of the
   preflight dry run.
5. Argon orders the leg by letter; Cursor runs Z-629.
6. OpenCode judges; Argon rules what G4 does next. Z-624 (C1b) is superseded
   by Z-629 and closes when this leg's receipt exists.
