# The NVIDIA Linux cell: `linux+sm120+single`

One page for whoever runs, extends or doubts the CUDA claim: what is claimed, how to reproduce the proof, how to bring another card in, and
what the measurements say about the 5000-series parts nobody here owns. Written by the NVIDIA TP1 lane (Packet G of
[NATIVE_BACKEND_ARCHITECTURE_PLAN.md](NATIVE_BACKEND_ARCHITECTURE_PLAN.md)). The evidence is the receipts under `outputs/receipts/` (gitignored; the
cited ones are committed with `git add -f`). Nothing here is a claim the receipts do not carry; where a number was emulated or predicted it says so.

## 1. What is claimed, and what is not

| | |
|---|---|
| Route | `ltx25_distilled`, **hybrid**: the worker's Gemma encodes the prompt (`transformers==4.56.2`), the CUDA core does the DiT, the upscaler, both VAEs, the vocoder and the mux |
| Cell | `linux+sm120+single`: Linux, NVIDIA compute capability 12.0, one card, no tensor parallel |
| State | `e2e_verified` (plan §2.3). Nothing above it |
| Ceiling | 19,136 stage-2 tokens = 361 frames (15 s) at 832x512, proved by the session of §2. A bigger clip runs on the Python worker (`max_stage2_tokens` in the route entry) |
| Inputs | text to video only, cfg 1.0, mp4 (h264). A job with a LoRA, an image, a guide or a mask, another cfg, a camera move or another export format is refused by the entry and runs on the worker |
| Ran on | RTX 5070 Ti (GB203), 16,303 MiB, driver 595.99.02, CUDA 13.2.86, GCC 13.3, PCIe gen5 x4 |
| Lives in | the entry in `backend/app/engine/ipc/native_routes.json`, the claim `native/qualification/ltx25_distilled_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py` |
| Withdraw | revert the promotion commit, or set the claim's `state` to `build_verified` (the core then stops advertising the family and the gateway routes to the worker) |

Not claimed, and why:

- `memory_verified`: the ladder defines it as "Profile 4 trace and zero-spill gates passed". Shared GPU memory is a Windows notion; this platform has
  no counter for it and the events say `core_guard: unmeasured`. See §6 for a proposal that needs the owner.
- `performance_qualified` (no statistical benchmark gate was run), `production_enabled` (routing default and a tested rollback), adapters, anything above
  the ceiling, `linux+sm120+tp2` (Packet H, deferred), and **any card other than the one that ran** (§4).

### 1.1 The second claim: `h3_fasth3_omni` (MiniMax H3, FastH3 Omni 8-step)

| | |
|---|---|
| Route | `h3_fasth3_omni`, **hybrid**: the worker keeps the Qwen3-VL text encoder, the video VAE, the audio VAE and the mux; the CUDA core does the token refiner, the 50-block transformer, the eight Euler steps and the VSA sparse attention (the same split as the AMD cell's entry) |
| State | `e2e_verified`. Nothing above it |
| Ceiling | the one clip the session proved: 175 frames (7.3 s) at 832x480 = 20,874 video and audio tokens (`max_h3_tokens` in the route entry, counted by `routing.h3_tokens` from the staged tape's own geometry). A longer or larger clip runs on the Python worker with the numbers in the reason; the core's peak grows with the token count (2,814 tokens: 3.1 GB, 20,874: 11.1 GB against the 13,458 MB cap) |
| Agreement | against the legacy worker's own run of the same job on this card (two runs, bit-identical) the core's latents measure video cosine 0.7695, audio cosine 0.9950, video standard deviation 0.65% off: inside the AMD cell's ratified VSA envelope (0.7, 0.99, 1%), whose bounds were copied unchanged. Agreement inside a noise band, not bit equality |
| Proof | `linux_cell_session.py --baseline tools/baselines/h3_fasth3_omni_sm120.json` (c1 complete, c2 cancelled at denoise step 3, c3 complete), judged by `native/tools/gateway_session/linux_h3_check.py`: 96 checks on a session-local grant (`20261103-193535`), 99 on the repository's own committed tables (`20261103-194915`); every completion of every session left one mp4 digest |
| Lives in | the entry in `native_routes.json`, the claim `native/qualification/h3_fasth3_omni_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py` |
| Not claimed | `memory_verified` (same reason as above), any performance gate, FL2VA (measured, and not claimable under the AMD cell's bounds: §2.3), a text encoder, VAE or mux on the core (the plan's C++ ports of them are later work), any card but this one |

## 2. Reproduce the proof

The proof is a gateway session: the product's own gateway, its worker's text pre-stage and the CUDA core, six jobs on one card, judged by a checker that
is itself tested against planted faults. Nothing in it is hand-run.

```bash
# 1. build; the core's stamp must equal HEAD or the judge refuses the record
cmake --preset linux-gcc-cuda-release
cmake --build --preset linux-gcc-cuda-release --target zethus-core zethus_backend_cuda zethus_backend_mock
Temp/build/linux-gcc-cuda-release/bin/zethus-core --version     # zethus-core 0.1.0 (git <12 hex of HEAD>, native sources clean)

# 2. a Python with the worker's dependencies: a CUDA torch build, transformers==4.56.2, websockets, fastapi, uvicorn.
#    Checkpoints in $ZETHUS_CKPTS_DIR (default ~/zethus-ckpts): the ten components native/manifests/ltx2_5_distilled.json names.

# 3. the direct-drive references, ON THE CARD UNDER TEST, once per workload (two runs each inside the test):
#    the core's own harness, no gateway, conditioned on the staged states of the same prompt. The staged file is what the gateway
#    stages: after any session it is Temp/ipc_text_cache/ltx25_distilled/<key>/text_hidden_states.safetensors.
ZETHUS_TEST_LTX_TEXT=<that file> ZETHUS_TEST_LTX_WIDTH=832 ZETHUS_TEST_LTX_HEIGHT=480 ZETHUS_TEST_LTX_FRAMES=65 \
ZETHUS_TEST_LTX_RUNS=2 ZETHUS_TEST_LTX_SEED=1234 ZETHUS_TEST_LTX_RESIDENT_MB=6000 \
  python native/tools/run_gpu_check.py --test cuda_ltx25_distilled_run_test --task <name> --min-free-mib 13000   # and FRAMES=121 (long), FRAMES=361 (xl, 265 s)

# 4. the session (takes the GPU lease, runs c1..c6, judges, writes outputs/receipts/<stamp>_nvtp1_linux_cell_check_<pass|fail>.json)
python native/tools/gateway_session/linux_cell_session.py --use-repo-tables \
  --reference short=outputs/receipts/<short reference>.json --reference long=outputs/receipts/<long reference>.json \
  --reference xl=outputs/receipts/<xl reference>.json
```

The plan is `tools/baselines/ltx25_distilled_sm120_v2.json`: c1 the short clip cold (a text-cache miss, the worker encodes), c2 the same job (a hit), c3 the
long clip (121 frames, the studio's default length), c4 a job cancelled at denoise step 3, c5 the short clip again after the cancel, c6 the xl clip (361
frames, 15 s, the longest the route claims). The first version of the plan, `ltx25_distilled_sm120.json`, stops at c5 and is the one the two earlier
receipts name. The judge
(`native/tools/gateway_session/linux_cell_check.py`, `--self-test` plants 51 faults) holds the record to ten groups of checks: provenance (clean tree,
the core built from HEAD), the route and the claim, the plan, the hybrid route on the CUDA core, the text pre-stage, byte identity (between jobs, before
and after the cancel, and to the references), the memory bar (peaks under the cap, no managed or mapped host memory in the plugin sources, the card
back to its starting level), the cancel (inside 250 ms on the gateway's and the core's own figures, the memory back before the next job loads), the
core's own log, and the record's health. A record can be judged again without the card: `python native/tools/gateway_session/linux_cell_check.py
--legs Temp/linux_cell/<stamp>/legs.json`. A receipt written from `e6d6dd10` on names the judge's own digest and commit, so a record judged again by a
judge that has changed since says so.

What the committed receipts say (RTX 5070 Ti, all on a clean tree):

| | |
|---|---|
| The proof | the six-job plan on the committed tables, at `15bf9d8c`: `20261103-180427_nvtp1_linux_cell_check_pass.json` (155 checks, 0 failed). Earlier, the five-job plan: provisional tables at `101f0b32`, `20261103-164938_nvtp1_linux_cell_check_pass.json` (132/0); committed tables at `bae9cef2`, judged at `e6d6dd10`, `20261103-171014_nvtp1_linux_cell_check_pass.json` (132/0) |
| References | one per workload, two runs inside each: `20261103-163652_…` (65 frames), `20261103-163747_…` (121 frames), `20261103-175446_…` (361 frames; 265 s for its two runs) |
| Identity | the three 65-frame jobs of a session are byte-identical (latents and mp4), equal to the direct-drive references, and equal across sessions and builds; so are the 121-frame clip and the 361-frame clip (5,519,652 bytes, sha256 `369464366053fd42…`) |
| Cancel | at denoise step 3: the core unwound in 41.7 ms (gateway's own figure 42.5 ms, bound 250 ms) and freed 7.3 GB; the job after it produced the first job's exact bytes |
| Memory | core-counted peak 8,962 MB (65 frames), 9,388 MB (121 frames) and 11,484 MB (361 frames), board peak 8,962, 9,440 and 11,634 MiB, against a 13,458 MB cap; the plugin's one host allocation is a 64 MiB pinned staging ring |
| Speed | 65 frames: 30 s wall with a warm text cache (40 s the first time, which includes loading and running Gemma); 121 frames: 42 s; 361 frames: 136 s |

### 2.1 Make a clip of your own

`native/tools/gateway_session/linux_generate.py` is the same session with a job of your own instead of the frozen plan: the lease (one process on the card at a
time, refused when a foreign compute context is on it), the memory cap, the committed route table and claim, and the teardown of exactly the two process groups
it started. It judges nothing and writes no receipt (a clip made this way is a clip, not evidence), and it keeps the text cache, so a prompt used before skips the
Gemma encode.

```bash
python native/tools/gateway_session/linux_generate.py --prompt "A paper boat drifts down a rain-filled gutter, ripples spreading around it, soft grey morning light" \
  --frames 65 --resolution 832x480 --seed 11 [--negative-prompt TEXT] [--out clip.mp4]   # default: outputs/generated/<prompt-slug>_<frames>f_s<seed>.mp4
```

Text to video only. Frames are 8k + 1, up to the route entry's ceiling of 19,136 stage-2 tokens (361 frames, 15 s, at 832x512); a request outside that is refused with
the arithmetic instead of being sent to the Python worker, which this cell has not qualified. Measured on the 5070 Ti with nothing else on the card: 38.6 s wall for
65 frames of a prompt never seen before (the first job also loads and runs Gemma), core-counted peak 8,960 MB, as in the session's jobs; the same prompt and seed
again 30.5 s with a text-cache hit, byte-identical. `--ceiling-tokens N` raises the ceiling for that one session (a session-local copy of the route table, nothing in
the repository changes) to try a longer clip on the CUDA core: an experiment beyond the proof, held only by the card's cap and the lease. §5 has what it showed
on this card up to 20 s (481 frames, 212 s, a 12,441 MB core peak and a 12,865 MiB board peak: it fit, 593 MiB under the cap, which is why the claim stops at 15 s).

### 2.2 The studio on this cell

```bash
(cd frontend && npm ci && npm run build)                                    # once; frontend/dist is gitignored
python native/tools/gateway_session/linux_cell_session.py --serve --studio  # then open http://127.0.0.1:31199/ ; Ctrl-C (or SIGTERM to that process) stops it
```

`--serve` is the same session without the plan and the judge: the lease is taken and held for as long as the stack runs (so no other GPU job of this lane starts
meanwhile), the gateway and the core run in the memory-capped scope, the committed route table and claim are the ones read, the text cache is kept, and a stop
(Ctrl-C, or SIGTERM to the process that holds the lease) is passed to the driver, which stops exactly the two process groups it started and writes
`Temp/linux_cell/<stamp>/legs.json`. Checked on the 5070 Ti: the studio lists the `ltx-2.5-22b-distilled` checkpoint as `HYBRID`, shows the native route's limits
(no negative prompt, cfg 1.0, no first or last frame, no guide) as notes in the inspector, and a 121-frame prompt rendered from the Generate button in 38.1 s
(execution mode `hybrid`, engine `zethus-core`, core peak 9,386 MB). The status pill names the card the worker found and measures it against that card's cap
(`RTX 5070 Ti  0.6/13.1 GB`); an AMD card, or a gateway that has not yet reported, reads exactly as before.

MiniMax H3: a FastH3 Omni clip of up to 7.3 s at 832x480 (or any clip of at most 20,874 video and audio tokens) runs on the core, hybrid (§1.1); a longer one, and FL2VA, run on the
Python worker.

Beyond the core's ceiling: the clip-length chips run up to 30 s, but the route's ceiling is 361 frames (15 s). A longer request, or one the core does not take
(an adapter, an image, a negative prompt), runs on the Python worker, the legacy engine on memory profile 4. It works on this cell once the venv's `diffusers`
(0.36.0), `huggingface_hub` (0.36.2) and `soundfile` agree with `transformers` 4.56.2, and once the engine bridge stops asking for the ROCm attention kernel when
`flash_attn` is absent (`engine_bridge._dense_attention_mode`: `sdpa` on CUDA, the ROCm path unchanged). An LTX 65-frame clip took 50.2 s there against 30.5 s on the
core; `linux_generate.py --worker` runs one on purpose (the session's route table is then a copy without this cell's entry). Not qualified, and the studio does not know
the core's ceiling, so it does not grey those chips out.

The same call answers for a stack the studio's own launcher would start: `--serve` accepts `--provisional --baseline FILE` (§2.3), and it tolerates a desktop app that holds
a small compute context (Obsidian does) instead of refusing to start. `run_gpu_check.basename_of` now cuts a context's name at its first ` --option`, because nvidia-smi
names a desktop app by its whole command line and the allow list is by program.

### 2.3 MiniMax H3 on this cell: FastH3 Omni is claimed (§1.1), FL2VA runs and is not

Both H3 families (`h3_fasth3_omni`, `h3_fl2va`) produce clips with audio on the 5070 Ti, on either route. FastH3 Omni has a route entry and a claim since the sessions of
§1.1: a clip up to 20,874 video and audio tokens (175 frames at 832x480) runs on the core, a longer or larger one on the Python worker. FL2VA has neither, so the committed table
sends it to the Python worker. Single runs made before the promotion (the core rows ran under a session-local grant), 832x480, prompt "A red fox trots through fresh snow at
dawn…", seed 1234 (the 175-frame row is the AMD side's frozen FastH3 workload with its prompt):

| Route | Family | Frames | Wall | What it spent | Card peak |
|---|---|---|---|---|---|
| Python worker | FastH3 Omni (8 steps) | 22 (0.9 s) | 51 s | 8 steps at 1.78 s, model load 3.4 s | 3.9 GB |
| Python worker | FL2VA (20 steps) | 22 | 102 s | 20 steps at 2.95 s, model load 8.3 s | 3.9 GB |
| CUDA core (hybrid, provisional) | FastH3 Omni | 22 | 24 s (42 s on the very first run: a cold kernel cache and the old pre-job worker restart) | 8 steps at 2.03 s | 3.1 GB |
| CUDA core (hybrid, provisional) | FastH3 Omni | 175 (7.3 s) | 84 s as polled (it includes the old pre-job worker restart) | encode 8 s, 8 steps at 6.09 s (first 9.4 s), VAE decode 15.6 s, mux 1.2 s | 11,067 MB |
| CUDA core (hybrid, provisional) | FL2VA | 22 | 66 s (it includes the old pre-job worker restart) | 20 steps at 1.9 s, dense flash attention | 3.75 GB |

Two repeats of the 22-frame FastH3 job on the core gave the same latents and the same mp4 byte for byte. The two routes' clips of one prompt and seed show the same scene
(PSNR 23.8 dB and SSIM 0.89 for FastH3, 20.0 dB and 0.81 for FL2VA): a sparse-attention or int8 pair is not bit-stable between two implementations, which is what the AMD
cell's ratified latent envelope (cosine at least 0.7 on the video latent, 0.99 on the audio latent, standard deviation within 1%, against the legacy anchor) exists for.
On this card the frozen 175-frame job gives the legacy worker's own latents twice bit-identically (so the anchor is exact), and the core's latents against them measure video
cosine 0.7695, audio cosine 0.9950, video standard deviation 0.65% off (an unjudged measurement made before the baseline below was written; the bounds are the AMD cell's,
copied unchanged). The core ran the eight steps at 6.09 s against the worker's 8.8 s.

What had to change for a 16 GB CUDA card, none of it touching ROCm or a 24 GB card:

- `backend/engine/models/minimax_h3/pipeline.py`: the pipeline asked for the whole 13.8 GB Qwen3-VL encoder resident in VRAM (`_budget = 0`, written for 24 GB). The memory
  manager clips that to 85% of the card and the first forward peaked at 14,395 MB against the 13,458 MB cap, so the guard cancelled the job (`vram_violation`). Under
  22 GB on CUDA (the memory manager's own line for a "24 GB card") the profile's budget for a text encoder applies instead and the layers stream.
- `backend/app/engine/rocm_pacing.py`: on Linux with an NVIDIA card the worker's dedicated memory is read from `nvidia-smi` (`_linux_gpu_memory_counters`, about 35 ms,
  at most once a second). Without a reading the gateway's pre-job gate treated every worker as unclean and restarted it before every core job (a cost of several seconds
  each); the vram events also had `vram_dedicated_os_mb` at 0.0. A Linux ROCm card still reads nothing, as before.

To run FL2VA on the core for yourself (an experiment: the route and the claim exist only inside that session, and nothing in the repository changes), give the driver a
baseline that names the family (FastH3 Omni needs none now: the committed entry is read). It must live under the repository (the record names it relative to it); `Temp/` is ignored:

```bash
cat > Temp/h3_serve_baseline.json <<'EOF'
{"schema": "zethus.baseline/1", "family": "h3_fasth3_omni", "also_families": ["h3_fl2va"], "cell": "linux+sm120+single", "backend": "cuda",
 "bounds": {"cancel_ms": 250, "stage2_tokens_ceiling": 0}, "plan": []}
EOF
python native/tools/gateway_session/linux_cell_session.py --serve --studio --provisional --baseline Temp/h3_serve_baseline.json
```

The pieces of the claim for FastH3 Omni: `tools/baselines/h3_fasth3_omni_sm120.json` (the AMD cell's frozen workload, the plan c1 complete / c2 cancel at denoise step 3 / c3
complete, the AMD cell's ratified envelope and its 250 ms cancel, and the two anchor dumps pinned by the digest of their float32 bytes: `Temp/golden/*_legacy_a1.pt` and `_a2.pt`,
made by the worker with `WGP_H3_DUMP_LATENTS` under the lease), the session (`linux_cell_session.py --baseline tools/baselines/h3_fasth3_omni_sm120.json` asks the gateway to
keep each job's staging directory with `ZETHUS_KEEP_H3_STAGING`, because the output latents sit in it) and the judge, `native/tools/gateway_session/linux_h3_check.py` (ten groups,
99 checks on a clean record; `--self-test` plants 74 faults). The judged sessions passed and the entry and the claim are committed (§1.1). One of the judge's own checks was wrong
the first time a clean session ran: it asked the card to go back to its level before the session after a cancel, but the core and the worker keep their CUDA contexts up (about
0.6 GiB), so it now compares with where the job before the cancel left the card; the session was run again after the correction (the failed receipt is not committed). FL2VA
has no baseline and no entry: it was measured on 2026-11-03 and the AMD cell's bounds do not hold for it on this card (next paragraph).

**FL2VA on this card, measured and not claimed.** The AMD cell's frozen FL2VA job (`tools/baselines/h3_short.json`: 832x480, 22 frames, seed 1234, 8 steps, the
bicycle prompt) was run on both routes of the 5070 Ti, unjudged, and the latents compared with `native/tools/h3_latent_compare.py` (video cosine / audio cosine):

| Pair | Video | Audio | What it says |
|---|---|---|---|
| legacy worker twice (the anchor, a1 against a2) | identical | identical | the worker is deterministic here: bit-identical latents and a byte-identical clip, 2.94 s a step |
| core, dense flash (what `auto` runs) against the worker | 0.5957 | 0.9282 | the AMD cell's pair; its bound is 0.95 and its measurement there was 0.9591 / 0.9955 |
| core, Veda sparse (`ZETHUS_VEDA_AUTO_MIN_TILES` lowered so `auto` runs it) against the worker | 0.8738 | 0.9974 | video standard deviation 1.9% off, abs_max 3.3% off (the bounds are 0.4% and 7.4%) |
| core, Veda against the core, dense flash | 0.5524 | 0.9376 | the two attention paths of one engine on one card are this far apart |
| core, bf16 dense flash against core, float32 reference (`ZETHUS_H3_ACTIVATION=f32`, attention `sdpa`) | 0.9765 | 0.9955 | the core is numerically sound: precision alone moves the latents by 2% |

What it means: on an NVIDIA card the legacy engine's FL2VA is Veda sparse attention whatever the Studio's attention chip says (the handler locks it: "Veda
Learned Sparse Attention (Triton, NVIDIA SM80+)"; the worker's own log line for the 22-frame job reads `[MiniMax H3] Veda Triton Attention - 90% sparse`, and the
`attention_resolved: sdpa` label on its `job_started` is the gateway's, not what ran). The core's `auto` runs dense flash, and on this card dense and Veda at 90% sparse are far
apart (0.55), where the AMD cell measured 0.93 for its own flash path against its own Veda anchor. So the dense core
cannot meet bound 0.95 against the worker's output, and the sparse core, which is closest (0.87), meets neither the cosine nor the 0.4% deviation. The gateway also
clamps `veda` to `auto` on the wire (`h3_hybrid.wire_attention_mode`), so a job cannot ask the core for Veda by name today. A claim for FL2VA here needs either bounds
ratified for this card (a noise-floor study like the one behind FastH3's envelope) or the Veda pair brought inside 0.95, and neither is mine to change: the bounds are the AMD
cell's, and an optimisation may not widen its own tolerance. FL2VA keeps running on the Python worker, which is the Studio's route for it.

### 2.4 The H3 video VAE on the core: an opt-in, measured, not claimed

The 36-block ViT decoder of the H3 video VAE is written in C++ on the core (`h3_video_vae_decoder.hpp`), held to the engine's own modules on the real checkpoint
(`h3_video_vae_golden_test`) and to a float64 definition on synthetic ones. It runs a hybrid FastH3 job's staged video latent through `zethus-h3-vae-decode`
(`native/core/src/h3_vae_cli.cpp`: `--vae CKPT --latent STAGED --out FRAMES.rgb [--report R.json --frames N --backend cuda --linear w8a8|w8a16 --attention flash|dense|auto
--activation bf16|f32 --tensor NAME --plugin-dir DIR --device N]`; it refuses a device backend without the GPU lease, writes `FRAMES.rgb.part` and renames it, and exits 0, 1 with
the reason in the report, or 2 on a bad command line). In the gateway it is off. `ZETHUS_NATIVE_VAE=1` makes `h3_poststage` run it in place of the worker's video VAE
(`ZETHUS_NATIVE_VAE_BIN` names the program, otherwise `Temp/build/*/bin` is searched; `ZETHUS_VAE_LINEAR=w8a8` and `ZETHUS_VAE_ATTENTION` pick the variants), the worker then
loads only the audio VAE, the receipt reads `component_routes.video_vae = native_opt_in` with a `native_vae` block (program, wall time, the program's report), and every
failure fails the job with its staging kept: there is no silent fallback.

Measured on this card, FastH3 175 frames at 832x480 (seed 1000, 8 steps; one real latent, so a measurement and not a claim). Quality is against the engine's own decode of the
same latent with the same truncating 8-bit conversion:

| Video VAE | Decode | PSNR (min frame) | Through the stack, job wall |
|---|---|---|---|
| the engine's torch decode (fp16) | 14.7 s steady, 15.6 s first, 16.0 s in the job | reference | 72.0 s |
| core, float32 activations, dense attention | 65.3 s | 58.47 dB (56.73) | |
| core, bf16, W8A16, dense attention | 27.3 s | 55.82 dB (54.15) | |
| core, bf16, W8A16, flash attention on heads of 64 (ABI 1.17), the program's default | 20.9 s | 55.83 dB (54.11) | 78.0 s |
| core, bf16, W8A8 with the layer bias, flash attention (`ZETHUS_VAE_LINEAR=w8a8`) | 13.4 s | 54.28 dB (52.30) | 69.0 s, twice, byte-identical clips |

After x264 the two served clips each sit at 38.5 dB against the raw torch frames (the codec's own cost) and 39.5 dB from each other: the pixel comparison is the PSNR column,
not the mp4s. The route stays on the worker's VAE because the opt-in's best case is 3 s of 72 and is one clip: it needs a perceptual check on more latents and the owner's
word before it is a default, and a route entry and a claim would need a judged session of their own. Everything above is exploratory (no receipt).

## 3. How a job reaches the core on this cell

`capability_cell(hardware)` returns `linux+sm120+single` for a CUDA worker on Linux. A job runs native only when a route entry names that cell **and** the
connected core advertises `model.<family>` at the entry's minimum, which it reads from `native/qualification/*.json` (claims are per family and backend).
The hybrid split is the entry's `hybrid_components`: the text encoder stays in the worker and stages `text_hidden_states.safetensors` (cached under
`Temp/ipc_text_cache/<family>/`, so a second job with the same prompt does not encode); the core does everything after it. Session-local overrides, for
trying a change without editing the tree, are the gateway's `ZETHUS_NATIVE_ROUTES` and the core's `serve --qualifications DIR`; the session tool uses both
unless `--use-repo-tables` is given.

On Linux the gateway talks to the core over unix sockets. A connection that is closed from another thread needs `shutdown(SHUT_RDWR)` first or the blocked
`recv` never ends, and the core refuses control connections beyond eight: both are fixed (`_uds_closer` in `backend/app/engine/ipc/transport.py`,
`tools/ops/probe_ipc_close.py` fails without it) and the judge fails a session that ever holds more than four control sessions.

## 4. Bringing another 5000-series card in

Every consumer Blackwell part reports compute capability 12.0 and the plugin's device image is `sm_120`, so the same binary targets all of them; nothing in the
plugin hardcodes a card's SM count, cache size or memory (everything is queried at run time). **That is built-by-construction, not qualified.**
The claim above was earned on one part and is worded that way. The cell name does not carry the model of the card and neither does the claim file
(it is keyed by family and backend), so a second card widens what the same claim covers rather than adding a row; add its receipts to the claim's
`receipts` list and say in its `note` which card each one is.

To qualify a card:

1. Build as in §2 on the machine that has the card. `nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv`.
2. Run the references (§2 step 3) **on that card**. Do not reuse the 5070 Ti's: whether another part produces the same bytes is something the session
   will show, not something this lane knows (the kernels are the same, but nothing proves their reductions do not depend on the part).
3. Run the session with `--reference` pointing at that card's receipts. If the card is smaller than 16 GB the worker derives a smaller cap
   (`min(total - 2048, 0.85 * total)`, §5) and the judge's peak bar is held against that cap.
4. A pass is a receipt for that card. Commit it with `git add -f`, cite it in the claim, and keep the wording `e2e_verified` unless the
   missing states (§1) have their own evidence.

`/home/chris/dual_5060_ti_ninfer` (read only) has no video-diffusion data. What it does carry that matters here is hardware reference points: the 5060 Ti
at about 448 GB/s of DRAM bandwidth (256-bit at 28 Gbps), the 5090 at 1,792 GB/s and a 419 TFLOP/s dense FP8 reference, and a host-to-device weight
streaming rate of about 12.5 GB/s on that system (this card measured 10 to 13 GB/s on its x4 link). It is an LLM serving project; use it for those figures
and not as a throughput prediction for this route.

## 5. Capacity and speed by card class: what was measured and what was emulated

The gateway sizes the resident block bank from the card's cap (`backend/app/config.py`, `native_resident_budget_plan`); the core then keeps its own
8 GiB of free device memory untouched (`resident_bank_headroom_bytes`), so on a smaller card the bank shrinks by itself and the job streams more blocks
over the link. Output bytes do not depend on it. Pinning the cap with `ZETHUS_VRAM_CAP_MB` on the 16 GB board makes the gateway plan for a smaller card:
the board's physical memory is not limited, so these runs show the memory the job **needed** and how the speed moves, not an allocation failing.
(They were exploratory, one job each, with no judge and no receipt; `vram_cap_source` reports `card` even when the cap is pinned.)

| Cap (card class) | Clip | Blocks held | Core peak | Board peak | Denoise | Stage-1 step | Stage-2 step |
|---|---|---|---|---|---|---|---|
| 13,458 MB (16 GB, **judged session**) | 65 f | 13 | 8,960 MB | 9,016 MiB | 19.5 s | 1.20 s | 2.30 s |
| 10,179 MB (12 GB class, emulated) | 65 f | 13 | 8,960 MB | 8,961 MiB | 19.5 s | 1.21 s | 2.30 s |
| 6,103 MB (8 GB class, emulated) | 65 f | 5 | 5,956 MB | 5,987 MiB | 20.3 s | 1.35 s | 2.30 s |
| 13,458 MB (16 GB, **judged session**) | 121 f | 11 | 9,388 MB | 9,388 MiB | 27.8 s | 1.34 s | 4.7 s |
| 10,179 MB (12 GB class, emulated) | 121 f | 11 | 9,386 MB | 9,439 MiB | 27.5 s | 1.34 s | 4.7 s |
| 6,103 MB (8 GB class, emulated) | 121 f | 2 | 5,730 MB | 5,809 MiB | 28.3 s | 1.44 s | 4.7 s |
| 13,458 MB (16 GB, one job, no judge) | 241 f | 10 | 10,767 MB | 10,874 MiB | 57.3 s | 2.0 s | 12.8 s |
| 13,458 MB (16 GB, **judged session**) | 361 f | 8 | 11,484 MB | 11,634 MiB | 108.4 s | 3.27 s | 26.3 s |
| 13,458 MB (16 GB, one job, no judge, **above the claim**) | 481 f | 6 | 12,441 MB | 12,865 MiB | 178.5 s | 4.7 s | 45.7 s |

Reading it: the 65-frame clip left the same bytes (latents and mp4) with 13 blocks held as with 5, and the 121-frame clip the same with 11 as with 2: the
bank changes where the weights live, not one byte of the result. Stage 2 is compute-bound (2.30 s a step whether 13 blocks or 5 are held); stage 1 pays a
little for streaming (1.20 to 1.35 s). So a card's tensor throughput sets the speed far more than its VRAM or its link. An 8 GB part has 8,151 MiB; the
8 GB-class plan peaked at 5,987 MiB on the board, desktop share and CUDA context included. A real 8 GB part also meets the core's own 8 GiB headroom,
which closes the bank outright (every block streams, a little slower, a lower peak). Neither a 12 GB nor an 8 GB card was run: these are predictions from
a measured peak, which is what they are labelled.

The long clips (the 361-frame job is in the judged session; 241 and 481 frames were one job each, outside the claim): stage 2 is attention over up to 25,376
tokens, so its step grows faster than the clip does (4.7 s at 121 frames, 12.8 s at 241, 26.3 s at 361, 45.7 s at 481), and so does the job's working set
(the peak less the blocks held: about 4.2 GB at 65 frames, 5.3 at 121, 7.1 at 241, 8.5 at 361, 10.2 at 481) while the bank gives up a block for every few
thousand tokens (13, 11, 10, 8, 6 held). At 481 frames the board peaked 593 MiB under the cap, which is where the claim stops.

### 5.1 H3 on a smaller card: the core's peak by clip length, and the route that reads it

H3's core has no resident block bank to shrink (the bank above is LTX's): what the DiT's activations need is what the clip needs, so on a card with less memory the
job does not get slower, it gets an allocation failure in the middle of the run. The gateway therefore reads a curve before it grants the core a clip. The shipped
`linux+sm120+single` entry of `h3_fasth3_omni` (`backend/app/engine/ipc/native_routes.json`) carries a `memory_model`: the board's peak at ten clip lengths, a margin
(1.08) and what it was measured on. `routing.route_for` compares the expected peak (interpolated between the points, times the margin, never read below the first
point or cheaper than the last segment past the last) with **this** card's cap (`routing.card_cap_mb`: what the worker reports, which `ZETHUS_VRAM_CAP_MB` pins,
otherwise `min(total - 2048, 0.85 * total)`); a clip over it runs on the Python worker, which streams its weights, with both numbers in the reason, before anything starts.
The rule only ever adds a refusal on a card smaller than the one the ceiling was measured on; the token ceiling (`max_h3_tokens`) still bounds everything else.
`tools/ops/probe_route_shape.py` (sections H and J) pins the arithmetic and the shipped data.

| Clip (832x480, 8 steps) | H3 tokens | Board peak | Job (hybrid, core) |
|---|---|---|---|
| 22 f (0.9 s) | 2,814 | 3,412 MB | 24.1 s |
| 39 f (1.6 s) | 4,820 | 4,452 MB | 27.1 s |
| 56 f (2.3 s) | 6,826 | 5,500 MB | 31.6 s |
| 73 f (3.0 s) | 8,834 | 6,414 MB | 36.0 s |
| 90 f (3.8 s) | 10,840 | 7,326 MB | 40.5 s |
| 107 f (4.5 s) | 12,846 | 8,246 MB | 46.5 s |
| 124 f (5.2 s) | 14,854 | 9,104 MB | 52.5 s |
| 141 f (5.9 s) | 16,860 | 9,874 MB | 58.6 s |
| 158 f (6.6 s) | 18,866 | 10,636 MB | 66.1 s |
| 175 f (7.3 s, the claim's clip) | 20,874 | 11,400 MB | 70.6 s |

What this is and is not: one hybrid job per point on the 16 GB board (bench `curve1`, 2026-11-03, memory profile 4), no judge and no receipt, so it is
exploratory evidence and not a qualification state. The figure is the board's total minus free memory at its peak, so it includes what the desktop held (about 1.1 GB
at idle on this machine), which makes the rule conservative by that much against a cap that already leaves the desktop 2 GB. The curve rises by 0.52 MB a token
at the short end and 0.38 at the long end (why it bends was not looked into; the rule reads the points, not a formula). What the rule decides on the card classes the project serves, with the margin: the 16 GB board (cap 13,458 MB)
is granted every clip up to the 175-frame claim (expected 12,312 MB); a 12 GB part (cap 10,179 MB) up to 124 frames (5.2 s); an 8 GB-class cap (6,103 MB) up to 56
frames (2.3 s); longer clips on those cards run on the worker. A 32 GB card is bounded by the token ceiling, not by memory. Neither a 12 GB nor an 8 GB card was run: these are
the curve scaled to each card's cap, **built by construction, not hardware-qualified**; the margin is there for the differences between cards this one run cannot show.

Where this card's own limits show: it sits in a PCIe gen5 **x4** link (the slot gives the card four lanes), 10 to 13 GB/s, which is why stage 1 is not
compute-bound; the same card in an x16 slot would shorten stage 1 and leave stage 2 alone.

## 6. Open decisions and known gaps

- **What `memory_verified` means on Linux** (owner's call). The ladder's definition reads the shared-GPU-memory counter, which Linux does not have. On
  Linux a device allocation that does not fit fails; it is not paged, unless managed or mapped memory is used. The judge already proves the
  rest: a scan of the plugin sources finds no managed, mapped or registered allocation (the one host allocation is the pinned staging ring), every job's
  counted device-memory timeline stays under the cap, and the card gives a cancelled job's memory back before the next job loads. If those are accepted as
  the Linux gate, the judge can stamp the state; until then this cell stops at `e2e_verified`.
- The `probe_release_cells.py` row for this cell is a release decision; it is an ordinary commit and can be reverted.
- `tools/ops/ci_check.py` does not run `probe_ipc_close.py` or the judge's `--self-test`; both are CPU-only and quick if you want them there.
- The whole native test suite now builds under GCC with warnings as errors (six test files had only ever been compiled by the Windows toolchains). The CPU half of it
  (`ctest -LE gpu`: 98 tests, about 35 minutes because the real-checkpoint goldens run on the CPU) passes with five skips for want of files (the uncensored GGUF, adapters,
  and goldens that need them) and one exception, below; the 41 GPU tests need the lease and run one at a time.
- `models_real_test.the_committed_manifest_matches_every_file` fails on this machine, on `file_size` alone, for four LTX components (transformer +72 bytes, video connector +64,
  audio connector +72, text encoder +72): the safetensors header metadata of the copies here is longer than the manifest's. Tensor counts and tensor-table digests match, every tensor
  is addressable and the sampled windows hash as the independent hashes say (the other `real.*` tests pass), and the LTX route runs and is judged on these files. The manifest is the
  AMD cell's contract for its own copies, so it is untouched; whether a size check that a metadata string can trip is the right check is that cell's call.
- Environment: the engine's Gemma 4 encoder needs `transformers==4.56.2` (5.x fails on `head_dim`, 4.57.x in `_patch_mistral_regex`), which needs
  `huggingface_hub` below 1.0. `diffusers` 0.36 to 0.39 import against hub 0.36.2 (0.36.0 is installed here, and has the `AutoencoderMixin` the H3 handler needs); 0.40 and up need
  hub 1.23 or later. H3's audio path imports `soundfile`. With `diffusers` 0.42.1 (what a plain `pip install` gives) the legacy Python path does not import at all.
- The worker's health report shows `capability_cell: "unknown"` on this cell (the routing derives the cell correctly), and any NVIDIA card is labelled `sm120`.
- A hard freeze of the desktop on this machine at about 14:54 on 2026-11-03 was never explained (no log survived). Every gateway session since, with nothing else on the card,
  ended as planned. The lane keeps a one-line-a-second flight recorder of the card, the link and the host while it runs GPU work.
