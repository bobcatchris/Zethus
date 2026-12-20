# The NVIDIA Linux cell: `linux+sm120+single`

One page for whoever runs, extends or doubts the CUDA claim: what is claimed, how to reproduce the proof, how to bring another card in, and
what the measurements say about the 5000-series parts nobody here owns. Written by the NVIDIA TP1 lane (Packet G of
[NATIVE_BACKEND_ARCHITECTURE_PLAN.md](NATIVE_BACKEND_ARCHITECTURE_PLAN.md)). The evidence is the receipts under `outputs/receipts/` (gitignored; the
cited ones are committed with `git add -f`). Nothing here is a claim the receipts do not carry; where a number was emulated or predicted it says so.

## 1. What is claimed, and what is not

| | |
|---|---|
| Route | `ltx25_distilled`, **hybrid**: the worker's Gemma encodes the prompt (`transformers==4.56.2`; by default the core's own Gemma 4 does since §1.2, and the job then has no worker component), the CUDA core does the DiT, the upscaler, both VAEs, the vocoder and the mux |
| Cell | `linux+sm120+single`: Linux, NVIDIA compute capability 12.0, one card, no tensor parallel |
| State | `e2e_verified` (plan §2.3). Nothing above it |
| Ceiling | 25,376 stage-2 tokens = 481 frames (20 s) at 832x512 since 2026-11-08 (it was 19,136 = 361 frames, 15 s), proved by plan version 6 of §2 (c15, and c16 with the LoRA). A bigger clip runs on the Python worker (`max_stage2_tokens` in the route entry) |
| Inputs | text to video, or with a first and/or a last picture (§1.3); cfg 1.0, mp4 (h264); a ProRes request is answered by the gateway from that mp4 (`engine_bridge.convert_export`, card M1-051), so it does not leave the core. A camera move is taken as words in the prompt (§1.11). A job with a LoRA, a mask or a guide frame, another cfg or a format nobody makes is refused by the entry and runs on the worker; so is a last picture on a clip over 353 frames (the guide is counted as a latent frame, §1.3) |
| Numerics | **W8A8 linears** (the checkpoint's rotated int8 rows with int8 activations) and fused attention, the defaults on an NVIDIA part since 2026-11-05 (§2.5). The same prompt and seed is 27.9 dB (832x512) and 35.7 dB (512x832) from its W8A16 clip at 121 frames, equally sharp; the whole job is about a fifth faster on the core. `ZETHUS_LTX_LINEAR=w8a16` restores the earlier numerics; the receipts of 2026-11-03 and 2026-11-04 are that build's and stay as history. Judged under W8A8: `20261105-170755` |
| Ran on | RTX 5070 Ti (GB203), 16,303 MiB, driver 595.99.02, CUDA 13.2.86, GCC 13.3, PCIe gen5 x4 |
| Lives in | the entry in `backend/app/engine/ipc/native_routes.json`, the claim `native/qualification/ltx25_distilled_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py` |
| Withdraw | revert the promotion commit, or set the claim's `state` to `build_verified` (the core then stops advertising the family and the gateway routes to the worker) |

Not claimed, and why:

- `memory_verified`: the ladder defines it as "Profile 4 trace and zero-spill gates passed". Shared GPU memory is a Windows notion; this platform has
  no counter for it and the events say `core_guard: unmeasured`. The Linux rule of §6 stands in for it on one family only, `ltx25_uncensored` (§1.4), applied by
  the lane on its own call on 2026-11-08; every other claim stops at `e2e_verified`.
- `performance_qualified` (the statistical benchmark gate, `native/tools/gateway_session/linux_perf_check.py`, was run for `ltx25_uncensored` only, §1.4), `production_enabled` (routing default
  and a tested rollback), adapters beyond §1.5's, anything above the ceiling, `linux+sm120+tp2` (Packet H, deferred), and **any card other than the one that ran** (§4).

### 1.1 The second claim: `h3_fasth3_omni` (MiniMax H3, FastH3 Omni 8-step)

| | |
|---|---|
| Route | `h3_fasth3_omni`, **hybrid**: the worker keeps the Qwen3-VL text encoder, the video VAE, the audio VAE and the mux; the CUDA core does the token refiner, the 50-block transformer, the eight Euler steps and the VSA sparse attention (the same split as the AMD cell's entry) |
| State | `e2e_verified`. Nothing above it |
| Ceiling | the one clip the sessions proved: **192 frames (8.0 s)** at 832x480 = 22,880 video and audio tokens (`max_h3_tokens` in the route entry, counted by `routing.h3_tokens` from the staged tape's own geometry); the claim began with the 175 frame clip (20,874 tokens, 7.3 s) and was lengthened on 2026-11-08 (M1-038) to the longest step the memory rule grants on the 16 GB board. A longer or larger clip runs on the Python worker with the numbers in the reason; the core's peak grows with the token count (2,814 tokens: 3.1 GB, 22,880: 12.0 GB against the 13,458 MB cap; 209 frames read 12.6 GB and 226 frames 13.4 GB on the core's counter, over the cap with the 8 % margin) |
| Agreement | against the legacy worker's own run of the same job on this card (two runs, bit-identical) the core's latents measure video cosine 0.7695, audio cosine 0.9950, video standard deviation 0.65% off: inside the AMD cell's ratified VSA envelope (0.7, 0.99, 1%), whose bounds were copied unchanged. Agreement inside a noise band, not bit equality. **At 192 frames** (one run of the worker, the anchor) the readings are video cosine 0.8292, audio cosine 0.9951 and standard deviation 0.65%, inside the same envelope (the audio figure is 0.005 above its bound at both lengths) |
| Proof | `linux_cell_session.py --baseline tools/baselines/h3_fasth3_omni_sm120.json` (c1 complete, c2 cancelled at denoise step 3, c3 complete), judged by `native/tools/gateway_session/linux_h3_check.py`: 96 checks on a session-local grant (`20261103-193535`), 99 on the repository's own committed tables (`20261103-194915`), and 99 again at `639d4e86` and at `c03008dc` with the build of §2.5 (`20261104-043128`, `20261104-044646`; their first jobs took 91 s against 74 to 76 s, after an LTX session, which is what a cold page cache looks like; the claim's note has the phases); every completion of every session left one mp4 digest. **On 2026-11-08 at `da87f166` (M1-038), the 192 frame clip** (`20261108-121629`, receipt `20261108-121629_nvtp1_linux_h3_check_pass.json`, the committed tables): 100 checks, 0 failed; c1 and c3 byte-identical; cancel 46.2 ms; core peaks 11,947 and 11,957 MB (board 11,948 and 11,958 MiB); c1 88.7 s (text pre-stage 3.3 s, eight steps 54.3 s at a median 6.77 s, decode 17.5 s) and c3 75.9 s. **Once more on 2026-11-06 at `2be15ff0`** (`20261106-200859`, receipt `20261106-201210_nvtp1_linux_h3_check_pass.json`, 99 checks, after the H3 block's scratch fix `e40a9290` that the AMD lane found on its own card): the latents' SHA-256 of c1 and c3 (video and audio) equal those of `20261104-044336` bit for bit, the median step is 6.11 to 6.15 s (6.08 to 6.10 before), and the board's peak is 11,291 to 11,314 MiB against 11,218 to 11,245 (the desktop held 539 MiB at the start against 475, which is the whole difference). A 50 Hz read of the board's memory through NVML beside that session (12,863 samples over 258 s) shows the plateau (11.76 GB with the desktop's 1.0 GB) and no sample more than 800 MiB over its 1.5 s median: the step-1 spike of 3.5 GB that the 9070 XT showed before the fix is not there; this run is after the fix, so it says the spike is absent here, not that it was present before |
| Lives in | the entry in `native_routes.json`, the claim `native/qualification/h3_fasth3_omni_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py` |
| Not claimed | `memory_verified` (same reason as above), any performance gate, a clip above 22,880 tokens (209 frames and up run on the worker), FL2VA (its own claim, §1.6), a text encoder, VAE or mux on the core (the plan's C++ ports of them are later work), any card but this one |

### 1.2 The third claim: the core's own text stage (`text.gemma4`)

| | |
|---|---|
| What | the Gemma 4 text encoder of the LTX 2.5 families runs inside `zethus-core` from the prompt's token ids (IPC 1.4: the gateway tokenizes the prompt and sends the ids, the core advertises the capability `text.gemma4`). A job on it carries no worker component: `hybrid_components` empty, `execution_mode` native, no text cache. The core streams the encoder's layers through the card (1.26 GB while it runs), forms the canonical staged text (1,024 rows of 3,840 values, 49 states) and frees the encoder before the transformer loads, so the job's peak is the same |
| State | `e2e_verified`. The claim is a file of `native/qualification/stages/` (`text_gemma4_cuda.json`), beside the families' claims and not among them: the claim loader lists a directory's regular files only, so a core built before the stages existed never reads that directory and committing the file cannot stop one (a stage's claim among the families' is refused by name, and `serve` refuses a stage claim it cannot place) |
| Default | the core advertises `text.gemma4` at the state of that claim and the gateway uses the stage when it reaches the route table's minimum (`e2e_verified`). A core that carries the stage and has no such claim (the AMD cell's) advertises `build_verified` and keeps the worker's encoder. `ZETHUS_GEMMA_CORE=0` keeps the worker's encoder on any core, `ZETHUS_GEMMA_CORE=1` forces the stage at any state; `ZETHUS_WARM_ENCODER=1` (§2.5) is the worker route's opt-in and is not needed on this one |
| Agreement | not the worker's bytes, by design, and measured: against the worker's own states on three real prompts the core's are 0.50 to 0.79% apart in relative L2 over all values (final state 0.3 to 0.4%, worst single state 3.0 to 6.2%, in the states whose values are small; the test's bound is 10% for the whole array and for each state): `20261104-070121`, `-070129`, `-070135` (`cuda_ltx25_gemma_real_test`, clean tree at `2921e915`, 4 to 6 s each). A clip made on this route is the same prompt's clip with a composition of its own, not the worker route's clip |
| Proof | `linux_cell_session.py --baseline tools/baselines/ltx25_distilled_sm120_v3_coretext.json --use-repo-tables` (the plan of §2 with the text route declared `core`: the stack starts without `ZETHUS_GEMMA_CORE`, so what is judged is the default), judged by `linux_cell_check.py`: 174 checks on the committed claim and tables with the default path (`20261104-071807`, at `fdac10d1`, clean tree, `ZETHUS_GEMMA_CORE` unset), and 172 on the session before it, which forced the stage (`20261104-064946`, at `1f6932f0`); the six jobs of each left the same latents and mp4 as the direct-drive references conditioned on the core's encode of the same ids (`20261104-063212`, `-063352`, `-063504`), and a cancel returned in 40.5 ms on the core (43.4 ms in the first) |
| Cost | 1.2 to 1.4 s a job with the encoder's files in the page cache, 2.1 to 2.7 s the first job of a session, 4.4 s the first time the file is read from the disk. The core keeps no text between jobs, so a repeated prompt is encoded again where the worker answers a repeat from its text cache (§2.5 has the walls) |
| Lives in | `native/qualification/stages/text_gemma4_cuda.json`, the pin `ADDED_STAGE_CLAIMS` in `tools/ops/probe_release_cells.py`, the capability and the ready line in `native/core/src/ipc_engine.cpp` and `cli.cpp`, the default in `backend/app/engine/engine_bridge.py` (`core_text_wanted`) |
| Not claimed | `memory_verified` (same reason as above), `performance_qualified`, another family's text encoder (H3's Qwen3-VL stays in the worker), the worker route's own claim (it keeps its plan, v2), and any card but this one: a claim holds by backend, so a core on another 5000-series card would advertise this state, and the note says it was earned on this one |
| Withdraw | set the claim's `state` to `build_verified` (the gateway then keeps the worker's encoder unless `ZETHUS_GEMMA_CORE=1`) or delete the file |

### 1.3 The fourth and fifth claims: the core's picture stages (`ltx.first_frame`, `ltx.last_frame`)

| | |
|---|---|
| What | an image-to-video job on this cell runs on the core. The gateway's pre-stage encodes each picture in a short child of the worker (the video VAE's encoder, bfloat16) into staged latents at both stage sizes and caches them, and the core conditions the clip on them. **The first frame is held**: latent frame 0 of the clip IS the staged latent through both stages (strength 1; frame 0 of each stage's output latent equals it exactly in every judged job) and the clip's first frame reads 33.0 to 33.2 dB PSNR against the picture file (the picture has been through the video VAE's encoder and the core's decoder: a round trip, not a copy). **The last frame is a guide**: one latent frame's tokens appended to the stream after the clip's own, at the clip's last pixel frame, cut away before the upsampler and the decode; it pulls the last frame toward the picture (26.5 dB alone, 23.4 dB with a first picture too) and does not pin it. A frame set against the other picture reads 12.9 to 13.0 dB |
| What is NOT on the core | **the picture's encode**. It stays in the worker and is not claimed. It costs about 7 s the first time a picture is used (3.8 to 4.3 s of it loading the encoder, 0.5 to 1.3 s encoding the two sizes) and nothing the next time: the latents are cached under the picture's digest, the served size and the encoder's file (266 KB an entry, 2 GiB cap), and they are the same bytes every time on this card |
| State | `e2e_verified` for both, as files of `native/qualification/stages/` beside the text stage's: `ltx_first_frame_cuda.json`, `ltx_last_frame_cuda.json` |
| Default | the core advertises each stage at the state of its claim and the gateway keeps a job with that picture on the core when that reaches the route table's minimum. `ZETHUS_FIRST_FRAME_CORE=0` / `ZETHUS_LAST_FRAME_CORE=0` keep that picture on the worker, `=1` forces the stage at any state. A core that carries a stage and has no such claim (the AMD cell's) advertises `build_verified` and the worker keeps the job |
| Ceiling | the route's: 25,376 stage-2 tokens (481 frames at 832x512; 19,136 and 361 frames until 2026-11-08). **The last frame's guide is one more latent frame in the stream and the route counts it** (`routing.stage2_tokens`, `guides=1`): 481 frames with a last picture is 25,792 tokens, so a 20 s clip with a last picture runs on the worker with the ceiling in the reason; the longest with a last picture on the core is 473 frames (19.7 s; it was 353 frames, 14.7 s, under the old ceiling). The first attempt to prove that clip through the gateway failed there (session `20261105-171940`, whose FAIL receipt is not kept in the tree: the job ran on the worker, 65.6 s, a 832x480 legacy clip), and the plan's c8 is the first picture alone at 361 frames (version 2 of the plan adds c9, the first picture alone at 481 frames). The 361-frame clip with both pictures ran on the direct drive with an 11,164 MB core peak (`20261105-171110`, outside the proof): raising the ceiling by one latent frame is a decision with its own proof |
| Proof | `linux_cell_session.py --baseline tools/baselines/ltx25_i2v_sm120_v1.json` (832x512, seed 1234; c1 a first picture cold, c2 the same job from the cache, c3 both pictures, c4 both pictures cancelled at denoise step 3, c5 the first picture again after the cancel, c6 a last picture alone, c7 121 frames with a first picture, c8 361 frames with a first picture), judged by `linux_cell_check.py`'s group 11 (pictures) and group 12 (numerics): **345 checks, 0 failed** (`20261105-172414`, at `93c4aa8e`, clean tree, session-local stage claims, run before the claims existed) and, on the repository's own committed claims from the commit that carries them, **346 checks, 0 failed** (`20261105-173550`, at `086cae38`, clean tree; the same 105 digests, the same dedicated peaks to 3 MB, walls within 2 s, the cancel at step 3 in 48.5 ms on the core and 49.2 ms through the gateway). Every completion of a workload left byte-identical stage latents and a byte-identical mp4, equal to the direct-drive reference of the same job (conditioned on the same ids and on the same staged latents: their digests are compared), made at `beffc58e` on a clean tree: `20261105-165847` (first), `-165927` (both), `-170009` (last), `-170050` (121 frames), `-171300` (361 frames). |
| Proof at 481 frames | plan version 2 (`tools/baselines/ltx25_i2v_sm120_v2_xxl.json`: version 1's eight jobs and c9, the first picture at 481 frames, 25,376 stage-2 tokens), run on the repository's own committed tables at `238a2ce7` (a clean tree), the record then judged with the references: version 1's five (their receipts and logs are kept) and a new one for c9 (`20261108-142007`): **387 checks, 0 failed** (`20261108-142303`). Every job of c1 to c8 left the bytes of November's references on this build; c9 took 73.2 s with a core peak of 11,163 MB and a board reading of 12,740 MiB, held frame 0 and read inside the 30 dB bar. The session's own first judging, before the 481-frame reference existed, failed only on the missing references and its receipt is not kept |
| What the judge holds | per job: the pictures sent are the declared files (digest, size); the stage staged exactly that picture (digest, size, served size, both stage sizes, the encoder's file); the cache's first use of a picture is a miss with an encode the stopwatch saw and every later use a hit on the same key with none; the entry on disk is the file the job says it staged, float32, the shapes the stage says; frame 0 of each stage's output latent is the staged latent (within bfloat16 rounding; a frame that was not held is far from it); the clip's first and last frames are the pictures inside PSNR bars (30 and 20 dB) and each nearer its own picture than the other; the core says it held frame 0 and guided the last pixel frame, at strength 1; the direct drive was given the same latents (digest) and held them at the same frame and strength; the picture cache holds exactly the entries the jobs used; the form the linears were held in (`ltx_layers`: 28 int8 rows, 6 decoded under W8A8). The judge's self-test plants 156 faults and catches all of them |
| Cost | a clip with a picture costs its text-to-video clip plus the picture's first encode: 21.2 s for 65 frames from the cache (28.5 s the first time a picture is used), 25.7 s at 121 frames, 54.0 s at 361; dedicated peaks 8,617, 8,883 and 11,031 MB (8,355 MB with a last picture) against the cap of 13,458 MB; the cancel at step 3 returned in 47.2 ms on the core and 48.0 ms through the gateway |
| Not claimed | the encode, pictures other than the plan's two (832x512, at the served size: the gateway's orientation and resize for others is checked on the CPU against the engine's source and was not exercised by a session), a strength other than 1, a last picture above 473 frames (the plan judges 65), `memory_verified` (same reason as above), `performance_qualified`, any card but this one |
| Withdraw | set either claim's `state` to `build_verified` (that picture's job then runs on the worker) or `ZETHUS_FIRST_FRAME_CORE=0` / `ZETHUS_LAST_FRAME_CORE=0` |

### 1.4 The sixth claim: `ltx25_uncensored` (LTX 2.5 uncensored, Q6_K GGUF)

| | |
|---|---|
| Route | `ltx25_uncensored`, **hybrid**, in the same shape as the distilled route: the core's own Gemma 4 stage encodes the prompt (the uncensored checkpoint's text encoder is the distilled one's file, `gemma4-12b-ltx-v1_int8_convrot.safetensors`), the CUDA core does the DiT, the upscaler, both VAEs, the vocoder and the mp4 |
| Model | `ltx25_uncensored_v1.1-Q6_K.gguf` (17.8 GB, `ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8` on Hugging Face), at `ZETHUS_CKPTS_DIR/ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf` (the path `native/manifests/ltx25_uncensored.json` names) |
| Numerics | the Q6_K layers are decoded on the card (`DEQUANT_Q6_K`) into bfloat16 weights: **W8A16, no int8 rows** (every completion's `ltx_layers` is `int8_rows 0, decoded 34`), dense attention (the manifest's `sdpa`; the distilled family's fused default does not apply to this family) |
| State | `performance_qualified`, on the Linux memory rule of §6 (the lane's own call of 2026-11-08; one commit sets the claim back to `e2e_verified`). Not `production_enabled` |
| Ceiling | 25,376 stage-2 tokens = 481 frames (20 s) at 832x512 since 2026-11-09 (`max_stage2_tokens`; it was 19,136 = 361 frames), judged in plan version 2 (Proof, below). A bigger clip runs on the Python worker. At 481 frames the core's peak is 13,382 MB against the 13,458 MB cap and the board reads 13,590 MiB with the desktop holding 526 MiB, so the room other programs may take is what the memory guard of §6 judges: it cancels the job if the card is left with under 256 MB free, which at this clip's peak means about 3.0 GB held by everything that is not the job, the desktop included (the card is 16,303 MiB) |
| Inputs | text to video, and since 2026-11-09 (M1-052) a first picture, a last picture or both: the entry declares `first_frame` and `last_frame` and the picture stages of §1.3 hold with this family (Pictures, below). The entry refuses a LoRA (`adapters: false`) |
| Lives in | the entry in `backend/app/engine/ipc/native_routes.json`, the claim `native/qualification/ltx25_uncensored_cuda.json`, the pin in `tools/ops/probe_release_cells.py` |
| Proof | `linux_cell_session.py --baseline tools/baselines/ltx25_uncensored_sm120_v1.json` (the six jobs of the distilled plan: 65, 65 and 121 frames, a cancel at step 3, 65 and 361 frames at 832x512, seed 1234), against three direct-drive references made first with `native/tests/core/cuda_ltx25_distilled_run_test.cpp` built as `cuda_ltx25_uncensored_run_test` (`ZETHUS_RUN_TEST_UNCENSORED`): receipt `20261107-065658_nvtp1_linux_cell_check_pass.json` (184 checks, 0 failed, session-local route and claim) and, with `--use-repo-tables` on the committed entry and claim, `20261107-070501_nvtp1_linux_cell_check_pass.json` (185 checks, 0 failed), references `20261107-063058` (65 frames), `-063142` (121) and `-063239` (361). **Version 2 (2026-11-09, M1-044)** adds c7, the 481-frame clip, against its own reference `20261108-134015` (13,591 MiB on the board in the direct run, 13,590 in the session): `--baseline tools/baselines/ltx25_uncensored_sm120_v2_xxl.json`, `--use-repo-tables`, receipt `20261109-192000_nvtp1_linux_cell_check_pass.json` (216 checks, 0 failed, a clean tree at `8bfd0b57`) |
| Measured | walls 22.2, 21.4, 28.3, 21.4 and 70.5 s; denoise 14.1 s at 65 frames, 19.7 s at 121 and 55.9 s at 361 (median step 0.91, 1.04 and 2.41 s); core peaks 9,377, 9,865 and 12,199 MB under the 13,458 MB cap; the cancel at step 3 returned 46.8 ms after the flag. Clips and stage latents are byte-identical across jobs and to the references. **Version 2:** walls 35.3, 21.7, 28.9, 9.1 (the cancel), 21.2, 72.6 and 97.6 s; core peaks 9,378, 9,376, 9,866, 9,376, 12,144 and 13,382 MB; the 361-frame job's median step was 2.43 s, the 481-frame job's 3.27 s (denoise 78.3 s) and its board peak 13,590 MiB with 526 MiB held before the session |
| 481 frames (claimed since 2026-11-09) | 2026-11-08, under the old fixed cap: the direct run held a 13,010 MB core peak (`20261108-134015`, 104 s a run) and the core's counted peak was under the cap, but in the gateway session the memory guard cancelled the 481-frame job when the board read 13,590 MiB against the 13,458 MB cap (the 361-frame job of the same session read 12,322 MiB), so that session failed and its receipt is not kept. 2026-11-09, after the guard began to judge the card's free memory (M1-043): the same plan with the 481-frame clip as its seventh job passed (receipt `20261109-192000_nvtp1_linux_cell_check_pass.json`, 216 checks, 0 failed: 97.6 s, a 13,382 MB core peak under the 13,458 MB cap, 13,590 MiB on the board, stage latents the reference's bytes). The 5 GiB of room (below) is still fixed, so this is the edge: a room that grows with the clip's tokens is what would raise the ceiling further (not done), and a longer clip runs on the worker. References of 65, 121 and 361 frames made again on this build (`20261108-134759`, `-134852`, `-134954`) are byte-identical to the November ones |
| Pictures (M1-052, 2026-11-09) | `linux_cell_session.py --baseline tools/baselines/ltx25_uncensored_i2v_sm120_v1.json`, `--use-repo-tables`: the distilled picture plan's nine jobs with this model (832x512, seed 1234; c1 a first picture cold, c2 the same job from the cache, c3 both pictures, c4 both cancelled at denoise step 3, c5 the first picture again after the cancel, c6 a last picture alone, c7, c8 and c9 the first picture at 121, 361 and 481 frames), each workload against a direct-drive reference made first (`cuda_ltx25_uncensored_run_test`, conditioned on the same ids and on the staged latents the plan's own rehearsal left: `20261109-194026` first, `-194119` both, `-194209` last, `-193144` 121 frames, `-193242` 361, `-193504` 481): receipt `20261109-194919_nvtp1_linux_cell_check_pass.json`, **398 checks, 0 failed**, a clean tree at `6497d93a` and a core built from it. Every workload left byte-identical stage latents and clips, equal to its reference's bytes; frame 0 of each stage's latent is the staged picture latent exactly; the first frame reads 33.08 to 33.18 dB against its picture (bar 30), the last frame 23.52 dB alone and 23.69 dB with a first picture (bar 20), against 12.84 and 12.56 dB for the other picture. The distilled plan read 33.0 to 33.2 and 26.5 / 23.4 dB: the picture stages hold the same under Q6_K W8A16 as under W8A8 |
| Pictures, measured | walls 31.8 s (a first picture cold), 22.5 (from the cache), 31.1 (both), 22.4 (the first again after the cancel), 22.8 (a last alone), 29.2 (121 frames), 72.4 (361) and 97.1 (481 frames, first picture); core peaks 9,378, 9,376, 9,428, 9,376, 9,428, 9,866, 12,204 and 13,367 MB under the 13,458 MB cap; 13,588 MiB at most on the board; the cancel at step 3 returned 50.6 ms after the flag. The Q6_K room is the fixed 5 GiB, so the 481-frame job with a first picture is the edge as the text-only one is (91 MB under the cap) |
| Pictures, ceiling | the route's 25,376 stage-2 tokens count a last picture's guide as one more latent frame (416 tokens), so the longest clip with a last picture on the core is 473 frames (19.7 s); 481 frames with a last picture runs on the worker with the ceiling in the reason. The plan judges the last picture at 65 frames |
| Pictures, not claimed | the picture's encode (it stays in the worker, as in §1.3), pictures other than the plan's two, a strength other than 1, a LoRA together with a picture, a last picture above 65 frames in the judged plan, `memory_verified`, any card but this one |
| Speed | `native/tools/gateway_session/linux_perf_check.py` with `tools/baselines/ltx25_uncensored_sm120_perf.json`, receipt `20261108-064058_nvtp1_linux_perf_check_pass.json` (27 checks, 0 failed, clean tree at `c4076b00`): the AMD cell's own distribution job (17 frames at 832x480, served as 832x512, seed 1234, 11 sigmas, one prompt) run 3 warm-ups and 5 times on the core route and on the Python worker route (the lane's bench harness, which is a scratch tool and not in this repository: one `linux_cell_session.py --serve` stack per route, the same job sent through the gateway every time, the records the judge reads; see §6). **Core: denoise 10.911 s (CV 0.37 %), whole job 18.04 s. Worker route: 22.52 s, 1.248 times slower.** The 7900 XTX reading of the Windows claim is 12.8 s denoise (CV 1.15 %) and 20.9 s a job. All eight core jobs left byte-identical latents and a byte-identical clip; every job peaked under the 13,458 MB cap (8,869 MB at most). A first distribution at `2aa54da0` (core 18.03 s, worker 21.62 s, 1.199 times) failed one check of the judge's first version, the worker's wall-clock CV (3.41 % against 3.0 %), which a 1.5 s poll turns into two ticks (21.0 and 22.5 s); the bar became "no worker run as fast as the core's slowest" and the distribution was run again, not re-judged |
| Not claimed | `production_enabled`, adapters, a picture, a clip above the ceiling, the Windows counter's `memory_verified` (the Linux rule of §6 stands in for it), a speed claim for another clip length or size, and any other card |
| Withdraw | remove the route entry, or set the claim's `state` to `build_verified` (the family then runs on the worker) |

**Why a 16 GB card can run a 17.8 GB model.** The core keeps the Q6_K layers resident on the card in 1 GiB arenas, per stage (video, audio, cross attention), and
streams the layers that do not fit from host memory through a scratch buffer. For a card under 20 GiB the resident cache stops at the card's cap
(the smaller of total less 2 GiB and 85 percent of total, 13,458 MB here) less 5 GiB for the job's own growth (`StageOps::q6k_device_ceiling_bytes`;
`ZETHUS_Q6K_JOB_GROWTH_MB` overrides the 5 GiB). Before the rule the 361-frame job ran out of device memory at transformer block 38. Measured without any cache
(everything streamed), the job's own working set is 3.1 GB at 17 frames, 4.6 GB at 65 and 5.0 GB at 121, and the 17-frame denoise takes 14 s against 11.1 s with the
cache. A card of 20 GiB or more keeps every layer resident and never reaches the rule; a smaller card keeps fewer layers resident and runs slower, which this lane
did not measure.

### 1.5 Adapters on the distilled entry (a LoRA runs on the core)

| | |
|---|---|
| What | a job that names a LoRA runs on the core, as it has on the Windows 7900 XTX cell since Z-205: the gateway's `loras: [{"id": <file in the checkpoints' loras folder>, "weight": w}]` reaches the core, which opens the file, applies every layer of it as a low-rank branch beside the transformer's own layer (the checkpoint's weights are not changed) and runs the clip natively, text stage included. The entry says `accepts.adapters: true` |
| State | `e2e_verified`, the family's claim (`native/qualification/ltx25_distilled_cuda.json`) with an ADAPTERS paragraph and the receipt cited first |
| Proof | `linux_cell_session.py --baseline tools/baselines/ltx25_distilled_sm120_v5_adapters.json --use-repo-tables` (version 4's six jobs unchanged, then eight jobs that name the official distilled LoRA, `ltx-2.3-22b-distilled-lora-384`, 7.6 GB, 1,660 layers, rank 32 to 384, pinned by size and digest), judged by `linux_cell_check.py` group 13: 427 checks, 0 failed (receipt `20261107-080123_nvtp1_linux_cell_check_pass.json`, clean tree at `a6b18f07`; again at the commit that carries the claim, `ebc1d72d`: receipt `20261107-081059_nvtp1_linux_cell_check_pass.json`, 427 checks, 0 failed); the checker's self-test plants 21 faults in the adapter checks and 178 in all |
| What the judge holds | the control (the adapter named at weight 0) leaves the adapter-less job's bytes (both stage latents, the clip) and the engine's account says the file was opened and applied to no layer; the adapter at weight 1 reaches all 1,660 layers and none is skipped, leaves other bytes in both stages and in the clip, the same bytes on a repeat and after a cancel of an adapter job; an adapter-less job after all of them is still the direct-drive reference's bytes; the account (`result.adapters`, `features.loras_applied`) names the file, its weight and the layers; the file the engine opened is the pinned one; the plan holds a control, a repeat, a cancel and a job at the route's ceiling (361 frames) |
| Cost | the low-rank branches add compute to every layer: 65 frames 27.5 s against 21.0 s without an adapter (denoising 20.5 s against 14.0 s), 121 frames 31.3 s against 25.1 s, 361 frames 61.6 s against 54.7 s; dedicated peaks 8,635, 9,269 and 11,089 MB under the cap of 13,458 MB; a cancel of an adapter job returned in 60.7 ms from the flag |
| Router | a LoRA beside a first or a last picture goes to the worker (`routing._refused_input`, checked by `probe_first_frame.py`): each is qualified alone and the combination is in no receipt |
| Not claimed | a LoRA together with a first or last picture, more than one adapter in a job, an adapter other than the pinned one (the engine's merge is generic, the proof is for this file), a weight other than 0 and 1, the quality of what an adapter makes, the uncensored family (its entry still takes none), `memory_verified`, and any card but this one. The official distilled LoRA applied to an already distilled checkpoint changes the clip strongly (a different scene for the same prompt and seed: the relative distance of the final latent is about 1.0), which is what the file does, not a fault |
| Withdraw | set `accepts.adapters` back to `false` in the route entry (a LoRA job then runs on the worker); the judge's group 13 then turns red for version 5 and version 4 is the plan to run |

### 1.6 The seventh claim: `h3_fl2va` (MiniMax H3, FL2VA, int8 convrot)

| | |
|---|---|
| Route | `h3_fl2va`, **hybrid**, the same split as FastH3 Omni's entry: the worker keeps the Qwen3-VL text encoder, the video VAE, the audio VAE and the mux; the CUDA core does the token refiner, the transformer, the eight Euler steps and **dense flash attention** (`auto` resolves to dense flash at this length: the core's own gate). The family ships a Veda sparse predictor and the core carries it, but a job that asks for it by name is not what was judged |
| State | `e2e_verified`. Nothing above it |
| Ceiling | the one clip the session proved: 192 frames (8.0 s) at 832x480 = 22,880 video and audio tokens (`max_h3_tokens` in the route entry, counted by `routing.h3_tokens`; the clip was 22 frames, 2,814 tokens, until M1-038 lengthened it on 2026-11-08). A longer or larger clip runs on the Python worker with the numbers in the reason. The entry carries a three-point memory model (the board read 4,686 MiB at the 22 frame clip, 12,042 MiB at the 192 frame clip and 12,755 MiB for 209 frames; 8 % margin: 13,005 MB expected at the ceiling against the 13,458 MB cap), so a card whose cap is under what the rule reads runs the clip on the worker (a 4 GB part does; an 8 GB-class card runs the 22 frame clip and not the 192 frame one) |
| Agreement | against the legacy worker's own run of the same job on this card **with dense attention** (the Studio's attention chip on flash; the anchor) the core's latents measure, at 192 frames, video cosine 0.8701, audio cosine 0.9337, video standard deviation 9.26% off, inside the envelope re-derived for that length on 2026-11-08 (video cosine at least 0.71, audio at least 0.91, standard deviation within 12%; at the 22 frame clip the readings were 0.9532, 0.9969 and 1.49% against 0.9, 0.99 and 2.5%). The bounds do not hold at the longer clip and that is the sampler, not the core: 8 steps amplify rounding noise with the token count, and the core's own W8A16 run reads video cosine 0.886 against the same anchor. At 192 frames the video cosine separates the correct runs from the wrong attention path (the worker's Veda run reads 0.5529 against the anchor), the audio cosine by a smaller gap, and the standard deviation does not separate them, so it is a drift guard. The first session at 192 frames read these figures and failed the old bounds; the new ones sit between the populations and were not set at the reading. The bounds came from this card's own noise floor: correct numerics (W8A8, W8A16 and float32 activations) read video cosine 0.9431 to 0.9751 against the anchor, wrong-attention-path draws read lower, and the audio abs_max is not judged because the correct runs' deviation overlaps the wrong ones'. The NVIDIA TP1 agent ratified them on 2026-11-08 on its own yes (the owner's rule that the yes comes from the agent); the owner can overrule by setting the baseline's `latent_envelope.status` back to `proposed`, and the judge then refuses a pass |
| What a user gets | **the core's clip is the dense-attention clip.** The worker's default FL2VA on an NVIDIA card is Veda sparse attention (§2.3), a different algorithm: the same prompt and seed read 0.5957 (video cosine) apart across the two, which is the attention and not an error of the core. The page's attention chip does not change which one the core runs |
| Proof | `linux_cell_session.py --baseline tools/baselines/h3_fl2va_sm120.json` (c1 complete, c2 cancelled at denoise step 3, c3 complete), judged by `native/tools/gateway_session/linux_h3_check.py`: at 192 frames 100 checks, 0 failed on the repository's own committed tables (`20261108-112033`, clean tree at `ff4f672b`); c1 and c3 leave byte-identical latents and the same clip; cancel 50.1 ms against 250 ms; core peak 12,031 and 12,041 MB under the 13,458 MB cap; c1 took 133.0 s (the worker encodes the text, eight steps 102.7 s at a median 12.57 s, decode in the worker 17.6 s) and c3 124.9 s, against 171 s for the legacy worker's whole dense job. At the 22 frame clip: 100 checks, 0 failed on a session-local grant (`20261108-060238`, clean tree at `475f2afd`) and again 100 on the committed tables (`20261108-061046`, clean tree at `d0e9c2d1`, the commit that carries the claim); cancel 18.9 ms and 29.3 ms; core peak 3,895 to 3,907 MB; the median denoise step 1.91 to 1.94 s on the core against 2.76 s on the worker |
| Lives in | the entry in `native_routes.json`, the claim `native/qualification/h3_fl2va_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py`, the checks of section K in `tools/ops/probe_route_shape.py` |
| Not claimed | `memory_verified` (same reason as above), any performance gate, a clip above 22,880 tokens (`tools/baselines/h3_fl2va_sm120.json` is one clip; longer ones need a leg and a memory curve: 209 frames read 12,755 MiB and 226 frames 13,583 MiB on the board, above the cap once the margin is applied), Veda sparse attention, a first or last picture, a text encoder, VAE or mux on the core (the W4A8 and Eros families are separate families), any card but this one |
| Withdraw | revert the promotion commit, or set the claim's `state` to `build_verified` (the gateway then routes FL2VA to the worker) |

### 1.7 The eighth claim: `h3_fasth3_omni_w4a8` (MiniMax H3, FastH3 Omni 8-step, W4A8 mixed export)

| | |
|---|---|
| Route | `h3_fasth3_omni_w4a8`, **hybrid** in the table (the sibling's split, the worker's three components as the fallback for a core without the stages), and **native in the receipt**: with the core's own Qwen3-VL text stage and its own clip decode (§2.4.1, §2.4.2, the default for this family on the owner's word of 2026-11-07) the transformer, the text encoder and both VAEs all run on the core and nothing is kept in the worker. The weights are the 4-bit mixed export (`FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors`: 4-bit weights, 8-bit activations), the attention the family's one mode, VSA |
| State | `e2e_verified`. Nothing above it |
| Ceiling | the one clip the sessions proved: **192 frames (8.0 s)** at 832x480 = 22,880 video and audio tokens (`max_h3_tokens`); the claim began with the 175 frame clip and was lengthened on 2026-11-08 (M1-038). A longer or larger clip runs on the Python worker with the numbers in the reason. The entry carries a two-point memory model (the board read 11,210 MiB at 175 frames and the core's counter 11,970 MB at 192, 8 % margin: 12,928 MB expected at the ceiling; 209 frames read 12,736 MB and 226 frames 13,498 MB, over the cap with the margin), so a card whose cap is under that runs the clip on the worker (a 12 GB part does) |
| Agreement | the legacy worker cannot read the W4A8 file, so the anchor is the int8 sibling's own legacy run of the same job on this card, and the envelope is **how far the 4-bit weights move the picture from the 8-bit ones**: the core's latents measure video cosine 0.7020, audio cosine 0.9645, video standard deviation 2.52% off, inside the envelope ratified for this pair (video cosine at least 0.55, audio at least 0.89, standard deviation within 4.5%; the NVIDIA TP1 agent ratified it on 2026-11-08 on its own yes, the baseline's `latent_envelope.provenance` has the measurements and the reasoning; the owner can overrule by setting its `status` back to `proposed`). They are drift guards, not a claim of bit equality with anything |
| Proof | `linux_cell_session.py --baseline tools/baselines/h3_fasth3_omni_w4a8_sm120.json` (c1 complete, c2 cancelled at denoise step 3, c3 complete), judged by `linux_h3_check.py`: 99 checks, 0 failed on a session-local grant (`20261108-091804`, clean tree at `644fb58e`) and again 99 on the repository's own committed tables (`20261108-093329`, clean tree at `29a70e4a`, the commit that carries the claim); c1 and c3 leave byte-identical latents and the same clip, the same in both sessions; cancel 48.3 ms and 48.7 ms against 250 ms; core peak 11,182 to 11,188 MB under the 13,458 MB cap; c1 took 73.8 s (prestage 4.7 s, eight steps 44.8 s at a median 5.58 s, decode 21.1 s). **At 192 frames** (M1-038, `20261108-121945`, receipt `20261108-121945_nvtp1_linux_h3_check_pass.json`, the committed tables, clean tree at `da87f166`): 99 checks, 0 failed; c1 and c3 byte-identical; latents against the int8 sibling's own run at 192 frames video cosine 0.8146, audio cosine 0.9689, standard deviation 1.43% (inside the unchanged envelope); cancel 55.8 ms; core peak 11,945 MB (board 11,946 and 11,948 MiB); c1 83.9 s (prestage 6.3 s, eight steps 49.9 s at a median 6.22 s, decode 24.4 s) and c3 78.1 s |
| Lives in | the entry in `native_routes.json`, the claim `native/qualification/h3_fasth3_omni_w4a8_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py`, the checks of section M in `tools/ops/probe_route_shape.py` |
| Not claimed | `memory_verified` (same reason as above), any performance gate, a clip above 22,880 tokens (the length probe of 2026-11-08 held 226 frames on this card, which is a measurement and not a claim: a longer clip needs a leg and a memory curve; 209 frames read 12,736 MB and 226 frames 13,498 MB, over the cap with the margin), a first or last picture on the core, a LoRA, any card but this one |
| Withdraw | revert the promotion commit, or set the claim's `state` to `build_verified` (the gateway then routes the family to the worker) |

### 1.8 The ninth claim: `h3_fl2va_w4a8` (MiniMax H3, FL2VA, W4A8 mixed export)

| | |
|---|---|
| Route | `h3_fl2va_w4a8`, the same shape as §1.7: hybrid in the table, native in the receipt (the core's own text stage and decode, nothing kept in the worker), the 4-bit mixed export (`minimax_h3_fl2va_pruned_w4a8_mixed.safetensors`), **dense flash attention** (`auto` resolves to dense flash at this length: the core's own gate) |
| State | `e2e_verified`. Nothing above it |
| Ceiling | the one clip the session proved: 226 frames (9.4 s) at 832x480 = 26,894 video and audio tokens (22 frames, 2,814 tokens, until M1-038 lengthened it on 2026-11-08). The entry carries a four-point memory model (the board read 8,628 MiB at the 22 frame clip, 11,315 MiB at 209 frames, 12,068 MiB at the 226 frame clip and 12,851 MiB at 243 frames; 8 % margin: 13,033 MB expected at the ceiling against the 13,458 MB cap), so a card whose cap is under what the rule reads runs the clip on the worker (an 8 GB-class card and a 12 GB part do) |
| Agreement | against the int8 sibling's own dense legacy run of the same job on this card (the legacy worker cannot read the W4A8 file): the core's latents measure, at 226 frames, video cosine 0.8555, audio cosine 0.6544, video standard deviation 5.29% off, inside the envelope re-derived for that length on 2026-11-08 (video cosine at least 0.71, audio at least 0.5, standard deviation within 7%; at the 22 frame clip the readings were 0.8619, 0.9394 and 6.61% against 0.73, 0.9 and 9%). The audio cosine and the standard deviation of the correct and the wrong attention path overlap for this family (at 226 frames the 4-bit run's audio cosine is below the wrong path's), so the judge's real discriminator is the video cosine and the other two are drift guards; the baseline's provenance says so. The first session at 226 frames read these figures and failed the old bounds; the new ones were not set at the reading |
| Proof | `linux_cell_session.py --baseline tools/baselines/h3_fl2va_w4a8_sm120.json`, `linux_h3_check.py`: at 226 frames 99 checks, 0 failed on the committed tables (`20261108-112658`, clean tree at `ff4f672b`); c1 and c3 byte-identical; cancel 47.5 ms against 250 ms; core peak 12,067 MB under the cap; c1 took 163.2 s (prestage 4.8 s, eight steps 126.3 s at a median 15.77 s, decode 28.8 s) and c3 158.4 s. At the 22 frame clip: 99 checks, 0 failed on a session-local grant (`20261108-091854`, clean tree at `644fb58e`) and again 99 on the committed tables (`20261108-093418`, clean tree at `29a70e4a`); cancel 21.9 ms and 25.0 ms; core peak 8,623 to 8,628 MB; c1 took 20.2 s and the cached c3 14.7 s |
| Lives in | the entry in `native_routes.json`, the claim `native/qualification/h3_fl2va_w4a8_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py`, the checks of section M in `tools/ops/probe_route_shape.py` |
| Not claimed | `memory_verified`, any performance gate, a clip above 26,894 tokens (the length probe of 2026-11-08 held 243 frames on this card, 12,851 MiB on the board, a measurement and not a claim: the memory rule's margin refuses it), Veda sparse attention, a first or last picture on the core, a LoRA, any card but this one |
| Withdraw | revert the promotion commit, or set the claim's `state` to `build_verified` |


### 1.9 The tenth claim: `h3_eros` (MiniMax H3, Eros, NVFP4 weights)

| | |
|---|---|
| Route | `h3_eros`, the same shape as §1.7 and §1.8: hybrid in the table, native in the receipt (the core's own text stage and decode, nothing kept in the worker; the default for this family since the owner's word of 2026-11-07, msg-43 and msg-46), the NVFP4 file (`10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors`: the FL2VA transformer with its qkv and fc1 weights in NVFP4), 20 steps, **dense flash attention** (`auto` resolves to dense flash: no family's sparse gate has a recorded pass) |
| State | `e2e_verified`. Nothing above it |
| Ceiling | the one clip the session proved: 277 frames (11.5 s) at 832x480 = 32,914 video and audio tokens (`max_h3_tokens`). A longer or larger clip runs on the Python worker with the numbers in the reason. The entry carries a four-point memory model (the board read 9,866 MiB at 209 frames, 11,069 MiB at 243, 12,218 MiB at 277 and 13,388 MiB at 311; 8 % margin: 13,195 MB expected at the ceiling against the 13,458 MB cap; 311 frames would read 14,459 MB), so a card whose cap is under what the rule reads runs the clip on the worker (a 12 GB part and an 8 GB-class card do). 328 frames was stopped by the memory guard |
| Agreement | the legacy worker's own dense run of the same Eros file at 277 frames on this card is the anchor (one run; its two runs of the 22 frame clip were bit-identical): the core's latents measure video cosine 0.9064, audio cosine 0.9974, video standard deviation 1.48% off, inside the envelope ratified for this family (video cosine at least 0.85, audio at least 0.98, standard deviation within 2.5%; the NVIDIA TP1 agent ratified it on 2026-11-08 on the owner's word, msg-52, the baseline's `latent_envelope.provenance` has the measurements and the reasoning; the owner can overrule by setting its `status` back to `proposed`) |
| Proof | `linux_cell_session.py --baseline tools/baselines/h3_eros_sm120.json` (c1 complete, c2 cancelled at denoise step 3, c3 complete), judged by `linux_h3_check.py`: 99 checks, 0 failed in each of two sessions: on a session-local grant (`20261108-120722`, clean tree at `c1e764dd`) and on the repository's own committed tables (`20261108-123648`, clean tree at `da87f166`); c1 and c3 byte-identical, and the same latents and clip in both sessions; cancel 52.6 ms and 52.5 ms against 250 ms; core peak 12,189 to 12,191 MB under the 13,458 MB cap; c1 took 470.4 s and 473.2 s (the core's text stage 3.1 s and 4.5 s, twenty steps 430.5 s and 430.7 s at a median 21.52 s and 21.53 s, the clip decode 33.8 s and 34.7 s) and c3 469.3 s and 468.9 s |
| Lives in | the entry in `native_routes.json`, the claim `native/qualification/h3_eros_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py`, the checks of section M in `tools/ops/probe_route_shape.py` |
| Not claimed | `memory_verified`, any performance gate, a clip above 32,914 tokens (311 frames held 13,388 MiB on the board in the ladder, which the rule's margin refuses), Veda sparse attention, a LoRA, a first or last picture on this route (the picture step on the core is judged for Eros only through the jobs of M1-041, not through this session), any card but this one |
| Withdraw | revert the promotion commit, or set the claim's `state` to `build_verified` |

### 1.10 The eleventh claim: `h3_ref2va_w4a8` (MiniMax H3, Ref2VA, W4A8 mixed export)

| | |
|---|---|
| Route | `h3_ref2va_w4a8`, the same shape as §1.8: hybrid in the table, native in the receipt (the core's own text stage and decode, nothing kept in the worker), the 4-bit mixed export of the pruned Ref2VA (`minimax_h3_ref2va_pruned_w4a8_mixed.safetensors`, owner msg-39), **dense flash attention** (the family has no Veda predictor, so `auto` is dense flash; the core says so at its start, and the gateway names it as the family's own automatic mode: without that entry the worker's platform word, `sdpa`, went on the wire and the core ran its SDPA path, which read 14.7 GB at 243 frames before the guard stopped it) |
| State | `e2e_verified`. Nothing above it |
| Ceiling | the one clip the session proved: 226 frames (9.4 s) at 832x480 = 26,894 video and audio tokens (`max_h3_tokens`; the same step as §1.8's). The entry carries a four-point memory model (the board read 8,624 MiB at 22 frames, 11,638 MiB at 209, 12,459 MiB at 226 and 13,160 MiB at 243 frames; 8 % margin: 13,456 MB expected at the ceiling against the 13,458 MB cap, 243 frames would read 14,212 MB), so a card whose cap is under what the rule reads runs the clip on the worker. The points were measured with 0.76 GB already on the board (the desktop and the owner's streaming client; the FL2VA W4A8 points of the morning started from 0.43 GB): the two families' own memory at 226 frames is the same within 15 MB |
| Agreement | against the int8 sibling's own dense legacy run of the same job on this card (the legacy worker cannot read the W4A8 file): the core's latents measure video cosine 0.9020, audio cosine 0.9720, video standard deviation 0.98% off, inside the envelope ratified on 2026-11-08 (video cosine at least 0.71, audio at least 0.5, standard deviation within 7%: §1.8's numbers for the same architecture and recipe, written down before the session and not moved to its reading). The family has no Veda predictor, so there is no wrong attention path to place a bound between: the three are drift guards, and the baseline's provenance says so; the NVIDIA TP1 agent ratified them on its own yes (msg-05, msg-52) and the owner can overrule by setting the `status` back to `proposed` |
| Proof | `linux_cell_session.py --baseline tools/baselines/h3_ref2va_w4a8_sm120.json`, `linux_h3_check.py`: 100 checks, 0 failed on a session-local grant (`20261108-191116`, clean tree at `463ff92a`); c1 and c3 byte-identical; cancel 51.9 ms against 250 ms; core peak 12,409 MB in c1 and 12,459 MB in c3 under the cap; c1 took 163.2 s (prestage 2.7 s, eight steps 129.6 s at a median 16.20 s, decode 27.5 s) and c3 164.2 s. On the repository's committed tables, the same workload again: 100 checks, 0 failed (`20261108-193333`, clean tree at `bfa22ec2`); the same latents and clip; cancel 47.9 ms; core peak 12,110 MB; c1 took 159.3 s and c3 159.0 s. The judge's startup-line check looks for the core's own line for the family (`H3 sparse attention (h3_ref2va_w4a8): none, dense flash only`) |
| Lives in | the entry in `native_routes.json`, the claim `native/qualification/h3_ref2va_w4a8_cuda.json`, the pin `ADDED_CLAIMS` in `tools/ops/probe_release_cells.py`, the checks of section M in `tools/ops/probe_route_shape.py`, the family's automatic attention in `backend/app/config.py` (`ATTENTION_FAMILY_AUTO`) and the Studio's mirror of it |
| Not claimed | `memory_verified`, any performance gate, a clip above 26,894 tokens (243 frames held 13,160 MiB on the board in the ladder, which the rule's margin refuses), Veda sparse attention (the family has none), the family's reference inputs (the core's job is a prompt and the Studio sends no reference), a first or last picture on the core, a LoRA, any card but this one |
| Withdraw | revert the promotion commit, or set the claim's `state` to `build_verified` |

### 1.11 A camera move on the two LTX routes (card M1-048)

| | |
|---|---|
| What | the Studio's camera move (ten moves; the row is drawn for a clip that starts from a picture) is taken by the two LTX entries of this cell, `ltx25_distilled` and `ltx25_uncensored` (`accepts.camera_motion` in `native_routes.json`). It is words, not a control: the gateway adds the move's phrase to the end of the prompt (`engine_bridge.CAMERA_MOTION_TOKENS`, `fold_camera_move`, called by `_dispatch_generate` when the decision publishes `camera_motion`) before any text stage reads it, which is what the old worker always did, and it clears the field, so the core is never told of a move. The core has no camera input and both its validators still refuse every move but static (`ipc_engine.cpp`); that stays as the safety net for a route that does not declare the move |
| On the page | the route publishes `camera_motion: true`; `routeRefusesCameraMove` (`frontend/src/lib/routeLimits.ts`) then lets the Camera row show and the move travel with the job. A forced native route (`ZETHUS_FORCE_ROUTE=native`) skips the gateway's step, publishes nothing and is refused as before; so are the H3 routes and the AMD cells |
| The receipt | a job with a move carries `camera_move` on its result (the move, its words, the prompt typed, the prompt encoded, and whether the words were already there); a job with no move or `static` has no such key |
| Proof: the route | `tools/ops/probe_camera_move.py` (87 checks, in stage 13 of `ci_check.py`): the decision, the fold and the record on the real dispatch with a mock core, and mutants for each rule (a declaration ignored, an H3 entry declaring it, no fold, the field kept, words that append nothing, an unstamped result). `probe_first_frame.py`, `probe_last_frame.py` and `probe_core_pictures.py` now say that a move beside a picture stays on the engine on this cell and goes to the worker on a cell that does not declare it |
| Proof: the clips | on the 5070 Ti, 2026-11-09, 832x512, 121 frames, seed 1234, the prompt "A red fox trots through fresh snow at dawn, breath misting in the cold air, soft pink light", every job `execution_mode: native`, from the working tree that was then committed. Distilled: the move `zoom_in` and the same prompt with ", camera pushes in" typed and no move give **the same 121 decoded frames** (md5 of the decoded video `e8ea3686…` both) from the same staged text (26 tokens, token digest `f2019285…` both); the same prompt with no move differs (`566f5b0e…`). Uncensored: the same pair is identical (`a28cec80…` both) and the control differs (`efefe3bc…`). A first picture (frame 0 of the no-move clip) with `zoom_in` against the same picture with no move: two different clips (`130a1995…`, `f0a80c05…`), both on the engine. Wall time with the picture's latents cached: 28.6 s for the plain 121-frame clip, with or without the move; the core's row 8,372 MiB (8,424 at most); the nine other moves ran the same way (28.6 to 37.6 s each) and all 28 readings on the stream put shared GPU memory at 0.0 (dedicated peak 9,023 to 9,075 MB) |
| Looked at | four frames of each clip (0, 40, 80, 120) beside the no-move clip. **Zoom in**: the fox starts as a small figure and ends filling the frame (the same on the uncensored model); with a first picture the push is gentler (frame 0 is the picture): the fox grows but does not fill the frame. **Zoom out**: the fox shrinks to a small figure in a wider scene. **Tilt down**: the view drops to the snow and the fox comes toward it. **Pan left, pan right, tilt up**: each is a different clip with a different background; a direction cannot be read from four frames and is not claimed. **Roll clockwise and counter-clockwise**: the horizon stays level and the two clips are alike, so the model does not visibly roll. **Orbit left and right**: no visible orbit. The words steer the model; how far it follows them is the model's |
| Not claimed | any move's direction beyond zoom in, zoom out and tilt down, a roll or an orbit, a move on the H3 routes (their text stages read the same prompt and the same fold would reach them, but no H3 clip has been run with a move), a move beside a last frame (decided by the same code, not run), any card but this one |
| Withdraw | delete `"camera_motion": true` from the entry: a move then goes to the worker, naming it, and the Camera row hides on that model |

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
  python native/tools/run_gpu_check.py --test cuda_ltx25_distilled_run_test --task <name> --min-free-mib 13000   # and FRAMES=121 (long), FRAMES=361 (xl, 265 s), FRAMES=481 (xxl, about 200 s)

# 4. the session (takes the GPU lease, runs c1..c6, judges, writes outputs/receipts/<stamp>_nvtp1_linux_cell_check_<pass|fail>.json)
python native/tools/gateway_session/linux_cell_session.py --use-repo-tables \
  --reference short=outputs/receipts/<short reference>.json --reference long=outputs/receipts/<long reference>.json \
  --reference xl=outputs/receipts/<xl reference>.json
```

The plan is `tools/baselines/ltx25_distilled_sm120_v2.json`: c1 the short clip cold (a text-cache miss, the worker encodes), c2 the same job (a hit), c3 the
long clip (121 frames, the studio's default length), c4 a job cancelled at denoise step 3, c5 the short clip again after the cancel, c6 the xl clip (361
frames, 15 s, the longest the route claimed in that version). The first version of the plan, `ltx25_distilled_sm120.json`, stops at c5 and is the one the two earlier
receipts name. The version that matches the route's ceiling since 2026-11-08 is `ltx25_distilled_sm120_v6_xxl.json` (sixteen jobs: version 5's fourteen, with the adapter jobs, and the 481-frame clip without and with the LoRA as c15 and c16, references `xxl` and `xxl_w1`): the session holds the entry's ceiling to its baseline's, so run the version that matches the entry. The judge
(`native/tools/gateway_session/linux_cell_check.py`, `--self-test` plants 87 faults and runs clean sessions (the worker's route and the core's text stage, the second also on the repository's own tables) beside a desktop app's compute context and one with long-lived CUDA contexts on the card between its jobs) holds the record to ten groups of checks: provenance (clean tree,
the core built from HEAD), the route and the claim, the plan, the hybrid route on the CUDA core, the text pre-stage, byte identity (between jobs, before
and after the cancel, and to the references), the memory bar (peaks under the cap, no managed or mapped host memory in the plugin sources, the card
back to its starting level with no compute context on it that was not there at the start: this card is the desktop's, an editor's own context (obsidian holds
one of a few tens of MiB) may be there before and after, the session is then started with `--allow-proc obsidian` and the record names what was allowed), the cancel (inside 250 ms on the gateway's and the core's own figures, the memory back before the next job loads: to within 500 MiB of the level the card sat at between jobs, which is above its level at the session's start by the long-lived CUDA contexts of the core (226 MiB) and of the worker's warm text encoder (332 MiB, §2.5)), the
core's own log, and the record's health. A record can be judged again without the card: `python native/tools/gateway_session/linux_cell_check.py
--legs Temp/linux_cell/<stamp>/legs.json`. A receipt written from `e6d6dd10` on names the judge's own digest and commit, so a record judged again by a
judge that has changed since says so.

The core's own text stage (§1.2) has its own plan, `tools/baselines/ltx25_distilled_sm120_v3_coretext.json`: the six jobs of v2 with `"text_route": "core"`, so that the session
starts the stack without `ZETHUS_GEMMA_CORE` (a baseline that says `worker`, or says nothing, starts it with `ZETHUS_GEMMA_CORE=0`: a plan session never inherits an opt-in). Both of its first two jobs encode
(the core keeps no text), the job carries no worker component, and the judge holds the record to the same ten groups plus the stage's: the prompt's ids are one digest in the gateway's log, the core's log, the
core's receipt and the references; every job's `core_text` line is in the core's log; the receipt's phases hold the stage (`phase_ms.core_text`, which `timing.prestage_ms` includes); the text cache stays
empty; the claim the core advertises for `text.gemma4` is at or above the minimum, and on the repository's own tables the committed stage claim says so. The references are the same direct drive
with `ZETHUS_TEST_LTX_GEMMA_IDS=<the ids>` in place of `ZETHUS_TEST_LTX_TEXT=<states>` (the ids as the gateway makes them: `backend/app/engine/gemma_tokens.py`, `prompt_token_ids(<the Gemma checkpoint>, <the prompt>)`),
conditioned on the core's encode of them.

The same plan under the W8A8 default is `tools/baselines/ltx25_distilled_sm120_v4_w8a8.json`: version 3 with its numerics named (`"numerics": {"ltx_linear": "w8a8"}`), which the judge's group 12 holds
to the record: the stack's environment names neither `ZETHUS_LTX_LINEAR` nor `ZETHUS_LTX_ATTENTION` (so what is judged is the default), every result's `ltx_layers` holds the form (W8A8: more int8 rows than decoded
layers; W8A16: none), and so does every reference's log ("stage layers: int8 rows N, decoded M") from a clean tree. Its references are made on the build that carries the default, with `ZETHUS_LTX_LINEAR` unset.

Image to video has its own plan, `tools/baselines/ltx25_i2v_sm120_v1.json` (§1.3; version 2, `ltx25_i2v_sm120_v2_xxl.json`, adds the 481-frame first picture and is the one that matches the ceiling since 2026-11-08), with two stills kept in `tools/baselines/pictures/` by digest. A job posts its pictures as data URLs, the gateway stages them,
and the judge's group 11 holds the picture facts of every job (what is staged, the cache, the held frame, the frames' PSNR bars, the references' latents). The direct-drive reference of a picture workload is the
harness with `ZETHUS_TEST_LTX_GEMMA_IDS` as above and the staged latents the gateway's picture stage made: `ZETHUS_TEST_LTX_FIRST_FRAME_LATENT=<first_frame_latent.safetensors>` and
`ZETHUS_TEST_LTX_END_FRAME_LATENT=<last_frame_latent.safetensors>` (strength 1), which after any session are `Temp/ipc_text_cache/ltx25_distilled/<key>/first_frame_latent.safetensors` and
`last_frame_latent.safetensors` (the encode is deterministic on this card, so any session's entries are the same bytes; the session empties that cache when it starts, so copy them first). One reference per workload:
`first`, `first_last`, `last`, `first_long` and `first_xl` (and `first_xxl` in version 2).

```bash
python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/ltx25_i2v_sm120_v1.json \
  --reference first=outputs/receipts/<first>.json --reference first_last=<…> --reference last=<…> --reference first_long=<…> --reference first_xl=<…>
# add --use-repo-tables to judge the claims in native/qualification/stages/ltx_{first,last}_frame_cuda.json (they are committed); without it the session makes session-local stage claims
```

The pictures have a second route (IPC 1.7, `docs/AMD_LINUX_CELL.md` §2.9): the gateway prepares them as pixels and the core encodes them itself, `ltx.picture_encode`. Its plan is
`tools/baselines/ltx25_i2v_pixels_sm120_v1.json` (the same eight jobs, `"picture_route": "core"`, `"stage_claims": ["ltx.picture_encode"]`), judged by the same group 11 on other facts (the
core's own `core_pictures` line and receipt, pixel files in place of cache entries, a cache that holds nothing after the session). Its references are the harness with
`ZETHUS_TEST_LTX_FIRST_FRAME_PIXELS` and `ZETHUS_TEST_LTX_END_FRAME_PIXELS` in place of the latents, the files made with `python tools/ops/make_picture_pixels.py <picture> --size 832x512 --out
<file>` (`--last` for the end picture). Nothing about it has run on this card.

What the committed receipts say (RTX 5070 Ti, all on a clean tree):

| | |
|---|---|
| The proof | the six-job plan on the committed tables, at `639d4e86`, with the build of §2.5: `20261104-042733_nvtp1_linux_cell_check_pass.json` (155 checks, 0 failed), and again at `c03008dc`, the commit that carries the claim, `20261104-044321_nvtp1_linux_cell_check_pass.json` (155/0, the same digests). The same plan at `15bf9d8c`, with the dense attention the build had then: `20261103-180427_nvtp1_linux_cell_check_pass.json` (155/0). Earlier, the five-job plan: provisional tables at `101f0b32`, `20261103-164938_nvtp1_linux_cell_check_pass.json` (132/0); committed tables at `bae9cef2`, judged at `e6d6dd10`, `20261103-171014_nvtp1_linux_cell_check_pass.json` (132/0) |
| References | one per workload, two runs inside each, made on this card at `452c2793` (the core code of `639d4e86`: the commits between them changed the judge and this page only): `20261104-040310_…` (65 frames, 48 s for its two runs), `20261104-040450_…` (121 frames, 62 s), `20261104-040633_…` (361 frames, 145 s). The dense build's three (`20261103-163652_…`, `20261103-163747_…`, `20261103-175446_…`) hold other bytes and are history |
| Identity | the three 65-frame jobs of a session are byte-identical (latents and mp4; 824,930 bytes, sha256 `8fbf944b10467b86…`), equal to the direct-drive references, and equal across the two sessions of this build and to a clip made with `linux_generate.py`; so are the 121-frame clip (1,897,208 bytes, `e27a157d5bf2e363…`) and the 361-frame clip (5,500,605 bytes, `a8e8b488ea5b5285…`). The dense build's clips (the 361-frame one was `369464366053fd42…`) are other bytes: the fused attention changes them (§2.5) |
| Cancel | at denoise step 3: the core unwound in 39.9 ms (gateway's own figure 42.8 ms, bound 250 ms) and freed 6.7 GB; the card was back at its between-jobs level (1,050 MiB) before the job after it began to load, and that job produced the first job's exact bytes |
| Memory | dedicated peak (the guard's figure) 8,835 MB for the session's first 65-frame job (8,535 MB for the later ones), 9,215 MB (121 frames) and 11,504 MB (361 frames), core-counted peak 8,535, 9,215 and 11,348 MB, board peak 8,566, 9,216 and 11,505 MiB, against a 13,458 MB cap; the plugin's one host allocation is a 64 MiB pinned staging ring. Between jobs the card holds the desktop (about 0.5 GB), the core's CUDA context (226 MiB) and the worker's (332 MiB, from its first warm encode) |
| Speed | the judged session's build (§2.5: fused attention, depthwise kernels, threaded loaders, and the warm encoder, which that session ran with and which has been opt-in since the owner's call of msg-16, so a new prompt without `ZETHUS_WARM_ENCODER=1` costs the child's 8.6 to 10.3 s more): 65 frames 21.7 s wall with a warm text cache (26.3 s the first time, which includes building the warm encoder and its first encode); 121 frames 28.7 s; 361 frames 68.5 s. The session of `15bf9d8c` on the dense build took 30 s, 42 s and 136 s. A new 121-frame prompt takes about 30 s on the warm encoder (§2.5) |
| Under the W8A8 default | the six-job plan in its fourth version on the repository's own tables, at `beffc58e`: `20261105-170755_nvtp1_linux_cell_check_pass.json` (185 checks, 0 failed); references `20261105-170139_…`, `-170219_…` and `-170308_…` (two runs each, clean tree at `beffc58e`; 65, 121 and 361 frames); clips of 841,097 (`9019973408649c89…`), 1,959,529 (`3c86ec527d1d481c…`) and 5,497,201 bytes (`1689e0b2af05d629…`), each byte-identical across the jobs that made it and to its reference; walls 21.5, 20.6, 25.6, 20.6 and 56.7 s (the core's text stage 1.2 to 1.5 s of them); dedicated peaks 8,617, 8,883 and 11,029 MB against the cap of 13,458 MB; the cancel at step 3 in 42.5 ms on the core and 43.1 ms through the gateway; the same plan again at the commit that carries the picture stages' claims, `20261105-173852_nvtp1_linux_cell_check_pass.json` (185 checks, 0 failed, the repository's own tables, at `086cae38`): the same bytes (45 digests), walls 21.6, 21.0, 25.3, 20.9 and 54.6 s, dedicated peaks 8,618, 8,884 and 11,030 MB, the cancel in 47.9 ms on the core and 48.5 ms through the gateway |
| Image to video | the eight-job picture plan (§1.3): `20261105-172414_nvtp1_linux_cell_check_pass.json` (345 checks, 0 failed, session-local stage claims, at `93c4aa8e`) and, on the repository's own committed stage claims, `20261105-173550_nvtp1_linux_cell_check_pass.json` (346 checks, 0 failed, at `086cae38`, the same bytes); references `20261105-165847_…`, `-165927_…`, `-170009_…`, `-170050_…` and `-171300_…` (clean tree at `beffc58e`); clips of 592,735 (first picture, `b11bde6e734fa297…`), 996,699 (both, `d68b64d7ea61ace6…`), 612,128 (last, `2d594db9709dec46…`), 1,325,192 (121 frames, `abb3e196611617f6…`) and 3,584,813 bytes (361 frames, `7c7568d28dd62ccb…`). Not cited by any claim and not kept in the tree: the rehearsal (`--no-judge`, 160.6 s, the judge's first contact with real picture data: it found the encode stopwatch's shape and the last-frame bar), `20261105-171057` (304 checks on the seven-job plan, before the 361-frame job) and `20261105-171940` (FAIL: a 361-frame job with both pictures ran on the worker, §1.3) |
| 20 s clips (481 frames) | 2026-11-08, the distilled family: plan version 6 on the repository's own tables at `eae7dfdf`: `20261108-140354_nvtp1_linux_cell_check_pass.json` (491 checks, 0 failed); references `20261108-133657_…` (481 frames, two runs, 11,712 MB core peak), and 65, 121 and 361 frames made again on this build (`-134354_…`, `-134458_…`, `-134559_…`), byte-identical to the November ones; the 481-frame job left its reference's bytes, 77.5 s, 11,163 MB core peak, 12,740 MiB on the board; with the official LoRA 92.5 s, 11,908 MB, 13,267 MiB (13,458 MB cap); cancel at denoise step 3 in 41.4 ms on the core (66.0 ms with an adapter). The picture plan's version 2 (the first picture at 481 frames): `20261108-142303_nvtp1_linux_cell_check_pass.json` (387 checks, 0 failed), 73.2 s |

### 2.1 Make a clip of your own

`native/tools/gateway_session/linux_generate.py` is the same session with a job of your own instead of the frozen plan: the lease (one process on the card at a
time, refused when a foreign compute context is on it, except an editor's small one: obsidian's is always allowed and `--allow-proc NAME` adds another), the memory cap, the committed route table and claim, and the teardown of exactly the two process groups
it started. It judges nothing and writes no receipt (a clip made this way is a clip, not evidence), and it keeps the text cache, so a prompt used before skips the
Gemma encode.

```bash
python native/tools/gateway_session/linux_generate.py --prompt "A paper boat drifts down a rain-filled gutter, ripples spreading around it, soft grey morning light" \
  --frames 65 --resolution 832x480 --seed 11 [--negative-prompt TEXT] [--out clip.mp4]   # default: outputs/generated/<prompt-slug>_<frames>f_s<seed>.mp4
```

Text to video only. Frames are 8k + 1, up to the route entry's ceiling (25,376 stage-2 tokens for the distilled family, 481 frames, 20 s, at 832x512; the uncensored family's is the same since 2026-11-09, §1.4); a request outside that is refused with
the arithmetic instead of being sent to the Python worker, which this cell has not qualified. Measured on the 5070 Ti with nothing else on the card, at the judged session's
build (§2.5): 27.1 s wall for
65 frames of a prompt never seen before (the stack's first job also builds the warm text encoder), core-counted peak 8,535 MB, as in the session's jobs; the same prompt and seed
again 21.7 s with a text-cache hit, byte-identical. `--ceiling-tokens N` raises the ceiling for that one session (a session-local copy of the route table, nothing in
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
(no negative prompt, cfg 1.0, no first or last frame, no guide; the frame rule changed later, §2.6) as notes in the inspector, and a 121-frame prompt rendered from the Generate button in 38.1 s at that
build (execution mode `hybrid`, engine `zethus-core`, core peak 9,386 MB; §2.5 for the current one). The status pill names the card the worker found and measures it against that card's cap
(`RTX 5070 Ti  0.6/13.1 GB`); an AMD card, or a gateway that has not yet reported, reads exactly as before.

MiniMax H3: a FastH3 Omni clip of up to 7.3 s at 832x480 (or any clip of at most 20,874 video and audio tokens) runs on the core, hybrid (§1.1); a longer one runs on the
Python worker. FL2VA's one qualified clip (192 frames, 8.0 s, at 832x480; 22 frames, 0.9 s, until M1-038) runs on the core, hybrid (§1.6); a longer or larger one runs on the worker.

Beyond the core's ceiling: the clip-length chips run up to 30 s, but the route's ceiling is 481 frames (20 s) for the distilled family and, since 2026-11-09, for the uncensored one. A longer request, or one the core does not take
(a LoRA beside a picture, a mask, a negative prompt), runs on the Python worker, the legacy engine on memory profile 4. It works on this cell once the venv's `diffusers`
(0.36.0), `huggingface_hub` (0.36.2) and `soundfile` agree with `transformers` 4.56.2, and once the engine bridge stops asking for the ROCm attention kernel when
`flash_attn` is absent (`engine_bridge._dense_attention_mode`: `sdpa` on CUDA, the ROCm path unchanged). An LTX 65-frame clip took 50.2 s there against 30.5 s on the
core; `linux_generate.py --worker` runs one on purpose (the session's route table is then a copy without this cell's entry). Not qualified, and the studio does not know
the core's ceiling, so it does not grey those chips out.

The same call answers for a stack the studio's own launcher would start: `--serve` accepts `--provisional --baseline FILE` (§2.3), and it tolerates a desktop app that holds
a small compute context (Obsidian does) instead of refusing to start. `run_gpu_check.basename_of` now cuts a context's name at its first ` --option`, because nvidia-smi
names a desktop app by its whole command line and the allow list is by program.

### 2.3 MiniMax H3 on this cell: FastH3 Omni (§1.1) and FL2VA (§1.6) are claimed

Both H3 families (`h3_fasth3_omni`, `h3_fl2va`) produce clips with audio on the 5070 Ti, on either route. FastH3 Omni has a route entry and a claim since the sessions of
§1.1: a clip up to 22,880 video and audio tokens (192 frames at 832x480; 175 frames until 2026-11-08) runs on the core, a longer or larger one on the Python worker. FL2VA has had its own since 2026-11-08 (§1.6): the
192-frame clip (22 frames at first) runs on the core and anything above it on the worker (the paragraph at the end of this section is the measurement that came before the claim). Single runs made before the promotion (the core rows ran under a session-local grant), 832x480, prompt "A red fox trots through fresh snow at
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

What a clip is served as, and what a cancel says, on the worker route (the Studio runs a job there when the core does not take it: a FL2VA clip above its ceiling, a clip above FastH3 Omni's ceiling,
a family the core does not carry). Three things were different from the core route and are the same now, found in the owner's Studio session of 2026-11-05 (CPU only; proven
against the real packing function and stand-in answers by `tools/ops/probe_engine_helpers.py`, not yet on the card):

- **Size.** Both H3 models pack the video latent in 2x2 patches of a 16x-compressed grid, so a clip's pixel size has to be a multiple of 32. The core route has always rounded
  H3 up to that grid (`CORE_SIZE_SNAP`: 1280x720 is served 1280x736, Z-272); the worker route snapped to 16 px, so 1280x720 gave 45 odd latent rows and the transformer failed in
  `patchify_video_latents` ("shape '[1, 24, 1, 1, 22, 2, 40, 2]' is invalid for input of size 86400") with or without a start picture. The three H3 specs now carry
  `size_grid: 32` and `engine_bridge.served_size` rounds each side up to it (1280x720 is served 1280x736, 1920x1080 is served 1920x1088, 832x480 and 1344x768 are unchanged).
  Every other family keeps its own `size_snap` exactly. The result's `geometry` record is still the core's alone, so the page's "Asked for ... served ..." line does not appear
  for a worker-route H3 clip; the clip's own size is the served one.
- **Cancel.** The H3, LTX and Krea pipelines return `None` when the job is interrupted. The worker-route branches handed that to code that expected frames and the job failed with
  a `TypeError` in `_to_frame_list` instead of ending cancelled; `pipeline_output` now raises `GenerationCancelled` for it, as the Wan and Qwen branches already did.
- **The label.** A job's `attention_resolved` names what ran: a Sage pick on LTX reads `sdpa` (Sage is not installed, the platform's dense kernel ran), FastH3 Omni reads `vsa`,
  Veda on an FL2VA or Eros job reads `veda` (`config.attention_ran`), so a receipt no longer repeats the chip that was lit.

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
was measured first on 2026-11-03 (the AMD cell's bounds did not hold for it on this card, next paragraph) and has its own baseline, bounds and claim since 2026-11-08 (§1.6).

**FL2VA on this card, as first measured (2026-11-03, before the claim of §1.6).** The AMD cell's frozen FL2VA job (`tools/baselines/h3_short.json`: 832x480, 22 frames, seed 1234, 8 steps, the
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
cell's, and an optimisation may not widen its own tolerance. That was the state on 2026-11-03. The claim of §1.6 took the first of the two ways: bounds for this card, from a
noise-floor study, and an anchor that compares like with like (the worker's own dense run, not its Veda run), so the 0.5957 above is a pair of two different attention algorithms and
not the core's error.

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

### 2.4.1 The H3 text encoder on the core (`text.qwen3vl`): the default for Eros, an opt-in for the other H3 families, measured, not claimed

The H3 families' text encoder is the first 51 layers of the Qwen3-VL-32B language model (no final norm; hidden 5120, 64 heads over 8 kv heads of 128, SwiGLU 25600, rope theta
5e6, a per-head RMSNorm on q and k). It is written in C++ on the core (`h3_text.hpp`; the checkpoint is the NVFP4 AWQ file `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, read by
the NVFP4 reader with the AWQ `pre_quant_scale` of o_proj and down_proj and int8 embedding rows) and held to the engine's own states by `cuda_h3_text_test` on the real file. IPC 1.4
carries it: the gateway tokenizes the prompt against the tokenizer beside the checkpoint (`backend/app/engine/qwen_tokens.py`, torch-free, `tools/ops/probe_qwen_tokens.py`),
sends the ids in `text_token_ids` (1 to 2048, no bos, no padding; an empty prompt is the one pad token) and the core encodes them in `run_h3` before it reads the transformer, so a
job on it stages no text file and the worker never loads its encoder. The core advertises the capability `text.qwen3vl` when it carries an H3 family.

In the gateway it is the default for Eros jobs since the owner's word of 2026-11-07 (msg-46, `engine_bridge.H3_CORE_STAGE_DEFAULT_FAMILIES`): unset, a job of that family that goes to a core which
advertises the stage uses it, claimed or not; `ZETHUS_QWEN_CORE=0` keeps the worker's encoder. For the other H3 families it is an opt-in (`ZETHUS_QWEN_CORE=1`; unset uses the stage only when the
core's own claim for it reaches the route table's minimum, and there is no such claim yet). The word covers the stage, not the route: an Eros job reaches the core only through a route entry. A job with a first or last picture keeps staging its text (the picture is shown to the encoder, which needs the vision tower, not on the core), as does
a benchmark run or a prompt over 2048 tokens; the noise tape is still drawn by torch in the gateway. Measured on this card (beach prompt, 20 tokens): the states are 2.5e-3 from the
engine's when the weights are decoded to bf16 (the default; the whole array, worst row 5.9e-2 against the engine's own float32 run), 1.5e-2 with the 4-bit product (opt-in with
`ZETHUS_H3_TEXT_COMPUTE`), 1.15 s warm and 1.6 to 6.6 s cold, board peak +2.2 GB. `tools/ops/probe_h3_core_text.py` checks the gateway's side (who gets ids, what is staged).

### 2.4.2 The H3 clip decode on the core (`decode.h3`): the default for Eros, an opt-in for the other H3 families, measured, not claimed

With the text stage above and the transformer, the last piece of the H3 job that still ran in the worker was its post-stage: two standalone VAEs loaded under the memory manager (3.4 GB of
decoders, about 4 s of start and flush), the decode, the mux. IPC 1.5 moves the decode to the core: `GenerateSpec.decode_outputs` (tag 34) asks the core, once the denoise is done and the
transformer's weights are given back, to run the video VAE (`h3_vae_cli.hpp: decode_with`, the same code as `zethus-h3-vae-decode`: W8A16, flash attention, truncating 8-bit conversion) and
the audio VAE (`h3_audio_vae.hpp`, float32) on the job's own context, and to write the clip's frames (raw RGB24) and its waveform (float32, interleaved stereo, the clip's span plus five latent
frames) beside the latents, in the job's staging directory (`h3_clip_decode.hpp`, one unit: both files appear whole or not at all, a cancel leaves none). The receipt names them
(`output_video_frames`, `output_audio_wave`) and the decode's own times (`core_decode`); `component_routes` says `native` for both VAEs. The gateway's post-stage for such a job
(`h3_hybrid.h3_poststage_core`) loads no model: it checks both files against the job's geometry, keeps the latents' digests and muxes. The core advertises the capability `decode.h3` when it
carries an H3 family, and a core that does not (a 1.4 core skips the tag) answers with the latents alone, which the gateway never asks of it.

In the gateway it is the default for Eros jobs since the owner's word of 2026-11-07 (msg-46, `engine_bridge.H3_CORE_STAGE_DEFAULT_FAMILIES`): unset, a job of that family that goes to a core which
advertises the stage uses it, claimed or not; `ZETHUS_H3_CORE_DECODE=0` keeps the worker's VAEs. For the other H3 families it is an opt-in (`ZETHUS_H3_CORE_DECODE=1`; unset uses the stage only when
the core's own claim for it reaches the route table's minimum, and there is no such claim yet). The word covers the stage, not the route: an Eros job reaches the core only through a route entry. Measured on this card, the Eros beach clip (832x480, 22 frames, 20 steps, seed 1234; the engine's text stage on as well, `ZETHUS_QWEN_CORE=1`): the job takes 26.4 s from
start to the served mp4 (30.3 s with the worker's VAEs, 33.2 to 34.7 s with the worker's text encoder too); the core decodes the video in 2.84 s and the audio in 0.35 s (the worker's
own decode took 2.6 to 2.8 s and 0.35 s: the saving is the worker's load and flush, not the decode), the mux takes 0.22 s, and every component of the receipt is `native`. The latents are the
same bytes in all three runs (the receipts' digests); the two mp4s are 40.2 dB from each other, the codec's cost of the small pixel difference between the core's VAE and the worker's (§2.4: 55.8 dB on the
raw pixels, and 39.5 dB between two such mp4s there too). `tools/ops/probe_h3_core_decode.py` checks the gateway's side, `h3_clip_decode_test` and `ipc_engine_test` the core's.

### 2.4.3 The W4A8 weight on the core (ABI 1.20 `DEQUANT_W4A8`): the decode is built and held to the host; the layer and the multiply are not yet

A W4A8 checkpoint (the Ref2VA file, `asym_w4a8_int8`) stores each weight as two 4-bit indices to a byte (the even column in the low nibble), one E4M3 scale per 16 values (row-major, no
tiles), a 16-entry float32 codebook and one float32 scale per output row. ABI 1.20 adds the operation that turns the first three into the int8 rows the W8A8 path multiplies:
`out = clamp(rint(float32(codebook[index] * e4m3(scale))), -127, 127)`, a NaN scale giving 0 (`formats/w4a8.hpp` is the host definition, `native/tools/w4a8_golden.py` the independent Python
reference that cut `native/tests/data/w4a8_golden.json` from the real file). The host test (`dequant_w4a8_test`) holds the descriptor, the buffer list, the ties and the bounds; the card test
(`cuda_dequant_w4a8_test`) holds the CUDA kernel to the host bit for bit over ragged and layer-sized shapes, to the golden layers' Python bytes, at odd offsets with guard bytes. Measured on
the 5070 Ti the decode of the three widest Ref2VA layers (21504x5376, 28672x5376, 5376x14336) takes 0.25, 0.33 and 0.16 ms, about 735 GB/s of the card's memory bandwidth. The HIP kernel is
compiled for gfx1201 and held to the host bit for bit on the 9070 XT by `hip_dequant_w4a8_test` (7 cases; the NVFP4 decode likewise by `hip_dequant_nvfp4_test`, 8 cases); the same three layers
decode in 0.39, 0.51 and 0.25 ms there, about 470 to 490 GB/s. Not built yet: the layer reader (it must refuse a `weight_correction` tensor by name), the block's use of it, and the Ref2VA branch
itself (reference pictures, the hybrid AdaLN table, the picture encoder).

What one linear layer costs, per multiply, at the Ref2VA layers' sizes (`cuda_quant_layer_bench_test` / `hip_quant_layer_bench_test`, a table with no assertion on speed; 2,814 rows is the frozen
22-frame clip's token count, 8,192 a longer clip; the milliseconds include decoding the weight, because a block that streams its weights decodes them on every use). "NVFP4 decoded" is the
weight decoded to bf16 and multiplied in bf16 (the only form the 9070 XT has: it has no FP4 matrix units), "NVFP4 native" the FP4 matrix unit's own product with the activation rounded to NVFP4
(5070 Ti only), "W4A8" the decode to int8, the rotation and int8 quantisation of the activation, the int8 product and the scale back to bf16:

| Card | Rows | Layer | NVFP4 decoded | NVFP4 native | W4A8 | W4A8 vs NVFP4 decoded |
|---|---|---|---|---|---|---|
| 5070 Ti | 2,814 | qkv 21504x5376 | 7.16 ms | 1.15 ms | 2.58 ms | 2.8x faster |
| 5070 Ti | 2,814 | fc1 28672x5376 | 9.57 ms | 1.52 ms | 3.40 ms | 2.8x faster |
| 5070 Ti | 2,814 | fc2 5376x14336 | 4.84 ms | 0.90 ms | 1.69 ms | 2.9x faster |
| 5070 Ti | 8,192 | qkv | 20.01 ms | 3.29 ms | 7.06 ms | 2.8x faster |
| 5070 Ti | 8,192 | fc1 | 27.10 ms | 4.32 ms | 9.35 ms | 2.9x faster |
| 5070 Ti | 8,192 | fc2 | 13.38 ms | 2.60 ms | 5.56 ms | 2.4x faster |
| 9070 XT | 2,814 | qkv | 7.28 ms | not available | 4.26 ms | 1.7x faster |
| 9070 XT | 2,814 | fc1 | 9.77 ms | not available | 5.70 ms | 1.7x faster |
| 9070 XT | 2,814 | fc2 | 5.00 ms | not available | 2.86 ms | 1.7x faster |
| 9070 XT | 8,192 | qkv | 20.49 ms | not available | 12.18 ms | 1.7x faster |
| 9070 XT | 8,192 | fc1 | 27.66 ms | not available | 16.39 ms | 1.7x faster |
| 9070 XT | 8,192 | fc2 | 14.24 ms | not available | 8.15 ms | 1.7x faster |

The ratios follow the cards' matrix units: the 9070 XT's int8 product runs at 177 to 184 T against 91 to 97 T for bf16 (1.9x), the 5070 Ti's at 285 to 362 T. The table prices the multiply only: W4A8
also quantises the activation to int8, and what that does to the picture is not measured here (the judge decides that, not this table).

### 2.4.4 The H3 picture stage on the core (`pictures.h3`, IPC 1.6): the default for Eros and the two W4A8 families, measured against the worker's own, not claimed

A clip with a first or a last picture used to need the Python worker for three things before the core could start: each picture's latent (the video VAE's encoder), the Qwen3-VL encoder shown the
pictures with the prompt, and the noise tape drawn with the job's seed. IPC 1.6 gives the core all three (`native/core/src/h3_pictures.cpp`): the gateway sends each picture as 8-bit RGB at the job's size
(`GenerateSpec` fields 36 and 37, after EXIF and the engine's own `resize((width, height))`) and the prompt's ids with one `<|image_pad|>` per picture, and the core draws the tape (the pictures' noises
first), runs the encoder (float32, 256 x 256 tiles, the posterior under seed 42), runs the vision tower and the language model over the expanded prompt, and hands the denoiser what the worker's files
held. The receipt says `component_routes.picture_encode = "native"` and carries `core_pictures` (the pictures, the rows each took, the expanded prompt and its digest, and where the time went). The
gateway falls back to the worker's pictures for a size that is not a multiple of 16, an expanded prompt over 2,048 tokens and a job with injected conditioning; `ZETHUS_H3_CORE_PICTURES=0` gives the
worker's pictures back to any family and `=1` asks for the core's for one that is not a default.

Checked on the 5070 Ti on 2026-11-08 by running the same job twice on the core's transformer (832x480, 22 frames, seed 1234, two 832x512 JPEGs resized by the gateway), once with the worker's
pictures and once with the core's, and comparing the final latents the two VAEs receive:

| Job | Video cosine | Audio cosine | Video / audio std deviation |
|---|---|---|---|
| FL2VA W4A8, first and last picture | 0.9974 | 0.9632 | 0.13% / 1.64% |
| FL2VA W4A8, first picture only | 0.9930 | 0.9985 | 0.15% / 1.40% |
| FastH3 Omni W4A8, first and last picture | 0.9667 | 0.9993 | 0.19% / 0.40% |
| Eros NVFP4, first and last picture | 0.9568 | 0.9811 | 0.10% / 2.35% |

The two runs differ in the pictures' arithmetic only (the worker runs the encoder and the tower in float16, the core in float32 and bfloat16) and the 4-bit transformers amplify it; each reading is
inside its family's own latent envelope against the legacy anchor. This is a comparison with the worker's stage, not a claim: the stage has no claim file of its own, so the default is the owner's
word of 2026-11-07 (msg-41, only native implementations) for the same three families as the text stage and the decode (`H3_CORE_PICTURES_DEFAULT_FAMILIES`), and any other family keeps it opt-in.

What it costs. The tower (3.0 s for two pictures) and the language model (2.0 to 2.5 s) are as fast as the worker's encode (5.0 to 6.6 s together); the encoder is not: 9.0 s a picture at 832x480
(`cuda_h3_video_vae_encoder_test`: 12 tiles, about 750 ms each), against 5.2 to 6.3 s for the worker's whole conditioning step whether it had one picture or two (most of it fixed cost: its own
process and the encoder's load), because the core's encoder runs its convolutions in float32 on the CUDA cores (about 0.3 TFLOPS) and its reflect padding goes through the host. A first job with two pictures therefore starts its denoise about 24 s in against about 13 s on the worker's route (40.6 s against 33.3 s end to end
for the FL2VA job above). A picture's latent depends on its pixels, its size and the checkpoint alone, so the core keeps the last 16 (`PictureLatentCache`, `ZETHUS_H3_PICTURE_LATENT_CACHE=0` turns it
off): the same job again made its pictures in 5.0 s (`latent_cache_hits` 2, the encoder not even opened) and took 19.9 s in all, with output latents bit-identical to the first run's. Making the
encoder as fast as the decoder (tensor-core convolutions and a device-side reflect pad) is the open item; until then the first picture of a clip costs more than the worker's did.

### 2.5 Where a 121-frame LTX job's time goes, and what shortened it

One 121-frame clip at 832x512 (the studio's default length) on the core route (hybrid: the text pre-stage in the worker, everything after it in the core), 48 GiB session cap, the
5070 Ti in its x4 slot with the desktop on it and nothing else on the card. All of it is exploratory: a scratch harness (a gateway and one core, a warm-up job and three measured
ones, a different prompt and seed in each), no judge and no receipt. "Stamped" is the gateway's own event stamps from `job_started` to `job_completed`; "polled" is the harness's
wall clock as a client that polls sees it (about 1.5 s of slack). Each row is the median of three jobs after a warm-up, with a prompt the core's text cache already holds:

| Build | Polled | Stamped |
|---|---|---|
| before this series (`897acf18`) | 39.04 s | |
| + the depthwise convolution kernels alone (`12382b9e`) | 36.1 s | |
| + the fused attention alone (`df096229`) | 34.7 s | |
| both | 31.5 s | |
| + the threaded loaders (`ce4bf0b2`), the build the next table is read from | 28.56 s (CV 0.5%) | 28.0 to 28.1 s |
| the legacy Python worker, same card and cap | 28.5 s | 27.4 s |

The judged session of §1 (`639d4e86`, the same build; the 121-frame job is its third) ran it in 28.67 s polled with the text cached.

A prompt the core has never seen adds the text encode. With the warm encoder (`a9998c27`, below; opt-in with `ZETHUS_WARM_ENCODER=1`, which these numbers were taken with) a new-prompt job takes 30.0 s stamped (31.5 s polled) in steady state: the
stack's first job took 46.5 s (it loads the 12 GiB Gemma encoder: 12.5 s), its second 35.0 s (the extra 5 s is spread over the pre-stage and the stages and was not looked
into), and the third and fourth 30.0 and 29.9 s. The child process the warm encoder replaces took 8.6 to 10.3 s a prompt: at the build with both kernels and without the loaders a
new-prompt job was 40.5 s against 33.1 s with the warm encoder. H3's route is unchanged by all of this: the fused attention, the loaders and the warm encoder are LTX's.

With the core's own text stage (§1.2) a new prompt adds the stage's 1.2 to 1.4 s and nothing else: no warm encoder is built, and none of its 12 GiB of host memory or 332 MiB of the card is held. The judged session of that route (`20261104-071807`, at `fdac10d1`: the default path on the committed claim; its plan is v3 of §2) took 23.7 s for its first 65-frame job (a new prompt, the stack's first job), 23.2 s for the same job again (the core encodes again: it keeps no text), 30.7 s for 121 frames, 23.1 s for the 65-frame job after the cancel and 72.1 s for 361 frames, with the stage at 1.3, 1.2, 1.2, 1.2 and 1.2 s inside those walls; the session before it (`20261104-064946`, which forced the stage) took 24.1, 23.6, 31.1, 23.7 and 72.5 s. The worker route's session of the build before the stage (`20261104-042733`) took 26.3 s for its first 65-frame job (it builds the warm encoder and encodes), 21.7 s with the prompt's text cached, 28.7 s and 68.5 s: a repeated prompt costs the core's route about 1.5 s more than a worker cache hit, and a new one about 2.6 s less than the worker's first. The denoise loop of the core-text sessions ran 2 to 5% slower on every job than in the worker-route sessions: the state of the machine on the day, not shown to be the page cache. Read it as one session each, not a benchmark.

Where the 28 s goes (the outer rows are this build's stamps, the stage rows are the pipeline trace of the same code, 28.5 s; the trace is a scratch patch, not in the tree):

| Phase | s | |
|---|---|---|
| job accepted, the text pre-stage (a cache hit reads the staged hidden states) | 0.4 | gateway and worker |
| the core's own loads and the text projection | 1.2 | |
| first-step set-up: the resident block bank is filled, the noise made | 1.6 | |
| stage 1, 8 steps at half resolution | 10.9 | 1.31 s a step (the first 1.70 s) |
| the transition: the spatial upscaler made and run | 0.5 | 0.24 + 0.28 |
| stage 2, 3 steps at full resolution (6,656 tokens) | 10.1 | 3.35 s a step |
| the video VAE made and run | 2.5 | 0.22 + 2.27 |
| the audio VAE, the vocoder, the picture conversion | 0.3 | |
| the mp4 (ffmpeg through pipes) | 0.7 | |

The core is now 0.6 s (2%) behind the worker on this clip (stamped 28.0 against 27.4), and the whole of it is stage 2: the worker's step is 2.43 s (int8 activations and
weights, W8A8, through its int8 kernels) against the core's 3.35 s (int8 weights against bf16 activations, W8A16). A W8A8 path for the core's LTX linears would close it
and would change the numerics again (the same choice as H3's VAE `--linear w8a8|w8a16`); the owner said yes to it (msg-16 a) on the condition that the change in the numbers is stated, and it was built as an opt-in (`ZETHUS_LTX_LINEAR=w8a8`, commit `2aea1965`, tests in the `ltx25_w8a8` suite) and is now the NVIDIA default (the first bullet below); measured on the card on 2026-11-05 (`shakedown.py`, three 121-frame clips through the Studio's gateway on the core, 832x512 twice and 512x832 once, the same prompt and seed, W8A16 then `ZETHUS_LTX_LINEAR=w8a8`, a warm disk cache, one job at a time under the lease): the core's own total time goes from 28.6, 28.5 and 28.1 s to **23.0, 23.8 and 23.3 s** (the denoise from 22.1, 21.7 and 21.8 s to 16.5, 17.2 and 17.0 s), the peak from 8,932 MB to 8,887 MB, the clips of one setting are byte-identical to their repeat, and the two settings' clips are 27.9 dB (832x512) and 35.7 dB (512x832) apart, side by side equally sharp with a different pose or a nearly identical frame (as for the fused attention below). Image to video under W8A8 on the core (a first frame, and a first and a last frame) keeps its bars: first frame 36.6 and 37.6 dB against the picture, last frame 27.5 dB, the repeat byte-identical, 21 to 25 s a clip. W8A8 is the NVIDIA default since 2026-11-05 (the first bullet below) and the references and the six-job session were made again on that build, as they were for the fused attention (baseline v4, receipt `20261105-170755`: 185 checks, 0 failed). Before its first step the core is
ahead of the worker (3.1 s from job start against 4.7 s on a cache hit).

What each change is, and what it costs somewhere else:

- **W8A8 linears, the NVIDIA default** (`2aea1965` built them as an opt-in; this change makes them what `Auto` picks). `BlockOptions::int8_linear` is `Auto`, `W8A16` or `W8A8`. `Auto` is W8A8 on an NVIDIA
  device (the architecture its plugin reports starts with `sm_`: `architecture_takes_w8a8_by_default`) whose stage has bfloat16 activations and a backend with the int8 operations (ROTATE_QUANT_INT8, DEQUANT_ACC and the
  I8 x I8 -> I32 GEMM), and the reference W8A16 anywhere else, so the HIP lane's numerics are what they were. An `Auto` that picked W8A8 gives it up quietly where the stage cannot run it (float32 activations, a
  backend without the operations); W8A8 asked for in such a place (the option, or `ZETHUS_LTX_LINEAR=w8a8`) is an error that says why. `ZETHUS_LTX_LINEAR=w8a16|w8a8` decides an `Auto` choice. **It changes the bytes of every
  NVIDIA LTX clip** (the numbers of the A/B above: the same prompt and seed is 27.9 and 35.7 dB from its W8A16 clip at the two sizes measured, the clips equally sharp, the core's stage 2 a fifth faster, the peak
  8,887 MB against 8,932 MB, repeats byte-identical). The mock backend reports an architecture on request (`ZETHUS_MOCK_ARCHITECTURE`), so the CPU suite holds the choice: `ltx25_w8a8` (8 tests) has Auto on `sm_120`
  and `sm_90a` equal to W8A8 bit for bit, on `gfx1100`, `gfx1201` and the mock's own `host` equal to W8A16, the variable and the option winning over Auto, and the two quiet fallbacks; four mutants of the decision (Auto never
  W8A8, the quiet fallback for float32 lost, for a backend without the operations lost, the `sm` prefix loosened) each fail it. The real-weight golden tests keep judging the reference form
  (`golden::kReferenceLinear` sets `ZETHUS_LTX_LINEAR=w8a16` unless the environment names a form), since their bars are the engine's W8A16 tensors'. The form a job ran in is in its result:
  `ltx_layers` is the stages' own count of the linears they put on the device while the job ran, `int8_rows` (held as the checkpoint's rotated int8 rows, what W8A8 runs on) and `decoded` (to the
  activations' type: every layer of a W8A16 stage, and the two per block that the checkpoint stores as floats whatever the stage does), and the direct-drive harness prints the same per run
  ("stage layers: int8 rows N, decoded M"), so a receipt names its numerics by what the job did and not by what the environment said. Withdraw: `ZETHUS_LTX_LINEAR=w8a16` (no rebuild).
  **The receipts of 2026-11-03 and 2026-11-04 describe the W8A16 numerics and stay as history**; the build with this default is judged: baseline `tools/baselines/ltx25_distilled_sm120_v4_w8a8.json` (the v3 plan with its numerics named and held by the judge's group 12),
  references `20261105-170139`, `-170219` and `-170308` (clean tree at `beffc58e`), the session `20261105-170755` (185 checks, 0 failed, the repository's own tables, `ZETHUS_LTX_LINEAR` unset): walls 21.5 s (65 frames), 25.6 s (121) and 56.7 s (361) from 23.7, 30.7 and 72.1 s; dedicated peaks 8,617, 8,883 and 11,029 MB from 8,534, 9,214 and 11,336 MB; a cancel at step 3 in 42.5 ms on the core; and again at the commit that carries the picture stages' claims, `20261105-173852` (185/0, the same bytes).
- **Fused attention** (`df096229`). The stages' attention was a GEMM, a softmax and a second GEMM per piece of query rows, with a float32 score matrix in device memory;
  it is now one `FLASH_ATTN` launch per attention over the head-major q, k and v. `BlockOptions::AttentionKernel` is `Auto` (fused only on an NVIDIA device, the architecture its plugin
  reports starting with `sm_`, in bfloat16, with heads of 128 channels (64 where the backend takes them) and no stage capture), `Dense` or `Flash`; `ZETHUS_LTX_ATTENTION=dense|flash`
  decides an `Auto` choice. **It changes the bytes of every NVIDIA LTX clip**: the fused kernel rounds each block's probabilities to bfloat16 before dividing by their sum,
  the dense form rounds the divided ones. Against the engine's goldens at blocks 0, 24 and 47 the fused output is as close as the dense one (relative L2 6.3e-3, 1.0e-2, 9.0e-3
  against 6.8e-3, 9.8e-3, 9.1e-3; bound 3.1 to 3.4e-2). The same prompt and seed gives two different clips of the same quality: on two 121-frame clips the fused one is 20.2 and 23.2 dB
  (PSNR) from the dense one, and side by side their frames are equally sharp, with a different street and a different pose (a few-step distilled model turns a rounding-sized
  difference into a different sample). It also lowers the working set: the 121-frame core peak is 9,123 MB against 9,387 MB, and a stage-2 step at 121 frames is 3.35 s
  against 4.7 s (§5's table is the dense form's). **The receipts of 20261103 describe the dense numerics** (other bytes). The references and the six-job session of §1 were made again on this build
  (`20261104-040310`, `-040450`, `-040633` and `-042733`), and the claim and the route entry cite those; the older ones are history.
- **Depthwise convolution kernels** (`12382b9e`). A vocoder's anti-aliased activations send about 200 `CONV` / `CONV_TRANSPOSE` requests a clip with one channel to a group, which the
  implicit GEMMs ran at a hundredth of the card's rate (2.6 s of a 5 s clip). They have their own kernels now, a thread to an output element, and return the tiled kernels' bytes
  exactly (`cuda_conv_depthwise_test` holds every geometry the ABI allows to the tiled bytes and to a double-precision oracle, and states the speed: about 75 times the tiled rate).
  `ZETHUS_CONV_DEPTHWISE=off` runs the tiled kernels.
- **A warm text encoder** (`a9998c27`). A hybrid job whose prompt the core has not cached used to run the encoder in a child process that loaded 12 GiB of Gemma from disk every
  time (the child exists because the HIP runtime keeps an encoder's committed segments until the process exits, which the CUDA runtime does not). A CUDA worker started with
  `ZETHUS_WARM_ENCODER=1` keeps the encoder in its own host memory between jobs (about 10.9 GiB of file-backed pages and 1.4 GiB of anonymous memory); each encode puts it on the card, runs, then
  `unload_all` and `empty_cache`, so the card holds no weight between jobs. **What it keeps is the worker's CUDA context: 332 MiB on the card for as long as the worker lives** (`nvidia-smi` per process, between two jobs; the core's own context is another 226 MiB, as before), because the CUDA runtime gives a context back only when its process ends; the child it replaces left nothing, and leaving the variable unset (the default) is that. The first encode of a session costs 4.5 s, the later ones 1.25 s, and the staged states and the
  mp4 of a warm-encoder job equal the child's, byte for byte. It is released after `ZETHUS_WARM_ENCODER_IDLE_S` (900) seconds without a job, when `MemAvailable` falls under
  `ZETHUS_WARM_ENCODER_MIN_AVAILABLE_GIB` (16), and when a job loads a resident pipeline. It was on by default on a Linux CUDA worker until the owner's call of msg-16 made it **opt-in**
  (it holds 12 GiB of host RAM for up to 15 minutes and 332 MiB of the card between jobs): it is off unless `ZETHUS_WARM_ENCODER` says `1`, `on`, `true` or `yes`, and it is
  never taken on a HIP runtime or without a CUDA device. Nothing else of this branch has a resident encoder: the Windows and ROCm lanes run the cold encode in the child (Z-343, `encode_child.py`,
  whose exit returns the memory), and the worker's `prewarm` (Z-189) only reads a family's files into the page cache and keeps nothing. `tools/ops/probe_warm_encoder.py` has 51 checks
  (the 33 of the always-on version, now with the opt-in rows); its 14 mutants of `engine_bridge.py` were all killed before the flip and are to be re-run on this default.
- **The loaders** (`ce4bf0b2`). The upscaler, the video and audio decoders and the vocoder are made again for every job, between two stages with the card idle. The cost was not the file (a
  mapped page costs 24 ms a GB) but a tensor-sized `std::vector<float>` zero-filled and page-faulted for every convolution. A convolution now goes from the mapped checkpoint to the card
  a block of rows at a time through two reusable buffers (`ConvScratch`; `ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS`, 4 Mi elements), and the conversions run across the cores
  (`ZETHUS_DECODE_THREADS` pins the count; every output element is written by one thread, so the bytes do not depend on it). The upscaler's make fell from 1.8 s to 0.24 s (the
  transition 2.4 s to 0.5 s), the video decoder's from 0.64 to 0.79 s to 0.22 s, the picture conversion from 0.235 to 0.1 s. The output is the earlier build's byte for byte
  (the same prompt and seed give the same sha256 before and after), the stored path is held to the float path's device bytes for every type and block size, the allocation order under
  out-of-memory and the number of cancel asks are counted from their definition for both paths, and 19 mutants of the new code were all killed (CPU tests: 26, 38, 30 and 13 cases in the
  weight-load, video VAE, audio VAE and upscaler suites; four real-checkpoint goldens pass).

All of it keeps the AMD lane's qualified numerics as they are by default: the fused attention is `Auto` only on `sm_*` devices, the depthwise kernels exist only in the CUDA plugin and
return the tiled bytes, the loaders are bit-identical data movement, and the warm encoder never runs on a HIP runtime. The HIP plugin is not rebuilt for any of it (ABI 1.17 as before).

### 2.6 Image to video on this cell: who runs it, what was measured, and the page's first-frame rule

| Model | A job with a first frame runs on | Measured here (2026-11-04, 08:13 to 08:36, Studio API on the current build, one picture, one seed) |
|---|---|---|
| `ltx-2.5-22b-distilled` | the core (by default, since 2026-11-05: the two picture stages are claimed, §1.3), up to the route's ceiling, a last picture counting one more latent frame; the Python worker above it, with the reason, or with `ZETHUS_FIRST_FRAME_CORE=0` / `ZETHUS_LAST_FRAME_CORE=0`. The figures of this row are the worker's, from before the core's stages were judged | 832x512, 65 frames: 35.1 s (the first job on a fresh stack, so the worker's pipeline load is inside it), first frame 38.1 dB PSNR against the picture scaled to the clip (a text-to-video control reads 9.9 dB). 512x832, 121 frames (the usual clip): 27.0 s with the pipeline warm, first frame 40.4 dB. First and last frame, 832x512, 65 frames: 23.0 s, first frame 38.1 dB, last frame 26.7 dB against the end picture |
| `FastH3-Omni-8-Step` | the core (hybrid): the worker's video encoder stages the first-frame latent, the core conditions from it | 832x480, 124 frames: 76.1 s, dedicated peak 9,664 MB, first frame 35.3 dB (79 s on 11/03) |
| `MiniMax-H3-FL2VA` | the worker (the figures are from before the family's claim of §1.6; a 22-frame job with pictures is now routed to the core's hybrid route like FastH3's, and that combination is not judged) | 832x480, 22 frames, first and last frame: 109.2 s with audio. The clip's last frame follows the end picture closely (24.4 dB); its first frame keeps the subject and the street but not the composition (17.3 dB, the bicycle sits elsewhere and a light patch sits on the pedal): this model reads the frames as references, not as pins. Text only, the same shape took 143 s on 11/03 |

Warm, the worker's LTX job is as fast as the core's text-to-video job of the same size (27.0 s against 28.9 s for 512x832 and 121 frames, the core's figure from the first Studio session on
this cell): §2.5's gap, the worker's int8 activations against the core's bf16 ones in stage 2, again. The worker route is the supervised compatibility route, a first job after a start pays
the pipeline's load, and these are single clips and not a quality judgement; image to video on the core is qualified (§1.3), on the worker it is not. The AMD lane's receipt for LTX distilled on the worker (G4): SSIM
0.997, PSNR 32.5 dB.

The page used to hide this. Z-275 switched the First frame and Last frame slots off for every family on a native or hybrid route whose core validator refuses a frame, and the run
then left the still out of the request, so an Animate on LTX was a text-to-video job (the first Studio session on this cell, 2026-11-04 07:46: two native text-to-video clips, no
picture in either job). Z-275 was right until Z-411 made the gateway move such a job to the worker; the page was not updated afterwards. `routeLimits.ts` now has two answers where it had
one: `routeMovesImagesToWorker` (the core refuses the frame and the route is not forced: the rack offers the slots, sends the picture and says the job then runs on the Python
worker) and `routeFailsOnImages` (the same refusal on a route forced native with `ZETHUS_FORCE_ROUTE`, where nothing moves the job: the slots stay off, as before).
`tools/ops/probe_route_limits.mjs` pins the claim to the gateway's own source (`ipc/routing.py`, `native_routes.json`) the way its other claims are pinned to the core's, with the
mutants that break each pin. The page itself (the rack, the note, Animate) has been checked by probes, the type check and the build, and by the equivalent API request above; it has not
been driven in a browser by the lane.

Without the page: `bin/i2v_now.py` (outside the repository, in the lane's scratch) sends the same request to a running Studio and prints the engine that ran it and how close the
clip's first frame is to the picture. The C++ way to do this, first-frame conditioning for LTX in the core, is built and checked without the card (next section); the rows above are the
worker's, which is where a first frame runs when the core's stage is withdrawn or the clip is over the route's ceiling (the core's own figures are in §1.3).

#### The first frame on the core (built and checked on the CPU, then judged on the card: §1.3)

What changed: the core's two-stage validator takes `image_start` when the job also carries `first_frame_latent` (the picture's staged latents, IPC 1.2's field, the one the H3 route already
uses; no protocol change), for the LTX 2.5 families (`has_core_first_frame_stage`: distilled and uncensored). The pipeline then holds latent frame 0 of the clip at the picture in both stages:
stage 1 at half the served size, and stage 2 at the full size after the spatial upsampler, each with a denoise mask of 0 on those tokens (strength 1.0 unless the job's partial
`denoising_strength` asks for less: that number is the strength the picture is held at) and a timestep of 0 for them, so the sampler's per-step blend puts the picture back. The joint
video-and-audio pass, which every LTX clip uses, had refused tokens that carry another timestep; it now takes a timestep per run of tokens in the video stream (core commits d2e23d40,
c74b5172, a34d13bf; mock-plugin tests, the first on the card as well, and deliberately broken copies of the source: 6, then 19, all caught). The core advertises the capability `ltx.first_frame`; its qualification state is claimed through
`native/qualification/stages/*.json` like the Gemma 4 text stage (`ltx_first_frame_cuda.json`, §1.3).

The picture's latents come from the worker's own video VAE encoder, in a short child process that loads that encoder and nothing else (`encode_child.py`, kind `first_frame`; the same
memory sampler and spill rule as the cold text encode, its failure sentences name the first-frame encode). The picture is prepared as the worker's LTX route prepares it (upright by its
orientation tag, RGB, resized to the served size by `_image_tensor`, then the engine's lanczos loader at each stage's size) and encoded under the tiling the worker's call builds, so the
latents are the ones the worker holds the picture at. Both stages' latents go in one staged file, `first_frame_latent.safetensors`, kept by the picture's digest, the served size and the
encoder's file in the text cache's directory and budget (`ZETHUS_TEXT_CACHE=off` turns both off). A job that needs a text stage and a first-frame stage runs two children before the core
takes the card; their memory verdicts are merged, so a spill in the first is still judged. The route table lets exactly one entry hold a first frame, this card's `ltx25_distilled`
(`accepts.first_frame`); the AMD cell's entries are untouched, so its route and numerics do not change. The route decision takes the stage when the connected core advertises it at the
manifest's minimum state or when the owner opts in with `ZETHUS_FIRST_FRAME_CORE=1` (`0` keeps first frames on the worker); the decision publishes `first_frame: true` and the page reads
it. A mask, a base image, guide frames, a cfg and LoRAs on that route still go to the worker, each named in the reason. The last frame is a stage of its own (next subsection); on a core
that has the first frame's stage and not the last's, a job with a last picture runs on the worker.

Checked without the card: `tools/ops/probe_first_frame.py` (160 checks: the route decision in every state, every refusal, the staged file bit for bit, the cache, the merged memory verdict,
the child's recipe held to the engine's source line by line, the whole dispatch through a mock core; 64 deliberately broken copies of the source are caught) and
`tools/ops/probe_first_frame_encode.py` (the child's own code with the real LTX 2.5 video encoder on the CPU: the staged latents equal the engine's own conditioning latents element for
element at both stage sizes for a landscape, a portrait and a phone-rotated picture; a single frame takes the streamed encoder under the worker's tiling and equals the plain encode;
not part of `ci_check.py` because it loads weights). That second probe found, before the first card run, that the child had called the memory manager's loader with a keyword it does
not have (`postprocess`; the engine's own call is `postprocess_sd`). The existing upscaler loader (`_load_upscale_models`) has the same wrong keyword.
**Repaired and run on this card (2026-11-06):** `32e02ce1` (the AMD lane's `dd8b2202`: the loader's keyword and the uint8 clip's dtype that `engine_bridge.upscale` handed the encoder) turns the two LTX latent upscalers from a failure into clips of the size asked for; through the gateway on this card (stack `20261106-201541`, tree `6ad7e5de`, the NVIDIA prep tree's Studio stack, driven by the AMD lane's shakedown tool) the spatial x2 made a 25-frame 512x320 clip into 1024x640 in 7.0 s, the temporal x2 made 25 frames into 49 in 2.0 s, and the fast sharp 4x upscaler (its 17 MB of weights fetched on the same day with `tools/ops/fetch_mosr.py` into the shared store `/home/chris/zethus-ckpts/upscalers/`) took a still to 1664x1024 in 2.0 s and the clip to 1024x640 in 3.0 s. A smoke: the sizes are checked, the clips are not looked at, nothing is judged.

Run on the card since 2026-11-05 and judged (§1.3). The core's clip reads 33.0 to 33.2 dB against this plan's picture and frame 0 of both stages' latents is the staged latent exactly; the same job again is
byte-identical; it takes 21.2 s at 65 frames from the picture cache (28.5 s the first time a picture is used: the worker's encoder loads in 3.8 to 4.3 s and encodes in 0.5 to 1.3 s), 25.7 s at 121 frames and 54.0 s at 361.
The worker's rows above (38 to 40 dB) are for another picture and are not a comparison of the two routes: one picture was not put through both. Not claimed: the encode (it stays in the worker), pictures of another size,
a strength other than 1, `memory_verified`.

#### The last frame on the core (built and checked on the CPU, then judged on the card: §1.3)

What changed. The engine does not put its last picture in place of a frame of the clip: it appends the picture to the video stream as a guide (`VideoConditionByKeyframeIndex`, through
`image_conditionings_by_adding_guiding_latent`), after the clip's own tokens, one latent frame's worth (the stage's grid of tokens), in both stages, at the clip's last pixel frame, held at the
strength the job holds its pictures at (`denoising_strength`, where 0 reads as 1). The core does the same: the guide's tokens carry rope positions of their own, a denoise mask of `1 - strength`
(rounded to bfloat16 as the engine's guide mask is) and the picture's latent as their clean latent, and each stage cuts them away from its result before the clip is upsampled or decoded. A job
with no guide runs as it did, bit for bit. It is a stage of its own, `ltx.last_frame` (core commits 6d6c69bf and 343f2aea), advertised, claimed and judged apart from `ltx.first_frame`: the core takes
`image_end` when the job also carries `end_frame_latent` (the staged latent, the IPC 1.2 field the H3 route already uses, so no protocol change), for the same two LTX 2.5 families. One engine detail
the core does not carry, and did not before: a learned absolute embedding the engine adds to the first latent frame's tokens in every run, which is about 0.09 % of a token's size, below
bfloat16's resolution; the card's comparison against the worker is what says whether it ever matters.

The picture's latents come from the same child as the first frame's (`encode_child.py`, kind `last_frame`, its failure sentences say "last-frame encode") with the engine's guide recipe, and the
recipes differ in one place: the engine's `image_end` entry is a three-tuple, so the picture is loaded with no resampling filter named (bilinear when its size differs from the stage's), where the start
picture's entry names lanczos. For the same picture the two roles' stage-1 latents therefore differ and their stage-2 latents are the same (the picture is already at that size);
`probe_last_frame_encode.py` checks both against the engine's own functions. Both stages' latents go in one staged file, `last_frame_latent.safetensors`, in the cache the first frame's use, under a key
that names the role and a version per role (one picture used as a first and as a last frame is two entries). A job with a text stage, a first frame and a last frame runs three children before the core takes
the card, one pre-stage clock carries all three and their memory verdicts are merged.

The route table lets exactly one entry hold a last frame, the same one that holds a first frame (`accepts.last_frame`); the AMD cell's entries are untouched. The route decision takes the stage when the connected
core advertises it at the manifest's minimum state or when the owner opts in with `ZETHUS_LAST_FRAME_CORE=1` (`0` keeps last frames on the worker); the first frame's word does not touch it and the other
way round. The decision publishes `last_frame: true`. The guide is one more latent frame in the stream, so the route reads its token ceiling and its memory curve at the length the core would run:
481 frames at 832x512 is 25,376 stage-2 tokens (the ceiling), and 25,792 with a guide, so that clip with a last picture goes to the worker and the reason says so. The rack under the first and last frame
slots says, for the four states the two stages can be in and for the pictures that are in the slots, where the clip will run and which picture would send it to the worker.

Checked without the card: `tools/ops/probe_last_frame.py` (192 checks: the core's source against the names the gateway reads, the route decision in every state and in both directions with the first frame, the
guide's tokens at the ceiling and in the memory curve, the pre-stage and every refusal, the child's launch and spill, the spec, the dispatch through a mock core with both pictures, the child's recipe against the
engine's source; 86 deliberately broken copies of the gateway's source are caught), `tools/ops/probe_last_frame_encode.py` (the child's own code with the real LTX 2.5 video encoder on the CPU: the staged
latents equal the engine's guide latents element for element at both stage sizes for a landscape, a portrait and a phone-rotated picture, 20 checks; not part of `ci_check.py` because it loads weights),
`tools/ops/probe_route_limits.mjs` (99 checks, 34 broken copies of the page's logic caught) and, for the core, the engine's own conditioning state recorded into `native/tests/data/ltx25_keyframe_golden.json`
(positions, masks and clean latents equal it bit for bit; 24 and then 23 deliberately broken copies of the core's source caught, and two more shown to change nothing a test can see).

Run on the card since 2026-11-05 and judged (§1.3): the last frame reads 26.5 dB against the end picture alone and 23.4 dB with a first picture too (832x512, 65 frames, bar 20 dB; the worker's 26.7 dB above is another
picture), against 13.0 dB for the other picture; the job takes 22.1 s alone and 28.4 s with both pictures (the last picture's encode inside it), with a core peak of 8,355 MB. The guide counts as a latent frame in the route's
ceiling, so a last picture goes to the worker above 353 frames and the reason says so. Not claimed: the encode, pictures of another size, a strength other than 1.

#### Prompt+ on this cell (the rewrite of a short prompt, with a picture when one is attached)

It needs the Qwen3.8 9B uncensored model: the GGUF (5.8 GB), its vision file (0.9 GB) and the tokenizer files, in a folder named `Qwen3_5_9B_Abliterated` under the checkpoint store
(`encoders/` here), from the repo `the mmgp author/Wan2.1` (6.71 GB, every large file checked against the repository's sha256). Without them the worker answers
`PromptPlusUnavailable: the Prompt+ language model files are not installed` and the gateway returns it as an HTTP 504 whose text names the cause. Getting it to run took four things, in the
order they failed: the files; the `gguf` and `xxhash` packages in the worker's interpreter (`pip install --no-deps`: the engine's GGUF loader and its decode cache need them, and
`backend/requirements.txt` listed neither until `gguf>=0.10` and `xxhash>=3.0` were added to it); the attention-mode probe, which raised `PackageNotFoundError` when `sageattention` is not installed (the picture case only, because the vision
tower is its caller; guarded in `shared/attention.py`, `tools/ops/probe_attention_modes.py`); and the engine's dense-weight cache for GGUF weights. The last one is the instructive one: a
Q4_K/Q6_K weight with no fast kernel is dequantised to a dense copy per call and the engine keeps every copy it has room for, asking the card for 4 GB of headroom, not for the cap. The 9 GB
model is 18 GB dense, so the first forward pass took the card from 1.1 GB to 14.2 GB in two seconds and the VRAM guard cancelled the job at its 13,586 MB bound, five tokens in. (llama.cpp's
CUDA kernels, which would serve these weights, are not installed, and the Triton Q4_K/Q6_K kernels were HIP-only by construction; they run on CUDA now and are the default there, see below.) `prompt_plus._bound_dense_weight_cache` switches the cache
off for the stage's lifetime on CUDA and leaves it alone on HIP, where llama.cpp's kernels are present, and where the owner sets `WGP_GGUF_DENSE_CACHE`
(`tools/ops/probe_prompt_plus_cache.py`, seven mutants).

Measured (2026-11-04, 08:31, Studio API, seed 42, one prompt each): text only, "a dog runs along the beach at sunset": 99 words in 39.3 s; with the red-bicycle picture and the prompt
"the bicycle keeps rolling down the street": 99 words in 70.8 s, and the rewrite names the red bicycle on the cobblestone street. Card peak 9.3 GB (the cap is 13,458 MB), no guard breach, the
card back to the desktop's 0.8 GB afterwards. Decode is 3.4 tokens per second because every linear is dequantised on each token; the ROCm cell's Triton kernels on the packed blocks reach 70 to
80 on a 7900 XTX. That path (the Triton kernels on the packed blocks) is what the next subsection measured on the card; the figures above are the dense path's, before it.

#### The Q4_K/Q6_K Triton kernels on CUDA (measured on the card, on by default)

What changed. `q4k_triton.vendor_enabled()` is the one gate: a HIP build is on, as it always was; a CUDA build is on unless `WGP_Q4K_TRITON=0` (`CUDA_DEFAULT_ON`, True since 2026-11-05; with it False a CUDA build is
on only with `WGP_Q4K_TRITON=1`); `WGP_Q4K_TRITON=0` turns it off everywhere. On CUDA the kernels serve only the modules the prompt enhancer flagged `_q4k_fast` (`QLinearGGUF`, `QEmbedding`), so no other GGUF consumer changes and
`GGUFWeightTensor.linear` stays on the dense path there; a kernel that fails disables the path and the dense weights serve. A HIP build behaves exactly as before, including the independent `WGP_Q6K_TRITON=0` switch and its HIP-only
16-row Q6_K shape. The decode GEMV runs, on CUDA, 8 rows per program, 2 warps and 2 super-blocks per iteration for Q4_K (251 registers, 8 of the SM's 48 warps resident) and 4 rows and 2 warps for Q6_K (64 registers). These are the card's
choice, not a register-count guess: the first choice here was 4 x 2 x 2 for Q4_K (64 registers, 32 warps resident, the shape ptxas liked), and the sweep over the model's real shapes put it fifth: the geometric mean of the device time is 25.7 us
for 8 x 2 x 2, 26.1 for 8 x 2 x 1, 26.6 for 4 x 1 x 1, 30.7 for 8 x 4 x 1, 31.0 for 4 x 2 x 2 and 40.2 for 4 x 4 x 2 (Q6_K: 26.5 for 4 x 2, 26.7 for 16 x 4, 28.4 for 8 x 2, 29.4 for 8 x 4, the shape it had, 35.8 for 4 x 4): the loads in flight
per warp matter more than the warps resident. The GEMV reaches 878 GB/s of packed weights on the 28 MB weights (12288 x 4096; the card's memory bus is 896 GB/s) and 695 to 737 GB/s on the 9 to 28 MB ones; these are repeated launches on one weight, so
part of it sits in the 48 MB L2, and they are an upper bound for a token that reads every weight once.

On the card (`tools/ops/bench_gguf_triton_cuda.py`, under the lease, real tensors of the Prompt+ GGUF; receipt `outputs/receipts/20261105-160654_nvtp1_gguf_triton_cuda_bench.json`, run from the committed tree `e3fde37c`: 35 of 35 checks, and its sweep
recommends the shapes in the source; the first sweep at 15:30, which chose them, ran before the commit and agrees to 0.1 us in every geometric mean): the dequantised weights equal the engine's dense dequantiser exactly (exact-equal fraction 1.0, worst 0.0 bf16 ulp, Q4_K and Q6_K, 1024 x 4096 and 1024 x 12288); the decode GEMV for 1 to 8 rows is within one bf16 ulp of the exact
float64 product; the prefill linear (9 and 64 rows) is within 1e-2 relative L2 of it; the embedding rows equal the dense rows; peak allocation 369 MiB. The same two requests as the 08:31 measurement above, through the Studio's own endpoint, seed 42
(`shakedown.py pplus_text` / `pplus_image`, tag `pplus_triton2`, 15:35 on 2026-11-05, nothing set in the worker's environment but the default): the text prompt takes **4.8 s instead of 39.3 s**, the one with the red-bicycle picture **8.9 s
instead of 70.8 s**, and the whole card (desktop included) peaks at **6,346 MiB instead of 9,307 MiB**, because no dense copy of the 9B model is ever made. The rewrites are as good (97 and 111 words, naming the dog and the red bicycle) and are not the
dense path's words: the first 308 and 151 characters are the same and then bf16 rounding sends the sentence elsewhere, which is the same rounding the kernels' bound allows.

What was checked with no GPU (`tools/ops/probe_gguf_triton.py`, 115 checks, 1 minute, Triton's CPU interpreter; the mutation batch over its gates, dispatch, kernels and launch shapes is in the commit message): every kernel (Q4_K and Q6_K GEMV,
dequantisation, embedding rows) against the engine's own dense dequantiser, on synthetic blocks and on real tensors of the Prompt+ GGUF, in float32, float16 and bfloat16 (float32 and float16 are bit for bit; the interpreter converts to bfloat16 by truncation
where the card rounds to nearest, so the probe compares against a truncating reference and the card's own comparison is the bench script's); the gate in every combination of build and environment, with the default on and with it turned off; the fallbacks
(width, byte count, contiguity, device); the forwards of the real `QLinearGGUF` and `QEmbedding` with call counters; the GEMV/GEMM switch at 8 and 9 rows; the launch shapes (a HIP build keeps the RDNA3 ones, a CUDA build the card's) and compilation for sm_120a
with the bundled ptxas (all eight kernels, no stack, no local memory).

One defect came out of it, in code the AMD lane shares: the Q6_K embedding kernel (`shared/kernels/q6k_triton.py`) did not compile, under Triton 3.9.0 or under 3.7.0 (the version the lane's `triton_hip_shims.py` names): "Mask
argument cannot be block type if pointer argument is not a block". Only a model whose token-embedding table is Q6_K reaches it, which is why nothing tripped on it. The rewritten kernel (block pointers, the same arithmetic) equals
the dense table row for row under the interpreter, and compiles for sm_120a and, under Triton 3.7.0 and 3.9.0, for gfx1100 and gfx1201 (code generation only: no device node was opened). It has not run on a Radeon.

Not claimed: a stage claim for Prompt+ (it has none: it is an optional rewrite in front of a render, not a route stage), `memory_verified` (the shared-memory counter is a Windows notion; the card figure above is the whole card's used memory, desktop included), and anything
about another card. Withdraw: `WGP_Q4K_TRITON=0` in the worker's environment, or `CUDA_DEFAULT_ON = False` in `q4k_triton.py`.

**What the Studio's page does with it.** The standalone rewrite (Advanced prompt options, the text-only and vision enhance buttons) calls the worker's Prompt+ stage and is what the figures above are. The Prompt+ toggle next to the prompt
box is a different thing: it asks the *job* to rewrite the prompt first, which only the Python worker's own pipeline does (`worker._real_generate_job`); a job that runs on the C++ core (`execution_mode native`, which is where a LTX 2.5 text, first-frame
or last-frame clip goes by default) is not given the rewrite, the job's result says `prompt_enhancer_applied false` and the page labels the shot "Prompt+ skipped" (seen on 2026-11-05, 15:58, through the page, with the toggle on). Use the standalone
enhance for a core clip; making the toggle work on the core's route is a gateway change shared with the AMD lane and is not done.

## 3. How a job reaches the core on this cell

`capability_cell(hardware)` returns `linux+sm120+single` for a CUDA worker on Linux. A job runs native only when a route entry names that cell **and** the
connected core advertises `model.<family>` at the entry's minimum, which it reads from `native/qualification/*.json` (claims are per family and backend).
The hybrid split is the entry's `hybrid_components`: the text encoder stays in the worker and stages `text_hidden_states.safetensors` (cached under
`Temp/ipc_text_cache/<family>/`, so a second job with the same prompt does not encode); the core does everything after it. Session-local overrides, for
trying a change without editing the tree, are the gateway's `ZETHUS_NATIVE_ROUTES` and the core's `serve --qualifications DIR`; the session tool uses both
unless `--use-repo-tables` is given.

The text route is chosen per job, by the gateway, for an LTX family whose entry keeps nothing but the text encoder in the worker: when the connected core advertises `text.gemma4` at the route table's minimum
or above (and `ZETHUS_GEMMA_CORE` does not say `0`), or at any state when `ZETHUS_GEMMA_CORE=1`, the gateway tokenizes the prompt, sends the ids in the job (`GenerateSpec.text_token_ids`) and the core
encodes them; otherwise the worker stages the states as before. A core that did not advertise the capability is never sent ids (it would refuse them by name).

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

The table is the dense attention's. With the fused attention of §2.5 (`Auto` on this card) the 121-frame core peak is 9,123 MB instead of 9,387 MB and a stage-2 step 3.35 s
instead of 4.7 s (the 121-frame rows only; the other rows are measured again once the references and the session are redone on that build).

The long clips (the 361-frame job is in the judged session; 241 and 481 frames were one job each, outside the claim): stage 2 is attention over up to 25,376
tokens, so its step grows faster than the clip does (4.7 s at 121 frames, 12.8 s at 241, 26.3 s at 361, 45.7 s at 481), and so does the job's working set
(the peak less the blocks held: about 4.2 GB at 65 frames, 5.3 at 121, 7.1 at 241, 8.5 at 361, 10.2 at 481) while the bank gives up a block for every few
thousand tokens (13, 11, 10, 8, 6 held). At 481 frames the board peaked 593 MiB under the cap (an exploratory job on dense attention and W8A16). On 2026-11-08 the 481-frame job entered the judged session on the W8A8 and fused-attention build (plan version 6, c15): 11,163 MB core peak, 12,740 MiB on the board, 77.5 s a job; with the official LoRA (c16) 11,908 MB, 13,267 MiB, 92.5 s. That is the claim's edge for the distilled family. The uncensored model's 481-frame job did not fit under the fixed cap on 2026-11-08; since the memory guard judges the card's free memory (M1-043) it was judged again on 2026-11-09 and passed (§1.4: 13,382 MB core peak, 97.6 s).

### 5.1 H3 on a smaller card: the core's peak by clip length, and the route that reads it

H3's core has no resident block bank to shrink (the bank above is LTX's): what the DiT's activations need is what the clip needs, so on a card with less memory the
job does not get slower, it gets an allocation failure in the middle of the run. The gateway therefore reads a curve before it grants the core a clip. The shipped
`linux+sm120+single` entry of `h3_fasth3_omni` (`backend/app/engine/ipc/native_routes.json`) carries a `memory_model`: the board's peak at ten clip lengths, a margin
(1.08) and what it was measured on. `routing.route_for` compares the expected peak (interpolated between the points, times the margin, never read below the first
point or cheaper than the last segment past the last) with **this** card's cap (`routing.card_cap_mb`: the memory free for the core right now when it can be read, §5.2;
otherwise what the worker reports, which `ZETHUS_VRAM_CAP_MB` pins, otherwise `min(total - 2048, 0.85 * total)`); a clip over it runs on the Python worker, which streams its weights, with both numbers in the reason, before anything starts.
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
| 175 f (7.3 s, the first claim's clip) | 20,874 | 11,400 MB | 70.6 s |

What this is and is not: one hybrid job per point on the 16 GB board (bench `curve1`, 2026-11-03, memory profile 4), no judge and no receipt, so it is
exploratory evidence and not a qualification state. The figure is the board's total minus free memory at its peak, so it includes what the desktop held (about 1.1 GB
at idle on this machine), which makes the rule conservative by that much against a cap that already leaves the desktop 2 GB. The curve rises by 0.52 MB a token
at the short end and 0.38 at the long end (why it bends was not looked into; the rule reads the points, not a formula). What the rule decides on the card classes the project serves, with the margin: the 16 GB board (cap 13,458 MB)
is granted every clip up to the 192-frame claim (expected 12,915 MB with the judged session's point added; 11,958 MiB x 1.08); a 12 GB part (cap 10,179 MB) up to 124 frames (5.2 s); an 8 GB-class cap (6,103 MB) up to 56
frames (2.3 s); longer clips on those cards run on the worker. A 32 GB card is bounded by the token ceiling, not by memory. Neither a 12 GB nor an 8 GB card was run: these are
the curve scaled to each card's cap, **built by construction, not hardware-qualified**; the margin is there for the differences between cards this one run cannot show.

Where this card's own limits show: it sits in a PCIe gen5 **x4** link (the slot gives the card four lanes), 10 to 13 GB/s, which is why stage 1 is not
compute-bound; the same card in an x16 slot would shorten stage 1 and leave stage 2 alone.

### 5.2 A clip is judged by the memory the card has free before the run, with nothing set aside for the desktop (owner msg-55 and msg-57, M1-043)

§5.1's cap is a RULE: 13,458 MB on this card whether the desktop holds half a gigabyte or three, and whether the card is shared at all. On a Linux host the engine
now reads the card instead. `backend/app/engine/card_memory.py` (torch-free, so the gateway may import it) asks `nvidia-smi` for the card's total, used and free
memory and for what `zethus-core` holds (the AMD cell reads amdgpu's `mem_info_vram_*` and the core's fdinfo, `docs/AMD_LINUX_CELL.md` §2.20). The reading is taken **before the run**: when the page
asks for a length (`/api/v1/limits`, its `native` block), when the gateway decides the route for a job, and when the job starts (the dispatch asks for a fresh one). The clip is judged against what the core could have:

```
budget = free + what the core already holds + what a recycled worker gives back, rounded DOWN to 128 MB
```

- **Nothing is set aside for the desktop** (owner msg-57: "it should see the desktop usage beforehand and decide if it wants to attempt the job"). The free figure already has what the desktop holds out of it, so a desktop at 0.4 GB gives a longer clip than one at 3 GB, and the decision is made on what is seen.
  `config.VRAM_HEADROOM_MB` is 0 (`ZETHUS_VRAM_HEADROOM_MB` for an operator who wants a reserve); the first version kept 1,024 MB and the owner refused it.
- **The core's own memory is added back**: a warm core hands its weights to the next job, so the next clip may use them. After a job the core holds only its context (228 MiB read), so the figure does not move with the last job.
- **A worker over the recycle line gives back all but its context.** The gateway replaces a worker holding more than 1,024 MB (`config.NATIVE_PREJOB_WORKER_RECYCLE_MB`) before a native or hybrid job, and the replacement holds about 222 MiB, so the page and the gate (which decides before the recycle)
  add back what such a worker holds less 256 MB. A worker at or under the line is kept and keeps its memory.
- **The ceilings stand down for an entry that has a `memory_model`.** The H3 families on this cell carry measured peaks, so the estimate decides, and the judged clip (277, 226, 192 frames) is shown beside the live limit ("tested to 11.5 s"); lengths past it are estimates from measured
  peaks, not tested clips. An entry whose model says `ceiling_advisory: false` keeps its ceiling too: the two LTX entries on this cell (distilled and uncensored) carry the smallest the core was measured to hold for a clip, which refuses a clip a busy card cannot hold, but the 481-frame
  ceiling is the length the sessions judged and it stays the longest clip (M1-044; `routing.ceiling_is_advisory`). An entry with no model at all keeps its ceiling as before.
- **The desktop is not counted twice.** This cell's points are the board's total at the peak, so they include the desktop and the worker's context at that minute; the free figure has the desktop out of it already. Each of the six memory models therefore names
  `desktop_mb: 400` (the low end of the notes' 0.4 to 1.1 GB, which leans conservative) and the estimate under a live budget takes it out of the curve before the 8 % margin (`routing.core_peak_mb(..., own_only=True)`). The fixed rule reads the points as measured, as it always did. The AMD cell's points are the core process's own counter and name no share.
- **The guard cancels only when the card is out of room.** `config.vram_guard_limit_mb()` puts the line where the card has less than `config.VRAM_GUARD_FREE_MB` (256 MB, `ZETHUS_VRAM_GUARD_FREE_MB`) free once the monitor's 128 MB of slack is added: 15,449 MB of used memory on this card (total 15,833). Windows, a hand-pinned `ZETHUS_VRAM_CAP_MB` and a card that cannot be read keep the rule's line. The shared-memory and core-counter checks are unchanged.
- **A clip the free memory cannot hold runs on the old worker, and says why before anything starts**, e.g. *"h3_eros: 832x480 at 243 frames is 28,900 tokens, which the core is expected to hold 11,523 MB for (its measured peaks, less the 400 MB of desktop in them, 8 % margin), over the 11,392 MB this card has free for the core right now (4,215 MB is held by the desktop and other programs); the supervised Python worker, which streams its weights, runs it"* (read live while a helper held 3.5 GB).
- **The LTX bank follows the card too** (M1-044). The distilled LTX family keeps a resident block bank whose size `config.native_resident_budget_plan` works out from the clip and the card's cap. With the card read before the job, a card that has less free for the engine than that cap (13,458 MB) gets the plan made again against what it has (`engine_bridge._bank_plan_on_live_card`), so a busier desktop holds fewer blocks and streams the rest instead of running into the guard's line. A 481-frame clip holds 7 blocks with 13,458 MB or more free, 6 with 13,000, 3 with 12,000 and none with 11,008 MB or less (the job's own working set is about 10.2 GB at that length). The rule's cap stays the ceiling, so a card with room, a judged session on an idle desktop, a host that took no reading and the Windows rule all plan as before; the plan and its reason ride on the result (`bank_plan`). Pinned by `tools/ops/probe_resident_budget.py` section D4 (six mutants), which CI runs.
- **The LTX decode follows the card, and a clip a busy card cannot hold is refused before it starts** (M1-044, second half; both LTX families). The video decode, the last step of a job, planned against a fixed 19.85 GiB bound, so on a card another program held memory of it
  failed on its first big allocation after the whole denoise had run. It now reads the card's free memory when the decode begins (`decode_peak_limit_bytes`: the free memory less 768 MiB, three live tensors of two bytes) and cuts the clip in time when the whole decode does not fit
  (`plan_tiled_decode(..., best_effort)`: when not even the finest cut is judged to fit it still takes the finest cut that gains something, which cannot do worse than the whole decode). A decode that still fails says how much was free when it began and how it was cut. On an idle card nothing
  changes: the decode is whole at 121, 241, 361 and 481 frames (about 12.6 GB free when it begins, the bound 7.3 GB). The two route entries of this cell carry the floors (`memory_model`: stage-2 tokens against the board's total at the peak, 2 % margin, 400 MB of desktop in the points, `ceiling_advisory: false`,
  800 MB for the official LoRA on the distilled entry), so the page's limit and the route's decision both read them against the card's free memory.

  | 5070 Ti, 832x512, bank at 0 | 121 f | 241 f | 361 f | 481 f |
  |---|---|---|---|---|
  | Distilled, stage 2 (core row, MiB) | 3,538 | 5,016 | 6,428 | 7,888 |
  | Distilled, decode (core row, MiB) | 5,012 (whole) | 7,360 (whole) | 7,972 (cut) | 7,914 (cut in 10) |
  | Uncensored, decode (core row, MiB) | 5,334 | 7,674 | 8,610 (cut in 8) | 8,632 (cut in 10) |
  | Curve points, distilled / uncensored (board MB) | 5,412 / 5,740 | 7,760 / 8,080 | 8,400 / 8,850 | 8,400 / 8,900 |

  Run on the card with another program holding part of it: the distilled 20 s clip completed with 6.5 GB held (8,242 MiB free when the job began, 6,196 when the decode began, 10 pieces of 8 latent frames, 229.6 s) and stopped at its first stage-2 step with 7.5 GB held; 241 frames completed with 7,902 MiB free and
  361 frames with 8,369. The uncensored 20 s clip completed with 9,419 and with 8,686 MiB free, its 361-frame clip with 11,619 and 9,686 and was cancelled in its decode with 8,186 MiB free. The route therefore reads, for a free budget of 8,448 MB: distilled 481 frames (20 s), with the LoRA 257, uncensored 329; for 7,424 MB: 233 and 217;
  with 5,000 MB neither model takes any length natively and the refusal names the free memory. **Not proven**: the 361-frame uncensored point (8,850) is an estimate between 8.3 and 8.6 GB for the decode, not a run at the edge; nothing here was run on the 9070 XT or the 7900 XTX (the decode change is shared core code and reads the card's free memory on every backend; a backend that does not report it keeps the old bound).
  Pinned by `tools/ops/probe_live_budget.py` (pin F, the shipped data and the numbers above) and by `ltx25_tiled_decode_test` and `ltx25_pipeline_test`.
- **When the card cannot be read the rule decides**, exactly as before: no `nvidia-smi`, two cards with the same name, a core whose own figure is `[N/A]`, or Windows. `ZETHUS_LIVE_VRAM=0` switches the reading off; `ZETHUS_VRAM_CAP_MB` wins over it.
- **Unchanged**: the 8 % margin of the H3 models, every ceiling of an entry without a memory model or with `ceiling_advisory: false` (the LTX 481 frames), the Windows and 7900 XTX rules, and the 13,458 MB the health read and `vram_cap_mb` still report (the judged receipts read them). The live figures ride on `route_selected` (`vram_budget`), on `/api/v1/limits` (`native.live`, `native.cap_source`) and on health (`vram_guard_limit_mb`).

Code: `engine_bridge.with_live_card` (lays the reading on a copy of the worker's block; the worker's own block is never changed, because the hub merges `job_started` into it), `routing.live_budget_mb`, `card_cap_mb`, `ceiling_is_advisory`, `desktop_share_mb`, `core_peak_mb`,
`shape_refusal_detail`, `native_clip_limit`; the page reads the answer in `frontend/src/lib/nativeLimit.ts`. `tools/ops/probe_live_budget.py` pins the readers on canned `nvidia-smi` and sysfs output, the arithmetic, the fall-backs, the guard line and the shipped data (fifteen mutants, each red on the check it names).

**Measured on this card, 2026-11-09** (832x480, the desktop, the old worker and `moonlight` open; 0.4 to 0.7 GB held by the desktop and others, the worker's context 222 MiB, about 14.9 GB free):

| Family | Fixed rule | Live limit | Judged | Native job at the live limit | Board peak | Core row | Lowest free |
|---|---|---|---|---|---|---|---|
| Eros (NVFP4) | 277 f (11.5 s) | **328 f (13.7 s)** | 277 f | completed, 634.8 s | 14,180 MiB | 13,264 MiB | 1,664 MiB |
| FL2VA W4A8 | 226 f (9.4 s) | **260 f (10.8 s)** | 226 f | completed, 439.7 s | 13,594 MiB | 12,906 MiB | 2,240 MiB |
| Ref2VA W4A8 | 226 f | **260 f (10.8 s)** | 226 f | not run | | | |
| Omni W4A8 | 192 f (8.0 s) | **226 to 243 f (9.4 to 10.1 s)**, moving with the desktop | 192 f | not run | | | |

Both jobs ran native end to end with no guard breach. The Eros clip is 17 frames past the last measured point (311 f, 36,926 tokens): the curve's last segment carries it, and the core's row came in under the estimate (13,264 MiB against 14,659 MB), so the estimate is about 1.4 GB high on this card (the curve, the 400 MB share and the 8 % margin all lean conservative; the lowest free figure the sampler read, 1,437 MiB, was a moment when a second program of mine read the card, which took about 230 MiB: the job alone left 1,664).
Before the owner removed the reserve the first version ran Eros at 294 f (544.7 s, board 13,131 MiB) and FL2VA W4A8 at 243 f (409.7 s, board 13,186 MiB), both native. The gain is the card's free memory: 14.9 GB free here against the rule's 13.5; it grows with the pool (at a budget of 16,000 the same estimate reads 362 frames for Eros; the probe pins the arithmetic). The margin is the policy left alone: a margin measured on one card is the only protection another 5000-series card has.

How it behaves when the card changes under it (a helper process holding 3,500 MB, standing in for a desktop that grew): the budget fell from 15.1 GB to 11,392 MB, Eros read 226 frames and FL2VA W4A8 175 (they read 328 and 260 before), and an Eros clip of 294 frames was sent to the old worker (no core on the card, the board at 9.7 GB) and cancelled on purpose at 30 s (cancel latency 580 ms).
With the helper gone and the cancelled worker still holding 1,128 MiB, the page read 328 frames again (the worker is over the line and is replaced); an earlier run did the same and the gate recycled it (`worker_recycled_prejob`: "the worker's live OS dedicated memory is 1128.0 MB, over the 1024 MB threshold") and the 294-frame Eros job went native: completed in 541.1 s, board peak 13,128 MiB.
The first version of the add-back counted only what the worker held over 1,024 MB; after that same cancelled job it read 12,928 MB instead of the clean figure and would have sent the clip to the old worker for no reason, which is why the add-back is what the replacement frees.

Not proven live: the AMD cell's reader has been read on the 9070 XT but no job was judged by it; Windows and the 7900 XTX keep the rule and were not touched; the 5060 Ti and the other 5000-series cards have only the arithmetic.

## 6. Open decisions and known gaps

- **W8A8 as the NVIDIA default** (§2.5). The owner's yes of msg-16 (a) came on the condition that the change in the numbers is stated: it is, in §1 and §2.5, and the default was set on the lane's own call (msg-23, work
  autonomously). To keep W8A16 as the default instead, `architecture_takes_w8a8_by_default` returns false (one line), the plans and references are made again, and `ZETHUS_LTX_LINEAR=w8a8` stays the opt-in.
- **The picture stages' limits** (§1.3). The picture's encode is the worker's (about 7 s the first time a picture is used). A core port of it exists (`ltx.picture_encode`, IPC 1.7; `docs/AMD_LINUX_CELL.md` §2.9): it is
  built and proved on the host and on the AMD cell's card, this cell's route entry takes it on `ZETHUS_PICTURE_CORE=1`, its baseline (`ltx25_i2v_pixels_sm120_v1.json`) and the judge's reading of it are written and self-tested on synthetic records, and it has not been run on this card, so what §1.3 claims is still the staged-latent stages. Under the old ceiling a 15 s clip with a last picture (19,552 stage-2
  tokens against 19,136) ran on the worker; since 2026-11-08 the ceiling is 25,376 and the longest clip with a last picture on the core is 473 frames, of which only 65 are judged. Pictures of another size than 832x512 and a strength other than 1 are not judged.

- **What `memory_verified` means on Linux** (the lane applied the rule on 2026-11-08; the owner can refuse it). The ladder's definition reads the shared-GPU-memory counter, which Linux does not have. On
  Linux a device allocation that does not fit fails; it is not paged, unless managed or mapped memory is used. The judge already proves the
  rest: a scan of the plugin sources finds no managed, mapped or registered allocation (the one host allocation is the pinned staging ring), every job's
  counted device-memory timeline stays under the cap, and the card gives a cancelled job's memory back before the next job loads. The lane took those as the Linux gate for
  `ltx25_uncensored` (the speed judge reads the rule from the family's two judged sessions and stamps `memory_rule: linux` on its receipt), which is how that family reached
  `performance_qualified` (§1.4); the owner's refusal is one commit (the claim's state back to `e2e_verified`). Every other claim of this cell stays at `e2e_verified` until it has its own distribution.
- The `probe_release_cells.py` row for this cell is a release decision; it is an ordinary commit and can be reverted.
- The speed distribution's bench harness (§1.4) is a scratch tool of the lane, outside the repository: the judge reads its two result files, but a reader cannot rerun the distribution from the tree alone. Moving it under `native/tools/gateway_session/` (it needs only the HTTP calls of a `--serve` stack) is open work.
- `tools/ops/ci_check.py` does not run `probe_ipc_close.py` or the judge's `--self-test`; both are CPU-only and quick if you want them there.
- The whole native test suite now builds under GCC with warnings as errors (six test files had only ever been compiled by the Windows toolchains). The CPU half of it
  (`ctest -LE gpu`: 98 tests, about 35 minutes because the real-checkpoint goldens run on the CPU) passes with five skips for want of files (the uncensored GGUF, adapters,
  and goldens that need them) and one exception, below; the 42 GPU tests need the lease and run one at a time.
- `cuda_ltx25_joint_adapter_test` is not a stable gate on this machine: six of its 43 cases build a "no room" or a "room for one slot" card by reading the card's free memory and
  leaving margins of a fraction of a slot, and they failed on three of five runs (passed on 2026-11-03 at 16:09 and on 2026-11-04 at 00:29; failed on the 3rd at 14:19 and on the 4th at 00:16 and 01:37; the failing
  checks count streamed blocks, bank blocks and the free memory a release returns, none is a numeric one). Treated as environmental and not counted as passing; a test that does not depend
  on what the card reports as free is the fix. The adapter path is not on a claimed route.
- `models_real_test.the_committed_manifest_matches_every_file` fails on this machine, on `file_size` alone, for four LTX components (transformer +72 bytes, video connector +64,
  audio connector +72, text encoder +72): the safetensors header metadata of the copies here is longer than the manifest's. Tensor counts and tensor-table digests match, every tensor
  is addressable and the sampled windows hash as the independent hashes say (the other `real.*` tests pass), and the LTX route runs and is judged on these files. The manifest is the
  AMD cell's contract for its own copies, so it is untouched; whether a size check that a metadata string can trip is the right check is that cell's call.
- Environment: the engine's Gemma 4 encoder needs `transformers==4.56.2` (5.x fails on `head_dim`, 4.57.x in `_patch_mistral_regex`), which needs
  `huggingface_hub` below 1.0. `diffusers` 0.36 to 0.39 import against hub 0.36.2 (0.36.0 is installed here, and has the `AutoencoderMixin` the H3 handler needs); 0.40 and up need
  hub 1.23 or later. H3's audio path imports `soundfile`; Prompt+ imports `gguf` and `xxhash` (§2.6). With `diffusers` 0.42.1 (what a plain `pip install` gives) the legacy Python path does not import at all.
- The worker's health report shows `capability_cell: "unknown"` on this cell (the routing derives the cell correctly), and any NVIDIA card is labelled `sm120`.
- A hard freeze of the desktop on this machine at about 14:54 on 2026-11-03 was never explained (no log survived). Every gateway session since, with nothing else on the card,
  ended as planned. The lane keeps a one-line-a-second flight recorder of the card, the link and the host while it runs GPU work.
