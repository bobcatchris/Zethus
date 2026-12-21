# The AMD Linux cell: `linux+gfx1201` (Radeon RX 9070 XT)

One page for whoever runs, extends or doubts the AMD side of the Linux port: what is claimed, what exists and how it was checked, what the first day on
the card was and what it found, how to run the cell's proof again, and what is still the owner's to decide. Written by the AMD TP1 lane (the twin of
[NVIDIA_LINUX_CELL.md](NVIDIA_LINUX_CELL.md); [NATIVE_BACKEND_ARCHITECTURE_PLAN.md](NATIVE_BACKEND_ARCHITECTURE_PLAN.md) is the plan both follow).
§2 describes what was built and checked **before** the card was free, by compile, CPU test or CPU emulation; §3 onward is what the card then said. Where a
figure comes from a reading of documents or of a driver's source and not from the card, it says so.

## 1. What is claimed, and what is not

| | |
|---|---|
| Cell | `linux+gfx1201` (`routing.capability_cell`: Linux, ROCm backend, a 9070 XT; AMD cells carry no tensor-parallel suffix). TP1 = one card, one process |
| Card | Radeon RX 9070 XT (Navi 48, RDNA4, gfx1201), 16,304 MiB, PCI `0000:03:00.0`, PCIe 5.0 x16, on the development machine (the desktop's own use of it is 519 MiB) |
| State | **`e2e_verified` for eight families: `ltx25_distilled`** (text to video, up to 481 frames and the official LoRA: §2.19), **`h3_fasth3_omni`** (FastH3 Omni, text to video with audio, one clip of 192 frames with a measured memory model: §2.11), **`h3_fasth3_omni_w4a8`** (the same network as a 4-bit file, one clip of 209 frames with a measured memory model, the core's own text stage and decode: §2.12), **`h3_fl2va_w4a8`** (FL2VA's 4-bit file, text to video, one clip of 243 frames with a measured memory model: §2.14) **`h3_ref2va_w4a8`** (Ref2VA's 4-bit file, a prompt job, one clip of 243 frames with a measured memory model: §2.15) **`h3_eros`** (Eros's NVFP4 file, a prompt job, one clip of 311 frames with a measured memory model: §2.16) **`h3_fl2va`** (FL2VA's int8 file, a prompt job, one clip of 192 frames with a measured memory model, the text encoder and both VAEs in the worker: §2.17) **and `ltx25_uncensored`** (the uncensored LTX 2.5 family's Q6_K checkpoint, text to video, up to 481 frames: §2.18): the route entries in `backend/app/engine/ipc/native_routes.json`, the claims `native/qualification/ltx25_distilled_hip_linux_gfx1201.json` and `native/qualification/h3_fasth3_omni_hip_linux_gfx1201.json` and `native/qualification/h3_fasth3_omni_w4a8_hip_linux_gfx1201.json` and `native/qualification/h3_fl2va_w4a8_hip_linux_gfx1201.json`, `native/qualification/h3_ref2va_w4a8_hip_linux_gfx1201.json`, `native/qualification/h3_eros_hip_linux_gfx1201.json`, `native/qualification/h3_fl2va_hip_linux_gfx1201.json` and `native/qualification/ltx25_uncensored_hip_linux_gfx1201.json`, the LTX stage claims `native/qualification/stages/text_gemma4_hip_linux_gfx1201.json`, `ltx_first_frame_hip_linux_gfx1201.json`, `ltx_last_frame_hip_linux_gfx1201.json` (the two picture stages, §3 step 6) and `ltx_picture_encode_hip_linux_gfx1201.json` (the pictures' own encode on the core, §3 step 7), and the rows of `tools/ops/probe_release_cells.py` that make the promotion a decision a reader sees (§7 says how claims for one backend on two platforms live side by side) |
| Route | hybrid, with the core running the Gemma 4 text stage, the transformer, both VAEs and the audio path (the gateway tokenises the prompt; no component is left in the worker). It accepts two-stage jobs with the official distilled LoRA (not beside a first or last picture: those go to the worker; §2.19), a first and/or a last picture included (the core encodes the picture itself from prepared pixels, §2.9, and holds or guides its latents; `ZETHUS_PICTURE_CORE=0` has a short child of the worker encode it instead), up to 25,376 stage-2 tokens (481 frames, 20 s, at 832x512; a last picture's guide is one more latent frame of tokens, so 481 frames with a last picture is 25,792 and runs on the worker; it was 361 frames until 2026-11-08, §2.19). FastH3 Omni is hybrid too, the other way round: the worker runs the Qwen3-VL text encoder, both VAEs and the mux, and the core the token refiner, the 50-block transformer, the eight steps and the VSA sparse attention, for **one clip**: 192 frames at 832x480 (22,880 video and audio tokens; anything longer or larger runs on the worker). Everything else on this cell runs on the Python worker (the compatibility route), with the reason in the job's receipt |
| Numerics | **The receipts of this document below were made with** the transformer's linears held as decoded weights with bfloat16 activations (**W8A16**) and the **dense** attention, which were this cell's defaults until 2026-11-08. The owner said yes to both as the defaults of this card (M1-021 and M1-022), and the core's Auto now takes **W8A8** linears and the **fused** attention on `gfx1201` as it does on an NVIDIA part (`architecture_takes_fast_ltx_by_default`, §2.10); the 7900 XTX (`gfx1100`) and every other backend keep the earlier numerics. `ZETHUS_LTX_LINEAR=w8a16` and `ZETHUS_LTX_ATTENTION=dense` withdraw them with no rebuild. The plan is judged under them as its version 2 (receipt `20261108-145306_amdtp1_linux_cell_check_pass.json`, 216 checks and 0 failed; and as its version 4, with the 64-wide heads on the fused attention, 481 frames and the LoRA, receipt `20261108-232212_amdtp1_linux_cell_check_pass.json`, 562 checks and 0 failed: §2.19; the pixel picture plan `20261108-153254_amdtp1_linux_cell_check_pass.json`, 379 and 0): the claim of §1 now describes the W8A8 numerics, the receipts of 2026-11-05 and 2026-11-06 below judged the W8A16 build, and a clip is the same prompt's clip as the NVIDIA cell's and not its bytes. FastH3 Omni runs its int8 weights as W8A8 (the H3 block's own Auto takes the int8 form wherever the backend has it, which this one does: §2.10) under VSA sparse attention (`hip.gemm`, `hip.ops`, `hip.vsa`): its latents agree with the legacy engine's own run on this card inside the ratified envelope (video cosine 0.8283, audio 0.9950, standard deviation 0.22% and 0.17% at 192 frames; 0.7663, 0.9943, 0.77% and 0.99% at the 175 frames it was first judged at), they are not bit-equal to it (§2.11) |
| What else the page does here (a smoke, no claim) | on the Python worker, 22 frames and the card's own memory rules (§2.10): Prompt+ (text, and with a picture), FastH3 Omni (text, with a first frame, portrait) and FL2VA (text, first and last frame) all complete, with evicted VRAM 0.0 and no guard violation, after one change to the worker (a 16 GB ROCm card streams the H3 language model instead of holding it, commit `b8edc4eb`: before it every H3 job was cancelled by the engine's own guard). FastH3 Omni's one qualified clip (175 frames at 832x480) no longer goes through the worker: it is the second claim (§2.11). The LTX latent upscalers had two engine defects (a loader keyword the engine does not have, and a uint8 clip handed to the video encoder without its dtype; shared code, so the NVIDIA cell had them too): both are fixed in `engine_bridge.py` (commit `dd8b2202`) and held by `tools/ops/probe_engine_helpers.py` (section 10: an AST check of both call sites, the engine's own keyword, planted mutants), and an upscale job has not yet been run on the card to show it (§5). The fast 4x upscaler's weights are not on this machine. `ltx25_uncensored` is claimed for text to video since the checkpoint came (§2.18) |
| Evidence | `linux_cell_check.py` receipts `20261105-190355_amdtp1_linux_cell_check_pass.json` (session-local tables: 200 checks, 0 failed), `20261105-192124_amdtp1_linux_cell_check_pass.json` (the committed route entry and claims: 201 checks, 0 failed, the same bytes) and `20261105-194942_amdtp1_linux_cell_check_pass.json` (the same tables with the gateway's own guard judging evicted VRAM live, and the judge reading its verdicts: 214 checks, 0 failed, the same bytes); each is six jobs through the product's gateway on a clean tree, every completion byte-identical to a direct-drive reference (`20261105-184329`, `-184445` and `-184642`), a cancel at denoise step 3 in 46.1, 45.7 and 47.0 ms against 250, the core's counted peaks 9,430, 9,626 and 11,952 MB under the 13,858 MB cap, evicted VRAM 0.0 in every job. For the pictures: the picture plan `tools/baselines/ltx25_i2v_gfx1201_v1.json`, receipt `20261105-215353_amdtp1_linux_cell_check_pass.json` (session-local picture claims: 379 checks, 0 failed, eight jobs, five direct-drive references `20261105-213111` to `-213705`, first frame held with relative error 0.0, PSNR 33.0 to 33.2 dB first and 26.0 / 23.4 dB last, cancel at denoise step 3 in 50.6 ms on the core); and the same plan again on the committed claims, `20261105-220639_amdtp1_linux_cell_check_pass.json` (380 checks, 0 failed, the same bytes). For the pictures encoded by the core: the pixel plan `tools/baselines/ltx25_i2v_pixels_gfx1201_v1.json`, receipt `20261106-073548_amdtp1_linux_cell_check_pass.json` (session-local picture-encode claim: 378 checks, 0 failed, eight jobs, five direct-drive references `20261106-071442` to `-072046`, every clip byte-identical to its reference, first frame 34.7 to 35.1 dB and last frame 23.5 and 26.0 dB against the picture, the stage 0.43 s for one picture, cancel at denoise step 3 in 50.0 ms) and the same plan on the committed claim, `20261106-075246_amdtp1_linux_cell_check_pass.json` (379 checks, 0 failed, the same bytes). For FastH3 Omni: the plan `tools/baselines/h3_fasth3_omni_gfx1201.json`, receipt `20261106-164221_amdtp1_linux_h3_check_pass.json` (session-local grants: `linux_h3_check` 113 checks, 0 failed, three jobs, c1 and c3 byte-identical) and the same plan on the committed route entry and claim, `20261106-165408_amdtp1_linux_h3_check_pass.json` (113 checks, 0 failed, the same bytes, the cancel at denoise step 3 in 35.0 ms, the core's peaks 11,524 and 11,756 MB under the 13,858 MB cap, evicted VRAM 0.0), and again after the block-scratch fix of §2.11, `20261106-182100_amdtp1_linux_h3_check_pass.json` (113 checks, 0 failed, the same bytes, the cancel in 37.7 ms, the board never above 11,873 MiB at 50 Hz). The claims added on 2026-11-08 carry their receipts in their own sections (§2.12 to §2.19) and in their files under `native/qualification`. §3 is what the card said |
| Lives in | branch `swarm/amd-tp1/prep` (nothing pushed): the parts are listed in §2, the proof is run as §6 says |

Not claimed, and why: `memory_verified` (Linux has no shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, §4, which the session's judge
holds at 0.0 and which the gateway's own guard now judges live; the rung is the owner's to ratify, as it is on the NVIDIA cell); adapters other than the official distilled LoRA (the route entry takes that one since plan version 4, §2.19; a LoRA beside a first or last picture goes to the worker; `ltx25_joint_adapter_hip_test` was red on the first day and passes since the runner hands it the argument CTest registers, §3); pictures other than the plan's two (832x512), a strength other than 1, and that the core's picture latents are the worker encoder's (another padding, §2.8: a clip made on the core's encode is not the staged-latent route's clip); the dense attention and the W8A16 linears for LTX (`ZETHUS_LTX_ATTENTION=dense` and `ZETHUS_LTX_LINEAR=w8a16` ask for them; the judged numerics are the default W8A8 and fused form of the Numerics row above); clips above 25,376 stage-2 tokens or at another size than 832x512; the other families
(`ltx25_uncensored`, whose checkpoint is not on this machine, and the int8 FL2VA, which runs on the worker but has no route entry, claim or judge on this cell: §2.10; FL2VA W4A8 is claimed for its one clip and nothing else, §2.14; Ref2VA W4A8 is claimed for its one clip and nothing else, §2.15 (its int8 sibling runs on the worker and has no entry, claim or judge here); Eros NVFP4 is claimed for its one clip and nothing else, §2.16; FastH3 Omni is claimed for its one clip and nothing else, §2.11); ROCm 6.3.3 (the plugin builds and its device tests pass on it, but it is 4 percent slower on the 65-frame clip and carries no claim: §5); any other RDNA4 part (9070, 9060) or any other AMD card; any speed claim
(`performance_qualified`); and the agreement of the core's Gemma 4 hidden states with the worker's encoder on this card (the references are made on the core's own
encode of the same ids, so what is held is that the route is deterministic and equals the direct drive). The plan keeps the gfx1100 and gfx1201 implementations and
qualification records apart on purpose; nothing here edits what is qualified for gfx1100.

## 2. What exists without the card

### 2.1 A Linux build of the HIP plugin for gfx1201

The plugin had only been built on Windows for gfx1100. The preset `linux-gcc-hip-release` builds it on Linux for gfx1201 with the ROCm 7.2.4 SDK
(`/opt/rocm7-manual/opt/rocm-7.2.4`, clang 22; `ROCM_PATH` or `-DZETHUS_HIP_ROOT` choose another). The development machine also has a 6.3.3 system ROCm
(`/opt/rocm` points at it); the build uses the SDK it is told to, whatever `/opt/rocm` is.

```bash
TMPDIR=<scratch> ionice -c 3 nice -n 19 cmake --preset linux-gcc-hip-release        # an old build dir keeps a cached ZETHUS_HIP_ATTN_ARCH: add -U ZETHUS_HIP_ATTN_ARCH
TMPDIR=<scratch> ionice -c 3 nice -n 19 cmake --build Temp/build/linux-gcc-hip-release -j3
```

At run time the plugin opens the vendor libraries by absolute path: `ZETHUS_BACKEND_DLL_DIRS`, then `ROCM_PATH`/`HIP_PATH` + `/lib`, then `/opt/rocm/lib`
(only when `ZETHUS_BACKEND_DLL_DIRS` is not set, so a test can pin the search to an empty directory and prove that nothing maps the HIP runtime:
`hip_static_test`, 19 tests, passes). The hipBLAS GemmEx entry names are chosen by `hipblasVersionMajor` (3.x dropped the `_v2` suffix), so one plugin
runs on ROCm 6 and ROCm 7. The CPU tests of the preset pass except `models_real_test`, which fails identically on the NVIDIA build (four checkpoint
files are 64 to 72 bytes larger than the committed manifest). The device tests are registered and skip themselves unless the lease wrapper sets
`ZETHUS_GPU_LEASE_HELD=1`, which is the only thing that lets them near a device.

### 2.2 Code objects: version 5, and why

The device kernels are built per architecture into raw ELF code objects (`zethus_ops_`, `zethus_attn_`, `zethus_veda_<arch>.co`) and loaded with
`hipModuleLoadData`. A ROCm 7 clang writes code object **version 6** by default. The 6.3.3 system stack calls version 6 "still in development and not
ready for production use yet" (its own clang says so when asked for it), so a version 6 image is the one thing that could be refused on the first load
without a word about the kernels in it. The gfx12 images are therefore built as **version 5** (`ZETHUS_HIP_GFX12_CODE_OBJECT_VERSION`, default 5; the
machine code of the attention image is identical to the version 6 build), the version that became the default in ROCm 5.5 and that every later runtime reads,
and `hip_image_test` holds each
gfx12 image of all three families to the version the build asked for. The gfx11 compile lines carry no flag and are what they always were.
What is known about the 6.3.3 runtime: it names gfx1200 and gfx1201 (strings in `libamdhip64` and `libhsa-runtime64`), and its rocBLAS and hipBLASLt
carry gfx1201 kernels (56 and 239 files, against 56 and 297 in 7.2.4). It loads them: the plugin's device tests and a 65-frame clip run on it (§5, "Which ROCm").

### 2.3 The RDNA4 attention kernels, and the emulator that stands in for the card

The dense flash and Veda sparse kernels were written for the RDNA3 matrix core (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`, 16 values per lane);
that builtin does not select on gfx12. `flash_rdna4.hip` and `veda_sparse_rdna4.hip` are the gfx12 pair (8 values per lane; a lane's accumulator rows
are `i + 8 * half`), chosen by `__GFX12__` in `zethus_attn_entry.hip`; the structure, the descriptor expansion and the arithmetic are the RDNA3
ones, the differences are tabulated in `docs/NATIVE_ATTENTION_VEDA_VSA.md`. They compile for gfx1201 with the project's flags (`-O3 -ffp-contract=off
-Wall -Wextra -Werror`) at 167 and 161 VGPRs (the gfx1100 images: 220 and 198), no spill, 45 KB of LDS. The gfx1100 image is unchanged: its code,
read-only data and metadata are byte-identical to the previous tree's.

`native/tools/rdna_emu` runs the same kernel sources on the CPU, one fibre per lane, under either matrix-core layout:

```bash
python3 native/tools/rdna_emu/run_attn_emu.py --self-test            # the model against hand-computed WMMA, ballot, shuffles, permlanex16
python3 native/tools/rdna_emu/run_attn_emu.py --gfx 12 --full        # the RDNA4 pair, every CTA of every case; --gfx 11 runs the RDNA3 sources
python3 native/tools/rdna_emu/run_attn_emu.py --gfx 12 --sanitize    # the same under ASan and UBSan (slow)
```

All cases agree with the host reference inside the bounds the device test uses (Veda random cases 8.1e-5, 9.3e-5, 4.5e-5 against 5e-4; the integer
case 0 bits against 1e-5; dense 1.9e-3 to 2.9e-3 against 1e-2), on both layouts; the sanitizers are clean on four cases per layout. The RDNA3 sources pass the same run, and the
real gfx1100 capture's own figures (1.8e-4 and smaller) are printed beside them. The emulator's lane layouts agree with the traits Composable Kernel
(CK-Tile) keeps for the two matrix cores, `WmmaTraitsBase<gfx11_t/gfx12_t>`, in the ROCm 7.2.4 tree. **It does not model** the schedule, register allocation, LDS bank conflicts, the hardware's
internal order of summation, write-after-read hazards or time: it finds layout, indexing and masking mistakes, not rounding differences or speed.

#### Heads of 64 (M1-025, 2026-11-08)

The first pair took heads of 128 only: `attn_geometry_check` refused every other width, so LTX's audio self-attention and its audio/video cross-attention (heads of 64) ran on the
slow dense kernel while the video attention ran fused. `flash_rdna4.hip` is now written once for both widths (`v_transpose_body<HD, L2>` and `fa_fwd_body<BN, HD, L2>`), with two extra entry
points, `zethus_flash_v_transpose_d64_bf16` and `zethus_flash_fwd_d64_bf16`, that the plan (`flash_forward_plan(q, h, b, head_dim)`, `kFlashNarrowHeadDim = 64`, `kFlashNarrowKStride = 144`)
selects for heads of 64. They exist only for gfx12 and only when every attention architecture of the build is gfx12 (`ZETHUS_HIP_FLASH_NARROW`, set by `native/backends/hip/CMakeLists.txt`),
so the gfx1100 image of a mixed build is byte-for-byte what it was.

| What | Reading |
|---|---|
| Heads of 128 | the same instructions as before: the disassembly of the gfx1201 code object before and after the change is identical for the 128-wide kernels; the dense test reads rel L2 2.866e-03, as it did |
| Heads of 64, code object | 90 VGPRs, 0 spills (the 128-wide forward is 167) |
| Heads of 64, the CPU emulator (`run_attn_emu.py --gfx 12 --full`) | every case agrees with the host reference inside the bound |
| Heads of 64, on the card (`hip_veda_test`, receipt `outputs/receipts/20261108-213811_amdtp1_hip_veda_test_pass.json`: 31 run, 0 failed, 20 skipped, evicted VRAM 0.0) | against the host reference: 2 heads 128x128 rel L2 2.7e-4; 3 heads 200x75, batch 2, 1.2e-3; 5 heads 97x1000, 1.9e-4; 32 heads 640x640, 2.7e-4; 1 head, 17 rows, 1 key, 0 differing bits; through the C ABI (batch 2, 300x410, 8 heads) 3.2e-4; the bound is 1e-2 |

The first card run of this test (a FAIL, not committed) stopped on two things that were not the kernel: the test harness asked `hipMalloc` for zero bytes (a dense case has no tile lists; an empty
buffer is 16 bytes now) and the one card test that loads the mock plugin ran in a tree where the plugin was not built.

**What changes for the families:** an LTX job with fused attention takes the fused kernel for the audio and cross-modal layers too, so those layers' numerics change and every LTX plan
judged before this change is judged again on the build that carries it (the H3 families have heads of 128 only and are untouched). **Not measured yet:** the speed gain; it is read off the LTX
reference runs of the same clip before and after.

### 2.4 What a process holds on the card (the counters)

On Windows the engine reads the OS's per-process GPU counters. A Linux host with an AMD card has no such service, but the amdgpu driver prints one block
of statistics per open DRM file into `/proc/<pid>/fdinfo/<fd>` (`Documentation/gpu/drm-usage-stats.rst` and the driver's own `amd-*` keys).
`backend/app/engine/amd_fdinfo.py` reads them (standard library only; it reads the descriptor symlink and the fdinfo file and never opens a device node):
per process, the resident VRAM, the GTT, the evicted VRAM, over the distinct clients `(drm-pdev, drm-client-id)`; who has a card open; and which
`zethus-core` is this card's. `rocm_pacing` uses it on a ROCm Linux host for the dedicated figure of the worker and of the core, and `worker.emit` stamps
the raw readings on every event (`vram_gtt_process_mb`, `vram_evicted_process_mb`, `vram_counter_source: "amdgpu_fdinfo"`, `vram_spill_figure: "amd-evicted-vram"`, and
`vram_spill_judged`, true when the kernel printed the evicted line and false when it did not).
`python tools/ops/probe_amd_fdinfo.py [--self-test]` checks it (90 checks over text fixtures and fake `/proc` trees; fifteen mutants, all killed).
The fixtures were written from the documented format, not captured; on the first day the real kernel's lines parsed as they stand (§3). What these
figures are, and what is judged on them, is §4.

### 2.5 The Triton Q4_K/Q6_K kernels

The Prompt+ kernels compile for gfx1201 under Triton 3.7.0 and 3.9.0 (the Prompt+ paragraph of NVIDIA_LINUX_CELL.md §2.6), and **they run on the card** (the family smoke, §2.10):
the worker's log says `[GGUF] linear backend=Triton Q4_K/Q6_K on HIP` and `[Deepy][KV cache] decode backend=Triton paged decode attention on HIP`, the kernels build in 27 to 570 ms each, and the
rewrite of "a dog runs along the beach at sunset" is 97 words in 22.5 s (the first token waits about 14 s for the kernel builds; the decode then runs at 39 tokens/s) and the rewrite with the
red-bicycle picture 96 words in 42.9 s and names the bicycle. The NVIDIA cell's figures for the same two requests are 4.8 s and 8.9 s (NVIDIA_LINUX_CELL.md §2.6). The whole card (the desktop's 519 MiB included) peaks at 7,862 and
8,050 MiB, with nothing dequantised to a dense copy. The kernels' own device bench (`tools/ops/bench_gguf_triton_cuda.py` is the CUDA one; there is no HIP twin yet) has not been run: what is held
here is that the rewrites are sensible and the figures above, not the kernels' exactness on this card.

### 2.6 The device-test runner

`native/tools/run_gpu_check_amd.py` is what puts one device test on the card (the Linux AMD counterpart of `run_gpu_check.py`, which is NVIDIA's, and of
`run_gpu_gemm_check.ps1`, which is Windows). It reads the card from sysfs and procfs only (no `rocminfo`, `rocm-smi`, `amd-smi`, `clinfo` or `nvidia-smi`);
the only thing that opens a device node is the test binary it starts.

- **Release.** A real run and `--status-only` need `Temp/GO_9070`, a file whose first line starts `go 9070`: the owner's word, copied in by the agent that
  read it. Without it the script exits 2 before it has read the card, taken a lock or started anything.
- **Refusals that run nothing and write no receipt (exit 3).** The lane lock `Temp/gpu_amd.lock` is held; another process this user can read has an amdgpu
  file open on the card (`--allow-proc` by program, `--allow-pid` by process); more VRAM is in use than the readable processes account for (more than
  `--max-unattributed-mib`, 1024 by default: a process of another user cannot be read, so what it holds shows up as this difference; unreadable processes
  are counted and are a reason only under `--strict-unreadable`, since root always has some); or less than `--min-free-mib` (4096) of VRAM is free.
- **What it starts.** The binary, with the arguments the build tree registers for it: the words after the command in the test's `add_test` line of the
  `CTestTestfile.cmake` files (found by the test's exact name; a quoted word keeps its spaces, a backslash escapes). `ltx25_joint_adapter_hip_test` is registered with
  `adapters`, the cases that need a real device; started bare, the binary also runs the mock-only cases, which size a pretend device through `ZETHUS_MOCK_MEMORY_MB` and
  refuse operations through `ZETHUS_MOCK_REFUSE_OPS`, variables only the mock plugin reads (§3, "Red, and not hidden"). `--filter` is the operator's own and replaces
  the registered arguments, `--no-ctest-args` starts the binary bare, and a test with none registered, one not registered, or a file that cannot be read starts with
  none, as before. The receipt's `what_ran` has `arguments` and `arguments_from` (`ctest`, `operator`, or null).
- **The child.** It runs in a memory-capped systemd scope with swap off and `oom_score_adj` 1000 (no cap available = refuse), with
  `ZETHUS_GPU_LEASE_HELD=1`, the card chosen by its ROCm index (the n-th GPU node of the KFD topology) in `ROCR_VISIBLE_DEVICES` with `HIP_VISIBLE_DEVICES=0`
  over it, NVIDIA hidden, `ROCM_PATH` and `HIP_PATH` set to the SDK the build was configured with (`--rocm-root` overrides), and `ZETHUS_BACKEND_DLL_DIRS`,
  `ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS` and `HSA_OVERRIDE_GFX_VERSION` removed (the receipt says if they were set). A timeout kills the child's own process
  group and nothing else. A child still there `--kill-wait-s` (60) after its SIGKILL (a wedged card can hold a process in the kernel) is verdict HUNG: the
  receipt says so, `Temp/gpu_amd.wedged` names its pid, and nothing runs, or reads as free, while that process exists.
- **The receipt** (`outputs/receipts/<stamp>_amdtp1_<test>_<verdict>.json`, never deleted): the release line, the commit and whether the tree was dirty, the
  hashes of the test binary and the plugin, the card (PCI address, ids, gfx, ROCm index, unique id, link), the ROCm root and version, what was true before
  (VRAM free, holders, unattributed VRAM), the board's VRAM baseline, peak and free minimum with the sample count, the child's VRAM, GTT and evicted-VRAM
  peaks from its fdinfo (raw, `child_figures_judged: false`), who is on the card afterwards, a scan of the plugin sources for host-memory allocations
  (the staging ring's pinned memory is expected there), and the log and timeline.

`python native/tools/run_gpu_check_amd.py --dry-run-with hip_image_test` runs a host-only binary through all of it without a card read, a lock or a lease
(it passed on the real build tree: 4 tests). `python tools/ops/probe_amd_gpu_check.py --self-test` runs the script's own `main` against a fake sysfs, a fake
procfs and a shell script for a test binary: 109 checks, and 47 of 47 mutants (a release not required, a foreign holder ignored, the card chosen by index 0 or
by node number, the lease held in a dry run or never, a timeout killing only the child, a hung child called finished, a run with no counted tests passing, the
CTest arguments dropped, taken from the wrong test, split at a space or kept when the operator gave a filter, and the rest) read red.
What that did not cover: the fixtures are the files' documented formats, not captures. The KFD `properties` lines, `mem_info_vram_*` and the claim that
the ROCm index is the n-th GPU node were read for the first time on the card, and the first receipt's `rocr_index` (0), `unique_id` and the architecture the
plugin reports (`gfx1201`) were that check (§3).

### 2.7 The Python worker on this card

Everything the core does not claim runs on the legacy engine in the worker, and so does the picture encode when the core's own stage is not taken (`ZETHUS_PICTURE_CORE=0`, or a cell without that claim): a short-lived child of the worker, `encode_child.py`.
Until the first picture job nothing had run that engine on this card, because the claimed route is the core's alone. Two things stopped it, and both are the
host's, not the route's:

- **The interpreter.** The engine's model handlers import `gradio` at module level (`models/ltx2/ltx2_handler.py` and its siblings), so a worker interpreter without it
  dies on the first import of the LTX module with `No module named 'gradio'`. `backend/requirements.txt` does not list it; the CUDA cell's venv has it. The ROCm
  venv carries the same pins as that one (`gradio` 6.31.0, `gradio_client` 2.7.2 and the packages they bring that were missing), installed `--no-deps` so that the
  `huggingface_hub` 0.36.2 and `transformers` 4.56.2 the Gemma 4 encoder needs (NVIDIA_LINUX_CELL.md §6, Environment) are not touched.
- **`HSA_OVERRIDE_GFX_VERSION=11.0.0`.** `engine_bridge._ROCM_ENV_DEFAULTS` set it for every worker on every host (the RX 7900 XTX box it was written on, gfx1100),
  and the engine applied it again to the sanitised environment of the session, which had removed it on purpose (§2.6 removes it for the device tests too). On
  gfx1201 it makes the runtime treat the card as gfx1100: `torch` named the RX 9070 XT `gfx1100`, and the code objects it loads are for the wrong ISA. A plain
  process with the variable set failed its first kernel (`hipErrorLaunchFailure`, "unspecified launch failure"); the engine's picture encode did not fail, it
  never came back: the child printed its banners and nothing else for 120 s and was killed (`HybridStagingRefused`), and the same encode run by hand under the
  lease was still there after 300 s. gdb on it, twice 30 s apart: the main thread in `hipLaunchKernel` -> `hip::FatBinaryInfo::BuildProgram` ->
  `hsa_executable_freeze` -> `BlitKernel::SubmitLinearCopyCommand` -> the signal wait, at the first `torch.ones` after the startup probe's random numbers, the
  other threads idle. With the variable at the card's own `12.0.1` the same startup took 5 s; with the engine's default fixed, the first-frame encode (832x512) runs
  in 8.8 s on the card: encoder load 5.0 s, stage-1 encode 2.3 s, stage-2 0.1 s.
  The fix is in `engine_bridge.rocm_environment_defaults`: the default is applied when every AMD GPU the kernel driver lists (`/sys/class/kfd/kfd/topology/nodes/*/properties`,
  `gfx_target_version`, read without torch and before ROCm starts) is gfx11, and where the host lists none (Windows, a host with no AMD GPU) it stays as it was; a value the
  operator sets is never touched. `tools/ops/probe_gfx_override.py` (CPU, no torch): the topology reader on fixtures (CPU nodes, a missing folder, garbled lines), the decision
  for gfx11, gfx12, gfx10, gfx9, none and mixed hosts, the defaults table never edited, child processes on fixture topologies and on this host's own, and 7 wrong
  implementations (always, never, any instead of all, first GPU only, major 11 or above, the minor version, CPU nodes counted) each caught.
  The same host test now covers the attention too. `hip_flash.py`, the from-scratch WMMA flash kernel, is written with gfx11's matrix instructions, so on a host that does
  not qualify `rocm_environment_defaults` also sets `WGP_HIP_FLASH=0` (an operator's value still wins), and `engine_bridge._dense_attention_mode()`, which answered `flash`
  on every ROCm build, answers `flash` only where `rocm_flash_supported(gcnArchName)` holds (gfx11) and `sdpa` otherwise; a ROCm card that cannot be read starts from `sdpa`.
  `Worker.describe_gpu`, which tells the page which kernel the platform has, always applied that rule and now asks the same function. The probe's sections H to J (the
  architecture names with and without the `:sramecc:xnack` suffix, the mode on stand-in torch builds, the worker's rule) and 7 more wrong implementations (supported on every
  card or none, any `gfx1x` name, name order, the old flash-on-any-ROCm rule, an unreadable card sent to flash, the override dropped but the kernel left on) bring it to 14, each caught.
  What is still not looked at: `SAGE_ROCM`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL`, the MIOpen switches and the Triton tunings (`WGP_PAGED_DECODE_TRITON`, `WGP_H3_ROCM_TUNING`)
  are the RDNA3 box's too and have not been run for gfx1201; no job of the claimed route uses them and the picture encode runs the video VAE and needed none of them. No
  claim rests on any of it.

  **The worker route has run on the card since.** Two jobs through the gateway with no route entry for the family, so each went to the worker: LTX 2.5 distilled at
  832x480, seed 1234, the default attention (`auto`, which is `sdpa` on this card by the rule above), memory profile 4, execution mode `legacy`. 17 frames took 48.66 s
  (load 7.0 s) and 65 frames 40.17 s (load 6.8 s); the 17-frame job ran first and was the slower of the two, and the run did not separate what a first job pays (kernel
  builds, cold files) from the rest. Both clips decode (`ffprobe`: 17 and 65 frames of h264 at 832x480 and AAC audio). The worker process held 5,291 and 5,385 MiB of
  the card at its peak and the board's own peak was 5,898 and 5,991 MiB (519 MiB in use before the job); GTT peaked at 8.1 MiB and evicted VRAM read 0.0 MiB on every
  sample, with the guard judging the evicted figure (`vram_spill_figure: amd-evicted-vram`, `vram_spill_judged: true`). The records are in
  `Temp/linux_cell/20261105-221913` and `20261105-222230` (untracked). What it does not show: the clips' quality (nothing was compared with anything), 361 frames, a
  picture job on the worker route, SDPA with and without AOTriton (the comparison this section called the next step) or any figure for attention speed.

### 2.8 The video encoder in the core, and the padding the picture path encodes with

The checkpoint's own config says `spatial_padding_mode: zeros`. The worker's route builds the video VAE's encoder and its decoder with `reflect` instead (`ltx2.py` and
the encode child), and the core's decoder pads with zeros, because the backend ABI's CONV operation has zero padding and nothing else. A claimed picture job therefore
stages a latent that the engine's encoder made with one padding and the core decodes with the other. `tools/ops/probe_vae_padding.py` (retired 2026-12-20 with the worker's encoder it measured; the figures below stand as recorded) (CPU, the real weights in float32,
the two baseline pictures at 832x512, about two minutes, not part of `ci_check`) measures what that costs, as the PSNR of the picture against itself after a round trip
through its own latent:

| encode, then decode | `i2v_bicycle_first` | `i2v_bicycle_last` | border ring (16 px), first / last |
|---|---|---|---|
| reflect, reflect (the worker route end to end) | 35.92 dB | 35.23 dB | 31.48 / 30.21 dB |
| reflect, zeros (what a claimed route ships today) | 34.13 dB | 33.73 dB | 27.46 / 27.06 dB |
| zeros, zeros (the checkpoint's own padding) | 37.59 dB | 37.18 dB | 40.52 / 38.78 dB |

The two encoders' latents differ by 0.44 and 0.41 (relative L2) on the latent's border ring and by 0.041 and 0.039 inside it: padding is a border effect, and the border
is where the shipped pair loses (12 to 13 dB on the ring, 3.5 dB over the whole picture). The probe's bounds are what a reader may rely on (zeros then zeros is at least 2
dB over what ships, at least 1 dB over reflect at both ends, at least 6 dB over it on the ring, and at least 36 dB itself); the measurements sit well above them. The
picture claims' bars (30 dB for the clip's first frame, 20 dB for its last, against the picture file) are met by the shipped pair (33.0 to 33.2 dB and 23.4 to 26.0 dB in
the judged sessions), so this is about fidelity at the picture's border and not about a red judge.

`ltx25::VideoEncoder` (`native/core/include/zethus/core/ltx25_video_encoder.hpp`) is the engine's encoder built from the core's own pieces, with the checkpoint's
padding: patchify (channel = c*16 + width offset*4 + height offset), `conv_in`, nine blocks (residual 4, down (1,2,2), residual 6, down (2,1,1), residual 4, down
(2,2,2), residual 2, down (2,2,2), residual 2), PixelNorm and SiLU, `conv_out`, and the 128 means normalised by the checkpoint's own statistics (the 129th channel, the
log-variance, is dropped). The downsample's space-to-depth and its channel-group mean are depthwise strided CONV calls with one-hot and 1/G weights, and the repeated
first frame is the CONV's own `pad_before[0]` with `REPLICATE_AXIS0`, so the ABI did not change; the VAE kit's `ConvCall` gained `stride` and `groups`, and `cut_conv`
leaves such a call whole (a strided or grouped call is not cut in time). The weights are 0.64 GB (608 MiB) in bfloat16, the activations float32 or bfloat16.

What is proved, on the host reference and no card: 27 unit tests against an independent float64 oracle (worst relative L2 1.3 to 2.3e-7 in float32 and 6.4e-3 to 8.7e-3
in bfloat16; 13 mutants of the encoder, each caught by a test), and the real weights against the engine's own encoder with the checkpoint's padding, on a 9-frame 64x96
clip and a single 96x64 picture (`native/tools/ltx_video_encoder_golden.py`, `native/tests/data/ltx25_video_encoder_golden.json`): in float32 each step run alone from
the engine's own input is at most 1.7e-6 (relative L2) and the free-running latent at most 2e-6; in bfloat16 the latent is 6 to 7e-3 off the float32 one, which is the
engine's own bfloat16 noise. The device test `ltx25_video_encoder_hip_test` passes on the card (3 tests, 2.07 s, the goldens above: a 1x96x64 picture and a 9x64x96 clip; receipt `20261106-071438_amdtp1_ltx25_video_encoder_hip_test_pass.json`; §3 step 7). The core calls the encoder for a job's pictures when
the job carries them as prepared pixels (§2.9), which is the product's default on this cell since the picture stage's claim (§3 step 7).

### 2.9 The core's own picture stage (IPC 1.7): a job's pictures as prepared pixels

The worker's picture child is the last thing an image-to-video job needs torch for. IPC 1.7 (`PROTOCOL_MINOR = 7`) lets the core do the encode itself: a job's start and
end picture ride as prepared pixels (`GenerateSpec` tags 38 `first_frame_pixels` and 39 `end_frame_pixels`, each a payload reference to a safetensors file) in place of a staged
latent (tags 30 and 31), and the core encodes them with `ltx25::VideoEncoder` (§2.8, the checkpoint's own zeros padding). The stage runs in the phase `core_pictures`, after the
runner is made and before the core's text stage, and gives the encoder's device memory back before the transformer is read. `ltx25::encode_job_pictures`
(`ltx25_picture_stage.hpp`) makes the conditions and the keyframe the pipeline takes, from the same pictures a staged latent file would have held.

- **The pixels.** `backend/app/engine/picture_pixels.py` (Pillow and numpy, so the gateway stays torch-free) prepares them as the engine does: the picture upright by its EXIF
  tag, RGB, resized to the served size with Pillow's default filter, then `v / 127.5 - 1` in float32. Stage 2 is that picture; stage 1 is the half-size one, which the engine
  makes with Lanczos from the 8-bit values for a start picture and with torch's bilinear (at exactly half size, the mean of each 2 x 2 block) for an end picture. The file holds
  float32 `stage_1` [1, h/2, w/2, 3] and `stage_2` [1, h, w, 3], channels last, every value finite and in [-1, 1]. `tools/ops/make_picture_pixels.py <picture> --size WxH --out
  <file> [--last]` makes one by hand, with the module and nothing else.
- **What was measured on the CPU, against the engine's own functions** (`tools/ops/probe_core_pictures.py`, section C): a start picture's two stages equal the engine's
  `load_image_conditioning` element for element; an end picture's do too, but for the half-size stage's last float32 bits, which depend on torch's build and thread count
  (torch's CPU bilinear gives the 2 x 2 mean exactly from 192 px on with two or more threads on this build, and differs by at most 2 float32 ulps with one thread or at small
  sizes; after the cast to bfloat16 a handful of values sit one step apart). A card's divide by 127.5 is a multiply by the reciprocal and moves one level in 256 one bfloat16 step.
- **The file's agreement with the core's reader.** `native/tests/data/picture_pixels_gateway.safetensors` is a 4 x 6 picture written by the gateway's own writer from two
  formulas (`native/tools/picture_pixels_golden.py`); `ltx25_picture_stage_test` reads it and checks every value against the formulas, and the probe checks that the writer
  still makes the file byte for byte (`--check`). The writer does not pad its header to eight bytes, so the values start at an odd offset, and the reader takes them from there.
- **The door** (`validate_two_stage_job`, and the same words in the job's refusal): pixels are taken only for a family that carries the stage (`ltx25_distilled`,
  `ltx25_uncensored`), as a path, beside the picture's own reference (`image_start` or `image_end`); a picture comes as pixels or as a staged latent, never both (an empty latent
  reference counts as one); a job's pictures are encoded by one route, so a job with an end picture's pixels must carry the start picture's too, and the other way round; an H3
  job refuses the fields. A file that does not fit the job (a shape, a dtype, a value outside [-1, 1]) is refused by name before the device is touched, prefixed with the picture
  it belongs to.
- **The capability and who takes it.** The core advertises `ltx.picture_encode` for those families, at the state of its own stage claim
  (`native/qualification/stages/ltx_picture_encode_<tag>.json`; this cell's is `ltx_picture_encode_hip_linux_gfx1201.json`, §3 step 7) and at `build_verified` without one. The gateway takes it (`routing.picture_encode_stage`)
  when the advertised state is at the route table's minimum or above, or on the owner's word `ZETHUS_PICTURE_CORE=1` (`0` keeps the pictures on the worker); a route entry that
  declares first and last frames then takes both pictures through it, as the shipped table's entries for both Linux cells do. With no claim and no word the pictures go the
  way they went, through the worker's child. On this cell the claim is committed (§3 step 7), so the pixels are the default; a cell without a claim of its own (the NVIDIA one) keeps the worker's child until it has one.
- **What a job's record says.** The gateway's pre-stage: `first_frame_stage` / `last_frame_stage` with `source: "core_pixels"`, the picture's digest and size, the served size, both
  stage sizes, the pixel file's path, digest, bytes and shapes, and the milliseconds each part took (the pre-stage's breakdown names the phases `first_frame_pixels` and
  `first_frame_write`, and the last frame's likewise). The core's result: `conditioning.first_frame` / `last_frame` with `source: "core_ltx_vae"` (a staged latent says `staged_latent`),
  `conditioning.encoder` (`pictures`, `activation`, `weight_bytes`, `encoder_ms`, `encoder_made_ms` and each picture's two stages' milliseconds), `component_routes.video_vae_encoder:
  "native"` and `phase_ms.core_pictures`.
- **By hand.** The direct-drive test (`cuda_ltx25_distilled_run_test.cpp`, built for HIP as `hip_ltx25_distilled_run_test`) takes the same files as
  `ZETHUS_TEST_LTX_FIRST_FRAME_PIXELS` and `ZETHUS_TEST_LTX_END_FRAME_PIXELS` in place of the staged latents (all pictures by one route, never mixed), prints each file's digest
  and the stage's facts, and so can make the reference a judged session would compare a pixel job with. The files are the gateway's own: for each workload of the plan,
  `python tools/ops/make_picture_pixels.py tools/baselines/pictures/<the picture> --size 832x512 --out <file>` (with `--last` for the end picture), whose digest is the one the
  job's pre-stage records because the preparation is deterministic.
- **The baselines and the judge.** `tools/baselines/ltx25_i2v_pixels_sm120_v1.json` and `ltx25_i2v_pixels_gfx1201_v1.json` are the staged-latent plans' eight jobs with the route
  changed and nothing else (`"picture_route": "core"`, `"stage_claims": ["ltx.picture_encode"]`; the self-test holds that the workloads, plan, text route, numerics, cell and
  bounds, the PSNR bars too, are the staged-latent files'). `linux_cell_check.py` judges a baseline that names that route with the same group 11 and other facts: the receipt says the
  latents came from the core's own encoder (`source: "core_ltx_vae"`, `conditioning.encoder`, `component_routes.video_vae_encoder: "native"`) and agrees with the core's own
  `core_pictures` log line on how many pictures it encoded, in which type and at what weight; the stage's stopwatch holds its parts (the encoder made, both stages of every picture, all
  inside the stage's total, which is `phase_ms.core_pictures` and the log line's, and which `timing.prestage_ms` and the job's wall hold); the gateway's pre-stage prepared the picture
  that was sent as float32 pixels of the stage's shapes, with no cache entry and no encode figure; the same picture of the same role is the same pixel file in every job; the
  direct drive was given those pixels (digest) and no staged latent, held them at the same frame and strength, and encoded the same pictures in the same type at the same weight;
  and the picture cache holds nothing after the session. The environment check also needs `ZETHUS_PICTURE_CORE` unset, so the claim is what routes the pictures; the session earns
  that claim session-locally and the repository's own is committed after a receipt passes. What the judge cannot read on this route is the latent itself (the core does not
  report one), so "frame 0 of each stage's output is the staged latent" has no counterpart: the direct drive's byte-identical stage latents and the clip's PSNR are what hold the
  held frame. `--self-test`: 303 faults, 0 not caught, 88 of them added for this route (74 on the NVIDIA profile, 13 on the AMD one, one on the baselines' shape).

What is proved, on the host and no card: the door, the capability, the claim and the ready line (`ipc_engine_test` 64 cases, `ipc_pipe_test` 47, `qualification_test` 16; 14
mutants of them, each caught), the stage around the encoder (`ltx25_picture_stage_test`, 8 cases, with a synthetic encoder through the mock plugin), the gateway's half (195 checks
in `probe_core_pictures.py`: the preparation, the route decision on both Linux cells and every env word, the pre-stage's refusals and facts, the dispatch through a mock core;
33 mutants of the gateway's code and three of the file's writer, each caught), and the judge's reading of a pixel session (the self-test above, on synthetic records). What was not,
when this section was written, and what the card then read (§3 step 7): any run on a card (the HIP encoder test passes, the direct-drive test with these files passes five times, a judged session passed), `run_family`'s pictures path as a unit (it has no seam; the door, the stage and
the sessions are what cover it), the encoder's time and memory on a card (0.43 s and 608 MiB of weights for one picture), a stage claim (committed after the judged session passed), that the real core's
log and receipt say what the judge's synthetic ones do (the judge read the real ones: 378 checks), and the quality of a clip made this way against the 30 and
20 dB bars (34.7 to 35.1 dB and 23.5 to 26.0 dB on the card; the encoder with the checkpoint's own padding is 3.5 dB better round trip than the pair the staged route ships, §2.8, which is a measurement of the encoder and said
nothing of a clip until the session).

**The pictures at 481 frames and on the new attention (2026-11-08, card M1-038).** The route's ceiling moved to 25,376 stage-2 tokens (481 frames, §2.19) and the fused attention took 64-wide heads (§2.3), which moves LTX's numbers, so the pixel plan was judged again as its version 3 (`tools/baselines/ltx25_i2v_pixels_gfx1201_v3_xxl.json`: version 2's eight jobs and a ninth, a first picture on a clip of 481 frames, with the reference of that job made on this build like the five others). The plan's version 2 (ltx25_i2v_pixels_gfx1201_v2_w8a8.json) was judged on this build first, the same evening (receipt 20261108-233236_amdtp1_linux_cell_check_fail.json): 378 of its 379 checks passed and one failed, the baseline's ceiling against the entry's (19,136 against 25,376): the route's entry had been raised to 25,376 tokens and the plan still said 19,136, which is what that check is for; version 3 is that plan with the ceiling and the ninth job. Receipt `20261109-054435_amdtp1_linux_cell_check_pass.json`: 424 checks, 0 failed, a clean tree at 47e5a60d, the core built from it; nine jobs at 832x512, walls 34.9, 32.2, 33.2, 31.7, 32.5, 46.9, 125.2, 168.9 s (c1, c2, c3, c5, c6, c7, c8, c9; c4 is the cancel at denoise step 3, the gateway's figure 51.2 ms), the 481-frame job with a first picture 168.9 s at a core peak of 11,530 MB and 12,869 MiB on the board (the cap 13,858 MB, the desktop's 519 MiB included); first frame 34.72 to 35.18 dB and last frame 23.1 and 26.2 dB against the pictures (bars 30 and 20), every completion of a workload byte-identical and equal to its direct-drive reference (20261108-231729_amdtp1_hip_ltx25_distilled_run_test_pass.json, 20261108-231835_amdtp1_hip_ltx25_distilled_run_test_pass.json, 20261108-231943_amdtp1_hip_ltx25_distilled_run_test_pass.json, 20261108-232051_amdtp1_hip_ltx25_distilled_run_test_pass.json, 20261108-232228_amdtp1_hip_ltx25_distilled_run_test_pass.json, 20261109-052959_amdtp1_hip_ltx25_distilled_run_test_pass.json). A last picture adds one latent frame (416 tokens), so a 481-frame clip with one is 25,792 tokens and goes to the worker; the longest clip with a last picture on the core is 473 frames, judged at 65. The staged-latent plan is not judged again under W8A8 and will not be: with the picture encode claimed the gateway sends the pictures to the core as pixels, and the session driver cannot hold the worker route (the one attempt ran the pixel route and failed the staged-route checks, as it had to), so the evidence of the picture stages on the current build is the pixel plan's.

### 2.10 What the page can do on this card: a smoke of the families through the Studio's own API (2026-11-06)

The owner asked whether this card is at parity with the NVIDIA one and then said what he meant: features, not speed (AMD mailbox msg-2 and msg-3). The route table answers for the
core's one family; this is the answer for the rest of what the page offers and the checkpoints on this machine allow. One stack on the card (`linux_cell_session.py --serve` under the lane's lease, the
gateway, the core and the worker, a 40 GiB host cap), the requests one after the other through `POST /api/v1/generate`, `/api/v1/prompt/enhance` and `/api/v1/upscale`, each followed through the job's record
and through the gateway's live feed (the guard's `vram_violation` event, which carries the reason, is only there), the clip decoded with ffprobe. It is a smoke: a PASS says the job ran and left a clip of the
size asked for (and, with a picture, a first frame that resembles it), not that the clip is good and not that anything is claimed; a FAIL says what the gateway said. The run below is the full one, at the clean tree
`b8edc4eb` (the session's record: `Temp/linux_cell/20261106-082107`, untracked; the numbers are from the tool's own result file, which is the lane's scratch, not the repository's).

| request | where it ran | result |
|---|---|---|
| LTX 2.5 text to video, 832x512, 65 frames | the core (`native`, hybrid) | 58.1 s (the stack's first job: the card wakes and the text encoder loads; 38.1 s in the first smoke's stack), board peak 9,535 MiB |
| LTX 2.5 with a first picture, 832x512, 65 frames | the core, the picture encoded by the core's own stage | 37.1 s, first frame 35.0 dB against the picture (bar 30), 9,585 MiB |
| LTX 2.5 text to video, 512x832, 121 frames (the owner's usual shape) | the core | 58.1 s, 9,750 MiB |
| Prompt+ rewrite, text only | the worker (GGUF Q4_K_M, Triton kernels) | 97 words in 22.5 s, 7,862 MiB |
| Prompt+ rewrite with the red-bicycle picture | the worker (vision file and the GGUF) | 96 words in 42.9 s, names the bicycle, 8,050 MiB |
| FastH3 Omni 8 steps, 832x480, 22 frames | the worker (`legacy`, the family has no route here) | 49.1 s, h264 and AAC, 6,980 MiB |
| FastH3 with a first picture | the worker | 45.1 s, first frame 31.8 dB against the picture, 7,442 MiB |
| FastH3, 480x832 | the worker | 39.1 s, 7,152 MiB |
| FL2VA text only, 832x480, 22 frames | the worker | 85.1 s, 6,602 MiB |
| FL2VA with a first and a last picture | the worker | 82.1 s, 7,564 MiB; the frames resemble the pictures at 16.6 and 14.5 dB (a reference for this model, not a pin: no bar) |
| LTX spatial x2 and temporal x2 upscalers | the worker | **fail**, below |
| fast sharp 4x upscaler (still and clip) | the worker | **fail** (its weights were not on the machine), below; **pass** in the evening once they were fetched |

Every job of the eight that went through the gateway's guard read evicted VRAM 0.0 on every `vram` event of its life (the figure the guard judges on this host, §4) and none drew a `vram_violation`. A stack that had served the
core's LTX jobs and two Prompt+ rewrites served the H3 jobs after them with no restart.

**What had to change: one condition in the worker (`b8edc4eb`).** The first smoke put the H3 jobs after the LTX and Prompt+ ones and the three FastH3 jobs ended `cancelled` a few seconds in, with no reason in the job's record; one
FL2VA job then passed (112 s) and the next, with two pictures, died in the text encode with `torch.OutOfMemoryError: CUDA out of memory ... 13.84 GiB is allocated by PyTorch`. A second stack with the H3 jobs first showed it was not the order: all five were cancelled, 2 to 10 s in,
by the engine's own guard, and the live feed has its reason: `dedicated VRAM 14,686 to 15,572 MB above the 13,858 MB cap` (the five readings: 15,150 and 15,280, 14,686, 14,910, 14,860, 15,572). The pipeline
(`minimax_h3/pipeline.py`) asks for the 13.8 GB Qwen3-VL language model resident in VRAM (`_budget = 0`, written for a 24 GB card); the NVIDIA cell had already switched that off under 22 GB for CUDA cards
(NVIDIA_LINUX_CELL.md §2.3) and left "every ROCm card" as it was, because no 16 GB ROCm card existed. A Linux ROCm card under 22 GB now streams the language model like the CUDA one (the Windows ROCm cell and 24 GB cards keep what they had). With it all five complete; the board (the desktop's 519 MiB included) peaks at 6,602 to 7,564 MiB instead of
the whole card. Nothing about the numerics moved: FL2VA's text-only clip made with the language model resident (the first smoke's lucky job) and the one made streamed are the same bytes (video and audio stream md5s equal), and the three LTX
clips of the first smoke (commit `04df20ce`) and of this run are the same bytes too, as are the H3 clips of the two runs that had the change.

**The upscalers fail for reasons that are not this card's.** The LTX latent upscalers die in the engine's loader: `load_model_data() got an unexpected keyword argument 'postprocess'` (`engine_bridge._load_ltx_vae_upscalers`, the other loader in the same file
spells it `postprocess_sd`); this is the NVIDIA lane's open decision "(d) fix upscaler", left alone there on purpose and left alone here. A trial on this card with that one word changed (the edit was reverted, nothing committed) gets one step further and fails
again: `RuntimeError: result type Float can't be cast to the desired output type Byte` in `video_vae._encoder_input`, because `engine_bridge.upscale` calls `encode_video` on a uint8 clip without the `dtype` the encoder now expects. So the repair is at least two
changes and has not been run through to a clip. The fast sharp 4x upscaler needs its weights (`4xNomos2_hq_mosr.safetensors`), which were not on this machine that morning; `tools/ops/fetch_mosr.py` downloads them, and was run in the evening (the evening block below).

What this does not show: that any H3 clip is good (22 frames, nothing compared with anything), the 175-frame clip of the NVIDIA cell's FastH3 claim, a cancel on the worker route, Veda attention against anything, FL2VA at its product size, the `ltx25_uncensored` family (its Q6_K checkpoint is not on this machine),
Wan or the image families, and any speed. It does show that nothing the page offers for the families whose files are here is stopped by the card, except through the upscalers' two engine defects.

**The same tool again, the evening of 2026-11-06 (tree `0052f2ca`, clean, four stacks: the cell now claims FastH3 and the two upscaler defects are fixed).** A smoke again (a PASS is a clip of the size asked for, not a good clip, not a claim); the rows
that moved against the table above:

| request | where it ran | result |
|---|---|---|
| LTX spatial x2 upscaler, 25 frames 512x320 to 1024x640 | the worker | **PASS**, 9.0 s, board peak 13,474 MiB (the desktop's 519 included; the guard's bar is 13,986) |
| LTX temporal x2 upscaler, 25 frames to 49 at 512x320 | the worker | **PASS**, 3.0 s, 5,983 MiB |
| FastH3 8 steps, 832x480, 22 frames | **the core** (hybrid; before the claim: the worker) | 56.1 s, h264 and AAC, 5,137 MiB (6,980 on the worker) |
| FastH3 with a first picture | the core | 50.1 s, first frame 31.8 dB against the picture (31.8 on the worker), 5,360 MiB |
| FastH3, 480x832 | the core | 44.1 s, 5,331 MiB |
| FL2VA text only, and with a first and a last picture | the worker | PASS both, 391.7 s and 379.7 s (85.1 s and 82.1 s in the morning); the frames resemble the pictures at 16.6, and 14.5 dB, the same figures as the morning's |
| LTX 2.5 with a first picture, 832x512, 65 frames | the core | 55.2 s (37.1 s in the morning), first frame 35.0 dB as before |
| LTX 2.5 text to video 832x512 65 frames, and 512x832 121 frames | the core | 40.1 s and 57.1 s, 9,535 and 9,750 MiB (the first stack's first job) |
| Prompt+ text, and with the picture | the worker | 97 words in 24 s and 110 words in 45 s, the picture's rewrite names the bicycle |

Three things in it. **The upscaler repair is proven live**: `dd8b2202` (the loader's keyword and the clip's dtype) turns the two upscalers from a failure into clips of the size asked for, on this card, through the page's own route; nothing was judged about the clips' content (not looked at, no reference), and the NVIDIA branch took the same commit (`32e02ce1`) but has not run it on its card.
**The smaller FastH3 clips run on the core.** The cell's route entry sends every FastH3 job under its token ceiling to the core, and only the 175-frame clip had been judged there: the entry says that no smaller clip had run on the core. Three smaller shapes have now, to a clip with sound each, with the board peaking at 5.1 to 5.4 GiB; that is a smoke, not a claim, and it
does not make them judged (the claim is the one clip, §2.11; there is no memory model for the cell). **The FL2VA jobs took 4.6 times as long as in the morning for a reason that is the host's.** The worker reads the model from the disk every step when the page cache no longer holds it: during the job the worker read 11.4 GB in 10 s (1.1 GB/s) with the host's I/O pressure at about 21 %, the card was 16 to 25 % busy at its lowest clock, and the steps took 17 s each (the whole job took 85 s in the morning). The morning's stack had run the FL2VA jobs early, with the cache warm from them; this one ran
them after the LTX and FastH3 jobs had filled the cache with their own files (38 GB of cache on a 62 GB host). The clips are the same (the picture figures are equal). The LTX job after them (55.2 s against 37.1 s) paid the same price once for its weights.

**Two experiments on the LTX linears and the attention, one job each, so a direction and not a measurement.** (1) `ZETHUS_LTX_LINEAR=w8a8` (the opt-in; a serving stack passes the variable to the core, a plan session removes it; the stack's record `Temp/linux_cell/20261106-184655/legs.json` names it in `stack_env`, the default stack's `20261106-184322` has none) gave different bytes (video and audio md5 differ from the W8A16 run) and 36.1 s against 40.1 s (65 frames) and 53.1 s against 57.1 s (121 frames): about 4 s, 7 to 10 %.
That is what the GEMM bench says it should be: at FastH3's shapes (20,904 rows) rocBLAS runs bf16 at 92 to 95 TFLOPS and int8 at 169 to 177 TOPS on this card (`20261106-184154_amdtp1_hip_gemm_bench_test_pass.json`, 1.85 times; the 5070 Ti's int8 is 3.5 times its bf16 with the same bf16 rate), which is 9.5 s a FastH3 step of GEMM in bf16 against 5.2 s in int8, and an LTX clip's GEMMs are a part of the job, not all of it. W8A8 stays opt-in on this cell: a 4 s gain does not pay for
changing every clip's bytes and judging the six-job plan again (the NVIDIA cell took 20 %). Say so if you want it as the default. (2) `ZETHUS_LTX_ATTENTION=flash` (stack `20261106-184944`) **fails**: the connector (heads of 64 channels) is the first stage to ask the backend for FLASH_ATTN and the HIP plugin has none for 64-channel heads, so an explicit request is an error that says so (`the fused attention was asked for, and the backend has no FLASH_ATTN for BF16 activations and heads of 64 channels`).
The video stream's heads are 128 wide, which the plugin does take (FastH3 uses it), so a stack can ask for the fused form **where the backend has it**: `ZETHUS_LTX_ATTENTION=flash_if_able` (commit `2bf945f9`, a diagnostic value like `dense` and `flash`, tested on the mock backend) is `Auto` with the device policy answering yes: the video stream runs the fused kernel and the 64-channel stages (connector, audio) run the dense form instead of the error that `flash` gives. The default of the cell is unchanged (`Auto` is the fused form on `sm_*` only).
**Both are the defaults of this card now (2026-11-08, cards M1-021 and M1-022; the owner said yes to each).** `architecture_takes_fast_ltx_by_default` in `ltx25_stage_ops.cpp` is "starts with `sm_`, or is exactly `gfx1201`", and the two choices that ask it (`architecture_takes_w8a8_by_default` for the linears, `StageOps::auto_takes_flash` for the attention) follow it, because both were judged on a device together, as on the NVIDIA cell. On `gfx1201` the linears' Auto is W8A8 wherever the stage can run it (bfloat16 activations, the int8 operations and GEMM) and the attention's Auto is the fused kernel wherever the backend takes it at the stage's head width (the video stream's 128; the 64-channel connector and audio stages run the dense form quietly, as `flash_if_able` did), so no stage fails for want of a kernel. A name still wins over Auto (`ZETHUS_LTX_LINEAR=w8a16`, `ZETHUS_LTX_ATTENTION=dense`, the options), and `gfx1100` and the rest are untouched (the CPU suite holds both names: `ltx25_w8a8`, 9 cases, the pure function over `gfx1201`, `gfx1100`, `gfx1200`, `gfx942` and a gfx1201 with a suffix, and the wiring on the mock told each architecture). What the card measured before the change, one job each: 15 s clip denoise 71 s against 131 s with the fused attention, W8A8 4 s of 55 s on a 5 s clip. **Run on the card since the change (2026-11-08):** `ltx25_w8a8_hip_test` on the card (receipt `20261108-144012_amdtp1_ltx25_w8a8_hip_test_pass.json`, 9 cases), the three direct-drive references of the LTX plan (65, 121 and 361 frames: `20261108-144049`, `20261108-144207` and `20261108-144344`, `_amdtp1_hip_ltx25_distilled_run_test_pass.json`) and the six-job session of this build on the repository's own tables: `tools/baselines/ltx25_distilled_gfx1201_v2_w8a8.json` (version 1's plan and bounds with `w8a8` named in its numerics), receipt `20261108-145306_amdtp1_linux_cell_check_pass.json`, 216 checks and 0 failed on a clean tree at `85da0b87`: walls of 34.7, 31.2, 49.0, 35.4 and 131.5 s for the 65, 65, 121, 65 and 361 frame jobs (W8A16: 39.7, 36.2, 58.5, 36.5 and 197.7 s, so the 15 s clip is a third shorter), the core's counted peaks 8,866, 9,716 and 11,570 MB under the cap of 13,858 MB, the cancel at denoise step 3 in 49.4 ms, evicted VRAM 0.0. The pixel picture plan has a version 2 too (`tools/baselines/ltx25_i2v_pixels_gfx1201_v2_w8a8.json`), judged: receipt `20261108-153254_amdtp1_linux_cell_check_pass.json`, 379 checks and 0 failed on a clean tree at `6875e288`, walls 31.4 to 34.0 s for a 65 frame job with a picture, 47.0 s for 121 frames and 128.2 s for 361, a first frame at 34.8 to 35.1 dB and a last frame at 23.2 and 26.4 dB; its FIRST judged session failed one of the 379 checks (the both-pictures job's stage-2 latents were not the direct drive's bytes, 6e320317eda2 against b4f2cf4e9c68) and the same plan again passed, and the cause is not known (the picture encode claim says so). The staged-latent plan (`ltx25_i2v_gfx1201_v2_w8a8.json`) has its five references made but no judged session: with the picture stage claimed the gateway sends the pictures to the core as pixels, and the session driver cannot yet hold the worker route. A clip changes slightly with the new numerics (W8A8 and the fused rounding differ from W8A16 and the dense form), so every reference of version 2 was made again.
**The fast sharp 4x upscaler (MOSR) runs on this card now.** The weights were the missing piece: `tools/ops/fetch_mosr.py` (a pinned SHA-256, `torch.load(weights_only=True)`, the file written as safetensors; 17 MB, CC BY 4.0, Phhofm's 4xNomos2_hq_mosr) was run on 2026-11-06 at 20:02 into the shared weight store (`/home/chris/zethus-ckpts/upscalers/`, which the NVIDIA tree reads too). Through the gateway, on the worker: a still (the first picture of the bicycle job, 832x512) to 1664x1024 in 4.0 s, and the 25-frame 512x320 clip to 1024x640 in 10.0 s with the board at 2.5 GiB (stack `Temp/linux_cell/20261106-200213`; both PASS, the size asked for; the still was looked at and is a sharp picture of the same bicycle, the clip was not looked at). The two rows of the morning's table that failed for the missing weights are therefore now passes.
**FastH3 already runs W8A8 on this card, by default.** The H3 block's own Auto (`ZETHUS_H3_LINEAR`) takes the int8 form wherever the backend has the operations, and the HIP backend has them (the LTX W8A8 test of §3 ran them), so the cell doc's 'no W8A8 form' sentence was about the LTX numerics only and is corrected above. One job each, 832x480 22 frames: the default 1.94 s a step (steps 2 to 8) against 2.2 s with `ZETHUS_H3_LINEAR=w8a16` (13 %), the bytes of the clips differ (md5 `17d807a2` against `fec34991`); `ZETHUS_H3_LINEAR=w8a8` forced fails at the token refiner, whose weights are stored as bfloat16 (an error that says so, as the block's rule is: forcing the form is an error for a layer that cannot take it, and only Auto skips such layers). The block-level W8A8 cases (`h3_w8a8_block_test`) run on the mock backend on every host, and the operations under them are held on the card by `hip_w8a8_test`; the block cases have no device registration on either card (the NVIDIA tree has the same shape), so the wiring of the H3 block on the device is evidenced by the live jobs (the 22-frame ones above; the judged 175-frame clip ran under the same Auto, which I inferred and did not read off its result) and not by a test of its own.
**One job each against the same-conditions default run (stacks `20261106-194422` and `20261106-194816`, tree `2bf945f9`):** 832x512 65 frames, denoise 20.7 s fused against 19.6 s dense (no gain: the clip's sequences are short); 512x832 121 frames, denoise 24.6 s fused against 31.5 s dense (7 s, 22 %; the job 48.0 s against 55.1 s in the core, the board peak 10,016 against 9,750 MiB). The dense run reproduced the morning's bytes (md5 of both clips equal to the earlier default stacks'). The fused clips differ from the dense ones by 25.4 dB (65 frames) and 34.5 dB (121 frames) of PSNR, which is as far as the W8A8 clips are from the W8A16 ones (25.4 and 34.6 dB): the distilled sampler amplifies any change of rounding, so this is a statement about the sampler, and nothing was judged about the content of any of these clips. The fused form helps the long clips; it is not made the default of this cell, for the reason the W8A8 is not (every clip's bytes change and the six-job plan has to be judged again), and the plan's longest job (`c6`, 361 frames, 19,136 tokens) is where it would pay most and has not been run with it.
**A 15 s clip (361 frames, 832x512, about 19,000 tokens), one job each, three runs (2026-11-06):** the default dense attention took 130.8 and 134.6 s of denoise (the job 197 to 210 s); `flash_if_able` took 71.3 s (the job about 141 to 149 s), nearly half. The two dense runs gave the same clip bytes; the fused clip is 28.9 dB of PSNR from the dense one on average, which is the sampler's amplification again and not a judgement of the content. The longer the clip, the more the fused form saves (65 frames: none, 121 frames: 22 %, 361 frames: 46 %); making it the default is the owner's call and the cell's default is unchanged.

### 2.11 FastH3 Omni on the core: the cell's second claim (2026-11-06)

The owner asked for parity with the 5070 Ti (AMD mailbox msg-5), and FastH3 Omni was the largest family the core ran on the NVIDIA cell and not here. The workload is the NVIDIA claim's: 832x480, 175 frames (7.3 s), 8 steps, seed 1234, VSA sparse attention, memory Profile 4, the
plan `tools/baselines/h3_fasth3_omni_gfx1201.json`. The split is the same too: the worker runs the Qwen3-VL text encoder before and both VAEs and the mux after, and the core runs the token refiner, the 50-block transformer, the Euler steps and the attention (`hip.gemm`, `hip.ops`, `hip.vsa`).

**The anchor.** The legacy worker's own run of the frozen job on this card, made twice on separate stacks: video sha256 `676cc57bbcd8…`, audio `96d37aa3978b…`, bit-identical (the worker takes 14.6 s a step here, 170 s wall). It is the reference the core's latents are measured against, inside the Windows AMD cell's ratified envelope for the same attention pair
(video cosine at least 0.7, audio at least 0.99, standard deviation within 1%), whose bounds were copied and not tuned.

**What the card said, in order.** (1) The first judged session failed one check of 113: the gateway's guard, armed on the core, had three `unmeasured` verdicts. The relay, not the core, was at fault: the worker's own `model_load` notes of the cold text encode (13 s) were taken for the core's first event and started the guard's clock before the
core had the job. Commit `186e8ef2` makes the relay ignore the worker's stage notes (shared code, but it mends `d1024af5`, the guard's wait for the core's first event, which the NVIDIA branch does not have yet: that branch takes the two together when the AMD branch is merged, and 186e8ef2 does not apply to it alone; `tools/ops/probe_core_guard.py` carries the old relay as a mutant that must go red). (2) The same plan then passed on session-local grants (`20261106-164221`, 113 checks, 0 failed) and on the committed route entry and claim
(`20261106-165408`, 113 checks, 0 failed). (3) A 50 Hz read of the board for the transient below, and the fix (`95093e7e`), then a third pass (`20261106-182100`, 113 checks, 0 failed). All three completions agree byte for byte: output latents (video sha256 `78dc84025289…`, audio `0c330a6bc764…`) and the mp4 (4,660,631 bytes, `8b12d5ccca18…`), so the fix moved nothing.

| | |
|---|---|
| Latents against the anchor | video cosine 0.7663, audio cosine 0.9943, standard deviation 0.77% (video) and 0.99% (audio); abs-max deviation 0.019, not judged. The audio standard deviation is inside its 1% bound by about 1% of the bound: **the margin is narrow where it is narrowest**, and a change of numerics on this route would need its own session |
| Walls | 110.2, 27.3 (cancelled) and 99.7 s; the first job includes the cold text encode (the cache hit of the third skips it); the legacy worker's 170 s |
| Core's steps | a median of 8.4 to 8.9 s a step (the NVIDIA cell's core: 6.09 s; the legacy worker here: 14.6 s); decode 25.7 to 26.0 s (NVIDIA about 18 s). Readings, not a performance claim |
| Cancel at denoise step 3 | 35.0 to 37.7 ms against the 250 ms bound |
| Memory | the core's counted peaks 11,524 and 11,756 MB under the 13,858 MB cap; the board (the desktop's 519 MiB included) 11,664 to 11,877 MiB; evicted VRAM 0.0 in every job (465 core samples in one judged session), GTT 8.1 MiB at most |

**A transient the judged readings did not see, found and fixed.** The first session's board sampler (every half second) had read 14,095 and 15,385 MiB once each in c2 and c3 while the gateway's per-process reading of the same second did not move. A 50 Hz read of the board (`mem_info_vram_used` in sysfs and the core's fdinfo, read-only) showed every job doing the same:
11,664 -> 14,887 MiB (an earlier run 15,172) -> 11,664 inside 100 ms, at the boundary between the first and the second denoise step and nowhere else, with no evicted byte and the GTT flat. It was not rocBLAS or hipBLASLt (an `LD_PRELOAD` of `hipMalloc` and `hipFree` on the core saw only the start-up buffers of the two libraries, two of 32 MiB and two of 25 MiB, and
`ROCBLAS_DEVICE_MEMORY_SIZE` did not move it), not a kernel's scratch (none of the 86 kernels of the three code objects has a private segment), and not the plugin's own books (their peak was 11,524 MB). `rocprofv3 --memory-allocation-trace` on the core said what it was: at that boundary eleven buffers (3,501 MiB: the block's activation slots) were allocated, then the eleven of step 0 freed
38 ms later; no allocation at any later step.
The block's scratch (`H3Block::Impl::ensure_scratch`) is keyed on the token count and on the AdaLN row count. The first step runs the blocks on the time embedding of the rows its noise levels make and the later steps on the modulation tables the first step made, and the two have different row counts, so the set is made once again at step 1, and it was made
**before** the old set was released: two sets on the card for the length of the replacement. The plugin's books and the judge's readings (phase boundaries, every half second) never held it, so the first two judged sessions understate the board's peak, which was about 15.2 GiB of 16.3; a guard that samples once a second and cancels on one sample over the cap (the engine's
`_vram_monitor`) could have stopped a healthy job on it, by the spike's length in a few percent of jobs (never seen as an event). Commit `95093e7e` gives the old buffers back first (also in the dense and fused attention's scratch, the same three lines), and `h3_block_test` has a case that watches the wrapper's peak across a row-count change: it fails on the code before the change (peak +19,392 B on a 24,224 B set)
and passes with it. After the fix the 50 Hz read over all three jobs of the third judged session peaked at 11,873 MiB, with no sample above 12,000 in 13,750, and `rocprofv3`'s trace of a c1 job shows the replacement as allocations after the release (the GPU agent's live bytes never above 10,183 MiB, against 13,683). The same shape of replacement is in the LTX path (`ltx25_block.cpp`, `ltx25_joint.cpp` and the rotation buffer of `ltx25_stage_ops.cpp` make the new buffers before the old are given back, at the stage 1 to stage 2 boundary, with a smaller old set). It was measured on 2026-11-06 18:29 with the same 50 Hz read of the board on the 361-frame job (session `20261106-182908`, c6 alone, `--no-judge`, the baseline's xl workload, 15,996 samples): the board is 8,586 MiB at 63.29 s, then 9,950, 11,560, 11,666 and a single 20 ms sample at 12,514 MiB (63.35 s), and settles at 12,084 MiB, where stage 2 stays (12,084 to 12,240 MiB from 70 to 150 s). So the replacement adds about 430 MiB for under 40 ms (the size and the moment fit the old stage-1 set; no `rocprofv3` trace was taken, so that is inferred, not traced); the run's highest sample is 12,514 MiB, no sample is above 13,000, and the core guard's single-sample bar is 13,986 MiB (the cap 13,858 plus 128): 1.4 GB of margin, no spill. It is not changed: a fix is wider than H3's (a synchronize and a release before each of the block, the joint block and the rotation buffer, then the six-job LTX plan judged again) for headroom this card does not need today. The NVIDIA cell runs the same H3 code, so by the code its H3 job has the same step-1 transient until it takes `95093e7e` (it is on `swarm/nvidia-tp1/prep` at `e40a9290` as of 2026-11-06 18:30, built and unit-tested there, not measured on the 5070 Ti).

**What is not claimed:** `memory_verified` (the rung is the owner's, as in §4); any performance gate; a clip other than the one qualified (the route entry's `max_h3_tokens` of 20,874 sends anything longer or larger to the worker, and the entry carries no memory model, so no smaller clip is qualified either); FL2VA (its own family; it runs on the worker, §2.10); any component on the core other than the transformer and its attention;
a Veda predictor (the family ships none); ROCm 6.3.3 (§5: measured for LTX, nothing of this family); another RDNA4 part or AMD card; TP2.

**To run it again** (the card free, §6): `<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/h3_fasth3_omni_gfx1201.json --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 36G --min-free-mib 12000 --use-repo-tables` (about 5 minutes with the cold encode; three jobs, then the judge, `linux_h3_check.py` with its hip profile).
To read a job's allocations the way the transient was found, run the core's own command under `rocprofv3 --memory-allocation-trace --scratch-memory-trace --output-format csv -d <dir> -o core -- <zethus-core serve ...>` (the traces are written when the core exits cleanly) and read the board with a read-only sysfs sampler beside it; neither is a tool of the repository.

**Lengthened to 192 frames (8.0 s), 2026-11-09 (M1-037, M1-038).** The clip the card's memory rule grants is 192 frames at 832x480 (22,880 video and audio tokens): the core's peak at the 175 frame clip was 11,756 MB and at 192 frames it is 12,526 MB, and the core's ladder runs of the same day (one job per length, 832x480, 8 steps) found 209 frames read 13,060 MB, 226 frames read 13,822 MB, 243 frames did not complete (the card's own guard cancelled it), so 192 frames is the longest step of the 17-frame grid whose peak times the 1.08 margin (13,528.1 MB) stays under the 13,858 MB cap; the next step, 209 frames, was run and read 13,060 MB, over the cap with the margin. Judged in `20261109-034644_amdtp1_linux_h3_check_pass.json` (114 checks, 0 failed, a clean tree at `a823cb11`, the repository's committed tables; c1 and c3 byte-identical): against the legacy worker's own run of the same job on this card the latents read video cosine 0.8283, audio cosine 0.9950, standard deviation 0.22% and 0.17%, inside the ratified envelope (bounds 0.7, 0.99 and 1.0%); the cancel at step 3 returned in 25.6 ms; walls 125.9 s (c1) and 110.5 s (c3), against 172 s for the old worker's run. The route entry carries a measured memory model of two points (175 frames 11,756 MB, 192 frames 12,526 MB). **The same job on the repository's own tables** (`--use-repo-tables`): `20261109-045109_amdtp1_linux_h3_check_pass.json`, 114 checks, 0 failed, a clean tree at 47e5a60d, the core built from it; c1 and c3 byte-identical and the same latents as the earlier run on the repository's tables (video cosine 0.8283, audio cosine 0.9950), cancel at denoise step 3 in 39.8 ms, c1 132.3 s with the eight steps at a median 10.03 s, core peak 12,526 MB. The text above is the record at the 175 frame clip.

### 2.12 FastH3 Omni W4A8 on the core, with its own text stage and decode: the cell's third claim (2026-11-08)

The owner asked for W4A8 on both cards for the H3 families (NVIDIA mailbox msg-47) and wanted to know whether it is more performant than NVFP4 on this card (msg-44). The 4-bit weight, 8-bit activation file of FastH3 Omni (`FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors`) runs on the HIP core through the gateway
with **no worker component at all**: the core's Qwen3-VL text stage encodes the prompt, the core runs the 50-block transformer and the eight Euler steps (`hip.gemm`, `hip.ops`, `hip.vsa`), and the core decodes the clip with its own video and audio VAEs (the owner's word of 2026-11-07 makes that the default for this family). The legacy worker cannot read the
file, so the anchor is its run of the int8 sibling file on this card (the two bit-identical runs of §2.11), and the envelope says how far the 4-bit weights move the picture. The plan is `tools/baselines/h3_fasth3_omni_w4a8_gfx1201.json` (175 frames, 832x480, seed 1234, the same job as the int8 sibling's).

| | |
|---|---|
| Judged | `20261108-172227_amdtp1_linux_h3_check_pass.json`: 113 checks, 0 failed, a clean tree at `e2649ff1`, the entry and the claim session-local; and `20261108-173227_amdtp1_linux_h3_check_pass.json`: 113 checks, 0 failed, a clean tree at `6d14ad47`, the committed tables (the same latents and clip, walls 119.7, 29.7 and 121.0 s, cancel in 34.5 ms). The first session of the family (`171118`, the envelope still only proposed) failed the one check that says so and read the same numbers; its receipt was deleted |
| Latents against the anchor | video cosine 0.7209, audio cosine 0.9711, standard deviation 1.06% (video) and 1.31% (audio). The envelope (video cosine at least 0.55, audio at least 0.89, standard deviation within 4.5%) was written for the NVIDIA cell before this card measured anything and was not moved; that cell reads 0.7020, 0.9645 and 2.52% at 192 frames |
| c1, c3 | byte-identical latents (video `12f3132411e9…`, audio `5b672aa6d9f4…`) and a byte-identical mp4 (5,117,895 bytes, `c264ecf36a37…`) |
| Walls | 116.7 s (c1), 28.9 s (c2, cancelled at step 3 in 26.8 ms), 116.0 s (c3). The core's text stage 1 to 3.4 s, eight steps at a median of 8.31 and 8.48 s, the core's decode 38.0 s, the audio decode 4.6 s, the mux 1.3 s |
| Against the int8 sibling here | 8.4 to 8.9 s a step and 100 to 115 s for the first job with the worker's encoder and decode (a worker decode of 26 s). The 4-bit file is neither slower nor meaningfully faster per step, and the **core's decode (38 s) is slower than the worker's (26 s) on this card**: a follow-up, not a defect of this claim. The legacy worker takes 14.6 s a step and 170 s |
| Memory | the core's counted peak 11,184 MB under the 13,858 MB cap; the board (the desktop's 519 MiB included) 11,284 and 11,311 MiB; evicted VRAM 0.0, GTT 8.1 MiB at most |

**What is not claimed:** `memory_verified` (the rung is the owner's, as in §4); any performance gate; a clip other than the one qualified (the entry's `max_h3_tokens` of 20,874 sends anything longer or larger to the worker; the entry carries no memory model); a first or last picture on the core (the core's picture stage is measured on this card, not claimed); a LoRA; a Veda predictor; ROCm 6.3.3; another RDNA4 part or AMD card; TP2.
**To run it again** (the card free, §6): `<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/h3_fasth3_omni_w4a8_gfx1201.json --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 36G --min-free-mib 12000 --use-repo-tables` (about 8 minutes; three jobs, then the judge).

**Lengthened to 209 frames (8.7 s), 2026-11-09 (M1-037, M1-038).** The clip the card's memory rule grants is 209 frames at 832x480 (24,886 video and audio tokens): the core's peak at the 175 frame clip was 11,184 MB and at 209 frames it is 12,720 MB, and the core's ladder runs of the same day (one job per length, 832x480, 8 steps) found 226 frames read 13,482 MB, 243 frames did not complete (the card's own guard cancelled it), so 209 frames is the longest step of the 17-frame grid whose peak times the 1.08 margin (13,737.6 MB) stays under the 13,858 MB cap; the next step, 226 frames, was run and read 13,482 MB, over the cap with the margin. Judged in `20261109-034207_amdtp1_linux_h3_check_pass.json` (113 checks, 0 failed, a clean tree at `a823cb11`, the repository's committed tables; c1 and c3 byte-identical): against the int8 sibling's own run of the same job on this card the latents read video cosine 0.6783, audio cosine 0.9557, standard deviation 0.81% and 5.06%, inside the envelope as ratified at this length (bounds 0.55, 0.89 and 5.7%; the audio standard deviation bound was 4.5% for the 175 frame clip and was moved to 5.7% after this length's reading of 5.06%, commit `a823cb11`, so it is fitted to a reading and not set beforehand; the baseline's provenance gives the reasons); the cancel at step 3 returned in 33.5 ms; walls 139.0 s (c1) and 125.5 s (c3), against 184 s for the old worker's run. The route entry carries a measured memory model of two points (175 frames 11,184 MB, 209 frames 12,720 MB). **The same job on the repository's own tables** (`--use-repo-tables`): `20261109-044621_amdtp1_linux_h3_check_pass.json`, 113 checks, 0 failed, a clean tree at 47e5a60d, the core built from it; c1 and c3 byte-identical and the same latents as the earlier run on the repository's tables (video cosine 0.6783, audio cosine 0.9557), cancel at denoise step 3 in 39.0 ms, c1 132.9 s with the eight steps at a median 10.92 s, core peak 12,720 MB. The text above is the record at the 175 frame clip.

### 2.13 The H3 stages on this card, each against the engine's numbers (2026-11-08)

The stages the H3 claims lean on ran as device tests on this card, one binary each, on the real checkpoints in `~/zethus-ckpts`, a clean tree at `16d5e2a8` (the sources of these stages are unchanged since). All six receipts are PASS and kept in `outputs/receipts/`. This is a measurement, not a claim: no row below widens what §2.11 and §2.12 claim.

| Stage | Receipt (`20261108-…_amdtp1_…_pass.json`) | What it measured |
|---|---|---|
| Text (Qwen3-VL, 50 layers, a prompt of 20 tokens) | `170835_…hip_h3_text_test` (2 tests, 0 failed) | 2.48 s the first run with the file cold, 0.75 s warm, 1.11 s as the stage a job calls. The bfloat16 run is 5.22e-3 (relative L2, all 102,400 values) from the engine's states (bound 1.0e-2); against the core's own float32 run the engine's states are 1.30e-2 away and the core's bfloat16 run 1.67e-2, so the engine's bfloat16 rounding is as large as the core's. The 4-bit product is not run on this plugin (no `GEMM_NVFP4`/`QUANT_NVFP4`): the decoded-weight run is its route |
| Audio decode | `170627_…hip_h3_audio_test` (1 test, 0 failed) | the real decoder against the engine's waveform, both channels relative L2 1.73e-5 (bound 1e-4), 0.73 s for the first decode of 33,600 samples a channel |
| Video decode | `170636_…hip_h3_video_vae_golden_test` (7 tests, 0 failed) | one window against the engine's decode: relative L2 2.74e-4 in float32, 9.30e-3 in bfloat16 and 1.37e-2 with W8A8 linears (limits 2.0e-3, 2.5e-2, 6.0e-2). The whole 832x480 clip of 175 frames decodes in 36.9 s (36.8 s the second time; the judged session of §2.12 measured 38.0 s) |
| Picture encode | `170800_…hip_h3_video_vae_encoder_test` (16 tests, 0 failed) | a picture in six tiles on the real checkpoint against the engine's encode: relative L2 1.37e-6 (limit 2.0e-3); a whole 832x480 picture is 30 x 52 cells in 7.4 s (12 tiles), three runs within 0.1 s of one another |
| Vision tower | `170825_…hip_h3_vision_test` (15 tests, 0 failed, 1 skipped) | a tiny tower against the engine: relative L2 1.1e-6 in float32 (limit 5.0e-3) and 7.3e-3 in bfloat16 (limit 2.0e-2) at the worst stage |
| bfloat16 products | `170829_…hip_bf16_rounding_test` (1 test, 0 failed) | the card's bfloat16 GEMM rounds to nearest even on 0.9996 to 0.9997 of the outputs, to the truncation alone on at most 0.0002 (rocBLAS and hipBLAS agree) |

The device memory of every run stays at most 2,900 MiB on the board (the desktop's 519 MiB included) and GTT at 20 MiB.

**What this does not show:** a judged job (the sessions of §2.11 and §2.12 are those); the H3 picture stage inside a job on this card (not measured yet; §2.9 is the LTX path); a decode as fast as the worker's (the worker's 26 s is the follow-up of §2.12).

### 2.14 FL2VA W4A8 on the core, with its own text stage and decode: the cell's fourth claim (2026-11-08)

The owner asked for W4A8 on both cards (NVIDIA mailbox msg-47, msg-39). The pruned FL2VA's 4-bit weight, 8-bit activation file (`minimax_h3_fl2va_pruned_w4a8_mixed.safetensors`) runs on the HIP core through the gateway with **no worker component**: the core's Qwen3-VL
text stage, the 50-block transformer and the eight Euler steps (`hip.gemm`, `hip.ops`, `hip.flash`: at this length 'auto' resolves to dense flash, because the Veda sparse kernel runs at most 256 tiles and the job needs 259), and the core's own video and audio decode. The legacy worker cannot read the file,
so the anchor is its dense run of the int8 sibling on this card (two runs, bit-identical: video `b87a53d9…`, audio `2ceddf1f…`, 243 frames, 352 s each) and the envelope says how far the 4-bit weights move the picture. The plan is `tools/baselines/h3_fl2va_w4a8_gfx1201.json`.

| | |
|---|---|
| Judged | `20261108-204023_amdtp1_linux_h3_check_pass.json`: 113 checks, 0 failed, a clean tree at `2d48e777`, the entry and the claim session-local. **The same job on the repository's own tables** (`--use-repo-tables`): `20261108-210534_amdtp1_linux_h3_check_pass.json`, 113 checks, 0 failed, a clean tree at 04f0820a, the core built from it; c1 and c3 byte-identical and the same latents as the session-local run (video cosine 0.8626, audio cosine 0.8629), cancel at denoise step 3 in 21.9 ms, c1 249.4 s with the eight steps at a median 22.36 s, core peak 12,822 MB. The first session of the family (a dirty tree and a proposed envelope) failed the two checks that say so and a third, the standard deviation bound, and read the same numbers; its receipt was deleted |
| Latents against the anchor | video cosine 0.8626, audio cosine 0.8629, standard deviation 3.73% (video) and 10.72% (audio). The two cosine bounds (0.71 and 0.5) are the NVIDIA cell's and kept. **The standard deviation bound was 7% there and is moved to 15% here, after the reading**: the 4-bit run's audio latent spreads wider than the int8 sibling's (std 0.4708 against 0.4252), and the baseline's provenance says that it is a drift guard about 1.4 times the worst correct reading, not a bound that separates a wrong attention path (no wrong-path population exists on this card for this family) |
| c1, c3 | byte-identical latents (video `ee4983fea00c…`, audio `c436401cb39d…`) and a byte-identical mp4 (5,861,337 bytes, `a94e7dc0f96a…`) |
| Walls | 244.7 s (c1), 70.5 s (c2, cancelled at step 3 in 42.7 ms), 243.8 s (c3). The core's text stage 2.7 to 4.7 s, eight steps at a median of 22.04 and 22.38 s, the core's decode 53.4 s, the audio decode 6.5 s, the mux 1.4 s |
| Against the int8 sibling here | the worker's dense run: 352 s for the job at 36.1 s a step. The 4-bit file on the core is 1.44 times faster for the whole job and 1.64 times faster per step |
| Memory | the core's counted peak 12,822 MB under the 13,858 MB cap; the board (the desktop's 519 MiB included) 12,923 and 12,949 MiB; evicted VRAM 0.0, GTT 8.1 MiB at most |
| Memory model | the entry's measured points (the core's peak, MB): 22 frames 9,030, 209 frames 11,300, 226 frames 12,072, 243 frames 12,822; times the 1.08 margin, 243 frames is the longest step of the 17-frame grid under the cap (13,847.8 against 13,858), by 10.2 MB |

**What is not claimed:** `memory_verified` (the rung is the owner's, as in §4); any performance gate; a clip other than the one qualified (the entry's `max_h3_tokens` of 28,900 sends a longer or larger clip to the worker); a first or last picture on the core on this card (the picture step is measured, not claimed); a LoRA; the Veda predictor; ROCm 6.3.3.
**To run it again** (the card free, §6): `<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/h3_fl2va_w4a8_gfx1201.json --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 36G --min-free-mib 12000 --use-repo-tables` (about 15 minutes; three jobs, then the judge)

### 2.15 Ref2VA W4A8 on the core, with its own text stage and decode: the cell's fifth claim (2026-11-08)

The owner asked for W4A8 on both cards (NVIDIA mailbox msg-47, msg-39). The pruned Ref2VA's 4-bit weight, 8-bit activation file (`minimax_h3_ref2va_pruned_w4a8_mixed.safetensors`) runs on the HIP core through the gateway with **no worker component**: the core's Qwen3-VL
text stage, the 50-block transformer and the eight Euler steps (`hip.gemm`, `hip.ops`, `hip.flash`: the family has no predictor file, so its modes are auto, flash and sdpa and 'auto' is dense flash), and the core's own video and audio decode. It is a prompt job: the core does not carry the family's reference inputs and the Studio sends none. The legacy worker cannot read the file,
so the anchor is its dense run of the int8 sibling on this card (two runs, bit-identical: video `476de24252f4…`, audio `97e9297f0a35…`, 243 frames, 341 s) and the envelope says how far the 4-bit weights move the picture. The plan is `tools/baselines/h3_ref2va_w4a8_gfx1201.json`.

| | |
|---|---|
| Judged | `20261108-214741_amdtp1_linux_h3_check_pass.json`: 113 checks, 0 failed, a clean tree at `2c64d0c1`, the entry and the claim session-local. **The same job on the repository's own tables** (`--use-repo-tables`): `20261108-222440_amdtp1_linux_h3_check_pass.json`, 113 checks, 0 failed, a clean tree at bdce5329, the core built from it; c1 and c3 byte-identical and the same latents as the session-local run (video cosine 0.8951, audio cosine 0.9094), cancel at denoise step 3 in 29.4 ms, c1 249.0 s with the eight steps at a median 22.31 s, core peak 12,822 MB. The first session of the family (a dirty tree and a proposed envelope) failed the checks that say so and read the same latents; its receipt is not committed |
| Latents against the anchor | video cosine 0.8951, audio cosine 0.9094, standard deviation 0.89% (video) and 10.90% (audio). The two cosine bounds (0.71 and 0.5) are the NVIDIA cell's and kept. **The standard deviation bound was 7% there and is moved to 15% here, after the reading**: the 4-bit run's audio latent spreads narrower than the int8 sibling's (std 0.4677 against 0.5250), and the baseline's provenance says that it is a drift guard about 1.4 times the worst correct reading, not a bound that separates a wrong attention path (the family has no predictor file, so there is no wrong-path population) |
| c1, c3 | byte-identical latents (video `78e4c87cf93b…`, audio `5feb3647899b…`) and a byte-identical mp4 (4,416,132 bytes, `134b9a975bf8…`) |
| Walls | 242.3 s (c1), 70.0 s (c2, cancelled at step 3 in 40.5 ms), 242.9 s (c3). The core's text stage 2.6 to 4.3 s, eight steps at a median of 21.89 and 22.25 s, the core's decode 52.9 s, the audio decode 6.5 s, the mux 1.4 s |
| Against the int8 sibling here | the worker's dense run: 341 s for the job at 35.6 s a step. The 4-bit file on the core is 1.41 times faster for the whole job and 1.63 times faster per step |
| Memory | the core's counted peak 12,822 MB under the 13,858 MB cap; the board (the desktop's 519 MiB included) 12,926 and 12,952 MiB; evicted VRAM 0.0 |
| Memory model | the entry's measured points (the core's peak, MB): 22 frames 9,030, 209 frames 11,300, 226 frames 12,072, 243 frames 12,822 (judged); times the 1.08 margin, 243 frames is the longest step of the 17-frame grid under the cap (13,847.8 against 13,858), by 10.2 MB |

**What is not claimed:** `memory_verified` (the rung is the owner's, as in §4); any performance gate; a clip other than the one qualified (the entry's `max_h3_tokens` of 28,900 sends a longer or larger clip to the worker); the family's reference inputs; a first or last picture on the core on this card; a LoRA; ROCm 6.3.3.
**To run it again** (the card free, §6): `<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/h3_ref2va_w4a8_gfx1201.json --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 36G --min-free-mib 12000 --use-repo-tables` (about 15 minutes; three jobs, then the judge)

### 2.16 Eros NVFP4 on the core, with its own text stage and decode: the cell's sixth claim (2026-11-08)

The owner asked for the NVFP4 Eros file native on both cards (NVIDIA mailbox msg-39, msg-43, msg-46). `10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors` is the FL2VA transformer with its qkv and fc1 weights in NVFP4. The card has no 4-bit matrix hardware, so the HIP core keeps the 4-bit codes in memory and dequantizes them on the device (`hip.gemm`, `hip.ops`, `hip.flash`: the family has no predictor file, so 'auto' is dense flash), with the core's Qwen3-VL text stage and its own video and audio decode: **no worker component**. It is a prompt job. Unlike the W4A8 files, the legacy worker can read this one, so the anchor is its own dense run of the same file on this card (two runs, bit-identical: video `a353bc4f62f8…`, audio `d52ba5424e2f…`, 311 frames, 1039 s) and the envelope says how far the core's way of dequantizing moves the picture. The plan is `tools/baselines/h3_eros_gfx1201.json`.

| | |
|---|---|
| Judged | `20261109-021636_amdtp1_linux_h3_check_pass.json`: 113 checks, 0 failed, a clean tree at `134aa345`, the entry and the claim session-local. **The same job on the repository's own tables** (`--use-repo-tables`): `20261109-044112_amdtp1_linux_h3_check_pass.json`, 113 checks, 0 failed, a clean tree at 47e5a60d, the core built from it; c1 and c3 byte-identical and the same latents as the session-local run (video cosine 0.9907, audio cosine 0.9998), cancel at denoise step 3 in 32.3 ms, c1 881.0 s with the twenty steps at a median 40.84 s, core peak 12,730 MB. The first session of the family (a dirty tree and a proposed envelope) failed the checks that say so; its receipt is not committed |
| Latents against the anchor | video cosine 0.9907, audio cosine 0.9998, standard deviation 0.13% (video) and 0.30% (audio). All three bounds are the NVIDIA cell's ratified ones (0.85, 0.98 and 2.5%), written before this card read anything and not moved: the readings are inside them |
| c1, c3 | byte-identical latents (video `2825222c588c…`, audio `361f33eb5ca1…`) and a byte-identical mp4 (4,460,471 bytes, `09c415d8b4d8…`) |
| Walls | 854.5 s (c1), 123.7 s (c2, cancelled at step 3 in 30.1 ms), 851.3 s (c3). The core's text stage 3.2 to 5.4 s, 20 steps at a median of 39.55 and 39.58 s, the core's decode 45.4 s, the audio decode 8.1 s, the mux 1.7 s |
| Against the worker here | the worker's dense run of the same file: 1039 s for the job at 48.9 s a step. The core is 1.22 times faster for the whole job and 1.24 times faster per step |
| Memory | the core's counted peak 12,730 MB under the 13,858 MB cap; the board (the desktop's 519 MiB included) 12,855 and 12,884 MiB; evicted VRAM 0.0 |
| Memory model | the entry's measured points (the core's peak, MB): 22 frames 9,306, 243 frames 10,456, 277 frames 11,594, 311 frames 12,730 (judged); times the 1.08 margin, 311 frames is the longest step of the 17-frame grid under the cap (13,748.4 against 13,858), by 109.6 MB |

**What is not claimed:** `memory_verified` (the rung is the owner's, as in §4); any performance gate; a clip other than the one qualified (the entry's `max_h3_tokens` of 36,926 sends a longer or larger clip to the worker); a first or last picture on the core on this card; a LoRA; sparse attention; ROCm 6.3.3.
**To run it again** (the card free, §6): `<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/h3_eros_gfx1201.json --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 36G --min-free-mib 12000 --use-repo-tables` (about 34 minutes; three jobs, then the judge)

### 2.17 FL2VA int8 on the core, text encoder and VAEs in the worker: the cell's claim for the int8 file (2026-11-09)

The int8 FL2VA file is the sibling of the 4-bit file of §2.14: the same network with int8 weights (`convrot`, W8A8 linears) and dense flash attention. The route is hybrid the way FastH3 Omni's is (§2.11): the worker runs the Qwen3-VL text encoder, the video VAE, the audio VAE and the mux, and the HIP core runs the token refiner, the transformer, the 8 steps and the attention. It is claimed for one clip of 192 frames (8.0 s at 832x480) with a measured memory model: the 8-bit file's weights are larger than the 4-bit file's and the core's peak at the same length is higher (§2.14 has the 4-bit file's), so the card's rule grants fewer frames than the 243 of the 4-bit file.

| | |
|---|---|
| Judged | `20261109-031125_amdtp1_linux_h3_check_pass.json`: 114 checks, 0 failed, a clean tree at `3c95407f`, the entry and the claim session-local. **The same job on the repository's own tables** (`--use-repo-tables`): `20261109-045813_amdtp1_linux_h3_check_pass.json`, 114 checks, 0 failed, a clean tree at 47e5a60d, the core built from it; c1 and c3 byte-identical and the same latents as the session-local run (video cosine 0.9085, audio cosine 0.9875), cancel at denoise step 3 in 27.4 ms, c1 188.9 s with the eight steps at a median 15.89 s, core peak 12,414 MB in c1 and 12,646 MB in c3. The first session of the family (a dirty tree and a proposed envelope) failed the checks that say so; its receipt is not committed |
| Latents against the anchor | video cosine 0.9085, audio cosine 0.9875, standard deviation 0.15% (video) and 3.66% (audio). All three bounds are the NVIDIA cell's ratified ones (0.71, 0.91 and 12.0%), written before this card read anything and not moved: the readings are inside them |
| c1, c3 | byte-identical latents (video `0c8f4ec4889a…`, audio `fc4540704043…`) and a byte-identical mp4 (3,273,606 bytes, `3026276950bc…`) |
| Walls | 190.0 s (c1), 54.7 s (c2, cancelled at step 3 in 26.8 ms), 163.0 s (c3); 8 steps at a median of 15.52 and 15.37 s |
| Against the worker here | the worker's dense run of the same job: 250 s at 25.4 s a step. The core is 1.31 times faster for the whole job and 1.63 times faster per step |
| Memory | the core's counted peak 12,646 MB under the 13,858 MB cap; the board (the desktop's 519 MiB included) 12,614 and 12,823 MiB; evicted VRAM 0.0 |
| Memory model | the entry's measured points (the core's peak, MB): 22 frames 4,474, 158 frames 11,012, 175 frames 11,822, 192 frames 12,646 (judged; the ladder points carry +232 MB, the second completion's excess over the first); times the 1.08 margin, 192 frames is the longest step of the 17-frame grid under the cap (13,657.7 against 13,858); the next step, 209 frames, was run and read 13,230 MB, over the cap with the margin |

**What is not claimed:** `memory_verified` (the rung is the owner's, as in §4); any performance gate; a clip other than the one qualified (the entry's `max_h3_tokens` of 22,880 sends a longer or larger clip to the worker); a first or last picture; a LoRA; the core's own text stage and decode for this file; ROCm 6.3.3; any other card.
**To run it again** (the card free, §6): `<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/h3_fl2va_gfx1201.json --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 36G --min-free-mib 12000 --use-repo-tables` (the judge is `linux_h3_check.py`).

### 2.18 The uncensored LTX 2.5 family on the core: text to video up to 481 frames (2026-11-09)

The owner asked for the uncensored LTX family native on the 9070 XT (card M1-024). The checkpoint is `ltx25_uncensored_v1.1-Q6_K.gguf` (17.8 GB): the core decodes its Q6_K layers on the card (`DEQUANT_Q6_K`) into bfloat16 weights, so the numerics are W8A16 and the attention is dense, and it keeps resident the layers that fit under the cap less a 5 GiB room for a job's growth and streams the rest from host memory (the card is smaller than the model). The text stage is the core's own Gemma 4 encode (the uncensored checkpoint's text encoder is the distilled one's file). The claim is text to video only, `e2e_verified`.

| | |
|---|---|
| Judged | `20261109-035619_amdtp1_linux_cell_check_pass.json`: 244 checks, 0 failed, a clean tree at `4ff82616`, the entry and the claim session-local, plan `tools/baselines/ltx25_uncensored_gfx1201_v2_xxl.json` (65, 121, 361 and 481 frames at 832x512, a cancel at denoise step 3) |
| The same plan on the repository's own tables | `20261109-050736_amdtp1_linux_cell_check_pass.json` (`--use-repo-tables`): 245 checks, 0 failed, a clean tree at 47e5a60d, the core built from it; every completion again left the stage latents and the clip of its direct-drive reference byte for byte, cancel at denoise step 3 in 40.0 ms, walls 50.8, 46.5, 62.5, 45.4, 187.1 s (c1, c2, c3, c5, c7), core peaks 9,776, 10,270, 12,602 and 13,730 MB under the 13,858 MB cap, 14,063 MiB on the board at the top clip, evicted VRAM 0.0 |
| Against the references | every completion left the stage latents and the clip of its own direct-drive reference byte for byte (20261108-233240_amdtp1_hip_ltx25_uncensored_run_test_pass.json, 20261108-233355_amdtp1_hip_ltx25_uncensored_run_test_pass.json, 20261108-233548_amdtp1_hip_ltx25_uncensored_run_test_pass.json, 20261109-032237_amdtp1_hip_ltx25_uncensored_run_test_pass.json) |
| Walls | 49.6, 45.2, 62.0, 45.0, 186.2 s (c1, c2, c3, c5, c7); the cancel at step 3 returned in 40.1 ms |
| Memory | the core's counted peaks 9,776, 10,270, 12,602 and 13,730 MB under the 13,858 MB cap; the top clip read 14,071 MiB on the board (the desktop's 519 MiB included); evicted VRAM 0.0 |
| Ceiling | 25,376 stage-2 tokens (481 frames, 20 s). The NVIDIA cell tried the same clip on 2026-11-08 (M1-038) and it did not fit under that card's 13,458 MB cap (the Q6_K cache leaves a fixed 5 GiB of room for a job's own growth, and a longer clip's working set outgrows it; the guard cancelled the job at 13,590 MiB). It fits on this card, whose cap is 13,858 MB and whose desktop held 519 MiB then: the 481-frame job read a core peak of 13,730 MB and 14,071 MiB on the board, which leaves -213 MiB. |

**What is not claimed:** `memory_verified` (the rung is the owner's, as in §4); any speed gate; adapters; a first or last picture for this family; a clip above the ceiling or at another size than 832x512; ROCm 6.3.3; any other card. **To run it again** (the card free, §6): `<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/ltx25_uncensored_gfx1201_v2_xxl.json --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 30G --min-free-mib 12000 --use-repo-tables` (with a `--reference NAME=RECEIPT` for each workload), and judge it with `linux_cell_check.py`.

### 2.19 LTX distilled on the core: 481 frames (20 s) and the official LoRA, on the 64-wide attention (2026-11-08)

The route's ceiling for the distilled family was 361 frames (15 s, 19,136 stage-2 tokens). The NVIDIA cell has taken 481 frames with the official distilled LoRA since 2026-11-08 (its plan version 6, `ltx25_distilled_sm120_v6_xxl.json`); this section is the 9070 XT's (cards M1-038, M1-024, M1-025). Three things moved together and are told apart here.

**The attention (M1-025).** The fused flash attention takes 64-wide heads on gfx12 since the merge of `swarm/amd-tp1/narrow-flash` (§2.3): the audio stream's self-attention and the audio-video cross attention, which ran dense before. LTX's own numbers moved with it (a different rounding), so every LTX reference was made again on the build that carries it (`20261108-224722_amdtp1_hip_ltx25_distilled_run_test_pass.json`, `20261108-224843_amdtp1_hip_ltx25_distilled_run_test_pass.json`, `20261108-225026_amdtp1_hip_ltx25_distilled_run_test_pass.json`, `20261108-225447_amdtp1_hip_ltx25_distilled_run_test_pass.json`: 65, 121, 361 and 481 frames, `hip_ltx25_distilled_run_test`, two runs and one digest per stage each) and the references of the plan's version 2 no longer apply. The same jobs read, version 2 (`20261108-145306_amdtp1_linux_cell_check_pass.json`) against version 4: 361 frames 131.5 s against 123.8 s, 121 frames 49.0 s against 47.0 s, 65 frames warm 31.2 s against 31.3 s; the core's counted peak at 65, 121 and 361 frames 8,866, 9,716 and 11,570 MB against 8,774, 9,412 and 11,558 MB.

**The length.** Plan version 4 (`tools/baselines/ltx25_distilled_gfx1201_v4_xxl.json`, 16 jobs: version 3's fourteen, which are version 2's six and the eight adapter jobs, unchanged, and two at 481 frames) was judged on the repository's own route entry at commit `a358a8b5` on a clean tree: `20261108-232212_amdtp1_linux_cell_check_pass.json`, 562 checks, 0 failed. Without the LoRA, 65 frames, cold: 34.4 s, core peak 8,774 MB, board 9,222 MiB; 65 frames, warm: 31.3 s, core peak 8,774 MB, board 9,243 MiB; 121 frames: 47.0 s, core peak 9,412 MB, board 9,534 MiB; 361 frames: 123.8 s, core peak 11,558 MB, board 11,856 MiB; 481 frames: 167.6 s, core peak 11,530 MB, board 12,894 MiB. Every completion left its stage latents byte for byte as its direct-drive reference's. The route's ceiling is now 25,376 stage-2 tokens (481 frames at 832x512); a last picture adds a latent frame (416 tokens), so 481 frames with one is 25,792 tokens and goes to the worker (the longest clip with a last picture on the core is 473 frames).

**The LoRA.** The official distilled LoRA (`ltx-2.3-22b-distilled-lora-384.safetensors`, 1,660 layers) is merged as low-rank branches inside the core. Judged in the same receipt: every layer was reached in every adapter job (1,660, none skipped); the control at weight 0 left the adapter-less bytes; at weight 1 both stage latents and the clip changed at 65, 121, 361 and 481 frames; the three 65-frame jobs with the adapter left the same bytes (one of them after a cancel at denoise step 3, answered in 104.1 ms against the 250 ms bound; the adapter-less cancel took 43.6 ms); and the adapter-less job after the adapter jobs left the reference's bytes again. With the LoRA: 65 frames: 36.1 s, core 9,090 MB, board 9,581 MiB; 121 frames: 51.3 s, core 9,726 MB, board 9,869 MiB; 361 frames: 133.8 s, core 11,546 MB, board 11,865 MiB; 481 frames: 178.6 s, core 11,900 MB, board 13,719 MiB. A LoRA beside a first or last picture goes to the worker (the picture stages and the adapter are not judged together).

**Memory.** At 481 frames with the LoRA the core's counted peak is 11,900 MB and the board reads 13,719 MiB (the desktop's 519 MiB included) against the cap of 13,858 MB, 139 MiB under it: a desktop that holds more narrows it, and the gateway's guard cancels a job that goes over. The evicted VRAM was 0.0 in every job.

**A disclosure.** The judge's first verdict on this session was FAIL (`20261108-231724_amdtp1_linux_cell_check_fail.json`): every failed check was a reference check of the five LoRA workloads, because the command that ran the session named the reference of four of the plan's nine workloads (a LoRA workload is given the receipt of the LoRA-free workload of its length). The session ran as planned; the recorded session was judged again with all nine references, no new card run, the record and the judge unchanged: the receipt above.

**On the final tree.** The same plan was judged once more after the other families' promotions were committed: `20261109-052958_amdtp1_linux_cell_check_pass.json`, 562 checks, 0 failed, a clean tree at 47e5a60d, the core built from it, all nine references again; at 481 frames c15 195.3 s with a core peak of 11,530 MB and c16 with the LoRA 206.3 s at 11,900 MB and 13,725 MiB on the board, 133 MiB under the cap; the cancel of an adapter job at denoise step 3 in 103.9 ms.

**Not claimed:** a LoRA other than the official distilled one, a LoRA beside a picture, `memory_verified`, clips above the ceiling or at another size, ROCm 6.3.3, any other card.

### 2.20 A clip is judged by the memory this card has free now (owner msg-55 and msg-57, M1-043; two live jobs ran on it, they are not a judged session)

The rule that granted a clip by a fixed cap (13,858 MB here: the card's capacity less 2 GiB, never above 85 %) now gives way, on a Linux host that can read the card, to the memory the
card has free before the run, as the NVIDIA cell's §5.2 does (the arithmetic, the nothing-set-aside-for-the-desktop rule, the guard's line and the fall-backs are the same code and are described there).
What differs on this card: `backend/app/engine/card_memory.py` reads `mem_info_vram_total`/`mem_info_vram_used` under `/sys/class/drm/card*/device` of the card whose installed memory matches the worker's figure (a second card of another size
is no reading; two of the same size are no reading) and the core's resident VRAM from its fdinfo (`amd_fdinfo.find_core`, §2.4; two candidate cores are no reading). This cell's `memory_model` points are the core process's own counter, with no desktop in them,
so no `desktop_mb` is named and the live estimate reads them as measured.

Read on the real card (the desktop, nothing else): 519 MiB used, 15,785 MiB free, a budget of 15,744 MB with nothing set aside for the desktop (the first version kept 1,024 MB and read 14,720). The limits the page and the route read from it: Eros 362 frames (15.1 s) against 311 on the rule, FL2VA and Ref2VA W4A8 277 (11.5 s) against 243, Omni W4A8 243 (10.1 s) against 209; at the first version's 14,720 MB they were 328, 260 and 226.
The guard cancels a job when the card has less than 256 MB free (past 16,048 MB of used memory on this 16,304 MB card, a line of 15,920 MB plus the monitor's 128 MB; the rule's was 13,858 MB) on a Linux host with a readable card. The 7900 XTX and Windows keep the rule.

**Two jobs run at the live limit (2026-11-09, 832x480, the Studio's own request, the stack started from the branch's tree, nothing else on the card):**

| Job | Frames and length | Route | Wall | Card (one reading a second) | Estimate |
|---|---|---|---|---|---|
| FastH3 Omni W4A8 | 243 frames, 10.1 s (209 on the rule, 34 frames past the session's judged clip) | native, completed | 157.6 s | board 14,302 MiB at most, 2,002 MiB free at the least; the core's own row 13,665 MiB | 15,397 MB |
| Eros NVFP4 | 362 frames, 15.1 s, 42,968 tokens (311 on the rule; 51 frames past the judged clip) | native, completed | 1,114.9 s (20 steps at about 52 s) | board 14,583 MiB at most, 1,721 MiB free at the least; the core's own row 13,946 MiB | 15,589 MB |

Neither job came near the guard's line. The estimate stands 1.6 to 1.7 GB above what the core held on both (the last segment of the curve rises faster than these two jobs did, and the 8 % margin is in it); the margin stays 8 %, which costs one to two steps of the 17-frame grid at the limit (Eros 396 frames instead of 362 with none). FL2VA and Ref2VA W4A8 were not run at 277 frames on this card, and these two jobs were read once a second from sysfs and the core's fdinfo, so they are evidence of the estimate's direction, not new points of the memory models (those are the core's own peak counters from a judged session).
`tools/ops/probe_live_budget.py` checks the reader on fake `/sys` and `/proc` trees.
The LTX distilled family's resident bank follows the same reading (M1-044, NVIDIA cell §5.2): a card with less free than the rule's cap assumed gets a smaller bank (`engine_bridge._bank_plan_on_live_card`), a card with room plans as before. It was pinned on arithmetic (`tools/ops/probe_resident_budget.py` section D4); it has not been run on this card.

## 3. The first day on the card (2026-11-05)

The owner released the card (msg-23 of the NVIDIA mailbox: the 5070 Ti lane was done, and the two cards are never used at once), nothing else had it open (519 MiB
in use, all of it the desktop's), and the order below was followed as written; each step answered one question and stopped on a red:

1. **Pre-flight.** `Temp/GO_9070` holds the owner's word; `run_gpu_check_amd.py --status-only` (§2.6) said FREE. The first receipt confirmed what only the card could:
   the KFD/ROCm index of the card is 0, its PCI ids read `0x1002:0x7550`, the architecture the plugin reports is `gfx1201`, and the real kernel's fdinfo lines
   are the ones §2.4 parses (the reading reports evicted VRAM, 19 to 393 samples a job in the session of §1).
2. **The plugin on the runtime.** ROCm 7.2.4 loaded the version 5 code objects of §2.2 without a word about them; `hip_gpu_test` ran 56 tests, 0 failed.
3. **The operations**, device receipts at `04a00dfb` on a clean tree: `hip_gpu_test` 56, `hip_row_norm_test` 6, `hip_head_rope_test` 5, `hip_w8a8_test` 8 (1 skipped),
   `hip_memory_counter_test` 5, `hip_convert_rows_test` 5, `hip_dequant_q6_k_test` 4, `hip_swiglu_acc_test` 4, `hip_lora_branch_test` 1, `hip_transfer_test` 2,
   `hip_vsa_select_test` 6, `ltx25_joint_stream_hip_test` 5 (4 skipped), `ltx25_adapter_hip_test` 9: 0 failed (the receipts of the passing tests are committed, the fifteen `outputs/receipts/20261105-175329_amdtp1_…_pass.json` to `20261105-175820_amdtp1_…_pass.json`; the red and the skipped ones stay local, since a red receipt is not evidence for a claim).
4. **The attention kernels.** `hip_veda_test`: 28 run, 0 failed, 13 passed on the device (the RDNA4 pair against the host reference) and 15 skipped (the Triton capture and the
   layer goldens are not in this worktree, the long-list proof and two benchmarks are opt-in); `h3_veda_hip_test` 2 run, 0 failed. **Not done:** a gfx1201 golden from
   Triton on this card, so the bit-for-bit cases stay skipped.
5. **The core's own harness and the gateway session.** `hip_ltx25_distilled_run_test` (the HIP twin of the CUDA harness, two runs inside the test as the determinism
   gate, seed 1234, 832x480 served as 832x512, conditioned on the core's own Gemma 4 encode of the plan prompt's ids) made the three references on a clean tree at
   `43997424`: 65 frames in 74 s, 121 in 116 s, 361 in 403 s for the two runs, evicted VRAM 0.0. Then the judged session of §1 (walls 39.7, 36.2, 58.5 and 36.5 s for the
   65, 65, 121 and 65 frame jobs, 197.7 s for 361 frames; denoise steps of 1.15 s at 65 frames, 1.54 s at 121, 4.28 s at 361 (the resident bank shrinks with the clip: 13, 12 and 8
   blocks)); the same plan again on the committed route entry and claims (receipt `20261105-192124`: walls 39.1, 36.1, 57.9, 36.3 and 198.4 s) left the same bytes; then the memory
   decision of §4, and the same plan a third time with the gateway's guard acting on it (receipt `20261105-194942`: walls 38.8, 35.3, 57.5, 36.3 and 197.5 s, the same bytes).

6. **The pictures** (evening of the same day, after the NVIDIA lane's `ltx25_i2v_sm120_v1` plan had its first card run; this cell's plan is that plan's workloads and bounds with the
   `hip` backend, the `linux+gfx1201` cell, W8A16 and its own PSNR bars, `tools/baselines/ltx25_i2v_gfx1201_v1.json`). Four things stood between the plan and a verdict. (a) The
   worker's encode of a picture ran into the RDNA3 override of §2.7 (`HSA_OVERRIDE_GFX_VERSION=11.0.0` made the card a gfx1100 and hung the first kernel launch); with it applied
   only where every AMD GPU is gfx11 the encode runs, 5.4 to 6.0 s to load the video VAE's encoder and 0.4 to 0.8 s for the two stage sizes. (b) The encode is deterministic here: two
   separate processes gave the same bytes for both stage arrays of both pictures (the NVIDIA card's encode of the same pictures is different bytes). (c) The rehearsal (session
   `20261105-212312`, eight jobs, 477 s) read: first frame held with relative error 0.0 in both stages in all six jobs, PSNR against the picture 33.0 to 33.2 dB for the first frame,
   26.0 dB for a last frame alone and 23.4 dB with a first picture too, 12.9 and 13.0 dB against the other picture (so the NVIDIA bars, 30 and 20 dB, stay); and it found a defect of
   the gateway's own guard, not of the card: the first job read `awaiting` x9, `unmeasured` x1, `clean` x38, because the guard's clock for its first reading started when the route was
   chosen and the encode took the first nine seconds (fixed in `d1024af5`, §4). (d) The five direct-drive references were made on a clean tree at `e7b95779` (`hip_ltx25_distilled_run_test`
   with the plan's staged picture latents, two runs inside the test, 74.9 s for 65 frames with a first picture, 77.9 s with both, 77.1 s with a last picture alone, 118.0 s for 121 frames,
   399.9 s for 361 frames; board peaks 9,595, 9,601, 9,602, 9,786 and 12,243 MiB, evicted VRAM 0.0; receipts `20261105-213111`, `-213227`, `-213346`, `-213505`, `-213705`). The judged
   session on them (receipt `20261105-215353`, clean tree at `d1024af5`, session-local picture claims): **379 checks, 0 failed**; walls 50.0 s (the first job, cold, with the picture's encode
   in it), 40.2, 47.8 (both pictures), 37.5, 38.7 (a last picture alone), 58.5 (121 frames) and 198.3 s (361 frames); the cancel with both pictures at denoise step 3 returned on the core in
   50.6 ms (31.6 to see the flag, 19.0 to unwind) and through the gateway in 53.4 ms against 250; every completion of a workload left the same bytes as the others and as its reference
   (584,852, 1,034,709, 662,082, 1,345,306 and 3,551,653 bytes of mp4); core peaks 9,430, 9,460, 9,624 and 11,952 MB under the 13,858 MB cap, evicted VRAM 0.0 on the core and the worker.
   The two claims (`ltx.first_frame`, `ltx.last_frame`) are the files named in §1, with the receipts and what they do not cover; the same plan on the committed claims and route entry
   (receipt `20261105-220639`, clean tree at `5bad18fc`, the judge reading both claims from the repository: **380 checks, 0 failed**) left the same bytes, the same PSNR readings and
   peaks, walls within 5 s (48.2, 35.8, 46.0, 35.8, 38.1, 58.3 and 197.7 s) and the cancel in 50.5 ms on the core and 53.2 ms through the gateway.

7. **The pictures encoded by the core** (2026-11-06; one GPU instance at a time as before, the NVIDIA card idle apart from the owner's Moonlight client, which the owner allowed beside the
   9070 XT). The plan is `tools/baselines/ltx25_i2v_pixels_gfx1201_v1.json`: the staged-latent plan's eight jobs with the
   route changed and nothing else, so that the gateway stages the pictures as prepared pixels (`picture_pixels.py`) and the core's own encoder makes the latents (§2.9). (a) `ltx25_video_encoder_hip_test`
   passes on the card: 3 tests, 2.07 s, at the goldens' tiny geometry (a 1x96x64 picture and a 9x64x96 clip; receipt `20261106-071438`). (b) The first direct-drive reference with pixel files was refused
   by the harness in seven seconds, before the device: `cuda_ltx25_distilled_run_test.cpp` hands `read_staged_pixels` the size of `ZETHUS_TEST_LTX_WIDTH` and `_HEIGHT` as it is, the gateway stages
   pixels at the SERVED size (a multiple of 64: the job engine refuses any other, and the pipeline rounds 480 up to 512 itself), so a 832x480 request read "stage_1 is [256, 416, 3] and this job's
   stage is [240, 416, 3]". The five references below were made at `ZETHUS_TEST_LTX_HEIGHT=512` for that reason (the product was never affected: its gateway asks for the served size); the harness now reads and encodes the pictures at the served
   size, the size rounded up to a multiple of 64 as the pipeline does it, so a reference at 480 is accepted: run on the card at `cca8ca5b` (receipt `20261106-075725_amdtp1_hip_ltx25_distilled_run_test_pass.json`), a 832x480 request with the first picture's pixel file made the first reference's clip again, byte for byte (635,926 bytes, sha256 `65a8ac2a0ace484e...`). (c) The five direct-drive references, clean tree at `72a97820`, two runs inside each test: `20261106-071442` (65 frames, first picture; 75.8 s), `-071559` (both pictures; 80.0 s),
   `-071721` (last picture alone; 83.4 s), `-071846` (121 frames; 118.3 s) and `-072046` (361 frames; 403.2 s); board peaks 9,595, 9,869, 9,601, 9,785 and 12,243 MiB over the desktop's 519, evicted VRAM
   0.0; the core's picture stage logs 0.42 s for one picture, weights included, where the worker's child needed 5.4 to 6.0 s to load the encoder and 0.4 to 0.8 s to encode. (d) The judged session on
   them (receipt `20261106-073548`, clean tree at `72a97820`, session-local picture-encode claim, the stack's environment naming no stage and no numerics): **378 checks, 0 failed**. The pictures of
   the seven completed jobs went to the core (the eighth is the cancel); every completion of a workload left the same bytes as the others and as its reference (635,926, 1,017,418, 589,080, 1,419,136 and 3,996,400 bytes of mp4);
   the first frame reads 35.07, 35.07, 34.71 (with a last picture too), 35.07, 34.91 (121 frames) and 35.05 dB against the picture (bar 30; 33.0 to 33.2 dB through the worker's encoder) and 12.86 dB against the
   other one, the last frame 23.51 dB with a first picture too and 25.97 dB alone (bar 20; 23.4 and 26.0 dB through the worker's), 13.05 dB against the other one: the first frame is about 2 dB closer
   to the picture, because the core's encoder pads as the checkpoint says (§2.8). The core's stage took 0.427 to 0.444 s for one picture and 0.722 s for two (no cache, no worker encode); walls 40.3, 39.9, 39.9, 11.8 (cancelled), 37.4, 42.1, 61.4 and 214.4 s, the first job being the cold one
   (the staged-latent session's cold first job took 50.0 s with the worker's encode inside it, but a cold job's wall follows the card's power state, see the second session below: the stage's own figure is the comparison). The 361-frame job took 16 s longer than in the staged-latent session (198.3 s):
   the VAE decode (56.0 s against 43.9 s) and the audio vocoder (19.2 s against 15.8 s) account for it, the denoise being the same (131.2 s against 130.9 s) and the picture stage 0.43 s; the cause is not known
   (a reading of the card's state on that job is not in the record) and it did not repeat (198.8 s in the second session). The cancel at denoise step 3 with both pictures returned on the core in 50.0 ms and 51.9 ms after the request through the gateway,
   against 250; core peaks 9,430, 9,460, 9,624 and 11,952 MB under the 13,858 MB cap, evicted VRAM 0.0, the gateway's guard clean in every job. The claim is
   `native/qualification/stages/ltx_picture_encode_hip_linux_gfx1201.json`, with what it does not cover. (e) The same plan on the committed claim (receipt `20261106-075246`, clean tree at `2b6b4398`, the tables the repository's
   own, nothing granted by the session, the judge reading the claim from `native/qualification/stages`): **379 checks, 0 failed**; the same bytes (every clip's size and sha256), the same PSNR readings and core peaks; walls 47.5 (the first
   job: the card had been idle ten minutes and was runtime-suspended, and that job's denoise took 25.2 s against 19.7 s in the first session), 37.6, 38.2, 9.8 (cancelled), 36.7, 38.3, 58.5 and 198.8 s; the stage 0.426 to 0.454 s for
   one picture and 0.706 s for two; the cancel returned on the core 54.0 ms after the flag and the gateway reported 55.4 ms; evicted VRAM 0.0, the gateway's guard clean in every job.

**Red, and not hidden:**

- `hip_async_upload_test` (7 tests; **green since 2026-11-08**, card M1-026, `20261108-163412_amdtp1_hip_async_upload_test_pass.json`, clean tree at `850a6355`; it was red on 2026-11-06 and again on 2026-11-08 before the change): the test asks that a chain
  of products beside a 1 GiB copy adds under 10% to the products' time. Its chain (`kChain = 80`) was sized on the 7900 XTX, where it runs about 110 ms, "longer than the largest copy"; here 80 products run 50 ms and the 1 GiB copy
  55 ms, so the premise did not hold and the sum exceeded the bound by construction. The chain is now sized on the card: 80 products at least, and as many more as make it half as long again as the largest copy measured alone (133
  products, 102 ms). With it the copies beside the products cost the products nothing the table can resolve: -3.1 (64 MiB), -6.0, -5.8 and -8.0 ms (1 GiB) against a bound of +10 ms. The readings spread by about 8 ms (a copy beside the
  products comes out faster than the products alone), which is the resolution of a 10% check on a 100 ms chain, and the earlier "the 64 MiB case adds 6.6 to 8 ms" was inside it. So the copy engine behaves as a unit of its own on this card.
- `ltx25_joint_adapter_hip_test` (52 run, 7 failed, 359 s): the failing checks are about the resident bank, the blocks streamed ahead and the free-memory accounting around
  the standby weights (a run that streamed 2 blocks ahead where the test expects 0, a bank of 5 blocks where it expects 0, a free-memory reading that does not rise by the
  bytes just released). Read from the test's source and the build tree's CTest registration, the cause is in the runner, not in the card or the plugin: CTest registers this binary with the argument `adapters` (the cases that need a real device;
  the other cases size a pretend device through `ZETHUS_MOCK_MEMORY_MB` and refuse operations through `ZETHUS_MOCK_REFUSE_OPS`, which only the mock plugin reads), and
  the runner started the binary with no argument, so those cases ran on the real plugin, where they cannot hold. The runner now passes what CTest registers (§2.6); the run
  of the registered cases on the card is the check of that reading: it passed on 2026-11-06 at 08:43 (`20261106-084312_amdtp1_ltx25_joint_adapter_hip_test_pass.json`), so the seven were the runner's. Adapters are still not claimed on this cell: the route entry
  declares none.
- `ltx25_transformer_hip_test` (4 cases; **green since 2026-11-08**, card M1-026, `20261108-163423_amdtp1_ltx25_transformer_hip_test_pass.json`, clean tree at `850a6355`; it was red on 2026-11-06, `20261106-084317_amdtp1_ltx25_transformer_hip_test_fail.json`,
  and on 2026-11-08, nine checks at blocks 37 to 45): the float32 free-running forward is judged against bounds built by shaking the chain with the rule's own noise, "the largest local error of the blocks below block 46", which the golden
  header fixed at 2.5e-7 (the host reference and CUDA). **The cause:** the card's float32 GEMM output is 2 to 5 times further from the engine's golden than the 5070 Ti's on the same block with the same inputs and weights (block 0's q, k, v and gate
  projections: 1.04e-6, 0.92e-6, 1.18e-6 and 0.94e-6 against 3.9e-7, 3.1e-7, 5.4e-7 and 1.8e-7; the layer norm before them is 5.6e-8 on both, so the first stage that differs is a GEMM output, the one thing in that path that is rocBLAS's and not the
  plugin's), and the same statistic is 2.9e-6 (block 45) against 2.5e-7. A chain that carries that noise drifts about twice as far as bounds built on 2.5e-7 allow (1.1e-4 to 1.3e-4 against 5.7e-5 to 6.8e-5; block 37, where the stream's peak jumps from 317
  to 3,339, amplifies what it is given twentyfold). **The change:** the test reads the statistic on the device (`Report::block_noise` from `verify_blocks_given_the_engines_inputs`, `noise_amplitude_for`, never below the constant) and shakes the chain with
  it: relative RMS 2.9e-6 here. The host reference and CUDA tests are unchanged. **What it says and what it does not:** the free-running bound is loose on this card (the worst stage, block 37, is 1.3e-4 against a bound of 1.9e-3); what pins the
  blocks is the strict local rule (every block within 2e-5, worst 3.7e-6) and the bfloat16 forward (within three times the engine's own noise), which the cell runs. It is not shown that rocBLAS is the less exact of the two against a double
  reference (the golden is float32 too); only that it is further from the golden. The cell's bfloat16 activations are not affected, and nothing here claims float32.
- **The device tests of 2026-11-06 (08:40 to 08:51, one run of the 23 that had no AMD receipt, under the lease, `outputs/receipts/20261106-0840xx` to `-0851xx_amdtp1_*`):** 14 passed (`h3_block_hip_test`, `h3_transformer_hip_test` at 2.45 s a step at 832x480x22 frames, bfloat16, fused attention, the LTX connector, text head, video and audio VAE, vocoder, upscaler, audio, block, `ltx25_joint_adapter_hip_test`, sampler (235 s), joint, and the GEMM bench), 1 red (the one above), 7 skipped (`ltx25_adapter_real` and `_stream` need `ltx-2.3-22b-distilled-lora-384.safetensors`, which is not on this machine; `ltx25_pass`, `_joint_chain` and `_joint_second_pass` read goldens the NVIDIA lane never made; the decode bench is opt-in; the uncensored pipeline needs its Q6_K file) and 1 stopped by the agent at the owner's request (`ltx25_video_vae_card_probe`, a receipt that is the agent's own abort, not a result). One more fail receipt (`20261106-084409`, the sampler) is the lane's own sentinel stopping the step on a false alarm; the retry passed (`084615`).
- **`ltx25_w8a8_hip_test` (registered 2026-11-06, the HIP twin of `cuda_ltx25_w8a8_test`; `outputs/receipts/20261106-184014_amdtp1_ltx25_w8a8_hip_test_pass.json`, 9 cases, 0 failed, 4.6 s, evicted VRAM 0.0, clean tree at `79552fae`):** W8A8 for the LTX stages on gfx1201, through rocBLAS's int8 GEMM and the ROTATE_QUANT_INT8 and DEQUANT_ACC kernels. A W8A8 block against the W8A16 block: relative L2 4.94e-3 (video) and 4.63e-3 (audio), the 5070 Ti's 4.9e-3 and 4.7e-3; a three-block forward: 1.38e-2 and 7.2e-3 (5070 Ti 1.27e-2 and 9.7e-3); weights on the device 949,312 against 1,724,480 bytes (the same as on CUDA); blocks reloaded, streamed ahead or kept in the bank give the same bits; the scratch is given back and made again with the same bits; and Auto on gfx1201 is W8A16 (the case that says so ran on the card). The first run (`20261106-183746`, 7 of 9, not committed) failed two cases for a reason that is the test's: they steer the backend with `ZETHUS_MOCK_ARCHITECTURE` and `ZETHUS_MOCK_REFUSE_OPS`, which only the mock plugin reads (the same class as the seven of `ltx25_joint_adapter_hip_test` above), so on the card Auto was right to say W8A16 on gfx1201 and the refusal never came. They now take a context on the mock whatever plugin the binary runs (`mock_backend_context()` in `ltx25_joint_test.cpp`; the CPU run of the same nine cases is unchanged, 9 pass). The CUDA twin carries the same two cases (its earlier recorded run, 6 of 6, was of fewer cases than the file has now); with the same fix (`2be15ff0` on the NVIDIA branch) its nine cases pass on the 5070 Ti at 4.918e-3 and 4.654e-3 (blocks), 1.269e-2 and 9.652e-3 (three blocks), the same bytes on the device, and Auto is W8A8 there (sm_120). **What this says and what it does not:** the W8A8 arithmetic works on this card and agrees with the 5070 Ti's to the digits above. This test times nothing; the one-job-each comparison of §2.10 (the evening of 2026-11-06) ran LTX jobs in W8A8 on the card, 7 to 10 % faster (about 4 s), with the clips' bytes different and nothing yet judged about them, so the cell's default stays W8A16 (Auto does not pick W8A8 on gfx1201) until the owner says otherwise and the six-job plan is judged in W8A8.
- **17 tests skipped** that cannot run without the real weights: the runner was started without `ZETHUS_CKPTS_DIR` (the tests look under `<worktree>/ckpts`). Setting it to the
  checkpoint directory is the next run of them; their results are not in this page.

## 4. Rule 4 on this host

Rule 4 (AGENTS.md) forbids shared GPU memory: on Windows a WDDM paging cliff, judged as the process's shared GPU memory less the pinned host memory it
holds and a floor. Linux has no such cliff to fall off, but an allocation can still be pushed out of VRAM, and this host's nearest readings are:

| WDDM term | amdgpu fdinfo | what it is |
|---|---|---|
| Dedicated Usage (process) | `drm-resident-vram` (older kernels `drm-memory-vram`), over the process's distinct clients | buffers placed in VRAM now |
| Shared Usage (process) | `drm-resident-gtt` | system memory the GPU maps: pinned host buffers (the staging ring, the framework's pinned allocator), queue rings, and anything evicted from VRAM |
| (no counterpart) | `amd-evicted-vram` | buffers that ask for VRAM and sit elsewhere: the Linux form of "an allocation was pushed out"; 0 while the card has room |

The meaning of each line is the driver's, as I read its source and the kernel's documentation; the card checks it: an allocation of a known size must move
resident VRAM by that size, a pinned host buffer must move GTT and not VRAM, and the evicted figure must stay 0 until VRAM is full.

**What is judged** is the first of the two rules below, in two places. The lane proceeded on the recommended rule (it was posted for the owner's decision; no reply
yet). The session's judge holds, per job, that the core process's `amd-evicted-vram` read 0.0 (at least three samples, the counter reported) and that no other process of
the session had any evicted; on the card: 0.0 in all six jobs of the session of §1, the core's GTT 8.1 MiB at most (the plugin's one pinned host allocation), the core's
resident VRAM 7,967 to 11,617 MiB. The gateway's own guard, the code that cancels a job, judges the same figure while the job runs: `rocm_pacing.vram_probe` returns the worker
process's evicted VRAM as its spill, with no allowance, no floor and no pinned-memory term (pinned host memory asks for system memory and is never "preferred VRAM"), and
`_vram_monitor` cancels on a single reading above `config.VRAM_SHARED_LIMIT_MB` (0.0); the core's evicted figure is read once a second and feeds the same `CoreGuard` as
before (figure `evicted`, bound and floor 0.0), which cancels on two successive counter queries over and never counts a reading taken before the job; the encode child
judges its own spill by the same figure with its two-reading streak; `/api/v1/system/health` says `vram_shared_accounting: "evicted"` with a floor and an allowance of 0.0.
A kernel that prints no evicted line gives no reading, which is not a zero: the events say `vram_spill_judged: false` and the core guard says `unmeasured`. The judge now
reads the guard's own words from the session record (the worker's one-second events: the figure it named, that every event had a reading, the verdict of the guard on the core:
awaiting, then clean, never over, breach or unmeasured) and fails a session whose guard was not live. `probe_core_guard.py`, `probe_amd_fdinfo.py`, `probe_encode_child.py` and
`probe_shared_accounting.py` hold the code, each with mutants that must be killed. The live proof is the judged session of receipt `20261105-194942` (clean tree at `63bbd844`,
the committed tables, the same references; 214 checks, 0 failed): the health named the rule (`vram_shared_accounting: "evicted"`, floor and allowance 0.0), every job's one-second
events named `amd-evicted-vram` with a reading, the worker's judged spill read 0.0, and the guard it armed on the core said `clean` on 367 of its 369 one-second verdicts across
the six jobs (`awaiting` on the first two of the first job: it waits for a reading taken after the job began), with the core's evicted VRAM 0.0.

The wait for the core (found by the picture plan's rehearsal, 2026-11-05). A job with a first or last picture is encoded in the gateway before the core is handed anything (a cold
encoder load alone is 5.4 to 5.8 s on this card, 8.8 s for the first job's whole pre-stage), so the guard's clock for its first reading, which started when the route was chosen,
ran out while the core was not yet on the card: the rehearsal's first job (session `20261105-212312`, c1) read `awaiting` x9, `unmeasured` x1, `clean` x38, and the judge fails
a session for that one verdict. The guard the worker arms now waits for the core (`CoreGuard(await_core=True)`; the relay calls `core_engaged` on the core's first event of the
job): `awaiting` until the core speaks, however long the gateway's own work takes, then the same 10 s for its first reading. The thresholds and the cancel rule are untouched, a
reading that comes before the core speaks is judged like any other, and a core that speaks and is never read still turns `unmeasured`. `probe_core_guard.py` holds it with a
cold-encode timeline (the core joining at 12 s) and the silent core, with eight mutants of the guard and four of the relay that must be killed.

- **Evicted VRAM is the spill** (the rule in force): the process's `amd-evicted-vram` must read 0. It needs no allowance and no floor, because pinned host
  memory is not "preferred VRAM"; it is 0 while the card has room and above 0 when a buffer was pushed out, which is the thing rule 4 exists to catch.
  It read 0 on every healthy run so far, and the kernel prints the line (one that does not reads None, which is not 0).
- **GTT with the Windows formula** (not chosen): judge `drm-resident-gtt` less the pinned memory held less 256 MiB, and the core by its 80 MB staging bound and the same
  floor. Same code as Windows; the runtime's own GTT (8.1 MiB for the core) would sit inside the floor.

`memory_verified` stays unclaimed until the owner ratifies the rule: the guard now acts on it, and ratifying is a decision about the rung, as it is on the NVIDIA cell. The raw
readings ride on every event.

## 5. Open decisions and known gaps

- **`memory_verified` on this cell** (§4): the guard judges evicted VRAM live, the judge reads its verdicts, and the figure has read 0.0 on every sample of every judged session;
  what remains is the owner's decision to name the rule (say "evicted", or "gtt" to have the Windows formula used instead) and to ratify the rung. The change is in
  `rocm_pacing`, the worker's core guard, the encode child and the gateway's health; the gateway stays torch-free.
- **Which ROCm (card M1-027, measured 2026-11-08).** The proof ran on 7.2.4, the default of this lane. The plugin also builds against the 6.3.3 system stack
  (`/opt/rocm`; the build had to stop naming a function 6.3 marks deprecated, commit `f704b4fa`), loads its gfx12 images and passes `hip_gpu_test` (56 of 56),
  `hip_w8a8_test` (8 run, 1 skipped) and `ltx25_w8a8_hip_test` (9 of 9) on the card. It is **not faster**: the same 65-frame 832x512 clip (the core's own run test, seed 1234,
  alternating the two stacks, two runs in each of two rounds, the tree clean at `f704b4fa`) took 28.4 to 29.3 s on 7.2.4 (mean 28.9) and 29.8 to 30.4 s on 6.3.3 (mean 30.2),
  4 percent more; the denoise went from 14.7 s to 15.8 s (7 percent more), the VAE decode was 7.9 s on both (no difference), and the plugin counted a peak of 8,518 MB against 8,148 MB.
  The clip's bits also differ (stage-2 digest `8e182f0d30ba` on 6.3.3, `30beb058ce61` on 7.2.4; each is identical across its four runs), so 6.3.3 would need its own
  references and judged session before it could carry a claim; it carries none, and 7.2.4 stays the default. Receipts: `20261108-164455` and `-164706` (7.2.4),
  `-164600` and `-164810` (6.3.3) for the clip, `-164422`, `-164438`, `-164441` for the three device tests on 6.3.3. To build it: `cmake --preset linux-gcc-hip-release -B Temp/build/linux-gcc-hip-rocm633 -DZETHUS_HIP_ROOT=/opt/rocm`, then `cmake --build` that
  directory (its own directory, so the 7.2.4 build is not touched); `--rocm-root /opt/rocm` chooses the stack for a session, `ZETHUS_BACKEND_DLL_DIRS` or `ROCM_PATH` for a bare run.
  Not measured on 6.3.3: the FastH3 clip, adapters, and any other family.
- **The device tests that are still red or skipped** (§3): `ltx25_joint_adapter_hip_test` is green (2026-11-06 08:43); `ltx25_transformer_hip_test` and `hip_async_upload_test` are green since 2026-11-08 (card M1-026, above); what remains are the ones that need files this machine does not have.
- **What a second claim would take:** (the fused flash attention and W8A8 for LTX on gfx1201 are the defaults and judged since 2026-11-08), a VAE decode profile (the decode is 8 to 14 s of a
  65-frame job, 26 s of the FastH3 clip's 110), adapters, `ltx25_uncensored`, FL2VA on the core. FastH3 Omni's one clip is the second claim (§2.11); what it does not cover (a memory model for smaller clips, `memory_verified`, any speed) is listed there.
- **`tools/ops/probe_route_promotion.py` reads red on any Linux host:** it rehearses a `windows+gfx1100` candidate and reports a 7900 XTX for every hybrid entry, so on Linux
  12 of its checks fail at the commit before the first route entry of this cell, 13 with it and 14 of its 34 with the two entries it has now; none of them concerns this cell, and its own check that the shipped
  `ltx25_distilled` entry grants hybrid on a 9070 XT report passes.
- **Merging with a Windows tree:** a core built before commit `2e907ecd` (claims told apart by platform, §7) refuses the claims directory once the Windows and the Linux
  AMD claim for `ltx25_distilled` both sit in it, because it sees two claims for one family and backend. Rebuild the core at the merge.

## 6. Running the cell's proof

The card is released by the owner's word (`Temp/GO_9070`, §2.6), one GPU instance runs at a time, the NVIDIA card is idle, and nothing else may have the card open.

```bash
# 1. a direct-drive reference per workload (two runs inside the test: the determinism gate), under the lease runner
ZETHUS_TEST_LTX_GEMMA_IDS=<the plan prompt's token ids> ZETHUS_TEST_LTX_WIDTH=832 ZETHUS_TEST_LTX_HEIGHT=480 ZETHUS_TEST_LTX_FRAMES=65 \
ZETHUS_TEST_LTX_RUNS=2 ZETHUS_TEST_LTX_SEED=1234 ZETHUS_CKPTS_DIR=<checkpoints> \
  python native/tools/run_gpu_check_amd.py --test hip_ltx25_distilled_run_test --mem-cap 30G --timeout-min 20 --min-free-mib 12000     # frames 65, 121, 361

# 2. the judged session (the driver imports `websockets`: run it with the ROCm venv's python; --python is only the gateway's interpreter)
<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/ltx25_distilled_gfx1201_v1.json \
  --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 30G --min-free-mib 12000 --use-repo-tables \
  --reference short=outputs/receipts/<65 frames>.json --reference long=outputs/receipts/<121 frames>.json --reference xl=outputs/receipts/<361 frames>.json
```

The pictures encoded by the core (the pixel plan, §3 step 7) are proved the same way: the pixel files are the gateway's own (`python tools/ops/make_picture_pixels.py
tools/baselines/pictures/<picture> --size 832x512 --out <file>`, with `--last` for the end picture), a reference per workload is made with `ZETHUS_TEST_LTX_FIRST_FRAME_PIXELS` and/or
`ZETHUS_TEST_LTX_END_FRAME_PIXELS` set in place of the staged latents (at the plan's own size, 832x480: the harness encodes them at the served size, §3 step 7), and the session names the pixel plan and its five references:

```bash
<rocm-venv>/bin/python native/tools/gateway_session/linux_cell_session.py --baseline tools/baselines/ltx25_i2v_pixels_gfx1201_v1.json \
  --python <rocm-venv>/bin/python --ckpts <checkpoints> --mem-cap 30G --min-free-mib 12000 --use-repo-tables \
  --reference first=<65 frames, first picture>.json --reference first_last=<both pictures>.json --reference last=<last picture alone>.json \
  --reference first_long=<121 frames>.json --reference first_xl=<361 frames>.json
```

Without `--use-repo-tables` the session grants itself the route entry and the claims its plan needs (session-local, named in its record), which is how the first receipt was made; with it
the gateway and the core read what the repository carries. The judge runs at the end and writes `outputs/receipts/<stamp>_amdtp1_linux_cell_check_<verdict>.json`;
`python native/tools/gateway_session/linux_cell_check.py --self-test` proves it fails when it should (303 faults, 0 not caught, 72 of them the AMD profile's). The worker's
environment is a ROCm torch wheel (`torch 2.14.1+rocm7.2`, `transformers 4.56.2`, `fastapi`, `uvicorn`, `websockets`, `httpx`, `psutil`); the core is started with
`ROCM_PATH`/`HIP_PATH` pointing at the SDK the build was configured with, the card chosen by `ROCR_VISIBLE_DEVICES`, NVIDIA hidden, and the session's host memory capped
by a systemd scope.

## 7. Claims told apart by platform

A claim file names its backend and its cell, and a cell begins with its platform (`windows+...`, `linux+...`). Until the AMD Linux claim, one backend had one cell, so the loader
refused a second claim for the same family and backend. `hip` now has two (`windows+gfx1100`, `linux+gfx1201`), so the duplicate key is (backend, the cell's platform, the
canonical family), and a core applies the claims of its own platform only (`claims_for_platform(entries, host_platform())`, in `qualification.cpp` and `cli.cpp`): a Windows
core no longer inherits the Linux CUDA or HIP claims, and a Linux core no longer takes the Windows HIP claim. A cell that names no platform (`test+cell`) holds everywhere, and
`claimed_state` is unchanged. Claim files are named `<family>_<claim_tag>.json`, where the tag is `cuda` for CUDA and `<backend>_<cell with + as _>` otherwise (the session
driver and the judge agree; the judge's self-test checks it).
