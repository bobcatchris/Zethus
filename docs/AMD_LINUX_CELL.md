# The AMD Linux cell: `linux+gfx1201` (Radeon RX 9070 XT)

One page for whoever runs, extends or doubts the AMD side of the Linux port: what is claimed (nothing yet), what exists without a card and how it was
checked, what the first day on the card is and why it is ordered the way it is, and what is still the owner's to decide. Written by the AMD TP1 lane
(the twin of [NVIDIA_LINUX_CELL.md](NVIDIA_LINUX_CELL.md); [NATIVE_BACKEND_ARCHITECTURE_PLAN.md](NATIVE_BACKEND_ARCHITECTURE_PLAN.md) is the plan
both follow). Every check below is a compile, a CPU test or a CPU emulation: **no device node of the card has been opened and nothing has run on it**.
Where a figure comes from a reading of documents or of a driver's source and not from the card, it says so.

## 1. What is claimed, and what is not

| | |
|---|---|
| Cell | `linux+gfx1201` (`routing.capability_cell`: Linux, ROCm backend, a 9070 XT; AMD cells carry no tensor-parallel suffix). TP1 = one card, one process |
| Card | Radeon RX 9070 XT (RDNA4, gfx1201), 16 GB, PCI `0000:03:00.0` on the development machine |
| State | **no claim.** There is no `linux+gfx1201` entry in `backend/app/engine/ipc/native_routes.json` and no qualification file; the release evidence lists the cell as not claimed. Everything a CPU can reach on the ladder (plan §2.3) stops at `build_verified` |
| Routes | none. A job on a 9070 XT runs on the Python worker (the compatibility route) or on nothing |
| Lives in | branch `swarm/amd-tp1/prep`; the parts are listed in §2 |

Not claimed, and why: that any kernel runs on the card (`operator_verified` needs the HIP plugin's own device tests on it); that the RDNA4 attention
kernels agree with the host reference there, or are bit-identical to Triton on gfx1201 (they are on gfx1100, `docs/NATIVE_ATTENTION_VEDA_VSA.md`; on
RDNA4 the hardware's order of summation inside a WMMA is the open part); any speed; any memory figure; `memory_verified` (the ladder's "zero-spill
gates passed" has no definition on this host yet, §4); any other RDNA4 part (9070, 9060) or any other AMD card. The plan keeps the gfx1100 and gfx1201
implementations and qualification records apart on purpose; nothing here edits what is qualified for gfx1100.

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
carry gfx1201 kernels (56 and 239 files, against 56 and 297 in 7.2.4). Whether it loads these images is only known on the card.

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

### 2.4 What a process holds on the card (the counters)

On Windows the engine reads the OS's per-process GPU counters. A Linux host with an AMD card has no such service, but the amdgpu driver prints one block
of statistics per open DRM file into `/proc/<pid>/fdinfo/<fd>` (`Documentation/gpu/drm-usage-stats.rst` and the driver's own `amd-*` keys).
`backend/app/engine/amd_fdinfo.py` reads them (standard library only; it reads the descriptor symlink and the fdinfo file and never opens a device node):
per process, the resident VRAM, the GTT, the evicted VRAM, over the distinct clients `(drm-pdev, drm-client-id)`; who has a card open; and which
`zethus-core` is this card's. `rocm_pacing` uses it on a ROCm Linux host for the dedicated figure of the worker and of the core, and `worker.emit` stamps
the raw readings on every event (`vram_gtt_process_mb`, `vram_evicted_process_mb`, `vram_counter_source: "amdgpu_fdinfo"`, `vram_spill_judged: false`).
`python tools/ops/probe_amd_fdinfo.py [--self-test]` checks it (71 checks over text fixtures and fake `/proc` trees; nine mutants, all killed).
The fixtures are written from the documented format, not captured: the first process on the card is where a real kernel's lines are read. What these
figures are, and what is **not** judged on them yet, is §4.

### 2.5 The Triton Q4_K/Q6_K kernels

Code generation only, no device: the Prompt+ kernels compile for gfx1201 under Triton 3.7.0 and 3.9.0 (the Prompt+ paragraph of NVIDIA_LINUX_CELL.md §2.6).
They have not run on a Radeon.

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
procfs and a shell script for a test binary: 98 checks, and 34 of 34 mutants (a release not required, a foreign holder ignored, the card chosen by index 0 or
by node number, the lease held in a dry run or never, a timeout killing only the child, a hung child called finished, a run with no counted tests passing, and
the rest) read red.
What that does not cover: the fixtures are the files' documented formats, not captures. The KFD `properties` lines, `mem_info_vram_*` and the claim that
the ROCm index is the n-th GPU node are read for the first time on the card, and the first receipt's `rocr_index`, `unique_id` and the architecture the
plugin reports (`gfx1201`) are that check.

## 3. The first day on the card

Nothing opens the card until the owner says so (the lane's own rule, and it follows the standing rule that nothing may disturb the other service on
this machine's AMD side; on the development machine the card was held by that service, about 15 GB of the 16, at the last read). The order is fixed so
that each step answers one question and stops on a red:

1. **Pre-flight.** The owner's release goes into `Temp/GO_9070`, then `python native/tools/run_gpu_check_amd.py --status-only` (§2.6) says whether the card
   is free: nobody else on it, enough VRAM, no VRAM held by a process it cannot read. The device tests then run through the same script, one at a time,
   under its lane lock (`--test hip_gpu_test`, and so on), each leaving a receipt.
2. **The plugin on the runtime.** The plugin finds the runtime (`ZETHUS_BACKEND_DLL_DIRS`), a context opens, `ContextInfo.architecture` reads `gfx1201`,
   and the three code objects load (this is where code object version, §2.2, and the 6.3.3 question are answered). `hip_gpu_test`.
3. **The operations.** `hip_gpu_test`, `hip_row_norm_test`, `hip_head_rope_test`, `hip_w8a8_test`, `hip_memory_counter_test` against the host references.
   `operator_verified` for the operation kernels.
4. **The attention kernels.** `hip_veda_test`'s device cases: agreement with the host reference inside the bounds in §2.3 (the first rung for the RDNA4
   pair), the register band for gfx1201 (150 to 185 VGPRs), and then, and only then, a gfx1201 golden captured from Triton on this card (the gfx1100
   capture cannot be reused: its summation order is that chip's). Speed is read after, from the same binary.
5. **The core's own harness** (`graph_verified`), then **the gateway session** on one family (`e2e_verified`), then the memory decision of §4.

Every step writes a receipt with the counters of §2.4 beside it, so §4 can be decided from numbers.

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

**What is judged today: nothing.** The shared figures `rocm_pacing` returns stay 0.0, so the spill the guard cancels on is 0.0 by construction (as on a
Linux NVIDIA host), the core guard reads `unmeasured` (its reading is not written, so it can never read `clean` on a number that judged nothing), and
every event says `vram_spill_judged: false`. The reason is that nothing has run on the card: what a healthy run reads for GTT is unknown (the runtime's
own queues and the pinned ring are in it), and a rule calibrated on a guess would cancel good jobs or pass bad ones.

Two rules are ready to be chosen from the first card's numbers, each a change of a few lines in `rocm_pacing`:

- **Evicted VRAM is the spill** (recommended): the process's `amd-evicted-vram` must read 0. It needs no allowance and no floor, because pinned host
  memory is not "preferred VRAM"; it is 0 while the card has room and above 0 when a buffer was pushed out, which is the thing rule 4 exists to catch.
  Needs from the card: that it reads 0 on a healthy run (and the kernel prints the line; one that does not reads None, which is not 0).
- **GTT with the Windows formula**: judge `drm-resident-gtt` less the pinned memory held less 256 MiB, and the core by its 80 MB staging bound and the same
  floor. Same code as Windows; needs the card to say whether the runtime's own GTT fits in the floor.

Either way `memory_verified` stays unclaimed until the owner picks one and a clean run reads it. The raw readings ride on every event until then.

## 5. Open decisions and known gaps

- **The card window.** Who says "go", and when the service that holds the card (about 15 GB at the last read) is not on it. Until then every step in §3 waits.
- **Which ROCm the runtime comes from.** The build is 7.2.4; the 6.3.3 system stack names gfx1201, carries its BLAS kernels and, with §2.2, should load the
  images. Either is a choice of `ROCM_PATH` or `ZETHUS_BACKEND_DLL_DIRS`; 7.2.4 is the default here.
- **The Linux spill rule** (§4).
- **Cell-aware tools.** The device-test runner exists (§2.6). `native/tools/gateway_session/linux_cell_check.py`, `linux_cell_session.py`, `linux_h3_check.py`
  and their baselines are the NVIDIA lane's: the board sampler is `nvidia-smi`, the baselines are sm_120 measurements, the claims they grant are CUDA's. An AMD
  session needs its own board sampler (the runner's sysfs reading is the starting point), its own baselines (frozen from the first judged runs) and its own
  claim files; none of that can be made before the card has run.
