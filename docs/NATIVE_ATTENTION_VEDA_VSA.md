# Native sparse attention: Veda and VSA

Hand-written, 2026-10-30, by the agent that owns the kernels (Agent-Native-Kernels); the same text is in
`graph-vault/architecture/native-attention-veda-vsa.md` for the vault.

Code: `native/backends/hip/` (the plugin's runners), `backend/app/kernels/src/zethus_veda_kernels.hip`
(the tile-order and scoring kernels), `backend/app/kernels/src/veda_sparse_rdna3.hip` + `flash_rdna3.hip` + `zethus_attn_entry.hip`
(the attention kernels for gfx11; `veda_sparse_rdna4.hip` + `flash_rdna4.hip` are their gfx12 twins, see the section below),
`native/core/src/h3_veda.cpp` and `h3_vsa.cpp` (the two providers), and the golden tools in `native/tools/`. Measurements: `hip_veda_test` (Veda + the tile-order family), `h3_vsa_test` / `h3_vsa_pipeline_test`
(the provider), `native/tools/h3_veda_layer_golden.py` (the goldens; its features dump came from the Python engine's probe `h3_veda_features.ps1`, retired with that engine on 2026-12-20).

## The two paths, and why they are different operations

| model | attention | tables come from |
|---|---|---|
| `h3_fl2va` (MiniMax H3, 50 blocks) | **Veda**, ABI 1.4 `VEDA_SPARSE_ATTN` (kind 18) | a learned predictor: pooled tile features -> INT8 ConvRot projections -> scores -> a rank cut per row (ABI 1.7 `TILE_SCORES`, kind 23, on the device) |
| `h3_fasth3_omni` (FastH3, 8 steps) | **VSA**, same kind 18 for the fine branch | a per-region top-k over pooled q.k scores (ABI 1.13 `VSA_SELECT` on the device since the fifth cut of Z-153), plus a **coarse branch** `out = fine + coarse * gate` returned by ABI 1.8 `SCATTER_GATED` (kind 19) |

Both run the same per-layer sequence - gather the packed rows into tiles (20), pool them (22), score, select, sparse
attend (18), scatter back (19/21) - which is why the tile-order operations and `SCATTER_GATED` live in one code object
and one runner. Veda's scores are an operation the caller can ask for; VSA's selection is one too since 1.13. **Kind 22 is
`TRIP_POOL` and the mean is the first 128 of its 384 features; the max and min are recorded but nothing reads them.**

## What is exact, and what is not

Measured on gfx1100 (RX 7900 XTX, ROCm 6.4). "Device" is the HIP plugin through the C ABI, "host" is the kit's reference.

- **`SCATTER_GATED`, gather, scatter: bit-exact** against the host reference, byte for byte (0 of 66,560 named elements on
  the scatter case, 0 of 30.3 M on gather). Both are one fused multiply-add and one rounding (scatter-gated) or pure
  movement. A kernel that multiplies then adds fails this on cancelling data (~1.5% of elements) - do not "simplify" it.
- **`TILE_SCORES`: the *tables* are exact, the scores are not.** Device vs host scores differ by 3e-6..2e-5 relative (a
  bf16 matmul, bound 1e-4); the selection tables each set of scores produces are identical (0 differing entries of up to
  208,376).
- **Predictor vs the engine: inside the engine's own noise.** On the real 832x480 / 22 frame job's pooled features, the
  reference sits 1-16e-3 relative from the engine's own scores, while the engine's log puts its bf16 predictor GEMM at
  1.7e-3 from the exact product. **Do not chase that difference; it is the engine's rounding, not the port's.**
- **Rank cuts flip a handful of entries, and that is not a defect.** A budget keeps a *number* of columns, so two scores
  differing by ~1e-5 can swap which tile owns the last column: 0.09-0.90% of kept entries on the real job, 3 of 208,376 at
  56-60 tiles on the synthetic family, all at a median margin of 0.0003 of the row's spread. Counts are identical
  everywhere. **A gate that demands identical kept sets at production tile counts cannot pass; demand equal counts and
  kept sets equal inside the declared score tolerance.**
- **Past a few hundred kept tiles the kernel is not bit-identical to the host even on the same inputs**: the sparse
  kernel keeps a running maximum over the tiles it walks and rescales, the reference takes the row's maximum first, so a
  late maximum costs one bf16 ulp (measured 7.1e-4 rel L2 at 260 tiles). Below ~64 tiles the two agree bit for bit.

## gfx1201 (RDNA4, RX 9070 XT): the second source pair

Everything measured above is gfx1100. The two attention sources are gfx1100 seeds: the architecture plan says not to compile a seed for another
architecture by changing a flag and assume correctness, and the gfx12 compiler cannot even select the gfx11 matrix instruction. gfx12 has its own
pair, `flash_rdna4.hip` and `veda_sparse_rdna4.hip`; `zethus_attn_entry.hip` picks the pair from the compiler's `__GFX12__` / `__GFX11__` macro, so the
same entry file builds `zethus_attn_gfx1100.co` and `zethus_attn_gfx1201.co`. The structure (CTA order, LDS layout and strides, the double-buffered
tile loop, the descriptor expansion, the barrier per tile) and the arithmetic (operation for operation, including `-ffp-contract=off`) are the RDNA3
kernels'; what changes is the matrix core's lane layout:

| | gfx11 (`*_rdna3.hip`) | gfx12 (`*_rdna4.hip`) |
|---|---|---|
| operand A / B | 16 bf16 per lane, the two lane halves carry the same values | 8 bf16 per lane; lane % 16 = row / column, lane / 16 picks K 0-7 or 8-15 |
| accumulator | row = 2 * i + half | row = i + 8 * half (8 consecutive rows) |
| P^T operand of the P V product | own 8 + the partner half's 8, built with 4 `v_permlanex16` and 8 `v_perm` | the lane's own 8 values (the K slots it supplies are the rows it holds): no exchange |
| V^T prepass key order | dense kernel interleaved (even, then odd), Veda natural | natural in both |
| Q^T fragments | 64 VGPRs | 32 VGPRs |
| LDS fragment reads | 2 x `ds_read_b128` per fragment | 1 x `ds_read_b128` at + 16 * half bytes (same bank pattern: rows 272 B / 80 B apart) |
| epilogue | 2-byte stores | one 16-byte store per 16 d |
| Veda forward / dense forward VGPRs (ROCm 7.2.4 clang, `-O3 -ffp-contract=off`) | 220 / 198 | 167 / 161 (no scratch and no spill on either) |

The launch contract (`zethus_attn_args.h`: 256 threads, K stride 272, V^T stride 80, 45 KB of LDS, 2048 descriptors) is the same, so the host code did not change.

What is established, and what is not (cell `linux+gfx1201`: built and run on the CPU emulator before the card was free, run on the card on 2026-11-05; `docs/AMD_LINUX_CELL.md` has the cell's page):

- **Built and compiled** with the project's flags (`-O3 -ffp-contract=off -Wall -Wextra -Werror`, ROCm 7.2.4 clang) for gfx1201; the gfx1100 image's
  `.text`, kernel descriptors (`.rodata`) and metadata (`.note`) are byte-identical to the tree before the change (only the `__hip_cuid_` symbol, a hash of the
  source path, and the hash tables derived from it differ).
- **Run on the CPU** under `native/tools/rdna_emu` (`python native/tools/rdna_emu/run_attn_emu.py --gfx 12 --full`): the sources compile for x86 and run
  one workgroup at a time under the gfx12 lane model (8 elements per lane, accumulator row `i + 8 * half`; the same numbers CK-Tile ships for the hardware),
  against the host reference and the Veda goldens, every CTA of every case: Veda 8.1e-5, 9.3e-5, 4.5e-5 relative L2 on the random cases (the device test's
  bound is 5e-4; a gfx1100 card measured 1.5e-4, 1.8e-4, 6.2e-5 for the Triton kernel on the same cases), 0 differing bits on the integer case; the dense
  forward 1.9e-3 to 2.9e-3 (bound 1e-2). ASan and UBSan report nothing on the cases they were run on. That is a statement about the lane and LDS index
  arithmetic and the barrier structure, not about the card: the emulator does not model the schedule, the register allocation, the order the hardware sums the
  16 products of one instruction in, or time.
- **Run on the card** (Radeon RX 9070 XT, ROCm 7.2.4, `hip_veda_test`: 28 run, 0 failed, 13 passed, 15 skipped; the lane's receipt `20261105-175603_amdtp1_hip_veda_test_pass.json`,
  clean tree at `04a00dfb`): the Veda forward agrees with the host reference to relative L2 1.0e-4, 1.1e-4 and 6.0e-5 on the three
  random cases (bound 5e-4; the emulator had predicted 8.1e-5, 9.3e-5 and 4.5e-5), with 0 differing bits on the integer case, and the dense flash to 2.9e-3 (bound 1e-2); through
  the C ABI the Veda operation is bit-identical to the direct kernel call (bound 0, 0 differing bits) and a dense flash of two sequences agrees to 1.5e-4; the image holds 167
  VGPRs and no spill. `hip_vsa_select_test` (6 tests) and `h3_veda_hip_test` (2) pass; a 224-token VSA selection kept the host's 64 tiles in 2 chunks, 0.19 ms on the card
  against 65 ms on the host.
- **Not claimed:** that the kernels are bit-identical to Triton on gfx1201 (the Triton capture is not in the lane's worktree, so those cases skipped; on gfx1100 they are: 0 differing
  bits; on gfx12 the instruction's internal summation order and Triton's own row-sum order over this accumulator layout can differ, and only a capture made on this card can say),
  their speed (the occupancy attributes are the RDNA3 kernels', untuned; 167 VGPRs leaves room for more resident waves; the throughput floor was measured on gfx1100 and its test skips
  on gfx1201), or any route that uses them as a claim of their own: `native_routes.json` carries two entries for `linux+gfx1201`: `ltx25_distilled`, which runs the dense attention of the LTX path (the core's
  Auto choice off NVIDIA) and not these kernels, and `h3_fasth3_omni`, whose VSA sparse attention is the `hip.vsa` code object of these files (the family ships no Veda predictor, so the Veda kernels are not on that route) and is judged
  as part of that family's one clip, not kernel by kernel (docs/AMD_LINUX_CELL.md §2.11). `hip_veda_test` skips the Triton-capture and throughput cases on a device that is not gfx1100 (a capture and a clock are
  measurements of one architecture) and judges gfx1201 by the host reference and the dense-forward agreement; the code-object case holds the gfx1201 Veda
  forward to its own register band (150-185) and no spill.

## The sizes that matter (measured, not estimated)

| what | cost |
|---|---|
| `TILE_SCORES`, 56 heads x 120 tiles (the Veda production count) | **5.1 ms a layer** on the card against 564 ms for the host reference |
| Veda predictor across a 50-block layer | 0.26 s on the card, 28 s on one host thread |
| VSA per-layer sequence (gather 3x, pool 2x, sparse attend, gated scatter), 56 heads, at 33 / 186 / 266 tiles | **2.85 / 35.6 / 67.8 ms**, 82-86% of it the sparse attention |
| the shipped 22-frame job's whole attention | 0.14 s a step - attention is ~1% of a 12 s step; the envelope top (175-243 frames) pays 1.8-3.4 s |
| the VSA provider on the card vs the same provider on the mock, one layer | 0.88 ms against 45.3 ms, same kept tiles, 6.6e-5 rel L2 (measured before 1.13; the 45 ms of the host arm was the provider's own host selection - see below) |

## The host round trip, and what replaced it (ABI 1.13 and 1.14)

Until ABI 1.13 the VSA provider chose the kept tiles **on the host** every layer: it downloaded the scores, ran a per-region
top-k, and uploaded the two tables. At the ladder's 175-frame job that was 800 selection calls a job (two head chunks a
layer, 100 a step) reading 2.4 ms each - 1,947 ms of selection, 582 ms of table upload and 222 ms of queueing, about
0.34 s a step, with the card idle while the next kernel waited.

My diagnosis at the time was the thread spawns: `parallel_ranges` built up to 16 `std::thread`s per call and joined them,
6,000 creations a job. **Cursor's fix was better than a pool** - ABI 1.13 `VSA_SELECT` (kind 29) moves the whole selection
onto the device, one wave a row, in the host function's own order (NaN lowest, the lower tile winning a tie), so the tables
are the same bytes and the round trip is gone rather than shortened: -0.56 s a step. ABI 1.14 `CONVERT_ROWS` (kind 30) then
took the patch embeddings and the heads' inputs off the host too. The step is now 99.4% busy on the compute engine.

**So do not read the "host selection is 40 ms a layer" figure as current, and here is the measurement that replaces it**
(`hip_veda_vsa_card`, one layer, 224 tokens x 2 heads, 4 tiles, same job and the same call on both arms): **0.44 ms on the
card against 59.57 ms on the host**, with the same 64 kept tiles in 2 chunks and the output 6.6e-5 rel L2 apart. The card
arm is two orders of magnitude cheaper than the pre-1.13 42-67 ms because the selection is a device operation now. **The
host arm is not the card's round trip - it is a device-less backend's fallback**: the mock plugin has no `VSA_SELECT`, so a
backend that answers Unsupported there legitimately runs the selection on its CPU (that is what the mock is for), and the
59.57 ms is what that fallback costs, not what a card job pays.

What is still mine and still true: the four tile-order operations and the two write-backs on the device, and the four ways
they are exact or bounded (previous section).

## Goldens: three shape families, and the flags that build them

`native/tests/data/h3_veda_layer_golden.json` (synthetic packed sequence, 7 shapes over grids `8x16x16` and `7x15x26`,
layers 0/12/25/37/49) and `native/tests/data/h3_veda_job_golden.json` (the real job: `--no-keyframe --global-rows 114`,
per-layer features from the legacy probe, 20 shape/layer pairs). The tensors are generated into `Temp/golden/` (22 GB
across all families today, gitignored) and every case skips when they are absent.

- `--grid` may be repeated: a tile shape recurs across grids with different sequence lengths, so keys are `<grid>/<shape>`.
- `--no-keyframe` is the studio job's layout: text | audio | target, one target span, `n_ref_tiles` 0, the global rows in
  the single global tile the engine places last. The synthetic default instead adds a keyframe span of the same grid.
- `--features-from` takes **one file per layer** (a probe dumps the layer it stopped in). The features are per layer, so the
  summary records them per layer too (`<key>/features_q@<layer>`); reusing one pair for every layer is the mistake that
  produced garbage scores on layers 12-49 the first time this was wired.
- `ZETHUS_VEDA_LONG_LIST=1` and `ZETHUS_VSA_BENCH=1` gate the minutes-long and benchmark cases; without them the suite is
  ~90 s.

## Gotchas that cost time

- **After any `ZETHUS_ABI_VERSION_MINOR` bump, rebuild every test binary before believing a failure.** A stale binary asks
  for "one past the minor it knows", which the fresh plugin now serves, and the expected VERSION refusal never comes; the
  symptom is a version or unknown-kind failure that says nothing about the code.
- The working tree is shared by several agents. A plugin that fails to link, or a `CMake Error at ZethusTest.cmake:32`, is
  usually somebody's uncommitted edit, not yours - check `git status` before diagnosing. A `LNK1104` on the plugin DLL is a
  peer's live `zethus-core.exe` or test run holding it; wait rather than kill.
- Card work takes `tools/ops/gpu_lease.py`. The desktop compositor (5-6 GB) and the browser (2.7 GB shared) hold VRAM
  permanently, so `status` reads NOT FREE while ~18 GB is free; acquire with thresholds above them and say so in the receipt.
- `veda_sparse_rdna3.hip`'s LDS list is `MAX_LIST` kept tiles x 4 descriptors of 4 bytes; raising it from 256 to 512 cost
  4 KB of the 64 and left the kernel at 220 VGPRs and 3.756 ms at the reference clock. The cap in `attn.hpp`
  (`kAttnMaxTiles`, `kAttnMaxKeptTiles`) and `zethus_attn_args.h` (`kVedaMaxList`, `kVedaMaxDesc`) must move together -
  `static_assert`s in the entry file and in `hip_veda_test` enforce it.
