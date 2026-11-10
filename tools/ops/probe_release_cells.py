"""Phase 5 release cells: what the release claims, and every cell it does not (Z-255).

The release claims **one** capability cell - `windows+gfx1100`, hybrid routes - and four
family x quant x attention combinations inside it (Z-250 to Z-253). Everything else is *not
claimed*, and this probe exists so that "not claimed" is a stated list rather than an
inference a reader has to draw from what happens to be on disk.

A cell promoted after that matrix was written is a row of `ADDED_CLAIMS`: the cell, the family
and the route's limits, written here so the promotion is a decision a reader sees and not a JSON
edit. The probe refuses an added claim whose qualification file names no receipt. The added
claims so far are `ltx25_distilled`, `ltx25_uncensored`, `h3_fasth3_omni`, `h3_fl2va`, `h3_fasth3_omni_w4a8`, `h3_fl2va_w4a8`, `h3_eros` and `h3_ref2va_w4a8` on `linux+sm120+single` (the NVIDIA TP1 lane,
RTX 5070 Ti, CUDA) and `ltx25_distilled`, `h3_fasth3_omni`, `h3_fasth3_omni_w4a8`, `h3_fl2va_w4a8`, `h3_ref2va_w4a8`, `h3_eros`, `h3_fl2va` and `ltx25_uncensored` on `linux+gfx1201` (the AMD TP1 lane, Radeon RX 9070 XT, HIP); each is e2e_verified and nothing more (except
`ltx25_uncensored`, performance_qualified on the Linux memory rule, see its row), and the release owner ratifies the rows (the
wording of the matrix is his; the entries are this file's). To withdraw one: delete its entry here and
the route entry and claim file it names, or set the claim file's state to build_verified.

A stage of the core (IPC 1.4: the Gemma 4 text encoder the core runs for the LTX families, capability `text.gemma4`) is claimed by a file of
`native/qualification/stages/`, not among the families' claims, and is a row of `ADDED_STAGE_CLAIMS`: the cell it was earned on, what the claim is and is not.
A core built before the stages exist never reads that directory (the claim loader lists the regular files of a directory only), so committing a stage's claim
stops no core. The probe holds the stage's claim to the same rules as a family's: a claimed cell, a row, a receipt, and a cell that claims a family which runs
the stage. To withdraw one: delete its row here and its file, or set the file's state to build_verified.

Two jobs, in this order:

1. **Pin the claim.** No production route entry and no qualification file may name a cell
   outside `CLAIMED_CELL`. If someone promotes a family on another cell, this goes red and a
   row has to be written - the promotion cannot arrive as a quiet JSON edit.
2. **Name the rest.** `UNCLAIMED_CELLS` and `UNCLAIMED_ROUTES` list every cell and every
   route/quant the release does not claim, each with a status and a reason, and the probe
   refuses an entry with an empty reason. The matrix is printed so it can be read as the
   record Argon ratifies (the wording is his; the list is this file's).

The one exemption is the diagnostic route (`mock-differential-v1`), and it is exempt **by id
and by section**, not by its `*` wildcard: a wildcard would have waved through anything that
declared itself a diagnostic. It stays pinned here so a second diagnostic route cannot appear
without this file changing.

    python tools/ops/probe_release_cells.py
    python tools/ops/probe_release_cells.py --self-test   # proves the pin rejects a promotion

CPU only: reads two JSON sources, acquires nothing, touches no process.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUTES = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
QUALIFICATION = ROOT / "native" / "qualification"
STAGES = QUALIFICATION / "stages"     # the claims of the core's own stages (IPC 1.4), beside the families' and never among them

# The ladder itself is the router's, imported rather than copied: a state this probe orders
# differently from the router would let a route out-claim its file and still read green.
# If the backend package is not importable the probe says so and stops - a ladder that quietly
# became a local copy would pass every check it was written to fail.
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    from app.engine.ipc.routing import QUALIFICATION_ORDER as LADDER   # noqa: E402
except Exception as exc:                                              # noqa: BLE001
    print(f"FAIL  probe_release_cells: the router's qualification ladder is not importable "
          f"from {BACKEND} ({type(exc).__name__}: {exc}) - refusing to judge against a local copy",
          flush=True)
    raise SystemExit(2)

# The single cell this release claims (Z-250 to Z-253 all sit inside it).
CLAIMED_CELL = "windows+gfx1100"

# The routes the release claims on CLAIMED_CELL, with what each is claimed to run. A family missing from here is
# unclaimed by definition; a family present here but in the route table with another quant or
# attention is a mismatch the probe reports rather than assumes.
CLAIMED_ROUTES = {
    "ltx25_distilled": "int8_convrot transformer, dense attention (Z-250)",
    "ltx25_uncensored": "q6_k_gguf transformer, dense attention (Z-251)",
    "h3_fl2va": "int8_convrot transformer, dense flash attention (Z-252)",
    "h3_fasth3_omni": "int8_convrot transformer, VSA attention (Z-253)",
}

# Cells promoted since, each with the families claimed on it and what the claim is (and is not). A row here is
# the decision; the route entry and the qualification file are the evidence it names, and check() holds all three
# to one another.
ADDED_CLAIMS: dict[str, dict[str, str]] = {
    "linux+sm120+single": {
        "ltx25_distilled": "int8_convrot transformer, W8A8 linears (the default on sm_* parts since 2026-11-05; ZETHUS_LTX_LINEAR=w8a16 selects the earlier ones), fused attention (the default on sm_* parts; ZETHUS_LTX_ATTENTION=dense selects the dense one), hybrid (text encoder in the worker, kept warm; the core's own Gemma 4 stage replaces it by default under the stage claim below; a first and a last picture are held by the core under the two picture stage claims below), e2e_verified only: "
                           "clips up to 25,376 stage-2 tokens (481 frames, 20 s, at 832x512; a last picture counts one more latent frame), adapters (the official distilled LoRA, not beside a first or last picture), no memory_verified (Linux "
                           "has no shared-GPU-memory counter); NVIDIA TP1 lane, RTX 5070 Ti, receipts 20261108-140354_nvtp1_linux_cell_check_pass.json (481 frames, plan v6), 20261107-081059_nvtp1_linux_cell_check_pass.json and 20261107-080123_nvtp1_linux_cell_check_pass.json (adapters, plan v5), 20261105-170755_nvtp1_linux_cell_check_pass.json and 20261105-173852_nvtp1_linux_cell_check_pass.json (W8A8 default; 20261104-042733_nvtp1_linux_cell_check_pass.json is the W8A16 build's)",
        "ltx25_uncensored": "q6_k_gguf transformer decoded on the card (W8A16, no int8 rows), dense attention (the manifest's sdpa), hybrid (the core's own Gemma 4 text stage), "
                            "performance_qualified on the Linux memory rule (docs/NVIDIA_LINUX_CELL.md section 6, applied by the lane on its own call, one commit reverts it to e2e_verified): "
                            "the 17-frame distribution at 832x480 runs 18.04 s a job on the core against 22.52 s on the worker (denoise 10.911 s, CV 0.37 %), clips up to 25,376 stage-2 tokens "
                            "(481 frames, 20 s, at 832x512; 97.6 s a job at the top, judged since 2026-11-09), text to video and, since 2026-11-09, with a first picture, a last picture or both (a last picture up to 473 frames; no adapters), "
                            "the Q6_K layers resident under the card's cap less a 5 GiB growth room and the rest streamed from host memory, no Windows-counter memory_verified (Linux has no "
                            "shared-GPU-memory counter), no production_enabled; NVIDIA TP1 lane, RTX 5070 Ti, receipts 20261108-064058_nvtp1_linux_perf_check_pass.json (the speed distribution), "
                            "20261107-065658_nvtp1_linux_cell_check_pass.json and 20261107-070501_nvtp1_linux_cell_check_pass.json (the committed tables), "
                            "20261109-192000_nvtp1_linux_cell_check_pass.json (481 frames, plan version 2) and "
                            "20261109-194919_nvtp1_linux_cell_check_pass.json (the pictures, nine jobs)",
        "h3_fasth3_omni": "int8_convrot transformer, VSA sparse attention, hybrid (text encoder and both VAEs in the worker), e2e_verified only: "
                          "the one qualified clip, 192 frames (8.0 s) at 832x480 = 22,880 video and audio tokens (a longer or larger clip runs on the "
                          "worker), latents inside the ratified VSA envelope against the legacy worker's own run on this card, no memory_verified (Linux "
                          "has no shared-GPU-memory counter); NVIDIA TP1 lane, RTX 5070 Ti, receipts 20261108-121629_nvtp1_linux_h3_check_pass.json (192 frames) and "
                          "20261104-043128_nvtp1_linux_h3_check_pass.json (the first claim's clip, 175 frames)",
        "h3_fl2va": "int8_convrot transformer, dense flash attention, hybrid (text encoder and both VAEs in the worker), e2e_verified only: "
                    "the one qualified clip, 192 frames (8.0 s) at 832x480 = 22,880 video and audio tokens (a longer or larger clip runs on the "
                    "worker), latents inside the ratified dense envelope against the legacy worker's own run on this card, no memory_verified (Linux "
                    "has no shared-GPU-memory counter); NVIDIA TP1 lane, RTX 5070 Ti, receipts 20261108-112033_nvtp1_linux_h3_check_pass.json (192 frames, the committed tables), "
                    "20261108-061046_nvtp1_linux_h3_check_pass.json (22 frames, the committed tables) and 20261108-060238_nvtp1_linux_h3_check_pass.json (22 frames, session-local)",
        "h3_fasth3_omni_w4a8": "W4A8 mixed export (4-bit weights, 8-bit activations), VSA attention, the core's own text stage and decode (the entry's three components "
                               "stay on the worker only as the fallback), e2e_verified only: the one qualified clip, 192 frames (8.0 s) at 832x480 = 22,880 video "
                               "and audio tokens (a longer or larger clip runs on the worker), latents inside the ratified envelope against the int8 sibling's own run "
                               "on this card, no memory_verified (Linux has no shared-GPU-memory counter); NVIDIA TP1 lane, RTX 5070 Ti, receipts "
                               "20261108-121945_nvtp1_linux_h3_check_pass.json (192 frames, the committed tables), 20261108-093329_nvtp1_linux_h3_check_pass.json (175 frames, the committed tables) and "
                               "20261108-091804_nvtp1_linux_h3_check_pass.json (175 frames, session-local)",
        "h3_fl2va_w4a8": "W4A8 mixed export (4-bit weights, 8-bit activations), dense flash attention, the core's own text stage and decode (the entry's three components "
                         "stay on the worker only as the fallback), e2e_verified only: the one qualified clip, 226 frames (9.4 s) at 832x480 = 26,894 video and audio "
                         "tokens (a longer or larger clip runs on the worker), latents inside the ratified envelope against the int8 sibling's own dense run on this "
                         "card, no memory_verified (Linux has no shared-GPU-memory counter); NVIDIA TP1 lane, RTX 5070 Ti, receipts "
                         "20261108-112658_nvtp1_linux_h3_check_pass.json (226 frames, the committed tables), 20261108-093418_nvtp1_linux_h3_check_pass.json (22 frames, the committed tables) and "
                         "20261108-091854_nvtp1_linux_h3_check_pass.json (22 frames, session-local)",
        "h3_ref2va_w4a8": "W4A8 mixed export of the pruned Ref2VA (4-bit weights, 8-bit activations), dense flash attention (the family has no Veda predictor), the core's own text stage and decode (the entry's three components "
                         "stay on the worker only as the fallback), e2e_verified only: the one qualified clip, 226 frames (9.4 s) at 832x480 = 26,894 video and audio "
                         "tokens (a longer or larger clip runs on the worker), a prompt job (no reference input), latents inside the ratified envelope against the int8 sibling's own dense run on this "
                         "card, no memory_verified (Linux has no shared-GPU-memory counter); NVIDIA TP1 lane, RTX 5070 Ti, receipts "
                         "20261108-193333_nvtp1_linux_h3_check_pass.json (226 frames, the committed tables) and 20261108-191116_nvtp1_linux_h3_check_pass.json (226 frames, session-local)",
        "h3_eros": "NVFP4 weights (the 10Eros_Max_H3_FL2VA-NVFP4-HQ file), dense flash attention, the core's own text stage and decode (the entry's three components "
                    "stay on the worker only as the fallback), e2e_verified only: the one qualified clip, 277 frames (11.5 s, 20 steps) at 832x480 = 32,914 video and audio tokens (a longer or "
                    "larger clip runs on the worker), latents inside the ratified envelope against the old worker's own dense run of the same file on this card, no memory_verified (Linux has no "
                    "shared-GPU-memory counter); NVIDIA TP1 lane, RTX 5070 Ti, receipts 20261108-123648_nvtp1_linux_h3_check_pass.json (the committed tables) and 20261108-120722_nvtp1_linux_h3_check_pass.json",
    },
    "linux+gfx1201": {
        "ltx25_distilled": "int8_convrot transformer as W8A8 linears with the fused flash attention where the backend takes it (the core's Auto choice on this card "
                           "since ebc7e4c5, as on NVIDIA; ZETHUS_LTX_LINEAR=w8a16 and ZETHUS_LTX_ATTENTION=dense ask for the earlier numerics), hybrid (text encoder in "
                           "the worker's slot, the core's own Gemma 4 stage by default), e2e_verified only: clips up to 25,376 stage-2 tokens (481 frames, 20 s, at "
                           "832x512; a last picture counts one more latent frame), adapters (the official distilled LoRA, not beside a first or last picture), a first "
                           "and a last picture held on the core by the cell's stage claims (hold, guide and encode, native/qualification/stages/), no memory_verified "
                           "(Linux has no shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, judged 0.0 by the session's judge and live "
                           "by the gateway's own guard), ROCm 7.2.4 only; AMD TP1 lane, Radeon RX 9070 XT, receipts 20261109-052958_amdtp1_linux_cell_check_pass.json "
                           "(the plan's version 4 again, on the final tree), 20261108-232212_amdtp1_linux_cell_check_pass.json (481 frames and the LoRA, the plan's "
                           "version 4, the committed tables; 20261108-224722_amdtp1_hip_ltx25_distilled_run_test_pass.json, "
                           "20261108-224843_amdtp1_hip_ltx25_distilled_run_test_pass.json, 20261108-225026_amdtp1_hip_ltx25_distilled_run_test_pass.json, "
                           "20261108-225447_amdtp1_hip_ltx25_distilled_run_test_pass.json are its references), 20261108-145306_amdtp1_linux_cell_check_pass.json (W8A8 "
                           "and the fused attention, the plan's version 2, the committed tables) and, of the W8A16 build, "
                           "20261105-190355_amdtp1_linux_cell_check_pass.json, (on the committed tables) 20261105-192124_amdtp1_linux_cell_check_pass.json and (the "
                           "gateway's guard live) 20261105-194942_amdtp1_linux_cell_check_pass.json",
        "h3_fasth3_omni": "int8_convrot transformer, VSA sparse attention (hip.vsa; the family ships no Veda predictor), hybrid (text encoder and both VAEs in the "
                          "worker), e2e_verified only: the one qualified clip, 192 frames (8.0 s) at 832x480 = 22,880 video and audio tokens (a longer or larger clip "
                          "runs on the worker), a measured memory model (the core's peak at 175 and 192 frames), latents inside the ratified VSA envelope against the "
                          "legacy worker's own run on this card (video cosine 0.8283, audio 0.9950, std deviation 0.22% and 0.17% at 192 frames), no memory_verified "
                          "(Linux has no shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, judged 0.0 by the session's judge and live "
                          "by the gateway's own guard), ROCm 7.2.4 only; AMD TP1 lane, Radeon RX 9070 XT, receipts 20261109-045109_amdtp1_linux_h3_check_pass.json (192 "
                          "frames, the committed tables, again after the promotion commits), 20261109-034644_amdtp1_linux_h3_check_pass.json (192 frames, repository "
                          "tables), 20261106-164221_amdtp1_linux_h3_check_pass.json (session-local tables) 20261106-165408_amdtp1_linux_h3_check_pass.json (the "
                          "committed tables) and 20261106-182100_amdtp1_linux_h3_check_pass.json (after the block-scratch fix, 95093e7e)",
        "h3_fasth3_omni_w4a8": "W4A8 mixed export (4-bit weights, 8-bit activations), VSA attention, the core's own text stage and decode (the entry's three components stay "
                               "on the worker only as the fallback), e2e_verified only: the one qualified clip, 209 frames (8.7 s) at 832x480 = 24,886 video and audio "
                               "tokens (a longer or larger clip runs on the worker), a measured memory model (the core's peak at 175 and 209 frames), latents inside the "
                               "ratified envelope against the int8 sibling's own run on this card (video cosine 0.6783, audio 0.9557, std deviation 0.81% and 5.06% at 209 "
                               "frames), no memory_verified (Linux has no shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, judged 0.0 by "
                               "the session's judge and live by the gateway's own guard), ROCm 7.2.4 only; AMD TP1 lane, Radeon RX 9070 XT, receipts "
                               "20261109-044621_amdtp1_linux_h3_check_pass.json (209 frames, the committed tables, again after the promotion commits), "
                               "20261109-034207_amdtp1_linux_h3_check_pass.json (209 frames, repository tables), 20261108-173227_amdtp1_linux_h3_check_pass.json (the "
                               "committed tables) and 20261108-172227_amdtp1_linux_h3_check_pass.json (session-local)",
        "h3_fl2va_w4a8": "W4A8 mixed export (4-bit weights, 8-bit activations) of the pruned FL2VA, dense flash attention, the core's own text stage and decode (the "
                               "entry's three components stay on the worker only as the fallback), e2e_verified only: the one qualified clip, 243 frames (10.1 s) at 832x480 "
                               "= 28,900 video and audio tokens (a longer or larger clip runs on the worker), a measured memory model (the core's peak at 22, 209, 226 and "
                               "243 frames), latents inside the ratified envelope against the int8 sibling's own run on this card (video cosine 0.8626, audio 0.8629, std "
                               "deviation 3.73% and 10.72%; the std bound moved to 15% after the reading, said so in the baseline), no memory_verified (Linux has no "
                               "shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, judged 0.0 by the session's judge and live by the "
                               "gateway's own guard), text to video only, ROCm 7.2.4 only; AMD TP1 lane, Radeon RX 9070 XT, receipts "
                               "20261108-204023_amdtp1_linux_h3_check_pass.json (the first session of the family, on session-local grants) and "
                               "20261108-210534_amdtp1_linux_h3_check_pass.json (the same job on the repository's committed tables)",
        "h3_ref2va_w4a8": "W4A8 mixed export (4-bit weights, 8-bit activations) of the pruned Ref2VA, dense flash attention, the core's own text stage and decode (the "
                               "entry's three components stay on the worker only as the fallback), e2e_verified only: the one qualified clip, 243 frames (10.1 s) at 832x480 "
                               "= 28,900 video and audio tokens (a longer or larger clip runs on the worker), a measured memory model (the core's peak at 22, 209, 226 and "
                               "243 frames), latents inside the ratified envelope against the int8 sibling's own run on this card (video cosine 0.8951, audio 0.9094, std "
                               "deviation 0.89% and 10.90%; the std bound moved to 15% after the reading, said so in the baseline), no memory_verified (Linux has no "
                               "shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, judged 0.0 by the session's judge and live by the "
                               "gateway's own guard), prompt jobs only (no reference inputs, no pictures), ROCm 7.2.4 only; AMD TP1 lane, Radeon RX 9070 XT, receipts "
                               "20261108-214741_amdtp1_linux_h3_check_pass.json (the first session of the family, on session-local grants) and "
                               "20261108-222440_amdtp1_linux_h3_check_pass.json (the same job on the repository's committed tables)",
        "h3_eros": "NVFP4 file (10Eros_Max_H3_FL2VA-NVFP4-HQ: the FL2VA transformer with its qkv and fc1 weights in 4-bit; the card has no 4-bit hardware, so "
                               "the core keeps the codes and dequantizes them on the device), dense flash attention, the core's own text stage and decode (the entry's three "
                               "components stay on the worker only as the fallback), e2e_verified only: the one qualified clip, 311 frames (13.0 s, 20 steps) at 832x480 = "
                               "36,926 video and audio tokens (a longer or larger clip runs on the worker), a measured memory model (the core's peak at 22, 243, 277 and 311 "
                               "frames), latents inside the ratified envelope against the old worker's own dense run of the same file on this card (video cosine 0.9907, "
                               "audio 0.9998, std deviation 0.13% and 0.30%; the bounds are the NVIDIA cell's, not moved), no memory_verified (Linux has no "
                               "shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, judged 0.0 by the session's judge and live by the "
                               "gateway's own guard), prompt jobs only (no pictures), ROCm 7.2.4 only; AMD TP1 lane, Radeon RX 9070 XT, receipts "
                               "20261109-021636_amdtp1_linux_h3_check_pass.json (the first session of the family, on session-local grants) and "
                               "20261109-044112_amdtp1_linux_h3_check_pass.json (the same job on the repository's committed tables)",
        "h3_fl2va": "int8_convrot transformer, dense flash attention, hybrid (text encoder and both VAEs in the worker), e2e_verified only: the one qualified "
                               "clip, 192 frames (8.0 s, 8 steps) at 832x480 = 22,880 video and audio tokens (a longer or larger clip runs on the worker), a measured memory "
                               "model (the core's peak at 22, 158, 175 and 192 frames), latents inside the ratified envelope against the old worker's own dense run of the "
                               "same job on this card (video cosine 0.9085, audio 0.9875, std deviation 0.15% and 3.66%; the bounds are the NVIDIA cell's, not moved), no "
                               "memory_verified (Linux has no shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, judged 0.0 by the session's "
                               "judge and live by the gateway's own guard), prompt jobs only (no pictures), ROCm 7.2.4 only; AMD TP1 lane, Radeon RX 9070 XT, receipts "
                               "20261109-031125_amdtp1_linux_h3_check_pass.json (the first session of the family, on session-local grants) and "
                               "20261109-045813_amdtp1_linux_h3_check_pass.json (the same job on the repository's committed tables)",
        "ltx25_uncensored": "q6_k_gguf transformer decoded on the card (W8A16, no int8 rows), dense attention (the manifest's sdpa), hybrid (the core's own Gemma 4 text "
                            "stage), e2e_verified only: clips up to 25,376 stage-2 tokens (481 frames, 20 s, at 832x512), text to video only (no adapters, no first or "
                            "last picture), the Q6_K layers resident under the card's cap less a 5 GiB growth room and the rest streamed from host memory, no "
                            "memory_verified (Linux has no shared-GPU-memory counter; this cell's spill rule is amdgpu's evicted-VRAM figure, judged 0.0 by the session's "
                            "judge and live by the gateway's own guard), no speed gate, no production_enabled, ROCm 7.2.4 only; AMD TP1 lane, Radeon RX 9070 XT, receipts "
                            "20261109-035619_amdtp1_linux_cell_check_pass.json (session-local tables) and 20261109-050736_amdtp1_linux_cell_check_pass.json (the "
                            "committed tables)",
    },
}

# Every cell the tree claims and the families claimed on each.
CLAIMS: dict[str, dict[str, str]] = {CLAIMED_CELL: CLAIMED_ROUTES, **ADDED_CLAIMS}

# The stages the core runs itself, and the families whose routes use each (a stage's claim means something only on a cell that claims one of them).
STAGE_FAMILIES: dict[str, tuple[str, ...]] = {"text.gemma4": ("ltx25_distilled", "ltx25_uncensored"),
                                              "text.qwen3vl": ("h3_fl2va", "h3_eros", "h3_fasth3_omni"),
                                              "decode.h3": ("h3_fl2va", "h3_eros", "h3_fasth3_omni"),
                                              "ltx.first_frame": ("ltx25_distilled", "ltx25_uncensored"),
                                              "ltx.last_frame": ("ltx25_distilled", "ltx25_uncensored"),
                                              "ltx.picture_encode": ("ltx25_distilled", "ltx25_uncensored")}

# Stage claims, by cell: a row is the decision, the file of native/qualification/stages/ is the evidence it names.
ADDED_STAGE_CLAIMS: dict[str, dict[str, str]] = {
    "linux+sm120+single": {
        "text.gemma4": "the LTX 2.5 families' Gemma 4 text encoder run by the core from the prompt's token ids (IPC 1.4) - the product's default text route on this cell "
                       "(ZETHUS_GEMMA_CORE=0 keeps the worker's encoder, =1 forces the stage at any state), e2e_verified only: its hidden states differ from the worker's "
                       "by 0.5 to 0.8 percent in relative L2 over all values (a clip made on it is the same prompt's clip and not the worker route's clip), the core keeps "
                       "no text between jobs, no memory_verified (Linux has no shared-GPU-memory counter), no other family; NVIDIA TP1 lane, RTX 5070 Ti, receipt "
                       "20261104-071807_nvtp1_linux_cell_check_pass.json, and under the W8A8 default 20261105-170755_nvtp1_linux_cell_check_pass.json and 20261105-173852_nvtp1_linux_cell_check_pass.json",
        "ltx.first_frame": "the core's hold of a clip's first frame at a picture's staged latents (IPC 1.2 first_frame_latent) for the LTX 2.5 families - the product's default "
                           "route for a job with a first picture on this cell (ZETHUS_FIRST_FRAME_CORE=0 keeps it on the worker, =1 forces the stage at any state), "
                           "e2e_verified only: 65, 121, 361 and 481 frames at 832x512 (up to the route's ceiling of 25,376 stage-2 tokens), the picture's ENCODE stays in the "
                           "worker and is not claimed, pictures of this plan's size and strength 1 only, no memory_verified (Linux has no shared-GPU-memory counter); "
                           "NVIDIA TP1 lane, RTX 5070 Ti, receipts 20261108-142303_nvtp1_linux_cell_check_pass.json (481 frames, plan v2), 20261105-173550_nvtp1_linux_cell_check_pass.json (these claims) and 20261105-172414_nvtp1_linux_cell_check_pass.json (session-local claims)",
        "ltx.last_frame": "the core's guidance of a clip with a last picture's staged latents (IPC 1.2 end_frame_latent, an appended guide of one latent frame) for the LTX 2.5 "
                          "families - the product's default route for a job with a last picture on this cell (ZETHUS_LAST_FRAME_CORE=0 keeps it on the worker, =1 forces the "
                          "stage at any state), e2e_verified only: 65 frames at 832x512 judged, the guide counted in the route's ceiling (a 481-frame clip with a last "
                          "picture is 25,792 stage-2 tokens and runs on the worker; the longest on the core is 473 frames), the picture's ENCODE stays in the worker and is not claimed, strength 1 only, no "
                          "memory_verified (Linux has no shared-GPU-memory counter); NVIDIA TP1 lane, RTX 5070 Ti, receipts 20261105-173550_nvtp1_linux_cell_check_pass.json (these claims) and 20261105-172414_nvtp1_linux_cell_check_pass.json (session-local claims)",
    },
    "linux+gfx1201": {
        "text.gemma4": "the LTX 2.5 families' Gemma 4 text encoder run by the core's HIP backend from the prompt's token ids (IPC 1.4) - the product's default text route on this "
                       "cell (ZETHUS_GEMMA_CORE=0 keeps the worker's encoder, =1 forces the stage at any state), e2e_verified only: the stage is deterministic and a job on it equals "
                       "the direct drive's bytes, but its hidden states are not compared with the worker's encoder on this card (a clip made on it is the same prompt's clip, not "
                       "necessarily the worker route's clip), the core keeps no text between jobs, no memory_verified (Linux has no shared-GPU-memory counter), no other family; "
                       "AMD TP1 lane, Radeon RX 9070 XT, receipts 20261105-190355_amdtp1_linux_cell_check_pass.json, (under this claim) 20261105-192124_amdtp1_linux_cell_check_pass.json and "
                       "20261105-194942_amdtp1_linux_cell_check_pass.json, and under W8A8 and the fused attention 20261108-145306_amdtp1_linux_cell_check_pass.json",
        "ltx.first_frame": "the core's HIP backend holding a clip's first frame at a picture's staged latents (IPC 1.2 first_frame_latent) for the LTX 2.5 families - "
                           "the product's default route for a job with a first picture on this cell once this claim is committed (ZETHUS_FIRST_FRAME_CORE=0 keeps it on "
                           "the worker, =1 forces the stage at any state), e2e_verified only: 65, 121, 361 and 481 frames at 832x512 (up to the route's ceiling of "
                           "25,376 stage-2 tokens), held exactly (relative error 0.0), the picture's ENCODE is the picture stage's claim (ltx.picture_encode; "
                           "ZETHUS_PICTURE_CORE=0 keeps it in the worker's child), pictures of this plan's size and strength 1 only, judged on W8A16 (under W8A8 the "
                           "hold is judged by the pixel plan; the worker-encoded latents as input are not judged under W8A8), no memory_verified (the spill rule is "
                           "amdgpu's evicted-VRAM figure and the rung is the owner's to ratify); AMD TP1 lane, Radeon RX 9070 XT, receipts "
                           "20261105-220639_amdtp1_linux_cell_check_pass.json (these claims), 20261105-215353_amdtp1_linux_cell_check_pass.json (session-local claims) "
                           "20261109-054435_amdtp1_linux_cell_check_pass.json (the hold under W8A8 on the fused attention with the 64-wide heads, the pixel plan's "
                           "version 3, up to 481 frames), and 20261108-153254_amdtp1_linux_cell_check_pass.json (the hold under W8A8, the pixel plan's version 2)",
        "ltx.last_frame": "the core's HIP backend guiding a clip with a last picture's staged latents (IPC 1.2 end_frame_latent, an appended guide of one latent frame) "
                          "for the LTX 2.5 families - the product's default route for a job with a last picture on this cell once this claim is committed "
                          "(ZETHUS_LAST_FRAME_CORE=0 keeps it on the worker, =1 forces the stage at any state), e2e_verified only: 65 frames at 832x512 judged, the "
                          "guide counted in the route's ceiling (a 481-frame clip with a last picture is 25,792 stage-2 tokens and runs on the worker; the longest on "
                          "the core is 473 frames), the picture's ENCODE is the picture stage's claim (ltx.picture_encode; ZETHUS_PICTURE_CORE=0 keeps it in the "
                          "worker's child), strength 1 only, judged on W8A16 (under W8A8 the guide is judged by the pixel plan; the worker-encoded latents as input are "
                          "not judged under W8A8), no memory_verified (the spill rule is amdgpu's evicted-VRAM figure and the rung is the owner's to ratify); AMD TP1 "
                          "lane, Radeon RX 9070 XT, receipts 20261105-220639_amdtp1_linux_cell_check_pass.json (these claims), "
                          "20261105-215353_amdtp1_linux_cell_check_pass.json (session-local claims) 20261109-054435_amdtp1_linux_cell_check_pass.json (the guide under "
                          "W8A8 on the fused attention with the 64-wide heads, the pixel plan's version 3), and 20261108-153254_amdtp1_linux_cell_check_pass.json (the "
                          "guide under W8A8, the pixel plan's version 2)",
        "ltx.picture_encode": "the core's HIP backend encoding a job's first and/or last picture itself (IPC 1.7: the gateway sends prepared pixels, the core runs the "
                              "video VAE's encoder with the checkpoint's own zeros padding) for the LTX 2.5 families - the product's default route for a job with a picture "
                              "on this cell once this claim is committed (ZETHUS_PICTURE_CORE=0 keeps the encode in the worker's child, =1 forces the stage at any state), "
                              "e2e_verified only: 65, 121, 361 and 481 frames at 832x512 (up to the route's ceiling of 25,376 stage-2 tokens), first frame 34.7 to 35.2 dB "
                              "and last frame 23.1 and 26.2 dB against the picture (the version 3 plan, on the fused attention with the 64-wide heads) (bars 30 and 20), "
                              "the stage 0.42 to 0.45 s for one picture (the worker's child: 5.4 to 6.0 s to load, then 0.4 to 0.8 s), byte-identical to the direct drive's "
                              "clips in the judged session (the first judged session of the W8A8 plan failed one check, a both-pictures job whose stage-2 bytes were not "
                              "the reference's, and the same plan again passed: the cause is not known, see the claim), pictures of this plan's size and strength 1 only, "
                              "the core's latents are not the worker's (another padding), W8A8 and the fused attention, no memory_verified (the spill rule is amdgpu's "
                              "evicted-VRAM figure and the rung is the owner's to ratify); AMD TP1 lane, Radeon RX 9070 XT, receipts "
                              "20261109-054435_amdtp1_linux_cell_check_pass.json (the version 3 plan, 481 frames, on the fused attention with the 64-wide heads, 424 "
                              "checks), 20261108-153254_amdtp1_linux_cell_check_pass.json (the version 2 plan, these claims, 379 checks), "
                              "20261106-075246_amdtp1_linux_cell_check_pass.json (the W8A16 build on these claims, 379 checks) and "
                              "20261106-073548_amdtp1_linux_cell_check_pass.json (session-local claims, 378 checks)",
    },
}

# The one diagnostic route, exempt by id. Never consulted for production (Z-072).
DIAGNOSTIC_ROUTE_IDS = {"mock-differential-v1"}

# Every capability cell the release does not claim. status is "not claimed" or "deferred".
UNCLAIMED_CELLS: list[tuple[str, str, str]] = [
    ("linux+gfx1100", "not claimed", "no receipts on this release: every card run behind Z-250 to Z-253 is Windows"),
    ("windows+gfx1201", "not claimed", "no such card in the release's evidence, and no receipt names it"),
    ("windows+sm120+single", "not claimed", "no receipts: nothing ran on an sm120 part under Windows; the one sm120 claim is the Linux cell above"),
    ("linux+sm120+tp2", "deferred", "Z-192: two-card tensor parallel, last in the order, honest debt until a second GPU arrives"),
]

# Routes, quants and attentions the release does not claim.
UNCLAIMED_ROUTES: list[tuple[str, str, str]] = [
    (
        "h3_fl2va x int8_convrot x Veda sparse attention",
        "not claimed",
        "Z-254: the core runs dense flash on this family (validate_h3_job's attention choice), so the release "
        "claims FL2VA as dense flash (Z-252) and this cell's receipts do not exist",
    ),
    (
        "any transformer quant other than int8_convrot and q6_k_gguf",
        "not claimed",
        "no receipts: bf16, fp8, nvfp4_hq, q8_0, q4_k_m and int8_quanto have not been run on a claimed cell",
    ),
    (
        "any family with no entry in native_routes.json",
        "not claimed",
        "no native route exists for it, so no cell of this release can serve it (the legacy worker is a "
        "different route and a different claim)",
    ),
    (
        "native-only or legacy routes (every claimed route is hybrid)",
        "not claimed",
        "the release's receipts are hybrid runs; a pure-native or worker route on a claimed cell is unproven",
    ),
]

# A reason shorter than this is treated as no reason: "n/a" and "-" are how a list stops saying anything.
MIN_REASON = 24


def load_routes(path: Path = ROUTES) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_qualifications(directory: Path = QUALIFICATION) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for path in sorted(directory.glob("*.json")):
        with open(path, "r", encoding="utf-8") as fh:
            out.append((path.name, json.load(fh)))
    return out


def load_stage_qualifications(directory: Path = STAGES) -> list[tuple[str, dict]]:
    """The stage claims: the files of native/qualification/stages/ (none is not an error: a tree may claim no stage)."""
    return load_qualifications(directory) if directory.is_dir() else []


def check(routes_doc: dict, qualifications: list[tuple[str, dict]], stages: list[tuple[str, dict]] | None = None) -> list[str]:
    """Every problem with the claim, as sentences. Pure: the self-test feeds it mutated inputs. `stages` are the stage claims (None: those on disk)."""
    problems: list[str] = []
    stage_docs = load_stage_qualifications() if stages is None else stages

    production = routes_doc.get("routes") or []
    diagnostics = routes_doc.get("diagnostic_routes") or []

    # 1. No production route may name a cell that is not claimed, or a family the cell does not claim.
    for route in production:
        family = route.get("family", "<no family>")
        cell = route.get("capability_cell")
        if cell is None:
            problems.append(f"route {family} names no capability_cell (the claim cannot be checked)")
        elif cell not in CLAIMS:
            problems.append(
                f"route {family} is promoted on {cell!r}, outside the claimed cells {sorted(CLAIMS)}: "
                "a promotion needs a row (an ADDED_CLAIMS entry) and a receipts file first"
            )
        elif family not in CLAIMS[cell]:
            problems.append(f"route {family} is promoted on {cell!r}, which does not claim that family")

    # 2. No qualification file may name a cell that is not claimed, or a family the cell does not claim.
    for name, doc in qualifications:
        cell = doc.get("cell")
        if cell is None:
            problems.append(f"qualification {name} names no cell")
        elif cell not in CLAIMS:
            problems.append(
                f"qualification {name} qualifies {cell!r}, outside the claimed cells {sorted(CLAIMS)}"
            )
        elif doc.get("family") not in CLAIMS[cell]:
            problems.append(f"qualification {name} qualifies {doc.get('family')!r} on {cell!r}, which does not claim that family")
        if doc.get("family") is None:
            problems.append(f"qualification {name} names no family")

    # 3. The diagnostic exemption is by id and by section - never by a '*' wildcard.
    for route in diagnostics:
        route_id = route.get("route_id")
        if route_id not in DIAGNOSTIC_ROUTE_IDS:
            problems.append(
                f"diagnostic route {route_id!r} is not the pinned one ({sorted(DIAGNOSTIC_ROUTE_IDS)}): "
                "a new diagnostic route is a decision, not an exemption"
            )
        if route.get("capability_cell") == "*" and route_id in DIAGNOSTIC_ROUTE_IDS:
            continue  # the pinned route's wildcard is what "never consulted for production" means
    for route in production:
        if route.get("capability_cell") == "*":
            problems.append(f"route {route.get('family')!r} claims every cell ('*') - no release claims all cells")

    # 4. On every claimed cell the route table's families are exactly the claimed ones: a new family forces a row.
    for cell, claimed in CLAIMS.items():
        families = {route.get("family") for route in production if route.get("capability_cell") == cell}
        missing = sorted(set(claimed) - families)
        extra = sorted(families - set(claimed))
        if missing:
            problems.append(f"claimed families with no route entry on {cell}: {missing}")
        if extra:
            problems.append(f"route entries the release does not claim on {cell}: {extra} (write the row, then the claim)")
    # An added claim carries its receipts: a qualification file for the family on that cell, naming at least one.
    for cell, claimed in ADDED_CLAIMS.items():
        for family in claimed:
            docs = [doc for _, doc in qualifications if doc.get("family") == family and doc.get("cell") == cell]
            if not docs:
                problems.append(f"{family} is claimed on {cell} with no qualification file naming that cell")
            elif not any(doc.get("receipts") for doc in docs):
                problems.append(f"{family} is claimed on {cell} and its qualification file cites no receipt")

    # 4b. A stage claim (a file of native/qualification/stages/) is held to the rules of a family's: a claimed cell, a row, a receipt, and a cell that claims a
    #     family which runs the stage. A stage nobody runs is a misspelling.
    for name, doc in stage_docs:
        cell, stage = doc.get("cell"), doc.get("family")
        if cell is None:
            problems.append(f"stage claim {name} names no cell")
        elif cell not in CLAIMS:
            problems.append(f"stage claim {name} qualifies {cell!r}, outside the claimed cells {sorted(CLAIMS)}")
        elif stage not in ADDED_STAGE_CLAIMS.get(cell, {}):
            problems.append(f"stage claim {name} qualifies the stage {stage!r} on {cell!r}, which does not claim that stage (write the row, then the claim)")
        if stage not in STAGE_FAMILIES:
            problems.append(f"stage claim {name} names the stage {stage!r}, which no route of the core runs ({sorted(STAGE_FAMILIES)})")
        elif cell in CLAIMS and not any(family in CLAIMS[cell] for family in STAGE_FAMILIES[stage]):
            problems.append(f"stage claim {name} qualifies {stage!r} on {cell!r}, which claims none of the families that run it {list(STAGE_FAMILIES[stage])}")
    for cell, claimed in ADDED_STAGE_CLAIMS.items():
        for stage in claimed:
            docs = [doc for _, doc in stage_docs if doc.get("family") == stage and doc.get("cell") == cell]
            if not docs:
                problems.append(f"the stage {stage} is claimed on {cell} with no qualification file in native/qualification/stages naming that cell")
            elif not any(doc.get("receipts") for doc in docs):
                problems.append(f"the stage {stage} is claimed on {cell} and its qualification file cites no receipt")

    # 5. The unclaimed lists say something: a status and a reason of real length, and no overlap with the claim.
    for cell, status, reason in UNCLAIMED_CELLS:
        if cell in CLAIMS:
            problems.append(f"unclaimed list repeats the claimed cell {cell!r}")
        if status not in ("not claimed", "deferred"):
            problems.append(f"unclaimed cell {cell!r} has status {status!r} (expected 'not claimed' or 'deferred')")
        if len(reason.strip()) < MIN_REASON:
            problems.append(f"unclaimed cell {cell!r} has no usable reason ({reason!r})")
    for what, status, reason in UNCLAIMED_ROUTES:
        if status not in ("not claimed", "deferred"):
            problems.append(f"unclaimed route {what!r} has status {status!r}")
        if len(reason.strip()) < MIN_REASON:
            problems.append(f"unclaimed route {what!r} has no usable reason ({reason!r})")

    # 6. The two the row names by hand: TP2 is Z-192, and Z-254's cell is on the list with its reason.
    tp2 = next((entry for entry in UNCLAIMED_CELLS if entry[0] == "linux+sm120+tp2"), None)
    if tp2 is None:
        problems.append("linux+sm120+tp2 is missing from the unclaimed cells (it is Z-192, deferred)")
    elif "Z-192" not in tp2[2] or tp2[1] != "deferred":
        problems.append("linux+sm120+tp2 must stay deferred and name Z-192")
    if not any("Z-254" in reason for _, _, reason in UNCLAIMED_ROUTES):
        problems.append("the unclaimed routes do not name Z-254 (h3_fl2va x Veda sparse, not claimed)")

    # 7. A route may not claim a state its own evidence file does not carry. The cell is the
    #    claim; the state is read off the file. A route ahead of its file is a promotion with
    #    no receipt behind it, which is the same failure as a promotion on an unclaimed cell -
    #    silence doing the work of evidence - one step further in.
    evidence = {(doc.get("family"), doc.get("cell")): doc.get("state") for _, doc in qualifications}
    for route in production:
        family = route.get("family")
        state = route.get("qualification")
        if state not in LADDER:
            problems.append(f"route {family} claims {state!r}, which is not on the qualification ladder")
            continue
        file_state = evidence.get((family, route.get("capability_cell")))
        if file_state is None:
            continue  # a family with no qualification file is reported by the route-table checks
        if file_state not in LADDER:
            problems.append(f"qualification for {family} reads {file_state!r}, which is not on the ladder")
            continue
        if LADDER.index(state) > LADDER.index(file_state):
            problems.append(
                f"route {family} claims {state!r} above its own evidence file ({file_state!r}): "
                "the state is read off the file, so the route cannot be ahead of it"
            )

    return problems


def report(routes_doc: dict, qualifications: list[tuple[str, dict]]) -> None:
    print("== claimed ==")
    print(f"cell: {CLAIMED_CELL} (hybrid routes)")
    for family, what in CLAIMED_ROUTES.items():
        print(f"  {family:22s} {what}")
    for cell, claimed in ADDED_CLAIMS.items():
        print(f"cell: {cell} (hybrid routes, added claim)")
        for family, what in claimed.items():
            print(f"  {family:22s} {what}")
    for cell, claimed in ADDED_STAGE_CLAIMS.items():
        print(f"cell: {cell} (stages of the core, added claim)")
        for stage, what in claimed.items():
            print(f"  {stage:22s} {what}")
    print(f"qualification files: {', '.join(name for name, _ in qualifications) or '(none)'}")
    print(f"stage qualification files: {', '.join(name for name, _ in load_stage_qualifications()) or '(none)'}")

    print("\n== not claimed: capability cells ==")
    for cell, status, reason in UNCLAIMED_CELLS:
        print(f"  {cell:22s} [{status}] {reason}")

    print("\n== not claimed: routes, quants, attentions ==")
    for what, status, reason in UNCLAIMED_ROUTES:
        print(f"  {what}\n      [{status}] {reason}")


def self_test() -> int:
    """Prove the pin bites: a promotion on another cell, a foreign qualification, a stray diagnostic."""
    base = load_routes()
    quals = load_qualifications()
    failures = 0

    def expect(name: str, problems: list[str], needle: str) -> None:
        nonlocal failures
        hit = any(needle in problem for problem in problems)
        if not hit:
            failures += 1
        print(f"{'PASS' if hit else 'FAIL'}  {name}" + ("" if hit else f"   (no problem mentioned {needle!r})"))

    clean = check(base, quals)
    print(f"{'PASS' if not clean else 'FAIL'}  the tree on disk is inside the claim")
    if clean:
        failures += 1
        for problem in clean:
            print(f"        {problem}")

    promoted = json.loads(json.dumps(base))
    promoted["routes"][0]["capability_cell"] = "linux+gfx1100"
    expect("a promotion on linux+gfx1100 goes red", check(promoted, quals), "outside the claimed")

    star = json.loads(json.dumps(base))
    star["routes"][0]["capability_cell"] = "*"
    expect("a production route claiming '*' goes red", check(star, quals), "claims every cell")

    stray_diag = json.loads(json.dumps(base))
    stray_diag["diagnostic_routes"].append({"route_id": "another-diag", "capability_cell": "*"})
    expect("an unpinned diagnostic route goes red", check(stray_diag, quals), "is not the pinned one")

    foreign_qual = list(quals) + [("foreign.json", {"family": "x", "cell": "windows+gfx1201"})]
    expect("a qualification file for another cell goes red", check(base, foreign_qual), "qualifies")

    new_family = json.loads(json.dumps(base))
    new_family["routes"].append({"family": "wan22", "capability_cell": CLAIMED_CELL})
    expect("a route entry the release does not claim goes red", check(new_family, quals), "does not claim")

    dropped = json.loads(json.dumps(base))
    dropped["routes"] = [r for r in dropped["routes"] if r.get("family") != "h3_fl2va"]
    expect("a claimed family with no route entry goes red", check(dropped, quals), "no route entry")

    # The added claim: a route on its cell for a family the cell does not claim, its route dropped, its receipts file dropped.
    other_family = json.loads(json.dumps(base))
    other_family["routes"].append({"family": "wan22", "capability_cell": next(iter(ADDED_CLAIMS))})
    expect("a family the added cell does not claim goes red", check(other_family, quals), "does not claim")

    added_cell = next(iter(ADDED_CLAIMS))
    no_added_route = json.loads(json.dumps(base))
    no_added_route["routes"] = [r for r in no_added_route["routes"] if r.get("capability_cell") != added_cell]
    expect("an added claim with no route entry goes red", check(no_added_route, quals), "no route entry")

    no_added_file = [(name, doc) for name, doc in quals if doc.get("cell") != added_cell]
    expect("an added claim with no qualification file goes red", check(base, no_added_file), "no qualification file")

    no_receipts = [(name, {**doc, "receipts": []}) if doc.get("cell") == added_cell else (name, doc) for name, doc in quals]
    expect("an added claim whose file cites no receipt goes red", check(base, no_receipts), "cites no receipt")

    # The state half: the route may not be ahead of the file that carries its evidence.
    over = json.loads(json.dumps(base))
    for route in over["routes"]:
        if route.get("family") == "ltx25_uncensored":
            route["qualification"] = "production_enabled"
    expect("a route claiming above its evidence file goes red", check(over, quals), "above its own evidence")

    # The stage claims: the file of the stage on its cell, and each way it could stop being the evidence of its row.
    stages = load_stage_qualifications()
    expect("a stage claim with no qualification file goes red", check(base, quals, []), "the stage text.gemma4 is claimed")
    expect("a stage claim whose file cites no receipt goes red", check(base, quals, [(n, {**d, "receipts": []}) for n, d in stages]), "cites no receipt")
    expect("a stage claim for another cell goes red", check(base, quals, [(n, {**d, "cell": "windows+gfx1201"}) for n, d in stages]), "outside the claimed cells")
    expect("a stage claim naming no cell goes red", check(base, quals, [(n, {k: v for k, v in d.items() if k != "cell"}) for n, d in stages]), "names no cell")
    expect("a claim for a stage no route runs goes red", check(base, quals, list(stages) + [("x.json", {"family": "text.other", "cell": added_cell, "receipts": ["r"]})]),
           "no route of the core runs")
    expect("a stage the cell has no row for goes red", check(base, quals, [(n, {**d, "cell": CLAIMED_CELL}) for n, d in stages]), "does not claim that stage")
    # A stage's claim among the families' is a family claim for a name no family has: the family rule refuses it (and the core's loader, by its old word).
    expect("a stage claim among the families' claims goes red", check(base, list(quals) + list(stages), stages), "which does not claim that family")

    return failures


def main() -> int:
    routes_doc = load_routes()
    qualifications = load_qualifications()

    if "--self-test" in sys.argv:
        failures = self_test()
        print(f"\n{'PASS' if failures == 0 else 'FAIL'}  self-test: {failures} failure(s)")
        return 0 if failures == 0 else 1

    report(routes_doc, qualifications)
    problems = check(routes_doc, qualifications)
    print()
    for problem in problems:
        print(f"FAIL  {problem}")
    if problems:
        print(f"\nFAIL  probe_release_cells: {len(problems)} problem(s)")
        return 1
    print(f"PASS  probe_release_cells: every route and qualification sits inside the claimed cells ({', '.join(sorted(CLAIMS))}), "
          f"and {len(UNCLAIMED_CELLS)} cells + {len(UNCLAIMED_ROUTES)} route families are named as unclaimed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
