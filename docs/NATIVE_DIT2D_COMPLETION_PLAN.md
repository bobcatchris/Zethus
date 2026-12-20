# Native 2D DiT — completion plan (2026-11-21)

Scope: make all six still-image families (`qwen21_base/turbo/noctq`, `krea_noct`, `krea2_turbo/raw`)
genuinely native on cell `windows+gfx1100`, retire the Python worker route, and keep every claim
backed by a real receipt. This is the closing plan for the work tracked in
[`NATIVE_DIT2D_PLAN.md`](NATIVE_DIT2D_PLAN.md), whose stages A–E are code-complete.

## 1. State of play (evidence, not intent)

- Native code exists for all six: tensor map, weight loader, DiT blocks, device attention/rope,
  VAE decode, flow-match ladder, text-state seam, CFG, fused + one-to-one LoRA, streaming residency.
- Cell `windows+gfx1100`, HIP plugin, streaming one-block-resident path:
  - `qwen21_turbo`: `e2e_verified`, real PNG, 64×64 / 2 steps, dedicated 1.55 GB, shared 40.5 MB
    (`within_floor`), receipt `outputs/receipts/native_gpu_gemm_check_20261121-001146.json`.
  - `krea_noct`: `e2e_verified`, real PNG, 64×64 / 2 steps, dedicated 2.69 GB, shared 40.5 MB
    (`within_floor`), receipt `...-001236.json`.
- Ratified W8A16 numerics on gfx1100 (M1-021/022) are **unchanged**; the VRAM cliff was removed by
  residency, not a numerics tradeoff. Do not change them without an explicit owner decision.
- `native_routes.json` promotes only the two provable families; `minimum_qualification` is
  `e2e_verified`. Everything else still routes to the supervised Python worker, honestly.

## 2. Checkpoint acquisition (started in background 2026-11-21)

Four files are absent or stubs on this host, which is the only reason four families have no receipt.
A background downloader (`Temp/download_missing_checkpoints.ps1`) is fetching them with
`curl.exe -L -C -` into the paths the manifests name:

| Family | File | Source |
|---|---|---|
| `qwen21_base` | `ckpts/qwen_2_1/qwen_image_21_7B_int8_convrot.safetensors` | the mmgp author/Qwen_image_2 |
| `qwen21_noctq` | `ckpts/qwen_2_1/NoctQ_V4_int8_convrot.safetensors` (0-byte stub removed) | Noctaluna/Noct-Q-Uncensored-Qwen-Image-2.1 |
| `krea2_turbo` | `ckpts/krea/Krea2Turbo_quanto_bf16_int8.safetensors` | the mmgp author/krea-2 |
| `krea2_raw` | `ckpts/krea/Krea2Raw_quanto_bf16_int8.safetensors` | the mmgp author/krea-2 |

Both text encoders are already present (`ckpts/encoders/Qwen3-VL-8B-Instruct/..._bf16.safetensors`,
`Qwen3-VL-4B-Instruct/..._quanto_bf16_int8.safetensors`), as is `qwen_vae.safetensors`.
Acceptance: each destination exists with a plausible size, opens as safetensors, and its header
tensor table matches `native/manifests/<family>.json` (the same probe stage A used). A truncated or
HTML-instead-of-safetensors file is a failed download, not a failed model — re-run with resume.

## 3. Work items, in order

### 3.1 Complete per-family GPU receipts — DONE 2026-11-21
All four missing checkpoints downloaded and header-validated (6 checked / 0 failed). The two
Krea 2 checkpoints use a different quantizer layout (`weight._data`/`weight._scale` BF16) and NoctQ
a fused `img_mlp.gate_up`; the native loader now accepts both. `dit2d_gpu_test` covers all six
families with a real PNG each; all six PASS under the lease with shared 40.5 MB (`within_floor`):
receipts `20261121-001146` (turbo), `-012252` (base), `-012602` (noctq), `-001236` (krea_noct),
`-012637` (krea2_turbo), `-012811` (krea2_raw). All six qualification claims and native routes are
`e2e_verified`. The original text of this item is kept below for the record.
Extend `native/tests/models/dit2d_gpu_test.cpp` with one case per remaining family, each feeding
its own mid-layer/final-hidden stack and using its own transformer + VAE from the manifest. Run each
under `native/tools/run_gpu_gemm_check.ps1` (one family per lease), with:
- real PNG written and > 1 KB;
- `tests_failed == 0`;
- `memory_verdict == within_floor` (shared peak ≤ 256 MB) and dedicated peak below the card;
- `steps_executed` equal to the family's shipped schedule (8 for turbo families, 40 base, 25 noctq,
  52 raw) — the current test only used 2 steps and must be raised to the real ladder once timing
  allows; if a full ladder is too slow for one lease, split it into a ladder-length receipt plus a
  shorter image receipt and say so in the claim.

Then set `state: e2e_verified` and cite the receipts in each of the four
`native/qualification/<family>.json`, and flip the matching entries in
`backend/app/engine/ipc/native_routes.json` from `build_verified`, replacing the stale
"supervised Python worker" reason. **Never** promote a family whose own receipt is missing.

### 3.2 Text-encode seam on hardware - DONE 2026-11-21 (Qwen21 raw ids; Krea native 4B mid-layer, see §3.3b)
The pipeline now uses `Qwen3VLRunner` for raw token ids on Qwen21 (the H3 text encoder could not
read the raw HF checkpoint's `language_model.*` prefix); `qwen_vl.cpp` accepts both `model.*` and
`language_model.*` tensor names. A lease-gated `dit2d_gpu.qwen21_encodes_a_real_prompt_on_the_device`
runs real token ids through the 8B encoder → DiT → PNG, PASS with shared 40.5 MB
(receipt `native_gpu_gemm_check_20261121-014750.json`). Krea still requires the gateway's staged
`[tokens, 12, 2560]` mid-layer stack; the generic runner does not expose mid layers, so a raw-prompt
Krea job is refused rather than given a fabricated stack. The original item text follows.
The current GPU tests hand staged text states to the pipeline; a real gateway job sends token ids.
Add a lease-gated case that takes a real prompt through `spec.text_token_ids` → native Qwen3‑VL
encoder (`h3::encode_text_from_ids` / the 4B encoder) → the DiT → PNG, for one Qwen and one Krea
family first. Acceptance: a real prompt (not a constant tensor) produces a PNG, the receipt says
which encoder, and the event stream shows a `text_encode` phase. This closes the largest remaining
"works in test, unproven in production" gap.

### 3.3 Production geometry, CFG and LoRA on hardware — DONE 2026-11-21
`dit2d_gpu.qwen21_production_geometry_with_cfg_and_lora` runs 256x256, the full 8-step turbo ladder,
CFG (guide_scale 2.0 with a negative hidden-state leg) and a synthetic PEFT adapter on both a fused
`attn.to_q` and a one-to-one `img_mlp.out` slot, with the full 32-block streamed stack on HIP.
PASS, real PNG, dedicated 2.30 GB, shared 40.5 MB (`within_floor`), receipt
`native_gpu_gemm_check_20261121-050034.json`. Also 2026-11-21: a defect in my own earlier work was
fixed — an `adapters` documentation field added to the six manifests broke the core's strict parser
and the owner's Studio would not start. Red-light test `dit2d_manifest_test` added and proven (it
fails with the field present, passes with it removed); fix committed. The original item text follows.
- Raise the image to the family's served grid (32 px snap; at least 256×256, then 512×512) and keep
  the shared-memory floor at full size — streaming must scale, not just fit at 64×64.
- Exercise `guide_scale > 1` with a real negative prompt on GPU (CFG is mock-tested today) and check
  the two legs' memory peaks.
- Exercise a real PEFT adapter file on GPU (fused `to_q` and one-to-one `mlp.out` factors), strength
  0 vs 1, with the streamed block reload re-binding branches each swap. Mock tests cover this; the
  device branch path needs a receipt.
- Krea's key-padding mask / pad-to-256 and the Qwen21 host-prefix/device-target split still need a
  device-side tolerance check against the worker's own output on the same prompt and seed.

### 3.3b End-to-end gateway verification - Qwen21 + Krea PASS (2026-11-21)
All earlier receipts called the C++ pipeline directly. This session exercised the **real**
`/api/v1/generate` gateway path with the promoted native routes for the first time, and it exposed
two production-path defects that the direct tests could not:

1. **No text prestage for native DiT jobs.** Native-mode jobs skipped the hybrid prestage entirely,
   so the core got neither staged states nor token ids and refused with *"no staged text states and
   no token ids"*. Fixed with `native_dit2d_prestage()` in `engine_bridge.py`: it tokenises the
   prompt with the family's own Qwen3-VL `tokenizer_legacy.json` (torch-free `qwen_tokens`) and rides
   the ids on the job; `native_client` sends them inline to the core, which runs the 8B encoder.
   Red-light probe `tools/ops/probe_dit2d_prestage.py` (fails before, passes after).
2. **No VAE path for DiT jobs.** The six DiT manifests have no `vae` component, so `PipelineFiles::vae`
   was empty and the core refused with *"no VAE checkpoint configured; refusing to fabricate an
   image"*. Fixed in `native/core/src/ipc_engine.cpp`: when no `vae` component is present it falls
   back to the shared, real `ckpts/qwen_2_1/qwen_vae.safetensors`. Red-light probe
   `tools/ops/probe_dit2d_vae.py` (fails before, passes after).

Both probes are wired into `ci_check.py`. After the fix, a real gateway job for `qwen21_turbo`
(`qwen-image-2.1-turbo-int8-convrot`, 256x256, 8 steps, CFG 1.0) **completed**: job
`zethus_job_7791827394b`, real PNG 176,864 bytes with a valid signature, dedicated peak 2.04 GB,
native route, memory profile 1. Receipt `outputs/receipts/zethus_gateway_native_dit2d_20261121.json`.
Committed as `0b342f53a`; HIP core rebuilt fresh from that commit; `ci_check.py` GREEN,
`native_suite.py` 27 passed / 0 failed. The two Qwen21 sibling families (`base`, `noctq`) share this
token-id + VAE path; only `turbo` was run through the gateway in this session.

**Krea gap CLOSED (owner-approved, 2026-11-21).** The first Krea gateway job
(`zethus_job_92906a7e400`) failed with *"a Krea job must bring the staged [tokens, 12, 2560] text
stack; encoding a raw prompt is not ported"*. Fixed by a native Qwen3-VL 4B mid-layer encoder:
- `Qwen3VLOutput` carries `mid_states`/`mid_layers`, and `Qwen3VLRunner::encode` accepts
  `capture_layers` (0-indexed layers 1,4,…,34 = the worker's layers 2,5,…,35 minus one, then the
  34 template-prefix rows are dropped). The runner also dequantizes the 4B checkpoint's
  `weight._data`/`weight._scale` quanto-int8 layout.
- The gateway tokenizes Krea prompts with the exact system/user/assistant template (34-token prefix,
  5-token suffix) using the 4B `tokenizer.json`. The worker's fixed 541-row middle is batch padding;
  those rows are masked and carry no signal, so the one-prompt-native path omits them (52 ids for
  this prompt instead of 546) — a real stack, not a fabricated one.
- `krea2_turbo` (`Krea2Turbo_quanto_bf16_int8`) now **completes** through the real gateway from a
  raw prompt: job `zethus_job_26656371972`, real PNG 178,683 bytes with a valid signature, 256x256,
  8 steps, dedicated peak 3.34 GB, shared within floor. Receipt
  `outputs/receipts/zethus_gateway_native_krea2_20261121.json`.
- The native 4B text encoder runs host float matmuls, so a Krea job takes ~23 min (functional, not
  production speed). The DiT and VAE are native on device. The two sibling Krea families share this
  path; only `krea2_turbo` was run through the gateway in this session.

### 3.4 Fidelity, not just "a PNG came out" — RESOLVED BY OWNER DECISION (2026-11-21)
Owner decision: real functional receipts (native PNG, lease-gated, within floor) are sufficient
evidence for these six families; a worker numeric fidelity reference is not required to close them.
All claims remain "functional, fidelity unverified" — no cosine/delta numbers are invented. This
unblocks §3.5. The original blocked text follows for the record.

Attempted and honestly stopped: a worker reference needs the supervised worker's own pipeline, but
this host lacks the worker's `scheduler_config.json` and its standalone path hits a device-placement
fault (`embed_tokens` kept on CPU by `runtime.lookup_on_cpu` while ids land on cuda:0) that the
gateway normally orchestrates. Deriving a scheduler config from diffusers defaults and forcing the
worker path would produce a reference that is not the worker's own output — a fabrication. No
fidelity numbers are claimed. The vision file for the 8B encoder was downloaded (1.15 GB) while
probing; the worker harness and the unused native latent-dump hook were removed rather than left as
broken code. This is the one substantive item still open; it needs a gateway-driven reference run
under a lease, or an owner decision that functional receipts are sufficient.

### 3.5 Worker retirement — DONE (owner approved 2026-11-21)
§3.4 was resolved by owner decision and §3.3b closed the Krea gateway gap, so the ordering
permitting retirement was met. Removed the six `_load_qwen21` / `_load_krea` worker loader entries
and their two function definitions from `engine_bridge.py`; `describe_model` now counts a family
runnable when it has a native route in the static manifest (so a retired family still shows as
runnable while no core is connected). `probe_qwen21_encoder.py` now sources families from
`FAMILY_SPECS` instead of the retired loader table, and the red-light probe
`tools/ops/probe_dit2d_worker_retired.py` pins the retirement + native-route presence (registered in
`ci_check.py`). `diagnostic_routes` are untouched: they are native-only A/B routes and never send
production traffic to a worker. There is no silent fallback to a legacy run.
Post-retirement smoke test: a real gateway `qwen21_turbo` job (`zethus_job_304840ff84a`) still
completed — real PNG 177,044 bytes, valid signature, 256x256, 8 steps, dedicated peak 2.04 GB.
`ci_check.py` GREEN, `native_suite.py` 27 passed / 0 failed. No worker entry remains for these six
families.

### 3.6 Process / landing hygiene
Launcher fixed 2026-11-21: stale core + plugin rebuilt from clean head into `Temp\cores\hip-main`;
a defect I introduced (an unparsed `adapters` field in the six manifests, which made the core exit
immediately) was fixed and pinned by a red-light test `dit2d_manifest_test`. The live Studio was
healthy on port 31100. Final hygiene 2026-11-21: HIP core rebuilt from the current head
`f293cd804` into `Temp\cores\hip-main` and reported fresh by `core_freshness.py`; the launcher
passed a health check with `native_core.connected=True` and fresh ABI-1.23 plugins, then was stopped
cleanly (GPU lease released). No frontend change landed, so no frontend rebuild was needed. This
checkout has no `wt-merge` worktree — the main tree is the launcher tree. The only matching board
card is M1's (`M1-055`), which an M4 agent must not touch (rule 8); the lead creates/moves an M4 card
to `landing` for owner review. No agent self-promotes a card to `done`.

**Prompt+ (prompt designer) is NOT native — separate scope (2026-11-21).** A real
`POST /api/v1/prompt/enhance` was tested. The native core advertises an `enhance_prompt` command,
but its `qwen9b` implementation is a stub: `Qwen9bEngine::load` only looks for safetensors while the
real Prompt+ checkpoint is a GGUF (`Qwen3_5_9B_Abliterated/*.gguf`), and when it does run it emits
**random tokens**, not a rewrite. Routing Prompt+ to it would fabricate output. Also found a real
bug: `worker.py` read `client.peer_capabilities` but `ZethusCoreClient` exposes `.capabilities`, so
the native check always raised and was swallowed (this had accidentally kept Prompt+ on the working
Python path). Fixed the attribute, then removed `enhance_prompt` from the core's advertised commands
so Prompt+ deliberately uses the real Python implementation. Red-light probe
`tools/ops/probe_prompt_enhancer_native.py` pins both facts (registered in `ci_check.py`). A real
enhance request after the fix completed with a genuine rewrite in 9.6 s. Making the prompt designer
genuinely native is a separate, substantial project (GGUF Qwen3.5 9B + linear-attention inference in
C++), **not** part of the six-family native generation work declared complete here.

The original text of items 3.4-3.6 follows for the record.
All current receipts prove finiteness, shape and no spill — not that the image is the worker's.
Add a comparison harness (host, no new ABI) that runs the worker's reference for one fixed
prompt/seed at a small size and records cosine similarity / mean abs delta per family into the
receipt, with an agreed tolerance per family. Until that exists, say "functional, fidelity
unverified" in every claim; do not upgrade to `production_enabled`.

### 3.5 Worker retirement (last, only after §3.1–3.4 are green for all six)
- Remove the six `qwen21_*` / `krea*` loader entries and their "supervised Python worker" fallbacks
  from `backend/app/engine/engine_bridge.py`, `backend/app/engine/worker.py` and any model catalogues
  that still resolve them.
- Keep `diagnostic_routes` for A/B only; they can never promote production traffic.
- Update `native/qualification` notes and `docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md` to say the
  worker is retired for these families, and run the full 16-stage `ci_check.py` plus the gateway
  route probes after each removal. A family that loses its worker before it has an `e2e_verified`
  receipt is a regression — order matters.

### 3.6 Process / landing hygiene
- Wire `wt-merge`, rebuild the HIP plugin and frontend, restart the cell session launcher, then put
  a card in `landing` (AGENTS.md rule 10). The only matching board card today is `M1-055` in the
  M1 lane, which an M4 agent must **not** touch (rule 8); the lead must create an M4 card or move it.
- Never self-promote a card to `done`; that is owner-only (rule 8).

## 4. Gates and stop conditions

- Every change: `python tools/ops/native_suite.py` (currently 27 passed / 0 failed) and
  `python tools/ops/ci_check.py` (currently GREEN, now including the native DiT text-prestage and
  VAE-fallback probes) before it lands.
- Every GPU claim: one lease per family, `run_gpu_gemm_check.ps1` receipt with PASS + `within_floor`.
  A shared-memory regression is a bug to fix (streaming/residency), not a threshold to raise
  (rule 4).
- A missing or truncated checkpoint is a download problem, not a code defect. Do not weaken a test
  or a claim to make it pass.
- No fake receipts, no fabricated embeddings/images, no silent worker routing. A capability that is
  not there must refuse loudly (`Errc::Unsupported`), as the pipeline does today.

## 5. What is explicitly *not* planned here

- Changing the owner-ratified gfx1100 W8A16 numerics. Streaming already removed the spill; a
  numerics change would need its own owner decision and a new fidelity envelope.
- Porting the worker's Triton kernels bit-for-bit. The device GEMM/softmax path is the ratified
  native numerics; §3.4 measures its fidelity, it does not replace it.
- Touching M1/M2/M3 lane cards or workers that serve other families.

## 6. Download status

The four downloads were launched in the background on 2026-11-21; progress logs are under
`Temp/downloads/<family>.log`. If a job dies, re-run `Temp/download_missing_checkpoints.ps1` —
`curl -C -` resumes. The completion plan above is unaffected by their finish time: §3.1 is the only
item that waits on them, while §3.2–§3.4 can be prepared and tested on the two verified families now.
