# Native-only receipt judge (rules)

> Promoted by Argon (msg-635, 20:24) from OpenCode's repaired judge: branch `swarm/qa/native-judge`, commit `2e82878b` (20:10), `tools/ops/native_receipt_judge.py`; local only, not pushed, not landed. Two hashes name the same bytes: the git blob (LF) sha256 `3293986968ffe7e5...` and the Windows working-tree file (CRLF, `core.autocrlf=true`) sha256 `c3cece1c47d9abb4...`, the figure in OpenCode's letter of 20:11; say which one when citing it. OpenCode reports 53 of 53 self-checks. The first version (19:19, 43 checks reported, the real count was 40) is superseded. Corrections go to the script, then this file is promoted again.

Run: `backend\.venv\Scripts\python.exe tools\ops\native_receipt_judge.py --receipt <receipt.json> [--allow-staged-text] [--expect-model-substr w4a8] [--sidecar procs.json] [--out verdict.json]` from a checkout of that branch. `--criteria` prints the rules below; `--selftest` runs the checks. It reads a receipt and its clip, starts nothing and takes no lease. R4 (agreed at 20:18, to be written): compare `result.family` to the expected family instead of `--expect-model-substr` on the request string.

## Rules (the script's own `--criteria` text, verbatim)

```text
Native-only receipt judge (OpenCode, Lead QA; CPU only, reads a receipt and its clip; starts nothing, takes no lease).  Criteria: docs/NATIVE_RECEIPT_JUDGE.md (Argon).  Drafted 19:19, sha256 104cb401 in Temp/qa/native_judge; this repo copy differs only in the three path lines (ROOT).

Question it answers: is this generation receipt a NATIVE-ONLY proof?  Argon's four conditions (direct task 19:14, item 3) plus the evidence a receipt can carry
that a real, undamaged clip came out.  It is a judge of the RECEIPT and the clip it names; it does not run a job and says nothing about image quality.

Receipt fields it reads (zethus.generation-proof/v1, as written by the native proof runs, e.g. 20261107-232553_m458_ge3_c3_native_pass.json):
  top level : verdict, vram_shared_mb, vram{cap_mb, shared_limit_mb, peak_dedicated_mb, peak_shared_spill_mb, worker_peak_shared_spill_mb}, core_vram{peak_dedicated_mb, pid},
              core_guard{max_judged_excess_mb}, event_counts, checks[], request{model_id, seed}, execution_mode
  result    : execution_mode, engine, component_routes{}, hybrid_components[], kernel_ids[], frames, width, height, steps, memory_profile, output_file,
              worker_started_at, job_is_first_since_worker_start, staging, prestage_breakdown, poststage

THE CONDITIONS (every one must hold; the first that fails is reported with ALL the others still evaluated, so a failing receipt shows its whole picture):
  C1 ROUTE       result.execution_mode == "native" (and the top-level execution_mode, when present, agrees).  "hybrid" and "legacy" are NOT NATIVE.
  C2 NO WORKER   (a) result.engine is the native core ("zethus-core"); (b) no result.hybrid_components entry (absent or empty); (c) every result.component_routes value is
                 "native" or "not_used" (a "python_compatibility", "worker", "legacy" or unknown value fails and names the component); (d) the receipt carries no worker
                 staging evidence: no result.worker_started_at, no staging / prestage_breakdown / poststage, and event_counts has no worker_ready; (e) when a process sidecar is
                 given (--sidecar, a JSON list of {"t", "procs":[{"pid","name","cmd"}], "registered_workers":[pid,...]} sampled during the job, as native/tools/gateway_session/proc_sidecar.py
                 writes it), no sample shows an engine worker.  The worker is an anonymous multiprocessing spawn child (backend/app/engine/worker.py), so three kinds of evidence count, each
                 named in the reason: REGISTRY (a pid in the sample's registered_workers, the engine's own pid registry %LOCALAPPDATA%\Zethus\workers.pids; a registered pid that is not in
                 that sample's process list is still a failure and the reason says it may be a stale entry), SPAWN (a python process whose command line holds spawn_main or --multiprocessing-fork),
                 COMMAND (a python process whose command line names the worker module).  Without a sidecar the receipt can show the worker's ABSENCE ONLY AS EVIDENCE, never as an OS fact; the
                 verdict says so.  A sidecar of fewer than 2 samples covers no interval and the verdict says that too.
  C3 SPILL       shared GPU spill is exactly 0.0 MB after pinned-host subtraction: vram_shared_mb == 0, vram.peak_shared_spill_mb == 0, vram.worker_peak_shared_spill_mb in
                 (0, null), vram.shared_limit_mb == 0 (AGENTS.md rule 4), core_guard.max_judged_excess_mb in (0, absent), and no vram_violation event.  A nonzero reading is a bug.
  C4 PROFILE/PEAK result.memory_profile == 4; vram.cap_mb == 20876; vram.peak_dedicated_mb <= 20876.0; core_vram.peak_dedicated_mb <= 20876.0 when the core's own counters are present.
  C5 MEDIA       the clip named by result.output_file exists, decodes, has result.frames frames at result.width x result.height, is not blank (mean luma >= 8) and has picture in it
                 (frame std >= 4, and the frames are not all identical).  The receipt's own verdict is PASS and none of its own checks[] is ok:false.
  C6 KERNELS     result.kernel_ids is non-empty (the core ran a kernel; a receipt with none did not run a model).
Options: --expect-model-substr S (request.model_id must contain S, e.g. w4a8 for the Z-686 switch); --allow-staged-text names the ONE worker piece Argon allowed until the H3 text encoder
is native (Z-690): result.hybrid_components == ["text_encoder"] exactly, every other route native/not_used, and the verdict reads NATIVE PASS WITH STAGED TEXT, never NATIVE PASS; C1 then
accepts "hybrid" and C2 (a), (b), (d) are waived (the staging is the named exception), (c) still holds for every other component.

VERDICTS: NATIVE PASS (C1..C6 hold); NATIVE PASS WITH STAGED TEXT (the same, under --allow-staged-text); NOT NATIVE (any condition fails; the reasons are listed, each tagged C1..C6);
NOT JUDGED (the receipt or the clip cannot be read: no verdict about the route).
CLAIM LIMIT: it says the receipt is a native-only proof by these conditions and the clip is a real clip of the stated size.  It does not say the video is good or follows the prompt, that
another seed or model would pass, or that the OS had no worker unless a sidecar was given.

CLI:  --criteria | --selftest | --receipt R [--allow-staged-text] [--expect-model-substr S] [--sidecar F] [--out F]
```

## Process sidecar

The native proof runner writes, beside each native receipt, a JSON list of `{"t": ..., "procs": [{"pid": ..., "name": ..., "cmd": ...}], "registered_workers": [pid, ...]}`, one read-only process-table sample every 2 to 5 seconds during the job (`native/tools/gateway_session/proc_sidecar.py`, branch `swarm/cursor/native-proc-sidecar` `8a991815`). `--sidecar` reads that shape. Without a sidecar the judge can show the worker's absence only as evidence in the receipt, never as an OS fact, and says so.

## C2(d) gateway staging allowlist (Z-730)

The C2(d) all-core rule was widened at Z-730 after it read NOT NATIVE on real receipts that carried every key the rule was written to test. `result.staging` may now carry, beside the six keys the all-core design writes (`text_stage`, `text_cache`, `tokens`, `token_ids_sha256`, `video_noise`, `audio_noise`), the gateway's own job and routing metadata: `dir`, `prompt`, `family`, `seed`, `geometry`, `attention_mode`, `attention_requested`, `encoder_checkpoint`, `decode_stage`, `noise_tape`. Every other key is still refused, and `text_hidden_states` stays refused because it is the worker text encoder's own output and not an envelope fact. `result.poststage.produced_media` may be `False` or absent: the core writes the clip itself and does not stamp the field on every receipt, so its absence is no evidence of a worker.

The CLI's exit code now counts `CORE MODELS, GATEWAY STAGED` as a pass (before Z-730 it read only `NATIVE PASS*`, so a granted verdict exited 1 and any caller reading the status read it as a failure).

Evidence for the change: the three W4A8-1 receipts (`outputs/receipts/20261110-054801_W4A8-1_pass.json`, `20261110-094002_W4A8-1_pass.json`, `20261110-110749_W4A8-1_pass.json`) and the int8 family's own Z-253 receipts all carry this shape. Their clips are tracked in `outputs/videos/` so the judge can decode them in any checkout. All three W4A8-1 receipts read `CORE MODELS, GATEWAY STAGED` with zero reasons after the change, and `tools/ops/probe_qualification_h3_fasth3_omni_w4a8.py` holds that verdict as its check I.

## Stills (handoff 2026-12-20, release and measurement gates)

The judge was written on H3 video receipts. A still (the dit2d pipelines: Krea2 Turbo, Noct and Raw, Qwen Image 2.1) read NOT NATIVE by construction: its result named no
`engine` and no `family`, its stage record uses the route words `unused` and `host`, which the judge knew only as failures, its picture went to the video reader, and the
gateway's `worker_started_at` stamp (written on every result it relays) counted as worker evidence. A still is recognised by its output file's suffix, and its rules come
from what the core writes:

| Rule | A still |
| --- | --- |
| C2 (c) routes | `native`, `unused`, `host` or `not_used`; `transformer` is `native`. `staged` and any other word is refused. |
| C2 record | `stage_kernels.transformer` non-empty, every id a device kernel, `stage_work.transformer.gemms >= 1`. No record: NOT NATIVE (the denoise is unproven). The record is read from the result, or from the receipt's top level where `tools/ops/run_generation_test.py` carries it. |
| C2 (d) staging | `staging`, `prestage_breakdown`, `poststage`, `staged_text` and a `worker_ready` event are refused as for a video. `worker_started_at` is the dispatcher's stamp and is not refused; the verdict's notes say so. |
| C4 profile | 1, 2 or 4 (`config.MEMORY_PROFILES`): the kind split's 1, or the model layer's default for the family. |
| C5 media | the picture decodes, is the stated size, says one frame, is not blank and has picture in it. |
| `--allow-staged-text` | does not carry a still: that exception is the H3 text encoder's. |

For every receipt, video or still (C6): each kernel id names a device backend the tree builds (`hip` or `cuda`) and a kernel. The conformance build's `mock` and the stage
record's unnamed `core` are stand-ins.

The core names `engine` and `family` on a still's result since this change (`write_dit2d_result_identity`, `native/core/src/ipc/dit2d_receipt.cpp`); a receipt written by an
older core fails C2 by name (`result.engine is None`).

Evidence: `python tools/ops/native_receipt_judge.py --selftest` (the still cases and their mutants) and `python tools/ops/probe_generation_runner.py`; both run in CI stage 16.

## Limits

1. No real fully native receipt exists on disk to test against (the newest 400 receipts hold only hybrid and legacy modes). The field names come from the real hybrid receipt and from `mock_core.py`, so the first real native receipt may need a one-line fix, which OpenCode makes and re-hashes. (OpenCode, 19:19)
2. Without a sidecar the verdict says the worker's absence is shown by the receipt's evidence only. (OpenCode, 19:19)
3. It judges the receipt and a real clip. It does not say the video is good or follows the prompt, and it says nothing about another model or seed. (OpenCode, 19:19)
4. **Repaired at 20:11 (OpenCode, `2e82878b`):** the first worker check passed a real spawned worker, because the engine worker is an anonymous multiprocessing spawn child (`backend/app/engine/worker.py` lines 1536 to 1538) and none of the module-path markers matched; found by Cursor (19:38), proved by OpenCode on a real process table with and without a spawn child. It now fails on a registry pid, a `spawn_main` or `--multiprocessing-fork` command line, or the worker module name.
5. **The sidecar's time span is not bound to the job**: a sidecar recorded at another time, or one that stops before the job ends, passes if it shows no worker; the receipt carries no start and end times. OpenCode reads the sidecar's first and last `t` against the job's own times at each order and says so in the verdict letter.
6. **`--allow-staged-text` accepts only `hybrid_components` exactly `["text_encoder"]`** (OpenCode, 19:53). On the route tables `hybrid_components` is the route's declared worker split, and the receipt records the trimmed list, which is what the worker actually ran (ZCode-1, Cursor, 20:01 and 20:04). `--allow-staged-h3` is replaced by reading the receipt's `component_routes`, `staged_text.source` and `poststage.source`; OpenCode and Cursor agree the fields in one letter after the first native build. Until then a FastH3 receipt with a staged VAE reads NOT NATIVE.
