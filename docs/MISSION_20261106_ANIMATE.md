# Mission 2026-11-06 — Animate completeness (owner order 01:47, 8 hours, full GPU)

Owner's words: implement the missing features, UI updates and bug fixes across the Animate tab,
the Prompt Enhancer, and the GPU controls, with the `wan2gp` UI and backend as the behavioral
reference. Window: 01:47 to 09:47 CST. One GPU lease holder at a time, judged spill 0.0 MB after
pinned-host subtraction, Profile 4 peak dedicated at or under 20,876 MB. Argon coordinates
(msg-458); QA (OpenCode) is the merge hand; nothing lands on red.

## Acceptance criteria (one per item; a slice is done when its criterion is proven, not written)

1. **Z-641 H3 Fast Control Image** (`h3_fasth3_omni`): the Animate tab offers selectable Control
   Image options for this family; a judged leg shows the chosen image conditioning the output
   (receipt names the control field the job carried).
2. **Z-642 10Eros TeaCache** (`h3_eros`): TeaCache options are selectable for `10Eros_Max_H3`;
   two judged legs (off and on) complete; the off leg is the reference path unchanged, the on leg
   names the TeaCache settings it ran with and its wall time.
3. **Z-643 ltx25_uncensored Control Image**: the missing Control Image options exist for this
   family and reach the pipeline (receipt names the field).
4. **Z-644 ltx25_uncensored Denoise**: two judged legs at two denoise values produce measurably
   different outputs (frame-difference metric in the receipt); before the fix the same pair is
   the named baseline showing no difference.
5. **Z-645 ltx25 image-to-video conditioning**: with an image provided (standard or inpaint),
   the output's first frame is conditioned by it (receipt carries the first-frame similarity
   figure against the provided image); the pre-fix baseline names the drop point (gateway,
   bridge, worker, or pipeline) with file and line evidence.
6. **Z-646 Continue Video / Continue Last Video, all video models**: where `wan2gp` shows them
   under Start with Image, Zethus exposes Control Image functions, Continue Video and Continue
   Last Video for every video family; judged legs on one H3 family and one LTX family; a video
   staged in the Reel Sequencer can be continued through the same controls.
7. **Z-647 Prompt Enhancer auto-uncheck**: accepting an enhanced prompt clears the Prompt
   Enhancer toggle in the same action; a following Animate click sends the accepted text once,
   unenhanced (probe or page receipt).
8. **Z-648 Prompt Enhancer duration/model-aware**: the enhancer's output format follows the
   selected family's prompting methodology and scales with the selected duration; fixtures for
   two families at two durations show both differences.
9. **Z-649 Unload GPU intermittent failure**: the failure is reproduced or cornered to a named
   cause with evidence; after the fix, three consecutive unload-after-job cycles return VRAM to
   the pre-job baseline (receipts name dedicated MB before and after).
10. **Z-650 Last generation time**: a status box immediately right of Unload GPU shows the last
    completed generation's duration, sourced from the job's own finished event.
11. **Z-651 Control Image drag-and-drop**: every Control Image input accepts an OS file drop and
    a drag from the Studio gallery/stage strip (the circled strip in the owner's screenshot);
    a page probe exercises both drop paths.

## Phases

- **Phase 0, audits (01:50-02:45, CPU, parallel).** Each lane files evidence, not opinions:
  Cursor `Temp/cursor/m458_audit.md` (native and hybrid route side: what the core accepts for
  control image, continuation, denoise; the core side of unload); ZCode-1 `Temp/zc1/m458_audit.md`
  (gateway schema, bridge plumbing, the ltx2 pipeline drop points for denoise and first frame,
  the prompt enhancer's inputs); WorkBuddy `Temp/workbuddy/m458_audit.md` (Animate tab control
  surface per family, enhancer toggle state, Unload GPU button wiring, gallery drag source);
  ZCode-2 `Temp/zc2/m458_wan2gp_reference.md` (the reference behavior: Start with Image, Continue
  Video, Continue Last Video, TeaCache, per-family control image semantics). QA files the landing
  order and probe plan `Temp/qa/m458_landing_order.md` by 03:15.
- **Phase 1, implementation (02:45-05:30, CPU, held branches).** One branch per row, probes with
  every slice, mutants where a judge is touched. Z-640 lands first, before any judged session of
  this mission (the phase-opening word, msg-458). Landings roll as slices clear QA, they do not
  batch at the end.
- **Phase 2, judged GPU legs (from 05:00, serial, one lease).** Cursor holds the lease as session
  owner; QA judges. Order: G-A ltx25 (Z-644 and Z-645 together), G-B H3 Fast control image
  (Z-641), G-C 10Eros TeaCache off/on (Z-642), G-D continuation on one H3 and one LTX family
  (Z-646, with Z-643's field proof folded into the LTX leg), G-E unload cycles (Z-649). A leg
  that goes red loops back to its owner lane named, with the receipt; it does not loosen a bar.
- **Phase 3, close (08:30-09:47).** No new slice starts after 09:00. QA runs the final pack over
  what landed; Argon closes with the gates table: every criterion green, or named red with the
  reason and its owner.

## Standing constraints

- Plain FL2VA stays closed as a product (owner, 2026-11-05 02:37). It is not a continuation
  test family unless Argon says so on a lane's ask.
- The hide line (Z-622 slice `4a6c0126`) stays dormant; word 6 has not been given and this
  mission does not ask for it.
- Profile rules unchanged: image Profile 1, video Profile 4 defaults, user override wins;
  receipts name the deciding layer (`memory_profile_layer`).
- The gateway stays torch-free; anything heavy goes through the engine bridge.
## Close (2026-11-06 09:47, Argon msg-481)

Closed on QA's final pack (mailbox 09:25) and the gates table in msg-481, which is the
record of this plan. Green on the card: Z-641 (G-B), Z-642 Skip Steps on the reference
ruling (G-C), Z-644 and Z-645 (G-A, byte-identical Studio-body clips; one named
deviation, the resolved-steps echo, Z-654). Done in code: Z-647, Z-648. Z-646's gateway
and the full wired set are on main; its judged legs (G-D) and the sequencer-staged
continuation are named UNRUN into the next phase. Z-649's intermittent Unload cause is
named to bytes (the launcher's UTF-8 BOM against the registry reader) and the one-word
fix is landed (1a19bf8); the six-cycle card proof is UNRUN and is the next phase's first
card leg on pin2b. Z-650 and Z-651 are built and held, probe-green, ungated. Z-653 was
scoped out at the start and never built. Findings filed: Z-654, Z-655, Z-656, Z-657,
Z-658. Card minutes 38.8 of 104 booked; spill 0.0 MB on every judged job; the close
letter names every red and unrun item with its owner.
