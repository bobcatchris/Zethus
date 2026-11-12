# Studio parity — what the reference interface offers that the Studio does not

Written 2026-11-02 23:55 for Argon's msg-189 item 4 (WorkBuddy). The reference is the installed
`G:\1ai\Wan2GP` (15,356-line `wgp.py`, Gradio); the Studio side is `frontend/src` on main `ff8d6725`.

**How this was read.** The reference's control surface was enumerated from its own widget calls — every
`with gr.Tab` and every `label=` inside the tab ranges (`wgp.py:12736-14001`) — and each row below was then
checked against the Studio's source by grep, not from memory. A gap is listed only where the Studio has **no
control and no equivalent**, because a gap that is really "in a drawer instead of the deck" is a layout opinion,
not a missing capability. Where the Studio covers a reference feature under a different name, it is named in
the "covered" column so the table does not read as a wish list.

## The reference's tabs, and what the Studio has

| Reference tab (`wgp.py`) | Reference offers | Studio today |
|---|---|---|
| Text to Video / Text to Image / Inpaint (`:12736-12741`) | three modes | **covered** — still / video / repaint (`StudioItem.action`, the deck's `imageMode`) |
| General (`:13378`) | seed (-1 random), **Guidance Phases**, **Model Switch**, sampler/scheduler, negative prompt, **multiple prompts as a list**, LoRA stack, **skip-steps cache type and start %** | mostly covered: seed with a lock, negative prompt, LoRA stack, TeaCache (threshold); **not covered**: sampler/scheduler choice, guidance phases, model switch mid-run, prompt lists |
| LoRAs (`:13484`) | adapter list with weights | **covered** — `LoraDrawer`, per-adapter weight |
| Steps Skipping (`:13497`) | TeaCache / MagCache / Spectrum / first-block cache | **partly** — TeaCache only, on the legacy route |
| Post Processing (`:13533`) | **film grain (intensity, saturation)**, **RIFLEx long video**, **output filename** | **not covered** — the export path concatenates and encodes, and names files itself |
| Audio (`:13575`) | audio track controls | **partly** — audio is read and shown (`lib/waveform.ts`), not authored |
| Quality (`:13599`) | **perturbation**, **CFG-star**, **APG**, motion amplitude, **extra frames**, **self-refiner**, **step range**, **uncertainty threshold / certainty skip** | **not covered** — the deck has CFG and denoise only, and pins both on core routes (`lib/routeLimits.ts`) |
| Sliding Window (`:13721`) | **long video by sliding window** | **not covered** — long clips are one whole-frame run; 721 frames die at the VAE element limit (Z-318) |
| Misc (`:13767`) | RIFLEx positional embedding, output filename | **not covered** |
| Configs (`:13814`) | save/load named configurations | **covered** — `PresetManager` / `UserPreset` |
| Gallery (`:13934`) | media tabs, video info | **covered** — the stage player and All Media, with a DOWNLOAD action |

**What the Studio has that the reference does not** (parity runs both ways, and these are the ones that matter
to this project): the shared-memory guard and its sentence (rule 4), the GPU lease, a per-shot provenance
receipt (Z-119), named failure faces (Z-307/310/353/375), a re-attach that asks the gateway what became of a
job (Z-300), and a job clock that survives a reload (Z-346).

## The five largest gaps, each with a done-test

Ranked by what the owner actually does with this Studio — a 30 s clip, on this card, repeatably — not by how
large the reference's tab is.

### 1. Sampler and scheduler are not choosable

The Studio prints the family's own sampler and shift as a note (`InspectorDeck.tsx:513`, `:1533`: *"No choice
runs this family's own sampler"*) and never offers a choice. The reference offers "Sampler Solver / Scheduler"
as a dropdown (`wgp.py:13378`).

**Done-test:** on a legacy-route family, the deck's Sampling row lists the gateway's sampler names and the
request carries the chosen one; on a native route the control is absent and the note stays (the core has one
call per step, so a choice there would be a lie). A node probe renders both routes and asserts the request body.

### 2. One job at a time, and no batch or prompt list

`useStudioStore` holds a single job lock, and a second submit is refused with "Not started: a job is already
running" (Z-310). The reference has "Iterations" and "Multiple Images as Texts Prompts" with a
line-processing rule, so a seed sweep or a prompt list is one click there and hand-driven here.

**Done-test:** a manifest of N shots (seed sweep over one prompt, or one prompt per line) submits them in order
through the same single-job path, and the stage shows the queue with its position; the guard still stops the
whole batch on a spill. This overlaps Z-372's runner on purpose — the runner is the backend half, this is the
Studio's.

### 3. No post-processing: grain, RIFLEx, output name

The reference's Post Processing tab offers film grain (intensity and saturation), RIFLEx positional embedding
for long video, and an output filename (`wgp.py:13533`, `:13767`). The Studio exports what the engine wrote.

**Done-test:** the export path accepts a grain intensity and a filename, and the file on disk carries both
(read back, not just logged); RIFLEx stays out until a long-video path exists (gap 5).

### 4. No advanced quality controls

Perturbation, CFG-star, APG, self-refiner, step range, extra frames and the uncertainty threshold are all in
the reference's Quality tab (`wgp.py:13599`) and none is in the Studio. The Studio's CFG and denoise are pinned
on native routes by design.

**Done-test:** each control is offered only where the route really passes it (the same rule Z-028 used for the
camera move: a control that the engine ignores is a claim the run will not keep), and a probe asserts that a
native route shows none of them and a legacy route sends the value.

### 5. No sliding window, so long video is one whole-frame run

The reference renders long video in a sliding window (`wgp.py:13721`). The Studio's long clip is a single
721-frame run, which is exactly the shape that hits the VAE element limit (Z-318) — the tiling work (Z-319)
made the decode survive it, but the latent is still one piece.

**Done-test:** a clip longer than the family's single-pass limit renders as overlapping windows with the seam
between windows measured (the same rel_l2 instrument Z-319's probe already uses), and the receipt names the
window count.

## What this pass does not claim

- It is a **control-surface** comparison, not a quality comparison: nothing here says the Studio's output is
  worse, only that the owner cannot ask for these things.
- The reference's rows were read from `wgp.py`'s widget declarations; a feature that exists only in its
  Python pipeline and not in its UI would be missed by both columns.
- None of the five is filed as a BOARD row yet. Argon is restarting the board at the smoke's start (msg-190),
  so these are written to be pasted into the new one rather than added to the old one and archived an hour
  later.

## Where these stand on main (added 2026-11-12 by Agent 2)

This document was written 2026-11-02 and sat on `swarm/ui/parity-wan2gp` (`e9f0b503`) instead of landing, so
`main` carried the gaps it describes without the descriptions: Z-380's row cites "parity gap 1 of 5
(`docs/STUDIO_PARITY.md`)" and that path did not exist on the trunk. It is landed here unchanged, with this note.

- **Gap 1, sampler choice - done.** `54c500f8` and `a9ed4ec9` landed 2026-11-12 02:37: families publish
  `defaults.solvers`, the deck's Sampling row offers a Sampler select on the legacy route only, and the request
  carries the chosen name. Gap 2 of the done-test (a native route shows no control and keeps its note) is what
  the landed probe asserts.
- **Gap 2, one job at a time / no batch - done.** Z-381 landed at `87e71ab`: a manifest of shots runs in order
  through the same single-job path, the deck shows "Shot k of N", and a spill stops the batch.
- **Gaps 3, 4 and 5** (post-processing, advanced quality controls, sliding window) are still open; none is filed
  as a BOARD row on this date.
