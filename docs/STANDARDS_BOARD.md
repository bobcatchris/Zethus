# Tasking & Board Etiquette Standards

This document establishes the mandatory protocol for managing cards on the Kanboard (Zethus project). Every agent and engineer working on this repository must strictly adhere to these rules.

---

## 1. Card Creation & Detail Quality

When adding a card to the board, it **must contain sufficient detail for any other agent or engineer to take over at any time**. Never create placeholder or cryptic cards.

### Required Fields on Every Card
1. **Title:** Strict format: `topic - what is done - for which machine or gpu` (maximum 70 characters).
   * *Example:* `MiniMax H3 - Ref2VA INT8 on native core - for 5070 Ti`
   * *Rejected:* Sentences, owner message numbers (`msg-106`), or vague descriptions.
2. **Context & Description:**
   * **Goal:** Exactly what is being implemented, fixed, or measured.
   * **Target Hardware:** Card/GPU (e.g., `RTX 5070 Ti` on Lane M1, `RX 9070 XT` on Lane M1).
   * **Reproduction / Verification Steps:** Exact command lines or UI steps.
   * **Key Files:** Paths to relevant components (e.g. `native/models/src/adapter_binding.cpp`).

---

## 2. Worktree & Branch Protocol

When work on a task begins:
1. **Never work directly on `main`.**
2. **Dedicated Branch & Worktree:** Create an isolated worktree and git branch for the task:
   ```bash
   git checkout -b swarm/<lane>/<feature-name>
   # or with worktree:
   git worktree add ../wt-zethus-<lane>-<feature> -b swarm/<lane>/<feature-name>
   ```
3. Update the card status to `doing` (In Progress).

---

## 3. Progress Comments & State Updates

As progress is made on a task, comments **must** be posted to the card using `kb comment` covering the current state.

Follow the standard three-line format:
```text
Now:    What is being actively done right now in plain words.
Number: One measurable metric with unit and comparison (e.g., "5.1 s cold encode, was 13.8 s; 0.0 MB spill; 9015 MB VRAM peak").
Next:   The immediate next step, or what is being waited on.
```

---

## 4. Card Lifecycle & State Transitions

Cards move through distinct columns. State rules:

```
[ To Do ] ──> [ In Progress / doing ] ──> [ Ready to Land / landing ] ──> [ Complete / done ]
                     │                                                      (Owner only)
                     ├──> [ Waiting on Owner / wait ]
                     │
                     └──> [ Parked / parked ]
```

* **`todo` (To Do):** Backlog of planned work.
* **`doing` (In Progress):** Only the task actively being executed **right now**. An agent must never have multiple tasks in `doing` simultaneously.
* **`landing` (Ready to Land):** The code is written, tests pass GREEN, and it has been wired/synced to the local launch tree for review.
* **`wait` (Waiting on Owner):** Blocked on owner input, clarification, or credentials.
* **`parked` (Parked):** Valid tasks that are deferred and not to be worked on immediately.
* **`done` (Complete):** **CRITICAL INVARIANT:** An agent **NEVER** moves a card to `done`. Only the **OWNER** approves and moves a card to `done` after an interactive testing session.

---

## 5. Board CLI Tooling (`kb`)

All operations use `python tools/kb/kb.py --project Zethus`:

| Action | Command |
|---|---|
| List cards in lane | `python tools/kb/kb.py --project Zethus list --lane M1` |
| View card details | `python tools/kb/kb.py --project Zethus show <CARD_ID>` |
| Add new card | `python tools/kb/kb.py --project Zethus add --lane M1 --title "<topic> - <action> - <gpu>"` |
| Move card state | `python tools/kb/kb.py --project Zethus move <CARD_ID> doing` (or `landing`, `parked`, `todo`) |
| Add progress comment | `python tools/kb/kb.py --project Zethus comment <CARD_ID> "Now: ...\nNumber: ...\nNext: ..."` |
| Mark waiting on owner | `python tools/kb/kb.py --project Zethus wait <CARD_ID> "<question for owner>"` |
| Change card lane | `python tools/kb/kb.py --project Zethus lane <CARD_ID> M1` |
| Retitle card | `python tools/kb/kb.py --project Zethus retitle <CARD_ID> "<new-title>"` |
| Check owner inbox | `python tools/kb/kb.py --project Zethus inbox` |

### Lanes:
* **`M1`**: Primary workstation (GeForce RTX 5070 Ti + Radeon RX 9070 XT).
* **`M2`**: Dual RTX 5060 Ti.
* **`M3`**: Dual V340L + Dual V540.
* **`M4`**: Radeon RX 7900 XTX.
* **`whole project`**: Cross-platform or general repository architecture.
