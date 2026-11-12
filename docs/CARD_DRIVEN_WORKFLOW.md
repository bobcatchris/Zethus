# AGENT WORKFLOW: CARD-DRIVEN (NO SPECIALISTS, NO LANES)

**Owner Directive (2026-11-12):**
Lanes and specialist designations are permanently retired. Any agent/model can do any job.

## Simple 4-Step Cycle:
1. **Grab a Job from the Cards:** Look at Kanboard Project 4 ("Zethus", swimlane M4) or `BOARD.md` TODO rows. Pick the top open task card.
2. **Implement in Your Worktree:** Write and run tests/probes locally in your isolated worktree. Do not start GPU tasks without lease verification (`python tools/ops/gpu_lease.py status`).
3. **Commit Your Work:** Commit your changes to your feature branch with a clear commit message.
4. **Handoff:** End your turn. The owner will designate/pick a model to merge your branch onto `main`.

Do not wait on Argon to assign topics. The cards are the single source of work.
