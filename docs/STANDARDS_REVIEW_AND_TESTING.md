# Ready to Land & Owner Review Protocol

This document establishes the exact, repeatable operating procedure for preparing work for owner review, wiring the local launch environment, conducting review sessions, and handling bug triage.

---

## 1. Wiring the Local Launch Environment to the Feature Branch

When a feature or bugfix is completed, the local launcher workspace (e.g. `wt-merge`) must be brought up-to-date with your branch so the owner can interactively test the exact changes.

### Step-by-Step Procedure:

1. **Commit and Push Branch Changes:**
   In your development repository (`/home/chris/Zethus` or your worktree):
   ```bash
   git add -A
   git commit -m "<type>(<scope>): <clear description>"
   git push origin <branch-name>
   ```

2. **Sync the Launcher Working Tree (`wt-merge`):**
   Navigate to the launcher workspace directory (e.g. `/home/chris/wt-zethus-nvidia-tp1-scratch/wt-merge`):
   ```bash
   cd /home/chris/wt-zethus-nvidia-tp1-scratch/wt-merge
   git fetch origin
   git merge origin/<branch-name> # or merge the branch directly
   ```

3. **Rebuild Native C++ Binaries (if native code changed):**
   If any files in `native/` were modified:
   ```bash
   cmake --build Temp/build/linux-gcc-cuda-release --target zethus-core -j 8
   ```

4. **Rebuild Frontend Assets & Sync Distribution:**
   If any files in `frontend/` were modified:
   ```bash
   cd frontend
   npm run build
   cd ..
   # Ensure dist/ and src/ are mirrored in the launcher tree
   rsync -av frontend/dist/ /home/chris/wt-zethus-nvidia-tp1-scratch/wt-merge/frontend/dist/
   rsync -av frontend/src/ /home/chris/wt-zethus-nvidia-tp1-scratch/wt-merge/frontend/src/
   ```

5. **Restart the Cell Session Launcher:**
   Kill any running server process (e.g. `linux_cell_session.py` or uvicorn instance):
   ```bash
   pkill -f "linux_cell_session.py" || true
   pkill -f "uvicorn app.main:app" || true
   ```
   Relaunch the session script:
   ```bash
   /home/chris/wt-zethus-nvidia-tp1-scratch/venv-cuda/bin/python native/tools/gateway_session/linux_cell_session.py \
     --serve --studio --allow-proc obsidian --allow-proc ZCode --task studio-nvidia
   ```
   Verify that port `31199` is listening and answering `GET /api/v1/system/health`.

---

## 2. Moving the Card to "Ready to Land"

Only after the launcher environment is wired and confirmed running:
1. Move the card to `landing` using the Kanboard CLI:
   ```bash
   python tools/kb/kb.py --project Zethus move <CARD_ID> landing
   ```
2. Post a comment on the card with:
   * Commit SHA.
   * Worktree/branch name.
   * Exact testing instructions for the owner (model ID, prompt, resolution, settings).

---

## 3. Owner Review Session & Approval Invariant

* **Interactive Testing:** The owner opens the Studio UI and runs the verification scenario.
* **Card Completion:**
  * **An agent NEVER moves a card to `done`.**
  * ONLY the owner moves the card to `done` after the testing session passes.

---

## 4. Immediate Bug Triage Protocol

If the owner encounters a defect, regression, or unexpected behavior during testing:
1. **Immediate Stop:** Stop all work on any new cards immediately.
2. **Report:** Document the exact failure mode in the chat and on the card.
3. **Red-Light / Green-Light TDD:**
   * Write an automated reproduction test that reproduces the bug and fails (RED).
   * Implement the fix in source.
   * Run the test to confirm it passes (GREEN).
   * Re-run all 15 CI stages (`python tools/ops/ci_check.py`).
4. **Deploy Fix:** Re-sync to the launcher tree, restart the server, and present the fixed scenario for owner re-test.
