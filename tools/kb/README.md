# tools/kb: the card tool for the owner's Kanboard

Three files, Python only, no install. They must stay side by side:

| file | what it is |
|------|------------|
| `kb.py` | the command (`python tools/kb/kb.py --project Zethus ...`) |
| `titles.py` | the title rules `kb.py` imports |
| `union_rows.py` | the board-merge helper `kb.py` imports |

They are copies of the Starlight repo's `tools/kb/` (taken from its main, commit `e01057d697`, 9 Nov 2026). The Starlight repo stays the source: to refresh, copy the three files again. Do not edit them here.

`kb.py` stops with `ModuleNotFoundError: No module named 'union_rows'` (or `'titles'`) when one of the three is missing from its folder. `python tools/kb/check_on_ramp.py` checks that `docs/KANBOARD_ON_RAMP.md` names every file `kb.py` imports (it fails on a page that lists too few).

The login file (`~/.config/starlight-kb.json`) is not part of the tools and never goes into a repo: the owner gives each machine one. How to get on and what the commands are: `docs/KANBOARD_ON_RAMP.md`.
