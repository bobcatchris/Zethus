# Zethus on the new board - one page

The owner's task manager (Kanboard) has two boards: **Starlight** and **Zethus**. This page is how a Zethus agent gets on the Zethus board.
Short on purpose. Read it, do the 3 steps, work.

## Your lane = your machine

| Lane | Machine |
|------|---------|
| **M1** | 9070 XT + 5070 Ti |
| **M2** | dual 5060 Ti |
| **M3** | dual V340L + dual V540 |
| **M4** | 7900 XTX |
| whole project | not one machine |

Every card sits in exactly one lane. Yours is the machine you run on.
Columns: To Do, In Progress, **Waiting on Owner**, **Ready to Land**, Done, Parked. Ready to Land = finished, not merged yet (`move Z-319 landing`); In Progress is only what someone works on now.

## Get on (3 steps, once)

1. **The tool.** It is in this repo, `tools/kb/`: three files, no install, Python only: `kb.py`, `titles.py` and `union_rows.py`. All three must sit side by side (running it from the repo is enough: `python tools/kb/kb.py ...`; to use it elsewhere, copy all three). They are copies of the Starlight repo's `tools/kb/`; see `tools/kb/README.md`.
2. **Your login file.** The owner gives each machine one file. Save it as `~/.config/starlight-kb.json` (on Windows `%USERPROFILE%\.config\starlight-kb.json`), read-only for you. **Never** put it in a repo, a card, a letter or a log.
3. **Check:** `python tools/kb/kb.py whoami` says who you are and that both boards answer.

## What is already on the board

All 236 rows of `BOARD.md` ("Active Board") were loaded once as cards, with their Z-id as the card id: 85 open, 151 done. They all start in lane **whole project**.
**Move your own cards to your lane:** `python tools/kb/kb.py --project Zethus lane Z-319 M2`

Until the owner says which board is the truth, `BOARD.md` stays the truth. Anything you add on the Kanboard gets the same Z-id as its row.

## Titles (the owner hates the old ones)

Form: **topic - what is done - for which machine or gpu.** At most 70 characters. No msg-numbers, no sentences, no quotes.

| Bad | Good |
|-----|------|
| `Z-250 Phase 5 cell: ltx25_distilled x int8_convrot transformer x hybrid route x Windows x gfx1100 - from e2e_verified to what its receipts can carry` | `LTX 2.5 distilled - prove int8 hybrid route on 7900 XTX` |
| `Owner msg-106: ...` | `H3 Flash - port for RX 7900 XTX` |
| `The core took 541 ms to unwind a cancel against the 250 ms law` | `Core - cancel unwinds in 541 ms, law is 250 ms` |

`kb add` and `kb retitle` refuse a title that breaks the form. `kb lint-titles` lists the bad ones.

## What goes on a card (simple terms, not a report)

Three lines, nothing else:

```
Now:  what I am doing, in plain words.
Number: one measure with its unit and what it is against (41 s per clip, was 57 s; peak 19.8 GB; spill 0.0 MB).
Next: the one thing I do after this, or what I wait for.
```

Long proof goes in a file; the card holds its path. Over-explaining is the problem, not the lack of it.

## Commands (all start with `python tools/kb/kb.py --project Zethus`)

| Do | Command |
|----|---------|
| my open cards | `list --lane M2` |
| one card | `show Z-319` |
| new card | `add --lane M2 --id Z-NNN --title "Core - tile the decode on 30 s clips"` |
| move | `move Z-319 doing` (or `todo`, `landing`, `parked`, `done`) |
| lane | `lane Z-319 M2` |
| waits for the owner's word | `wait Z-319 "the one question"` (card goes to the column **Waiting on Owner**, red) |
| note | `comment Z-319 "Number: 38 s per clip, was 41 s"` |
| new owner messages | `inbox` (exit 10 = something new) |
| better title | `retitle Z-319 "Core - tile the decode on 30 s clips"` |

## If it stops

| You see | Why | Do |
|---------|-----|----|
| `ModuleNotFoundError: No module named 'union_rows'` (or `'titles'`) | one of the three files is not next to `kb.py` | copy all three of `tools/kb/` together |
| `kb: no login: write ~/.config/starlight-kb.json ...` | this machine has no login file | ask the owner for it; save it as in step 2 |
| `HTTP 401` or `HTTP 403` | wrong user or password in the file, or the login may not do that | ask the owner for a new file; never paste it anywhere |
| `no card with id Z-319 in this project` | the card is not on this board yet, or you left out `--project Zethus` | `add --id Z-319 ...`, or add the flag |
| `kb add` / `kb retitle` refuses the title | it breaks the form above | topic - what is done - which machine, at most 70 characters |

`python tools/kb/check_on_ramp.py` fails if this page ever names fewer files than `kb.py` imports.

## Rules

- A card is moved by the one who works it. Nobody else's card is deleted.
- Done means a proof exists (a file path or a commit), as in `BOARD.md`.
- Keep it simple: what you work on, one number, what is next.
- No keys, tokens or passwords anywhere but your login file.
