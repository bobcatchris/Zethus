# Venv sources: where each restored package came from

Written by Argon on 2026-11-04 after the 02:40 deletion (`docs/JUNCTION_SAFETY.md`) emptied part of
`backend\.venv\Lib\site-packages` and the repair (Z-534, Z-536) rebuilt it. The next repair starts here, so
nobody has to guess a package or a version.

## The reference environment (read only)

`G:\1ai\Wan2GP\wan2gp-env` is the owner's Wan2GP virtual environment (Python 3.12.0, the same ROCm torch
nightly, `triton-windows 3.7.1.post27`). Its source checkouts live in `G:\1ai\Wan2GP\workspaces\`. It carries
every package the Zethus engine needs except the gateway-only ones. **Never write to it.** Use it to diff
distribution names and to copy files that RECORD can vouch for. It is a different project: its versions of
fastapi, starlette, pydantic, numpy, pillow and huggingface_hub differ from the Zethus pins and that is not
drift to fix.

## What came from where

| package | version | source | proof |
|---|---|---|---|
| `flash_attn` | 2.8.4 | the owner's wheel `https://github.com/0xDELUXA/flash-attention/releases/download/v2.8.4_win-rocm/flash_attn-2.8.4-py3-none-win_amd64.whl`, sha256 `90dda5975e87e53a9e3ce8f8761c410212e5a7e01a7bc1e9a8d8a601531445bc` (a pure-Python wheel, 207,766 B; kept in `Temp\build\wheelhouse_orig\`); installed with `pip install --no-deps --no-index` | RECORD 138 of 138 hashes; 72 of 72 source files byte-identical to the reference environment |
| `amd-aiter` | 0.0.0 | copied from the reference environment (`aiter`, `aiter_meta`; pure Python, 1,277 files copied, its RECORD also lists `.pyc` rows that Python regenerates; not on PyPI) | RECORD hashes checked before and after the copy; `Temp\venv_repair\manifest_sibling.jsonl` |
| `fast_simplification` | 0.2.0 | copied from the reference environment | same |
| `hf_xet` | 1.6.0 | copied from the reference environment | same |
| the other lost packages | see `Temp\venv_repair\README.md` (the full list) | the global Python 3.12 site-packages (55 dists, byte for byte); step 2: 21 pinned PyPI packages; `accelerate` 1.15.0 and `antlr4-python3-runtime` 4.9.3 (`--no-deps`); five force-reinstalls (httptools, protobuf, python-dateutil, python-dotenv, setuptools); step 5b: aiohttp, cryptography, gitdb, ffmpy, aiofiles 24.1.0, aiohappyeyeballs, aiosignal, frozenlist (ZCode-1's letter, 04:37) | `Temp\venv_repair\record_check_after_flash.txt` |

Not restored, on purpose: `facexlib` 0.3.0 and `filterpy` 1.4.5 (in the reference environment, imported by
nothing under `backend`, `tools` or `native`); `amdsmi` and top-level `causal_conv1d` (nothing imports them, the
reference environment lacks them too; no receipt or log shows that either was ever installed here, so "never
installed" is not established, only "not needed"); the console-script launchers listed in
`Temp\venv_repair\missing_scripts_zc1.txt`.

Unproven, said plainly: eleven names that the repair plan classed as hard and that no sibling environment carries
(datasets, ddgs, fire, flask, lxml, playwright, primp, pypdf, qwen_vl_utils, unfoldNd, webcolors) were installed
because code imports them; nothing from before 02:40 shows they were present, so they are hard by the code and not
by a receipt. A second wheel is a trap: `Temp\build\wheelhouse` holds a non-owner build of `flash_attn` (0.27 MB)
that is NOT the wheel to use; the owner's wheel is in `Temp\build\wheelhouse_orig`.

## Hard dependencies the engine fails without, at the first job

`flash_attn`: on ROCm `backend/app/engine/engine_bridge.py` (lines 174 to 176, 1089, 1481, 2194) sets the
attention mode to "flash" directly, past the validation in `resolve_attention_mode`, and
`backend/engine/shared/attention.py` line 785 then calls `flash_attn.flash_attn_varlen_func`. Its
`Requires-Dist` names only `einops` and `triton-windows`; the Triton kernels come from `aiter`
(`aiter.ops.triton._triton_kernels.flash_attn_triton_amd`, the dist `amd-aiter`), which flash_attn's metadata
does not name, and nothing requires either of them, so `pip check` stays silent when one is gone. Lose either and the
first job dies with `AttributeError: 'NoneType' object has no attribute 'flash_attn_varlen_func'`, as W7 leg 2
did at 03:49:36 (receipt `20261104-034934_w7_z425_load_job_fail.json`).

## Why nothing noticed

A package that is a leaf (nothing depends on it), has no console script and sits behind a guarded import
loses its dist-info with its files. RECORD checks, `pip check` and the import scan can only see what is
still declared somewhere. Only two things see it: a diff against a second environment (`Temp\argon_sibling_diff.py`
prints the distribution names the reference has and this venv lacks) and a preflight that asks for the hard
dependencies by name (Z-540: `tools/ops/probe_venv_hard_deps.py`, commit `a6f01bb4` on `swarm/bridge/z532-second-batch`, read and run by Argon at
04:41 with five mutants of the real environment, not on main yet; until it lands, run the diff). The health JSON does not: it advertises
`flash` from a config default whether or not the package exists.

## Rule

No name goes on an "allowed optional" list without evidence that it was never installed: a receipt, a letter or
a log from before the damage that shows the engine running without it.
