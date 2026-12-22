"""Zethus API Gateway — FastAPI application entry point.

Responsibilities (ZETHUS_ARCHITECTURE_SPEC section 1):

* REST routing: ``/api/v1/system/health``, ``/api/v1/models``, ``/api/v1/presets``,
  ``/api/v1/generate``, ``/api/v1/cancel``
* WebSocket hub at ``/ws/live`` (JSON telemetry + 10 fps binary latent frames)
* Concurrency gatekeeping: exactly one engine worker subprocess, one active job
  (AGENTS.md Rule 1), orphan watchdog at startup

This process never imports torch: all silicon work happens in the spawned
``app.engine.worker`` process, which is why heavy imports there are deferred and
why the gateway reads GPU state from the worker's telemetry, not from CUDA.

Run (from ``backend/``):  ``uvicorn app.main:app --host 127.0.0.1 --port 31100``
or ``run-backend.bat``. The port default lives in ``app.config`` (ZETHUS_PORT to override).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import threading
import time
import uuid
from typing import Literal

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from . import config
from . import job_records
from .engine.ipc import core_process
from .engine import continuation
from .engine.worker import ZethusHardwareLock, entry as worker_entry, kill_orphan_workers
from .ws.telemetry import TelemetryHub

# the spawn context re-imports `app...` in the child: make the backend root importable
# no matter which directory the server was started from.
_BACKEND_ROOT = str(config.BACKEND_ROOT)
if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

if sys.platform == "win32":
    try:
        mp.set_executable(sys.executable)
    except Exception:
        pass

# checkpoints that are auxiliary assets rather than generative models
_AUX_MARKERS = ("vae", "wav2vec", "upscale", "align", "clip", "tokenizer", "embeddings", "depth", "det_",
                "_sr4x", "mosr")              # 4x super-resolution checkpoints are post-processors, not render targets

# Quantization markers, most specific first. The order is the whole rule: a quanto file is named
# `..._quanto_bf16_int8` because it keeps its norms and embeddings in bf16 and quantizes the linears, so "bf16"
# appearing in the name says nothing about how the model runs. Matching bf16 before int8/fp8 labelled three
# checkpoints as BF16 that are not (Wan 2.2 and LTX 2.3 int8, Sulphur fp8) - Z-035.
_QUANT_PATTERNS = (
    ("NVFP4-HQ", ("nvfp4",)),
    # 4-bit weights with 8-bit activations: the H3 exports are named `..._w4a8_mixed` and carry none of the markers below, so they fell through
    # to the "bf16" default and the page lit BF16 on a 4-bit model (owner msg-54, 2026-11-09)
    ("W4A8", ("w4a8",)),
    ("int8_convrot", ("int8_convrot", "convrot")),
    ("fp8", ("fp8",)),
    ("int8", ("int8", "quanto")),      # quanto = int8 linears over bf16 norms/embeddings
    ("Q6_K", ("q6_k",)),
    ("Q8_0", ("q8_0",)),
    ("Q4_K_M", ("q4_k_m",)),
    ("bf16", ("bf16",)),
)


def _quant_of(name: str) -> str:
    low = name.lower()
    for quant, markers in _QUANT_PATTERNS:
        if any(m in low for m in markers):
            return quant
    return "bf16"


_ANNOUNCED_SHADOWS: set[tuple[str, str, str]] = set()   # (id, loser path, winner path) already printed (Z-396)


def _announce_shadow(model_id: str, loser: str, winner: str, verb: str) -> None:
    """One line per shadowed pair per process: the catalogue is rebuilt on every request, the news is not."""
    key = (model_id, loser, winner)
    if key in _ANNOUNCED_SHADOWS:
        return
    _ANNOUNCED_SHADOWS.add(key)
    print(f"[catalogue] {verb} duplicate model id {model_id!r}: {winner} wins, {loser} is shadowed")


def _same_file(first: Path, second: Path) -> bool:
    """Whether two catalogue paths are one file on disk (a junction or a link that reaches the same bytes twice)."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _discover_models() -> list[dict]:
    from .engine import engine_bridge           # torch-free: describe_model only reads the family table
    root = config.CKPTS_DIR
    models = []
    seen_model_ids: dict[str, str] = {}         # model_id -> relative_path listed (Z-061: a second file with the same stem must not collide silently)
    if not root.is_dir():
        return models
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        low = path.name.lower()
        if path.suffix.lower() not in (".safetensors", ".gguf") or any(m in low for m in _AUX_MARKERS):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size < 64:
            # a fetcher's failure placeholder ("Entry not found" as 15 bytes of .safetensors) is not a
            # checkpoint: listing it as a 0.0 GB model is how the QA sweep met a phantom p-h3-image_bf16
            # (Z-844, NW-2). A real weights file's own header is larger than this bound on its own.
            print(f"[catalogue] refusing unreadable weights file '{path.name}' ({size} bytes is no checkpoint)", flush=True)
            continue
        try:
            rel_parent = str(path.parent.relative_to(root)).replace("\\", "/")
            family = rel_parent.split("/")[0] if rel_parent != "." else "general"
        except ValueError:
            family = "general"
        relative_path = str(path.relative_to(root)).replace("\\", "/")
        kept = seen_model_ids.get(path.stem)
        if kept is not None:
            if _same_file(path, root / kept):
                continue                        # one file reached through a junction twice is one model, not a duplicate (Z-404)
            # one id, one row: the file closest to the family's own directory is the canonical one
            # (download subfolders like Qwen3_8_27B_Uncensored are where a file came from, not where it lives)
            if kept.count("/") <= relative_path.count("/"):
                _announce_shadow(path.stem, relative_path, kept, "refusing")
                continue
            models[:] = [m for m in models if m["model_id"] != path.stem]
            _announce_shadow(path.stem, kept, relative_path, "refusing")
        seen_model_ids[path.stem] = relative_path
        models.append({
            "model_id": path.stem,
            "file": path.name,
            "relative_path": relative_path,
            "family": family,
            "quant": _quant_of(path.name),
            "size_gb": round(path.stat().st_size / (1024 ** 3), 2),
            **engine_bridge.describe_model(path.stem, family),    # kind, engine_family, runnable, role, features, clip
        })
    return models


def _runnable_entry(model_id: str) -> dict | None:
    """Catalogue entry for a model id (None for ids the catalogue does not list, e.g. "auto").

    Raises 501 for a file the catalogue lists but the engine cannot render with: a checkpoint it has no
    pipeline for yet, or a raw file (text encoder, vocoder, segmenter, ...) that is no checkpoint at all.
    Such a request must never fall through to the worker's synthetic stand-in job, which would look like
    a render."""
    entry = next((m for m in _discover_models() if m["model_id"] == model_id), None)
    if entry is not None and not entry["runnable"]:
        if entry["kind"] is not None:
            raise HTTPException(status_code=501, detail=f"{model_id}: no runnable pipeline for this checkpoint yet")
        raise HTTPException(status_code=501, detail=f"{model_id}: a raw weights file the engine has no pipeline for, "
                                                    "not a checkpoint to render with")
    return entry


# Z-422: raw files a family accepts by name although its files table does not list them (Argon msg-242, msg-262). The Wan low expert is in the
# files table and needs no entry here; the older LTX 2.3 distil is not, and the owner's installs still carry it, so it stays selectable.
_RAW_FILES_A_FAMILY_ACCEPTS = {"ltx-2.3-22b-distilled_diffusion_model_quanto_int8": "ltx23_distilled"}


def _refuse_stray_raw(model_id: str, entry: dict) -> None:
    """Z-422: a catalogue file of role raw that its family never loads is refused 422, naming the checkpoint the family renders with.

    The id never selects a file: the worker loads the family's own ``files`` (``engine_bridge.main_checkpoint_file``). A raw file that
    resolves to a family but is in none of its files (``krea2_turbo_openpose_controlnet`` resolves to ``krea_noct`` and rendered a plain
    Krea Noct image under the ControlNet's name) was accepted, rendered with another checkpoint and the receipt named the stray. Exempt:
    a file in its family's files table (the Wan low expert, which the pipeline loads beside the high one) and the named older LTX 2.3
    distil above. Every checkpoint-role id, and a raw file no family resolves (it is not runnable: ``_runnable_entry`` ended it with 501
    before this), is untouched. The Studio cannot send a raw id (``useModelStore.ts`` keeps and selects checkpoints only); an API caller can."""
    from .engine import engine_bridge
    if entry.get("role") != engine_bridge.ROLE_RAW:
        return
    family = entry.get("engine_family") or engine_bridge.resolve_family(model_id)
    spec = engine_bridge.FAMILY_SPECS.get(family) if family else None
    if spec is None:
        return
    if _RAW_FILES_A_FAMILY_ACCEPTS.get(model_id) == family:
        return
    named = Path(str(entry.get("file") or "")).name.lower()
    if named and any(Path(str(path)).name.lower() == named for path in spec["files"].values()):
        return
    renders_with = Path(engine_bridge.main_checkpoint_file(family)).stem
    raise HTTPException(
        status_code=422,
        detail=(f"model_id '{model_id}' is a raw weights file that the {family} pipeline does not load, so a job naming it would render "
                f"with '{renders_with}' instead; use '{renders_with}'. Nothing was queued"))


def _refuse_unknown_model(model_id: str, entry: dict | None) -> None:
    """Z-415: a model id that names no checkpoint and no family is refused at the door.

    The worker decides what runs from the id: a catalogue file, or any id the family table matches
    (``engine_bridge.resolve_family``). An id that is neither made the worker take its synthetic
    stand-in branch, which completed with a ``job_completed`` event and no render - a job that
    looked like a success and tested nothing (two W2 receipts, 2026-11-03). This is the worker's
    own rule asked one step earlier: ``None`` from the catalogue is not by itself a refusal, one of a
    family's own ids is the second half of the test (a family KEY is no id: the worker's family rule does
    not match it).

    Z-419: the id never selects a file, only a family (the worker loads the family's ``files``), and
    ``resolve_family`` is a substring test, so ``<token>_typo`` used to pass and rendered with the
    family's checkpoint under a name nobody listed. An uncatalogued id now passes only when it IS one of
    the family's own ids. A catalogued id is still accepted whatever its role (the Wan low expert and the
    older LTX distil are raw files the family claims, probe_model_list.py); a raw file of another
    family's shape is Z-422's: ``_refuse_stray_raw``."""
    if entry is not None:
        _refuse_stray_raw(model_id, entry)
        return
    from .engine import engine_bridge
    low = model_id.strip().lower()
    if any(low in (tok.lower() for tok in spec["matches"]) for spec in engine_bridge.FAMILY_SPECS.values()):
        return
    shown = model_id if model_id.strip() else "(empty)"
    raise HTTPException(
        status_code=422,
        detail=f"model_id '{shown}' names no checkpoint in the catalogue and no model family; "
               "nothing was queued (GET /api/v1/models lists the ids this gateway can run)")


# --- Z-216: the live native families' per-adapter verdict, on the catalogue's LoRA rows ----
# The drawer's "The core applies this stack" was a promise the core was never asked about:
# 2 of the 39 adapters offered for ltx25_distilled are refused at its door. The gateway asks
# the core's own `inspect-adapter` (the same C++ path the door runs) once per adapter file,
# caches the verdict by (size, mtime) the way Z-202 caches reads, and inspects at most
# _CORE_VERDICT_BUDGET files per catalogue read so the event loop stays bounded; the work
# itself runs in a thread (list_models awaits it). Gates: a built core binary that passes
# core_freshness, and a core actually connected - with no core there is no verdict, and the
# drawer says so instead of promising.
_CORE_VERDICT_CACHE: dict = {}            # (content sha256, family) -> {"fit": bool, "reason": str}
_CORE_VERDICT_BUDGET = 12                 # new inspect-adapter spawns per catalogue read
_CORE_VERDICT_STATE = {"exe": None, "fresh_checked_at": 0.0, "fresh": False}
# Z-261: path -> (st_size, st_mtime_ns, content sha256). The verdict cache above is keyed by
# content, because on this store's exFAT the mtime granularity is two seconds and two
# same-size adapters written in one tick would share a size+mtime key. Hashing is exact but
# reading 76.4 GiB of adapters per catalogue read is not a price to pay twice: the path is
# part of THIS key, so two files never share an entry, and a steady-state read is one stat.
_CORE_VERDICT_HASH: dict[str, tuple[int, int, str]] = {}
_CORE_VERDICT_HASH_MAX = 512              # the store holds ~173 adapters; a clear is a floor, not a path


def _adapter_content_hash(path: Path) -> str:
    """The adapter's content sha256, memoised by (path, st_size, st_mtime_ns) and streamed (Z-261).

    The bytes are hashed with ``hashlib.file_digest`` in chunks - the 7.3 GiB adapter is never
    held whole in the gateway - and the result is kept per path until the file's size or mtime
    moves. A path is never reused for different content, so the memo cannot alias two adapters
    the way a (size, mtime) key could; a verdict's content key stays exact.

    **Z-297: the request path no longer calls this.** It stats a row and reads two dicts; hashing
    and inspecting happen in the filler below, at low priority, once per (path, size, mtime). The
    store measures 586.3 GiB at 0.67 GiB/s here, so a cold request-path pass is ~876 s - the
    catalogue hang of 2026-11-01."""
    import hashlib
    stat = path.stat()
    stamp = (stat.st_size, stat.st_mtime_ns)
    memo = _CORE_VERDICT_HASH.get(str(path))
    if memo is not None and memo[:2] == stamp:
        return memo[2]
    with open(path, "rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if len(_CORE_VERDICT_HASH) >= _CORE_VERDICT_HASH_MAX:
        _CORE_VERDICT_HASH.clear()
    _CORE_VERDICT_HASH[str(path)] = (stamp[0], stamp[1], digest)
    return digest


# --- Z-297: the memo behind the catalogue, persisted on S: and off the request path ---------
# msg-124 section 4 as corrected by Cursor's msg-130 review ("the full hash feeds no key", "the
# filler yields to nothing", "the memo is not keyed by the core", "a failed inspect has no
# memory"):
#
# The old design hashed every adapter to key its verdict, which cost a 586 GiB pass at 0.67 GiB/s
# with nothing to show for it: the verdict memo was keyed by path+stamp+family anyway, so the
# digest was decorative. It is gone. The memo is keyed by (path, size, mtime_ns, family, CORE) -
# a verdict is one core build's answer about one file, and a rebuilt core must not inherit it.
# The filler therefore never reads a multi-GB adapter to hash it; it only asks the core, which
# costs 0.07-0.23 s, so there is no 15-minute read competing with a job's block streaming.
_CORE_CACHE_DIR = "Temp/core_verdict_cache"
_VERDICT_MEMO_FILE = "verdicts.json"
_PENDING_REASON = "the core's answer for this adapter is being computed; it is not a refusal"
_FAILED_TTL_S = 900.0          # a core that could not answer is negative for 15 minutes, not forever
_memo_lock = threading.Lock()
_filler_lock = threading.Lock()
_verdict_memo: dict = {}       # "path|family|core" -> [size, mtime_ns, verdict dict]
_memo_loaded = {"verdicts": False}
_filler_queue: "queue.Queue[tuple[str, str]]" = queue.Queue()
_filler_thread = None
_FILLER_HOLD = False        # Z-297 probe switch: hold the filler while a read asserts the request path
# a diagnostic escape hatch with the ZETHUS_TEXT_CACHE precedent: off means a row never leaves
# `pending` for a new adapter (the request path still never hashes), never a Studio setting
_VERDICT_FILLER_ENABLED = os.environ.get("ZETHUS_VERDICT_FILLER", "").strip().lower() not in ("off", "0", "false")


def _core_identity(exe: Path | None) -> str:
    """Which core build answers: the binary and its mtime. A rebuild changes it by construction."""
    if exe is None:
        return "none"
    try:
        return f"{exe}|{exe.stat().st_mtime_ns}"
    except OSError:
        return str(exe)


def _memo_path() -> Path:
    return config.WORKSPACE_ROOT / _CORE_CACHE_DIR / _VERDICT_MEMO_FILE


def _memo_load() -> dict:
    try:
        with open(_memo_path(), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _memo_save() -> None:
    """Write the memo atomically: a reader sees the old file or the new one, never a torn one."""
    path = _memo_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(_verdict_memo, fh)
        os.replace(tmp, path)
    except OSError:
        pass                        # a cache that cannot be written is a cache that fills again


def _ensure_memo() -> None:
    if _memo_loaded["verdicts"]:
        return
    with _memo_lock:
        if _memo_loaded["verdicts"]:
            return
        for key, row in _memo_load().items():
            if isinstance(row, list) and len(row) == 3 and isinstance(row[2], dict):
                _verdict_memo.setdefault(key, row)
        _memo_loaded["verdicts"] = True


def _row_stamp(path: Path):
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns)


def _cached_verdict(path: Path, stamp, family: str, core: str) -> dict | None:
    """The remembered answer for this exact (path, size, mtime, family, core build), or None.

    A NEGATIVE entry expires: a `failed` row is remembered so one poison adapter cannot starve
    the queue, but it is dropped after ``_FAILED_TTL_S`` and the row is asked again (Cursor's
    msg-131 read: `expires_at` was written and read nowhere, so a failure was permanent)."""
    _ensure_memo()
    key = f"{path}|{family}|{core}"
    row = _verdict_memo.get(key)
    if row and row[0] == stamp[0] and row[1] == stamp[1]:
        verdict = dict(row[2])
        expires = verdict.get("expires_at")
        if expires is not None:
            try:
                if float(expires) <= time.time():
                    return None          # expired: ignore it. No memo write here - this is the request path
            except (TypeError, ValueError):
                return None              # an unreadable stored value is asked again; it never raises inside a catalogue read
        elif verdict.get("failed"):
            return None                  # a failed row with no expiry would be permanent (the msg-131 defect): ask again
        return verdict
    return None


def _remember_verdict(path: Path, stamp, family: str, core: str, verdict: dict) -> None:
    with _memo_lock:
        _verdict_memo[f"{path}|{family}|{core}"] = [stamp[0], stamp[1], dict(verdict)]
        _memo_save()


def _gateway_busy() -> bool:
    """True while a job runs - the filler must not compete with it (msg-124: "yields to any
    running job"). Read defensively: the filler must never be the reason a request fails."""
    try:
        state = globals().get("state")
        return bool(getattr(state, "active_job_id", None)) or bool(getattr(state, "unloading", False))
    except Exception:
        return False


def _admission_detail() -> str:
    """The 409 text for a refused admission: the running job, or the unload that holds the gate (Z-649 (b), F4)."""
    if state.active_job_id is None and state.unloading:
        return "the engine is being released (Unload GPU); retry when it finishes"
    return (f"a job is already running ({state.active_job_id}); "
            "ZethusHardwareLock allows strictly one run at a time")


def _filler_loop() -> None:
    """Ask the core about queued adapters one at a time, paced, until the queue is empty.

    Off the request path by construction, and deliberately slow: one inspect per item (0.07-0.23 s
    here), a pause between items that grows while a job is running, and no hashing at all - the
    memo does not need a digest, so the filler never reads an adapter's bytes."""
    while True:
        try:
            path_str, family = _filler_queue.get(timeout=30.0)
        except queue.Empty:
            return
        try:
            path = Path(path_str)
            stamp = _row_stamp(path)
            if stamp is None:
                continue
            exe = _core_inspect_exe()
            core = _core_identity(exe)
            if exe is None or _cached_verdict(path, stamp, family, core) is not None:
                continue
            verdict = _core_adapter_inspect(exe, path, family)
            if verdict is None:
                # a failed inspect is remembered too, so one poison adapter cannot be re-queued
                # forever and starve the rows behind it; the entry is negative, not a refusal
                _remember_verdict(path, stamp, family, core,
                                  {"failed": True, "expires_at": time.time() + _FAILED_TTL_S,
                                   "reason": "the core did not answer for this adapter"})
            else:
                _remember_verdict(path, stamp, family, core, verdict)
        except Exception:
            continue
        finally:
            _filler_queue.task_done()
        time.sleep(1.0 if _gateway_busy() else 0.05)


def _start_filler() -> None:
    """Start the one filler thread. Locked: /models reads run on to_thread workers, so two reads
    can overlap and both see no thread (Cursor's msg-130 review)."""
    if _FILLER_HOLD:
        return
    global _filler_thread
    with _filler_lock:
        if _filler_thread is None or not _filler_thread.is_alive():
            _filler_thread = threading.Thread(target=_filler_loop, daemon=True,
                                              name="core-verdict-filler")
            _filler_thread.start()


def _queue_for_filler(path: Path, family: str) -> None:
    if not _VERDICT_FILLER_ENABLED:
        return
    _start_filler()
    _filler_queue.put((str(path), family))


_UNKNOWN = object()           # "not learned yet" - a third answer beside "connected" and "no core"


def _set_if_pending(fut: "asyncio.Future", value) -> None:
    if not fut.done():
        fut.set_result(value)
_core_probe = {"caps": None, "known": False, "checked_at": 0.0, "refreshing": False}
_core_binary = {"exe": None, "checked_at": 0.0}
_fresh_state = {"stamp": None, "fresh": None, "checked_at": 0.0, "refreshing": False}


def _refresh_in_background(fn, args=()) -> None:
    threading.Thread(target=fn, args=args, daemon=True, name="core-refresh").start()


def _core_probe_now() -> object:
    """The core's capabilities as this gateway last learned them - **never a blocking probe**.

    msg-131 ruling (a) puts the probe off the request path: a stalling core used to cost the whole
    0.5 s budget on every read. The request path gets the last value at once and a background
    thread refreshes it; ``_UNKNOWN`` (never learned) is NOT "no core" and callers must answer
    ``pending`` for it rather than claiming nobody is connected (Cursor's msg-131 section 3)."""
    now = time.monotonic()
    if not _core_probe["known"] or now - _core_probe["checked_at"] > 5.0:
        if not _core_probe["refreshing"]:
            _core_probe["refreshing"] = True

            def refresh() -> None:
                try:
                    try:
                        from .engine.ipc import routing
                        caps = routing.connected_core_capabilities()
                    except Exception:
                        caps = None
                    _core_probe["caps"] = caps
                    _core_probe["known"] = True
                    _core_probe["checked_at"] = time.monotonic()
                finally:
                    _core_probe["refreshing"] = False

            try:
                _refresh_in_background(refresh)
            except Exception:
                _core_probe["refreshing"] = False     # Thread.start() failed: leave it retryable
        if not _core_probe["known"]:
            return _UNKNOWN
    return _core_probe["caps"]


def _core_exe_cached() -> Path | None:
    """The built core binary, cached for 60 s: `_core_inspect_exe()` globs and stats every match,
    which is not the "one stat and two dict reads" the request path promises (msg-131 section 5)."""
    now = time.monotonic()
    if now - _core_binary["checked_at"] < 60.0:
        return _core_binary["exe"]
    exe = _core_inspect_exe()
    _core_binary["exe"] = exe
    _core_binary["checked_at"] = now
    return exe


def _core_fresh_cached(exe: Path) -> bool | None:
    """core_freshness's verdict from the CACHE ONLY - never a subprocess on the request path.

    Tri-state, because "not learned yet" and "stale" are different answers: ``None`` means the
    check has not finished (the request serves ``pending`` and a background thread refreshes),
    ``False`` means the binary is stale (no verdict at all), ``True`` means it may answer. The
    subprocess is `core_freshness.py`, which itself runs `zethus-core.exe version` - up to 30 s,
    a worse block than the probe it was meant to bound (Cursor's msg-130 review)."""
    try:
        stamp = (str(exe), exe.stat().st_mtime_ns)
    except OSError:
        return False
    now = time.monotonic()
    if _fresh_state["stamp"] == stamp and now - _fresh_state["checked_at"] < 60.0:
        return _fresh_state["fresh"]
    if not _fresh_state["refreshing"]:
        _fresh_state["refreshing"] = True

        def refresh() -> None:
            try:
                try:
                    fresh = _core_binary_fresh(exe)
                except Exception:
                    fresh = False
                _fresh_state["stamp"] = stamp
                _fresh_state["fresh"] = bool(fresh)
                _fresh_state["checked_at"] = time.monotonic()
            finally:
                _fresh_state["refreshing"] = False

        try:
            _refresh_in_background(refresh)
        except Exception:
            _fresh_state["refreshing"] = False        # Thread.start() failed: leave it retryable
    if _fresh_state["stamp"] != stamp:
        return None                     # this binary has never been checked: pending, not "no core"
    if now - _fresh_state["checked_at"] >= 60.0:
        return _fresh_state["fresh"]    # stale knowledge: answer with its last value while refreshing
    return _fresh_state["fresh"]


def _core_inspect_exe() -> Path | None:
    """The newest built zethus-core.exe (the launcher's own default path first)."""
    override = os.environ.get("ZETHUS_CORE_EXE")
    if override and Path(override).is_file():
        return Path(override)
    root = config.WORKSPACE_ROOT
    found = [p for pattern in ("Temp/build/*/bin/zethus-core.exe",
                               "Temp/worktrees/*/Temp/build/*/bin/zethus-core.exe")
             for p in sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
             if p.is_file()]
    return found[0] if found else None


def _core_binary_fresh(exe: Path) -> bool:
    """core_freshness.py's verdict for this binary, cached 60 s per (path, mtime)."""
    import subprocess
    stamp = (str(exe), exe.stat().st_mtime_ns)
    now = time.monotonic()
    if _CORE_VERDICT_STATE["exe"] == stamp and now - _CORE_VERDICT_STATE["fresh_checked_at"] < 60.0:
        return bool(_CORE_VERDICT_STATE["fresh"])
    done = subprocess.run([sys.executable, str(config.WORKSPACE_ROOT / "tools" / "ops" / "core_freshness.py"), str(exe)],
                          capture_output=True, text=True, timeout=60)
    fresh = done.returncode == 0
    _CORE_VERDICT_STATE.update(exe=stamp, fresh=fresh, fresh_checked_at=now)
    return fresh


def _core_adapter_inspect(exe: Path, adapter_path: Path, family: str) -> dict | None:
    """The core's own verdict for one adapter against one family, as its JSON answers it:
    {"fit": bool, "reason": str}. None when the core cannot be asked (its failure is its
    own answer, but an unreadable one must not become a fit)."""
    import subprocess
    try:
        done = subprocess.run(
            [str(exe), "inspect-adapter", str(adapter_path), "--family", family, "--json"],
            capture_output=True, text=True, timeout=120,
            env=dict(os.environ, ZETHUS_CKPTS_DIR=str(config.CKPTS_DIR)))
        binding = (json.loads(done.stdout or "{}") or {}).get("binding") or {}
        status = binding.get("status")
        if status is None:
            return None
        return {"fit": status == "fits", "reason": str(binding.get("reason") or
                                                       ("" if status == "fits" else status))}
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None


def _live_native_families() -> list[str]:
    """The families whose route is a promoted native/hybrid one - the runs a fit verdict
    actually gates. A family still walking the ladder has no promise to check."""
    try:
        from .engine.ipc import routing
        return [route["family"] for route in routing.load_manifest().get("routes", [])
                if route.get("mode") in ("native", "hybrid")
                and routing._rank(route.get("qualification")) >= routing._rank("e2e_verified")]
    except Exception:
        return []


def _attach_core_verdicts(models: list[dict]) -> None:
    """Attach the core's per-adapter verdict to the LoRA rows - **from the memo only** (Z-297).

    The request path never reads an adapter's bytes and never spawns the core: it stats each row
    and reads two dicts, which is what makes a catalogue read answer in the same time cold as
    warm (the 2026-11-01 hang was a cold content-hash pass over a 586.3 GiB store). A row whose
    answer is not in the memo yet is served **`pending`** - `{"pending": true, "reason": ...}`,
    with no `fit` - and queued for the filler, which hashes and inspects at low priority and
    writes the memo back. A `pending` row is not a refusal and not an absence; the Studio renders
    it. Only families with a promoted native route are asked, and only while a connected core
    with a fresh binary could answer - with no core there is no verdict block at all, so the
    drawer's "no core" is still said by absence rather than by a pending row."""
    if not models:
        return
    families = _live_native_families()
    if not families:
        return
    # msg-131 ruling (a): the probe is served from cache, refreshed off the loop. Three answers,
    # not two - "no core" is different from "not learned yet", and only the first may omit the
    # block (Cursor's msg-131 section 3: a cold miss was being reported as "no core connected").
    caps = _core_probe_now()
    if caps is None:
        return                                    # no core connected: no verdict, no promise
    exe = _core_exe_cached() if caps is not _UNKNOWN else None
    if caps is not _UNKNOWN and exe is None:
        return                        # no built core to ask: absence, not an endless pending row
    fresh = _core_fresh_cached(exe) if exe is not None else None
    if caps is not _UNKNOWN and exe is not None and fresh is False:
        return                                    # stale binary: it will not answer
    core = _core_identity(exe)
    for entry in models:
        if entry.get("role") != "lora":
            continue
        path = config.CKPTS_DIR / entry.get("relative_path", "")
        stamp = _row_stamp(path)
        if stamp is None:
            continue
        verdicts = entry.setdefault("core_verdicts", {})
        for family in families:
            existing = verdicts.get(family)
            if isinstance(existing, dict) and not existing.get("pending"):
                continue          # a real answer is already on the row; a PENDING one is re-checked
            cached = _cached_verdict(path, stamp, family, core) if exe is not None else None
            if cached is not None:
                if cached.get("failed"):
                    continue      # inside its negative TTL: left out of the row (msg-131 2a)
                verdicts[family] = cached
                continue
            verdicts[family] = {"pending": True, "reason": _PENDING_REASON}
            if caps is not _UNKNOWN and fresh is not False and exe is not None:
                _queue_for_filler(path, family)


def _discover_presets() -> list[dict]:
    presets = []
    for path in sorted((config.APP_ROOT / "presets").glob("*.json")):
        entry = {"preset_id": path.stem, "file": path.name}
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            entry["model_type"] = data.get("model_type") or data.get("model") or data.get("architecture")
            entry["title"] = data.get("title") or path.stem
            entry["defaults"] = {k: data[k] for k in ("num_frames", "frames", "steps", "width", "height", "tea_cache", "attention_mode")
                                 if k in data}
        except (OSError, ValueError):
            entry["error"] = "unreadable"
        presets.append(entry)
    return presets


class LoraRef(BaseModel):
    id: str = Field(..., description="LoRA checkpoint id from GET /api/v1/models")
    weight: float = Field(1.0, ge=-1.0, le=2.0, description="adapter weight from -1.0 to 2.0")


# Z-246: the door's grammar for `resolution`. Every size the Studio and the catalogue publish
# is a multiple of 16 (the video presets 832x480, 480x832, 640x640, 768x576, 832x352; image
# shapes snap to 32), and 4096 is the Studio's own hard side bound (imageShape.ts, MAX_SIDE).
# A value off that grid would be snapped by the engine to a different picture without a word,
# so the door refuses it here instead; a caller that wants the family's snapped size asks for
# one on the grid. The caps are ZCode-1's pick (the row asked the owner), as Z-224's were:
# Argon may move them.
#
# The step is NOT enforced on a repaint: that request is sized to the picture it repaints
# (`mask_png` / `base_image_url`), `resolution` is ignored there, and the Studio sends the
# base picture's own size - a photo need not sit on the render grid. The grammar and the
# bounds still apply, so an unreadable string is refused everywhere.
RESOLUTION_MIN_SIDE = 64
RESOLUTION_MAX_SIDE = 4096
RESOLUTION_STEP = 16


def parse_resolution(value: str, *, step: bool = True) -> tuple[int, int]:
    """Read a request's ``resolution`` under the door's grammar (Z-246).

    ``W x H`` - two whole numbers around one ``x``; spaces around it are tolerated and case
    is ignored, so ``" 1280 x 720 "`` is the request ``1280x720``. Each side is a whole number
    in ``RESOLUTION_MIN_SIDE..RESOLUTION_MAX_SIDE`` (64 to 4096) and, unless ``step`` is off, a
    multiple of ``RESOLUTION_STEP`` (16). Anything else raises ``ValueError`` with the reason
    and the door answers 422 - an unreadable string is refused rather than replaced by the
    family's default size without a word. The engine's own per-family snap
    (``FAMILY_SPECS[*]["size_snap"]``) still applies to a value that passes, and the result's
    width/height says what ran. ``step=False`` is for a repaint, whose size the base picture
    decides (see above).
    """
    text = str(value if value is not None else "").strip().lower()
    left, sep, right = text.partition("x")
    width_text, height_text = left.strip(), right.strip()
    if not sep or not width_text.isdigit() or not height_text.isdigit():
        raise ValueError(f"resolution {value!r} must be 'WxH' with two whole numbers around "
                         f"one 'x' (e.g. 832x480)")
    width, height = int(width_text), int(height_text)
    for name, side in (("width", width), ("height", height)):
        if not RESOLUTION_MIN_SIDE <= side <= RESOLUTION_MAX_SIDE:
            raise ValueError(f"resolution {width}x{height}: {name} {side} is outside "
                             f"{RESOLUTION_MIN_SIDE}..{RESOLUTION_MAX_SIDE}")
        if step and side % RESOLUTION_STEP:
            raise ValueError(f"resolution {width}x{height}: {name} {side} is not a multiple "
                             f"of {RESOLUTION_STEP} (the engine's size grid)")
    return width, height


# -----------------------------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    model_id: str = Field(..., description="checkpoint id from GET /api/v1/models")
    prompt: str = ""
    negative_prompt: str = ""
    # Z-184/D5: None (or 0, what the Studio sends for "no choice") means the family's own
    # recipe - the legacy route reads FAMILY_SPECS (engine_bridge generate) and the native
    # core its manifest when the field is 0/absent; a real number is the user's override.
    # Z-194: bounds at the door, so both routes answer a bad number with the same 422.
    # 0 keeps the "no opinion" meaning; the ceiling is generous against the families' own
    # 8-52 range and matches the core's own cfg window (0-100, ipc_engine.cpp).
    steps: int | None = Field(None, ge=0, le=100,
                              description="None/0 = the family's own step count; 1-100 is a real override")
    # Z-246: WxH, two whole numbers, 64..4096 each on a 16 px step (parse_resolution); the
    # value is normalised, so the job carries the canonical string the engine reads.
    resolution: str = "1280x720"
    seed: int | None = 42
    cfg: float | None = Field(None, ge=0.0, le=100.0,
                              description="None/0 = the family's own guidance scale; 0.1-100 is a real override")
    # Z-627: the H3 families' sparse-attention tau (the saved profile value is 1.3). None omits
    # the field: the legacy route then runs the H3 default 1.3 and the receipt carries what ran
    # (result.attention_sparsity). The hybrid core refuses a sparsity above 1, so a value above
    # 1 is by construction a legacy-route request.
    attention_sparsity: float | None = Field(None, ge=0.0, le=2.0,
                                             description="None = the H3 profile default (1.3); a real value is the override")
    denoising_strength: float = Field(1.0, ge=0.0, le=1.0)
    teacache: bool = False
    # M458 Z-642: the Skip Steps cache the Studio offers on 10Eros (Off or First Block; Spectrum is not built on this path).
    step_cache: Literal["none", "first_block"] = "none"
    step_cache_strength: float | None = Field(None, description="first_block threshold: 0.06, 0.08, 0.10, 0.12 or 0.14; None = 0.08")
    scratch_mb: int = Field(512, ge=0, le=8192)   # step-0 scratchpad size, MB (0 = engine default)
    # Z-224: bounds at the door, same class as Z-194. frames: the longest family envelope
    # is LTX's 30 s (721 frames at 24 fps) - 2048 is the core's own max_steps ceiling and
    # leaves every family room; 0 keeps "shortest clip". scratch_mb is the step-0
    # scratchpad knob in MB (0 = engine default); denoising_strength is a 0-1 fraction
    # (NaN fails pydantic's finite check, and 1.0 stays the absent-meaning default).
    frames: int | None = Field(None, ge=0, le=2048, description="clip length in frames, rounded up to the checkpoint's frame grid "
                                                 "(GET /api/v1/models -> clip); omitted/0 = the shortest clip")
    format: str = Field("h264", description="h264 (MP4, default) or prores (ProRes 422 .mov)")
    preset: str | None = Field(None, description="Z-187: 'fast' or 'quality' - expanded server-side into "
                                                "the family's recipe (adapters, steps, cfg); None = quality")
    # Z-380: the sampler the Studio's Sampler control picks: a word from the family's own list (GET /api/v1/families ->
    # defaults.solvers). Absent = the family's own sampler (defaults.solver), what every request ran before this key.
    # A name the family does not list is a 422 (check_solver); a native or hybrid route refuses it at dispatch.
    solver: str | None = Field(None, max_length=64, description="Z-380: one of the family's defaults.solvers; None = the family's own sampler")
    image_b64: str | None = Field(None, description="optional base64 PNG/JPEG start frame (i2v families)")
    image_path: str | None = Field(None, description="optional start-frame path or /outputs/... URL")
    mask_png: str | None = Field(None, description="inpaint: PNG data URL, white = repaint, black = keep (needs "
                                                   "base_image_url; only checkpoints whose catalogue features say "
                                                   "inpaint=ready take it, any other is refused with 422/501)")
    base_image_url: str | None = Field(None, description="inpaint: the picture the mask covers (data URL or /outputs/... "
                                                         "URL). The job is sized to this picture; `resolution` is ignored")
    prompt_enhancer: Literal["", "T"] = Field("", description="Prompt+ (image models): '' = off, 'T' = rewrite the text prompt before rendering")
    # Prompt+'s reasoning allowance when prompt_enhancer is 'T' (handoff Section 5): omitted = the family's own, 0 = no thinking.
    prompt_enhancer_thinking: int | None = Field(None, ge=0, le=512)
    rgba: bool = Field(False, description="image models: keep the generated alpha channel (transparent-background PNG)")
    # --- conditioning rack (owner msg-010) ---
    image_end_b64: str | None = Field(None, description="last frame of the clip (data URL): first/last-frame video")
    image_end_path: str | None = Field(None, description="last frame as a path or /outputs/... URL")
    guide_frames: list[str] | None = Field(None, description="control/source clip, sampled by the studio into "
                                                             "pictures (data URLs), at most 64")
    guide_mode: Literal["", "V", "VG"] = Field("", description="'' = no control video, 'V' = control image/video, "
                                                               "'VG' = control with masked denoising (H3 builds its own masks)")
    outpaint_enabled: bool | None = Field(
        None,
        description="spatial outpainting enable toggle: None/True = enabled when applicable, False = disabled",
    )
    outpaint_margins: list[float] | None = Field(
        None,
        description="spatial outpainting margins/weights [top, bottom, left, right] as percentages (0..200)",
    )
    outpaint_fit_aspect: bool | None = Field(
        None,
        description="spatial outpainting mode: None/True = fit target aspect ratio outward, False = manual margin %",
    )
    # --- FastH3 reference picker (Z-668): the pictures its Ref2VA handler takes ("Use Reference Images"), and their size as a
    # percent of the output (the handler's own range, 50 to 400; 100 is its default). FastH3 only; any other family is a 422. ---
    image_refs: list[str] | None = Field(None, description="FastH3 reference pictures (data URLs), at most 9")
    image_refs_relative_size: int | None = Field(None, ge=50, le=400, description="the reference pictures' size as a percent "
                                                                                  "of the output, 50 to 400; the studio sends 100 on every FastH3 job")
    # --- Krea 2 Edit / Style Reference / Pose Control conditioning ---
    krea_ref_images: list[str] | None = Field(None, description="Krea 2 Edit/Style reference pictures (data URLs or /outputs/... paths), at most 2")
    krea_ref_mode: Literal["", "KI", "I"] = Field("", description="Krea 2 reference alignment: 'KI' = keep frame 1 layout, 'I' = fit all")
    krea_pose_image: str | None = Field(None, description="Krea 2 Pose Control image (a rendered OpenPose map, data URL or /outputs/... path; "
                                                          "a photo needs PV, which the native route does not offer)")
    krea_pose_mode: Literal["", "PV", "V"] = Field(
        "", description="Krea 2 pose mode: 'V' = a rendered OpenPose map. 'PV' (extract a DWPose skeleton from a photo) has no native "
                       "port: it is refused with 422, as is a pose picture with no mode named (read as PV)")
    # --- continuation (M458 Z-646: Continue Video and Continue Last Video; ZCode-2 reference sections 2, 3, 6) ---
    continue_video_b64: str | None = Field(None, description="a video to continue (base64 or data URL); its last frames anchor the new clip")
    continue_video_path: str | None = Field(None, description="a video to continue: a path or /outputs/... URL under the outputs folder")
    continue_last_video: bool = Field(False, description="Continue Last Video: the newest video in the outputs videos folder")
    continue_truncate: int = Field(0, ge=-100000, le=100000, description="keep the first N frames (N above 0) or drop the last |N| (N below 0); 0 keeps all")
    # --- camera director (studio Z-028) ---
    camera_motion: str = Field(
        "static",
        description="the Director's camera move for this run: static, pan_left, pan_right, tilt_up, tilt_down, "
                    "zoom_in, zoom_out, roll_cw, roll_ccw, orbit_left, orbit_right. Video families read it as "
                    "prompt tokens; a still-image family ignores it, and an id the engine does not know is dropped",
    )
    # --- multi-lora stacking drawer (studio Z-031) ---
    loras: list[LoraRef] | None = Field(
        None,
        description="optional stacked LoRA adapters, up to 3: [{'id': ..., 'weight': ...}] with weight -1.0 to 2.0",
    )
    # --- byte reduction & dynamic GPU tier (Z-278 / Z-820) ---
    byte_reduction: str | None = Field(None, description="Z-278 / Z-820: optional byte reduction for streaming weights ('w4')")
    gpu_tier: str | None = Field(None, description="Z-820: dynamic GPU tier profile override ('8GB', '12GB', '16GB', '24GB')")

    @model_validator(mode="after")
    def _resolution_grammar(self):
        """Z-246: the door refuses anything but WxH in bounds (see ``parse_resolution``)
        instead of letting the family's default size replace an unreadable string without a
        word, and normalises the value so the job carries the canonical string. A repaint is
        sized to its base picture, so the step is not imposed on its ``resolution`` - the
        Studio sends the photo's own size there and the engine ignores the field."""
        repaint = bool(self.mask_png or self.base_image_url)
        width, height = parse_resolution(self.resolution, step=not repaint)
        self.resolution = f"{width}x{height}"
        if self.outpaint_margins is not None:
            if len(self.outpaint_margins) != 4:
                raise ValueError(
                    f"outpaint_margins must have 4 entries [top, bottom, left, right], got {len(self.outpaint_margins)}"
                )
            cleaned: list[float] = []
            for value in self.outpaint_margins:
                num = float(value)
                if not math.isfinite(num) or num < 0.0 or num > 200.0:
                    raise ValueError(
                        f"outpaint_margins entries must be finite percentages in 0..200, got {value!r}"
                    )
                cleaned.append(num)
            self.outpaint_margins = cleaned
        return self


class UpscaleRequest(BaseModel):
    mode: str = Field("fast4x", description="fast4x: the fast sharp 4x of a still or a clip, the core's own. (spatial, temporal and image2x were "
                                             "Python routes and are gone: a request for one is answered 422.)")
    job_id: str | None = Field(None, description="use this job's output (video, or a still for fast4x) as the input")
    input_url: str | None = Field(None, description="input /outputs/... URL (or an absolute path): a video, or a picture for fast4x")
    image_b64: str | None = Field(None, description="the picture, base64 or a data URL")
    image_path: str | None = Field(None, description="the picture as a path or /outputs/... URL")
    fps: float | None = Field(None, description="output fps of a re-encoded video (default: 24, or the clip's own for fast4x)")
    format: str = "h264"
    scale: float | None = Field(None, description="fast4x only: result size as a multiple of the input, above 1 and at most 4 "
                                                  "(default 4). The result is held to the size limit on its longest edge.")


class CancelRequest(BaseModel):
    job_id: str


class EnhanceRequest(BaseModel):
    prompt: str = ""
    mode: Literal["text", "text_image"] = "text"
    image_b64: str | None = None
    image_path: str | None = None
    model_id: str | None = None
    seed: int | None = 42
    # Z-648: the clip length the writer is told (a video family only); omitted, no length is written
    duration_seconds: float | None = Field(None, gt=0, le=120.0)
    # The reasoning allowance the rewrite is given (handoff Section 5): omitted = the family's own, 0 = no thinking. Only a request
    # that names one carries it on; the ceiling is the core's (kMaxThinkingTokens), which it also advertises as a capability.
    thinking_tokens: int | None = Field(None, ge=0, le=512)


class SettingsRequest(BaseModel):
    """Engine settings that belong to the machine rather than to one job (owner msg-010, Z-050).

    Both are applied by the worker at the start of the next job (a resident pipeline is released by then),
    so a change never pulls the weights out from under a running render.
    """

    # Z-401: 0 is the clearing value. null (absent) means "not provided", so it cannot also mean "clear".
    memory_profile: int | None = Field(None, description="1, 2 or 4 sets your own choice for every later job; "
                                                         "0 means automatic and clears it (still images run "
                                                         "Profile 1, video Profile 4); absent leaves it as it is")
    attention: str | None = Field(None, description="auto (each family's own best), veda, flash, sage or sdpa")


def worker_exit_words(proc) -> tuple[str, int | None]:
    """Z-462: the words for a worker process that is gone, and its exit code. A negative code is a signal on POSIX
    (``-9`` is SIGKILL); Windows gives the process's own status, shown in hex beside the decimal (``0xC0000005`` is an
    access violation). A process whose code is not readable says so, it does not guess."""
    base = "engine worker process exited"
    code = getattr(proc, "exitcode", None)
    if not isinstance(code, int):
        return f"{base} (exit code not available)", None
    if code < 0:
        detail = f"killed by signal {-code}, exit code {code}"
    elif code > 0xFFFF:
        detail = f"exit code {code} (0x{code:08X})"
    else:
        detail = f"exit code {code}"
    words = f"{base} ({detail})"
    return words, code


class GatewayState:
    """Everything the endpoints need: worker plumbing, hub, single-job bookkeeping."""

    def __init__(self):
        self.ctx = mp.get_context("spawn")
        self.cmd_q = self.ctx.Queue()
        self.evt_q = self.ctx.Queue()
        self.proc = None
        self.hub = TelemetryHub()
        self.lock = ZethusHardwareLock()
        self.active_job_id: str | None = None
        # Z-649 (b) / F4: held for the whole of an Unload GPU click (its stop, respawn and ack can run to ~47 s). Admissions
        # refuse with 409 while it is set; it is a claim of the gate, not a job, so nothing that reads active_job_id sees it.
        self.unloading: bool = False
        self.pending_enhancements: dict[str, asyncio.Future] = {}
        self.pending_probes: dict[str, asyncio.Future] = {}   # Z-412: probe_id -> the worker's live reading
        self.recycling = False                      # Z-412: a pre-job recycle is stopping and replacing the worker
        self.pending_settings: dict | None = None      # asked of the worker, applied at its next job (Z-050)
        self.pump_task: asyncio.Task | None = None
        self.watch_task: asyncio.Task | None = None
        self._pump_retire = threading.Event()       # Z-425: set when the queues the pump reads are replaced
        self.queue_generation = 0                   # Z-425: how many times the command and event queues were replaced
        self.proc_started_at: float | None = None   # Z-418: time.monotonic() when the current worker process was started
        self.unready_replacements = 0               # Z-418: workers stopped for not reporting ready since one last did
        self.worker_note = ""                       # Z-418: the last such replacement, in words, for the 503 a request gets
        self.started_at = time.time()

    # ---- job bookkeeping (single active job, AGENTS.md Rule 1) --------------
    def on_event(self, evt: dict):
        kind = evt.get("event")
        job_id = evt.get("job_id")
        if kind == "settings_applied":
            self.pending_settings = None            # the worker consumed the queued change (Z-082)
        if kind == "vram_probe_reply":                  # Z-412: the live reading read_worker_vram_live asked for
            probe = self.pending_probes.get(evt.get("probe_id"))
            if probe is not None and not probe.done():
                probe.get_loop().call_soon_threadsafe(_set_if_pending, probe, evt)
        fut = self.pending_enhancements.get(job_id) if job_id else None
        if fut is not None and not fut.done():
            if kind == "job_completed":
                fut.set_result(evt.get("result") or {})
            elif kind in ("job_failed", "job_cancelled", "job_rejected"):
                fut.set_exception(RuntimeError(evt.get("error") or evt.get("reason") or kind))
        if job_id and job_id == self.active_job_id and kind in ("job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released"):
            self.active_job_id = None

    def worker_alive(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    async def _spawn_worker(self) -> None:
        """Start a worker process on fresh queues (the body ensure_worker had inline until Z-418)."""
        if self.proc is not None:
            with contextlib.suppress(Exception):
                self.proc.join(timeout=2)
        kill_orphan_workers()
        self.hub.state["worker"] = None
        self.hub.state["last_vram"] = None          # Z-412: the dead process's figure is not the new one's
        if self.proc is not None:
            await self._fresh_queues()              # Z-425: never hand a replacement the queues its predecessor died on
        self.proc = self.ctx.Process(target=worker_entry, args=(self.cmd_q, self.evt_q), daemon=True)
        self.proc.start()
        self.proc_started_at = time.monotonic()
        if self.pending_settings:                   # the dead worker's unread settings died with its queue: ask again
            self.cmd_q.put({"cmd": "settings", "sent_at": time.perf_counter(), **self.pending_settings})

    def worker_ready_overdue(self) -> bool:
        """Z-418: a worker process is alive, has not reported ready, and has had its whole start budget."""
        budget = config.WORKER_READY_BUDGET_S
        return bool(budget > 0 and self.worker_alive() and self.hub.state.get("worker") is None
                    and self.proc_started_at is not None and time.monotonic() - self.proc_started_at >= budget)

    async def replace_unready_worker(self) -> bool:
        """Z-418: stop a worker that never reported ready and start one more. True if a replacement was started.

        Once per start: a second worker that does not report inside its budget is left running and ``worker_note`` says so, because a
        loop of kills would hide a worker that cannot start. The event line names the budget, the old pid and how long it had waited."""
        if not self.worker_ready_overdue():
            return False
        if self.unready_replacements >= 1:
            self.worker_note = (f"the engine worker did not report ready within {config.WORKER_READY_BUDGET_S:g} s and neither did the one "
                                "that replaced it; it was left running, look at the gateway console")
            return False
        old = self.proc
        waited = time.monotonic() - (self.proc_started_at or time.monotonic())
        self.unready_replacements += 1
        self.worker_note = (f"the engine worker (pid {old.pid}) did not report ready within {config.WORKER_READY_BUDGET_S:g} s, "
                            "was stopped and a new one was started")
        print(f"[worker] pid {old.pid} alive but not ready after {waited:.0f} s (budget {config.WORKER_READY_BUDGET_S:g} s): "
              "stopped, starting one more", flush=True)
        with contextlib.suppress(Exception):
            old.terminate()
            await asyncio.to_thread(old.join, 3)
        if old.is_alive():
            with contextlib.suppress(Exception):
                old.kill()
                await asyncio.to_thread(old.join, 3)
        await self.hub.broadcast_json({"event": "worker_replaced", "reason": "not_ready", "old_pid": old.pid,
                                       "waited_s": round(waited, 1), "budget_s": config.WORKER_READY_BUDGET_S, "ts": time.time()})
        await self._spawn_worker()
        return True

    def unavailable_detail(self) -> str:
        """The 503 text: the old sentence, and the reason by name when a not-ready worker was replaced (Z-418)."""
        return "engine worker unavailable" + (f": {self.worker_note}" if self.worker_note else "")

    async def ensure_worker(self, timeout: float = 25.0) -> bool:
        """(Re)spawn the engine worker if it died, and ensure it is ready (Z-162).

        Z-418: a worker that is alive but has not reported ready within ``config.WORKER_READY_BUDGET_S`` of its start is stopped and
        replaced once, here or in ``watch_worker``; the request that was waiting keeps waiting for the new one inside its own timeout."""
        if self.pump_task is None or self.pump_task.done():
            self.pump_task = asyncio.create_task(self.hub.pump(self.evt_q, retire=self._pump_retire))
        if self.worker_alive() and self.hub.state.get("worker") is not None:
            self.unready_replacements, self.worker_note = 0, ""     # a worker reported ready: the next bad start gets its own retry
            return True
        if not self.worker_alive():
            await self._spawn_worker()
        elif self.worker_ready_overdue():
            await self.replace_unready_worker()

        # Await worker_ready from the hub
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if not self.proc.is_alive():
                return False
            if self.hub.state.get("worker") is not None:
                self.unready_replacements, self.worker_note = 0, ""
                return True
            if self.worker_ready_overdue():
                await self.replace_unready_worker()
            await asyncio.sleep(0.05)
        return self.proc.is_alive() and self.hub.state.get("worker") is not None

    async def _fresh_queues(self):
        """Z-425: give the next worker its own command and event queues.

        The two queues used to be built once and handed to every worker the gateway ever spawned. A multiprocessing queue's reader
        takes a cross-process lock around every get(); the worker's command listener holds it almost all the time. A worker that
        ends inside a get() (terminate(), a kill, a crash, or an exit that does not join the listener) takes the lock with it,
        a Windows semaphore has no owner and nothing releases it, and every later worker on that queue answers worker_ready over
        the event queue and never reads another command: settings, jobs, cancel and probes all vanish, and the claim stands
        because the process is alive. The same holds for the event queue's write lock. A fresh pair per spawn cannot inherit
        that. Commands the dead worker never read are dropped with its queue; a claimed job whose worker was replaced under it is
        failed here (the pre-job recycle holds its claim on purpose and is excluded)."""
        old_cmd = self.cmd_q
        self._pump_retire.set()                         # the old pump delivers what the dead worker already sent, then returns
        self._pump_retire = threading.Event()
        self.cmd_q = self.ctx.Queue()
        self.evt_q = self.ctx.Queue()
        self.queue_generation += 1
        with contextlib.suppress(Exception):
            old_cmd.close()
            old_cmd.cancel_join_thread()                # unread commands must not hold the gateway's exit
        self.pump_task = asyncio.create_task(self.hub.pump(self.evt_q, retire=self._pump_retire))
        if self.active_job_id and not self.recycling:
            job_id, self.active_job_id = self.active_job_id, None
            # Z-813: through the hub's own ingest, as watch_worker does since Z-462 and as every worker event goes: the job is RECORDED failed
            # (so GET /api/v1/jobs/{id} and a reconnecting socket's snapshot agree with the socket), written to the durable record, and a
            # Prompt+ call waiting on it is released. A bookkeeping error must not keep the socket from hearing it.
            failed = {"event": "job_failed", "job_id": job_id, "ts": time.time(),
                      "error": "engine worker was replaced before the job finished"}
            try:
                await self.hub.ingest(failed)
            except Exception:
                await self.hub.broadcast_json(failed)

    async def read_worker_vram_live(self, timeout_s: float | None = None) -> float | None:
        """Z-412 (a): what the worker process holds in dedicated VRAM RIGHT NOW (MB), or None.

        The hub's ``last_vram`` is the last figure a ``vram`` or ``step_progress`` event carried: after a Prompt+
        job (which emits neither) it is the figure of the job before it, which is how the first gate never saw
        the 8,195 MB the worker held. This asks the worker over the command queue instead; the worker answers
        from its command thread, so it answers while idle, and nothing here imports the GPU runtime.
        None means no answer in time, a counter that never sampled, or no worker: the caller treats all three
        as 'recycle', because a reading it could not take is not a clean one."""
        if not self.worker_alive():
            return None
        probe_id = "probe_" + uuid.uuid4().hex[:10]
        fut = asyncio.get_running_loop().create_future()
        self.pending_probes[probe_id] = fut
        try:
            self.cmd_q.put({"cmd": "probe_vram", "probe_id": probe_id})
            reply = await asyncio.wait_for(
                fut, timeout=config.PREJOB_PROBE_TIMEOUT_S if timeout_s is None else timeout_s)
        except asyncio.TimeoutError:
            return None
        finally:
            self.pending_probes.pop(probe_id, None)
        if reply.get("error") or reply.get("vram_dedicated_os_sampled") is False:
            return None
        mb = reply.get("vram_dedicated_os_mb")
        return float(mb) if mb is not None else None

    async def recycle_worker(self, reason: str = "") -> bool:
        """Z-412: gracefully recycle the worker process to release HIP committed VRAM segments.

        True when a ready worker is back. The join runs off the event loop (a 2 s blocking wait there stalled
        every other request), and the hub forgets the old process's VRAM figure."""
        self.recycling = True
        try:
            return await self._recycle_worker()
        finally:
            self.recycling = False

    async def _recycle_worker(self) -> bool:
        if self.worker_alive():
            try:
                self.cmd_q.put({"cmd": "shutdown"})
                # Wait briefly for worker process to terminate cleanly
                t0 = time.monotonic()
                while self.proc.is_alive() and time.monotonic() - t0 < 3.0:
                    await asyncio.sleep(0.05)
                if self.proc.is_alive():
                    self.proc.terminate()
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(self.proc.join, 2)
            except Exception:
                pass
        self.hub.state["worker"] = None
        self.hub.state["last_vram"] = None
        return await self.ensure_worker()


    async def watch_worker(self):
        """Clear the active job when the worker dies unexpectedly (crash => job failed). Not while ``recycle_worker``
        is replacing it: the pre-job gate stops the worker on purpose with the job's claim held, and a poll that
        landed between the exit and the replacement failed the job the gate was about to queue (Z-412)."""
        while True:
            await asyncio.sleep(1.0)
            if self.proc is not None and not self.proc.is_alive() and self.active_job_id and not self.recycling:
                job_id, self.active_job_id = self.active_job_id, None
                words, code = worker_exit_words(self.proc)
                # Z-462: through the hub's own ingest, as every worker event goes: the job is RECORDED failed (so
                # `GET /api/v1/jobs/{id}` agrees with the socket), written to the durable record (a restart no longer
                # turns it into a 404), the pending enhancement waiter is released, and the socket carries it.
                failed = {"event": "job_failed", "job_id": job_id, "error": words, "exit_code": code,
                          "worker_pid": getattr(self.proc, "pid", None), "ts": time.time()}
                try:
                    await self.hub.ingest(failed)
                except Exception:                    # the watch must outlive a bookkeeping error, and the socket must still hear it
                    await self.hub.broadcast_json(failed)
            if self.worker_ready_overdue() and not self.recycling:       # Z-418: no request needed to notice a worker that never starts
                await self.replace_unready_worker()


state = GatewayState()
state.hub.event_tap = state.on_event


# -----------------------------------------------------------------------------------------------
@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    killed = kill_orphan_workers()                       # PRD 5.3: orphan watchdog at startup
    # Z-297 2(c): warm the cached probe and the freshness check off the loop, so the first
    # catalogue or health read answers from a reading instead of "not learned yet".
    _core_probe_now()
    _warm = _core_exe_cached()
    if _warm is not None:
        _core_fresh_cached(_warm)
    state.pump_task = asyncio.create_task(state.hub.pump(state.evt_q, retire=state._pump_retire))
    await state.ensure_worker()
    state.watch_task = asyncio.create_task(state.watch_worker())
    if killed:
        await state.hub.broadcast_json({"event": "orphans_killed", "pids": killed})
    yield
    for task in (state.pump_task, state.watch_task):
        if task is not None:
            task.cancel()
    if state.worker_alive():
        state.cmd_q.put({"cmd": "shutdown"})
        state.proc.join(timeout=10)
        if state.proc.is_alive():
            state.proc.terminate()
    state.lock.release()


app = FastAPI(title="Zethus Core Engine", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Generation artifacts are served straight from disk at /outputs (S:\Zethus\outputs):
# /outputs/videos/<timestamp>_<job>.mp4 is the video_url returned by job_completed.
app.mount("/outputs", StaticFiles(directory=str(config.OUTPUTS_ROOT)), name="outputs")


def _native_routes_summary() -> dict:
    """What production dispatch is configured to do (Z-102): the manifest's routes, its
    qualification floor, and whether a core answers right now (TTL-cached).

    ``manifest`` names the file in force, not the canonical one (Z-253 precondition): a
    session that points the gateway at its own manifest through ``ZETHUS_NATIVE_ROUTES``
    makes health say which file is deciding, the same file the route decision publishes."""
    from .engine.ipc import routing
    manifest = routing.load_manifest()
    # Z-297 third commit (msg-132 ruling 2(c)): health is on the request path too, so it reads the
    # same cached probe instead of blocking the event loop for up to 0.5 s behind a stalling core.
    # 'not learned yet' publishes as null, the third answer, so a reader can tell 'no core' from
    # 'nobody has looked' (Cursor 20:11).
    capabilities = _core_probe_now()
    unknown = capabilities is _UNKNOWN
    caps = None if unknown else capabilities
    families = sorted({r.get("family") for r in manifest.get("routes", []) if r.get("family")})
    return {"manifest": os.path.basename(str(routing.manifest_target())),
            "minimum_qualification": manifest.get("minimum_qualification"),
            "routes": len(manifest.get("routes", [])),
            "families": families,
            "core_connected": None if unknown else caps is not None,
            "core_families": sorted(k for k in (caps or {}) if k.startswith("model.")),
            "core_probe": "cached (Z-297); null means not learned yet, not no-core"}


def _native_core_live(snapshot) -> dict | None:
    """The worker's start snapshot with the GATEWAY's live probe laid over it (msg-123 section 5).

    ``native_execution_report()`` runs in the worker once, at ``worker_ready``
    (``worker.py:1183``, kept by ``telemetry.py:126``), so its ``connected`` is a snapshot taken
    when the worker started - it cannot know a core that answered later, or one that died since.
    Health is the place readers look, so the live answer is laid over it from the gateway's own
    TTL-cached probe, the same value ``native_routes.core_connected`` publishes. Both fields stay
    on the record: ``connected``/``families`` are the live reading, ``snapshot_connected`` is what
    the worker saw at its start, and ``source`` says which is which."""
    capabilities = _core_probe_now()          # cached (Z-297 2(c)): health never blocks on it
    unknown = capabilities is _UNKNOWN
    if unknown:
        capabilities = None
    live = dict(snapshot) if isinstance(snapshot, dict) else {}
    live["snapshot_connected"] = live.get("connected")
    live["connected"] = None if unknown else capabilities is not None
    live["families"] = sorted(k for k in (capabilities or {}) if k.startswith("model."))
    live["source"] = ("gateway probe, TTL-cached (native_routes.core_connected); "
                      "snapshot_connected is the worker's reading at worker_ready")
    return live



# Z-374: what a family can do at a requested size, for the Studio's form - torch free by construction.
#
# `max_frames` has THREE possible provenances and the caller must be able to tell them apart:
#   "core"      a connected core answered for this family and size (the engine's own ceiling);
#   "measured"  the largest frame count this repo has a RECEIPT for at this geometry - a measured
#               number with a date, not a derivation;
#   "none"      neither, so max_frames is NULL and the UI must say no ceiling is known - a floor
#               printed beside a size reads as a ceiling, which is the one thing this endpoint prevents.
#
# The gateway cannot DERIVE the ceiling: the core's element count comes from its decoder block walk
# (2,457,075,712 elements at 721 frames of 832x512 where the latent extent alone gives 37,856), and
# reproducing that arithmetic in Python is the duplication that produced four defects in one week.
# So the number is asked for or cited, never computed here.
# Every entry names a receipt that EXISTS in this tree, checked by listing outputs/receipts before
# writing them (three of the four names I first wrote were from memory and two pointed at _fail files).
_MEASURED_CLIP_CEILINGS = {
    # geometry -> (max frames a receipt exists for, the receipt that proves it)
    ("ltx25", 832, 512): (721, "20261102-235235_smokeB_clip_pass.json"),
    ("ltx25", 512, 832): (721, "20261102-214751_clip_512x832_pass.json"),
    ("ltx25", 640, 640): (721, "20261102-215803_clip_640x640_pass.json"),
    ("ltx25", 768, 576): (721, "20261102-220946_clip_768x576_pass.json"),
}
# A measured ceiling is only usable where its receipt is (``OUTPUTS_ROOT / "receipts"``: the first version
# looked in ``OUTPUTS_ROOT.parent / "receipts"``, a directory that exists nowhere, so every ceiling was dropped
# in every tree and the answer was always "none"): this tree's outputs/receipts is operation
# records, not code, so a worktree or a fresh clone has none of them. An entry whose receipt is absent
# is DROPPED (the answer falls back to "declared"), never cited and never a reason to refuse a start -
# refusing to boot because operation records are elsewhere would make the gateway depend on them.
_MEASURED_AVAILABLE = {geom: value for geom, value in _MEASURED_CLIP_CEILINGS.items()
                       if (config.OUTPUTS_ROOT / "receipts" / value[1]).is_file()}
_MEASURED_MISSING = sorted(geom for geom in _MEASURED_CLIP_CEILINGS if geom not in _MEASURED_AVAILABLE)


# Z-374 (tiling off): with ``ZETHUS_DECODE_TILED=0`` the core decodes a clip whole and refuses (Z-318) one whose largest decoder tensor passes
# 2147483647 elements, so the longest clip with a receipt is a SHORTER number than the tiled table's. Same rule as above: cited, never computed
# here (the core's element count comes from its decoder block walk). An entry is the longest clip with a receipt that was decoded WHOLE (the
# receipt is from before Z-319 made tiling the default, and a 601-frame decode at 832x512 is 2,048,131,072 elements by the Z-318 table, under the
# limit, so the decoder held it in one pass whichever way the switch stood), then the clip the core refused at that size and the
# element count its refusal named. A size with no entry answers "none" in this state.
_DECODER_ELEMENT_LIMIT = 2147483647
_MEASURED_WHOLE_DECODE_CEILINGS = {
    # geometry -> (longest clip with a whole-decode receipt, that receipt, the clip the core refused, the elements its refusal named)
    ("ltx25", 832, 512): (601, "20261102-104155_z320_w7_1016_off_601_pass.json", 721, 2457075712),
}
_WHOLE_DECODE_AVAILABLE = {geom: entry for geom, entry in _MEASURED_WHOLE_DECODE_CEILINGS.items()
                           if (config.OUTPUTS_ROOT / "receipts" / entry[1]).is_file()}


def _refuse_over_ceiling(model_id: str, entry: dict | None, resolution: str, frames: int | None) -> None:
    """Refuse a clip longer than the longest one this repo has a receipt for at the geometry: 422 naming the receipt.

    The same table ``/api/v1/limits`` reads (``_MEASURED_AVAILABLE``), so the readout and the refusal cannot disagree. It is the
    longest clip WITH A RECEIPT, not a proven core limit: only the four geometries in the table are refused, every other size is
    left to the core, and an entry whose receipt is absent was dropped from the table (a worktree or a fresh clone has none), so
    the door never refuses on a ceiling it cannot cite. It comes before a worker, a job or a queue slot exists (the same place as
    Z-415's refusal). The Studio's own maximum is this ceiling (721 frames, 30 s at 24 fps), so nothing the Studio offers is refused.

    It reads the TILED table whatever ``ZETHUS_DECODE_TILED`` says (Z-374): with tiling off the readout names a shorter number, but a clip
    between that number and this one is the core's to refuse with its own sentence (Z-318), because the gateway has no receipt that it
    cannot be made and a refusal here would turn away a clip nobody measured as impossible."""
    if not frames or not _MEASURED_AVAILABLE:
        return
    from .engine import engine_bridge
    family = engine_bridge.resolve_family(model_id) or (entry or {}).get("engine_family")
    if family is None:
        return
    try:
        width, height = parse_resolution(resolution, step=False)
    except (ValueError, HTTPException):
        return
    for (prefix, w, h), (ceiling, receipt) in _MEASURED_AVAILABLE.items():
        if family.startswith(prefix) and w == width and h == height and int(frames) > ceiling:
            raise HTTPException(
                status_code=422,
                detail=(f"frames: {int(frames)} is above the longest clip with a receipt at {width}x{height} "
                        f"({ceiling} frames, {receipt}); no longer clip has a receipt at this size"))


def _native_limit(family: str | None, width: int, height: int, adapters: int, last_frame: int) -> dict | None:
    """What the native core takes of this family at this size on THIS card (M1-038): the longest clip of the family's grid the route's own rule
    grants (the token ceiling and the memory rule against the cap this machine's worker reported, a job's LoRA included), with what stopped the
    next one. ``routing.native_clip_limit`` asks the same function ``route_for`` decides a job with, so this readout and the refusal cannot disagree.
    None when there is no worker reporting a card, no clip grid (a still), or no native entry for this machine's cell: the worker's own
    limits are the page's rating then. Torch free."""
    from .engine import engine_bridge
    from .engine.ipc import routing
    clip = engine_bridge.clip_spec(family) if family else None
    hub = getattr(state, "hub", None)
    hardware = (hub.state.get("worker") if hub is not None else None) or None
    if clip is None or not hardware:
        return None
    hardware = engine_bridge.with_live_card(hardware, worker_pid=state.proc.pid if state.proc is not None else None)   # owner msg-55: what the card has free now; the rule's cap where it cannot be read
    try:
        found = routing.native_clip_limit(family, hardware, int(width), int(height), clip, adapters=bool(int(adapters)), last_frame=bool(int(last_frame)))
    except (KeyError, TypeError, ValueError):
        return None
    if found is not None and found.get("limited_by") == "none":
        # the route sets no limit here: the search's own upper bound is not a measurement, and a number beside a size reads as a ceiling (msg-193)
        found = {**found, "max_frames": None, "max_seconds": None, "next_refusal": "the route sets no limit on this card, so no number is given"}
    return found


@app.get("/api/v1/limits")
def api_limits(model_id: str, width: int, height: int, adapters: int = 0, last_frame: int = 0):
    """The largest frame count a family accepts at a size, with the reason and its provenance, and under ``native`` what the engine takes of it on this
    card (``adapters`` is the number of LoRAs the job names, ``last_frame`` 1 for a job with a last picture)."""
    answer = _limits_answer(model_id, width, height)
    answer["native"] = _native_limit(answer.get("family"), width, height, adapters, last_frame)
    return answer


def _limits_answer(model_id: str, width: int, height: int) -> dict:
    """The provenance half of :func:`api_limits`: measured receipts, or no number."""
    from .engine import engine_bridge      # the module-scope name is a function-local import there

    # the family table's keys ARE the model ids for the embedded families, so the answer does not
    # depend on this tree's ckpts being present (a worktree has none); resolve_family is the fallback
    # for an id that maps through a checkpoint file
    family = model_id if model_id in engine_bridge.FAMILY_SPECS else engine_bridge.resolve_family(model_id)
    if family is None:
        raise HTTPException(status_code=404, detail=f"no model '{model_id}' is listed")
    clip = engine_bridge.clip_spec(family)
    if clip is None:
        return {"family": family, "width": width, "height": height, "max_frames": None,
                "reason": "this family renders a single image, not a clip", "source": "none",
                "tiling": {"enabled": False, "max_frames_tiled": None},
                "snapped": {"width": width, "height": height}}
    snapped = {"width": int(width), "height": int(height)}
    tiled = config.decode_tiled_enabled()
    tiled_frames = None                       # the longest clip with a receipt when decode tiling is on, whichever state the core is in
    for (prefix, w, h), (frames, receipt) in _MEASURED_AVAILABLE.items():
        if family.startswith(prefix) and w == width and h == height:
            tiled_frames = int(frames)
            if tiled:
                return {"family": family, "width": width, "height": height, "max_frames": int(frames),
                        "reason": (f"the largest clip with a receipt at {width}x{height} is {frames} "
                                   f"frames ({receipt}); no longer clip has a receipt at this size"),
                        "source": "measured",
                        "tiling": {"enabled": True, "max_frames_tiled": int(frames)},
                        "snapped": snapped}
    if not tiled:
        # ZETHUS_DECODE_TILED=0 (Z-374): the core decodes whole and refuses (Z-318) what its decoder cannot hold in one pass.
        for (prefix, w, h), (frames, receipt, refused, elements) in _WHOLE_DECODE_AVAILABLE.items():
            if family.startswith(prefix) and w == width and h == height:
                return {"family": family, "width": width, "height": height, "max_frames": int(frames),
                        "reason": (f"decode tiling is off (ZETHUS_DECODE_TILED=0); the largest clip with a receipt and a whole decode at "
                                   f"{width}x{height} is {frames} frames ({receipt}); the core refused the {refused}-frame clip at this size "
                                   f"({elements} elements against {_DECODER_ELEMENT_LIMIT}, Z-318), and no clip between has a receipt"),
                        "source": "measured",
                        "tiling": {"enabled": False, "max_frames_tiled": tiled_frames},
                        "snapped": snapped}
        return {"family": family, "width": width, "height": height, "max_frames": None,
                "reason": (f"decode tiling is off (ZETHUS_DECODE_TILED=0) and no receipt exists for a whole decode at {width}x{height}, so no "
                           f"ceiling is known; the core refuses a decode whose largest tensor passes {_DECODER_ELEMENT_LIMIT} elements (Z-318)"),
                "source": "none",
                "tiling": {"enabled": False, "max_frames_tiled": tiled_frames},
                "snapped": snapped}
    # msg-193: no number is supplied when nothing measured one. A floor printed beside a size reads
    # as a ceiling, which is the one thing this endpoint exists to prevent.
    return {"family": family, "width": width, "height": height, "max_frames": None,
            "reason": (f"no core is connected and no receipt exists at {width}x{height}, so no "
                       f"ceiling is known"),
            "source": "none",
            "tiling": {"enabled": True, "max_frames_tiled": None},
            "snapped": snapped}

# Z-662: a VRAM figure older than this is not "live" (the idle sampler runs every 30 s and a job's events carry the figure).
VRAM_OS_LIVE_WINDOW_S = 30.0


def _current_vram(state) -> dict:
    """The stored VRAM figures as they stand NOW, not as they stood when their event was ingested (Z-662).

    The hub stores each figure once, labelled ``live`` with age 0.0 when the event arrived, and nothing re-ages it. After a
    crash the worker that measured the figure is gone, so the figure belongs to a process that no longer runs: it reads
    null with source ``released``, and the age says how long ago it was measured. A release clears the figure instead
    (``manual_unload``), so no stale number outlives its process. With a live worker the label is
    judged against the clock: ``live`` only within ``VRAM_OS_LIVE_WINDOW_S`` of the stored timestamp, otherwise
    ``last_sample``. Nothing is re-measured here; the readings are the hub's own."""
    stored = state.hub.state.get("last_vram") or {}
    if not stored:
        return {}
    ts = stored.get("ts")
    age = max(0.0, time.time() - float(ts)) if ts is not None else None
    age_s = round(age, 1) if age is not None else None
    if not state.worker_alive():
        return {"vram_dedicated_mb": None, "vram_dedicated_effective_mb": None, "vram_dedicated_os_mb": None,
                "vram_shared_mb": None, "vram_dedicated_os_source": "released", "vram_dedicated_os_age_s": age_s}
    source = stored.get("vram_dedicated_os_source")
    if source == "live" and (age is None or age > VRAM_OS_LIVE_WINDOW_S):
        source = "last_sample"
    return {**stored, "vram_dedicated_os_source": source, "vram_dedicated_os_age_s": age_s}

def _evicted_vram_rule(worker_info: dict) -> bool:
    """True when the worker runs on a Linux AMD card (a ROCm build of torch, on Linux): the spill rule there is the evicted VRAM, judged with no allowance and
    no floor (docs/AMD_LINUX_CELL.md section 4), not the shared-memory accounting of the other hosts. Read from what the worker reported; the gateway never
    imports torch."""
    return sys.platform.startswith("linux") and bool(worker_info.get("hip"))


@app.get("/api/v1/system/health")
async def system_health(card: bool = False):
    """Machine and engine state for the Studio and for agents reading receipts.

    **Dedicated VRAM - read `vram_dedicated_used_mb`.** It is the *effective* figure: the
    larger of the runtime's own view (`vram_dedicated_runtime_mb`) and the OS commit
    (`vram_dedicated_os_mb`), which is what the worker's guard and the hardware lease
    judge. Read `vram_dedicated_os_source` to know how fresh the OS figure is:

    * `live` - measured while this reading was taken (a job is running, or the idle
      sampler ran within the last 30 s);
    * `last_sample` - carried forward from the last measurement; `vram_dedicated_os_age_s`
      says how old it is. Honest, but not instantaneous: for a decision that must be
      true *now* (e.g. the lease's quiet-card precondition) prefer
      `python tools/ops/gpu_lease.py status`, which reads the counters on demand;
    * `unavailable` - no measurement exists yet (a cold worker). Only then does
      `vram_dedicated_used_mb` equal the runtime view, and `os` is null.
    * `released` - the process that measured the last figure is gone (it crashed): every VRAM number reads null and
      `vram_dedicated_os_age_s` says how long ago it was measured. A release clears the figure instead, so the
      source reads null, which consumers treat as `unavailable`.

    **Backward compatibility.** A gateway built before Z-089/Z-082 omits
    `vram_dedicated_os_source` and `vram_dedicated_os_mb`, in which case
    `vram_dedicated_used_mb` is the runtime figure alone, a lower bound that
    under-reports by ~1.5-2.5 GB on a resident pipeline. Consumers should
    treat a missing `vram_dedicated_os_source` as `unavailable`, never as `live`.

    **Spill.** `vram_shared_mb` remains the guard's reading and its acceptance value is
    exactly `0.0`; the raw and pinned components ride on the `vram` event, not here.

    **The card, on request.** `?card=1` adds a `card` block: what the card has free at this minute and what holds the rest (owner
    msg-61: the top bar reads "5070 Ti - 14.1 GB free"). It is read from the driver, so only the page's own poll asks for it (while its
    tab is in view); a tool that reads the health never starts nvidia-smi. `null` where the card cannot be read.
    """
    worker_info = state.hub.state.get("worker") or {}
    vram = _current_vram(state)             # Z-662: judged against the clock now, not at ingest
    applied = worker_info.get("settings") or {}
    execution = worker_info.get("execution") or {}   # native bridge (Z-060): what runs and where
    health = {
        "status": "ok" if state.worker_alive() else "degraded",
        "backend_uptime_s": round(time.time() - state.started_at, 1),
        "gpu": worker_info.get("gpu", "unknown"),
        "rocm_hip": worker_info.get("hip"),
        "torch": worker_info.get("torch"),
        # Z-065/Z-055: the studio reads a declared engine instead of inferring one
        # (python_worker | native_core), with the native core's connection details
        "engine_kind": execution.get("engine") or "python_worker",
        "native_core": _native_core_live(execution.get("native_core")),
        # Z-102: the production dispatch wiring, as the gateway itself sees it
        "native_routes": _native_routes_summary(),
        "capability_cell": execution.get("capability_cell"),
        "native_qualified_families": execution.get("native_qualified_families") or [],
        # Dedicated VRAM, honestly (QA's 17:5x finding): the runtime's own view ignores
        # other WDDM holds, so the OS commit rides beside it and the effective figure
        # (the larger, what the guard and the lease judge) is what the studio pill reads.
        "vram_dedicated_used_mb": (vram.get("vram_dedicated_effective_mb")
                                   if vram.get("vram_dedicated_effective_mb") is not None
                                   else vram.get("vram_dedicated_mb")),
        "vram_dedicated_runtime_mb": vram.get("vram_dedicated_mb"),
        "vram_dedicated_os_mb": vram.get("vram_dedicated_os_mb"),
        # live | last_sample | unavailable: a carried-forward OS figure is named and aged,
        # so an idle reading is never mistaken for a fresh one (QA 6c67ec1)
        "vram_dedicated_os_source": vram.get("vram_dedicated_os_source"),
        "vram_dedicated_os_age_s": vram.get("vram_dedicated_os_age_s"),
        "vram_shared_mb": vram.get("vram_shared_mb"),
        "hardware_lock": state.lock.status(),
        "worker_pid": state.proc.pid if state.proc is not None else None,
        "active_job_id": state.active_job_id,
        # What the worker found on this machine (Z-052): the studio reads the card, the driver backend and
        # what attention backends it can run, instead of assuming the RDNA3 card the project was built on.
        "hardware": {"vendor": worker_info.get("vendor") or "AMD",
                     "backend": worker_info.get("backend") or "rocm",
                     "device": worker_info.get("gpu") or "AMD Radeon RX 7900 XTX",
                     "total_vram_mb": worker_info.get("total_vram_mb") or 24576,
                     "vram_cap_mb": worker_info.get("vram_cap_mb") or config.VRAM_DEDICATED_CAP_MB,
                     # owner msg-55: where the guard cancels (device-wide used memory). On a Linux host it is the card's own capacity less the headroom
                     # kept for the desktop, and the studio's pill is measured against it; `vram_cap_mb` stays the rule's cap, the figure the judged
                     # receipts and the route estimate's fallback read
                     "vram_guard_limit_mb": worker_info.get("vram_guard_limit_mb") or worker_info.get("vram_cap_mb") or config.VRAM_DEDICATED_CAP_MB,
                     # True when that limit is the card's free-memory one (a Linux host): the studio's pill reads it on any vendor, where it keeps its
                     # own figure for an AMD card on Windows
                     "vram_guard_live": bool(config.live_vram_enabled() and worker_info.get("vram_guard_limit_mb")),
                     "attention_modes": worker_info.get("attention_modes") or ["auto", "veda", "flash", "sage", "sdpa"]},
        "limits": {"vram_dedicated_cap_mb": worker_info.get("vram_cap_mb") or config.VRAM_DEDICATED_CAP_MB,
                   "vram_guard_limit_mb": worker_info.get("vram_guard_limit_mb") or worker_info.get("vram_cap_mb") or config.VRAM_DEDICATED_CAP_MB,
                   "vram_headroom_mb": config.VRAM_HEADROOM_MB if config.live_vram_enabled() else None,
                   "vram_guard_free_mb": config.VRAM_GUARD_FREE_MB if config.live_vram_enabled() and worker_info.get("vram_guard_limit_mb") else None,
                   "vram_guard_basis": (f"free memory: a job is cancelled when the card has less than {config.VRAM_GUARD_FREE_MB} MB free"
                                        if config.live_vram_enabled() and worker_info.get("vram_guard_limit_mb") else "the cap"),
                   "vram_cap_source": "card" if worker_info.get("vram_cap_mb") else (
                       "pinned" if config.VRAM_CAP_OVERRIDDEN else "default"),
                   "vram_shared_limit_mb": config.VRAM_SHARED_LIMIT_MB,
                   # a Linux AMD host judges the evicted VRAM against 0.0 with no floor and no allowance (docs/AMD_LINUX_CELL.md section 4),
                   # and says so here instead of reporting the figures of an accounting that does not apply to it
                   "vram_shared_floor_mb": 0.0 if _evicted_vram_rule(worker_info) else config.VRAM_SHARED_FLOOR_MB,
                   "vram_shared_accounting": ("evicted" if _evicted_vram_rule(worker_info)
                                              else "fixed" if config.VRAM_SHARED_ALLOWANCE_OVERRIDDEN else "pinned"),
                   "vram_shared_allowance_mb": (0.0 if _evicted_vram_rule(worker_info)
                                                else config.VRAM_SHARED_RUNTIME_ALLOWANCE_MB),   # the fixed fallback / override figure
                   "memory_profile": applied.get("memory_profile", config.MEMORY_PROFILE),
                   "memory_profiles": list(config.MEMORY_PROFILES),
                   "attention": applied.get("attention", config.attention_mode()),
                   "attention_modes": list(config.ATTENTION_MODES),
                   "cancel_latency_budget_ms": config.CANCEL_LATENCY_BUDGET_MS},
    }
    if card:
        health["card"] = await _card_now()
    return health


async def _card_now() -> dict | None:
    """What the card has free right now, for the Studio's top bar (owner msg-61): the engine's own reading (``card_memory``: nvidia-smi on an
    NVIDIA card, amdgpu's sysfs on an AMD one), the same one a job's start and a limits answer use, so the pill and the run cannot disagree.
    The tool runs in a thread (it can take seconds) and through card_memory's two-second cache. ``total_mb``, ``used_mb``, ``free_mb``,
    ``engine_mb`` (what this engine's own core holds), ``others_mb`` (the desktop and anything else) and ``budget_mb`` (what a run can have);
    None where the card cannot be read (Windows, a hand-pinned cap, ZETHUS_LIVE_VRAM=0, no tool, two cards of one name)."""
    from .engine import engine_bridge
    worker_block = state.hub.state.get("worker")
    if not worker_block:
        return None
    try:
        hardware = await asyncio.to_thread(engine_bridge.with_live_card, worker_block, worker_pid=getattr(state.proc, "pid", None))
    except Exception:                      # noqa: BLE001 - a reading that fails is no reading, never a failed health answer
        return None
    live = (hardware or {}).get("vram_live")
    return dict(live) if isinstance(live, dict) else None


# The worker's manual_unload ack, as the 02:26 letter names it. The click's whole window is built on it (F4): ack 5 s + core exit
# 10 s + handshake 30 s + settle 2 s, about 47 s, which the frontend's fetch must outlast.
UNLOAD_ACK_TIMEOUT_S = 5.0


@app.post("/api/v1/system/unload")
async def manual_unload():
    """Release the whole engine on demand (Z-164, Z-649): the worker's pipeline and hybrid slot, then the native core, stopped
    and respawned idle under the stack's lease. A running job, or another unload, is refused first (409), before anything is
    released. While the click runs, admissions are refused (state.unloading, F4).

    ``unloaded`` is True only for status "unloaded" (the worker acknowledged and the core is not running or was respawned).
    An unacknowledged worker unload is "unload_pending" and a core left running is "partial"; both carry ``unloaded: null``."""
    alive = state.worker_alive()
    # The claim, not the worker, says a job needs the core: generate claims active_job_id BEFORE its pre-job recycle, and that recycle
    # (native and hybrid routes only) leaves no live worker for up to ~30 s. A guard that also asked "is the worker alive" would let
    # this click stop the core under the job that is about to run on it.
    if state.active_job_id is not None:
        raise HTTPException(status_code=409, detail=f"Cannot unload GPU while job {state.active_job_id} is running")
    if state.unloading:
        raise HTTPException(status_code=409, detail="an unload is already running; retry when it finishes")
    state.unloading = True                                 # no await between the checks and the claim: the claim is atomic
    try:
        async def worker_unload():
            fut = state.hub.prepare_unload_ack()
            state.cmd_q.put({"cmd": "unload", "sent_at": time.perf_counter()})
            return await state.hub.await_unload_ack(fut, timeout=UNLOAD_ACK_TIMEOUT_S)

        return await core_process.release_engine(worker_unload, worker_alive=alive)
    finally:
        state.unloading = False
        if not state.worker_alive():
            # Z-662: the figure belongs to the process this release just ended; a pending unload that leaves the worker up keeps it
            state.hub.state["last_vram"] = None



@app.get("/api/v1/settings")
async def get_settings():
    """The engine settings the studio may change (Z-050): the memory profile and the attention backend."""
    applied = (state.hub.state.get("worker") or {}).get("settings") or {}
    return {
        "memory_profile": applied.get("memory_profile", config.MEMORY_PROFILE),
        # Z-401: the user's own choice (null while automatic) and what automatic means per family kind
        "memory_profile_override": applied.get("memory_profile_override"),
        "memory_profile_automatic": applied.get("memory_profile_automatic") or config.memory_profile_automatic(),
        "memory_profiles": [{"id": n, "label": config.MEMORY_PROFILE_LABELS[n]} for n in config.MEMORY_PROFILES],
        "attention": applied.get("attention", config.attention_mode()),
        "attention_modes": [{"id": m, "label": config.ATTENTION_LABELS[m]} for m in config.ATTENTION_MODES],
        "pending": state.pending_settings or None,
    }


@app.put("/api/v1/settings")
async def put_settings(req: SettingsRequest):
    """Ask the worker for a memory profile and/or attention backend. Applied at the next job start, so a
    change never disturbs a render; the answer carries what was asked and the worker confirms in health."""
    changes: dict = {}
    if req.memory_profile is not None:
        # Z-401: 0 clears the user's choice (automatic = the split default per family kind)
        if req.memory_profile != 0 and req.memory_profile not in config.MEMORY_PROFILES:
            raise HTTPException(status_code=422, detail=f"memory_profile must be 0 (automatic) or one of "
                                                        f"{list(config.MEMORY_PROFILES)}")
        changes["memory_profile"] = int(req.memory_profile)
    if req.attention is not None:
        mode = (req.attention or "auto").strip().lower()
        if mode not in config.ATTENTION_MODES:
            raise HTTPException(status_code=422, detail=f"attention must be one of {list(config.ATTENTION_MODES)}")
        changes["attention"] = mode
    if not changes:
        raise HTTPException(status_code=422, detail="nothing to change: send memory_profile and/or attention")
    await state.ensure_worker()
    state.pending_settings = changes
    state.cmd_q.put({"cmd": "settings", "sent_at": time.perf_counter(), **changes})
    return {"status": "queued", **changes,
            **({"memory_profile_mode": "automatic" if changes["memory_profile"] == 0 else "chosen"}
               if "memory_profile" in changes else {}),
            "applied_at": "next job start"}


@app.get("/api/v1/models")
async def list_models():
    models = _discover_models()
    await asyncio.to_thread(_attach_core_verdicts, models)   # Z-216: subprocess work stays off the loop
    return {"models": models, "ckpts_dir": str(config.CKPTS_DIR)}


@app.get("/api/v1/presets")
async def list_presets():
    return {"presets": _discover_presets()}


# --- Output gallery (frontend Output Gallery modal) ----------------------------------------------
_MEDIA_SUFFIXES = {
    ".mp4": "video", ".webm": "video", ".mov": "video", ".mkv": "video", ".avi": "video",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".gif": "image",
}


def _discover_outputs() -> list[dict]:
    root = config.OUTPUTS_DIR
    outputs = []
    if not root.is_dir():
        return outputs
    for path in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file():
            continue
        media_type = _MEDIA_SUFFIXES.get(path.suffix.lower())
        if media_type is None:
            continue
        stat = path.stat()
        outputs.append({
            "name": path.name,
            "type": media_type,
            "size_mb": round(stat.st_size / (1024 ** 2), 2),
            "modified_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
            "url": f"/api/v1/outputs/file/{path.name}",
        })
    return outputs


@app.get("/api/v1/outputs")
async def list_outputs():
    return {"outputs": _discover_outputs(), "dir": str(config.OUTPUTS_DIR)}


@app.api_route("/api/v1/outputs/file/{name}", methods=["GET", "HEAD"])
async def output_file(name: str):
    # Flat, listing-only serving: names come from _discover_outputs and must stay
    # direct children of the outputs dir (no traversal, no subfolders).
    # FileResponse answers `Range:` with 206 Partial Content (what <video> seeking needs);
    # HEAD is registered explicitly because FastAPI does not derive it from GET.
    root = config.OUTPUTS_DIR.resolve()
    path = (root / name).resolve()
    if path.parent != root or not path.is_file() or path.suffix.lower() not in _MEDIA_SUFFIXES:
        raise HTTPException(status_code=404, detail="unknown output file")
    # No filename= argument: that would set Content-Disposition: attachment and
    # break inline playback in the gallery's <video>/<img> elements. Downloads
    # use the anchor `download` attribute instead.
    return FileResponse(path)


@app.post("/api/v1/outputs/open")
async def open_outputs_folder():
    """Open the outputs directory in the host file explorer (gallery shortcut)."""
    import subprocess  # noqa: PLC0415 - OS dispatch stays local to this endpoint
    folder = config.OUTPUTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(str(folder))  # noqa: S606 - trusted local path from config
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"could not open folder: {exc}")
    return {"status": "opened", "dir": str(folder)}


@app.get("/api/v1/families")
async def list_families():
    """The four production pipelines the engine can run (real model execution)."""
    from .engine import engine_bridge
    # Z-404: the census and the picker read one scan. A family with no checkpoint in the catalogue the picker lists says
    # so (`available` false) and names the file it needs (`missing`), instead of looking offered and failing at the render.
    present = {m["engine_family"] for m in await asyncio.to_thread(_discover_models)
               if m["role"] == "checkpoint" and m["runnable"]}
    rows = []
    for row in engine_bridge.family_catalog():
        have = row["family"] in present
        rows.append({**row, "available": have,
                     **({} if have else {"missing": engine_bridge.main_checkpoint_file(row["family"])})})
    return {"families": rows,
            "engine_available": config.REFERENCE_ENGINE_ROOT.is_dir()}


def check_inpaint(req: GenerateRequest, entry: dict | None) -> None:
    """Refuse a masked repaint that cannot run, before a worker or a job exists. A request without a mask
    passes untouched.

    The mask and the picture it covers travel together; the checkpoint has to be one whose features say it
    can repaint (a family without a masked call would otherwise render something unrelated to the mask);
    and both pictures have to decode and match. 422 says the request is wrong for this checkpoint, 501 that
    the checkpoint will be able to once its masked call is wired."""
    if not (req.mask_png or req.base_image_url):
        return
    if not (req.mask_png and req.base_image_url):
        raise HTTPException(status_code=422, detail="an inpaint needs the mask and the picture it covers "
                                                    "(mask_png and base_image_url)")
    state_of = (entry or {}).get("features", {}).get("inpaint", "none")
    if state_of != "ready":
        able = [m["model_id"] for m in _discover_models()
                if m["role"] == "checkpoint" and m["runnable"] and m["features"].get("inpaint") == "ready"]
        pick = f"; pick one of: {', '.join(able)}" if able else ""
        if state_of == "pending":
            raise HTTPException(status_code=501, detail=f"{req.model_id}: inpaint is not wired for this checkpoint yet{pick}")
        raise HTTPException(status_code=422, detail=f"{req.model_id} cannot inpaint{pick}")
    from . import inpaint
    try:
        inpaint.check(req.base_image_url, req.mask_png)
    except inpaint.InpaintError as exc:
        raise HTTPException(status_code=422, detail=f"inpaint: {exc}") from None


# Conditioning the rack may send (Z-051), and the families whose pipeline actually takes it. A family that
# would silently ignore a last frame or a control clip refuses the request instead: a control that looks
# accepted and does nothing is worse than one that says which checkpoints can use it.
CONDITIONING_IMAGE_END = {"wan22", "h3_eros", "h3_fl2va", "ltx25_distilled", "ltx23_distilled", "sulphur",
                          "ltx25_uncensored", "ltx23_uncensored"}     # Z-673: the uncensored pair's worker takes an end frame (msg-529)
CONDITIONING_GUIDE = {"wan22", "h3_eros", "h3_fl2va", "h3_fasth3_omni", "h3_fasth3_omni_w4a8", "ltx25_distilled",
                      "ltx23_distilled", "ltx25_uncensored", "ltx23_uncensored", "sulphur"}
CONDITIONING_GUIDE_MASKED = {"h3_eros", "h3_fl2va"}      # builds its own masks; the others need a mask path
# The control letters each guide family takes (M458 Z-643): a letter outside the family's set is a 422. The uncensored
# LTX pair offers No Video Process ("") and Raw Format ("VG") and no transfer letter, because this tree has no pose,
# depth or canny preprocessor for LTX and a transfer letter would not do what its label says.
CONDITIONING_GUIDE_LETTERS = {
    **{family: frozenset({"", "V"}) for family in CONDITIONING_GUIDE},
    **{family: frozenset({"", "V", "VG"}) for family in CONDITIONING_GUIDE_MASKED},
    "ltx25_uncensored": frozenset({"", "VG"}),
    "ltx23_uncensored": frozenset({"", "VG"}),
}

CONDITIONING_GUIDE = {"wan22", "h3_eros", "h3_fl2va", "h3_fl2va_w4a8", "ltx25_distilled", "ltx23_distilled", "sulphur"}
# The uncensored LTX checkpoints (2.5 and 2.3) run the same worker LTX pipeline as the distilled ones, which reads `image_end`
# (engine_bridge: every `ltx*` family is handed the end picture), so they take a last frame too; they were left off the list when
# it was written (owner msg-35). A control clip stays on the older list: nothing has judged one on them.
# FastH3 Omni was left off when the list was written, by omission (its commit says it was "in none of the gateway's conditioning sets"), and its
# slots were then explained as "reference-to-video". Its pipeline conditions on image_end like every H3 model (pipeline.generate), and the core's H3 validator
# and the H3 hybrid pre-stage take a first and a last frame for it (ipc_engine.cpp, h3_hybrid.py), so it is on the list (owner msg-38); a clip with a last
# frame on it has not been judged for quality on any card.
CONDITIONING_IMAGE_END = {"wan22", "h3_eros", "h3_fl2va", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va", "h3_ref2va_w4a8", "ltx25_distilled", "ltx23_distilled", "sulphur", "ltx25_uncensored", "ltx23_uncensored"}
CONDITIONING_GUIDE_MASKED = {"h3_eros", "h3_fl2va", "h3_fl2va_w4a8"}      # builds its own masks; the others need a mask path
MAX_GUIDE_FRAMES = 64
# Argon msg-602 (a) and msg-604 (FastH3 YES): the H3 families that take a V control clip (pipeline video_references) run it
# through _add_video_reference, which raises after the model load unless the clip holds 5 + 17n pictures. The gateway refuses
# that count before a job exists, names the count and the rule, and never snaps the user's pictures. FastH3 (h3_fasth3_omni)
# runs the same reference path (Ref2VA reference_mode; pipeline video_references, L943 and L1042-1049, into L1069), so it is in
# the set too; the reference-picture budget in the handler does not change the count rule.
H3_VIDEO_COUNT_FAMILIES = frozenset({"h3_fl2va", "h3_eros", "h3_fasth3_omni", "h3_fasth3_omni_w4a8"})


def h3_video_count_ok(count: int) -> bool:
    """pipeline.py _add_video_reference: at least 5 pictures and 5 + 17n (5, 22, 39, 56 inside the 64-picture cap)."""
    return count >= 5 and (count - 5) % 17 == 0


# Z-668 (Argon msg-528/530): FastH3 is the one family whose handler loads reference_mode=True (minimax_h3_ref2va_pruned, the
# pdd Ref2VA student). The pipeline takes at most 9 reference pictures (pipeline.py: 9 images, 3 videos, 3 audio clips).
REFERENCE_FAMILIES = frozenset({"h3_fasth3_omni", "h3_fasth3_omni_w4a8"})
MAX_IMAGE_REFS = 9
# M458 Z-644 (Argon msg-459 ruling 2): on this family a denoise below 1.0 is the first-frame strength, so without a
# picture there is nothing for it to act on. It is refused (422), never silently ignored. The two uncensored LTX families
# (msg-464 adds ltx23_uncensored: the same ltx2 pipeline, the same first-frame strength); no other family.
DENOISE_NEEDS_INPUT_IMAGE = frozenset({"ltx25_uncensored", "ltx23_uncensored"})


def check_conditioning(req: GenerateRequest, entry: dict) -> None:
    """Refuse a rack payload the chosen checkpoint's pipeline cannot use (422, before a job exists)."""
    family = (entry or {}).get("engine_family")
    # (No blanket dit2d start-image refusal here any more: the dit2d routes declare
    # image_start in native_routes.json and the core validates the strength/picture
    # combination by name. This gate predated that and refused every img2img request
    # on those families before routing could decide.)
    end = bool(req.image_end_b64 or req.image_end_path)
    guide = bool(req.guide_frames)
    if not end and not guide and not req.guide_mode:
        return
    if end and family not in CONDITIONING_IMAGE_END:
        able = sorted(CONDITIONING_IMAGE_END)
        raise HTTPException(status_code=422, detail=(
            f"{req.model_id} cannot take a last frame; pick one of: {', '.join(able)}"))
    if guide:
        if len(req.guide_frames or []) > MAX_GUIDE_FRAMES:
            raise HTTPException(status_code=422, detail=(
                f"a control clip travels as at most {MAX_GUIDE_FRAMES} sampled pictures, got {len(req.guide_frames or [])}"))
        if family not in CONDITIONING_GUIDE:
            able = sorted(CONDITIONING_GUIDE)
            raise HTTPException(status_code=422, detail=(
                f"{req.model_id} cannot take a control clip; pick one of: {', '.join(able)}"))
    letters = CONDITIONING_GUIDE_LETTERS.get(family)
    if req.guide_mode and letters is not None and req.guide_mode not in letters:
        if req.guide_mode == "VG":
            able = sorted(f for f, takes in CONDITIONING_GUIDE_LETTERS.items() if "VG" in takes and f in CONDITIONING_GUIDE_MASKED)
            raise HTTPException(status_code=422, detail=(
                f"control with masked denoising needs a mask the model draws itself; use it on: {', '.join(able)}"))
        takes = ", ".join(repr(letter) for letter in sorted(letters))
        raise HTTPException(status_code=422, detail=(
            f"{req.model_id} takes control letters {takes}; {req.guide_mode!r} is not one of them"))
    if guide and req.guide_mode == "V" and family in H3_VIDEO_COUNT_FAMILIES:
        count = len([b64 for b64 in req.guide_frames or [] if b64])     # the same pictures the bridge sends the pipeline
        if not h3_video_count_ok(count):
            raise HTTPException(status_code=422, detail=(
                f"{req.model_id} takes a control video (V) of 5 + 17n pictures (5, 22, 39 or 56 within {MAX_GUIDE_FRAMES}); "
                f"this clip sends {count}. The count is not changed for you: set the clip length to one of those counts"))
    if req.guide_mode and not guide:
        raise HTTPException(status_code=422, detail="a guide mode needs a control clip (guide_frames)")


def check_image_refs(req: GenerateRequest, entry: dict) -> None:
    """Refuse a FastH3 reference picker payload on any other family, or a malformed picture list (422, before a job exists)."""
    family = (entry or {}).get("engine_family")
    if not req.image_refs and req.image_refs_relative_size is None:
        return
    if family not in REFERENCE_FAMILIES:
        able = sorted(REFERENCE_FAMILIES)
        raise HTTPException(status_code=422, detail=(
            f"{req.model_id} takes no reference pictures; pick one of: {', '.join(able)}"))
    refs = req.image_refs or []
    if len(refs) > MAX_IMAGE_REFS:
        raise HTTPException(status_code=422, detail=(
            f"FastH3 takes at most {MAX_IMAGE_REFS} reference pictures, got {len(refs)}"))
    if any(not picture.startswith("data:image/") for picture in refs):
        raise HTTPException(status_code=422, detail="a reference picture travels as an image data URL (data:image/...)")


KREA_CONDITIONING_FAMILIES = frozenset({"krea_noct", "krea2_turbo", "krea2_raw"})
MAX_KREA_REF_IMAGES = 2


def _krea_image_valid(value: str) -> bool:
    return isinstance(value, str) and (value.startswith("data:image/") or value.startswith("/outputs/"))


def check_krea_conditioning(req: GenerateRequest, entry: dict) -> None:
    """Refuse Krea 2 Edit/Style/Pose conditioning on non-Krea families or with invalid inputs (422), and Pose Control's PV mode,
    which the native route does not offer (``engine_bridge.KREA_POSE_PV_UNAVAILABLE``)."""
    if (
        not req.krea_ref_images
        and not req.krea_ref_mode
        and not req.krea_pose_image
        and not req.krea_pose_mode
    ):
        return
    family = (entry or {}).get("engine_family")
    if family not in KREA_CONDITIONING_FAMILIES:
        able = sorted(KREA_CONDITIONING_FAMILIES)
        raise HTTPException(
            status_code=422,
            detail=f"{req.model_id} takes no Krea Edit/Style/Pose conditioning; pick one of: {', '.join(able)}",
        )
    refs = req.krea_ref_images or []
    if len(refs) > MAX_KREA_REF_IMAGES:
        raise HTTPException(
            status_code=422,
            detail=f"Krea 2 takes at most {MAX_KREA_REF_IMAGES} reference images, got {len(refs)}",
        )
    if req.krea_ref_mode and not refs:
        raise HTTPException(
            status_code=422,
            detail="krea_ref_mode requires at least one image in krea_ref_images",
        )
    if req.krea_pose_mode and not req.krea_pose_image:
        raise HTTPException(
            status_code=422,
            detail="krea_pose_mode requires krea_pose_image",
        )
    if any(not _krea_image_valid(picture) for picture in refs):
        raise HTTPException(
            status_code=422,
            detail="Krea reference images must be data:image/... URLs or /outputs/... paths",
        )
    if req.krea_pose_image and not _krea_image_valid(req.krea_pose_image):
        raise HTTPException(
            status_code=422,
            detail="krea_pose_image must be a data:image/... URL or /outputs/... path",
        )
    # A pose picture with no mode named is PV, as the pre-stage reads it: a photo the DWPose detector would be run over. That
    # detector is a Python stage with no native port, so PV is refused here, before a job exists, and never run as V (V would
    # condition on the photo itself). Torch-free: the module imports without torch.
    if req.krea_pose_image and req.krea_pose_mode != "V":
        from .engine import engine_bridge

        raise HTTPException(status_code=422, detail=engine_bridge.KREA_POSE_PV_UNAVAILABLE)


def check_denoise(req: GenerateRequest, entry: dict) -> None:
    """M458 Z-644: refuse a denoise below 1.0 on text-to-video for the families that name it (422, before a job exists)."""
    family = (entry or {}).get("engine_family")
    if family not in DENOISE_NEEDS_INPUT_IMAGE or req.denoising_strength >= 1.0:
        return
    if req.image_b64 or req.image_path:
        return
    raise HTTPException(status_code=422, detail=(
        f"{req.model_id}: denoise {req.denoising_strength:g} needs an input image here (text-to-video has no first "
        "frame for it to act on); attach a picture or leave denoise at 1.0"))


# M458 Z-642 (Argon msg-459 ruling 1): the Skip Steps first-block cache is offered on 10Eros only. A family with no first-block
# path refuses it (422), never a toggle that does nothing. Spectrum is not built on this path, so it is not offered.
STEP_CACHE_FIRST_BLOCK_FAMILIES = frozenset({"h3_eros"})
STEP_CACHE_STRENGTHS = (0.06, 0.08, 0.10, 0.12, 0.14)


def check_step_cache(req: GenerateRequest, entry: dict) -> None:
    """M458 Z-642: refuse a step cache the family cannot run, or a strength off the list (422, before a job exists)."""
    family = (entry or {}).get("engine_family")
    if req.step_cache == "none":
        if req.step_cache_strength is not None:
            raise HTTPException(status_code=422, detail="a step cache strength needs step_cache first_block")
        return
    if family not in STEP_CACHE_FIRST_BLOCK_FAMILIES:
        able = sorted(STEP_CACHE_FIRST_BLOCK_FAMILIES)
        raise HTTPException(status_code=422, detail=(
            f"{req.model_id} has no first-block step cache; pick one of: {', '.join(able)}"))
    if req.step_cache_strength is not None and round(req.step_cache_strength, 2) not in STEP_CACHE_STRENGTHS:
        raise HTTPException(status_code=422, detail=(
            f"first_block strength {req.step_cache_strength:g} is not one of "
            + ", ".join(f"{s:g}" for s in STEP_CACHE_STRENGTHS)))


def check_solver(req: GenerateRequest, entry: dict | None) -> None:
    """Z-380: refuse (422, before a job exists) a sampler the family does not list; an absent solver is the family's own.

    The list is ``engine_bridge.solver_choices``, the rows the catalogue publishes as ``defaults.solvers``. A family with
    fewer than two names offers no choice, so any name for it is refused too: a choice the engine would not apply is
    never accepted and dropped. Names are the published words, exact: another letter case or an empty word is a 422."""
    if req.solver is None:
        return
    from .engine import engine_bridge
    family = (entry or {}).get("engine_family") or engine_bridge.resolve_family(req.model_id)
    offered = [row["value"] for row in engine_bridge.solver_choices(family or "")]
    if not offered:
        raise HTTPException(status_code=422, detail=(
            f"{req.model_id} offers no sampler choice: it runs its own sampler; leave solver out"))
    if req.solver not in offered:
        raise HTTPException(status_code=422, detail=(
            f"solver {req.solver!r} is not one of {req.model_id}'s samplers; pick one of: {', '.join(offered)}, "
            "or leave solver out for its own"))


# M458 Z-646 (msg-459): Continue Video runs on the H3 and LTX legs; the fold (msg-471) wires sulphur (its picture
# already rides image_start) and wan22 (its picture rides input_video, so a picture with a continuation is refused).
CONTINUE_WIRED_FAMILIES = ("h3_", "ltx", "sulphur", "wan22")


def _outputs_path(value: str) -> Path | None:
    """A file under the outputs folder, from a path or a /outputs/... URL; None when it is not one."""
    text = (value or "").strip()
    if text.startswith("/outputs/"):
        text = str(config.OUTPUTS_ROOT / text[len("/outputs/"):])
    try:
        resolved = Path(text).resolve()
    except (OSError, ValueError):
        return None
    if not continuation.outputs_relative(resolved, config.OUTPUTS_ROOT.resolve()) or not resolved.is_file():
        return None
    return resolved


def check_continuation(req: GenerateRequest, entry: dict) -> tuple[str | None, str | None]:
    """M458 Z-646: the continuation source a request names, refused (422, before a job exists) when it cannot run.

    Returns (source, path): ('upload', None), ('path', file), ('last', file), or (None, None) for no continuation.
    One source at a time; a video family with a continuation leg (H3, LTX, sulphur and wan22); no start image on H3, whose
    engine drops the continuation when a first frame is set (a silent drop is refused, not hidden)."""
    named = [bool(req.continue_video_b64), bool(req.continue_video_path), bool(req.continue_last_video)]
    if sum(named) > 1:
        raise HTTPException(status_code=422, detail="pick one continuation source: an uploaded video, a path, or Continue Last Video")
    if not any(named):
        if req.continue_truncate:
            raise HTTPException(status_code=422, detail="continue_truncate needs a continuation source")
        return None, None
    entry = entry or {}
    # the catalogue entry names its kind "kind" (engine_bridge.describe_model); "generation_kind" is read only as a fallback
    # for a caller that still sends it. Reading the wrong key refused every continuation on the live gateway (Z-665 start job).
    if (entry.get("kind") or entry.get("generation_kind")) != "video":
        raise HTTPException(status_code=422, detail=f"{req.model_id} is an image family; it has no video to continue")
    family = str(entry.get("engine_family") or "")
    if not family.startswith(CONTINUE_WIRED_FAMILIES):
        raise HTTPException(status_code=422, detail=f"{req.model_id} has no continuation leg yet; Continue Video runs on the H3 and LTX families")
    if family.startswith("h3_") and (req.image_b64 or req.image_path):
        raise HTTPException(status_code=422, detail=f"{req.model_id} continues a video only without a start image: the H3 engine drops the continuation when a first frame is set")
    if family.startswith("wan22") and (req.image_b64 or req.image_path):
        raise HTTPException(status_code=422, detail=f"{req.model_id} takes a start picture or a continuation, not both: a wan22 picture rides input_video, the argument the continuation uses (image_b64 or image_path, or continue_video_b64, continue_video_path or continue_last_video)")
    if req.image_end_b64 or req.image_end_path:
        raise HTTPException(status_code=422, detail=f"{req.model_id} takes a continuation or an end picture, not both: a continuation with an end picture is not judged together on this engine yet (image_end_b64 or image_end_path, with continue_video_b64, continue_video_path or continue_last_video)")
    if req.continue_last_video:
        newest = continuation.resolve_newest_video(config.OUTPUTS_DIR)
        if newest is None:
            raise HTTPException(status_code=422, detail="no video in the outputs folder to continue")
        return "last", str(newest)
    if req.continue_video_path:
        found = _outputs_path(req.continue_video_path)
        if found is None:
            raise HTTPException(status_code=422, detail="continue_video_path must name a video file under the outputs folder")
        return "path", str(found)
    return "upload", None


async def _prejob_recycle_gate(job: dict, entry: dict | None) -> None:
    """Z-412 (a): a worker that holds committed VRAM does not start a job the core will run.

    A native or hybrid job hands the card to the core, and the worker's committed segments (the
    memory manager's, after a Prompt+ or a legacy job) are not returned until the process exits; the
    next core job then counts them as spill and the guard cancels it. So for those routes only, the
    gateway reads the worker's live figure and replaces the worker when it is over
    ``NATIVE_PREJOB_WORKER_RECYCLE_MB``, or when no figure could be read.

    The decision is the dispatch's own: the same family, hardware block, shape and inputs
    ``engine_bridge.try_native`` hands ``route_for`` (the worker block IS ``describe_gpu()``, flat). A
    core probe that has not answered yet (``_UNKNOWN``) is no decision and no recycle. Torch free."""
    from .engine import engine_bridge
    from .engine.ipc import routing
    model_id = job.get("model_id") or ""
    family = engine_bridge.resolve_family(model_id) or (entry or {}).get("engine_family")
    engine_bridge.normalize_native_only_cfg(job)   # the dispatch's own normalization, so this gate sees the same route
    capabilities = _core_probe_now()                   # cached: the request path never waits on the core
    if capabilities is _UNKNOWN:
        return
    # owner msg-55: the decision is the dispatch's own, and the dispatch will see the card AFTER the recycle below. So the card is read here with the
    # worker named: when it holds more than the recycle line, what it holds less a fresh worker's own context is added to the free memory (it is what
    # the recycle gives back), so a job the clean card takes native is still taken native, and still recycles, however much the worker holds now.
    # The read runs a tool: off the event loop.
    worker_block = state.hub.state.get("worker")
    hardware = await asyncio.to_thread(engine_bridge.with_live_card, worker_block, worker_pid=getattr(state.proc, "pid", None))
    decision = routing.route_for(model_id, family, hardware=hardware,
                                 core_capabilities=capabilities,
                                 shape=engine_bridge._job_shape(job, family),
                                 inputs=engine_bridge._job_inputs(job))
    if decision.mode not in ("native", "hybrid"):
        return
    threshold_mb = config.NATIVE_PREJOB_WORKER_RECYCLE_MB
    reading_mb = await state.read_worker_vram_live()
    if reading_mb is not None and reading_mb <= threshold_mb:
        return
    reason = (f"worker prejob recycle: route is {decision.mode} and the worker's live OS dedicated memory is "
              + (f"{reading_mb:.1f} MB, over the {threshold_mb} MB threshold" if reading_mb is not None
                 else f"unreadable (no answer in {config.PREJOB_PROBE_TIMEOUT_S:g} s), recycled as a precaution"))
    await state.hub.broadcast_json({"event": "worker_recycled_prejob", "mode": decision.mode,
                                    "vram_dedicated_os_mb": reading_mb, "threshold_mb": threshold_mb,
                                    "reason": reason, "ts": time.time()})
    if not await state.recycle_worker(reason=reason):
        raise HTTPException(status_code=503, detail="engine worker unavailable: the pre-job recycle did not "
                                                    "bring a ready worker back")


@app.post("/api/v1/generate")
async def generate(req: GenerateRequest):
    entry = _runnable_entry(req.model_id)
    _refuse_unknown_model(req.model_id, entry)        # Z-415: before any decode, worker or job exists
    if req.mask_png or req.base_image_url:
        await asyncio.to_thread(check_inpaint, req, entry)          # decodes two pictures: keep it off the event loop
    check_conditioning(req, entry)
    check_image_refs(req, entry)                        # Z-668: the FastH3 reference picker is FastH3 only (422 elsewhere)
    check_krea_conditioning(req, entry)                 # Krea 2 Edit / Style / Pose conditioning
    check_denoise(req, entry)                           # M458 Z-644: text-to-video denoise below 1.0 is a 422 here
    check_step_cache(req, entry)                        # M458 Z-642: first_block on 10Eros only, a listed strength
    check_solver(req, entry)                            # Z-380: a sampler the family lists, or a 422 here
    continue_source, continue_path = check_continuation(req, entry)     # M458 Z-646: the continuation source, or 422
    _refuse_over_ceiling(req.model_id, entry, req.resolution, req.frames)   # the limits readout's ceiling, before any worker or job
    if req.byte_reduction and req.byte_reduction not in ("w4", "off"):
        raise HTTPException(status_code=422, detail="byte_reduction must be 'w4' or omitted")
    if req.gpu_tier and req.gpu_tier not in config.GPU_TIERS:
        raise HTTPException(status_code=422, detail=f"gpu_tier must be one of {config.GPU_TIERS}")
    # Z-114: the adapter set is validated by the engine's own rule BEFORE a worker or a job
    # exists - at most 3, strengths in range, each a plain filename inside ckpts/loras.
    if req.loras:
        from .engine import engine_bridge
        try:
            engine_bridge.resolve_loras([lora.model_dump() for lora in req.loras])
        except engine_bridge.LoraRefused as exc:
            raise HTTPException(status_code=422, detail=f"loras: {exc}") from None
    if not await state.ensure_worker():
        raise HTTPException(status_code=503, detail=state.unavailable_detail())
    if state.active_job_id is not None or state.unloading:
        raise HTTPException(status_code=409, detail=_admission_detail())
    job_id = config.JOB_ID_PREFIX + f"{int(time.time() * 1000) % 100000:05d}" + uuid.uuid4().hex[:6]
    state.active_job_id = job_id            # Z-412: claimed before the pre-job recycle, whose waits run to 30 s
    try:
        job = {"cmd": "generate", "job_id": job_id,
               "model_id": req.model_id, "prompt": req.prompt, "negative_prompt": req.negative_prompt,
               "steps": req.steps, "resolution": req.resolution, "seed": req.seed, "cfg": req.cfg,
               "denoising_strength": req.denoising_strength,
               "attention_sparsity": req.attention_sparsity,
               "teacache": req.teacache, "step_cache": req.step_cache,
               "continue_source": continue_source, "continue_video_path": continue_path,
               "continue_video_b64": req.continue_video_b64, "continue_truncate": req.continue_truncate,
               "step_cache_strength": req.step_cache_strength, "scratch_mb": req.scratch_mb,
               "frames": req.frames, "format": req.format,
               "image_b64": req.image_b64, "image_path": req.image_path,
               "mask_png": req.mask_png, "base_image_url": req.base_image_url,
               "prompt_enhancer": req.prompt_enhancer, "rgba": req.rgba,
               # handoff Section 5: only a request that names a thinking allowance carries the key (0 included: it means "no thinking")
               **({"thinking_tokens": req.prompt_enhancer_thinking} if req.prompt_enhancer_thinking is not None else {}),
               # conditioning rack (Z-051)
               "image_end_b64": req.image_end_b64, "image_end_path": req.image_end_path,
               "guide_frames": req.guide_frames, "guide_mode": req.guide_mode,
               "outpaint_enabled": req.outpaint_enabled, "outpaint_margins": req.outpaint_margins,
               "outpaint_fit_aspect": req.outpaint_fit_aspect,
                # FastH3 reference picker (Z-668)
                "image_refs": req.image_refs, "image_refs_relative_size": req.image_refs_relative_size,
               # Krea 2 Edit / Style / Pose conditioning
               "krea_ref_images": req.krea_ref_images, "krea_ref_mode": req.krea_ref_mode,
               "krea_pose_image": req.krea_pose_image, "krea_pose_mode": req.krea_pose_mode,
               # camera director (Z-028)
               "camera_motion": req.camera_motion,
               # multi-lora stacking drawer (Z-031)
               "loras": [l.model_dump() for l in req.loras] if req.loras else None,
               "preset": req.preset,
               # Z-380: only a request that names a sampler carries the key: an absent choice leaves the job exactly as it was
               **({"solver": req.solver} if req.solver else {}),
               "byte_reduction": req.byte_reduction if (req.byte_reduction and req.byte_reduction != "off") else None,
               "gpu_tier": req.gpu_tier}
        await _prejob_recycle_gate(job, entry)
    except BaseException:                   # a refusal, a failed recycle, or the caller going away
        if state.active_job_id == job_id:
            state.active_job_id = None
        raise
    job["sent_at"] = time.perf_counter()    # the dispatch clock starts after the gate, not before it
    state.cmd_q.put(job)
    return {"job_id": job_id, "status": "queued"}


# Z-387 (settled 00-41): 90 s without an event for the job, under a ceiling. The ceiling was 900 s
# while Prompt+ ran in Python (a couple of minutes); the native core's host-scalar Qwen 9B decoder
# (Z-845 item 5) takes ~3 s a token, so a full-budget rewrite runs 10-15 minutes - the same window
# the worker's IPC pump gives it (native_client.run_enhance_prompt). The idle bound stays the
# guard against a stuck job; the ceiling is the backstop.
ENHANCE_IDLE_S = 90.0
ENHANCE_CEILING_S = 3600.0


def enhance_queue_job(req: EnhanceRequest, job_id: str) -> tuple[dict, str, str]:
    """The job the standalone Prompt+ route queues for a request, with the family and the generation kind it resolved.

    The seed travels as it came: 0 is a seed (the core's sampler takes it), and only a request without one gets 42. It did not
    used to - ``req.seed or 42`` read a 0 as "none" (handoff Section 5), here as on the inline stage and in the client.
    ``sent_at`` is the dispatch clock's start and is stamped by the route at the queue."""
    family = "qwen21_turbo"
    kind = "image"
    if req.model_id:
        try:
            entry = _runnable_entry(req.model_id)
            family = entry.get("engine_family") or family
            # the catalogue entry names its kind "kind" (engine_bridge.describe_model); "generation_kind" is read only as a fallback
            # for a caller that still sends it. Reading the wrong key sent every video model to the enhancer as an image (Z-672).
            entry_kind = entry.get("kind") or entry.get("generation_kind")
            if entry_kind in ("image", "video"):
                kind = entry_kind
        except Exception:
            pass
    return {
        "cmd": "enhance_prompt",
        "job_id": job_id,
        "kind": "enhance_prompt",
        "prompt": req.prompt,
        "mode": req.mode,
        "image": req.image_b64 or req.image_path,
        "seed": 42 if req.seed is None else req.seed,
        "duration_seconds": req.duration_seconds,
        "family": family,
        "generation_kind": kind,
        # the thinking allowance, presence-aware: 0 is "no thinking"; only a request that names one carries it
        **({"thinking_tokens": req.thinking_tokens} if req.thinking_tokens is not None else {}),
    }, family, kind


@app.post("/api/v1/prompt/enhance")
async def enhance_prompt_endpoint(req: EnhanceRequest, response: Response):
    if not await state.ensure_worker():
        raise HTTPException(status_code=503, detail=state.unavailable_detail())
    if state.active_job_id is not None or state.unloading:
        raise HTTPException(status_code=409, detail=_admission_detail())
    job_id = config.JOB_ID_PREFIX + f"enh_{int(time.time() * 1000) % 100000:05d}" + uuid.uuid4().hex[:4]
    state.active_job_id = job_id
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    state.pending_enhancements[job_id] = fut

    job, family, _kind = enhance_queue_job(req, job_id)
    job["sent_at"] = time.perf_counter()
    state.cmd_q.put(job)
    # Z-387: a header on the FINAL response cannot be read during the wait, which was the point of
    # naming the job - so the id is announced on the live socket the moment the job is queued, and
    # the same call starts the hub's progress clock for it (an enhancer that has not spoken yet is
    # still a job that exists).
    await state.hub.ingest({"event": "enhance_started", "job_id": job_id, "stage": "queued",
                            "mode": req.mode, "family": family})
    # Z-387: the wait follows the job's PROGRESS. A flat 120 s deadline cancelled an enhancer whose
    # first stage was a six-minute Triton compile that kept going after the gateway gave up; the
    # idle bound is what a stuck job actually looks like, and the ceiling is the backstop.
    try:
        result = await state.hub.await_progress(job_id, fut, idle_s=ENHANCE_IDLE_S,
                                                ceiling_s=ENHANCE_CEILING_S)
        # Z-387: the id the caller needs to follow or cancel this job, where a client can find it
        response.headers["X-Zethus-Job-Id"] = job_id
        return {
            "job_id": job_id,
            "status": "completed",
            "enhanced_prompt": result.get("text", ""),
            "seconds": result.get("seconds", 0.0),
            # what the core says about the rewrite (handoff Section 5): whether the model rewrote anything (false: `enhanced_prompt`
            # is the prompt as it came) and the reasoning block's counts. Absent when a core built before the field answered.
            **{key: result[key] for key in ("rewritten", "thinking_tokens", "answer_tokens", "thinking_end", "decoder")
               if key in result},
            # the core names a picture it did not read (native enhancer is text-only); say so to the caller
            "note": result.get("note", ""),
            "last_stage": (state.hub.job_progress(job_id) or {}).get("stage", ""),
            "stages": state.hub.job_stages(job_id),     # Z-463: every stage the call named, so a load that tokens followed is still named
        }
    except (RuntimeError, asyncio.TimeoutError) as exc:
        state.cmd_q.put({"cmd": "cancel", "job_id": job_id})
        # Z-463: the last stage the job NAMED (`stages[-1]`), not its last event: a worker that dies or a job that is cancelled ends on a terminal
        # event that names no stage, and the hub's progress record then reads 'job_failed'. `last_stage` on a 200 stays as it was (Argon's ruling).
        stage = (state.hub.job_stages(job_id) or [None])[-1] or (state.hub.job_progress(job_id) or {}).get("stage") or "no stage reported"
        raise HTTPException(status_code=504,
                            detail=f"Prompt enhancement did not finish: {exc} (last stage: {stage})")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        state.pending_enhancements.pop(job_id, None)
        if state.active_job_id == job_id:
            state.active_job_id = None


def plan_upscale(req: UpscaleRequest, finished_job: dict | None = None) -> tuple[str | None, str | None]:
    """Check an upscale request and resolve what it works on: ``(input_path, image_path)``.

    ``input_path`` is a video file for the clip modes, ``image_path`` the picture of a still (a request
    that carries ``image_b64`` has neither). ``finished_job`` is the telemetry record of ``req.job_id``.
    Raises the HTTP error the endpoint answers with; no worker is involved, so it runs anywhere."""
    import pathlib
    if req.mode != "fast4x":
        # the core has one upscale; spatial, temporal and image2x were Python routes and are gone (handoff 2026-12-20)
        raise HTTPException(status_code=422, detail="mode must be fast4x: the core's one upscale (spatial, temporal and image2x were Python routes and are gone)")
    if req.scale is not None and not 1.0 < req.scale <= config.FAST_UPSCALE_MAX_SCALE:
        raise HTTPException(status_code=422, detail=f"scale must be above 1 and at most {config.FAST_UPSCALE_MAX_SCALE:g}")
    if req.image_b64 or req.image_path:
        # A still travels in the request itself - but a web-relative /outputs/... path
        # must become a disk path here: the core opens image_path verbatim (T5 live).
        still = req.image_path
        if still and still.startswith("/outputs/"):
            still = str(config.OUTPUTS_ROOT / still[len("/outputs/"):])
        return None, still
    if req.job_id:
        result = (finished_job or {}).get("result", {}) or {}
        named = result.get("video_url") or result.get("output_file")
        if not named:
            raise HTTPException(status_code=404, detail=f"job {req.job_id} has no output yet")
    elif req.input_url:
        named = req.input_url
    else:
        raise HTTPException(status_code=422, detail="fast4x requires image_b64, image_path, job_id or input_url")
    resolved = named if not named.startswith("/outputs/") else str(config.OUTPUTS_ROOT / named[len("/outputs/"):])
    if not pathlib.Path(resolved).is_file():
        raise HTTPException(status_code=404, detail=f"input not found: {named}")
    if pathlib.Path(resolved).suffix.lower() in config.PICTURE_SUFFIXES:
        return None, resolved                                   # the named file is a picture: a still
    return resolved, None


@app.post("/api/v1/upscale")
async def upscale(req: UpscaleRequest):
    """The core's fast sharp 4x (``fast4x``) of a still or a clip. Dispatches through the same one-job-at-a-time engine worker as generate."""
    input_path, image_path = plan_upscale(req, state.hub.job_status.get(req.job_id) if req.job_id else None)
    if not await state.ensure_worker():
        raise HTTPException(status_code=503, detail=state.unavailable_detail())
    if state.active_job_id is not None or state.unloading:
        raise HTTPException(status_code=409, detail=_admission_detail())
    job_id = config.JOB_ID_PREFIX + f"up_{int(time.time() * 1000) % 100000:05d}" + uuid.uuid4().hex[:6]
    state.active_job_id = job_id
    state.cmd_q.put({"cmd": "upscale", "kind": "upscale", "sent_at": time.perf_counter(), "job_id": job_id,
                     "mode": req.mode, "input_path": input_path, "image_b64": req.image_b64,
                     "image_path": image_path, "fps": req.fps, "format": req.format, "scale": req.scale})
    return {"job_id": job_id, "status": "queued", "mode": req.mode}


@app.post("/api/v1/cancel")
async def cancel(req: CancelRequest):
    t0 = time.perf_counter()
    if not state.worker_alive():
        raise HTTPException(status_code=503, detail=state.unavailable_detail())
    job = state.hub.job_status.get(req.job_id)
    if job is None and req.job_id != state.active_job_id:
        # hub state fills from worker events, which may not have landed yet for a just-queued
        # job (the worker can spend ~40 s importing torch on a cold ROCm start): the gateway's
        # own active-job record is authoritative until then.
        raise HTTPException(status_code=404, detail=f"unknown job_id {req.job_id}")
    ack_fut = state.hub.prepare_cancel_ack(req.job_id)          # registered before the command is sent
    state.cmd_q.put({"cmd": "cancel", "job_id": req.job_id})
    ack = await state.hub.await_cancel_ack(ack_fut, timeout=1.0)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    if ack is None:
        # Z-425: a worker whose command listener is alive answers a cancel in milliseconds, even mid-job. Silence for a job the
        # worker never reported (no job_started or step event) means the job never reached it: nothing will ever end this claim,
        # so end it here, and replace a worker that cannot hear.
        record = state.hub.job_status.get(req.job_id) or {}
        if req.job_id == state.active_job_id and not record.get("status"):
            state.active_job_id = None
            await state.hub.broadcast_json({"event": "job_cancelled", "job_id": req.job_id, "ts": time.time(),
                                            "reason": "the worker did not acknowledge the cancel and never started the job"})
            asyncio.create_task(state.recycle_worker("cancel: worker did not acknowledge"))
            return {"status": "cancelled_unstarted", "job_id": req.job_id, "latency_ms": latency_ms,
                    "detail": "the worker did not acknowledge and had not started the job; the claim is released and the worker is being replaced"}
        return {"status": "cancel_sent", "job_id": req.job_id, "latency_ms": latency_ms}
    return {"status": "cancelled", "job_id": req.job_id, "latency_ms": latency_ms,
            "flag_set_ms": ack.get("flag_set_ms")}


class ConcatClip(BaseModel):
    url: str = Field("", description="the clip: /outputs/videos/<name>, /api/v1/outputs/file/<name>, or an "
                                     "absolute path inside the outputs root")
    start_frame: int | None = Field(None, ge=0, description="first frame that plays (inclusive); omitted = 0")
    end_frame: int | None = Field(None, ge=1, description="one past the last frame that plays; omitted = the end")


class ConcatRequest(BaseModel):
    clips: list[ConcatClip] = Field(..., min_length=1, description="the reel, in order")
    fps: float | None = Field(None, gt=0, description="rate to join at; omitted = the first clip's own")
    interpolate: bool = Field(
        False,
        description="invent the frames between the clips' own to reach `fps` (studio Z-033, 60 fps): CPU "
                    "minterpolate, slower than a copy, no GPU lease. Implied when fps > 30",
    )


def _clip_path(url: str) -> Path:
    """The file behind a clip URL, or a 400 when it points outside the outputs root.

    The studio sends what the catalogue gave it (`/outputs/videos/<name>`), the gallery sends
    `/api/v1/outputs/file/<name>`, and a script may send a plain path. None of them may reach a file the gateway
    does not own: a concat request must not be able to read anything on the machine.
    """
    text = (url or "").strip()
    root = config.OUTPUTS_ROOT.resolve()
    if text.startswith("/api/v1/outputs/file/"):
        path = (config.OUTPUTS_DIR / text.rsplit("/", 1)[-1]).resolve()
    elif text.startswith("/outputs/"):
        path = (root / text[len("/outputs/"):]).resolve()
    elif text:
        path = Path(text).resolve()
    else:
        raise HTTPException(status_code=422, detail="a clip needs a url")
    if path != root and root not in path.parents:
        raise HTTPException(status_code=400, detail=f"clip outside the outputs folder: {url}")
    return path


@app.post("/api/v1/export/concat")
async def export_concat(req: ConcatRequest):
    """Join the reel into one MP4 (studio Z-029, the reel sequencer).

    Runs ffmpeg on the CPU in a thread: no engine worker, no GPU lease, so a montage can be exported while the
    card is busy or the worker is not even loaded. The file lands in the outputs folder like any render, which is
    what makes it show up in All Media.
    """
    from .engine import exporter

    sources = [{"path": _clip_path(clip.url), "start_frame": clip.start_frame, "end_frame": clip.end_frame}
               for clip in req.clips]
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = config.OUTPUTS_DIR / f"{stamp}_reel_{len(sources)}clips.mp4"
    try:
        info = await asyncio.to_thread(exporter.concat_clips, sources, out, fps=req.fps,
                                       interpolate=req.interpolate)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:                      # ffmpeg's own words, trimmed to something readable
        raise HTTPException(status_code=500, detail=f"ffmpeg could not join the reel: {exc}") from exc
    return {
        "url": f"/outputs/videos/{out.name}",
        "file": out.name,
        "frames": info["frames"],
        "seconds": info["seconds"],
        "fps": info["fps"],
        "interpolated": info["interpolated"],
        "bytes": info["bytes"],
        "mode": info["mode"],
    }


@app.get("/api/v1/jobs/{job_id}")
async def job_detail(job_id: str):
    job = state.hub.job_status.get(job_id)
    if job is not None:
        return job
    # Z-305: a restart drops the in-memory dict, not the job. A finished job answers with its
    # terminal state and outputs from the small durable record; an id that never existed still
    # 404s, so the two answers stay distinct (ZCode-1's 19:14 read).
    recorded = job_records.recall(job_id)
    if recorded is None:
        # Z-375: a job the store holds only as 'running' was in flight when its gateway went away: say so, which an
        # id that never existed does not get (that one still 404s)
        interrupted = job_records.recall_interrupted(job_id)
        if interrupted is not None:
            return {**interrupted, "source": "durable record"}
        raise HTTPException(status_code=404, detail=f"unknown job_id {job_id}")
    return {**recorded, "source": "durable record"}


@app.websocket(config.WS_PATH)
async def ws_live(ws: WebSocket):
    q = await state.hub.connect(ws)
    pump_forward = asyncio.create_task(state.hub.client_loop(ws, q))
    try:
        while True:
            msg = await ws.receive()                            # client -> engine commands (e.g. cancel)
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                with contextlib.suppress(ValueError):
                    data = json.loads(msg["text"])
                    if data.get("cmd") == "cancel" and data.get("job_id"):
                        state.cmd_q.put({"cmd": "cancel", "job_id": data["job_id"]})
                    elif data.get("cmd") == "ping":
                        await state.hub.broadcast_json({"event": "pong", "nonce": data.get("nonce")})
    except WebSocketDisconnect:
        pass
    finally:
        pump_forward.cancel()
        state.hub.disconnect(ws)


@app.get("/__phone/links")
async def phone_links_endpoint():
    """Network links of this host so the desktop top bar can display the phone QR code."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        local_ip = s.getsockname()[0]
    except Exception:
        local_ip = "127.0.0.1"
    finally:
        s.close()
    port = config.API_PORT
    url = f"http://{local_ip}:{port}/"
    return {"links": [{"name": f"LAN ({local_ip})", "url": url}]}


class StudioFiles(StaticFiles):
    """The built studio. A rebuild renames every hashed file, so the entry page is always revalidated (a
    stale copy would point at files that no longer exist) while the hashed assets never change."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if response.status_code in (200, 304):
            response.headers["Cache-Control"] = ("public, max-age=31536000, immutable"
                                                 if path.replace("\\", "/").startswith("assets/") else "no-cache")
        return response


# The studio itself on the API's own port (the desktop window opens it; see src-tauri/). Registered last, so
# every API route, /outputs and the live socket above keep precedence. Off unless ZETHUS_SERVE_STUDIO=1:
# the browser workflow (dev server + proxy) is unchanged.
if config.SERVE_STUDIO and (config.STUDIO_DIST / "index.html").is_file():
    app.mount("/", StudioFiles(directory=str(config.STUDIO_DIST), html=True), name="studio")
