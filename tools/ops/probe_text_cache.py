"""Z-185 text-cache probe (OpenCode, Lead QA): the prompt-hash staged-text cache never serves another job's text.

CPU only, no GPU, no lease, no torch. ZCode-1's section_z185_text_cache (probe_hybrid_prestage.py) proves the
cache hits, misses and switches the way it was designed. Its encoder returns the same arrays whatever the
prompt is, so it cannot tell a hit that serves the RIGHT bytes from one that serves another job's. This probe
uses an encoder whose output is a function of what the real one reads (the prompt with its camera move for the
positive, the negative for the negative; for H3 the prompt and the conditioning frames), and holds the cache to
the one property that matters:

    whatever the cache already holds, the text a job is staged with is exactly what the encoder would have
    produced for that job - and a hit changes nothing else (the H3 noise tape is still the job's own seed's).

  A. the key (the real `_text_cache_key`) - 16 hex, deterministic; family / prompt / negative / camera move /
     layout version / conditioning content, order and count each change it; no two distinct inputs share one
     (every (family, prompt, negative, camera) tuple over a "|"-bearing alphabet gets its own key); a prompt
     the UTF-8 codec cannot encode (a lone surrogate from a broken paste) still keys instead of failing the job
  B. the entry (the real `_text_cache_load` / `_text_cache_commit` / `_link_or_copy` on a temp tree) - miss,
     commit, round trip, survives the staging dir's removal, the negative is optional, every partial or stale
     entry is a miss, a commit that cannot write never raises, the env switch, and the link semantics (a hit
     replaces a staging file's link, it never writes through it; a sharing violation is retried)
  C. the property end to end (the real `hybrid_prestage` + a content-derived LTX encoder) - a seed sweep hits and
     is staged the right bytes with a receipt that describes them; a changed prompt / negative / camera misses; the
     two pairs that shared a key under a "|" join each get their own text; a seeded sequence drawn from a pool
     built to collide is staged right every time and encodes exactly once per distinct input; a damaged entry is
     rewritten by the next miss and hit by the one after; the off switch encodes every time and writes nothing;
     the guidance-1.0 negative skip (commit 3) never leaves a job without a negative it needs
     Z-524: since 143f9527 (Z-197, plan v4 section 5.3 C1 part 3) the LTX route never encodes, stages or keys a
     negative, at any cfg (`ltx_route` in `hybrid_prestage`). Section C holds the property under that rule: the
     encoder is asked for no negative, no negative is staged or cached, a changed negative is a hit, and a changed
     prompt or camera move is not. Section C2 (C15-C21) holds what a cache must never serve across a NEGATIVE on a
     family that still reads one (wan 2.2, guide 3.5), with the same checks the LTX section had before the rule
  D. H3 end to end (the real `h3_prestage`) - context and tags hit across a seed change, and the noise tape of
     the hit job is its own seed's (never the first job's); a changed conditioning frame misses
  E. observations (never failures) - gaps that are design choices until the owner says otherwise, each measured

Run:  python tools/ops/probe_text_cache.py
Exit: 0 pass; 1 fail. Receipt: outputs/receipts/<stamp>_text_cache.json (the tree it judged is in it).
Scratch: Temp/qa_text_cache/<run> (removed on exit; never C:). The probe judges the tree it lives in; to judge a
commit rather than a shared working tree, run the copy inside a `git archive` of that commit.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

RECEIPTS = ROOT / "outputs" / "receipts"
SCRATCH = ROOT / "Temp" / "qa_text_cache" / f"run{os.getpid()}_{int(time.time())}"
RESULTS: list[dict] = []
NOTES: list[dict] = []

# the files this probe reads: a dirty one is somebody's in-flight edit, and the receipt says so
READS = [
    "backend/app/engine/engine_bridge.py",
    "backend/app/engine/h3_hybrid.py",
    "backend/app/engine/ipc/staging.py",
]
LTX_MODEL = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"       # -> family ltx25_distilled
LTX_FAMILY = "ltx25_distilled"
H3_MODEL = "MiniMax-H3-FL2VA_int8_convrot"                             # -> family h3_fl2va
WAN_MODEL = "wan2.2_image2video_14B_high_quanto_mbf16_int8"           # -> family wan22 (guide 3.5: reads a negative)
WAN_FAMILY = "wan22"


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def note(name: str, detail: str) -> None:
    NOTES.append({"note": name, "detail": detail})
    print(f"[NOTE] {name} - {detail}", flush=True)


def tree_state() -> dict:
    snapshot = ROOT / ".rev"
    if snapshot.exists():
        return {"rev": snapshot.read_text(encoding="utf-8").strip(), "kind": "clean git-archive snapshot", "dirty": []}
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *READS], cwd=ROOT, capture_output=True,
                               text=True, timeout=30).stdout.splitlines()
        return {"rev": rev, "kind": "shared working tree", "dirty": [line.strip() for line in dirty]}
    except Exception as exc:                                   # noqa: BLE001 - a receipt field, not a gate
        return {"rev": "unknown", "kind": f"git unavailable ({type(exc).__name__})", "dirty": []}


def retry(fn, tries: int = 6):
    """A freshly written file can sit in a scanner's exclusive-open window on Windows; the probe's own reads
    retry it the way the code under test does, so a flaky read never decides a verdict."""
    for attempt in range(tries):
        try:
            return fn()
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    return fn()


def holds(fn) -> tuple[bool, str]:
    """Evaluate a condition that indexes into what a broken cache hands back: an exception is a failed check
    with its reason, never an aborted probe (a crash would hide every check after it)."""
    try:
        return bool(fn()), ""
    except Exception as exc:                                    # noqa: BLE001 - the verdict is the exception
        return False, f"{type(exc).__name__}: {exc}"


def attempt(fn):
    """(result, None) or (None, 'ExcType: message') - for a loop step that a damaged entry may make raise."""
    try:
        return fn(), None
    except Exception as exc:                                    # noqa: BLE001 - the verdict is the exception
        return None, f"{type(exc).__name__}: {exc}"


def fresh_root(tag: str) -> Path:
    root = SCRATCH / tag
    root.mkdir(parents=True, exist_ok=True)
    return root


# --- stand-in encoders: their output is a function of what the real encoder reads -----------------------------
def _rng(*parts) -> "np.random.Generator":
    digest = hashlib.sha256(json.dumps(list(parts)).encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def ltx_positive(eb, job: dict) -> "np.ndarray":
    text = eb.camera_motion_prompt(job.get("prompt") or "", job.get("camera_motion"))
    return _rng("ltx-positive", text).standard_normal((1, 4, 8)).astype("<f4")


def ltx_negative(negative: str) -> "np.ndarray":
    return _rng("ltx-negative", negative).standard_normal((1, 4, 8)).astype("<f4")


class LtxEncoder:
    """What the pre-stage's `encode` hook is handed is recorded: `seen[i]["negative"]` is the negative the
    pipeline asked the encoder to encode (commit 3: empty at guidance 1.0)."""

    def __init__(self, eb, family: str = LTX_FAMILY) -> None:
        self.eb = eb
        self.family = family
        self.seen: list[dict] = []

    @property
    def calls(self) -> int:
        return len(self.seen)

    def __call__(self, job: dict, note=None) -> dict:
        negative = job.get("negative_prompt") or ""
        self.seen.append({"job_id": job.get("job_id"), "negative": negative})
        out = {"text_hidden_states": ltx_positive(self.eb, job), "text_attention_mask": np.ones((4,), "<f4"),
               "prompt": job.get("prompt"), "family": self.family}
        if negative:
            out["negative_text_hidden_states"] = ltx_negative(negative)
            out["negative_text_attention_mask"] = np.ones((4,), "<f4")
        return out


def run_ltx(eb, root: Path, enc: LtxEncoder, job_id: str, prompt: str, negative: str = "", camera: str = "",
            cfg=3.5, seed: int = 0, steps: int = 8, resolution: str = "640x384", model: str = LTX_MODEL):
    job = {"job_id": job_id, "model_id": model, "prompt": prompt, "negative_prompt": negative,
           "camera_motion": camera, "seed": seed, "steps": steps, "resolution": resolution}
    if cfg is not None:
        job["cfg"] = cfg
    staged = eb.hybrid_prestage(job, emit=None, encode=enc, flush=lambda note=None: {}, staging_root=root)
    return job, staged


def staged_ltx(staged: dict):
    from app.engine.ipc import staging
    positive = retry(lambda: staging.read_safetensors(staged["text_hidden_states_path"]))["hidden_states"]
    negative_path = staged.get("negative_text_hidden_states_path")
    negative = (retry(lambda: staging.read_safetensors(negative_path))["hidden_states"] if negative_path else None)
    return positive, negative


def own_text(eb, job: dict, staged: dict, *, negative: bool) -> bool:
    """The staged text is exactly what the encoder produces for this job (the negative, when it is wanted).
    A file the pre-stage promised and the disk does not have is not this job's text either."""
    try:
        positive, staged_negative = staged_ltx(staged)
        ok = np.array_equal(positive, ltx_positive(eb, job))
        if negative:
            ok = ok and staged_negative is not None and np.array_equal(
                staged_negative, ltx_negative(job.get("negative_prompt") or ""))
        else:
            ok = ok and staged_negative is None
        return bool(ok)
    except Exception:                                           # noqa: BLE001 - unreadable staging is a mismatch
        return False


def hit_of(staged: dict) -> bool:
    return bool(staged["staging"]["text_cache"]["hit"])


def key_of(staged: dict) -> str:
    return staged["staging"]["text_cache"]["key"]


# --- A. the key ------------------------------------------------------------------------------------------------
def section_key(eb) -> None:
    print("\n# A. the key")
    key = eb._text_cache_key
    base = key("fam", "a prompt", "a negative", "zoom_in")
    check("A1 the key is 16 lowercase hex characters and does not change between calls",
          bool(re.fullmatch(r"[0-9a-f]{16}", base)) and base == key("fam", "a prompt", "a negative", "zoom_in"), base)

    frame = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    other = frame.copy()
    other[0, 0, 0] ^= 1
    version = eb.TEXT_CACHE_VERSION
    try:
        eb.TEXT_CACHE_VERSION = version + "-qa"
        versioned = key("fam", "a prompt", "a negative", "zoom_in")
    finally:
        eb.TEXT_CACHE_VERSION = version
    moves = {
        "family": key("fam2", "a prompt", "a negative", "zoom_in"),
        "prompt": key("fam", "a prompt!", "a negative", "zoom_in"),
        "negative": key("fam", "a prompt", "a negative!", "zoom_in"),
        "camera move": key("fam", "a prompt", "a negative", "zoom_out"),
        "layout version": versioned,
        "a conditioning frame": key("fam", "a prompt", "a negative", "zoom_in", [frame]),
    }
    moves["one pixel of it"] = key("fam", "a prompt", "a negative", "zoom_in", [other])
    moves["frame order"] = key("fam", "a prompt", "a negative", "zoom_in", [frame, other])
    reordered = key("fam", "a prompt", "a negative", "zoom_in", [other, frame])
    moves["frame count"] = key("fam", "a prompt", "a negative", "zoom_in", [frame, frame])
    check("A2 each input the staged text depends on changes the key",
          all(value != base for value in moves.values())
          and moves["a conditioning frame"] != moves["one pixel of it"]
          and moves["frame order"] != reordered,
          ", ".join(name for name, value in moves.items() if value == base) or "all 9 moves differ")
    check("A2b equal frame content under a different array object is the same key",
          key("fam", "p", "n", "", [frame]) == key("fam", "p", "n", "", [frame.copy()]))

    alphabet = ["", "a", "|", "a|", "|a", "a|a", "||"]
    seen: dict[str, tuple] = {}
    clashes: list[tuple] = []
    for prompt, negative, camera in itertools.product(alphabet, repeat=3):
        value = key("fam", prompt, negative, camera)
        if value in seen:
            clashes.append((seen[value], (prompt, negative, camera)))
        else:
            seen[value] = (prompt, negative, camera)
    check("A3 no two distinct (prompt, negative, camera) triples over a \"|\" alphabet share a key "
          f"({len(alphabet) ** 3} triples)", not clashes,
          f"{len(clashes)} clash(es), first {clashes[:2]}" if clashes else "0 clashes")
    seen_f: dict[str, tuple] = {}
    clashes_f: list[tuple] = []
    short = ["", "a", "|", "a|"]
    for family, prompt, negative, camera in itertools.product(short, repeat=4):
        value = key(family, prompt, negative, camera)
        if value in seen_f:
            clashes_f.append((seen_f[value], (family, prompt, negative, camera)))
        else:
            seen_f[value] = (family, prompt, negative, camera)
    check("A3b the family is a field of its own too (every (family, prompt, negative, camera) over a shorter "
          f"alphabet: {len(short) ** 4} tuples)", not clashes_f,
          f"{len(clashes_f)} clash(es), first {clashes_f[:2]}" if clashes_f else "0 clashes")
    check("A4 the two pairs the unescaped join confused are four different keys",
          len({key("fam", "a|b", "c"), key("fam", "a", "b|c"), key("fam", "a|b|c", ""),
               key("fam", "a", "b", "c")}) == 4)
    awkward = ['"quoted"', "back\\slash", "caf\u00e9", "line\nbreak", "tab\there", "\U0001f600", "nul\x00byte"]
    check("A5 quotes, backslashes, accents, control characters and emoji key without clashing",
          len({key("fam", text, "") for text in awkward}) == len(awkward))
    try:
        broken = key("fam", "half a pair \ud83d here", "", "")
        check("A6 a prompt the UTF-8 codec cannot encode (a lone surrogate) still keys - it must not fail the job",
              bool(re.fullmatch(r"[0-9a-f]{16}", broken)), broken)
    except Exception as exc:                                    # noqa: BLE001 - the verdict is the exception
        check("A6 a prompt the UTF-8 codec cannot encode (a lone surrogate) still keys - it must not fail the job",
              False, f"{type(exc).__name__}: {exc}")


# --- B. the entry ----------------------------------------------------------------------------------------------
def make_staged(root: Path, tag: str, arrays: dict) -> tuple[Path, dict]:
    from app.engine.ipc import staging
    directory = root / tag
    files: dict = {}
    for name, array in arrays.items():
        written = staging.write_safetensors(directory / f"{name}.safetensors", {"hidden_states": array})
        files[name] = {"shape": list(array.shape), "sha256": written["sha256"], "bytes": written["bytes"],
                       "path": written["path"]}
    return directory, files


def section_entry(eb) -> None:
    print("\n# B. the entry")
    root = fresh_root("entry")
    positive = np.arange(32, dtype="<f4").reshape(1, 4, 8)
    negative = -positive
    required = ("text_hidden_states",)
    optional = ("negative_text_hidden_states",)
    names = {"text_hidden_states": positive, "negative_text_hidden_states": negative}

    cache = eb._text_cache_dir(root, "fam", "entry1")
    check("B1 an entry that was never written is a miss",
          eb._text_cache_load(cache, root / "job0", required, optional) is None)
    src, files = make_staged(root, "src1", names)
    eb._text_cache_commit(cache, src, files)
    meta = json.loads(retry(lambda: (cache / "meta.json").read_text(encoding="utf-8")))
    check("B2 a commit leaves the files and a meta.json that names this layout version and no job paths",
          all((cache / f"{n}.safetensors").is_file() for n in names) and meta.get("version") == eb.TEXT_CACHE_VERSION
          and set(meta.get("files", {})) == set(names)
          and not any("path" in entry for entry in meta["files"].values()), json.dumps(meta)[:120])
    dst = root / "job1"
    hit = eb._text_cache_load(cache, dst, required, optional)
    ok, why = holds(lambda: hit is not None and set(hit) == set(names)
                    and all(Path(hit[n]["path"]) == dst / f"{n}.safetensors" for n in names)
                    and all(retry(lambda n=n: Path(hit[n]["path"]).read_bytes())
                            == retry(lambda n=n: Path(files[n]["path"]).read_bytes()) for n in names)
                    and all(hit[n]["sha256"] == files[n]["sha256"] and hit[n]["bytes"] == files[n]["bytes"]
                            for n in names))
    check("B3 a load links every file into the job's staging dir with the recorded digests and the job's own path",
          ok, why or ("" if hit is None else f"returned {sorted(hit)}"))
    shutil.rmtree(src, ignore_errors=True)
    shutil.rmtree(dst, ignore_errors=True)
    again = eb._text_cache_load(cache, root / "job2", required, optional)
    ok, why = holds(lambda: again is not None
                    and all(hashlib.sha256(retry(lambda n=n: Path(again[n]["path"]).read_bytes())).hexdigest()
                            == files[n]["sha256"] for n in names))
    check("B4 the entry survives the removal of the staging dirs it was made from and loaded into", ok, why)

    only = eb._text_cache_dir(root, "fam", "entry_required_only")
    src2, files2 = make_staged(root, "src2", {"text_hidden_states": positive})
    eb._text_cache_commit(only, src2, files2)
    plain = eb._text_cache_load(only, root / "job3", required, optional)
    ok, why = holds(lambda: plain is not None and set(plain) == {"text_hidden_states"} and set(again) == set(names))
    check("B5 the negative is optional: an entry without one is still a hit, and one with it returns it", ok,
          why or ("" if again is None else f"with: {sorted(again)}; without: {sorted(plain or {})}"))

    def damaged(tag: str, damage) -> dict | None:
        entry = eb._text_cache_dir(root, "fam", f"damage_{tag}")
        source, receipts = make_staged(root, f"src_{tag}", names)
        eb._text_cache_commit(entry, source, receipts)
        damage(entry)
        return eb._text_cache_load(entry, root / f"job_{tag}", required, optional)

    def stale_meta(entry: Path) -> None:
        body = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
        body["version"] = "0-stale"
        (entry / "meta.json").write_text(json.dumps(body), encoding="utf-8")

    def without_required_name(entry: Path) -> None:
        body = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
        body["files"].pop("text_hidden_states")
        (entry / "meta.json").write_text(json.dumps(body), encoding="utf-8")

    cases = {
        "no meta.json": lambda entry: (entry / "meta.json").unlink(),
        "meta.json is cut off": lambda entry: (entry / "meta.json").write_text('{"version": "2", "fi', encoding="utf-8"),
        "meta.json is empty": lambda entry: (entry / "meta.json").write_text("", encoding="utf-8"),
        "the required file is gone": lambda entry: (entry / "text_hidden_states.safetensors").unlink(),
        "an optional file the meta lists is gone": lambda entry: (entry / "negative_text_hidden_states.safetensors").unlink(),
        "the layout version is another one": stale_meta,
        "the meta lacks the required name": without_required_name,
    }
    outcomes = {tag: damaged(re.sub(r"\W+", "_", tag), damage) for tag, damage in cases.items()}
    check("B6 every partial or stale entry is a miss (a partial entry never serves half a text)",
          all(value is None for value in outcomes.values()),
          ", ".join(tag for tag, value in outcomes.items() if value is not None) or f"{len(cases)} damage cases, all misses")

    blocker = root / "not_a_directory"
    blocker.write_text("a file where the cache wants a directory", encoding="utf-8")
    src3, files3 = make_staged(root, "src3", names)
    try:
        eb._text_cache_commit(blocker / "entry", src3, files3)
        raised = None
    except Exception as exc:                                    # noqa: BLE001 - the verdict is the exception
        raised = f"{type(exc).__name__}: {exc}"
    check("B7 a commit that cannot write is silent (a cache that cannot be written is a miss, never a failed job)",
          raised is None and blocker.read_text(encoding="utf-8").startswith("a file"), raised or "")

    original = os.environ.get("ZETHUS_TEXT_CACHE")
    try:
        verdicts: dict = {}
        for value in (None, "", "1", "on", "yes", "off", "OFF", " off ", "0", "false", "False"):
            if value is None:
                os.environ.pop("ZETHUS_TEXT_CACHE", None)
            else:
                os.environ["ZETHUS_TEXT_CACHE"] = value
            verdicts[value] = eb._text_cache_enabled()
    finally:
        if original is None:
            os.environ.pop("ZETHUS_TEXT_CACHE", None)
        else:
            os.environ["ZETHUS_TEXT_CACHE"] = original
    check("B8 ZETHUS_TEXT_CACHE: unset / empty / 1 / on / yes keep it on; off / OFF / ' off ' / 0 / false switch it off",
          all(verdicts[v] for v in (None, "", "1", "on", "yes"))
          and not any(verdicts[v] for v in ("off", "OFF", " off ", "0", "false", "False")), json.dumps(verdicts))

    # the link helper: hard link when it can, replace (never write through) when the target exists
    one = root / "link_src.bin"
    one.write_bytes(b"source bytes")
    target = root / "link_dst.bin"
    eb._link_or_copy(one, target)
    check("B9 a fresh target is a hard link of the source (instant; the cache and the job share the bytes)",
          retry(lambda: os.path.samefile(one, target)) and target.read_bytes() == b"source bytes")
    victim = root / "victim.bin"
    victim.write_bytes(b"another entry's bytes")
    twin = root / "victim_twin.bin"
    os.link(victim, twin)
    eb._link_or_copy(one, victim)
    check("B10 an existing target is replaced, not written through: the other link to it keeps its bytes",
          victim.read_bytes() == b"source bytes" and twin.read_bytes() == b"another entry's bytes",
          f"target={victim.read_bytes()!r} twin={twin.read_bytes()!r}")
    same = root / "same_inode.bin"
    same.write_bytes(b"identical inode")
    mate = root / "same_inode_mate.bin"
    os.link(same, mate)
    try:
        eb._link_or_copy(same, mate)
        survived = mate.read_bytes() == b"identical inode" and same.read_bytes() == b"identical inode"
        detail = ""
    except Exception as exc:                                    # noqa: BLE001 - the verdict is the exception
        survived, detail = False, f"{type(exc).__name__}: {exc}"
    check("B11 linking a file onto its own other name neither raises nor loses the bytes", survived, detail)

    real_link = os.link
    attempts = {"n": 0}

    def flaky(src_path, dst_path, *args, **kwargs):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        return real_link(src_path, dst_path, *args, **kwargs)

    retried = root / "retried.bin"
    os.link = flaky
    try:
        eb._link_or_copy(one, retried)
        done = retried.read_bytes() == b"source bytes"
    except Exception as exc:                                    # noqa: BLE001 - the verdict is the exception
        done = False
        print(f"      retry run raised {type(exc).__name__}: {exc}")
    finally:
        os.link = real_link
    check("B12 a sharing violation on the link is retried (losing that race would cost a pointless re-encode)",
          done and attempts["n"] >= 3, f"{attempts['n']} link attempt(s)")

    def never(src_path, dst_path, *args, **kwargs):
        raise PermissionError(32, "sharing violation")

    copied = root / "copied.bin"
    os.link = never
    try:
        eb._link_or_copy(one, copied)
        fell_back = copied.read_bytes() == b"source bytes" and not os.path.samefile(one, copied)
    except Exception as exc:                                    # noqa: BLE001 - the verdict is the exception
        fell_back = False
        print(f"      fallback run raised {type(exc).__name__}: {exc}")
    finally:
        os.link = real_link
    check("B13 when linking never works the helper copies instead (a different volume is a slower hit, not a miss)",
          fell_back)


# --- C. end to end: LTX ----------------------------------------------------------------------------------------
def asked(enc: "LtxEncoder"):
    """The negative the pipeline last asked the encoder for (None when it has not been called)."""
    return enc.seen[-1]["negative"] if enc.seen else None


def entry_files(eb, root: Path, family: str, staged: dict) -> list[str]:
    """The names the cache entry of a staged job lists in its meta.json ([] when there is no entry)."""
    try:
        meta = json.loads(retry(lambda: (eb._text_cache_dir(root, family, key_of(staged)) / "meta.json").read_text(
            encoding="utf-8")))
        return sorted(meta.get("files", {}))
    except Exception:                                           # noqa: BLE001 - no entry is an empty list
        return []


def damage_required(entry: Path) -> None:
    (entry / "text_hidden_states.safetensors").unlink()


def damage_optional(entry: Path) -> None:
    (entry / "negative_text_hidden_states.safetensors").unlink()


def damage_meta_cut(entry: Path) -> None:
    (entry / "meta.json").write_text('{"version": "2", "fi', encoding="utf-8")


def damage_meta_gone(entry: Path) -> None:
    (entry / "meta.json").unlink()


def damage_version(entry: Path) -> None:
    body = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
    body["version"] = "0-stale"
    (entry / "meta.json").write_text(json.dumps(body), encoding="utf-8")


def heal_run(eb, tag: str, model: str, family: str, negative: str, reads_negative: bool) -> tuple[list[str], int]:
    """A damaged entry is rewritten by the next miss and hit by the one after. The optional file exists only for a
    family that reads a negative, so only that family has an 'optional file gone' shape."""
    root = fresh_root(tag)
    enc = LtxEncoder(eb, family)
    shapes = {"required file gone": damage_required, "meta.json cut off": damage_meta_cut,
              "meta.json gone": damage_meta_gone, "stale version": damage_version}
    if reads_negative:
        shapes["optional file gone"] = damage_optional
    stuck: list[str] = []
    for number, (what, damage) in enumerate(shapes.items()):
        prompt = f"heal case {number}"
        seeded, why = attempt(lambda number=number, prompt=prompt: run_ltx(
            eb, root, enc, f"{tag}_{number}_seed", prompt, negative, model=model))
        if seeded is None:
            stuck.append(f"{what}: the seed job raised {why}")
            continue
        entry = eb._text_cache_dir(root, family, key_of(seeded[1]))
        damage(entry)
        before = enc.calls
        ran, why = attempt(lambda number=number, prompt=prompt: (
            run_ltx(eb, root, enc, f"{tag}_{number}_miss", prompt, negative, model=model),
            run_ltx(eb, root, enc, f"{tag}_{number}_hit", prompt, negative, model=model)))
        if ran is None:
            stuck.append(f"{what}: the pre-stage raised {why}")
            continue
        (j_miss, s_miss), (j_hit, s_hit) = ran
        healed = (not hit_of(s_miss) and hit_of(s_hit) and enc.calls == before + 1
                  and own_text(eb, j_miss, s_miss, negative=reads_negative)
                  and own_text(eb, j_hit, s_hit, negative=reads_negative))
        if not healed:
            stuck.append(f"{what}: next miss hit={hit_of(s_miss)}, the one after hit={hit_of(s_hit)}")
    return stuck, len(shapes)


def collision_sweep(eb, tag: str, model: str, family: str, prompts: list, negatives: list, cameras: list,
                    reads_negative: bool, jobs_run: int = 70) -> tuple[list[str], int, int, int]:
    """A seeded sequence drawn from a pool built to collide: (wrong texts, hits, encoder calls, distinct inputs).
    The distinct inputs are the keys the cache is allowed to tell apart: the negative only counts for a family that
    reads one."""
    root = fresh_root(tag)
    enc = LtxEncoder(eb, family)
    rng = random.Random(185)
    distinct: set = set()
    bad: list[str] = []
    hits = 0
    for number in range(jobs_run):
        prompt, negative, camera = rng.choice(prompts), rng.choice(negatives), rng.choice(cameras)
        seed = rng.randrange(10 ** 6)
        distinct.add((prompt, negative if reads_negative else "", camera))
        ran, why = attempt(lambda number=number, prompt=prompt, negative=negative, camera=camera, seed=seed: run_ltx(
            eb, root, enc, f"{tag}_{number:03d}", prompt, negative, camera, seed=seed, model=model))
        if ran is None:
            bad.append(f"job {number}: ({prompt!r},{negative!r},{camera!r}) raised {why}")
            continue
        job, staged = ran
        hits += 1 if hit_of(staged) else 0
        if not own_text(eb, job, staged, negative=reads_negative and bool(negative)):
            bad.append(f"job {number}: ({prompt!r},{negative!r},{camera!r}) staged another text (hit={hit_of(staged)})")
    return bad, hits, enc.calls, len(distinct)


def section_property_ltx(eb) -> None:
    print("\n# C. the property end to end (LTX hybrid pre-stage: no negative is ever encoded, staged or keyed)")
    from app.engine.ipc import staging

    # C1/C2: a seed sweep hits; what the text depends on (prompt, camera move) misses; a negative is not one of them
    root = fresh_root("c1")
    enc = LtxEncoder(eb)
    j1, s1 = run_ltx(eb, root, enc, "c1_a", "a lighthouse at dusk", "blurry", "zoom_in", seed=1, steps=8)
    check("C1 a cold job encodes once, the encoder is asked for no negative, and it is staged the encoder's own text "
          "and no negative (the job asked for 'blurry' at cfg 3.5)",
          not hit_of(s1) and enc.calls == 1 and asked(enc) == "" and own_text(eb, j1, s1, negative=False),
          f"calls={enc.calls} asked for {asked(enc)!r}")
    check("C1b the cache entry it commits lists no negative file (nothing to serve a later job from)",
          entry_files(eb, root, LTX_FAMILY, s1) == ["text_hidden_states"],
          f"entry lists {entry_files(eb, root, LTX_FAMILY, s1)}")
    j2, s2 = run_ltx(eb, root, enc, "c1_b", "a lighthouse at dusk", "blurry", "zoom_in", seed=2, steps=20,
                     resolution="1280x704")
    receipt = s2["staging"]["text_hidden_states"]
    check("C2 the same text under another seed, step count and resolution is a hit that encodes nothing and "
          "stages the same bytes",
          hit_of(s2) and enc.calls == 1 and key_of(s2) == key_of(s1) and own_text(eb, j2, s2, negative=False),
          f"calls={enc.calls}")
    check("C3 the hit's receipt describes the bytes it staged (sha256 and size of the file on disk)",
          hashlib.sha256(retry(lambda: Path(s2["text_hidden_states_path"]).read_bytes())).hexdigest() == receipt["sha256"]
          and Path(s2["text_hidden_states_path"]).stat().st_size == receipt["bytes"])
    shutil.rmtree(staging.stage_dir(root, "c1_a"), ignore_errors=True)
    shutil.rmtree(staging.stage_dir(root, "c1_b"), ignore_errors=True)
    j3, s3 = run_ltx(eb, root, enc, "c1_c", "a lighthouse at dusk", "blurry", "zoom_in", seed=3)
    check("C4 the entry outlives the staging dirs of the jobs that made and used it (cleanup after a job is safe)",
          hit_of(s3) and enc.calls == 1 and own_text(eb, j3, s3, negative=False))

    # (what changes, the job, whether it must miss): the negative is read by no LTX job, so it is a hit
    moves = {
        "prompt": (dict(prompt="a lighthouse at dawn", negative="blurry", camera="zoom_in"), True),
        "camera move": (dict(prompt="a lighthouse at dusk", negative="blurry", camera="pan_left"), True),
        "negative": (dict(prompt="a lighthouse at dusk", negative="blurry, dark", camera="zoom_in"), False),
    }
    verdicts = {}
    for index, (what, (kwargs, misses)) in enumerate(moves.items()):
        before = enc.calls
        ran, why = attempt(lambda index=index, kwargs=kwargs: run_ltx(eb, root, enc, f"c2_{index}", **kwargs, seed=9))
        if ran is None:
            verdicts[what] = False
            continue
        job, staged = ran
        verdicts[what] = (hit_of(staged) != misses and enc.calls == before + (1 if misses else 0)
                          and (asked(enc) == "" if misses else True) and own_text(eb, job, staged, negative=False))
    check("C5 a changed prompt or camera move each misses and is staged its own text; a changed negative is a hit "
          "that encodes nothing and stages no negative (the LTX route never reads it)",
          all(verdicts.values()), json.dumps(verdicts))

    # C6: the pairs that shared a key under the unescaped join. The negative left the LTX key, so the fields that
    # can still be confused are the prompt and the camera move; the negative's pairs are held in C18
    enc = LtxEncoder(eb)
    pairs = [(("a|b", "zoom_in"), ("a", "zoom_in")), (("a|zoom_in", ""), ("a", "zoom_in")),
             (("|b", "pan_left"), ("", "pan_left")), (("a|b|c", "zoom_in"), ("a", "zoom_out"))]
    wrong: list[str] = []
    for number, ((p1, c1), (p2, c2)) in enumerate(pairs):
        root = fresh_root(f"c6_{number}")                     # one entry store per pair: the pairs share a job
        ran, why = attempt(lambda number=number, p1=p1, c1=c1, p2=p2, c2=c2, root=root: (
            run_ltx(eb, root, enc, f"c6_{number}a", p1, "", c1), enc.calls,
            run_ltx(eb, root, enc, f"c6_{number}b", p2, "", c2)))
        if ran is None:
            wrong.append(f"({p1!r},{c1!r}) then ({p2!r},{c2!r}): {why}")
            continue
        (first_job, first), calls_between, (second_job, second) = ran
        good = (not hit_of(second) and enc.calls == calls_between + 1 and key_of(first) != key_of(second)
                and own_text(eb, first_job, first, negative=False) and own_text(eb, second_job, second, negative=False))
        if not good:
            wrong.append(f"({p1!r},{c1!r}) then ({p2!r},{c2!r}): hit={hit_of(second)}")
    check("C6 jobs whose prompt and camera move only differ across the old separator each encode and each get their "
          f"own text ({len(pairs)} pairs)", not wrong, "; ".join(wrong) or "no wrong hit")

    # C7/C8: a seeded sequence drawn from a pool built to collide; the pool still carries negatives, to show that an
    # unread one never splits an entry
    bad, hits, calls, distinct = collision_sweep(
        eb, "c7", LTX_MODEL, LTX_FAMILY, ["a", "a|b", "|b", "a|b|c"], ["", "c", "b|c", "|c", "a|b|c"],
        ["", "zoom_in", "pan_left"], reads_negative=False)
    jobs_run = 70
    check(f"C7 a seeded sequence of {jobs_run} jobs over a pool built to collide is staged its own text every time",
          not bad and hits > 0, "; ".join(bad[:2]) or f"{hits} hits, {jobs_run - hits} misses, 0 wrong")
    check("C8 and it encodes exactly once per distinct (prompt, camera move) (fewer is a wrong hit, more is a cache "
          "that is not caching or a negative that splits an entry)",
          calls == distinct, f"{calls} encodes for {distinct} distinct (prompt, camera move) inputs")

    # C9: a damaged entry is rewritten by the next miss and hit by the one after
    stuck, shapes = heal_run(eb, "c9", LTX_MODEL, LTX_FAMILY, "blurry", reads_negative=False)
    check("C9 a damaged entry is rewritten by the next miss and hit by the one after (the docstring's \"gets rewritten\")",
          not stuck, "; ".join(stuck) or f"{shapes} damage shapes, all healed")

    # C10: the off switch
    root = fresh_root("c10")
    enc = LtxEncoder(eb)
    original = os.environ.get("ZETHUS_TEXT_CACHE")
    os.environ["ZETHUS_TEXT_CACHE"] = "off"
    try:
        ja, sa = run_ltx(eb, root, enc, "c10_a", "off switch", "n")
        jb, sb = run_ltx(eb, root, enc, "c10_b", "off switch", "n")
    finally:
        if original is None:
            os.environ.pop("ZETHUS_TEXT_CACHE", None)
        else:
            os.environ["ZETHUS_TEXT_CACHE"] = original
    check("C10 with the cache off the same job encodes every time, is staged its own text and writes no entry",
          enc.calls == 2 and not hit_of(sa) and not hit_of(sb) and own_text(eb, ja, sa, negative=False)
          and own_text(eb, jb, sb, negative=False) and not (root / "Temp" / "ipc_text_cache").exists(),
          f"calls={enc.calls}")

    # C11-C14: the negative is never handed to the LTX encoder, at guidance 1.0 or at 3.5
    root = fresh_root("c11")
    enc = LtxEncoder(eb)
    ja, sa = run_ltx(eb, root, enc, "c11_a", "g prompt", "blur", cfg=None)
    check("C11 at the family's guidance 1.0 the encoder is not asked for the negative and none is staged",
          asked(enc) == "" and own_text(eb, ja, sa, negative=False), f"asked for {asked(enc)!r}")
    before = enc.calls
    jb, sb = run_ltx(eb, root, enc, "c11_b", "g prompt", "blur", cfg=3.5)
    check("C12 the same text at cfg 3.5 is a hit on the entry guidance 1.0 made: the LTX route stages no negative "
          "whatever the cfg, so nothing is encoded and no negative appears",
          hit_of(sb) and enc.calls == before and own_text(eb, jb, sb, negative=False), f"hit={hit_of(sb)}")
    jb2, sb2 = run_ltx(eb, root, enc, "c11_b2", "g prompt two", "blur", cfg=3.5)
    check("C12b a new text at cfg 3.5 is encoded once and the encoder is NOT handed the negative; none is staged",
          not hit_of(sb2) and enc.calls == before + 1 and asked(enc) == "" and own_text(eb, jb2, sb2, negative=False),
          f"hit={hit_of(sb2)} asked for {asked(enc)!r}")
    before = enc.calls
    jc, sc = run_ltx(eb, root, enc, "c11_c", "g prompt", "a different unread negative", cfg=None)
    check("C13 two guidance-1.0 jobs that differ only in an unread negative share one entry (the saving commit 3 is for)",
          hit_of(sc) and enc.calls == before and own_text(eb, jc, sc, negative=False), f"hit={hit_of(sc)}")
    before = enc.calls
    jd, sd = run_ltx(eb, root, enc, "c11_d", "g prompt", "", cfg=3.5)
    check("C14 an empty negative at guidance 3.5 is served by the entry that has none (nothing to encode, nothing missing)",
          hit_of(sd) and enc.calls == before and own_text(eb, jd, sd, negative=False), f"hit={hit_of(sd)}")


# --- C2. end to end: a family that reads a negative -----------------------------------------------------------
def section_negative_family(eb) -> None:
    """Before 143f9527 the LTX section held these checks. The rule moved them to a family whose guide is above 1.0
    (wan 2.2, 3.5), where the negative is encoded, staged and keyed, and a cache that served another negative's text
    would change what the job is told to avoid."""
    print("\n# C2. a family that reads a negative (wan 2.2, guide 3.5): the negative rides the key")
    from app.engine.ipc import staging

    root = fresh_root("w1")
    enc = LtxEncoder(eb, WAN_FAMILY)
    j1, s1 = run_ltx(eb, root, enc, "w1_a", "a harbour at night", "blurry", "zoom_in", seed=1, model=WAN_MODEL)
    check("C15 a cold job at guidance 3.5 encodes once, the encoder is asked for the negative, and it is staged the "
          "encoder's own text and its own negative",
          not hit_of(s1) and enc.calls == 1 and asked(enc) == "blurry" and own_text(eb, j1, s1, negative=True),
          f"calls={enc.calls} asked for {asked(enc)!r}")
    check("C15b the cache entry it commits lists the negative file",
          entry_files(eb, root, WAN_FAMILY, s1) == ["negative_text_hidden_states", "text_hidden_states"],
          f"entry lists {entry_files(eb, root, WAN_FAMILY, s1)}")
    j2, s2 = run_ltx(eb, root, enc, "w1_b", "a harbour at night", "blurry", "zoom_in", seed=2, steps=20,
                     resolution="1280x704", model=WAN_MODEL)
    check("C16 the same text and negative under another seed is a hit that encodes nothing and stages the same two files",
          hit_of(s2) and enc.calls == 1 and key_of(s2) == key_of(s1) and own_text(eb, j2, s2, negative=True),
          f"calls={enc.calls}")
    shutil.rmtree(staging.stage_dir(root, "w1_a"), ignore_errors=True)
    shutil.rmtree(staging.stage_dir(root, "w1_b"), ignore_errors=True)

    moves = {
        "prompt": dict(prompt="a harbour at dawn", negative="blurry", camera="zoom_in"),
        "negative": dict(prompt="a harbour at night", negative="blurry, dark", camera="zoom_in"),
        "camera move": dict(prompt="a harbour at night", negative="blurry", camera="pan_left"),
    }
    verdicts = {}
    for index, (what, kwargs) in enumerate(moves.items()):
        before = enc.calls
        ran, why = attempt(lambda index=index, kwargs=kwargs: run_ltx(eb, root, enc, f"w2_{index}", **kwargs, seed=9,
                                                                      model=WAN_MODEL))
        if ran is None:
            verdicts[what] = False
            continue
        job, staged = ran
        verdicts[what] = (not hit_of(staged) and enc.calls == before + 1
                          and asked(enc) == kwargs["negative"] and own_text(eb, job, staged, negative=True))
    check("C17 a changed prompt, negative or camera move each misses and is staged its own text and negative",
          all(verdicts.values()), json.dumps(verdicts))

    root = fresh_root("w3")
    enc = LtxEncoder(eb, WAN_FAMILY)
    pairs = [(("a|b", "c"), ("a", "b|c")), (("|n", "m"), ("", "n|m")), (("a|b|c", "d"), ("a", "b|c|d"))]
    wrong: list[str] = []
    for number, ((p1, n1), (p2, n2)) in enumerate(pairs):
        ran, why = attempt(lambda number=number, p1=p1, n1=n1, p2=p2, n2=n2: (
            run_ltx(eb, root, enc, f"w3_{number}a", p1, n1, model=WAN_MODEL), enc.calls,
            run_ltx(eb, root, enc, f"w3_{number}b", p2, n2, model=WAN_MODEL)))
        if ran is None:
            wrong.append(f"({p1!r},{n1!r}) then ({p2!r},{n2!r}): {why}")
            continue
        (first_job, first), calls_between, (second_job, second) = ran
        good = (not hit_of(second) and enc.calls == calls_between + 1 and key_of(first) != key_of(second)
                and own_text(eb, first_job, first, negative=bool(n1)) and own_text(eb, second_job, second, negative=bool(n2)))
        if not good:
            wrong.append(f"({p1!r},{n1!r}) then ({p2!r},{n2!r}): hit={hit_of(second)}")
    check("C18 jobs whose texts only differ across the old separator each encode and each get their own text "
          f"({len(pairs)} (prompt, negative) pairs)", not wrong, "; ".join(wrong) or "no wrong hit")

    bad, hits, calls, distinct = collision_sweep(
        eb, "w4", WAN_MODEL, WAN_FAMILY, ["a", "a|b", "|b", "a|b|c"], ["", "c", "b|c", "|c", "a|b|c"], ["", "zoom_in"],
        reads_negative=True)
    jobs_run = 70
    check(f"C19 a seeded sequence of {jobs_run} jobs over a pool built to collide is staged its own text and negative "
          "every time", not bad and hits > 0, "; ".join(bad[:2]) or f"{hits} hits, {jobs_run - hits} misses, 0 wrong")
    check("C19b and it encodes exactly once per distinct (prompt, negative, camera move)",
          calls == distinct, f"{calls} encodes for {distinct} distinct inputs")

    root = fresh_root("w5")
    enc = LtxEncoder(eb, WAN_FAMILY)
    ja, sa = run_ltx(eb, root, enc, "w5_a", "g prompt", "blur", cfg=1.0, model=WAN_MODEL)
    check("C20 at guidance 1.0 the encoder is not asked for the negative and none is staged",
          asked(enc) == "" and own_text(eb, ja, sa, negative=False), f"asked for {asked(enc)!r}")
    before = enc.calls
    jb, sb = run_ltx(eb, root, enc, "w5_b", "g prompt", "blur", cfg=3.5, model=WAN_MODEL)
    check("C20b the same text at guidance 3.5 misses (it needs a negative), the encoder is asked for it, and it is staged",
          not hit_of(sb) and enc.calls == before + 1 and asked(enc) == "blur" and own_text(eb, jb, sb, negative=True),
          f"hit={hit_of(sb)} asked for {asked(enc)!r}")

    stuck, shapes = heal_run(eb, "w6", WAN_MODEL, WAN_FAMILY, "blurry", reads_negative=True)
    check("C21 a damaged entry (the optional negative file included) is rewritten by the next miss and hit by the one after",
          not stuck, "; ".join(stuck) or f"{shapes} damage shapes, all healed")


# --- D. end to end: H3 ----------------------------------------------------------------------------------------
def section_h3(eb) -> None:
    print("\n# D. the H3 pre-stage (context and tags cached, the noise tape never)")
    from app.engine import h3_hybrid
    from app.engine.ipc import staging

    root = fresh_root("d_h3")
    encodes: list[str] = []
    draws: list[int] = []

    def encode(job, note=None, items=()):
        frames = [hashlib.sha256(np.ascontiguousarray(item["frames"]).tobytes()).hexdigest() for item in items]
        encodes.append(job.get("prompt") or "")
        rng = _rng("h3", job.get("prompt") or "", frames)
        return {"context": rng.integers(0, 65535, (1, 6, 8), dtype=np.uint16),
                "token_tags": rng.integers(0, 100, (1, 6), dtype=np.int64),
                "prompt": job.get("prompt"), "family": "h3_fl2va"}

    def expected_context(prompt: str, presentation) -> "np.ndarray":
        frame = hashlib.sha256(np.ascontiguousarray(presentation).tobytes()).hexdigest()
        return _rng("h3", prompt, [frame]).integers(0, 65535, (1, 6, 8), dtype=np.uint16)

    def draw(seed, geometry, shapes=None):
        draws.append(int(seed))
        return {"video_noise": np.full((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]),
                                       (int(seed) % 997) / 997.0, dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": []}

    def flush(note=None, policy="full"):
        return {"policy": policy, "pipelines_released": 0, "pipelines_demoted": 0, "pipelines_skipped": 0,
                "gc_collected": True, "cache_emptied": False}

    def conditions(presentation):
        return [{"anchor": "first", "latent": np.zeros((1, 24, 1, 30, 52), "<f4"), "shape": (1, 24, 1, 30, 52),
                 "timestep": h3_hybrid.VISUAL_COND_TIMESTEP, "presentation": presentation}]

    def run(job_id: str, prompt: str, seed: int, presentation, camera_motion: str = ""):
        job = {"job_id": job_id, "model_id": H3_MODEL, "prompt": prompt, "resolution": "832x480", "frames": 22,
               "steps": 8, "seed": seed, "camera_motion": camera_motion}
        staged = h3_hybrid.h3_prestage(job, emit=None, encode=encode, draw=draw, flush=flush,
                                       conditions=conditions(presentation), staging_root=root)
        context = retry(lambda: staging.read_safetensors(staged["text_hidden_states_path"]))["hidden_states"]
        video = retry(lambda: staging.read_safetensors(staged["initial_video_noise_path"]))["video_noise"]
        return staged, context, video

    dark = np.zeros((1, 30, 52, 3), dtype="<f4")
    light = np.ones((1, 30, 52, 3), dtype="<f4")
    s1, context1, video1 = run("d_h3_a", "a lantern festival", 11, dark)
    s2, context2, video2 = run("d_h3_b", "a lantern festival", 22, dark)
    check("D1 a cold H3 job encodes once and stages the encoder's context",
          not hit_of(s1) and len(encodes) == 1 and np.array_equal(context1, expected_context("a lantern festival", dark)))
    check("D2 the same prompt and frame under another seed hits, encodes nothing, and stages the same context and tags",
          hit_of(s2) and len(encodes) == 1 and np.array_equal(context2, context1)
          and key_of(s2) == key_of(s1) and s2["text_token_tags_path"].endswith("text_token_tags.safetensors"))
    check("D3 the noise tape is drawn again on a hit, for the hit job's own seed (never the first job's)",
          draws == [11, 22] and np.all(video1 == np.float32((11 % 997) / 997.0))
          and np.all(video2 == np.float32((22 % 997) / 997.0))
          and not np.array_equal(video1, video2), f"draws={draws}")
    s3, context3, _ = run("d_h3_c", "a lantern festival", 33, light)
    check("D4 a changed conditioning frame misses and is staged the context the encoder gives for that frame",
          not hit_of(s3) and len(encodes) == 2 and np.array_equal(context3, expected_context("a lantern festival", light))
          and not np.array_equal(context3, context1), f"encodes={len(encodes)}")
    s4, context4, _ = run("d_h3_d", "a lantern parade", 11, dark)
    check("D5 a changed prompt misses and is staged its own context",
          not hit_of(s4) and len(encodes) == 3 and np.array_equal(context4, expected_context("a lantern parade", dark)))
    s5, _context5, _ = run("d_h3_e", "a lantern festival", 44, dark)
    check("D6 after the other prompts and frames, the first entry still serves its own context",
          hit_of(s5) and len(encodes) == 3 and key_of(s5) == key_of(s1)
          and np.array_equal(retry(lambda: staging.read_safetensors(s5["text_hidden_states_path"]))["hidden_states"],
                             context1))
    s6, context6, _ = run("d_h3_f", "a lantern festival", 11, dark, "pan_left")
    check("D7 a changed camera move on H3 misses and encodes its own context (key carries camera move)",
          not hit_of(s6) and len(encodes) == 4 and key_of(s6) != key_of(s1))
    s7, context7, _ = run("d_h3_g", "a lantern festival", 55, dark, "pan_left")
    check("D8 the same camera move on H3 hits and reuses the staged text",
          hit_of(s7) and len(encodes) == 4 and key_of(s7) == key_of(s6)
          and np.array_equal(context7, context6))


# --- E. observations -------------------------------------------------------------------------------------------
def section_observations(eb) -> None:
    print("\n# E. observations (never failures)")
    from app.engine.ipc import staging

    # E1: a hit trusts the entry - no size or digest check
    root = fresh_root("e1")
    enc = LtxEncoder(eb)
    j1, s1 = run_ltx(eb, root, enc, "e1_a", "trust but verify", "n")
    entry = eb._text_cache_dir(root, LTX_FAMILY, key_of(s1)) / "text_hidden_states.safetensors"
    size = entry.stat().st_size
    with open(entry, "r+b") as handle:
        handle.truncate(size - 1)
    j2, s2 = run_ltx(eb, root, enc, "e1_b", "trust but verify", "n")
    try:
        staging.read_safetensors_header(s2["text_hidden_states_path"])
        readable = True
    except ValueError:
        readable = False
    note("E1 a hit does not check what it links",
         f"an entry cut by one byte still hits (hit={hit_of(s2)}); the receipt says {s2['staging']['text_hidden_states']['bytes']}"
         f" bytes, the staged file has {Path(s2['text_hidden_states_path']).stat().st_size}, and its header "
         f"{'parses' if readable else 'is refused by the staging reader'}; nothing evicts the entry, so every later "
         "job for that text meets the same file until someone deletes it. A stat().st_size == recorded bytes test "
         "before linking is free, a sha256 is cheap next to an encode.")

    # E2: the entry directory grows without bound
    source = Path(eb.__file__).read_text(encoding="utf-8")
    start = source.index("def _text_cache_dir")
    end = source.index("def _effective_guidance")
    region = source[start:end]
    words = sorted({m.group(0).lower() for m in re.finditer(
        r"\b(evict\w*|prune\w*|max_bytes|max_entries|ttl|lru|rmtree)\b", region, re.I)})
    note("E2 the cache has no bound",
         ("none of evict / prune / max_bytes / max_entries / ttl / lru / rmtree appears in the cache functions"
          if not words else f"the cache functions mention {words}")
         + ", so entries (and every entry a TEXT_CACHE_VERSION bump orphans) accumulate under Temp/ipc_text_cache "
         "until someone deletes the folder; rule 2 keeps it off C:, nothing keeps it small.")

    # E3: the key does not name the encoder
    sig = re.search(r"def _text_cache_key\([^)]*\)", source, re.S)
    note("E3 the key does not name the text encoder",
         f"the key is (version, family, prompt, negative, camera move, frame hashes); {sig.group(0) if sig else ''} "
         "has no weights identity, so swapping the family's text encoder file or its dtype serves the old "
         "embeddings until TEXT_CACHE_VERSION is bumped by hand.")

    # E4: job-id reuse writes through a hard link
    root = fresh_root("e4")
    enc = LtxEncoder(eb)
    ja, sa = run_ltx(eb, root, enc, "dup_job", "first prompt", "n")
    entry_a = eb._text_cache_dir(root, LTX_FAMILY, key_of(sa)) / "text_hidden_states.safetensors"
    jb, sb = run_ltx(eb, root, enc, "dup_job", "second prompt", "n")                   # the SAME job id
    now = retry(lambda: staging.read_safetensors(entry_a))["hidden_states"]
    poisoned = not np.array_equal(now, ltx_positive(eb, ja))
    jc, sc = run_ltx(eb, root, enc, "fresh_job", "first prompt", "n")
    wrong = hit_of(sc) and not own_text(eb, jc, sc, negative=True)
    note("E4 a reused job id writes through the entry's hard link",
         f"after two jobs under one id, the first prompt's entry {'now holds the second prompt text' if poisoned else 'is intact'}"
         f"; a later honest job for the first prompt {'is served the second prompt text' if wrong else 'is served its own text'}."
         " write_safetensors rewrites a staging file in place and a staged file is a hard link of its entry. Latent while"
         " ids stay unique (the gateway builds JOB_ID_PREFIX + time + uuid4().hex[:6]); a staging write that replaces"
         " the file (temp + os.replace) closes it.")

    # E5: the frame hash ignores dtype and shape
    same_bytes = {"zeros (2, 6) u8": np.zeros((2, 6), dtype=np.uint8), "zeros (3, 4) u8": np.zeros((3, 4), dtype=np.uint8)}
    keys = {name: eb._text_cache_key("fam", "p", "", "", [array]) for name, array in same_bytes.items()}
    dtypes = eb._text_cache_key("fam", "p", "", "", [np.zeros(4, dtype="<f4")]) == eb._text_cache_key(
        "fam", "p", "", "", [np.zeros(16, dtype=np.uint8)])
    note("E5 the conditioning-frame hash is blind to shape and dtype",
         f"two all-zero frames of different shape share a key: {len(set(keys.values())) == 1}; four f32 zeros and sixteen"
         f" u8 zeros share one: {dtypes}. Only the raw bytes are hashed, so a black frame at 720x1280 and one at 1280x720"
         " would be one entry. Remote in practice (the frames are real pictures); hashing the shape and dtype into the"
         " digest closes it.")


def main() -> int:
    started = time.time()
    print("== Z-185 staged-text cache probe (the cache never serves another job's text) ==")
    tree = tree_state()
    print(f"tree: {tree['rev']} ({tree['kind']})" + (f"  DIRTY in scope: {tree['dirty']}" if tree["dirty"] else ""))

    original = os.environ.get("ZETHUS_TEXT_CACHE")
    os.environ.pop("ZETHUS_TEXT_CACHE", None)              # the cache is under test: on, whatever the shell says
    SCRATCH.mkdir(parents=True, exist_ok=True)
    try:
        from app.engine import engine_bridge as eb
        print(f"cache layout version under test: {eb.TEXT_CACHE_VERSION}")
        for section in (section_key, section_entry, section_property_ltx, section_negative_family, section_h3,
                        section_observations):
            try:
                section(eb)
            except Exception as exc:                            # noqa: BLE001 - a section that dies is a failed check
                import traceback
                where = traceback.extract_tb(exc.__traceback__)[-1]
                check(f"{section.__name__} ran to the end", False,
                      f"{type(exc).__name__}: {exc} ({Path(where.filename).name}:{where.lineno})")
    finally:
        if original is None:
            os.environ.pop("ZETHUS_TEXT_CACHE", None)
        else:
            os.environ["ZETHUS_TEXT_CACHE"] = original
        shutil.rmtree(SCRATCH, ignore_errors=True)

    failed = [r for r in RESULTS if not r["pass"]]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt = RECEIPTS / f"{stamp}_text_cache.json"
    receipt.write_text(json.dumps({
        "probe": "probe_text_cache.py", "task": "Z-185 (commits 2 and 3: the prompt-hash staged-text cache)",
        "tree": tree, "cache_version": getattr(sys.modules.get("app.engine.engine_bridge"), "TEXT_CACHE_VERSION", None),
        "seconds": round(time.time() - started, 1), "passed": len(RESULTS) - len(failed), "failed": len(failed),
        "results": RESULTS, "notes": NOTES}, indent=2), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed, {len(NOTES)} notes "
          f"({time.time() - started:.1f}s) -> {receipt}")
    for entry in failed:
        print(f"  FAIL {entry['check']} - {entry['detail']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
