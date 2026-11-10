#!/usr/bin/env python
"""CPU-only probe (Z-179 item 4 / OpenCode): what the studio says about a LoRA stack, held against what the core does.

The drawer warns "a run with this stack will fail" or says "the core applies this stack". Both sentences are claims
about the native core, and the core is a separate program written by someone else. `routeLimits.ts` copies the core's
gate by hand, `LORA_FOLDERS` guesses which adapters belong to which family, and the two older drawer probes call the
predicate without a family, so nothing in the repository ever asked the core. This probe asks it, over the gateway's
own wire protocol, with the files that are on this machine.

Four judges, each independent of the others:

  * the core's C++ sources (read, never restated): the predicate `adapter_naming_known`, the alias table
    `canonical_family`, the two validators, the families that have a native pipeline, `file_stem`;
  * the real studio code (`probe_lora_route_truth_ui.mjs`): the predicates, and the real LoraDrawer rendered
    server-side against the real stores;
  * the gateway's own catalogue (`app.main._discover_models`) and routing table (`native_routes.json`);
  * the real `zethus-core.exe serve` on a private pipe with the mock backend (CPU only; the probe refuses a core that
    reports a device): GENERATE jobs go to its door and the verdict is what it said. A job that passes the door is
    pointed at a staged file that does not exist, so it ends at once with "cannot open", never on real work.

Groups (a live group is skipped, loudly, when no fresh core is built; --require-core makes that a failure):

  S  static     the core's gate read from source against the studio's allow-list, for every family the gateway knows;
                the routing table against the core's pipelines; the id the gateway sends for each core family's file
                against how the core resolves an id
  U  studio     the real drawer, rendered for every real checkpoint on every route, against the truth S derived: with
                no verdict on the rows it promises nothing (U1); with the core's own `inspect-adapter` answer attached
                (what a connected core gives the gateway, Z-216) it says "applies" only for an adapter the core fits and
                names the refusal for one it does not (U1b, needs a fresh core); an empty stack gets no claim and no note
  L  live door  the gate, the refusal sentences, the other refusals `routeLimits.ts` mirrors (camera, cfg, denoise,
                negative), every real adapter against the door, the drawer's "This model" offering against the door - asked
                with the core's verdict on each adapter's row (what a connected core gives the gateway) and without one
                (L5, L5b, L5c: the filter subtracts the refused, never accuses the unasked, and belongs to "This model" alone)
  R  resolve    the catalogue's id for each core family's checkpoint, resolved by the live core

The live core is the newest built one that is fresh AND has the mock backend library beside it (S8 holds that rule: a core-only
build exits at once on `--backend mock`, and on 2026-10-31 such a build, being the newest fresh one, took both live groups out
under a GREEN verdict). A core that dies at once says why in the skip line.

Findings filed on the BOARD and not yet fixed are listed in XFAIL by check id (the same contract as the daemon audit
probe): a failing id prints [XFAIL Z-nnn] and is not red, the same id passing is [XPASS] and IS red (the fixer deletes
the id from XFAIL in the same change), a new failing id is a plain FAIL. --strict treats every XFAIL as a FAIL.

    python tools/ops/probe_lora_route_truth.py [--core PATH] [--require-core] [--groups SULR] [--strict] [--no-receipt]
        [--native-root DIR] [--allow-stale-core]

ZETHUS_PROBE_FRONTEND=<dir> points the studio half at a copy of frontend/ (the mutation runner uses it). A lane or land
worktree has no frontend/node_modules: the probe borrows the shared checkout's (ZETHUS_PROBE_NODE_MODULES, set for the helper).
Receipt: outputs/receipts/<stamp>_lora_route_truth_probe.json
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "Temp"
SCRATCH.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = os.environ["TMP"] = os.environ["TMPDIR"] = str(SCRATCH)   # AGENTS.md rule 2: nothing on C:
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_freshness  # noqa: E402  (tools/ops/core_freshness.py: the lineage rule the launcher can share)

# findings on the BOARD that are not fixed yet: check id -> ticket ("~Z-nnn" = flaky by nature, either outcome allowed)
XFAIL: dict[str, str] = {
}                                       # (U2b / Z-234 left this table when `a8aacbd` made an empty stack owe no door note;
                                        #  L5 / Z-216 left it when the offers query carried the core's verdicts and read green)
STRICT = False
RESULTS: list[dict] = []
NOTES: list[str] = []
EXTRA: dict = {}                   # tables the receipt carries, so a reader sees what the door said and not only the verdict


def check_id(name: str) -> str:
    return name.split(" ", 1)[0]


def check(name: str, ok: bool, detail: str = "") -> bool:
    ticket = None if STRICT else XFAIL.get(check_id(name))
    flaky = bool(ticket) and ticket.startswith("~")
    ticket = ticket.lstrip("~") if ticket else None
    status = "FLAKY" if flaky else (("XPASS" if ok else "XFAIL") if ticket else ("PASS" if ok else "FAIL"))
    RESULTS.append({"check": name, "pass": bool(ok), "status": status, "ticket": ticket, "detail": detail})
    tag = {"PASS": "PASS ", "FAIL": "FAIL ", "XFAIL": f"XFAIL {ticket}", "XPASS": "XPASS ", "FLAKY": "FLAKY"}[status]
    tail = f"   {detail}" if detail and (not ok or status in ("XFAIL", "XPASS")) else ""
    print(f"  [{tag}] {name}{tail}")
    return bool(ok)


def say(text: str) -> None:
    print(f"  {text}")
    NOTES.append(text)


# ------------------------------------------------------------------------------------------------ reading C++
def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def _skip_literal(src: str, i: int) -> int:
    quote = src[i]
    i += 1
    while i < len(src) and src[i] != quote:
        i += 2 if src[i] == "\\" else 1
    return i + 1


def _matching(src: str, i: int, open_c: str, close_c: str) -> int:
    depth = 0
    while i < len(src):
        c = src[i]
        if c in "\"'":
            i = _skip_literal(src, i)
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def function_body(src: str, name: str) -> str | None:
    """The text between the braces of the first *definition* of `name` (a declaration ending in ';' is skipped)."""
    code = strip_comments(src)
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", code):
        close = _matching(code, m.end() - 1, "(", ")")
        if close < 0:
            continue
        after = re.match(r"(?:\s|noexcept|const)*\{", code[close + 1:])
        if after:
            j = close + after.end()               # the opening brace
            end = _matching(code, j, "{", "}")
            if end > j:
                return code[j + 1:end]
    return None


def literals(text: str) -> list[str]:
    return re.findall(r'"([^"\\]*)"', text)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


class CoreSource:
    """What the core's own code says, read once."""

    def __init__(self, native: Path):
        self.native = native
        engine = read(native / "core" / "src" / "ipc_engine.cpp")
        binding = read(native / "models" / "src" / "adapter_binding.cpp")
        manifest = read(native / "models" / "src" / "manifest.cpp")
        self.problems: list[str] = []

        def need(value, what):
            if value is None:
                self.problems.append(what)
            return value

        naming = need(function_body(binding, "adapter_naming_known"), "adapter_naming_known (adapter_binding.cpp)")
        self.naming_keys = set(literals(naming)) if naming is not None else set()
        canon = need(function_body(manifest, "canonical_family"), "canonical_family (manifest.cpp)")
        table = re.search(r"kAliases\[\]\s*=\s*\{(.*?)\};", canon or "", flags=re.S)
        self.aliases = dict(re.findall(r'\{\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\}', table.group(1))) if table else {}
        if canon is not None and not table:
            self.problems.append("the alias table in canonical_family (kAliases)")
        pipeline = need(function_body(engine, "has_native_pipeline"), "has_native_pipeline (ipc_engine.cpp)")
        h3 = need(function_body(engine, "is_h3_family"), "is_h3_family (ipc_engine.cpp)")
        fast = need(function_body(engine, "is_fasth3_family"), "is_fasth3_family (ipc_engine.cpp)")
        # the curve families (Eros and the two W4A8 exports) are named in their own function since the H3 table moved there
        curve = need(function_body(engine, "is_curve_family"), "is_curve_family (ipc_engine.cpp)")
        self.h3_families = set(literals(h3 or "")) | set(literals(fast or "")) | set(literals(curve or ""))
        self.pipeline_families = set(literals(pipeline or "")) | self.h3_families
        self.h3_body = need(function_body(engine, "validate_h3_job"), "validate_h3_job (ipc_engine.cpp)") or ""
        self.two_stage_body = need(function_body(engine, "validate_two_stage_job"), "validate_two_stage_job (ipc_engine.cpp)") or ""
        stem = need(function_body(engine, "file_stem"), "file_stem (ipc_engine.cpp)")
        self.stem_suffixes = [s for s in literals(stem or "") if s.startswith(".")]

    def canonical(self, key: str) -> str:
        return self.aliases.get(key, key)

    def takes_adapters(self, family: str) -> bool:
        return self.canonical(family) in self.naming_keys

    @property
    def taking_spellings(self) -> set[str]:
        return set(self.naming_keys) | {legacy for legacy, canon in self.aliases.items() if canon in self.naming_keys}

    def file_stem(self, path: str) -> str:
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        for suffix in self.stem_suffixes:
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name


# ------------------------------------------------------------------------------------------------ the studio
def run_studio(request: dict) -> dict | None:
    node = shutil.which("node")
    if node is None:
        return None
    req = SCRATCH / f"loraTruthReq.{os.getpid()}.json"
    req.write_text(json.dumps(request), encoding="utf-8")
    env = dict(os.environ)
    if not (ROOT / "frontend" / "node_modules").is_dir():         # a lane or land worktree: use the shared checkout's packages
        shared = main_checkout() / "frontend" / "node_modules"
        if shared.is_dir():
            env["ZETHUS_PROBE_NODE_MODULES"] = str(shared)
    try:
        done = subprocess.run([node, str(ROOT / "tools" / "ops" / "probe_lora_route_truth_ui.mjs"), str(req)],
                              capture_output=True, text=True, timeout=240, cwd=str(ROOT), env=env)
    finally:
        req.unlink(missing_ok=True)
    if done.returncode != 0:
        say(f"the studio helper failed (exit {done.returncode}): {(done.stderr or done.stdout).strip()[:400]}")
        return None
    try:
        return json.loads(done.stdout)
    except ValueError:
        say(f"the studio helper printed no JSON: {done.stdout[:200]!r}")
        return None


# ------------------------------------------------------------------------------------------------ the live door
def main_checkout() -> Path:
    """The shared checkout: the tree this file is in, or - inside a throwaway land/lane worktree - the one that owns it."""
    common = git("rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(common).parent if common else ROOT


def point_at_shared_weights() -> None:
    """A lane or land worktree has the code and none of the weights. The catalogue is a fact about the files on this machine,
    not about a commit, so read the shared checkout's store when this tree has none (the gateway's own default does the
    same for the vendored engine's store). An explicit ZETHUS_CKPTS_DIR always wins."""
    if os.environ.get("ZETHUS_CKPTS_DIR"):
        return

    def has_weights(path: Path) -> bool:
        return path.is_dir() and any(path.rglob("*.safetensors"))

    if has_weights(ROOT / "ckpts"):
        return
    shared = main_checkout()
    for candidate in (shared / "ckpts", shared / "backend" / "engine" / "ckpts"):
        if candidate != ROOT / "ckpts" and has_weights(candidate):
            os.environ["ZETHUS_CKPTS_DIR"] = str(candidate)
            return


def core_candidates(explicit: str | None) -> list[Path]:
    """An explicit --core is the only candidate. Otherwise the newest built core under this tree or the shared checkout."""
    if explicit:
        return [Path(explicit)] if Path(explicit).is_file() else []
    found: list[Path] = []
    if os.environ.get("ZETHUS_CORE_EXE"):
        found.append(Path(os.environ["ZETHUS_CORE_EXE"]))
    roots = [ROOT] + ([main_checkout()] if main_checkout() != ROOT else [])
    for base in roots:
        for pattern in ("Temp/build/*/bin/zethus-core.exe", "Temp/worktrees/*/Temp/build/*/bin/zethus-core.exe"):
            found.extend(sorted(base.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True))
    return [p for p in found if p.is_file()]


def git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def core_fresh(exe: Path) -> tuple[bool, str, str]:
    """(fresh, commit the binary says it was built from, why not). Fresh = built clean from a commit that already holds
    every change to native/ this tree has: lineage, not a clock (tools/ops/core_freshness.py)."""
    verdict = core_freshness.check(exe, ROOT)
    return bool(verdict.fresh), verdict.built_from, verdict.reason


MOCK_LIBRARY = "zethus_backend_mock.dll"      # `serve --backend mock` loads it from --plugin-dir, which the probe sets to the exe's folder


def pick_core(explicit: str | None, allow_stale: bool) -> tuple[Path | None, dict, str | None]:
    """The core to ask: (exe, what the receipt says about it, why there is none). The first candidate that can serve the mock
    backend (its library sits beside it: a core-only build has none) and is fresh or, with --allow-stale-core, exists. A core that
    cannot serve is passed over and never chosen: on 2026-10-31 the newest fresh core was a core-only build whose door exited at
    once, so both live groups (L, R) went missing under a GREEN verdict for as long as that build was the newest."""
    first: dict = {}
    for cand in core_candidates(explicit):
        fresh, commit, why = core_fresh(cand)
        serves = (cand.parent / MOCK_LIBRARY).is_file()   # S8 holds this line: a picker that stops asking is a probe that stops looking
        if not serves:
            why = "; ".join(filter(None, [why, f"no {MOCK_LIBRARY} beside it, so it cannot serve --backend mock (a core-only build)"]))
        info = {"exe": str(cand), "built_from": commit, "fresh": fresh, "why_not": why}
        if serves and (fresh or allow_stale):
            return cand, info, None
        first = first or info                      # what the receipt reports when nothing is usable: the newest one passed over
    if first:
        return None, first, f"the newest core ({first['exe']}) cannot be asked: {first['why_not']}"
    if explicit:
        return None, {}, f"--core names a file that does not exist: {explicit}"
    return None, {}, "no zethus-core.exe is built under Temp/ (build: powershell -File native\\tools\\build.ps1)"


def picker_selftest() -> tuple[bool, str]:
    """pick_core against real files in a scratch folder (the freshness rule stubbed: it needs a real binary). A core with no mock
    library beside it is refused by name even when it is the newest and fresh, --allow-stale-core does not let it through, a core
    with the library is taken, and with the unusable one listed first the usable one behind it is chosen (the 2026-10-31 case)."""
    global core_fresh, core_candidates
    real_fresh, real_candidates = core_fresh, core_candidates
    problems: list[str] = []
    try:
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            bare, full = Path(tmp, "bare", "bin") / "zethus-core.exe", Path(tmp, "full", "bin") / "zethus-core.exe"
            for exe in (bare, full):
                exe.parent.mkdir(parents=True)
                exe.write_bytes(b"MZ")
            (full.parent / MOCK_LIBRARY).write_bytes(b"MZ")
            core_candidates = lambda explicit: [Path(explicit)] if explicit else [bare, full]
            core_fresh = lambda exe: (True, "feedface0000", "")
            got, _, why = pick_core(str(bare), False)
            if got is not None or MOCK_LIBRARY not in (why or ""):
                problems.append("a fresh core with no mock library beside it was not refused by name")
            got, _, why = pick_core(str(bare), True)
            if got is not None:
                problems.append("--allow-stale-core let a core that cannot serve through")
            got, _, why = pick_core(str(full), False)
            if got != full or why:
                problems.append("a fresh core with its mock library was refused")
            got, _, why = pick_core(None, False)
            if got != full:
                problems.append(f"with the core-only build listed first the usable one behind it was not chosen (got {got})")
            core_fresh = lambda exe: (False, "feedface0000", "built before a change to native/")
            got, _, why = pick_core(None, False)
            if got is not None:
                problems.append("a stale core was taken without --allow-stale-core")
            got, _, why = pick_core(None, True)
            if got != full:
                problems.append(f"--allow-stale-core did not take the first stale core that can serve (got {got})")
    finally:
        core_fresh, core_candidates = real_fresh, real_candidates
    return not problems, "; ".join(problems)


def core_verdict(exe: Path, ckpts: Path, adapter_id: str, family: str) -> dict | None:
    """What the core says about one adapter on one family, in the shape the catalogue row carries it ({"fit": bool, "reason":
    str}, `core_verdicts` on the row, Z-216); None when it could not be asked. `inspect-adapter` is the same C++ path the door
    runs (L4 holds the two together), so this is the verdict a connected core would have given the gateway."""
    path = adapter_path(adapter_id)
    if path is None:
        return None
    try:
        done = subprocess.run([str(exe), "inspect-adapter", path, "--family", family, "--json"], capture_output=True, text=True,
                              env=dict(os.environ, ZETHUS_CKPTS_DIR=str(ckpts)), timeout=300)
        binding = (json.loads(done.stdout or "{}") or {}).get("binding") or {}
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None
    status = binding.get("status")
    if status is None:
        return None
    return {"fit": status == "fits", "reason": str(binding.get("reason") or ("" if status == "fits" else status))}


class Door:
    """One real core on a private pipe, the mock backend, its memory watched. Every job goes to its door."""

    STAGED = str(SCRATCH / "no_such_staged_input.bin")
    _started = 0

    def __init__(self, exe: Path, ckpts: Path, manifests: Path):
        self.exe, self.ckpts, self.manifests = exe, ckpts, manifests
        Door._started += 1
        self.base = f"zethus-qa-door-{os.getpid()}-{int(time.time()) % 100000}-{Door._started}"
        self.proc: subprocess.Popen | None = None
        self.client = None
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self.jobs = 0

    def start(self) -> str | None:
        import psutil
        from app.engine.ipc import protocol as P
        from app.engine.ipc.native_client import ZethusCoreClient
        P.PIPE_BASE = self.base
        env = dict(os.environ, ZETHUS_CKPTS_DIR=str(self.ckpts))
        env.pop("ZETHUS_GPU_LEASE_HELD", None)
        self._stderr_path = SCRATCH / f"{self.base}.stderr.txt"      # what a core that dies at once said (it was thrown away before)
        with open(self._stderr_path, "wb") as err:
            self.proc = subprocess.Popen(
                [str(self.exe), "serve", "--pipe-base", self.base, "--backend", "mock", "--plugin-dir", str(self.exe.parent),
                 "--manifests", str(self.manifests), "--quiet"],
                stdout=subprocess.DEVNULL, stderr=err, cwd=str(ROOT), env=env)
        atexit.register(self.stop)

        def watch():
            try:
                ps = psutil.Process(self.proc.pid)
                while not self._stop.is_set():
                    rss = ps.memory_info().rss / 1048576
                    self.peak_mb = max(self.peak_mb, rss)
                    if rss > 4096:
                        self.proc.kill()
                        return
                    time.sleep(0.25)
            except psutil.Error:
                return

        threading.Thread(target=watch, daemon=True).start()
        error = "no answer"
        for _ in range(80):
            if self.proc.poll() is not None:
                said = ""
                with contextlib.suppress(OSError):
                    lines = [ln.strip() for ln in self._stderr_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                    said = lines[-1][:240] if lines else ""
                return f"the core exited at once (code {self.proc.returncode})" + (f": {said}" if said else "")
            try:
                self.client = ZethusCoreClient.connect(timeout_s=2.0)
                return None
            except Exception as exc:     # the pipe is not up yet
                error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.25)
        return error

    def stop(self) -> None:
        self._stop.set()
        try:
            if self.client is not None:
                self.client.close()
        except Exception:
            pass
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                pass
        with contextlib.suppress(OSError, AttributeError):
            self._stderr_path.unlink()

    @property
    def capabilities(self) -> dict[str, str]:
        return dict(self.client.capabilities) if self.client else {}

    def job(self, model_id: str, h3: bool, loras: list[dict] | None = None, **extra) -> dict:
        """The door's verdict for a gateway-shaped job: {"door": "refused"|"passed"|"other", "reason": str}."""
        from app.engine.ipc import native_client as NC
        job = {"job_id": f"qa-door-{self.jobs}-{int(time.time() * 1000) % 1000000}", "model_id": model_id, "prompt": "a door test",
               "resolution": "832x480" if h3 else "640x384", "frames": 22 if h3 else 17, "steps": 0, "seed": 1,
               "format": "h264", "text_hidden_states_path": self.STAGED}
        if h3:
            job.update(text_token_tags_path=self.STAGED, initial_video_noise_path=self.STAGED, initial_audio_noise_path=self.STAGED)
        if loras:
            job["loras"] = loras
        job.update(extra)
        self.jobs += 1
        try:
            self.client.run_generate(job, timeout_s=60)
            return {"door": "other", "reason": "the job ran to completion on a staged file that does not exist"}
        except NC.JobRejected as exc:
            return {"door": "refused", "reason": re.sub(r"^native job \S+ rejected: ", "", str(exc))}
        except NC.JobFailed as exc:
            text = re.sub(r"^native job \S+ failed: ", "", str(exc))
            # past the door the first thing every pipeline does is open the staged file this probe left missing
            if "cannot open" in text and "no_such_staged_input" in text:
                return {"door": "passed", "reason": ""}
            return {"door": "other", "reason": text}
        except Exception as exc:     # a dead channel, a timeout: not a verdict
            return {"door": "other", "reason": f"{type(exc).__name__}: {exc}"}


def lora_entry(adapter_id: str) -> list[dict]:
    return [{"id": adapter_id, "weight": 1.0}]


def adapter_path(adapter_id: str) -> str | None:
    from app.engine import engine_bridge
    try:
        return engine_bridge.resolve_loras(lora_entry(adapter_id))[0]["path"]
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------ the checks
def main() -> int:
    global STRICT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--core", help="the zethus-core.exe to ask (default: the newest built one under Temp/)")
    ap.add_argument("--require-core", action="store_true", help="a missing or stale core is a failure, not a skip")
    ap.add_argument("--allow-stale-core", action="store_true", help="ask a core that is older than the native sources (mutation runs)")
    ap.add_argument("--groups", default="SULR", help="which groups to run (R needs L's core)")
    ap.add_argument("--native-root", default=str(ROOT / "native"), help="where the core's sources are read from")
    ap.add_argument("--strict", action="store_true", help="count every XFAIL as a FAIL")
    ap.add_argument("--no-receipt", action="store_true")
    args = ap.parse_args()
    STRICT = args.strict
    groups = set(args.groups.upper())
    started = time.time()

    point_at_shared_weights()
    # The catalogue's route summaries look for a connected core. Point them at a pipe nobody serves, so the answer does not
    # depend on whether the production core happens to be up, and this probe never opens a connection to it.
    from app.engine.ipc import protocol as P
    P.PIPE_BASE = f"zethus-qa-nobody-{os.getpid()}"
    from app import main as gateway
    from app.engine import engine_bridge as eb

    src = CoreSource(Path(args.native_root))
    noise = io.StringIO()                       # the catalogue says out loud when two files claim one id; that is not this probe's news
    with contextlib.redirect_stdout(noise):
        models = gateway._discover_models()
    duplicates = noise.getvalue().count("[catalogue]")
    checkpoints = [m for m in models if m.get("role") == "checkpoint" and m.get("engine_family")]
    adapters = [m for m in models if m.get("role") == "lora"]
    families = sorted(eb.FAMILY_SPECS)
    print(f"probe_lora_route_truth: {len(models)} catalogue entries ({len(checkpoints)} checkpoints, {len(adapters)} adapters), "
          f"{len(families)} families the gateway knows")

    # ---------------------------------------------------------------------------------------------- S
    need_ui = bool(groups & set("SUL"))
    asked = sorted(set(families) | src.pipeline_families | set(src.aliases) | {"ltx2_5_distilled", "", "no_such_family"})
    ui_request = {
        "models": models,
        "predicates": [{"mode": mode, "family": fam} for fam in asked for mode in ("native", "hybrid", "legacy", None)] +
                      [{"mode": mode} for mode in ("native", "hybrid", "legacy", None)],
        "offers": [{"family": "ltx25_distilled", "scope": "family"}, {"family": "ltx25_distilled", "scope": "all"}],
    }
    modes = ("native", "hybrid", "legacy", None)
    probe_adapter = next((a["model_id"] for a in adapters if a["relative_path"].lower().startswith("loras/ltx2/")), None) \
        or (adapters[0]["model_id"] if adapters else None)
    # The core is chosen before the studio renders: U1b needs the core's own verdicts and L / R need its door.
    core_exe, core_info, core_skip = pick_core(args.core, args.allow_stale_core) if groups & set("ULR") else (None, {}, None)
    verdict_renders: list[dict] = []            # the drawer rendered again, with what a connected core would have said
    answers: dict[tuple[str, str], dict | None] = {}
    u_inspect = False
    if "U" in groups and probe_adapter:
        ui_request["drawers"] = ([{"id": c["model_id"], "mode": mode, "stack": [{"id": probe_adapter, "weight": 1.0}], "tag": "plain"}
                                  for c in checkpoints for mode in modes] +
                                 [{"id": c["model_id"], "mode": "hybrid", "stack": [], "tag": "plain"} for c in checkpoints])
        u_inspect = core_exe is not None and "inspect-adapter" in subprocess.run(
            [str(core_exe), "help"], capture_output=True, text=True).stdout
        if u_inspect:
            ckpts_dir = Path(gateway.config.CKPTS_DIR)
            taking_families = sorted({c["engine_family"] for c in checkpoints if src.takes_adapters(c["engine_family"])})
            fitting = next((a["model_id"] for a in adapters if a["relative_path"].lower().startswith("loras/ltx2/")
                            and "2.5" in a["model_id"]), None)
            older = next((a["model_id"] for a in adapters if "19b" in a["model_id"].lower()), None)
            elsewhere = next((a["model_id"] for a in adapters if not a["relative_path"].lower().startswith("loras/ltx2/")), None)
            stacked_ids = list(dict.fromkeys(i for i in (probe_adapter, fitting, older, elsewhere) if i))
            for adapter_id in stacked_ids:
                for fam in taking_families:
                    answers[(adapter_id, fam)] = core_verdict(core_exe, ckpts_dir, adapter_id, fam)
            for c in checkpoints:
                if c["engine_family"] not in taking_families:
                    continue
                for mode in ("native", "hybrid"):
                    for adapter_id in stacked_ids:
                        said = answers[(adapter_id, c["engine_family"])]
                        verdict_renders.append({"id": c["model_id"], "mode": mode, "stack": [{"id": adapter_id, "weight": 1.0}],
                                                "tag": "verdict", "verdicts": {adapter_id: {c["engine_family"]: said}} if said else {}})
            ui_request["drawers"].extend(verdict_renders)
    ui = run_studio(ui_request) if need_ui else None

    if "S" in groups:
        print("\n== S: the core's gate, read from its source, against the studio and the gateway ==")
        check("S1 the core's source was read (predicate, alias table, pipelines, validators, file_stem)", not src.problems,
              "could not find: " + "; ".join(src.problems))
        check("S1b the catalogue is real: checkpoints and adapters are listed and every family is one the gateway knows",
              bool(checkpoints) and bool(adapters) and all(c["engine_family"] in eb.FAMILY_SPECS for c in checkpoints),
              f"{len(checkpoints)} checkpoints, {len(adapters)} adapters")
        if ui is None:
            check("S2 the studio's code answered", False, "node or the helper failed (see above)")
        else:
            taking = set(ui["taking"])
            check("S2 the studio's allow-list is exactly the core's predicate plus the alias the core folds onto it",
                  taking == src.taking_spellings,
                  f"studio {sorted(taking)} | core {sorted(src.taking_spellings)}")
            table = {(p["mode"], p["family"]): p for p in ui["predicates"]}
            wrong = []
            for fam in asked:
                for mode in ("native", "hybrid"):
                    claim = table[(mode, fam)]["refusesLoras"]
                    truth = not src.takes_adapters(fam)
                    if claim != truth:
                        wrong.append(f"{mode}+{fam}: studio {'refuses' if claim else 'takes'}, core {'refuses' if truth else 'takes'}")
            check(f"S3 on a core route the studio's answer is the core's, for each of the {len(families)} families the gateway knows "
                  "(and the alias, and an unknown one)", not wrong, "; ".join(wrong[:6]))
            check("S3b the studio never refuses on the legacy worker or on a route nobody published",
                  not any(table[(m, f)]["refusesLoras"] for m in ("legacy", None) for f in families),
                  "refused on a non-core route")
            check("S3c no family named means refused on a core route (the conservative side) and silent elsewhere",
                  table[("native", None)]["refusesLoras"] and table[("hybrid", None)]["refusesLoras"] and
                  not table[("legacy", None)]["refusesLoras"] and not table[(None, None)]["refusesLoras"],
                  show_row(table, ("native", "hybrid", "legacy", None)))
            check("S3d an empty family string is refused on a core route like an unnamed family",
                  table[("native", "")]["refusesLoras"] is True and table[("hybrid", "")]["refusesLoras"] is True)

        check("S4 every family with a native pipeline is either a two-stage family or an H3 one, and the two validators differ the way "
              "the studio assumes: H3 refuses a list unconditionally, two-stage gates it on the family's naming",
              bool(src.h3_body) and "!spec.loras.empty()" in src.h3_body and "adapter_naming_known" not in src.h3_body
              and "takes_adapters" not in src.h3_body and "adapter_naming_known(family)" in src.two_stage_body
              and re.search(r"!spec\.loras\.empty\(\)\s*&&\s*!takes_adapters", src.two_stage_body) is not None,
              "validate_h3_job / validate_two_stage_job no longer have the shapes the studio mirrors")
        check("S4b no H3 family is in the core's adapter predicate (their validator refuses the list, so the predicate must not claim them)",
              not (src.h3_families & {src.canonical(k) for k in src.naming_keys}),
              f"h3 {sorted(src.h3_families)} | naming {sorted(src.naming_keys)}")

        routes = json.loads(read(ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"))
        minimum = routes.get("minimum_qualification", "e2e_verified")
        order = ["build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
                 "performance_qualified", "production_enabled"]
        entries = routes.get("routes", [])
        stray = [r["family"] for r in entries if src.canonical(r["family"]) not in src.pipeline_families]
        check("S5 every family the routing table sends to the core is a family the core has a native pipeline for", not stray,
              f"routed but the core has no pipeline: {stray}")
        live = [r for r in entries if order.index(r.get("qualification", "build_verified")) >= order.index(minimum)]
        say("live routes (qualification >= %s): %s" % (minimum, ", ".join(f"{r['family']}:{r['mode']}" for r in live) or "none"))
        if ui is not None:
            table = {(p["mode"], p["family"]): p for p in ui["predicates"]}
            bad = [f"{r['family']}:{r['mode']}" for r in entries
                   if r["family"] in families and table[(r["mode"], r["family"])]["refusesLoras"] == src.takes_adapters(r["family"])]
            check("S5b for every route in the table the studio's LoRA answer is the core's", not bad, f"disagree: {bad}")

        manifests = {}
        for path in sorted((Path(args.native_root) / "manifests").glob("*.json")):
            manifests[path.name] = json.loads(read(path))
        bad_class, bad_resolve = [], []
        for name, mf in manifests.items():
            family = src.canonical(mf.get("family", ""))
            if family not in src.pipeline_families:
                continue
            for comp in mf.get("components", []):
                if comp.get("id") != "transformer":
                    continue
                path = comp.get("path", "")
                catalogue_id = Path(path).stem                        # what the gateway lists the file as (main.py: path.stem)
                if eb.resolve_family(catalogue_id) != family:
                    bad_class.append(f"{catalogue_id}: gateway says {eb.resolve_family(catalogue_id)}, manifest says {family}")
                name_in_core = path.replace("\\", "/").rsplit("/", 1)[-1]
                if catalogue_id not in (family, name_in_core, src.file_stem(path)):
                    bad_resolve.append(f"{catalogue_id} ({family}): the core's file_stem strips {src.stem_suffixes} and leaves "
                                       f"'{src.file_stem(path)}'")
        check("S6 the gateway classifies each core family's main checkpoint as the family its manifest names", not bad_class,
              "; ".join(bad_class))
        check("S7 the id the gateway sends for each core family's main checkpoint is one the core's id resolution accepts", not bad_resolve,
              "; ".join(bad_resolve))
        picked_ok, picked_detail = picker_selftest()
        check("S8 the live core is chosen among cores that can serve the mock backend: a core-only build is passed over, never chosen "
              "(the one that took both live groups out under a GREEN verdict on 2026-10-31)", picked_ok, picked_detail)

    # ---------------------------------------------------------------------------------------------- U
    if "U" in groups:
        print("\n== U: the real drawer, rendered for every real checkpoint on every route ==")
        if ui is None or not probe_adapter or not checkpoints:
            check("U0 the drawer could be rendered", False, "no studio answer, no adapter or no checkpoint in the catalogue")
        else:
            by = {(d["id"], d["mode"], tuple(d["stack"])): d for d in ui["drawers"] if d.get("tag") == "plain"}
            wrong, seen = [], 0
            for c in checkpoints:
                for mode in modes:
                    d = by[(c["model_id"], mode, (probe_adapter,))]
                    core_route = mode in ("native", "hybrid")
                    takes = src.takes_adapters(c["engine_family"])
                    # No verdict is attached to any row here (no core answered): the drawer refuses where the core's gate refuses
                    # a list outright, and where the core takes one it says the core has not answered. "The core applies this
                    # stack" is a promise, and the studio makes it only for an adapter the core said fits (U1b).
                    want = {"refused": core_route and not takes, "applied": False, "doorRefused": False,
                            "doorUnasked": core_route and takes}
                    seen += 1
                    got = {k: d[k] for k in want}
                    if got != want:
                        wrong.append(f"{c['engine_family']} on {mode}: drawer {got}, core's gate says {want}")
            check(f"U1 {seen} renders ({len(checkpoints)} checkpoints x 4 routes) of a catalogue no core has answered for: the drawer "
                  "refuses where the core's gate refuses, never promises \"applies\", and says the core has not answered where it takes "
                  "the stack", not wrong, "; ".join(wrong[:5]))

            if verdict_renders:
                by_check = {c["model_id"]: c for c in checkpoints}
                by_verdict = {(d["id"], d["mode"], tuple(d["stack"])): d for d in ui["drawers"] if d.get("tag") == "verdict"}
                wrong_v, tally = [], {"applies": 0, "refused": 0, "unasked": 0}
                for r in verdict_renders:
                    adapter_id = r["stack"][0]["id"]
                    c = by_check[r["id"]]
                    said = answers[(adapter_id, c["engine_family"])]
                    word = "unasked" if said is None else "applies" if said["fit"] else "refused"
                    tally[word] += 1
                    want = {"applies": {"applied": True, "doorRefused": False, "doorUnasked": False},
                            "refused": {"applied": False, "doorRefused": True, "doorUnasked": False},
                            "unasked": {"applied": False, "doorRefused": False, "doorUnasked": True}}[word]
                    d = by_verdict[(r["id"], r["mode"], (adapter_id,))]
                    got = {k: d[k] for k in want}
                    if got != want or d["refused"]:
                        wrong_v.append(f"{c['engine_family']} on {r['mode']} with {adapter_id}: core says {word}"
                                       f"{(' (' + said['reason'][:60] + ')') if said and not said['fit'] else ''}, drawer {got} refused={d['refused']}")
                say(f"U1b rendered {len(verdict_renders)} stacks with the core's own verdicts attached: "
                    f"{tally['applies']} fit, {tally['refused']} refused, {tally['unasked']} not answerable")
                EXTRA["u1b_verdicts"] = {f"{a} | {f}": v for (a, f), v in answers.items()}
                check(f"U1b with the core's own inspect-adapter verdict on the row, the drawer says \"applies\" exactly where the core "
                      f"fits the adapter and names the refusal where it does not ({len(verdict_renders)} renders, both outcomes exercised)",
                      not wrong_v and tally["applies"] > 0 and tally["refused"] > 0,
                      "; ".join(wrong_v[:4]) or f"only {tally['applies']} fit and {tally['refused']} refused renders: the store holds no "
                      "adapter for one of the two outcomes")
            elif core_exe is None:
                if args.require_core:
                    check("U1b the drawer's verdict path was exercised with a fresh core's answers", False, core_skip or "no core")
                else:
                    say(f"U1b not asked: {core_skip}")
            elif not u_inspect:
                say("U1b not asked: this core has no inspect-adapter command (L4 reports it)")

            quiet = [d for d in ui["drawers"] if d.get("tag") == "plain" and not d["stack"] and (d["refused"] or d["applied"])]
            check("U2 an empty stack makes no claim about the core", not quiet, f"{len(quiet)} renders spoke with nothing stacked")
            talk = [d for d in ui["drawers"] if d.get("tag") == "plain" and not d["stack"] and (d["doorRefused"] or d["doorUnasked"])]
            check("U2b an empty stack gets no note about the core's answer either (there is nothing it could have answered about)",
                  not talk, f"{len(talk)} renders carried a door note with nothing stacked: "
                  + ", ".join(sorted({f"{d['family']}" for d in talk})))
            offer = {(o["family"], o["scope"]): o["ids"] for o in ui["offers"]}
            here = offer[("ltx25_distilled", "family")]
            say(f"the drawer's \"This model\" scope for ltx25_distilled offers {len(here)} of {len(adapters)} adapters")
            # lib/lora.ts: a file directly in `loras/` has no folder, so it is "unknown" and is never filtered out; only a file in a
            # folder that is made for ANOTHER family is kept away from this one.
            def fits_here(rel: str) -> bool:
                parts = [part for part in rel.lower().split("/") if part]
                return rel.lower().startswith("loras/ltx2/") or (len(parts) == 2 and parts[0] in ("loras", "lora"))
            check("U3 \"This model\" never offers an adapter from a folder made for another family",
                  all(fits_here(a["relative_path"]) for a in adapters if a["model_id"] in set(here)),
                  "an adapter from another family's folder is offered for ltx25_distilled: "
                  + ", ".join(a["relative_path"] for a in adapters if a["model_id"] in set(here) and not fits_here(a["relative_path"])))

    # ---------------------------------------------------------------------------------------------- L, R
    door = None
    live_wanted = bool(groups & set("LR"))
    if live_wanted:
        print("\n== L / R: the live core's door ==")
        skip = core_skip                        # the core was chosen above (pick_core), before the studio rendered
        exe = core_exe
        if exe is not None:
            door = Door(exe, Path(gateway.config.CKPTS_DIR), Path(args.native_root) / "manifests")
            problem = door.start()
            if problem:
                skip = f"the core would not serve: {problem}"
                door.stop()
                door = None
        if skip:
            if args.require_core:
                check("L0 a fresh core was available to ask", False, skip)
            else:
                say(f"SKIPPED the live groups: {skip}")
                core_info["skipped"] = skip
        else:
            say(f"asking {exe} (built from {core_info['built_from']}{'' if core_info['fresh'] else ', STALE - allowed'}) on pipe {door.base}")

    if door is not None:
        try:
            run_live(door, src, ui, models, checkpoints, adapters, groups, families, eb, args)
        finally:
            door.stop()
            core_info["door_jobs"] = door.jobs
            core_info["core_peak_rss_mb"] = round(door.peak_mb, 1)

    # ---------------------------------------------------------------------------------------------- summary
    passed = sum(1 for r in RESULTS if r["status"] == "PASS")
    failed = sum(1 for r in RESULTS if r["status"] == "FAIL")
    xfail = sum(1 for r in RESULTS if r["status"] == "XFAIL")
    xpass = sum(1 for r in RESULTS if r["status"] == "XPASS")
    flaky = [r for r in RESULTS if r["status"] == "FLAKY"]
    elapsed = time.time() - started
    skipped = core_info.get("skipped")
    print(f"\n{passed} PASS / {failed} FAIL / {xfail} XFAIL / {xpass} XPASS in {elapsed:.1f} s"
          + (f" ({len(flaky)} flaky, not counted: {', '.join(check_id(r['check']) for r in flaky)})" if flaky else "")
          + (f"   [live groups SKIPPED: {skipped}]" if skipped else ""))
    for r in RESULTS:
        if r["status"] == "XPASS":
            print(f"  XPASS: {check_id(r['check'])} now passes - its finding {r['ticket']} is fixed; delete the id from XFAIL in the same change")
    open_tickets: dict[str, int] = {}
    for r in RESULTS:
        if r["status"] == "XFAIL":
            open_tickets[r["ticket"]] = open_tickets.get(r["ticket"], 0) + 1
    if open_tickets:
        print("  open (filed, expected to fail today): " + ", ".join(f"{t} x{n}" for t, n in sorted(open_tickets.items())))
    red = failed > 0 or xpass > 0
    print("VERDICT: " + ("RED" if red else "GREEN"))

    if not args.no_receipt:
        out_dir = ROOT / "outputs" / "receipts"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_lora_route_truth_probe.json"
        path.write_text(json.dumps({
            "probe": "probe_lora_route_truth", "verdict": "RED" if red else "GREEN", "strict": STRICT,
            "pass": passed, "fail": failed, "xfail": xfail, "xpass": xpass, "elapsed_s": round(elapsed, 1),
            "core": core_info, "catalogue": {"entries": len(models), "checkpoints": len(checkpoints), "adapters": len(adapters)},
            "core_source": {"adapter_naming_known": sorted(src.naming_keys), "aliases": src.aliases,
                            "pipelines": sorted(src.pipeline_families), "h3": sorted(src.h3_families),
                            "file_stem_suffixes": src.stem_suffixes},
            "notes": NOTES, "detail": EXTRA, "duplicate_catalogue_ids_ignored": duplicates, "results": RESULTS,
            "cpu_only": "mock backend, no lease, no device; the door's jobs point at a staged file that does not exist",
        }, indent=2), encoding="utf-8")
        print(f"receipt: {path}")
    return 1 if red else 0


def show_row(table: dict, modes: tuple) -> str:
    return " ".join(f"{m}:{table[(m, None)]['refusesLoras']}" for m in modes)


def run_live(door: Door, src: CoreSource, ui, models, checkpoints, adapters, groups, families, eb, args) -> None:
    caps = door.capabilities
    carried = sorted(k[len("model."):] for k in caps if k.startswith("model."))
    check("L0 the core is the mock backend (no device) and carries every family its source has a pipeline for",
          caps.get("backend") == "mock" and caps.get("backend.device") == "false"
          and set(carried) >= {src.canonical(f) for f in src.pipeline_families if f != "h3_fasth3_omni"},
          f"backend={caps.get('backend')} device={caps.get('backend.device')} carries {carried}")
    fits = next((a["model_id"] for a in adapters if a["relative_path"].lower().startswith("loras/ltx2/")
                 and "2.5" in a["model_id"]), None) or next((a["model_id"] for a in adapters if a["relative_path"].lower().startswith("loras/ltx2/")), None)
    if "L" in groups and fits is None:
        check("L1 an adapter from the store is available to send", False, "no adapter under loras/ltx2 in the catalogue")
        return

    def kind(f: str) -> bool:
        return f in src.h3_families

    if "L" in groups:
        fam_all = sorted(src.pipeline_families)
        table = {(p["mode"], p["family"]): p for p in (ui["predicates"] if ui else [])}
        base = {f: door.job(f, kind(f)) for f in fam_all}
        say("baselines (no extra field): " + ", ".join(f"{f}={'passes' if v['door'] == 'passed' else 'refused: ' + v['reason'][:60]}" for f, v in base.items()))
        unrelated = re.compile(r"LoRA|camera move|cfg must|denoising_strength|negative conditioning", re.I)
        check("L1 a bare job reaches the pipeline on every core family, or is refused for a reason none of the rows below test",
              all(v["door"] == "passed" or (v["door"] == "refused" and not unrelated.search(v["reason"])) for v in base.values()),
              "; ".join(f"{f}: {v['reason'][:90]}" for f, v in base.items() if v["door"] != "passed"))

        verdicts = {f: door.job(f, kind(f), lora_entry(fits)) for f in fam_all}
        wrong = []
        for f, v in verdicts.items():
            gate = v["door"] == "refused" and "LoRAs" in v["reason"]      # refused by the family gate itself
            claim = table.get(("hybrid", f)) if table else None
            if claim is None:
                wrong.append(f"{f}: the studio was not asked")
            elif claim["refusesLoras"] != gate or (not claim["refusesLoras"] and v["door"] != "passed"):
                wrong.append(f"{f}: studio {'refuses' if claim['refusesLoras'] else 'takes'}, core {v['door']}"
                             f"{' (' + v['reason'][:80] + ')' if v['reason'] else ''}")
        check(f"L2 one fitting adapter ({fits}) on each core family: the studio's refuse/take answer is the core's", not wrong, "; ".join(wrong))
        sentences = {f: v["reason"] for f, v in verdicts.items() if v["door"] == "refused" and "LoRAs" in v["reason"]}
        EXTRA["one_fitting_adapter_per_family"] = {"adapter": fits, "verdicts": verdicts, "bare_job": base}
        check("L2b the sentence the drawer quotes (\"conditioning inputs ... LoRAs are not defined by this route\") is a true elision of "
              "what each refusing family's door says",
              bool(sentences) and all(re.fullmatch(r"conditioning inputs \(.*LoRAs.*\) are not defined by this route", s) for s in sentences.values()),
              str(sentences))
        if ui:
            check("L2c the studio's LORA_REFUSAL constant is the two-stage door's sentence word for word",
                  all(s == ui["refusals"]["lora"] for f, s in sentences.items() if f not in src.h3_families) and
                  any(f not in src.h3_families for f in sentences),
                  f"studio '{ui['refusals']['lora']}' | core {sentences}")

        wrong_fit = {}
        other_folder = next((a["model_id"] for a in adapters if not a["relative_path"].lower().startswith("loras/ltx2/")), None)
        probes = {"another folder's adapter": other_folder, "the LTX 2.0 (19b) adapter": next(
            (a["model_id"] for a in adapters if "19b" in a["model_id"].lower()), None)}
        for label, adapter_id in probes.items():
            if adapter_id is None:
                continue
            v = door.job("ltx25_distilled", False, lora_entry(adapter_id))
            wrong_fit[label] = v
        check("L3 an adapter made for another model is refused at the door, naming the layer and saying it is for another model",
              bool(wrong_fit) and all(v["door"] == "refused" and re.search(r"another (version of this )?model", v["reason"]) for v in wrong_fit.values()),
              "; ".join(f"{k}: {v['door']} {v['reason'][:110]}" for k, v in wrong_fit.items()))

        # every real adapter against the door, and against the core's own inspect-adapter (two C++ paths, one verdict)
        verdict_by_adapter = {}
        for a in adapters:
            verdict_by_adapter[a["model_id"]] = door.job("ltx25_distilled", False, lora_entry(a["model_id"]))
        inspected = {}
        have_inspect = "inspect-adapter" in subprocess.run([str(door.exe), "help"], capture_output=True, text=True).stdout
        if have_inspect:
            env = dict(os.environ, ZETHUS_CKPTS_DIR=str(door.ckpts))
            for a in adapters:
                p = adapter_path(a["model_id"])
                if p is None:
                    continue
                done = subprocess.run([str(door.exe), "inspect-adapter", p, "--family", "ltx25_distilled", "--json"],
                                      capture_output=True, text=True, env=env, timeout=300)
                try:
                    inspected[a["model_id"]] = (json.loads(done.stdout).get("binding") or {}).get("status")
                except ValueError:
                    inspected[a["model_id"]] = None
        disagree = [f"{k}: door {v['door']}, inspect-adapter {inspected.get(k)}" for k, v in verdict_by_adapter.items()
                    if k in inspected and (v["door"] == "passed") != (inspected[k] == "fits")]
        check(f"L4 the door and `zethus-core inspect-adapter` agree on all {len(inspected)} adapters in the store ({sum(1 for v in verdict_by_adapter.values() if v['door'] == 'passed')} fit ltx25_distilled)",
              have_inspect and bool(inspected) and not disagree, "; ".join(disagree[:5]) or "inspect-adapter is not in this core")
        EXTRA["every_adapter_against_ltx25_distilled"] = {
            k: {"door": v["door"], "reason": v["reason"][:240], "inspect_adapter": inspected.get(k)} for k, v in verdict_by_adapter.items()}
        unexpected = [k for k, v in verdict_by_adapter.items() if v["door"] == "other"]
        check("L4b every adapter ends in a clean verdict (passed or refused), none in a failure the probe cannot read", not unexpected,
              "; ".join(f"{k}: {verdict_by_adapter[k]['reason'][:80]}" for k in unexpected[:4]))

        # What a connected core gives the gateway is a verdict on each adapter's catalogue row (`core_verdicts`, Z-216), and what the drawer
        # offers is `filterLoras` over those rows. This core has just answered for every adapter (the door, and inspect-adapter where it has
        # one: L4 holds the two together), so those answers go onto the rows and the real filter is asked. With none attached the drawer
        # keeps all 39 the folder table calls a fit - the absence of an answer is not a refusal - and that unanswered reading is what L5
        # used to judge: no change to the drawer could ever have satisfied it (`3b6c956` moved the door filter into filterLoras, and L5
        # still read 39). The unanswered reading stays as L5c's other half.
        def answer(adapter_id: str) -> dict:
            door_said = verdict_by_adapter[adapter_id]
            fit = (inspected[adapter_id] == "fits") if inspected.get(adapter_id) is not None else door_said["door"] == "passed"
            return {"ltx25_distilled": {"fit": fit, "reason": "" if fit else door_said["reason"][:240]}}

        answered = {a["model_id"]: answer(a["model_id"]) for a in adapters}
        unasked_offer: list[str] = []
        unasked_all: list[str] = []
        offered: list[str] = []
        answered_all: list[str] = []
        studio_said = "the studio was not asked"
        if ui:
            unasked = {(o["family"], o["scope"]): o["ids"] for o in ui["offers"]}
            unasked_offer, unasked_all = unasked[("ltx25_distilled", "family")], unasked[("ltx25_distilled", "all")]
            asked_again = run_studio({"models": models, "offers": [
                {"family": "ltx25_distilled", "scope": "family", "verdicts": answered, "tag": "verdict"},
                {"family": "ltx25_distilled", "scope": "all", "verdicts": answered, "tag": "verdict"}]})
            if asked_again is None:
                studio_said = "the studio did not answer the question with the core's verdicts attached (see above)"
            else:
                studio_said = ""
                got = {(o["family"], o["scope"]): o["ids"] for o in asked_again["offers"]}
                offered, answered_all = got[("ltx25_distilled", "family")], got[("ltx25_distilled", "all")]
        EXTRA["offers_ltx25_distilled"] = {"with_core_verdicts": offered, "without_verdicts": unasked_offer,
                                           "all_scope_count": len(answered_all), "core_fits": sorted(
                                               a["model_id"] for a in adapters if verdict_by_adapter[a["model_id"]]["door"] == "passed")}
        refused_offered = [i for i in offered if verdict_by_adapter.get(i, {}).get("door") != "passed"]
        check(f"L5 with the core's verdict on each adapter's row, every adapter the drawer offers under \"This model\" for ltx25_distilled "
              f"({len(offered)}) passes the core's door",
              bool(offered) and not refused_offered,
              studio_said or f"{len(refused_offered)} offered and refused: " + "; ".join(
                  f"{i} ({verdict_by_adapter[i]['reason'][:70]})" for i in refused_offered[:4]))
        outside = [a["model_id"] for a in adapters if a["model_id"] not in set(offered) and verdict_by_adapter[a["model_id"]]["door"] == "passed"]
        check("L5b nothing the core would take is hidden by the \"This model\" scope (verdicts attached)", not outside and bool(offered),
              studio_said or f"hidden but fits: {outside[:5]}")
        wrongly_added = [i for i in offered if i not in set(unasked_offer)]
        check("L5c the door filter belongs to \"This model\" alone and only subtracts: with no verdict on the rows the drawer offers every "
              f"adapter it offers with them ({len(unasked_offer)} against {len(offered)}), and \"All\" lists the same {len(answered_all)} either way",
              bool(unasked_offer) and not wrongly_added and answered_all == unasked_all and bool(answered_all),
              studio_said or (f"offered only with verdicts: {wrongly_added[:4]}" if wrongly_added else
                              f"'All' differs: {len(unasked_all)} unanswered, {len(answered_all)} answered"))

        # the other refusals routeLimits.ts mirrors, family by family
        if ui:
            core_rows = {(p["mode"], p["family"]): p for p in ui["predicates"] if p["family"] is None}
            claim = core_rows[("hybrid", None)]
            say(f"the studio claims on a core route: camera refused={claim['refusesCamera']}, sampling={claim['fixedSampling']}")
            fixed_cfg = (claim["fixedSampling"] or {}).get("cfg")
            probes = {
                "camera": dict(camera_motion="tilt_up"),
                "cfg": dict(cfg=3.0),
                "denoise": dict(denoising_strength=0.5),
                "negative": dict(negative_text_hidden_states_path=door.STAGED),
            }
            patterns = {"camera": r"camera move", "cfg": r"cfg must be", "denoise": r"denoising_strength", "negative": r"negative conditioning"}
            door_says = {name: {f: door.job(f, kind(f), **extra) for f in fam_all} for name, extra in probes.items()}
            for name, per_family in door_says.items():
                refuse_here = {f for f, v in per_family.items() if v["door"] == "refused" and re.search(patterns[name], v["reason"])}
                if name == "camera":
                    ok = claim["refusesCamera"] is True and refuse_here == set(fam_all)
                    what = "the studio says every core route refuses a camera move; the door refuses 'tilt_up' on"
                elif name == "negative":
                    # the two-stage door takes a negative and (at cfg 1.0, one model call per step) it could not act on it, so the
                    # studio withholding it there is stricter than the door and harmless; the H3 door refuses it, and that is
                    # the refusal the studio's sentence is copied from: the day it stops, the withholding has to be revisited
                    ok = (claim["fixedSampling"] or {}).get("negative") is False and refuse_here >= src.h3_families
                    what = "the studio withholds the negative on every core route; the door refuses one on"
                elif name == "cfg":
                    ok = fixed_cfg == 1 and refuse_here == set(fam_all)
                    what = "the studio pins cfg to 1 on every core route; the door refuses cfg 3.0 on"
                else:
                    ok = (claim["fixedSampling"] or {}).get("denoisingStrength") == 1 and refuse_here == set(fam_all)
                    what = "the studio pins denoising to 1 on every core route; the door refuses 0.5 on"
                suffix = {"camera": "a", "cfg": "b", "denoise": "c", "negative": "d"}[name]
                check(f"L6{suffix} {what} {len(refuse_here)} of {len(fam_all)} core families "
                      f"({', '.join(sorted(refuse_here)) or 'none'})", ok,
                      "; ".join(f"{f}: {v['door']} {v['reason'][:60]}" for f, v in per_family.items() if f not in refuse_here))
            fixed = {f: door.job(f, kind(f), camera_motion="static", cfg=1.0, denoising_strength=1.0) for f in fam_all}
            check("L6e the values the studio pins (static, cfg 1.0, denoising 1.0) pass the door on every core family, or are refused for a reason that is not one of them",
                  all(v["door"] == "passed" or (v["door"] == "refused" and not unrelated.search(v["reason"])) for v in fixed.values()),
                  "; ".join(f"{f}: {v['reason'][:80]}" for f, v in fixed.items() if v["door"] == "refused" and unrelated.search(v["reason"])))

        # The core under test above is the newest fresh build; the core that actually gets started is whatever the launcher
        # finds. A binary built before the commit that made the core take adapters still refuses them at the door, while
        # the studio (which reads today's rule) tells the user "the core applies this stack".
        launcher = main_checkout() / core_freshness.DEFAULT_EXE
        if not launcher.is_file():
            say(f"L7 not asked: the launcher's default core is not built ({launcher})")
        else:
            built = core_freshness.check(launcher, ROOT)
            same = launcher.resolve() == door.exe.resolve()
            second = None if same else Door(launcher, door.ckpts, door.manifests)
            problem = second.start() if second else None
            try:
                if problem:
                    wrong7 = [f"it would not serve beside this probe: {problem}"]
                else:
                    wrong7 = []
                    for f in fam_all:
                        v = (second or door).job(f, kind(f), lora_entry(fits))
                        gate = v["door"] == "refused" and "LoRAs" in v["reason"]
                        takes = src.takes_adapters(f)
                        if gate == takes or (takes and v["door"] != "passed"):
                            wrong7.append(f"{f}: the source says it {'takes' if takes else 'refuses'} the stack, this binary {v['door']}"
                                          + (f" ({v['reason'][:90]})" if v["reason"] else ""))
            finally:
                if second is not None:
                    second.stop()
            where = "the core asked above" if same else f"built from {built.built_from}, native sources {built.sources}"
            check(f"L7 the core the launcher starts by default (Temp/build/windows-msvc-release) takes and refuses LoRAs as the source says: {where}",
                  not wrong7, "; ".join(wrong7) + (f" | {built.reason}" if built.reason else ""))

    if "R" in groups:
        bad = []
        for c in checkpoints:
            f = src.canonical(c["engine_family"])
            if f not in src.pipeline_families:
                continue
            v = door.job(c["model_id"], kind(f))
            if v["door"] == "refused" and "unknown model" in v["reason"]:
                bad.append(f"{c['model_id']}: {v['reason'][:100]}")
        check("R1 the catalogue's id for each core family's checkpoint is one the live core resolves", not bad, "; ".join(bad))


if __name__ == "__main__":
    raise SystemExit(main())
