#!/usr/bin/env python
"""Z-811: a load that fails must not leave the sparse attention word behind.

``_load_h3`` sets ``offload.shared_state["_attention"]`` to ``vsa`` or ``veda`` BEFORE it loads (engine_bridge.py 1301 to 1309). When the load then fails
(a missing file, an invalid grid, the Python loader guard G47's refusal of a NaN scale) there is no handle, so ``PipelineCache.release()`` returned early
(1694 and 1695) and the dense reset at its end (1706) never ran: the word stayed. The next job of a family whose loader sets nothing (LTX, Wan, the
images) then finished with ``attention_resolved`` = vsa and ``attention_source`` = engine, because the worker stamps every finished Python job with
``stamp_attention_record(result, family, legacy=True)`` (worker.py 1362) and ``attention_that_ran`` reads the engine's own word for it (4942 to 4945).
A receipt that names an attention that never ran is what Z-426 removed; this is the one path that put it back.

What this runs (CPU, no card, no checkpoint, no process started, torch is imported for ``ensure`` as the worker does):
  the REAL ``PipelineCache.ensure`` and ``release`` and the REAL ``stamp_attention_record`` of engine_bridge.py, with the memory manager module replaced by a
  stand-in that holds ``shared_state`` and fake loaders that do what ``_load_h3`` does (set the sparse word first, then return or raise). The file under test
  is executed as a submodule of ``app.engine`` under a name of its own, so the repo's module is never touched and a mutant never shares a global with it.
  C0  the premise: in ``_load_h3`` the word is set before ``model_factory`` is called (if that order ever changes this probe has nothing to pin)
  C2a a vsa load that fails with a missing file, then the next job of a plain family: its receipt says the dense word, source engine
  C2b ... a vsa load that fails with G47's sentence (a ValueError)
  C2c ... a veda load that fails with an invalid grid (a RuntimeError): the veda word does not stay either
  C3  control: a vsa load that succeeds keeps its word and the receipt says vsa (the reset must not run on success)
  C4  control: release() after that load puts the dense word back (the reset that already existed at 1706)
  C5  control: a plain load that fails changes nothing
  C7  a release() on a cache that never loaded anything prepares nothing and imports nothing (a cold worker holds no word, so there is nothing to reset)
The dense word of the stand-in is "dense-probe", which is no real mode, so a reset that writes a literal or None cannot be mistaken for the right one.
Then seven mutants of the file under test, each one counted text edit of the guard, each of which must turn at least one case red:
  Y1  the early return of release() does not reset (the pre-Z-811 behaviour)
  Y2  the reset writes the literal "flash"
  Y3  the reset also runs at the end of a successful ensure() (it wipes a good sparse word)
  Y4  the reset writes None
  Y5  the reset does nothing
  Y6  the reset runs for vsa only
  Y7  the reset prepares the engine to find its state (a cold worker would import the engine for nothing)

  python tools/ops/probe_attention_after_failed_load.py                 the cases on the real file, then the seven mutants
  python tools/ops/probe_attention_after_failed_load.py --file PATH     the same on another copy of engine_bridge.py (a file with no guard prints the red-before reading and skips the mutants)
  python tools/ops/probe_attention_after_failed_load.py --root TREE     import app.engine from another tree (the file under test still comes from --file)
Exit 0 only when every case holds and every mutant is killed.
"""
from __future__ import annotations

import argparse
import ast
import sys
import types
from pathlib import Path

def _root() -> Path:
    """The tree whose backend/ is imported: the one this file sits in, unless --root names another (a proof of a patch uses it to import the
    siblings of the file under test from a tree that is not this one)."""
    if "--root" in sys.argv[:-1]:
        return Path(sys.argv[sys.argv.index("--root") + 1]).resolve()
    return Path(__file__).resolve().parents[2]


ROOT = _root()
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:                                                        # noqa: BLE001
    pass

import app.engine                                                        # noqa: E402,F401  (the package the file under test is executed in)

DENSE = "dense-probe"
HELPER = "_reset_attention_state"
G47_SENTENCE = ("the W4A8 layer 'blocks.7.attn.qkv_proj' has a NaN E4M3 scale byte (0x7F) at row 0, group 3 of 'blocks.7.attn.qkv_proj.weight_s_rel' "
                "(the first in row-major order): the layer is damaged and is not read")
RESULTS: list[tuple[str, bool, str]] = []


def holds(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    return bool(ok)


def load_bridge(path: Path, tag: str):
    """engine_bridge.py (or a copy of it) executed as app.engine._bridge_under_test_<tag>."""
    name = f"app.engine._bridge_under_test_{tag}"
    mod = types.ModuleType(name)
    mod.__package__ = "app.engine"
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    return mod


class Engine:
    """The stand-in for the memory manager module the worker prepares: it holds ``shared_state`` and nothing else."""

    def __init__(self):
        self.shared_state = {"_attention": DENSE}


class Manager:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True

    def unload_all(self):
        pass


def install(mod, prepared: bool = True):
    """Fresh engine state on the module under test: the stand-in where engine_attention_state reads it, prepare_environment answering with it, the dense word fixed."""
    engine, calls = Engine(), []
    mod._modules.clear()
    if prepared:
        mod._modules["offload"] = engine

    def prepare():
        calls.append(1)
        return {"offload": engine}

    mod.prepare_environment = prepare
    mod._dense_attention_mode = lambda: DENSE
    mod._pending_loras.clear()
    return engine, calls


def handle_for(family: str) -> dict:
    return {"family": family, "pipeline": None, "pipe": {}, "offloadobj": Manager(), "interrupt": lambda: None}


def sparse_loader(engine, word: str, error: BaseException | None = None):
    """What _load_h3 does: the sparse word first (1301 to 1309), then the load, which returns the handle or raises."""
    def loader(note):
        engine.shared_state["_attention"] = word
        if error is not None:
            raise error
        return handle_for("zz_811_sparse")
    return loader


def plain_loader(note):
    return handle_for("zz_811_plain")                       # sets no attention word: LTX, Wan, the image families


def failing_plain_loader(note):
    raise FileNotFoundError("the file is missing")


def failed_then_receipt(mod, word: str, error: BaseException):
    engine, _calls = install(mod)
    cache = mod.PipelineCache()
    mod._LOADERS["zz_811_fail"] = sparse_loader(engine, word, error)
    mod._LOADERS["zz_811_plain"] = plain_loader
    refused = None
    try:
        cache.ensure("zz_811_fail")
    except BaseException as exc:                            # noqa: BLE001
        refused = exc
    cache.ensure("zz_811_plain")
    result = mod.stamp_attention_record({}, "zz_811_plain", None, legacy=True)
    return refused, result


def case(label: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
    except Exception as exc:                                # noqa: BLE001 - a case that cannot run is a red one, stated as such
        ok, detail = False, f"the case raised {type(exc).__name__}: {exc}"
    holds(f"{label}{name}", ok, detail)


def run_cases(mod, src: str, label: str) -> None:
    def c0():
        fn = next((n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "_load_h3"), None)
        if fn is None:
            return False, "no _load_h3 in the file"
        sets = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Assign)
                and any(ast.unparse(t).endswith("shared_state['_attention']") for t in n.targets)]
        loads = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "model_factory"]
        return bool(sets and loads and min(sets) < min(loads)), f"the word is set at line(s) {sets} of the file, model_factory is called at {loads}"

    def stale(word, error, expect_error_type):
        def run():
            refused, result = failed_then_receipt(mod, word, error)
            ok = (refused is error and type(refused) is expect_error_type
                  and result.get("attention_resolved") == DENSE and result.get("attention_source") == "engine")
            return ok, (f"load refused with {type(refused).__name__ if refused else None}; the next plain job's receipt says "
                        f"{result.get('attention_resolved')!r} / {result.get('attention_source')!r} (wanted {DENSE!r} / 'engine')")
        return run

    def c3():
        engine, _ = install(mod)
        cache = mod.PipelineCache()
        mod._LOADERS["zz_811_sparse"] = sparse_loader(engine, "vsa")
        cache.ensure("zz_811_sparse")
        result = mod.stamp_attention_record({}, "zz_811_sparse", None, legacy=True)
        ok = (engine.shared_state["_attention"] == "vsa" and result.get("attention_resolved") == "vsa" and result.get("attention_source") == "engine")
        return ok, f"after a good vsa load the word is {engine.shared_state['_attention']!r} and the receipt says {result.get('attention_resolved')!r}"

    def c4():
        engine, _ = install(mod)
        cache = mod.PipelineCache()
        mod._LOADERS["zz_811_sparse"] = sparse_loader(engine, "vsa")
        cache.ensure("zz_811_sparse")
        cache.release()
        return engine.shared_state["_attention"] == DENSE, f"after release() the word is {engine.shared_state['_attention']!r} (wanted {DENSE!r})"

    def c5():
        engine, _ = install(mod)
        cache = mod.PipelineCache()
        mod._LOADERS["zz_811_plain_fail"] = failing_plain_loader
        try:
            cache.ensure("zz_811_plain_fail")
        except FileNotFoundError:
            pass
        return engine.shared_state["_attention"] == DENSE, f"after a failed plain load the word is {engine.shared_state['_attention']!r}"

    def c7():
        _engine, calls = install(mod, prepared=False)
        mod.PipelineCache().release()
        return (not calls and "offload" not in mod._modules), f"prepare_environment calls={len(calls)}, engine in _modules={'offload' in mod._modules}"

    case(label, "C0 in _load_h3 the sparse word is set before model_factory loads", c0)
    case(label, "C2a a vsa load that fails (file missing): the next plain job's receipt is dense", stale("vsa", FileNotFoundError("the transformer file is missing"), FileNotFoundError))
    case(label, "C2b a vsa load that fails (G47's refusal): the next plain job's receipt is dense", stale("vsa", ValueError(G47_SENTENCE), ValueError))
    case(label, "C2c a veda load that fails (invalid grid): the next plain job's receipt is dense", stale("veda", RuntimeError("invalid grid for the transformer"), RuntimeError))
    case(label, "C3 control: a vsa load that succeeds keeps vsa", c3)
    case(label, "C4 control: release() after it puts the dense word back", c4)
    case(label, "C5 control: a plain load that fails changes nothing", c5)
    case(label, "C7 release() on a cache that never loaded prepares nothing", c7)


def mutate(src: str, old: str, new: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"[probe error] mutant anchor found {n} times, not once: {old[:80]!r}")
    return src.replace(old, new)


def mutants(src: str) -> list[tuple[str, str]]:
    assign = '    if isinstance(state, dict):\n        state["_attention"] = _dense_attention_mode()\n'
    return [
        ("Y1 the early return of release() does not reset",
         mutate(src, "            _reset_attention_state()            # Z-811: a failed load leaves the word and no handle\n            return\n", "            return\n")),
        ("Y2 the reset writes the literal flash",
         mutate(src, assign, '    if isinstance(state, dict):\n        state["_attention"] = "flash"\n')),
        ("Y3 the reset also runs at the end of a successful ensure",
         mutate(src, "            self.key = key\n        finally:\n", "            self.key = key\n            _reset_attention_state()\n        finally:\n")),
        ("Y4 the reset writes None",
         mutate(src, assign, '    if isinstance(state, dict):\n        state["_attention"] = None\n')),
        ("Y5 the reset does nothing",
         mutate(src, assign, "    if isinstance(state, dict):\n        pass\n")),
        ("Y6 the reset runs for vsa only",
         mutate(src, assign, '    if isinstance(state, dict) and state.get("_attention") == "vsa":\n        state["_attention"] = _dense_attention_mode()\n')),
        ("Y7 the reset prepares the engine to find its state",
         mutate(src, '    state = getattr(_modules.get("offload"), "shared_state", None)\n', '    state = getattr(prepare_environment()["offload"], "shared_state", None)\n')),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "backend" / "app" / "engine" / "engine_bridge.py"))
    ap.add_argument("--root", default=str(ROOT), help="the tree whose backend/ is imported (default: the tree this probe sits in)")
    args = ap.parse_args()
    path = Path(args.file).resolve()
    src = path.read_text(encoding="utf-8")
    import app.config as app_config
    app_config.set_profile_for_kind = lambda *_a, **_k: None        # the memory profile layers are not under test here: ensure() calls it, nothing of the profiles changes
    run_cases(load_bridge(path, "real"), src, "")
    killed: list[tuple[str, bool]] = []
    if f"def {HELPER}(" in src:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="probe_attention_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None) as tmp:
            for i, (name, text) in enumerate(mutants(src)):
                p = Path(tmp) / f"engine_bridge_y{i + 1}.py"
                p.write_text(text, encoding="utf-8")
                before = len(RESULTS)
                try:
                    run_cases(load_bridge(p, f"y{i + 1}"), text, f"[{name.split()[0]}] ")
                except SystemExit:
                    raise
                except Exception as exc:                        # noqa: BLE001 - a mutant that cannot even load is a kill, stated as such
                    holds(f"[{name.split()[0]}] the mutant loaded", False, f"{type(exc).__name__}: {exc}")
                red = [r for r in RESULTS[before:] if not r[1]]
                killed.append((name, bool(red)))
                del RESULTS[before:]                            # the mutant's own reds are expected, so they leave the tally
                holds(f"mutant {name}: at least one case goes red", bool(red), f"{len(red)} case(s) red" if red else "SURVIVED")
    else:
        print(f"[note] {path.name} has no {HELPER}(): this is the red-before reading, the mutants are not built")
    fails = [r for r in RESULTS if not r[1]]
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and not ok else ""))
    print(f"\n{len(RESULTS) - len(fails)} PASS / {len(fails)} FAIL; {sum(1 for _n, k in killed if k)} of {len(killed)} mutants killed")
    print("[VERDICT: GREEN]" if not fails and killed else "[VERDICT: RED]")
    if not fails and killed:
        print("ALL PASS")
    return 0 if (not fails and killed) else 1


if __name__ == "__main__":
    sys.exit(main())
