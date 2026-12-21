"""MMGP is off every job path: no module under backend/app imports it, and none tries to at runtime
(handoff 2026-12-20, Section 2).

The Python memory manager (``mmgp``: offload, its allocator, safetensors2) served the Python pipelines. Every model stage is the
native core's now, so nothing on a job path may import it. CPU only: no card, no checkpoint, no core.

  A  source: the vendored package is absent from the tree (``backend/engine/mmgp``); no module under backend/app imports the
     memory manager in any form - ``import mmgp``, ``from mmgp import x``, ``from engine.mmgp import x``, ``from engine import mmgp``,
     or ``importlib.import_module("mmgp...")`` - at module level or inside a function; no requirements file lists it; and
     (Section 2.3) no module under backend/app reaches the vendored engine at all: no import of one of its modules by the tree's
     top-level names (``shared``, ``models``, ``defaults``, ``postprocessing``, ``engine``), no path put on ``sys.path``, no read of
     the manager out of ``sys.modules``. Its text sheets are read from their files with ast, never imported. The outpaint helper
     chain the native media library is ported from (native/tools/media_reference.py, an oracle) is the reference's, text for text.
  B  runtime, under an import blocker (a sitecustomize on the subprocess's path refuses the vendored engine's top-level
     names - mmgp, engine, shared, models - and records every attempt): the gateway package, the worker, the bridge, the H3
     pre-stage and the ipc package import; a job goes through the real gateway request, the real dispatch, the real client
     and the mock core (probe_native_only_generate); the real worker's run_job runs its standalone jobs and its teardown
     (probe_standalone_terminal_events); an LTX job with a guide clip and outpaint options goes through the real dispatch
     seam as far as staging; the Prompt+ reference sheets are read to their templates (probe_prompt_plus_instructions). Each
     run must pass and leave the blocker's log empty.
  C  the gate catches what it is for: against a planted ``mmgp`` and ``engine.mmgp`` that import fine without the blocker,
     the blocker refuses both and records the attempts; and the source check reads every import form.

    python tools/ops/probe_mmgp_free.py
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
APP = BACKEND / "app"
MMGP = re.compile(r"^(mmgp|engine\.mmgp)(\.|$)")
BY_NAME = re.compile(r"""import_module\(\s*['"](mmgp|engine\.mmgp)[.'"]""")
# the vendored engine tree's top-level names (backend/engine: models, shared, defaults, postprocessing, and mmgp's own alias "engine")
ENGINE_TOP = re.compile(r"^(shared|models|defaults|postprocessing|engine)(\.|$)")
ENGINE_BY_NAME = re.compile(r"""import_module\(\s*['"](shared|models|defaults|postprocessing|engine)[.'"]""")
MODULE_TABLE = re.compile(r"""sys\.modules\s*(?:\.get\(\s*|\[\s*)['"](mmgp|engine\.mmgp)(?:\.|['"])""")
SYS_PATH = re.compile(r"\bsys\.path\.(?:insert|append|extend)\([^\n]*")
# the one path write that is the gateway's own: main.py puts the backend root on the path so `app` imports when it is started as a script
OWN_PATH = "sys.path.insert(0, _BACKEND_ROOT)"
BLOCKED = ("mmgp", "engine", "shared", "models")
SITE = '''"""Installed by probe_mmgp_free.py: refuse the vendored memory manager and the vendored engine, and record every attempt."""
import os
import sys

_LOG = os.environ.get("ZETHUS_IMPORT_BLOCK_LOG", "")
_ROOTS = %r


class _Refuse:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _ROOTS:
            if _LOG:
                with open(_LOG, "a", encoding="utf-8") as handle:
                    handle.write(fullname + "\\n")
            raise ImportError("blocked by the MMGP-free gate: " + fullname)
        return None


if os.environ.get("ZETHUS_IMPORT_BLOCK", "1") != "0":
    sys.meta_path.insert(0, _Refuse())
''' % (BLOCKED,)
PASSED = FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASSED, FAILED
    PASSED, FAILED = PASSED + (1 if ok else 0), FAILED + (0 if ok else 1)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""), flush=True)


def read(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def mmgp_imports(node: ast.AST) -> list[str]:
    """The memory-manager modules one import statement names."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names if MMGP.match(alias.name)]
    if isinstance(node, ast.ImportFrom) and node.module in ("", "engine"):
        return ["engine.mmgp"] if any(alias.name == "mmgp" for alias in node.names) else []
    if isinstance(node, ast.ImportFrom):
        return [node.module] if MMGP.match(node.module or "") else []
    return []


def source_hits(text: str) -> list[str]:
    return sorted({m for n in ast.walk(ast.parse(text)) for m in mmgp_imports(n)} | set(BY_NAME.findall(text)))


def engine_imports(node: ast.AST) -> list[str]:
    """The vendored engine's modules one absolute import statement names by the tree's top-level name."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names if ENGINE_TOP.match(alias.name)]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module] if ENGINE_TOP.match(node.module) else []
    return []


def engine_hits(text: str) -> list[str]:
    """Every way a module reaches the vendored engine: an import by its top-level name, a path on sys.path, the manager read from the module table."""
    hits = {m for n in ast.walk(ast.parse(text)) for m in engine_imports(n)}
    hits |= set(ENGINE_BY_NAME.findall(text)) | set(MODULE_TABLE.findall(text))
    if any(OWN_PATH not in write for write in SYS_PATH.findall(text)):
        hits.add("sys.path")
    return sorted(hits)


# -- A. the source ------------------------------------------------------------------------------------------------
print("== A: the source under backend/app ==")
offenders = [f"{path.relative_to(ROOT).as_posix()}: {', '.join(hits)}"
             for path in sorted(APP.rglob("*.py")) for hits in [source_hits(read(path))] if hits]
check("A1 no module under backend/app imports the memory manager, in any form, at module level or in a function",
      not offenders, "; ".join(offenders))
listed = [path.relative_to(ROOT).as_posix() for path in sorted(BACKEND.glob("requirements*.txt")) if re.search(r"(?i)mmgp", read(path))]
check("A2 no requirements file lists it", not listed, ", ".join(listed))
vendored = BACKEND / "engine" / "mmgp"
check("A4 the vendored memory manager is absent from the tree (no backend/engine/mmgp package, no mmgp alias package beside it)",
      not any(vendored.rglob("*.py")) and not any(vendored.rglob("*.pyc"))
      and not list((BACKEND / "engine").glob("mmgp*")) and not (BACKEND / "mmgp.py").exists(),
      f"still present: {[str(p.relative_to(ROOT)) for p in vendored.rglob('*')][:6]}")
reaching = [f"{path.relative_to(ROOT).as_posix()}: {', '.join(hits)}"
            for path in sorted(APP.rglob("*.py")) for hits in [engine_hits(read(path))] if hits]
check("A5 no module under backend/app reaches the vendored engine: no import by the tree's top-level names, no path on sys.path, "
      "no read of the manager out of sys.modules", not reaching, "; ".join(reaching))
# the gateway has no outpaint code (owner, 2026-12-20: the video models need none); the arithmetic the native media library is
# ported from is the oracle native/tools/media_reference.py, whose helper chain is a copy of the reference's and must stay so
CHAIN = ("parse_outpainting_ratio", "_split_outpainting_padding", "resolve_outpainting_dims",
         "_quantize_outpainting_axis", "get_outpainting_frame_location")
ORACLE = ROOT / "native" / "tools" / "media_reference.py"


def function_texts(text: str, names: tuple) -> dict:
    """{name: source text} of the top-level functions called ``names``, read with ast (the module is never imported)."""
    found = {}
    text = text.replace("\r\n", "\n")
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            found[node.name] = ast.get_source_segment(text, node)
    return found


ours = function_texts(read(ORACLE), CHAIN)
reference = function_texts(read(BACKEND / "engine" / "shared" / "utils" / "utils.py"), CHAIN)
check("A3 the oracle's helper chain (native/tools/media_reference.py) is the reference's, function for function and text for text",
      ours == reference and len(ours) == len(CHAIN),
      f"copied {sorted(ours)}; reference {sorted(reference)}; differing {sorted(k for k in CHAIN if ours.get(k) != reference.get(k))}")

# -- B. runtime under the blocker --------------------------------------------------------------------------------
print("== B: runtime, with the memory manager and the vendored engine refused ==")
WORK = Path(tempfile.mkdtemp(prefix="mmgp_free_", dir=os.environ.get("TMPDIR") or None))
(WORK / "sitecustomize.py").write_text(SITE, encoding="utf-8")


def run(label: str, args: list[str], cwd: Path, *, blocked: bool = True, extra_path: Path | None = None) -> tuple[int, list[str], str]:
    """(exit code, the attempts the blocker recorded, the tail of the output) of one interpreter run."""
    log = WORK / f"{label}.log"
    if log.exists():
        log.unlink()
    env = dict(os.environ, ZETHUS_IMPORT_BLOCK_LOG=str(log), ZETHUS_IMPORT_BLOCK="1" if blocked else "0",
               TEMP=str(ROOT / "Temp"), TMP=str(ROOT / "Temp"))
    first = [str(WORK)] + ([str(extra_path)] if extra_path else [])
    env["PYTHONPATH"] = os.pathsep.join(first + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    try:
        done = subprocess.run([sys.executable, *args], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=420,
                              encoding="utf-8", errors="replace")
        code, out = done.returncode, done.stdout + done.stderr
    except subprocess.TimeoutExpired as exc:
        code, out = 99, (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")
    attempts = sorted(set(read(log).split())) if log.exists() else []
    return code, attempts, out[-600:]


code, attempts, tail = run("imports", ["-c", "import app.main, app.engine.worker, app.engine.engine_bridge, app.engine.h3_hybrid; "
                                       "import app.engine.ipc.routing, app.engine.ipc.native_client; print('imported')"], BACKEND)
check("B1 the gateway package, the worker, the bridge, the H3 pre-stage and the ipc package import with the memory manager refused",
      code == 0 and not attempts, f"exit {code}; attempts {attempts}; {tail[-300:]}")
code, attempts, tail = run("native_only", ["tools/ops/probe_native_only_generate.py", "--no-receipt"], ROOT)
check("B2 a job through the real gateway request, the real dispatch, the real client and the mock core passes under the blocker",
      code == 0 and not attempts, f"exit {code}; attempts {attempts}; {tail[-300:]}")
code, attempts, tail = run("standalone", ["tools/ops/probe_standalone_terminal_events.py", "--no-receipt"], ROOT)
check("B3 the real worker's run_job (its standalone jobs and its teardown) passes under the blocker",
      code == 0 and not attempts, f"exit {code}; attempts {attempts}; {tail[-300:]}")
# an LTX job with a V/VG guide clip used to reach an outpaint decision whose helper chain was imported lazily from the
# reference package (torchvision at its top). The gateway has no outpaint code now: the same job goes through the real dispatch
# seam, as far as its first staging call, and attaches nothing for it
LTX_GUIDE_JOB = (
    "import base64, io, sys\n"
    "from PIL import Image\n"
    "from app.engine import engine_bridge as eb\n"
    "buf = io.BytesIO(); Image.new('RGB', (768, 1024), (20, 140, 220)).save(buf, format='PNG')\n"
    "job = {'job_id': 'j-outpaint', 'model_id': 'ltx-2.5-22b-distilled_diffusion_model_int8_convrot', 'resolution': '1280x720',\n"
    "       'guide_frames': [base64.b64encode(buf.getvalue()).decode('ascii')], 'guide_mode': 'V',\n"
    "       'outpaint_enabled': True, 'outpaint_fit_aspect': True, 'outpaint_margins': [0.0, 0.0, 25.0, 25.0]}\n"
    "class Staged(Exception):\n"
    "    pass\n"
    "def staged(*args, **kw):\n"
    "    raise Staged()\n"
    "Decision = type('Decision', (), {'mode': 'native', 'reason': '', 'camera_motion': False, 'hybrid_components': (),\n"
    "                                 'as_dict': lambda self: {'mode': 'native', 'reason': ''}})\n"
    "eb.route_for = lambda *a, **k: Decision()\n"
    "for name in ('_native_wan22_prestage', 'native_dit2d_prestage', 'core_text_prestage', 'hybrid_prestage',\n"
    "             'first_frame_pixels_prestage', 'last_frame_pixels_prestage'):\n"
    "    setattr(eb, name, staged)\n"
    "reached = False\n"
    "try:\n"
    "    eb._dispatch_generate(job, emit=lambda event: None, core_capabilities={})\n"
    "except Staged:\n"
    "    reached = True\n"
    "print('DISPATCH', reached, job.get('_attached_loras'), [n for n in dir(eb) if 'outpaint' in n.lower()], 'torch' in sys.modules)\n"
)
code, attempts, tail = run("ltx_outpaint", ["-c", LTX_GUIDE_JOB], BACKEND)
check("B4 an LTX job with a guide clip and outpaint options goes through the real dispatch seam with the vendored engine refused "
      "and loads no torch: it reaches staging, attaches no adapter, and the bridge defines no outpaint name",
      code == 0 and not attempts and "DISPATCH True [] [] False" in tail,
      f"exit {code}; attempts {attempts}; {tail[-300:]}")
# the reference sheets through the gateway's own reader, for every family and kind it routes (the template probe compares them with the
# reference by importing it, which the blocker refuses by design: tools/ops/probe_prompt_plus_instructions.py runs outside the blocker)
SHEETS = (
    "from app.engine import prompt_plus as pp\n"
    "cases = [('qwen21_turbo', 'image', {}), ('qwen21_turbo', 'image', {'cutout': True}), ('qwen21_turbo', 'image', {'has_image': True}),\n"
    "         ('wan22', 'video', {}), ('wan22', 'video', {'is_i2v': True}), ('ltx25_uncensored', 'video', {}),\n"
    "         ('ltx25_uncensored', 'video', {'is_i2v': True}), ('h3_fl2va', 'video', {}), ('ph3_image', 'image', {})]\n"
    "texts = [pp.instructions(family=key[0], kind=key[1], **key[2]) for key in cases]\n"
    "assert all(isinstance(text, str) and len(text) > 80 for text in texts), [len(t) for t in texts]\n"
    "assert pp.CUTOUT_TARGET in texts[1] and pp.CUTOUT_TARGET not in texts[0]\n"
    "assert texts[7] == pp.H3_FL2VA_PROMPT_INFOS and texts[8] == pp.H3_IMAGE_PROMPT_INSTRUCTIONS\n"
    "print('SHEETS', len(texts))\n"
)
code, attempts, tail = run("prompt_plus_sheets", ["-c", SHEETS], BACKEND)
check("B5 the Prompt+ reference sheets are read for every family and kind with the vendored engine refused (read from the files, never imported)",
      code == 0 and not attempts and "SHEETS 9" in tail, f"exit {code}; attempts {attempts}; {tail[-300:]}")

# -- C. the gate catches what it is for --------------------------------------------------------------------------
print("== C: the gate's own proofs ==")
PLANTED = WORK / "planted"
for rel in ("mmgp/__init__.py", "engine/__init__.py", "engine/mmgp/__init__.py"):
    (PLANTED / rel).parent.mkdir(parents=True, exist_ok=True)
    (PLANTED / rel).write_text("", encoding="utf-8")
code, attempts, tail = run("control_open", ["-c", "import app, mmgp, engine.mmgp"], BACKEND, blocked=False, extra_path=PLANTED)
check("C1 without the blocker the planted mmgp and engine.mmgp import (so the refusal below is the blocker's doing)",
      code == 0, f"exit {code}; {tail[-300:]}")
code, attempts, tail = run("control", ["-c", "import app\nfor name in ('mmgp', 'engine.mmgp'):\n    try:\n        __import__(name)\n"
                                       "    except ImportError as exc:\n        print(name, '->', exc)\n"], BACKEND, extra_path=PLANTED)
check("C2 with the blocker both are refused and both attempts are recorded",
      code == 0 and attempts == ["engine", "mmgp"] and "MMGP-free gate" in tail, f"exit {code}; attempts {attempts}; {tail[-200:]}")
check("C3 the source check reads every import form and nothing else",
      source_hits("import mmgp\nfrom engine.mmgp import safetensors2\nfrom engine import mmgp\nfrom . import mmgp\n"
                  "import importlib\nm = importlib.import_module('mmgp.offload')\n"
                  "import app.engine.worker\nfrom shared import kernels\nfrom engine import offload\n") == ["engine.mmgp", "mmgp"],
      str(source_hits("import mmgp\nfrom engine.mmgp import safetensors2\nfrom engine import mmgp\nfrom . import mmgp\n"
                      "import importlib\nm = importlib.import_module('mmgp.offload')\n"
                      "import app.engine.worker\nfrom shared import kernels\nfrom engine import offload\n")))
check("C4 the source check names a module that imports the memory manager when one is planted",
      source_hits("def load(job):\n    import mmgp\n") == ["mmgp"]
      and source_hits("from engine.mmgp import safetensors2\n") == ["engine.mmgp"]
      and source_hits("import importlib\nimportlib.import_module('engine.mmgp.safetensors2')\n") == ["engine.mmgp"]
      and source_hits("import app.engine.worker\nfrom shared import kernels\n") == [], "a planted import was not read")
drifted = read(BACKEND / "engine" / "shared" / "utils" / "utils.py").replace(
    "    if source_ratio < target_ratio:", "    if source_ratio <= target_ratio:", 1)
check("C6 the engine check reads every form and nothing else",
      engine_hits("import app.engine.worker\nfrom .. import config\nimport os\nfrom app import config\n") == []
      and engine_hits("from shared.attention import ATTENTION_MODE_AVAILABILITY\nimport models\n") == ["models", "shared.attention"]
      and engine_hits("import importlib\nimportlib.import_module('models.qwen21.enhancer')\n") == ["models"]
      and engine_hits("root = str(config.REFERENCE_ENGINE_ROOT)\nsys.path.insert(0, root)\n") == ["sys.path"]
      and engine_hits('import sys\nmanager = sys.modules.get("mmgp.offload")\n') == ["mmgp"]
      and engine_hits("if str(BACKEND) not in sys.path:\n    sys.path.insert(0, _BACKEND_ROOT)\n") == []
      and engine_hits("import sys\nsys.path.append(str(root / 'engine'))\n") == ["sys.path"],
      str([engine_hits("from shared.attention import X\nimport models\n"), engine_hits("import sys\nsys.path.insert(0, root)\n"),
           engine_hits('import sys\nsys.modules.get("mmgp.offload")\n')]))
check("C5 the text parity reads a one-character drift red and names its function",
      drifted.count("if source_ratio <= target_ratio:") == 1
      and [k for k in CHAIN if function_texts(drifted, CHAIN).get(k) != ours.get(k)] == ["resolve_outpainting_dims"],
      "a drifted reference read as equal to the copy")

print(f"\n{'ALL PASS' if FAILED == 0 else str(FAILED) + ' FAILED'}: {PASSED} passed")
sys.exit(1 if FAILED else 0)
