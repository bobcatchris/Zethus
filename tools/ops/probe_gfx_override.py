"""CPU probe (hygiene only, no GPU, no torch): the worker's start-up environment applies the RDNA3 default
``HSA_OVERRIDE_GFX_VERSION=11.0.0`` only to a host whose AMD GPUs are gfx11.

Why: on gfx1201 (RX 9070 XT, Linux) the override makes ROCm load gfx1100 code objects, the runtime's own copy kernels included, and the first
kernel of a library module the process had not touched yet never came back. The first picture encode (the worker's encode child, 120 s and killed)
sat in ``hipLaunchKernel`` -> ``hsa_executable_freeze`` -> the blit copy's signal wait (gdb, two dumps 30 s apart). The same encode with the
override left out takes 8.8 s on the card (encoder load 5.0 s, encode 2.4 s).

  A  ``amd_gpu_targets`` reads ``gfx_target_version`` from a KFD-style topology: the CPU nodes (0) are skipped, every GPU is listed, a missing
     folder, a node without a properties file and a garbled value give nothing for that node.
  B  ``gfx_override_applies``: gfx11 hosts (any number of them) yes; no AMD GPU listed (Windows, an NVIDIA host) yes, as it always was; gfx12,
     gfx10, gfx9 and a mix of gfx11 with anything else no.
  C  ``rocm_environment_defaults``: for a host that does not qualify it loses exactly the override and keeps every other default as it was; for a
     host that does it is ``_ROCM_ENV_DEFAULTS`` itself; the table is never edited.
  D  ``set_environment_defaults`` in a child process on a fixture topology: gfx12 gets no override, gfx11 and "no GPU listed" get 11.0.0, a value
     the operator set is left alone either way; applying the defaults does not import torch.
  E  this host's own topology (reported); where it lists a GPU that is not gfx11, a clean child gets no override.
  F  the gateway side stays torch-free.
  G  mutants: a probe that cannot fail proves nothing; each wrong implementation below must be caught by at least one check above.
  H  ``rocm_flash_supported``: the from-scratch WMMA flash kernel (``hip_flash.py``) is gfx11 code; gfx11 names yes (RDNA3, RDNA3.5, with or
     without the ``:sramecc:xnack`` suffix), gfx12, gfx10, gfx9 and an unreadable name no.
  I  ``_dense_attention_mode`` on stand-in torch builds: a gfx11 ROCm card starts from "flash", a gfx12 one and a ROCm card that cannot be read
     from "sdpa" (the engine used to say "flash" on any ROCm card), and no torch keeps the old answer.
  J  ``describe_gpu`` (what the page offers) asks the same rule.
  The environment part of C: a host that does not qualify also gets ``WGP_HIP_FLASH=0``, so the legacy route never asks a gfx12 card for the kernel.

    python tools/ops/probe_gfx_override.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as eb              # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

VAR = "HSA_OVERRIDE_GFX_VERSION"
GFX1100, GFX1101, GFX1102, GFX1151, GFX1201, GFX1030, GFX900 = 110000, 110001, 110002, 110501, 120001, 100300, 90000
FIXTURES = ROOT / "Temp" / f"probe_gfx_override_{os.getpid()}"

failures = 0
_scope: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    if _scope:                       # inside a mutant run: only collect what fails
        if not ok:
            _scope.append(label)
        return
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def skip(label: str, detail: str = "") -> None:
    print(f"[SKIP] {label}" + (f"  -- {detail}" if detail else ""))


def topology(name: str, nodes: list) -> Path:
    """A fixture topology: ``nodes`` lists each node's properties text (None: a node folder without a properties file)."""
    root = FIXTURES / name
    root.mkdir(parents=True, exist_ok=True)
    for index, text in enumerate(nodes):
        node = root / str(index)
        node.mkdir(exist_ok=True)
        if text is not None:
            (node / "properties").write_text(text, encoding="utf-8")
    return root


def props(target: int, name: str = "gpu") -> str:
    return f"cpu_cores_count {0 if target else 8}\nsimd_count {0 if not target else 128}\nname {name}\ngfx_target_version {target}\nvendor_id {4098 if target else 0}\n"


def fake_torch(hip: str, arch: str | None = None, raises: bool = False):
    """A stand-in for ``torch`` that answers what ``_dense_attention_mode`` reads: ``version.hip`` and the device's ``gcnArchName``."""
    module = types.ModuleType("torch")
    module.version = types.SimpleNamespace(hip=hip, cuda=None)

    def device_properties(index):
        if raises:
            raise RuntimeError("no HIP device")
        return types.SimpleNamespace(gcnArchName=arch)

    module.cuda = types.SimpleNamespace(get_device_properties=device_properties)
    return module


def mode_with(module) -> str:
    """``eb._dense_attention_mode()`` with ``module`` standing in for torch (None: torch cannot be imported); sys.modules is put back."""
    missing = object()
    saved = sys.modules.get("torch", missing)
    sys.modules["torch"] = module
    try:
        return eb._dense_attention_mode()
    except Exception as err:
        return f"raised {type(err).__name__}"
    finally:
        if saved is missing:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved


def run_checks(prefix: str = "") -> None:
    """Checks A to C and H to J against whatever ``eb`` currently holds (the mutants replace parts of it)."""
    p = (lambda text: prefix + text)
    fixture_cpu_and_gpu = topology("cpu_gpu", [props(0, "cpu"), props(GFX1201, "Radeon RX 9070 XT")])
    check(eb.amd_gpu_targets(fixture_cpu_and_gpu) == [GFX1201], p("A: a CPU node (0) is skipped and the GPU listed"),
          str(eb.amd_gpu_targets(fixture_cpu_and_gpu)))
    two = topology("two_gpus", [props(0, "cpu"), props(GFX1100), props(GFX1201)])
    check(sorted(eb.amd_gpu_targets(two)) == [GFX1100, GFX1201], p("A: every GPU is listed"), str(eb.amd_gpu_targets(two)))
    check(eb.amd_gpu_targets(FIXTURES / "does_not_exist") == [], p("A: a topology folder that is not there lists nothing"))
    odd = topology("odd", [None, "gfx_target_version notanumber\n", "gfx_target_version\n", "name only\n", props(GFX1101)])
    check(eb.amd_gpu_targets(odd) == [GFX1101], p("A: a node with no properties file or a garbled value lists nothing"), str(eb.amd_gpu_targets(odd)))

    table = [("one RDNA3 card (gfx1100)", [GFX1100], True), ("RDNA3 siblings (gfx1101, gfx1102)", [GFX1101, GFX1102], True),
             ("RDNA3.5 (gfx1151)", [GFX1151], True), ("no AMD GPU listed (Windows, an NVIDIA host)", [], True),
             ("RDNA4 (gfx1201)", [GFX1201], False), ("RDNA2 (gfx1030)", [GFX1030], False), ("GCN5 (gfx900)", [GFX900], False),
             ("gfx11 first, then gfx12", [GFX1100, GFX1201], False), ("gfx12 first, then gfx11", [GFX1201, GFX1100], False)]
    for label, targets, want in table:
        got = eb.gfx_override_applies(targets)
        check(got is want, p(f"B: {label}: the override {'applies' if want else 'does not apply'}"), f"{targets} -> {got}")

    before = json.dumps(eb._ROCM_ENV_DEFAULTS, sort_keys=True)
    odd_host = eb.rocm_environment_defaults([GFX1201])
    check(VAR not in odd_host, p("C: a gfx12 host's defaults carry no gfx override"), str(odd_host.get(VAR)))
    kept = {k: v for k, v in eb._ROCM_ENV_DEFAULTS.items() if k != VAR}
    kept["WGP_HIP_FLASH"] = "0"
    check(odd_host.get("WGP_HIP_FLASH") == "0", p("C: a gfx12 host's defaults switch the RDNA3 WMMA flash kernel off"), str(odd_host.get("WGP_HIP_FLASH")))
    check(odd_host == kept, p("C: ... and every other default exactly as it was"), f"{len(odd_host)} of {len(kept)}")
    check(eb.rocm_environment_defaults([GFX1100]) == eb._ROCM_ENV_DEFAULTS, p("C: a gfx11 host's defaults are the table itself"))
    check(eb.rocm_environment_defaults([]) == eb._ROCM_ENV_DEFAULTS, p("C: a host listing no AMD GPU gets the table itself"))
    check(eb.rocm_environment_defaults([GFX1100, GFX1201]) == kept, p("C: a gfx11 + gfx12 host gets no override and no WMMA flash"))
    check(eb.rocm_environment_defaults([GFX1100]).get("WGP_HIP_FLASH") == "1", p("C: a gfx11 host keeps the WMMA flash kernel on"))
    check(json.dumps(eb._ROCM_ENV_DEFAULTS, sort_keys=True) == before and eb._ROCM_ENV_DEFAULTS.get(VAR) == "11.0.0"
          and eb._ROCM_ENV_DEFAULTS.get("WGP_HIP_FLASH") == "1",
          p("C: the table is never edited (11.0.0 and WGP_HIP_FLASH=1 stay the defaults it documents)"))

    flash_table = [("gfx1100", True), ("gfx1100:sramecc-:xnack-", True), ("gfx1101", True), ("gfx1102", True), ("gfx1151", True), ("GFX1100", True),
                   ("gfx1200", False), ("gfx1201", False), ("gfx1201:sramecc+:xnack-", False), ("gfx1030", False), ("gfx942", False),
                   ("gfx90a:sramecc+:xnack-", False), ("gfx900", False), ("", False)]
    for arch, want in flash_table:
        check(eb.rocm_flash_supported(arch) is want, p(f"H: {arch or 'an unreadable name'}: the WMMA flash kernel is {'supported' if want else 'not supported'}"),
              str(eb.rocm_flash_supported(arch)))

    modes = [("a gfx1100 ROCm card", fake_torch("7.2.4", "gfx1100:sramecc-:xnack-"), "flash"), ("a gfx1151 ROCm card", fake_torch("7.2.4", "gfx1151"), "flash"),
             ("a gfx1201 ROCm card (RX 9070 XT)", fake_torch("7.2.4", "gfx1201:sramecc+:xnack-"), "sdpa"),
             ("a gfx1030 ROCm card", fake_torch("6.3.3", "gfx1030"), "sdpa"), ("a ROCm card that cannot be read", fake_torch("7.2.4", raises=True), "sdpa"),
             ("no torch at all", None, "flash")]
    for label, module, want in modes:
        got = mode_with(module)
        check(got == want, p(f"I: {label}: the engine's attention starts from {want!r}"), str(got))
    worker_source = (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
    check("engine_bridge.rocm_flash_supported(" in worker_source and '"gfx11" in str(' not in worker_source,
          p("J: describe_gpu asks the same rule (one source for the page and the engine)"))


CHILD = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    f"sys.path.insert(0, {str(ROOT / 'backend')!r})\n"
    "from app.engine import engine_bridge as eb\n"
    "if len(sys.argv) > 1:\n"
    "    eb._KFD_NODES = Path(sys.argv[1])\n"
    "eb.set_environment_defaults()\n"
    f"print(json.dumps({{'value': os.environ.get({VAR!r}), 'miopen': os.environ.get('MIOPEN_FIND_MODE'), 'torch': 'torch' in sys.modules}}))\n"
)


def child(topology_dir: Path | None, operator: str | None = None) -> dict:
    env = dict(os.environ)
    env.pop(VAR, None)
    if operator is not None:
        env[VAR] = operator
    argv = [sys.executable, "-c", CHILD] + ([str(topology_dir)] if topology_dir is not None else [])
    out = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else {"error": out.stderr[-300:]}


def child_checks() -> None:
    gfx12 = topology("child_gfx12", [props(0, "cpu"), props(GFX1201)])
    gfx11 = topology("child_gfx11", [props(0, "cpu"), props(GFX1100)])
    empty = topology("child_none", [props(0, "cpu")])
    clean12, clean11, clean_none = child(gfx12), child(gfx11), child(empty)
    check(clean12.get("value") is None, "D: a clean environment on a gfx12 host gets no override", str(clean12))
    check(clean12.get("miopen") == "FAST", "D: ... and still gets the other defaults", str(clean12))
    check(clean11.get("value") == "11.0.0", "D: a clean environment on a gfx11 host gets 11.0.0, as before", str(clean11))
    check(clean_none.get("value") == "11.0.0", "D: a host listing no AMD GPU keeps the default, as before", str(clean_none))
    check(child(gfx12, "10.3.0").get("value") == "10.3.0", "D: a value the operator set is left alone on a gfx12 host")
    check(child(gfx11, "10.3.0").get("value") == "10.3.0", "D: ... and on a gfx11 host")
    check(not any(c.get("torch", True) for c in (clean12, clean11, clean_none)), "D: applying the defaults does not import torch")


try:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    run_checks()
    child_checks()

    # -- E ------------------------------------------------------------------------------------------------------
    host = eb.amd_gpu_targets()
    print(f"[INFO] this host's topology lists: {host or 'no AMD GPU'}")
    if not host:
        skip("E: this host lists no AMD GPU (no /sys/class/kfd here)")
    elif eb.gfx_override_applies(host):
        skip("E: this host's GPUs are all gfx11; the override applies here, as it always did")
        check(child(None).get("value") == "11.0.0", "E: a clean child on this host gets 11.0.0")
    else:
        got = child(None)
        check(got.get("value") is None, f"E: a clean child on this host ({host}) gets no override", str(got))

    # -- F ------------------------------------------------------------------------------------------------------
    check("torch" not in sys.modules, "F: the gateway side stays torch-free")

    # -- G: mutants -----------------------------------------------------------------------------------------------
    real = {name: getattr(eb, name) for name in ("gfx_override_applies", "amd_gpu_targets", "rocm_flash_supported", "_dense_attention_mode",
                                                 "rocm_environment_defaults")}
    real_applies, real_targets, real_flash, real_mode, real_defaults = (real[k] for k in (
        "gfx_override_applies", "amd_gpu_targets", "rocm_flash_supported", "_dense_attention_mode", "rocm_environment_defaults"))

    def targets_with_cpu(nodes=None):
        found = []
        try:
            entries = sorted((eb._KFD_NODES if nodes is None else nodes).iterdir())
        except OSError:
            return found
        for entry in entries:
            try:
                text = (entry / "properties").read_text()
            except OSError:
                continue
            for line in text.splitlines():
                key, _, value = line.partition(" ")
                if key == "gfx_target_version" and value.strip().isdigit():
                    found.append(int(value))
                    break
        return found

    def mode_flash_on_any_rocm():
        import torch
        return "flash" if getattr(torch.version, "hip", None) else real_mode()

    def mode_unreadable_flash():
        import torch
        if getattr(torch.version, "hip", None):
            try:
                return "flash" if real_flash(str(torch.cuda.get_device_properties(0).gcnArchName)) else "sdpa"
            except Exception:
                return "flash"
        return real_mode()

    def defaults_override_only(targets=None):
        defaults = dict(eb._ROCM_ENV_DEFAULTS)
        if not real_applies(targets):
            defaults.pop(VAR, None)
        return defaults

    def all_targets(targets=None):
        return real_targets() if targets is None else targets

    mutants = {
        "always applies": {"gfx_override_applies": lambda targets=None: True},
        "never applies": {"gfx_override_applies": lambda targets=None: False},
        "applies when any GPU is gfx11 (any, not all)": {"gfx_override_applies": lambda targets=None: any(t // 10000 == 11 for t in all_targets(targets))},
        "judges only the first GPU": {"gfx_override_applies": lambda targets=None: all(t // 10000 == 11 for t in all_targets(targets)[:1])},
        "treats every major from 11 up as RDNA3": {"gfx_override_applies": lambda targets=None: all(t // 10000 >= 11 for t in all_targets(targets))},
        "judges by the minor version, not the major": {"gfx_override_applies": lambda targets=None: all(t // 100 % 100 == 0 for t in all_targets(targets))},
        "counts the CPU nodes (0) as GPUs": {"amd_gpu_targets": targets_with_cpu},
        "the WMMA flash kernel is supported on every card": {"rocm_flash_supported": lambda arch: True},
        "the WMMA flash kernel is supported on no card": {"rocm_flash_supported": lambda arch: False},
        "the WMMA flash kernel is judged by any gfx1x prefix": {"rocm_flash_supported": lambda arch: str(arch).lower().startswith("gfx1")},
        "the WMMA flash kernel is judged by the name sorting after gfx11": {"rocm_flash_supported": lambda arch: bool(arch) and str(arch).lower() >= "gfx11"},
        "the engine starts from flash on any ROCm card (the old rule)": {"_dense_attention_mode": mode_flash_on_any_rocm},
        "a ROCm card that cannot be read starts from flash": {"_dense_attention_mode": mode_unreadable_flash},
        "the host test drops the override but leaves the WMMA kernel on": {"rocm_environment_defaults": defaults_override_only},
    }
    for name, replacements in mutants.items():
        for attr, fn in replacements.items():
            setattr(eb, attr, fn)
        _scope.append("scope")
        try:
            run_checks()
        finally:
            caught = [label for label in _scope[1:]]
            _scope.clear()
            for attr, fn in real.items():
                setattr(eb, attr, fn)
        check(bool(caught), f"G: mutant '{name}' is caught", f"{len(caught)} check(s) fail: {caught[0] if caught else 'NONE'}")
finally:
    shutil.rmtree(FIXTURES, ignore_errors=True)

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)
