"""CPU-only probe: the attention-mode list must not depend on sageattention being installed.

`shared/attention.py::_attention_modes` read `version("sageattention")` with no guard, so on a cell that
ships without the package (the CUDA cell on Linux) the first caller of `get_supported_attention_modes`
raised `PackageNotFoundError`. The Prompt+ vision tower is such a caller: a picture handed to Prompt+
ended with "the Prompt+ language model could not write a prompt" while the text-only rewrite worked.
`_sage_version()` now answers "" when the package is absent and the same string as before when it is
present, so the cells that carry the package (the ROCm cell has the pure-Triton wheel) read the same list.

No GPU is touched: the module reads the card's compute capability at import, which the probe replaces
with a fixed (12, 0) before the import. It needs an interpreter that has torch, and nothing else:

    venv-cuda/bin/python tools/ops/probe_attention_modes.py
"""
from __future__ import annotations

import re
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "backend" / "engine"
SOURCE = (ENGINE / "shared" / "attention.py").read_text(encoding="utf-8")

import torch  # noqa: E402

torch.cuda.get_device_capability = lambda device=None: (12, 0)  # the import reads the card; the probe does not
sys.path.insert(0, str(ENGINE))
import shared.attention as attn  # noqa: E402

failures = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


RAISED: list[str] = []
_SAVED = {name: getattr(attn, name) for name in ("version", "sageattn2", "block_sparse_sage2_attn_cuda", "_is_rocm", "_SAGE_ROCM")}


def modes(*, installed: str | None, sage2: bool = False, radial: bool = False, rocm: bool = False, sage_rocm: str = ""):
    """The list `_attention_modes` builds when `sageattention` reads `installed` (None = not installed)."""
    def fake_version(name):
        if name == "sageattention" and installed is not None:
            return installed
        raise PackageNotFoundError(name)

    attn.version = fake_version
    attn.sageattn2 = object() if sage2 else None
    attn.block_sparse_sage2_attn_cuda = object() if radial else None
    attn._is_rocm = rocm
    attn._SAGE_ROCM = sage_rocm
    attn._attention_modes.cache_clear()
    try:
        return attn._attention_modes()
    except PackageNotFoundError as err:
        RAISED.append(repr(err))  # the defect: reported by the first check, and every list built here reads as empty
        return ()
    finally:
        for name, value in _SAVED.items():
            setattr(attn, name, value)
        attn._attention_modes.cache_clear()


# ---- the defect: the package is not installed
absent = modes(installed=None, sage2=True, radial=True)
check("without sageattention the mode list is read, not raised", not RAISED, "; ".join(RAISED[:1]))
check("without sageattention sdpa and auto are offered", {"sdpa", "auto"} <= set(absent), str(absent))
check("without sageattention neither sage2 nor radial is offered", "sage2" not in absent and "radial" not in absent, str(absent))
check("the guard answers an empty string for a missing package", attn._sage_version.__doc__ is not None and "PackageNotFoundError" in attn._sage_version.__doc__)

# ---- unchanged where the package is installed
check("sageattention 2.x with the sage2 kernels offers sage2", "sage2" in modes(installed="2.2.0", sage2=True))
check("sageattention 2.x with the block-sparse kernels offers radial", "radial" in modes(installed="2.1.1", radial=True))
check("sageattention 1.0.6 does not offer sage2", "sage2" not in modes(installed="1.0.6", sage2=True))
check("sageattention 1.0.6 does not offer radial", "radial" not in modes(installed="1.0.6", radial=True))
check("the ROCm opt-in (SAGE_ROCM=sage2) still offers sage2 on the 1.0.6 wheel",
      "sage2" in modes(installed="1.0.6", sage2=True, rocm=True, sage_rocm="sage2"))
check("the ROCm opt-in still works with no version string at all",
      "sage2" in modes(installed=None, sage2=True, rocm=True, sage_rocm="sage2"))
check("no opt-in on ROCm keeps sage2 out on the 1.0.6 wheel", "sage2" not in modes(installed="1.0.6", sage2=True, rocm=True, sage_rocm=""))

# ---- the source: no bare lookup is left in the mode probe
body = re.search(r"def _attention_modes\(\):(.*?)\n(?=def |@)", SOURCE, re.S)
code = re.sub(r"#.*", "", body.group(1)) if body is not None else ""  # a comment may still quote the old call
check("_attention_modes is found in the source", body is not None)
check("_attention_modes makes no bare version(\"sageattention\") call", body is not None and 'version("sageattention")' not in code)
check("_attention_modes reads the version through _sage_version()", body is not None and "_sage_version()" in code)

print(f"\n{'FAILED' if failures else 'OK'}: {failures} failing check(s)")
sys.exit(1 if failures else 0)
