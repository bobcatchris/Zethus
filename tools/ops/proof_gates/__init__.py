"""Z-423 (Plan B18): Proof Gates Package.

Provides gate definitions, context, and dynamic discovery of gate judges.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import pkgutil
from typing import Any

from .context import (
    Criterion,
    GateContext,
    GateResult,
    Receipt,
    compute_gate_verdict,
    make_context,
    parse_console_path_line,
)

GATE_JUDGES: dict[str, Any] = {}
GATE_LOAD_ERRORS: dict[str, str] = {}


def discover_gate_judges(clear_errors: bool = False) -> dict[str, Any]:
    """Dynamically discover all gate judge modules in proof_gates.

    Plan B19a: Import errors are NOT swallowed. Any failed module import
    is recorded in GATE_LOAD_ERRORS with its error text.
    """
    global GATE_LOAD_ERRORS
    if clear_errors:
        GATE_LOAD_ERRORS.clear()

    package_dir = Path(__file__).resolve().parent
    judges = {}

    for _, module_name, is_pkg in pkgutil.iter_modules([str(package_dir)]):
        if is_pkg or module_name in ("context", "__main__"):
            continue
        try:
            mod = importlib.import_module(f"tools.ops.proof_gates.{module_name}")
            gate_id = getattr(mod, "GATE", None)
            judge_fn = getattr(mod, "judge", None)
            if gate_id and callable(judge_fn):
                # Normalize key to upper without zero-padding or with standard G01/G1
                judges[gate_id.upper()] = mod
                # Also allow G1 if gate is G01, or G01 if gate is G1
                if gate_id.upper().startswith("G") and len(gate_id) == 3 and gate_id[1] == "0":
                    judges[f"G{gate_id[2]}"] = mod
                elif gate_id.upper().startswith("G") and len(gate_id) == 2:
                    judges[f"G0{gate_id[1]}"] = mod
        except Exception as exc:
            # Plan B19a: record module import failure
            GATE_LOAD_ERRORS[module_name] = f"{type(exc).__name__}: {exc}"

    return judges


# Initialize registry
GATE_JUDGES.update(discover_gate_judges())

__all__ = [
    "Criterion",
    "GateContext",
    "GateResult",
    "Receipt",
    "compute_gate_verdict",
    "make_context",
    "GATE_JUDGES",
    "GATE_LOAD_ERRORS",
    "discover_gate_judges",
]
