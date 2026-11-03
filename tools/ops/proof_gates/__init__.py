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
)

GATE_JUDGES: dict[str, Any] = {}


def discover_gate_judges() -> dict[str, Any]:
    """Dynamically discover all gate judge modules in proof_gates."""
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
            pass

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
    "discover_gate_judges",
]
