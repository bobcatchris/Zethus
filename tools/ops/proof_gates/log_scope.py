"""Z-640 (owner word 5, Argon msg-456): the scope the log gates read, named by identity.

G1 (every launch receipt) and G11 (every console log the W4 listing names) read an append-only archive. Once an early log or launch
holds a line the product no longer writes, neither gate can read GREEN again, however clean the current window is. Word 5 lets the
log gates be aimed at a current window instead. This module is that aim and nothing else: a tracked registry names scopes, one is
active, and the two judges read what the active scope names.

  tools/ops/proof_gates/log_scopes.json   {"schema": "zethus.log-scopes/1", "active": <scope id>, "scopes": {<id>: {
        "description": <text>, "launch_receipts": "all" | [<receipt file name>, ...], "console_logs": "all" | [<log file name>, ...]}}}

Rules (the three requirements of msg-456):
  (a) A window is named by identity: an explicit list of launch receipt file names and console log file names. There is no "newest",
      "latest" or "since" form: a list is the only way to narrow a scope, and an empty list names nothing, which is an error.
  (b) The archive scope is named in the registry and means exactly today's reading ("all" launch receipts, "all" listed logs). It is
      the active scope until a window is named, so no reading moves by landing this module.
  (c) Reading a scope other than the active one is explicit: ZETHUS_LOG_SCOPE=<id> (environment) selects it for one run, so the archive
      stays reproducible beside the window and nothing in the record is erased.

Fail closed: an unreadable registry, an active scope that is not in it, a scope definition of another shape, or a named launch receipt or
log that is not on hand reads NO RECEIPT with the name given. A receipt-shaped item named log_scopes.json wins over the file (fixtures),
the way freeze.json does.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REGISTRY_FILE = "log_scopes.json"
REGISTRY_SCHEMA = "zethus.log-scopes/1"
SCOPE_ENV = "ZETHUS_LOG_SCOPE"
ARCHIVE = "archive"


@dataclass
class Scope:
    id: str
    launch_receipts: list[str] | None = None     # None: every launch receipt (the archive reading)
    console_logs: list[str] | None = None        # None: every listed console log (the archive reading)
    error: str | None = None

    @property
    def label(self) -> str:
        return f"[scope: {self.id}]"


def _registry(ctx) -> tuple[dict | None, str | None]:
    for r in getattr(ctx, "receipts", []) or []:
        if r.filename == REGISTRY_FILE and isinstance(r.data, dict):
            return r.data, None
    path = Path(__file__).resolve().parent / REGISTRY_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:  # unreadable or absent: fail closed, never read a default scope silently
        return None, f"{REGISTRY_FILE} unreadable: {type(exc).__name__}: {exc}"


def _names(value, what: str, sid: str) -> tuple[list[str] | None, str | None]:
    if value == "all":
        return None, None
    if isinstance(value, list) and value and all(isinstance(n, str) and n.strip() for n in value):
        return [n.strip() for n in value], None
    return None, f"scope '{sid}': {what} must be \"all\" or a non-empty list of file names"


def resolve(ctx, environ: dict[str, str] | None = None) -> Scope:
    """The scope the log gates read: ZETHUS_LOG_SCOPE if set, else the registry's active scope."""
    env = (environ if environ is not None else os.environ).get(SCOPE_ENV, "").strip()
    reg, err = _registry(ctx)
    if err:
        return Scope(env or ARCHIVE, error=err)
    if not isinstance(reg, dict) or reg.get("schema") != REGISTRY_SCHEMA or not isinstance(reg.get("scopes"), dict):
        return Scope(env or ARCHIVE, error=f"{REGISTRY_FILE} is not a {REGISTRY_SCHEMA} registry")
    sid = env or str(reg.get("active") or "").strip()
    if not sid:
        return Scope(ARCHIVE, error=f"{REGISTRY_FILE} names no active scope")
    spec = reg["scopes"].get(sid)
    if not isinstance(spec, dict):
        return Scope(sid, error=f"scope '{sid}' is not in {REGISTRY_FILE}")
    launches, e1 = _names(spec.get("launch_receipts"), "launch_receipts", sid)
    logs, e2 = _names(spec.get("console_logs"), "console_logs", sid)
    if e1 or e2:
        return Scope(sid, error=e1 or e2)
    return Scope(sid, launches, logs)


def select_launches(launches: list, scope: Scope) -> tuple[list, list[str]]:
    """The launch receipts a scope names, in the pool's order, and the names the pool does not have."""
    if scope.launch_receipts is None:
        return list(launches), []
    low = [n.lower() for n in scope.launch_receipts]
    picked = [r for r in launches if (r.filename or "").lower() in low]
    have = {(r.filename or "").lower() for r in picked}
    return picked, [n for n, ln in zip(scope.launch_receipts, low) if ln not in have]
