"""Z-423 (Plan B18): Gate Context and Result Interface for Proof Pack Judges.

This module defines:
  1. Receipt: Parsed receipt with content, path, written timestamp, and W4 eligibility.
  2. Criterion: Explicit single requirement with bar, read value, verdict, and source receipt.
  3. GateResult: Result shape for a gate evaluation.
  4. GateContext: Context passed to judge(ctx) containing receipts, --since filter, and machine facts.
  5. compute_gate_verdict: Standard verdict rule:
       - GREEN only if every criterion has a W4 value inside its bar.
       - RED if any W4 value is outside its bar or a required receipt failed.
       - NO RECEIPT if any criterion is missing an eligible W4 receipt (and none is RED).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any


def parse_timestamp(data: dict, filename: str = "", path: Path | None = None) -> float:
    """Extract unix timestamp (float seconds) from receipt data, filename, or file mtime."""
    # 1. Look for explicit ISO timestamps in JSON data
    for key in ("created", "taken", "timestamp", "timestamp_utc", "created_at"):
        val = data.get(key)
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str) and val.strip():
            try:
                # Handle Z or timezone offsets
                clean_val = val.strip().replace("Z", "+00:00")
                dt = datetime.fromisoformat(clean_val)
                return dt.timestamp()
            except Exception:
                pass

    # 2. Look for YYYYMMDD-HHMMSS prefix in filename
    m = re.match(r"^(\d{4})(\d{2})(\d{2})[-_](\d{2})(\d{2})(\d{2})", filename)
    if m:
        try:
            year, month, day, hour, minute, second = map(int, m.groups())
            dt = datetime(year, month, day, hour, minute, second)
            return dt.timestamp()
        except Exception:
            pass

    # 3. Fallback to file mtime if path exists
    if path and path.is_file():
        try:
            return path.stat().st_mtime
        except Exception:
            pass

    return 0.0


@dataclass
class Receipt:
    path: Path
    filename: str
    data: dict
    timestamp: float
    created_iso: str
    after_since: bool
    schema: str = ""
    outcome: str = ""
    tag: str = ""

    @property
    def is_diagnostic(self) -> bool:
        """Z-486 A: a card-day diagnostic leg (file name `<stamp>_d1_`, `_d2_`, `_d3_`, or `"diagnostic": true` in the body) is never a counted receipt.
        It runs a held branch, a pinned setting or a probe; it can neither displace a counted leg nor be one (the newest receipt of a shape used to win).
        Z-604 (held): a leg tag starting `diag_` is the same marker - the lanes chose that tag before any result existed, so it is
        outcome-independent; a diagnostic leg leaves every table, the GREEN ones too, not only the RED ones."""
        if re.match(r"^\d{8}-\d{6}_d\d_", self.filename):
            return True
        if re.match(r"^\d{8}-\d{6}_diag_", self.filename) \
                or (self.tag or "").startswith("diag_"):
            return True
        return self.data.get("diagnostic") is True

    @property
    def is_w4(self) -> bool:
        """True if written at or after since AND not tagged as a rehearsal receipt AND not a diagnostic leg (Z-486 A)."""
        if not self.after_since:
            return False
        if self.is_diagnostic:
            return False
        # Rehearsal receipts (w3c, w3d, w3, w2, w1, etc.) can never be read as W4
        tag_lower = (self.tag or "").lower()
        fn_lower = self.filename.lower()
        for prefix in ("w3c", "w3d", "w3", "w2", "w1", "rehearsal"):
            if tag_lower.startswith(prefix) or f"{prefix}_" in fn_lower or f"_{prefix}_" in fn_lower:
                return False
        return True

    @property
    def is_failed(self) -> bool:
        """True if the receipt marks itself as an execution failure."""
        if self.outcome and self.outcome.lower() in ("job_failed", "failed", "fail", "error"):
            return True
        if self.data.get("verdict", "").lower() in ("fail", "failed", "red", "refused"):
            return True
        if self.data.get("error") not in (None, "", "None"):
            return True
        return False

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


@dataclass
class Criterion:
    name: str
    bar: str
    value: str | None
    verdict: str  # "GREEN" | "RED" | "NO RECEIPT"
    receipt: str | None = None
    detail: str = ""
    tag: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "bar": self.bar,
            "value": self.value,
            "verdict": self.verdict,
            "receipt": self.receipt,
            "detail": self.detail,
            "tag": self.tag,
        }


_WINDOW_TOKEN = re.compile(r"(?<![a-z0-9])w(\d+)")


def receipt_window(r: Receipt) -> str | None:
    """Z-504: the window a receipt belongs to, from the key its tag and filename already carry
    (a launch tag `w7d`, a leg tag `w7_z425_...`, a filename `..._w4_g1_launch.json` read `W7`, `W4`).
    None when neither carries a window token."""
    for text in (r.tag or "", r.filename or ""):
        m = _WINDOW_TOKEN.search(text.lower())
        if m:
            return f"W{m.group(1)}"
    return None


def window_of(receipts: list[Receipt]) -> str | None:
    """The window that fed a gate: the window token carried by most of its receipts (the earliest
    receipt breaks a tie). None when no receipt carries one, and the caller keeps its old wording."""
    counts: dict[str, int] = {}
    first: dict[str, float] = {}
    for r in receipts:
        w = receipt_window(r)
        if w is None:
            continue
        counts[w] = counts.get(w, 0) + 1
        first[w] = min(first.get(w, r.timestamp), r.timestamp)
    if not counts:
        return None
    return max(counts, key=lambda w: (counts[w], -first[w]))


def compute_gate_verdict(criteria: list[Criterion | dict]) -> str:
    """Computes the overall gate verdict from its individual criteria.

    Verdict Rule (B18):
      - GREEN only if every criterion is GREEN.
      - RED if any criterion is RED.
      - NO RECEIPT if any criterion is NO RECEIPT and none is RED.
    """
    if not criteria:
        return "NO RECEIPT"
    verdicts = [c["verdict"] if isinstance(c, dict) else c.verdict for c in criteria]
    if any(v == "RED" for v in verdicts):
        return "RED"
    if any(v == "NO RECEIPT" for v in verdicts):
        return "NO RECEIPT"
    if all(v == "GREEN" for v in verdicts):
        return "GREEN"
    return "NO RECEIPT"


@dataclass
class GateResult:
    gate: str
    name: str
    priority: str
    verdict: str
    criteria: list[dict]
    detail: str
    receipt: str | None = None

    def to_dict(self) -> dict:
        return {
            "gate": self.gate,
            "name": self.name,
            "priority": self.priority,
            "verdict": self.verdict,
            "criteria": self.criteria,
            "detail": self.detail,
            "receipt": self.receipt,
        }


@dataclass
class GateContext:
    receipts: list[Receipt]
    since: float
    since_iso: str
    shared_root: Path
    machine_facts: dict = field(default_factory=dict)
    console_log: Path | None = None
    console_logs: list[Path] = field(default_factory=list)
    console_log_entries: list[tuple[str, Path]] = field(default_factory=list)
    # Z-563: fixture runs hand the world a root it owns. Every read of live window
    # state (Temp/proof/*, Temp/gpu_manifests/*) goes through live_root; tracked
    # source (tools/baselines, native_routes.json) keeps shared_root. The real
    # pack passes no fixture_root, so live_root is shared_root there, unchanged.
    fixture_root: Path | None = None

    @property
    def live_root(self) -> Path:
        return self.fixture_root or self.shared_root

    def w4_receipts(self) -> list[Receipt]:
        """Returns only receipts written at or after since and not marked as rehearsal."""
        return [r for r in self.receipts if r.is_w4]

    def get_console_log_paths(self) -> list[Path]:
        """Returns every console log path listed in Temp/proof/w4_console_path.txt in order.
        If w4_console_path.txt does not exist, falls back to [self.console_log] if set.
        """
        if self.console_logs:
            return self.console_logs
        if self.console_log:
            return [self.console_log]
        return []

    def first_console_log(self) -> Path | None:
        """G1 reads the first launch's log."""
        logs = self.get_console_log_paths()
        return logs[0] if logs else None

    def check_console_logs(self) -> tuple[bool, list[Criterion]]:
        """Checks every console log in console_log_entries.

        Rule (Plan B19b / Argon 07:42, 07:50):
          G11 and every console-reading judge read EVERY console log listed in Temp/proof/w4_console_path.txt
          in order. A listed file that does not exist reads NO RECEIPT with the path named.
        Returns (all_exist, criteria).
        """
        criteria: list[Criterion] = []
        entries = self.console_log_entries
        if not entries:
            if self.console_log:
                entries = [("", self.console_log)]
            else:
                criteria.append(
                    Criterion(
                        name="Console log path listed",
                        bar="path listed in w4_console_path.txt",
                        value=None,
                        verdict="NO RECEIPT",
                        detail="No console log listed in w4_console_path.txt",
                    )
                )
                return False, criteria

        all_exist = True
        for t_str, log_path in entries:
            if not log_path.is_file():
                all_exist = False
                criteria.append(
                    Criterion(
                        name=f"Console log {log_path.name}",
                        bar="file exists",
                        value=f"missing: {log_path}",
                        verdict="NO RECEIPT",
                        detail=f"Listed console log file does not exist: {log_path}",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name=f"Console log {log_path.name}",
                        bar="file exists",
                        value=f"exists: {log_path}",
                        verdict="GREEN",
                        detail=f"Console log exists at {log_path}" + (f" (timestamp: {t_str})" if t_str else ""),
                    )
                )
        return all_exist, criteria

    def find_receipts(
        self,
        schema: str | None = None,
        tag: str | None = None,
        w4_only: bool = True,
    ) -> list[Receipt]:
        """Filter receipts by schema, tag, and w4_only eligibility."""
        pool = self.w4_receipts() if w4_only else self.receipts
        matches = []
        for r in pool:
            if schema and schema not in r.schema:
                continue
            if tag and r.tag != tag and r.data.get("tag") != tag:
                continue
            matches.append(r)
        return matches


def parse_console_path_line(raw_line: str) -> tuple[str, str]:
    """Parse a line from Temp/proof/w4_console_path.txt.

    Rule (Plan B19b / Argon 07:50):
      Split on the first TAB if present, else on the first comma,
      else treat the line as a path; keep the timestamp.
    Returns (timestamp_str, path_str).
    """
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return "", ""
    if "\t" in line:
        t_str, p_str = line.split("\t", 1)
        return t_str.strip(), p_str.strip()
    if "," in line:
        t_str, p_str = line.split(",", 1)
        return t_str.strip(), p_str.strip()
    return "", line.strip()


def make_context(
    receipt_items: list[dict | Path | tuple[str, dict]],
    since: float | datetime | str,
    shared_root: Path,
    machine_facts: dict | None = None,
    console_log: Path | str | None = None,
    console_path_lines: list[str] | str | None = None,
    fixture_root: Path | None = None,
) -> GateContext:
    """Build a GateContext from a list of receipt files or synthetic dicts."""
    # Normalize since to float timestamp and ISO string
    if isinstance(since, (int, float)):
        since_ts = float(since)
        since_iso = datetime.fromtimestamp(since_ts, tz=timezone.utc).isoformat()
    elif isinstance(since, datetime):
        since_ts = since.timestamp()
        since_iso = since.isoformat()
    elif isinstance(since, str):
        try:
            dt = datetime.fromisoformat(since.replace("Z", "+00:00"))
            since_ts = dt.timestamp()
            since_iso = dt.isoformat()
        except Exception:
            since_ts = 0.0
            since_iso = since
    else:
        since_ts = 0.0
        since_iso = ""

    parsed_receipts: list[Receipt] = []

    for item in receipt_items:
        if isinstance(item, Path):
            try:
                data = json.loads(item.read_text(encoding="utf-8", errors="replace"))
                if not isinstance(data, dict):
                    continue
                filename = item.name
                path = item
            except Exception:
                continue
        elif isinstance(item, tuple) and len(item) == 2:
            filename, data = item
            path = shared_root / "outputs" / "receipts" / filename
        elif isinstance(item, dict):
            filename = item.get("_filename") or item.get("filename") or "synthetic_receipt.json"
            data = item.get("data") if "data" in item and isinstance(item["data"], dict) else item
            path = Path(item.get("_path") or filename)
        else:
            continue

        # Rule (Argon 07:59): receipts in invalid_w4/ never count and must be skipped
        if "invalid_w4" in path.parts or "invalid_w4" in Path(filename).parts:
            continue

        ts = parse_timestamp(data, filename=filename, path=path)
        iso_str = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts > 0 else ""
        after_since = (ts >= since_ts) if since_ts > 0 else True
        schema = str(data.get("schema") or data.get("receipt") or "")
        outcome = str(data.get("outcome") or data.get("verdict") or "")

        # Extract tag
        tag = str(data.get("tag") or data.get("request", {}).get("tag") or "")
        if not tag:
            m = re.match(r"^\d{8}[-_]\d{6}_(.*?)(?:_(?:pass|fail))?\.json$", filename)
            if m:
                tag = m.group(1)
            else:
                tag = Path(filename).stem

        parsed_receipts.append(
            Receipt(
                path=path,
                filename=filename,
                data=data,
                timestamp=ts,
                created_iso=iso_str,
                after_since=after_since,
                schema=schema,
                outcome=outcome,
                tag=tag,
            )
        )

    # Sort receipts chronologically by timestamp
    parsed_receipts.sort(key=lambda r: r.timestamp)

    # Resolve console logs (Plan B19b / Argon 07:42, 07:50):
    # Temp/proof/w4_console_path.txt (append-only, one line per launch: time, path), in order.
    # freeze.json console_log is only the sweep stack's last log.
    live_root = fixture_root or shared_root
    console_log_entries: list[tuple[str, Path]] = []
    raw_lines: list[str] = []
    if console_path_lines is not None:
        if isinstance(console_path_lines, str):
            raw_lines = console_path_lines.splitlines()
        else:
            raw_lines = list(console_path_lines)
    else:
        cpath_file = live_root / "Temp" / "proof" / "w4_console_path.txt"
        if cpath_file.is_file():
            try:
                raw_lines = cpath_file.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception:
                raw_lines = []

    for raw_line in raw_lines:
        t_str, p_str = parse_console_path_line(raw_line)
        if not p_str:
            continue
        cp = Path(p_str)
        full_cp = cp if cp.is_absolute() else live_root / cp
        console_log_entries.append((t_str, full_cp))

    resolved_console_logs = [p for _, p in console_log_entries]

    # Resolve console_log if not passed
    resolved_console_log: Path | None = None
    if console_log is not None:
        c_p = Path(console_log)
        resolved_console_log = c_p if c_p.is_absolute() else live_root / c_p
    elif resolved_console_logs:
        resolved_console_log = resolved_console_logs[-1]
    else:
        freeze_p = live_root / "Temp" / "proof" / "freeze.json"
        if freeze_p.is_file():
            try:
                fdata = json.loads(freeze_p.read_text(encoding="utf-8"))
                if "console_log" in fdata and fdata["console_log"]:
                    c_p = Path(fdata["console_log"])
                    resolved_console_log = c_p if c_p.is_absolute() else live_root / c_p
            except Exception:
                pass

    return GateContext(
        receipts=parsed_receipts,
        since=since_ts,
        since_iso=since_iso,
        shared_root=shared_root,
        fixture_root=fixture_root,
        machine_facts=machine_facts or {},
        console_log=resolved_console_log,
        console_logs=resolved_console_logs,
        console_log_entries=console_log_entries,
    )
