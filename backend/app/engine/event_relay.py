"""Delivery of worker events to the gateway, with a terminal event that is not dropped (Z-337).

`worker.py` used to give a terminal event **ten seconds** on the event queue and then drop it, with a
log line as the only trace. A job that finished while the gateway was stalled therefore left the
Studio showing "generating" for good - no error, no failure, and before Z-305 no record either. Ten
seconds of back-pressure ended a one-hour job's answer.

This module holds the delivery rule and nothing else, so it can be probed on the CPU without a
worker, a GPU or the engine's imports:

* a terminal event the queue cannot take is **retained** in one slot;
* the slot is flushed before the next event goes out, so a stall costs a delay and not the record;
* if a second terminal arrives while the slot is occupied, the older one gets an **error of its own**
  and a last best-effort put, so what reaches the Studio is a named failure rather than silence;
* non-terminal (progress) events remain expendable, exactly as before - they are a stream, and losing
  one costs a frame of the progress bar.

The counters are on the relay (`terminal_undelivered`), so a caller can tell how often the path had
to name an event instead of delivering it.
"""
from __future__ import annotations

import logging
import queue
from typing import Any

logger = logging.getLogger(__name__)

TERMINAL_EVENTS = ("job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released")
TERMINAL_TIMEOUT_S = 10.0
PROGRESS_TIMEOUT_S = 2.0


def is_terminal(event: Any) -> bool:
    """True when this event ends a job's story: the ones that must not be lost."""
    return isinstance(event, dict) and event.get("event") in TERMINAL_EVENTS


class TerminalRelay:
    """Puts events on the queue, retaining a terminal event the queue cannot take."""

    def __init__(self, evt_q: "queue.Queue") -> None:
        self.evt_q = evt_q
        self._retained: dict | None = None
        self.terminal_undelivered = 0

    # --- the one rule ---------------------------------------------------------------------
    def deliver(self, event: Any, terminal: bool | None = None) -> str:
        """Deliver one event. Returns 'delivered', 'retained', or 'named' (an error was attached).

        A non-terminal event flushes a retained terminal first: the record of a finished job is
        worth more than a later progress frame, and the flush is what turns a transient stall into
        a delay instead of a loss.
        """
        terminal = is_terminal(event) if terminal is None else terminal
        if not terminal:
            self.flush()
        try:
            self.evt_q.put(event, timeout=TERMINAL_TIMEOUT_S if terminal else PROGRESS_TIMEOUT_S)
            return "delivered"
        except Exception as exc:                       # stalled or gone: never block the GPU loop
            if not terminal:
                return "dropped"
            if self._retained is not None:
                previous = self._retained
                self._retained = None
                logger.error("terminal event %s (%s) undelivered and replaced by %s: naming it as a failure",
                             previous.get("event"), previous.get("job_id"), (event or {}).get("event")
                             if isinstance(event, dict) else event)
                self._name(previous, exc)
            self._retained = dict(event) if isinstance(event, dict) else event
            logger.error("terminal event %s (%s) retained for redelivery: %s",
                         (event or {}).get("event") if isinstance(event, dict) else event,
                         (event or {}).get("job_id") if isinstance(event, dict) else None, exc)
            return "retained"

    def flush(self) -> bool:
        """Try to deliver the retained terminal event; keep it when it still cannot be delivered."""
        retained, self._retained = self._retained, None
        if retained is None:
            return True
        try:
            self.evt_q.put(retained, timeout=TERMINAL_TIMEOUT_S)
            return True
        except Exception as exc:
            self._retained = retained
            logger.error("retained terminal event %s still undeliverable: %s",
                         (retained or {}).get("event") if isinstance(retained, dict) else retained, exc)
            return False

    def _name(self, event: Any, exc: Exception) -> None:
        """Give an event that will never be delivered an error of its own, and count it."""
        self.terminal_undelivered += 1
        if isinstance(event, dict):
            event = dict(event)
            event.setdefault("error", f"the gateway did not accept this terminal event ({exc})")
            event["undelivered"] = True
        try:
            self.evt_q.put_nowait(event)
        except Exception:
            pass

    @property
    def retained(self) -> dict | None:
        """The terminal event waiting for the queue, if any - for a probe and for a log line."""
        return self._retained
