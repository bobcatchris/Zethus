"""Per-family adapters for the prompt enhancer's output (the adapter contract).

A small general-purpose text model writes the prompt; the model family decides what a *valid* prompt is.  A family handler
that needs more than "send these instructions, take the text back" exposes one optional class method

    get_prompt_enhancer_adapter(model_type, model_def, prompt_enhancer_mode) -> adapter | None

and the adapter implements

    adapter.finalize(requests, outputs, regenerate=None) -> list[str]

* ``requests``   one `EnhancerRequest` per output: the user's text (system suffix removed), the stated duration, the mode
* ``outputs``    the enhancer's cleaned text for each request (window commands are not part of it: wgp restores them afterwards)
* ``regenerate`` ``regenerate(index, hint) -> str | None`` asks the same enhancer once more for ``requests[index]`` with ``hint``
                 appended to its instructions; ``None`` when the enhancer cannot be asked again (images, remote failure, ...)

Dispatch is by the active model type: families without the hook (every family but the ones that opt in) never reach the
adapter, so their enhancer input and output are exactly what they were.  ``wgp.process_prompt_enhancer`` is the only caller.
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence


@dataclass
class EnhancerRequest:
    text: str                                  # what the user typed, without window commands and without a "@system suffix"
    duration_seconds: Optional[float] = None   # stated duration of the window this prompt describes
    mode: str = ""                             # prompt enhancer mode letters, e.g. "T" or "TI"
    can_retry: bool = True                     # False when the enhancer cannot simply be asked again (image inputs)


@dataclass
class EnhancerReport:
    """What the adapter did for one prompt (read by the benchmark harness; one line is also printed)."""
    raw_violations: List[str] = field(default_factory=list)
    repaired_violations: List[str] = field(default_factory=list)
    retried: bool = False
    final_violations: List[str] = field(default_factory=list)
    retry_chosen: bool = False


last_reports: List[EnhancerReport] = []        # reports of the most recent `apply`


def get_adapter(model_handler, model_type, model_def, prompt_enhancer_mode):
    getter = getattr(model_handler, "get_prompt_enhancer_adapter", None)
    if getter is None:
        return None
    return getter(model_type, model_def, str(prompt_enhancer_mode or ""))


def apply(model_handler, model_type, model_def, prompt_enhancer_mode, requests: Sequence[EnhancerRequest], outputs: Sequence[str],
          regenerate: Optional[Callable[[int, str], Optional[str]]] = None) -> List[str]:
    """Outputs unchanged unless the family registered an adapter for this model type and mode."""
    del last_reports[:]
    outputs = list(outputs)
    adapter = get_adapter(model_handler, model_type, model_def, prompt_enhancer_mode)
    if adapter is None:
        return outputs
    final = adapter.finalize(list(requests), outputs, regenerate)
    last_reports.extend(getattr(adapter, "reports", []))
    return final
