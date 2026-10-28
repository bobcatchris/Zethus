"""Deferred re-exports for the samplers.

Importing `shared.utils.<anything>` runs this file first, and the two sampler modules pull in
diffusers/scipy. Measured at 3.9 s of a 15.5 s import phase, paid by every process start even
though only the sampler call sites need it, so the names are resolved on first access instead
(PEP 562). `from shared.utils import get_sampling_sigmas` keeps working: the import machinery
falls back to `__getattr__` for a missing attribute.
"""

_LAZY = {
    'FlowDPMSolverMultistepScheduler': '.fm_solvers',
    'get_sampling_sigmas': '.fm_solvers',
    'retrieve_timesteps': '.fm_solvers',
    'FlowUniPCMultistepScheduler': '.fm_solvers_unipc',
}

__all__ = [
    'HuggingfaceTokenizer', 'get_sampling_sigmas', 'retrieve_timesteps',
    'FlowDPMSolverMultistepScheduler', 'FlowUniPCMultistepScheduler'
]


def __getattr__(name):
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
