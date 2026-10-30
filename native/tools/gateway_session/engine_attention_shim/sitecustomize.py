"""Forces the legacy engine's attention mode for a reference run (ZETHUS_ENGINE_ATTENTION=veda|vsa|flash).

Why this exists. The engine's sparse attentions (Veda on FL2VA, VSA on FastH3 Omni) switch themselves on from one value,
`offload.shared_state["_attention"]`: VedaPolicy.begin_forward and VSA's policy both read `== "veda"` / `== "vsa"` at the start of every forward,
and rocm_tuning's dense HIP flash route reads `== "flash"`. backend/app/engine/engine_bridge.prepare_environment() sets that value to
"flash" and nothing else in backend/app or the H3 engine sets it again (the studio's attention choice only decides which transformer is
LOADED: the Veda wiring and its predictor, or the VSA one). So a legacy job with attention "veda" loads the Veda transformer and then
runs the dense flash kernel. This module lets a reference session run the engine's own sparse path anyway, without editing backend/:
it wraps prepare_environment so the value is the one asked for after the engine has prepared itself.

It is imported by Python's site machinery in every process that has this directory on PYTHONPATH (the gateway and the spawned worker),
does nothing unless ZETHUS_ENGINE_ATTENTION is set, and touches nothing but that one dictionary entry.
"""
import importlib.abc
import importlib.util
import os
import sys

_MODE = os.environ.get("ZETHUS_ENGINE_ATTENTION", "").strip().lower()
_TARGET = "app.engine.engine_bridge"


def _patch(module):
    original = module.prepare_environment

    def prepare_environment(*args, **kwargs):
        modules = original(*args, **kwargs)
        modules["offload"].shared_state["_attention"] = _MODE
        if not getattr(prepare_environment, "_announced", False):
            prepare_environment._announced = True
            print(f"[zethus-shim] legacy engine attention forced to '{_MODE}' (engine_bridge set 'flash'; the studio setting only chose the loaded wiring)", flush=True)
        return modules

    module.prepare_environment = prepare_environment


class _AfterImport(importlib.abc.MetaPathFinder):
    """Lets the engine bridge import normally, then wraps its prepare_environment."""

    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        run = loader.exec_module

        def exec_module(module):
            run(module)
            _patch(module)

        loader.exec_module = exec_module
        return spec


if _MODE:
    sys.meta_path.insert(0, _AfterImport())
