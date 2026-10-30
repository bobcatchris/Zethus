"""Two controls for a legacy-engine reference run, both inert unless their variable is set, neither editing anything under backend/.

1. ZETHUS_ENGINE_ATTENTION=veda|vsa|flash forces the legacy engine's attention mode.

The engine's sparse attentions (Veda on FL2VA, VSA on FastH3 Omni) switch themselves on from one value,
`offload.shared_state["_attention"]`: VedaPolicy.begin_forward and VSA's policy both read `== "veda"` / `== "vsa"` at the start of every forward,
and rocm_tuning's dense HIP flash route reads `== "flash"`. backend/app/engine/engine_bridge.prepare_environment() sets that value to
"flash", and until 30bd7dc nothing else did (the studio's attention choice only decides which transformer is LOADED: the Veda wiring and its
predictor, or the VSA one), so a legacy job with attention "veda" loaded the Veda transformer and then ran the dense flash kernel. Since
30bd7dc `_load_h3` sets the value to the wiring it loaded (vsa for FastH3 Omni, veda for FL2VA when the studio asks for it, else flash), so an
unforced run takes the family's own path. This module is for forcing another mode (dense flash on FastH3, whose wiring is VSA, or the sparse
path on a transformer loaded for the other): it wraps prepare_environment so the value is the one asked for after the engine has prepared
itself, on every call. Measured: FastH3 forced to flash converges at about 16 s/step against the VSA's 12.7.

2. ZETHUS_ENGINE_NOISE=<sigma> (and ZETHUS_ENGINE_NOISE_SEED) is the engine's noise floor (Z-148). After the worker's PipelineCache.ensure()
returns a family whose transformer has `.blocks`, every block's output (the residual stream, video, audio and text rows) is multiplied by
(1 + sigma * N(0, 1)) in float32 and rounded back to the activation dtype: roughly one more bf16 rounding of the stream per block when
sigma is 0.0016. That is the size of the difference two correct implementations of the same layer leave (accumulation order, the point at which
a value is rounded), so the distance the engine moves from its own unperturbed latents under it is what any independent implementation of
the engine, the native core included, must be allowed. The draws come from a seeded generator, so a run repeats.

The module is imported by Python's site machinery in every process that has this directory on PYTHONPATH (the gateway and the spawned worker).
With neither variable set it does nothing at all.
"""
import importlib.abc
import importlib.util
import os
import sys

_MODE = os.environ.get("ZETHUS_ENGINE_ATTENTION", "").strip().lower()
_NOISE = float(os.environ.get("ZETHUS_ENGINE_NOISE", "").strip() or 0.0)
_NOISE_SEED = int(os.environ.get("ZETHUS_ENGINE_NOISE_SEED", "").strip() or 20261030)
_TARGET = "app.engine.engine_bridge"
_ROWS = 2048   # rows perturbed per slice: the float32 copy stays at a few tens of MiB


def _install_noise(blocks):
    import torch

    generators = {}

    def hook(module, call_args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(hidden) or not hidden.is_floating_point():
            return None
        device = hidden.device
        generator = generators.get(device)
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(_NOISE_SEED)
            generators[device] = generator
        rows = hidden.reshape(-1, hidden.shape[-1])
        in_place = rows.data_ptr() == hidden.data_ptr()
        target = rows if in_place else hidden.clone().reshape(-1, hidden.shape[-1])
        for start in range(0, target.shape[0], _ROWS):
            part = target[start:start + _ROWS]
            noisy = part.float()
            noise = torch.randn(noisy.shape, device=device, generator=generator)
            noisy.mul_(noise.mul_(_NOISE).add_(1.0))
            part.copy_(noisy)
        if in_place:
            return None
        replaced = target.reshape(hidden.shape)
        return (replaced,) + tuple(output[1:]) if isinstance(output, tuple) else replaced

    for block in blocks:
        block.register_forward_hook(hook)
    print(f"[zethus-shim] relative noise sigma={_NOISE:g} (seed {_NOISE_SEED}) on the output of {len(blocks)} blocks, one draw per block per call", flush=True)


def _patch(module):
    if _MODE:
        original = module.prepare_environment

        def prepare_environment(*args, **kwargs):
            modules = original(*args, **kwargs)
            modules["offload"].shared_state["_attention"] = _MODE
            if not getattr(prepare_environment, "_announced", False):
                prepare_environment._announced = True
                print(f"[zethus-shim] legacy engine attention forced to '{_MODE}' (engine_bridge set 'flash'; the studio setting only chose the loaded wiring)", flush=True)
            return modules

        module.prepare_environment = prepare_environment

    if _NOISE > 0.0:
        cache_class = module.PipelineCache
        ensure = cache_class.ensure

        def ensure_with_noise(self, *args, **kwargs):
            handle = ensure(self, *args, **kwargs)
            pipeline = handle.get("pipeline") if isinstance(handle, dict) else None
            transformer = getattr(pipeline, "transformer", None)
            blocks = getattr(transformer, "blocks", None)
            if blocks is not None and not getattr(transformer, "_zethus_noise", False):
                transformer._zethus_noise = True
                _install_noise(blocks)
            return handle

        cache_class.ensure = ensure_with_noise


class _AfterImport(importlib.abc.MetaPathFinder):
    """Lets the engine bridge import normally, then wraps what the controls need."""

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


if _MODE or _NOISE > 0.0:
    sys.meta_path.insert(0, _AfterImport())
