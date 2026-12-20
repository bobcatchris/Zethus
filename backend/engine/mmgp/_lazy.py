# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Deferred monkey-patching / deferred import of heavy third-party modules.

Why: `import mmgp.offload` used to cost ~7.7 s of the ~15 s a headless `wgp.py --process` run spends importing.
Two thirds of that was not mmgp's own work but two eager imports it only needed *in order to patch them*:

* `transformers.modeling_utils` (patched so safetensors reads go through mmgp's reader and a forced device wins):
  importing it drags in flash_attn -> aiter -> torch._dynamo, torchvision, sklearn, ... (~2.8 s).
* `optimum.quanto.models` (imported by `optimum.quanto/__init__` for two helper classes Zethus never uses):
  it imports diffusers (2.1 s of importlib.metadata scanning alone) and the transformers model factories.

Both are now handled lazily: the patch is applied the first time somebody imports the module (post-import
hook on the import system), and the quanto sub-package is replaced by a placeholder that turns into the real
package on first attribute access or sub-module import. Behaviour is unchanged for every caller that needs
the module; callers that never touch it no longer pay for it.
"""
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import threading
import types

_lock = threading.RLock()
_pending = {}  # module name -> [callbacks]
_finder = None


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Delegates to the other finders, then wraps the loader so callbacks run right after the module executes."""

    def find_spec(self, fullname, path, target=None):
        if fullname not in _pending:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            try:
                spec = find(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module, _orig=orig_exec, _name=fullname):
            _orig(module)
            with _lock:
                callbacks = _pending.pop(_name, [])
                _retire_finder_if_idle()
            for callback in callbacks:
                try:
                    callback(module)
                except Exception:
                    pass

        try:
            loader.exec_module = exec_module
        except Exception:
            return spec
        return spec


def _retire_finder_if_idle():
    """Once every watched module has been seen, take the finder out of the import path again (caller holds _lock)."""
    global _finder
    if _pending or _finder is None:
        return
    try:
        sys.meta_path.remove(_finder)
    except ValueError:
        pass
    _finder = None


def when_imported(name, callback):
    """Run callback(module) once `name` is (or has been) imported -- without importing it now."""
    global _finder
    with _lock:
        module = sys.modules.get(name)
        if module is not None and getattr(getattr(module, "__spec__", None), "_initializing", False) is False:
            try:
                callback(module)
            except Exception:
                pass
            return
        _pending.setdefault(name, []).append(callback)
        if _finder is None:
            _finder = _PostImportFinder()
            sys.meta_path.insert(0, _finder)


class _LazyPackage(types.ModuleType):
    """Placeholder for a package that is imported on first real use (attribute access or sub-module import)."""

    def __init__(self, name, search_paths):
        super().__init__(name)
        self.__path__ = list(search_paths)  # lets `import <name>.<submodule>` resolve against the real directory
        self.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        self.__spec__.submodule_search_locations = list(search_paths)

    def _load_real(self):
        with _lock:
            name = self.__name__
            if sys.modules.get(name) is self:
                del sys.modules[name]
            real = importlib.import_module(name)
            # the stub keeps forwarding, but the real module is what the import system hands out from now on
            return real

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return getattr(self._load_real(), attr)


def defer_package(fullname):
    """Pre-register a placeholder for `fullname` so a parent package's `from .x import *` does not import it.

    Only done when the parent has not been imported yet and the sub-package can be located on disk."""
    if fullname in sys.modules:
        return False
    parent_name, _, child = fullname.rpartition(".")
    if parent_name in sys.modules:
        return False  # the parent already ran its own `from .child import *`
    try:
        parent_spec = importlib.util.find_spec(parent_name)
    except Exception:
        return False
    if parent_spec is None or not parent_spec.submodule_search_locations:
        return False
    import os
    paths = [os.path.join(location, child) for location in parent_spec.submodule_search_locations
             if os.path.isdir(os.path.join(location, child))]
    if not paths:
        return False
    sys.modules[fullname] = _LazyPackage(fullname, paths)
    return True

_QUANTO_MODEL_NAMES = ("QuantizedDiffusersModel", "QuantizedPixArtTransformer2DModel", "QuantizedModelForCausalLM",
                       "QuantizedTransformersModel", "is_transformers_available", "is_diffusers_available")


def _install_quanto_fallback(quanto):
    """Names that rom .models import * used to export onto optimum.quanto still resolve (lazily)."""
    previous = quanto.__dict__.get("__getattr__")

    def __getattr__(name):
        if name in _QUANTO_MODEL_NAMES:
            return getattr(importlib.import_module("optimum.quanto.models"), name)
        if previous is not None:
            return previous(name)
        raise AttributeError(f"module {quanto.__name__!r} has no attribute {name!r}")

    quanto.__getattr__ = __getattr__


def defer_quanto_models():
    """Keep import optimum.quanto from importing diffusers/transformers model factories (see module docstring).

    Disable with WGP_LAZY_IMPORTS=0."""
    import os
    if os.environ.get("WGP_LAZY_IMPORTS", "1") == "0" or "optimum.quanto" in sys.modules:
        return
    if defer_package("optimum.quanto.models"):
        when_imported("optimum.quanto", _install_quanto_fallback)


def patch_when_imported(name, patcher):
    """when_imported, unless lazy imports are disabled (WGP_LAZY_IMPORTS=0), in which case import and patch now."""
    import os
    if os.environ.get("WGP_LAZY_IMPORTS", "1") == "0":
        try:
            patcher(importlib.import_module(name))
        except Exception:
            pass
        return
    when_imported(name, patcher)

def _top_level_names_without_stat(dist):
    """importlib.metadata's _top_level_inferred, minus the per-file xists() check (see install_fast_packages_distributions)."""
    import csv
    import inspect
    from pathlib import PurePosixPath
    lines = dist._read_files_distinfo() or dist._read_files_egginfo_installed() or dist._read_files_egginfo_sources()
    names = set()
    for row in csv.reader(lines or ()):
        if not row:
            continue
        parts = PurePosixPath(row[0]).parts
        names.add(parts[0] if len(parts) > 1 else inspect.getmodulename(row[0]))
    return [name for name in names if name is not None and "." not in name]


_packages_distributions_cache = None


def install_fast_packages_distributions():
    """Replace importlib.metadata.packages_distributions by a variant that returns the same mapping much faster.

    diffusers (imported by the Wan model) calls it once at import time. The stdlib version builds each
    distribution's file list through Distribution.files, which stat()s every file recorded in every
    RECORD (~25,000 files here): ~2.1 s of pure filesystem metadata calls on every launch, for a map only used to
    translate an import name into its distribution name. The variant reads the same RECORD lines but does not
    check that the files still exist on disk (a distribution whose file was deleted by hand could contribute one extra
    candidate top-level name); the result is computed once per process.

    Disable with WGP_LAZY_IMPORTS=0."""
    import os
    import collections
    import importlib.metadata as metadata
    if os.environ.get("WGP_LAZY_IMPORTS", "1") == "0":
        return
    original = metadata.packages_distributions

    def packages_distributions():
        global _packages_distributions_cache
        if _packages_distributions_cache is None:
            try:
                mapping = collections.defaultdict(list)
                for dist in metadata.distributions():
                    declared = (dist.read_text("top_level.txt") or "").split()
                    for pkg in declared or _top_level_names_without_stat(dist):
                        mapping[pkg].append(dist.metadata["Name"])
                _packages_distributions_cache = dict(mapping)
            except Exception:
                return original()
        return {name: list(dists) for name, dists in _packages_distributions_cache.items()}

    packages_distributions.__doc__ = original.__doc__
    metadata.packages_distributions = packages_distributions
