"""Z-094 rehearsal: wrap engine_bridge's text pre-stage in every process started with this folder on PYTHONPATH.

A one-shot import hook: it waits for app.engine.engine_bridge to finish importing, then lets
zethus_rehearsal_prestage.install() wrap one function. Nothing in the repository is edited. An import
error here must never stop the interpreter, so everything is guarded.
"""
import importlib.abc
import importlib.util
import sys

_TARGET = "app.engine.engine_bridge"


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        try:
            sys.meta_path.remove(self)             # one shot; the real finders resolve the spec below
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return spec
            real_exec = spec.loader.exec_module

            def exec_module(module, _real=real_exec):
                _real(module)
                try:
                    import zethus_rehearsal_prestage
                    zethus_rehearsal_prestage.install(module)
                except Exception as exc:           # pragma: no cover - reported, never fatal
                    print(f"[rehearsal-shim] install failed: {exc!r}", flush=True)

            spec.loader.exec_module = exec_module
            return spec
        except Exception as exc:                   # pragma: no cover
            print(f"[rehearsal-shim] hook failed: {exc!r}", flush=True)
            return None


sys.meta_path.insert(0, _Hook())
