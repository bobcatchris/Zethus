# Zethus backend application package.
#
# Bootstraps import resolution for the reference engine and its memory manager:
# * the reference engine root (``backend/engine``, the same directory
#   ``config.REFERENCE_ENGINE_ROOT`` names) is placed on ``sys.path`` so the
#   ``mmgp`` memory manager stays importable under its top-level name
#   (``from mmgp import offload``). Since Z-186 the only copy is
#   ``backend/engine/mmgp`` (v4.4.1 with the Zethus Profile 2/4 budget patch);
#   the older fork under ``backend/app/memory`` is gone, so pointing at it here
#   would leave ``import mmgp`` with nothing to find.
# * ``ZETHUS_REFERENCE_ENGINE_ROOT`` is honoured here as well as in config.py, so
#   a caller that points the engine somewhere else gets that tree's ``mmgp``
#   rather than the vendored default.
# Heavy imports (torch / triton / mmgp) happen only inside the engine worker
# subprocess; importing ``app`` itself must stay cheap and torch-free so the
# FastAPI gateway process never links the ROCm runtime.
import os
import sys
from pathlib import Path

_ENGINE_DIR = os.environ.get("ZETHUS_REFERENCE_ENGINE_ROOT") or str(Path(__file__).resolve().parents[1] / "engine")
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

__version__ = "0.1.0"
