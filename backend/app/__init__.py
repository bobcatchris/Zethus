# Zethus backend application package.
#
# Bootstraps import resolution for the vendored Wan2GP-derived modules:
# * ``backend/app/memory`` is placed on ``sys.path`` so the vendored ``mmgp``
#   package stays importable under its original top-level name (``from mmgp
#   import offload``), which the extracted kernels use verbatim.
# Heavy imports (torch / triton / mmgp) happen only inside the engine worker
# subprocess; importing ``app`` itself must stay cheap and torch-free so the
# FastAPI gateway process never links the ROCm runtime.
import sys
from pathlib import Path

_MEMORY_DIR = str(Path(__file__).resolve().parent / "memory")
if _MEMORY_DIR not in sys.path:
    sys.path.insert(0, _MEMORY_DIR)

__version__ = "0.1.0"
