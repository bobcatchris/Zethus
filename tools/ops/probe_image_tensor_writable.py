#!/usr/bin/env python3
"""CPU probe for Z-410: verifies _image_tensor produces no UserWarning regarding non-writable arrays."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.engine.engine_bridge import _image_tensor


def main() -> int:
    img = Image.new("RGB", (64, 64), color=(128, 64, 32))

    # Catch any UserWarning (specifically "The given NumPy array is not writable")
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")
        tensor_2d = _image_tensor(img, 32, 32, frame=False)
        tensor_frame = _image_tensor(img, 32, 32, frame=True)

    # Check for warnings
    numpy_warnings = [
        w for w in captured_warnings
        if issubclass(w.category, UserWarning) and "not writable" in str(w.message)
    ]

    if captured_warnings:
        for w in captured_warnings:
            print(f"Captured warning: {w.category.__name__}: {w.message}")

    if numpy_warnings:
        print(f"FAIL: {len(numpy_warnings)} non-writable NumPy warning(s) emitted", file=sys.stderr)
        return 1

    if captured_warnings:
        print(f"FAIL: unexpected warnings emitted ({len(captured_warnings)})", file=sys.stderr)
        return 1

    assert tensor_2d.shape == (3, 32, 32), f"Expected (3, 32, 32), got {tensor_2d.shape}"
    assert tensor_frame.shape == (3, 1, 32, 32), f"Expected (3, 1, 32, 32), got {tensor_frame.shape}"

    # Mutant sensitivity test: verify that torch.from_numpy(np.asarray(...)) indeed triggers UserWarning
    import numpy as np
    import torch
    resized = img.resize((32, 32))
    with warnings.catch_warnings(record=True) as mutant_warnings:
        warnings.simplefilter("always")
        _ = torch.from_numpy(np.asarray(resized))
    
    assert any(
        issubclass(w.category, UserWarning) and "not writable" in str(w.message)
        for w in mutant_warnings
    ), "Mutant test failed: np.asarray did not trigger non-writable UserWarning"

    print("PASS: _image_tensor generated tensors with zero warnings (mutant proven)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
