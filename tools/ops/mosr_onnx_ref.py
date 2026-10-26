"""Reference output of the fast upscaler from the author's own ONNX export (a second implementation).

Runs in the scratch environment ``Temp/ort-venv`` (numpy + onnxruntime only, no torch) so that
``probe_mosr.py`` can compare the reimplemented network with an independent one:

    Temp\\ort-venv\\Scripts\\python.exe tools\\ops\\mosr_onnx_ref.py <model.onnx> <input.npy> <output.npy>

``input.npy``: float32 (1, 3, H, W) in [0, 1]; ``output.npy``: float32 (1, 3, 4H, 4W).
"""
import sys

import numpy as np
import onnxruntime as ort


def main() -> int:
    model, source, target = sys.argv[1:4]
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    first = session.get_inputs()[0]
    print("input ", first.name, first.shape, first.type)
    print("output", session.get_outputs()[0].name, session.get_outputs()[0].shape)
    x = np.load(source).astype(np.float32)
    y = session.run(None, {first.name: x})[0]
    np.save(target, y.astype(np.float32))
    print("wrote ", target, y.shape, float(y.min()), float(y.max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
