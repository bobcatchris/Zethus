# Benchmark & Optimization Standards

This document establishes the mandatory protocol for logging performance, memory, and timing metrics when performing optimization or qualification work in Zethus.

---

## 1. Directory Structure

All benchmark outputs, receipts, and performance logs **must** be stored per-GPU under the `benchmarks/` directory at the root of the repository:

```text
benchmarks/
├── 5070 Ti/
│   ├── README.md
│   └── <date>_<family>_<workload>.md
├── 9070 XT/
│   ├── README.md
│   └── <date>_<family>_<workload>.md
└── ...
```

*Directory names must match the exact GPU/SKU name (e.g. `5070 Ti`, `9070 XT`, `7900 XTX`, `5060 Ti`).*

---

## 2. Mandatory Metric Table Format

Every benchmark or optimization run report **must** include the standardized metric table:

| GPU/SKU | Quant | Family | Steps | Lora(s) | Attention | Resolution | Seconds | Elapsed Time |
|---|---|---|---|---|---|---|---|---|
| 5070 Ti | W4A8 | H3 fl2va | 8 | | Veda | 480x832 | 10 | 3 m 35 s |

### Column Definitions:
* **GPU/SKU:** Exact hardware device (e.g., `5070 Ti`, `9070 XT`).
* **Quant:** Weight and activation quantization format (e.g., `W4A8`, `INT8`, `NVFP4`, `BF16`).
* **Family:** Engine model family (e.g., `H3 fl2va`, `H3 ref2va`, `FastH3 omni`, `LTX 2.5`).
* **Steps:** Denoising step count (e.g., `8`, `20`).
* **Lora(s):** Comma-separated list of active LoRA adapters and weights (or blank if none).
* **Attention:** Resolved attention kernel (e.g., `Veda`, `VSA`, `Flash`, `SDPA`).
* **Resolution:** Output frame resolution (e.g., `480x832`, `832x480`, `640x640`).
* **Seconds:** Video duration generated in seconds (e.g., `5`, `10`).
* **Elapsed Time:** Total end-to-end wall-clock time from dispatch to completed MP4 decode/mux (e.g., `1 m 12 s`, `3 m 35 s`).

---

## 3. Supplementary Invariant Readings

In addition to the table above, all benchmark logs must confirm compliance with core invariants:
* **Shared GPU Spill:** Must verify `0.0 MB` (`AGENTS.md` Rule 4).
* **Dedicated Peak VRAM:** Must report peak dedicated card memory in MB against hardware budget.
* **Cold vs Warm Load:** Distinguish between cold load (first model load into VRAM) and warm inference.
