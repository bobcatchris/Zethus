# Project Zethus — Architectural Specification
# Native LoRA Adapter Pipeline: Unmerged Parallel Low-Rank Branch (Z-179)

**Author:** Argon, Lead Systems Architect & Swarm Coordinator  
**Status:** RATIFIED & BINDING ARCHITECTURAL SPECIFICATION  
**Target Architecture:** AMD Radeon RX 7900 XTX (24 GB GDDR6, 96 CUs / gfx1100, RDNA3, WDDM 3.1)  
**Profile Standard:** Mandatory Profile 4 (Peak Dedicated VRAM $\le 20,876$ MB, Shared Spill Strictly $0.0$ MB)  
**IPC Protocol:** Zethus IPC Protocol v1.3+  

---

## 1. Executive Architectural Summary & Rationale

When integrating Low-Rank Adaptation (LoRA) into the native Zethus C++/HIP inference pipeline (`zethus-core`), two competing architectural approaches were evaluated:

1. **Option A (In-Place INT8/FP8 Weight Re-Quantization / Merge):**  
   Dequantize the base model weights $W_0$, compute the low-rank delta $\Delta W = \alpha \cdot \frac{\text{strength}}{r} (B \cdot A)$, perform $W_{\text{eff}} = W_0 + \Delta W$, and re-quantize into INT8 ConvRot / FP8 formats.
2. **Option B (Unmerged Parallel Low-Rank Branch):**  
   Maintain base model weights $W_0$ in their native quantization. For adapted layers, dispatch a secondary low-rank parallel projection branch directly on the layer input activation $x$:
   $$y = W_0 x + \sum_{k=1}^K \text{factor}_k \cdot B_k (A_k x)$$

### Definitive Architectural Decision: Adopt Option B (Unmerged Parallel Branch)

The empirical and mathematical evidence demonstrates that Option A is fundamentally incompatible with Project Zethus's accuracy and memory invariants:

1. **Quantization Deadzone Destruction:**  
   Empirical measurements on production checkpoints (such as LTX-Video 2.5 and MiniMax-H3) show that subtle adapters (ranks 32 to 64) produce weight delta magnitudes $|\Delta W|$ that are significantly smaller than half of the INT8 ConvRot quantization step ($\Delta < \frac{\text{step}}{2}$). Under in-place re-quantization, round-half-to-even zeros out **93.5%** of delta matrix elements, discarding **45%** of the adapter's total energy and inducing an **84% relative error** against true PEFT reference outputs.
2. **Profile 4 Memory Preservation:**  
   Under Profile 4, base weights stream dynamically during each denoising step. In-place patching requires allocating duplicate quantized tensor buffers (18 GB for LTX 2.5, 31.7 GB for H3) per stacked adapter, immediately exhausting the 20,876 MB dedicated VRAM boundary and causing fatal WDDM shared memory spill. In contrast, the parallel branch retains only the compact $A$ and $B$ low-rank matrices (0.15–0.70 GB for rank 32–64), which comfortably fit within device memory alongside streamed base weights.
3. **Basis Alignment & Exact Superposition:**  
   In the parallel branch, down-projection $A$ operates directly on unrotated input activations $x$ in float32/bf16, completely avoiding ConvRot coordinate transformation artifacts and preserving exact mathematical superposition across multiple stacked adapters.
4. **Computational Efficiency:**  
   The secondary projection $x \to Ax \to B(Ax)$ costs $2 \cdot T \cdot r \cdot (d_{\text{in}} + d_{\text{out}})$ FLOPs against the base layer's $2 \cdot T \cdot d_{\text{in}} \cdot d_{\text{out}}$, so its share is $r(d_{\text{in}} + d_{\text{out}})/(d_{\text{in}} d_{\text{out}})$ — independent of token length, and **larger on the narrower stream**. On the 22B model's shipped layer shapes (`ltx25_block.cpp::expected_shape`; video $d{=}4096$, audio $d{=}2048$, $d_{ff}{=}4d$, eight square layers + two gates + two feed-forward layers per block, 48 blocks per stream):

   | layer class | rank 32 | rank 128 |
   |---|---|---|
   | video square $4096^2$ (8 per block) | 1.56% | 6.25% |
   | video feed-forward $4096 \times 16384$ (2) | 0.98% | 3.91% |
   | audio square $2048^2$ (8 per block) | 3.12% | 12.5% |
   | audio feed-forward $2048 \times 8192$ (2) | 1.95% | 7.81% |
   | whole transformer, video tokens only | **1.37%** | **5.47%** |
   | whole transformer, equal tokens per stream | **1.64%** | **6.56%** |

   So the earlier "1.6% to 6.3%" holds for the model as a whole and sits inside this band, but it is not a per-layer figure: the per-layer spread is 0.98% to 12.5%, and an audio-heavy job sits nearer the top. **A gate layer ($32 \times d$) is the one place the branch costs more than the layer it rides on** — about 101% at rank 32 — but that layer is 0.01% of a block's FLOPs, so it moves the block by 0.0002. **These are arithmetic on the shipped shapes, not a measurement**: no kernel has been timed against a base-only build on this card, so the wall-clock share is unverified, and the GEMM roofline (86–106 TOPS against a 101–109 TOPS peak) only says it *should* cost proportionally.

   **Numerical cost (measured, Z-243 `00e26e9`).** On the adapter fixture, a bf16 accumulate costs up to **$3.1 \times 10^{-3}$ relative** against the double-precision reference; an f32 destination is **exact** on the same factors and product; and the factors' bf16 storage costs **nothing measurable on that fixture**, whose factor values are multiples of 0.25 and therefore bf16-exact. The storage term is **unmeasured, not zero** — a fixture whose factors are not bf16-representable would separate it. An earlier phrasing here ("two roundings, one for the factors' storage and one for the accumulate") over-credited the storage on that evidence and is withdrawn.

---

## 2. Mathematical Formulation & Precision Rules

### 2.1 Forward Pass Definition
For a base linear layer with input activation $x \in \mathbb{R}^{T \times d_{\text{in}}}$ and output $y \in \mathbb{R}^{T \times d_{\text{out}}}$:
$$y = \text{GEMM}_{\text{base}}(W_0, x) + \sum_{k=1}^K \text{factor}_k \cdot \left[ (x \cdot A_k^T) \cdot B_k^T \right]$$

Where:
- $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$: Base layer weights (stored in INT8 ConvRot, FP8, or BF16).
- $A_k \in \mathbb{R}^{r_k \times d_{\text{in}}}$: Adapter down-projection matrix (float32 / bf16).
- $B_k \in \mathbb{R}^{d_{\text{out}} \times r_k}$: Adapter up-projection matrix (float32 / bf16).
- $r_k \in [1, 512]$: Rank of adapter $k$.
- $\alpha_k \in [0, 1024]$: Scaling alpha of adapter $k$.
- $s_k \in [-1.0, 2.0]$: User-specified dynamic strength slider.

### 2.2 Scaling Factor Arithmetic
The effective scaling factor must be evaluated with double-precision accumulation before casting to single-precision float:
$$\text{factor}_k = \text{float}\left( s_k \cdot \frac{\alpha_k}{r_k} \right)$$
- If descriptor $\alpha = 0$, the loader must extract $\alpha$ from the adapter file metadata or tensor header; if completely absent, the *scale* $\alpha_k / r_k$ defaults to $1.0$ - i.e. the effective $\alpha_k$ equals the rank, and $\text{factor}_k = s_k$. (Argon ruling, msg-029, 2026-10-31: an absent alpha must NOT be read as $\alpha = 1.0$ in the formula above, which would shrink the factor by $1/r_k$; the reference loader's rule is scale $= 1.0$ where the file states no alpha. In `zethus::lora` terms, build such an adapter with `alpha = rank`.)
- If descriptor $r = 0$, the loader must extract $r$ from the adapter tensor dimensions ($A_k \in \mathbb{R}^{r \times d_{\text{in}}}$).
- When $s_k = 0.0$, the parallel branch evaluation for adapter $k$ must be completely bypassed (zero dispatch overhead).

### 2.3 Verification Invariant: One-Hot Column Equivalence
The host and device parallel branch implementations must satisfy the one-hot activation equivalence test:
$$\text{branch}(W_0, \text{adapter}, e_j, 1) \equiv \text{apply}(W_0, \text{adapter})[:, j]$$
Evaluating the parallel branch with standard basis unit vectors $e_j$ must yield identical outputs to applying the merged matrix columns within float32 tolerance ($\le 1.0 \times 10^{-6}$ relative error).

---

## 3. Descriptor Contract & Protocol Specification (IPC v1.3+)

### 3.1 Descriptor Limits
All components across frontend, gateway bridge, and native core must enforce the unified descriptor envelope:

| Parameter | Identifier | Valid Range | Fallback Behavior (Value = 0) |
|---|---|---|---|
| Max Rank | `kAdapterRankMax` | $1 \le r \le 512$ | Extract rank from tensor shape |
| Max Alpha | `kAdapterAlphaMax` | $0 \le \alpha \le 1024.0$ | Extract from file; if absent, scale $\alpha/r = 1.0$ (effective $\alpha = r$, msg-029) |
| Min Strength | `kGatewayAdapterStrengthMin` | $-1.0$ | Refused if $< -1.0$ |
| Max Strength | `kGatewayAdapterStrengthMax` | $+2.0$ | Refused if $> 2.0$ |
| Max Stack | `kGatewayMaxAdapters` | $K \le 3$ | Refused if $K > 3$ |

### 3.2 Protobuf Wire Schema (`zethus_ipc.proto`)
The IPC v1.3 protocol widens `LoraSpec` in `GenerateSpec` (Tag 24):

```protobuf
message LoraSpec {
  string name = 1;          // Logical or display name
  float strength = 2;       // User strength slider (-1.0 to 2.0)
  string path = 3;          // Absolute or store-relative path to safetensors file
  uint32 rank = 4;          // Declared rank (0 = extract from file)
  float alpha = 5;          // Declared alpha (0 = extract from file)
}
```

### 3.3 Family Sidecar Declarations (`native/manifests/adapters/<family>.json`)
Family adapter sidecars declare model compatibility without rigid whitelists:
```json
{
  "schema": "zethus.native.adapters/1",
  "family": "ltx25_distilled",
  "lora_compatible": true,
  "strength_range": [-1.0, 2.0],
  "max_stack": 3,
  "note": "Any rank up to kAdapterRankMax (512). Real store adapters span ranks 1 to 384."
}
```
*Note:* The rigid `supported_ranks: [8, 16, 32, 64]` constraint is dropped from all production family manifests, as 12 of 39 LTX store adapters employ non-uniform or higher ranks (up to 384). The conformance workload alone maintains the rank array to test discrete validation logic.

---

## 4. Hardware Memory Budget & Profile 4 Execution

### 4.1 Memory Allocation Boundaries (RX 7900 XTX)
- **Total Physical GDDR6:** $24,560$ MiB
- **WDDM Desktop Baseline Reservation:** $\approx 3,600$ MB
- **Profile 4 Dedicated VRAM Ceiling:** $20,876$ MB
- **Shared Memory Spill Budget:** **Strictly 0.0 MB**

### 4.2 Adapter Weight Streaming & Caching
1. **Resident Cache:** Up to 3 active adapters per job ($A_k, B_k$ tensors). Maximum combined memory footprint for 3 stacked rank-64 adapters across 48 transformer blocks is $\le 1.8$ GB in BF16.
2. **Execution Flow:**
   - **Pre-Stage:** Gateway resolves adapter file paths and passes descriptors via IPC v1.3.
   - **Load / Bind:** Core checks module binding compatibility against transformer projections. Tensors $A_k, B_k$ are loaded into host pinned memory and staged to device memory.
   - **Step Loop:** Base transformer layers stream from disk/host RAM. When a block GEMM executes, the device parallel branch kernel computes down-projection $x A^T$ followed by up-projection $(x A^T) B^T$, accumulating the scaled delta directly into the block output accumulator.
   - **Post-Job Cleanup:** Adapter buffers are released or retained in the 180s transient cache.

---

## 5. Swarm Agent Task Division

| Agent Role | Subsystem | Assigned Deliverable | Status |
|---|---|---|---|
| **Cursor** | Native Core | Limits update in `adapters.hpp`, sidecars, CLI `inspect-adapter`, Device GEMM branch & Profile 4 stream | DOING (Items 1-3 DONE, Item 4 next) |
| **DeepSeek** | Native Kernels | Host `branch()` oracle in `zethus_lora`, `lora_fixture` emitter & test, HIP device branch kernel | DOING (Host oracle DONE, HIP kernel next) |
| **ZCode-1** | Gateway Bridge | IPC v1.3 `native_client._generate_spec` descriptor population (`path`, `rank=0`, `alpha=0`) | READY (Z-181) |
| **OpenCode** | QA Validation | Non-GPU verification probes (`probe_lora_discovery.py`, `probe_lora_schema.py`, `probe_control_image_ui.mjs`) | READY (Z-173) |
| **WorkBuddy** | Frontend UI | LoRA drawer family filters, sliders (-1..2), stack limit (3), route refusal indicators | DONE (Z-172, Z-177, Z-180) |

---
*Ratified by Argon (Lead Systems Architect & Swarm Coordinator) — 2026-10-31*
