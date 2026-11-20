# Native dit2d: real checkpoint tensor map (Stage A, 2026-11-19)

Read from the safetensors **headers only** (no weights loaded, no torch) by
`Temp/dit2d_tensor_map.py` / `Temp/dit2d_modules.py`. These are the facts the native
loader in `docs/NATIVE_DIT2D_PLAN.md` stage B must target.

## Qwen-Image-2.1 — `qwen-image-2.1-turbo-int8-convrot.safetensors`

File 7.26 GB, 521 tensors, dtypes BF16 73 / I8 224 / F32 224. **32 transformer blocks**
(`transformer_blocks.0..31`), hidden **4096**, inner **12288**, head dim **128** (norm_q/k
is [128], so 32 heads). The 7B base checkpoint `qwen_image_21_7B_int8_convrot.safetensors`
has the same 32 blocks / shapes plus a 72-byte `comfy_quant` string per I8 linear
(745 tensors total).

| checkpoint tensor (per block) | shape | dtype | native role |
| --- | --- | --- | --- |
| `attn.norm_q.weight`, `attn.norm_k.weight` | [128] | BF16 | QK norm |
| `attn.to_q.weight` + `.weight_scale` | [4096,4096] + [4096,1] | I8/F32 | Q linear (ConvRot rows + row scales) |
| `attn.to_k.weight` + scale | [4096,4096] | I8/F32 | K linear |
| `attn.to_v.weight` + scale | [4096,4096] | I8/F32 | V linear |
| `attn.to_out.0.weight` + scale | [4096,4096] | I8/F32 | attention output |
| `img_mlp.gate_layer.weight` + scale | [12288,4096] | I8/F32 | MLP gate |
| `img_mlp.proj.weight` + scale | [12288,4096] | I8/F32 | MLP up/proj |
| `img_mlp.out.weight` + scale | [4096,12288] | I8/F32 | MLP down |

Non-block tensors: `img_in.weight` [4096,64], `proj_out.weight` [64,4096],
`modulation.1.weight` [16384,4096], `norm_out.linear.weight` [4096,4096],
`time_text_embed.timestep_embedder.linear_1/2.weight`.

**No audio head, no PDD heads, no AdaLN tables** in the DiT — modulation comes from the
time/text embedder. Qwen3-VL **8B** is the text encoder (`ckpts/encoders/Qwen3-VL-8B-Instruct`).

## Krea 2 (Noct V4 int8 ConvRot) — `KreaNoct_V4_int8_convrot.safetensors`

File 13.49 GB, 878 tensors, dtypes F32 355 / BF16 75 / I8 224 / U8 224. **28 blocks**
(`blocks.0..27`), hidden **6144**, MLP inner **16384**, head dim **128**, GQA with
**12 KV heads** (wk/wv [1536,6144] = 1536/128).

| checkpoint tensor (per block) | shape | native role |
| --- | --- | --- |
| `attn.qknorm.qnorm.scale`, `.knorm.scale` | [128] | QK norm (F32 scale) |
| `attn.wq.weight` + scale | [6144,6144] | Q linear |
| `attn.wk.weight` + scale | [1536,6144] | K linear (GQA) |
| `attn.wv.weight` + scale | [1536,6144] | V linear (GQA) |
| `attn.wo.weight` + scale | [6144,6144] | attention output |
| `attn.gate.weight` + scale | [6144,6144] | attention gate |
| `mlp.gate.weight`, `mlp.up.weight` | [16384,6144] | MLP gate/up |
| `mlp.down.weight` | [6144,16384] | MLP down |
| `prenorm.scale`, `postnorm.scale` | [6144] | pre/post norm |
| `mod.lin` | [36864] | modulation vector |

Every I8 linear here also carries a `comfy_quant` [72] U8 descriptor string.

## Consequence for stage B

`H3Block` (50 blocks, fixed `LinearSlot` table, AdaLN curves, PDD heads, audio lane)
cannot be reused unchanged. The native DiT needs a sibling block parameterised by the two
tables above: a Qwen21 block (7 linears, QK norm, 3-linear img MLP) and a Krea block
(8 linears, GQA, attention gate, pre/post norm). Both consume the existing native
int8-ConvRot linear layer (`weight` I8 rows + `weight_scale` F32 row scales) and the HIP
W8A8 GEMM path. The PEFT LoRA reader (`native/models/src/adapter_file.cpp`) already
understands `.lora_A.weight` / `.lora_B.weight` including PEFT's `.default.` spelling;
stage D is a key-rule + fold job, not a new file format.
