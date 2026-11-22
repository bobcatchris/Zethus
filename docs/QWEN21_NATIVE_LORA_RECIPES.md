# Qwen-Image-2.1 native LoRA recipes (2026-11-21)

## What is installed

| File | Source | SHA256 | Notes |
|---|---|---|---|
| `ckpts/loras/qwen21/chatrlabs-omni-lora-v0.1-bf16.safetensors` | [chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1) | `5991a984…bcba672a` (published `SHA256SUMS`, verified) | rank-128 Omni adapter, step 32,000, BF16 Diffusers/PEFT keys |
| `ckpts/loras/qwen21/chatrlabs-omni-turbo-8step-fp32.safetensors` | same repo | `77e8863b…e42b7c21b0ff9c88cd94b43` (published `SHA256SUMS`, verified) | rank-64 few-step Turbo adapter, FP32 PEFT keys |

Both files were fetched with `curl.exe` to `Temp/lora_downloads`, hash-checked against the
publisher's `SHA256SUMS`, then copied into the catalogue's `ckpts/loras/` tree. The catalogue
resolves them by `id` (file stem) for the `loras` field of `/api/v1/generate`.

The Qwen21 native routes now carry `accepts.adapters: true`. This was necessary: a real LoRA job
was refused by the IPC path because `ipc_adapters.cpp` used the LTX-25 reachable-layer list for
every family; `dit2d_adapter_layers()` now supplies the Qwen21/Krea module sets that
`DitBlock::set_adapters` actually binds.

## Recipes (from the model cards, adapted to the native core)

**Omni v0.1 (text-to-image / editing), standard schedule** — the card's starting point:
- steps **35**, true CFG **5.0**, negative prompt a single space `" "`, LoRA weight **1.0**,
  resolution ~1 MP. The native core's CFG uses a negative text hidden-state leg; an empty/space
  prompt is tokenised to the pad id, which is the honest native equivalent.

**Omni v0.1 + Turbo, fast schedule** — the card's recommended 8-step recipe:
- load **both** adapters at weight **1.0** (Omni first, Turbo second),
- steps **8**, CFG **1.0** (CFG off), resolution ~1 MP.
- The reference fuses Omni into the base and keeps Turbo unfused; the native stack applies both as
  additive low-rank factors at scale 1.0, which is the same linear update.

**Krea 2 Turbo int8** (from the comparison repo, for the Krea families):
- 8 steps, CFG 1, euler/simple, int8 checkpoint on Ampere-class GPUs (1.78× faster than fp8 there).
  The native Krea route already uses the int8 convrot checkpoint and this schedule by default.

## Verified on this host (windows+gfx1100)

- `qwen21_turbo`, real gateway job with `chatrlabs-omni-lora-v0.1-bf16` at 8 steps / CFG 1:
  **completed**, real PNG `zethus_job_78151097ab6.png` (177,406 bytes, valid signature), dedicated
  peak 2.14 GB, shared within floor. Receipt: `outputs/receipts/zethus_gateway_native_lora_omni_20261121.json`.
- Turbo two-adapter recipe: see receipt below.
- CPU probe `tools/ops/probe_qwen21_loras.py` pins the file hashes, the route `accepts.adapters`,
  and the DiT reachable-layer fix; registered in `ci_check.py`.

## Not applied: `e-n-v-y/Qwen-Image-2.1-Fix`

The Fix LoRA was downloaded (`Temp/lora_downloads/qwen-image-2.1-fix-1.0-comfy.safetensors`,
111,612,000 bytes, SHA256 `e4a369158b957aee3a8316d94dbe00c98f7d648ef3d1926ccf7283915b6db60c`;
the publisher provides no `SHA256SUMS`, so this is a measured hash, not a cross-check) but **not
installed as runnable**: it carries 132 DoRA `dora_scale` magnitude tensors and targets a fused
`img_mlp.gate_up` module. The strict native adapter reader refuses DoRA magnitude vectors rather
than silently dropping them, and the Qwen21 DiT binds `img_mlp.gate_layer` + `img_mlp.proj`, not
`gate_up`. Supporting it faithfully needs DoRA magnitude application and a fused-gate_up split in
the native adapter path; neither is present. It is not claimed as working.

## Licences

The Omni adapters are under the Qwen Research License Agreement (non-commercial research and
evaluation unless separately licensed). The comparison repo's scripts are MIT; its model licences
are those of the upstream models. Nothing here re-licenses them.
