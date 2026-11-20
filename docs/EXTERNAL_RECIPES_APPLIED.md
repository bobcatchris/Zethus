# External recipes applied (2026-11-19)

Two external sources were applied by the owner's request. Neither changes the native-only
contract for the three H3 image families — they stay in `zethus-core` with 0.0 MB spill.

## 1. Cybertiron — `krea2-vs-qwen-image-2.1`

https://github.com/Cybertiron/krea2-vs-qwen-image-2.1

The repo is a ComfyUI comparison (5 prompts x 2 seeds, 1024x1024) with companion scripts,
workflows, sheets and timings — not a code dependency. Its actionable findings:

| Finding | Applied here |
| --- | --- |
| Krea 2 Turbo int8 is the fastest t2i on Ampere (1.78x over fp8) | Already the project's Krea checkpoint path (`KreaNoct_V4_int8_convrot`, `krea2_turbo` int8); no change needed. |
| Krea 2 t2i, Qwen-Image-2.1 editing | Recorded in the Qwen21 preset descriptions; no routing change. |
| Krea 2 Turbo: 8 steps, CFG 1, euler/simple | Already `krea2_turbo.json` and `FAMILY_SPECS.krea2_turbo`. |
| Qwen-Image-2.1: 25 steps, CFG 1 | Already `qwen21_base` defaults (40 steps) / `qwen21_turbo` (8). |
| Fix LoRA: 20 steps, CFG 3, APG + FreSca, author's negative | New preset `qwen21_fix_lora_t2i.json` (details name APG 1/10/0.3 and FreSca 1/2/8). |
| "Prompt enhancers were disabled for fairness" | The enhancer stays a separate, explicit stage; H3 image Prompt+ now writes one still-image paragraph, never an audiovisual scene. |
| Boat-logic lesson: spell out people, poses and object states | Added verbatim guidance to `prompt_plus.H3_IMAGE_PROMPT_INSTRUCTIONS` ("an underspecified 'rowing boat' defaults to oars out with nobody aboard"). |

## 2. ChatR Labs — Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1

https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1

Both adapters downloaded into `ckpts/loras/` and verified against the repo's `SHA256SUMS`:

| file | SHA-256 (verified) | use |
| --- | --- | --- |
| `chatrlabs-omni-lora-v0.1-bf16.safetensors` | `5991a984…a672a` | rank-128 Omni, t2i + editing, 35 steps / CFG 5 / negative `" "` |
| `chatrlabs-omni-turbo-8step-fp32.safetensors` | `77e8863b…d94b43` | rank-64 Turbo on top of Omni, 8 steps / CFG 1 |

Both are discovered automatically by the gateway's LoRA scanner (`role: lora` in
`GET /api/v1/models`) and are selectable in the Studio's LoRA drawer.

New presets:

- `qwen21_omni_lora_v0_1.json` — 35 steps, CFG 5, single-space negative, 1024x1024, VAE tiling off.
- `qwen21_omni_turbo_8step.json` — Omni + Turbo at 1.0, 8 steps, CFG 1, ~6-7x faster.

**Caveat:** the published weights use Diffusers/PEFT `lora_A`/`lora_B` keys. The project's native
LoRA path expects the ComfyUI/Kohya layout; adapter fitness is judged by the core's per-adapter
verdicts in the catalogue. The Qwen21 families themselves run on the supervised worker (the native
dit2d pipeline refuses by design), which is outside the H3 native-only contract.

License: Qwen Research License Agreement — non-commercial research and evaluation.

## 3. Prompt+ answer model (the owner's question)

The enhancer uses one model globally: `MODEL_NO = 6` in `backend/app/engine/prompt_plus.py`,
i.e. **Qwen3.8-9B-Uncensored-Heretic, GGUF Q4_K_M (5.78 GB)** at
`ckpts/encoders/Qwen3_5_9B_Abliterated/`, with a Qwen3.5-VL vision tower for text+image mode.

Scoped to the three H3 image families only:

- a still-image instruction template (instead of the FL2VA video template that `"h3" in family`
  used to select), with strict adherence to the user's details and output-only wording;
- private thinking ON but capped at **128 reasoning tokens** (`H3_IMAGE_THINKING_MAX_TOKENS`,
  down from the engine default 2000), with a defensive strip of closed or cap-truncated think
  blocks before the text reaches the image model;
- tuned decode limits (384 max new tokens, temperature 0.85, top_p 0.9).

Browser-verified: a text-only rewrite of "a cat astronaut" returned one 100-word paragraph with no
thinking, headings, soundscape or meta, in 11 s. Automated RED→GREEN probe:
`python tools/ops/probe_prompt_plus_instructions.py`.
