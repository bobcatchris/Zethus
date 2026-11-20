# External recipes reviewed (2026-11-19)

The owner supplied two external sources. Every applied change respects the project's
**native-only** rule: image jobs run in `zethus-core`, never the Python worker, with 0.0 MB
judged shared-memory spill.

## 1. Cybertiron — `krea2-vs-qwen-image-2.1`

https://github.com/Cybertiron/krea2-vs-qwen-image-2.1

A ComfyUI comparison (5 prompts x 2 seeds, 1024x1024) with scripts, workflows, sheets and
timings — not a code dependency. Its actionable, native-compatible findings:

| Finding | Applied here |
| --- | --- |
| Krea 2 Turbo int8 is the fastest t2i on Ampere (1.78x over fp8) | Already the project's Krea int8 checkpoint path; no change needed. |
| Krea 2 for t2i, Qwen-Image-2.1 for editing | Recorded in the model descriptions; no routing change. |
| Krea 2 Turbo: 8 steps, CFG 1, euler/simple | Already `krea2_turbo.json` and `FAMILY_SPECS.krea2_turbo`. |
| Qwen-Image-2.1: 25 steps, CFG 1 | Already the `qwen21` family defaults. |
| Fix LoRA: 20 steps, CFG 3, APG + FreSca | Reviewed; **not applied** — see native-only verdict below. |
| "Prompt enhancers were disabled for fairness" | The enhancer stays a separate explicit stage; H3 image Prompt+ writes one still-image paragraph. |
| Boat-logic lesson: spell out people, poses and object states | Added verbatim to `prompt_plus.H3_IMAGE_PROMPT_INSTRUCTIONS` ("an underspecified 'rowing boat' defaults to oars out with nobody aboard"). |

## 2. ChatR Labs — Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1

https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1

The published adapters (rank-128 Omni, 35 steps / CFG 5 / negative `" "`; rank-64 Turbo,
8 steps / CFG 1) were downloaded and verified against the repo's `SHA256SUMS`, and appeared in
the Studio LoRA drawer. **They were then removed.**

### Native-only verdict

A live test with both adapters at strength 1.0 produced an image, but the route decision was:

```
mode = legacy
reason = "qwen21_turbo: native qualification build_verified is below the required
          e2e_verified; the supervised Python worker runs it"
```

All three `qwen21` route entries (`base`, `turbo`, `noctq`) are `build_verified`: the native
`dit2d` pipeline builds and plans but `Dit2dPipeline::run` refuses with `Errc::Unsupported`.
There is therefore **no native path** for these Diffusers/PEFT adapters. Under the owner's
"we only use native" rule the test is a failure, not a pass.

Removed: the two adapter weights from `ckpts/loras/` and the three presets that would have
sent jobs down the worker (`qwen21_omni_lora_v0_1.json`, `qwen21_omni_turbo_8step.json`,
`qwen21_fix_lora_t2i.json`). The verified source settings are recorded above for the day a
native Qwen2.1 LoRA lane exists; nothing non-native is installed or selectable.

## 3. Prompt+ answer model (the owner's question)

The enhancer uses one model globally: `MODEL_NO = 6` in `backend/app/engine/prompt_plus.py`,
i.e. **Qwen3.8-9B-Uncensored-Heretic, GGUF Q4_K_M (5.78 GB)** at
`ckpts/encoders/Qwen3_5_9B_Abliterated/`, with a Qwen3.5-VL vision tower for text+image mode.

Scoped to the three H3 image families (native generation, unchanged):

- a still-image instruction template (instead of the FL2VA video template that `"h3" in family`
  used to select), with strict adherence and an explicit no-thinking/no-meta output rule;
- private thinking ON but capped at **128 reasoning tokens** (`H3_IMAGE_THINKING_MAX_TOKENS`,
  down from the engine default 2000), with a defensive strip of closed or cap-truncated think
  blocks before the text reaches the image model;
- tuned decode limits (384 max new tokens, temperature 0.85, top_p 0.9).

Live verification: a text-only rewrite returned one 84-word paragraph in 12.2 s with
`think_leak=False` and every requested detail kept. Automated RED→GREEN probe:
`python tools/ops/probe_prompt_plus_instructions.py`.
