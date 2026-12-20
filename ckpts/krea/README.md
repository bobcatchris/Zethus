# Krea 2 (`ckpts/krea/`)

The still-image family the studio catalogues as **Krea 2**: one SingleStreamDiT with a Qwen3-VL-4B text
encoder and the Qwen VAE. Three checkpoints are wired in the engine (`backend/app/engine/engine_bridge.py`,
family keys `krea2_turbo`, `krea2_raw` and `krea_noct`); each is a single `.safetensors` file in this folder.

| Catalogue entry | File | Schedule | On disk |
| --- | --- | --- | --- |
| Krea 2 Turbo | `Krea2Turbo_quanto_bf16_int8.safetensors` | 8 steps, CFG 1 (distilled) | not yet |
| Krea 2 RAW | `Krea2Raw_quanto_bf16_int8.safetensors` | 52 steps, CFG 3.5 (undistilled, takes a negative prompt) | not yet |
| Krea 2 Noct Uncensored V4 | `KreaNoct_V4_int8_convrot.safetensors` | 8 steps, CFG 1 (turbo-based merge) | linked |

## What to fetch

The two vendor checkpoints come from the published Krea 2 release. The int8 build is the one the engine's
memory profile is sized for; the BF16 file is 23.9 GB and does not fit next to the text encoder under
Profile 4 on a 24 GB card.

| File | Size | URL |
| --- | --- | --- |
| `Krea2Turbo_quanto_bf16_int8.safetensors` | 12.56 GB | <https://huggingface.co/the mmgp author/krea-2/resolve/main/Krea2Turbo_quanto_bf16_int8.safetensors> |
| `Krea2Raw_quanto_bf16_int8.safetensors` | 12.56 GB | <https://huggingface.co/the mmgp author/krea-2/resolve/main/Krea2Raw_quanto_bf16_int8.safetensors> |
| `Krea2Turbo_bf16.safetensors` (not used) | 23.88 GB | <https://huggingface.co/the mmgp author/krea-2/resolve/main/Krea2Turbo_bf16.safetensors> |
| `Krea2Raw_bf16.safetensors` (not used) | 23.88 GB | <https://huggingface.co/the mmgp author/krea-2/resolve/main/Krea2Raw_bf16.safetensors> |

Download them into this folder under exactly those names:

```powershell
curl.exe -L -o ckpts\krea\Krea2Turbo_quanto_bf16_int8.safetensors `
  https://huggingface.co/the mmgp author/krea-2/resolve/main/Krea2Turbo_quanto_bf16_int8.safetensors
curl.exe -L -o ckpts\krea\Krea2Raw_quanto_bf16_int8.safetensors `
  https://huggingface.co/the mmgp author/krea-2/resolve/main/Krea2Raw_quanto_bf16_int8.safetensors
```

The licence and the terms of use are the ones the publisher states on the model page
(<https://huggingface.co/the mmgp author/krea-2>). Nothing is redistributed here.

## Why a file that is not here is not in the model list

The catalogue (`GET /api/v1/models`) lists what is in `ckpts/`, and every entry there is a symbolic link to
the weight store that really holds the bytes (the files in `G:\1ai\Zethus\ckpts\`, as the rest of this
tree does). A checkpoint whose file is missing is simply absent from the list rather than offered and then
failing at load.

`KreaNoct_V4_int8_convrot.safetensors` is linked that way and is the one Krea 2 checkpoint that renders
today:

```powershell
New-Item -ItemType SymbolicLink `
  -Path S:\Zethus\ckpts\krea\KreaNoct_V4_int8_convrot.safetensors `
  -Target G:\1ai\Zethus\ckpts\KreaNoct_V4_int8_convrot.safetensors
```

(Linking needs Developer Mode or an elevated shell on Windows; a copy works as well and costs 12.6 GB of
disk.)

## What the engine does with them

- Loader: `_load_krea` in `engine_bridge.py` — one loader, one pipeline class, one interrupt flag; the
  checkpoint's own defaults file (`defaults/krea2_turbo.json`, `defaults/krea2_raw.json`,
  `defaults/krea2_noct_uncensored_v4.json`) carries its sample prompt, and `base_model_type` is what the
  pipeline reads for the turbo/raw schedule.
- Generation: the `krea_noct` / `krea2_turbo` / `krea2_raw` branch of `generate()` — text-to-image at the
  requested size snapped to 32 px, one frame back with `fps` 0.0.
- Composer: `kind: "image"`, so the still controls (aspect, quality tier) appear; RGBA and Prompt+ read as
  `pending` because neither is wired for this family yet. A masked repaint is `pending` as well
  (`Z-027`, `Z-047` in `BOARD.md`).
