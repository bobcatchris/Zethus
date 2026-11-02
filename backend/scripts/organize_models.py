"""
Organize Zethus model checkpoints and presets.
Creates structured subfolders in this tree's ckpts\\ with symlinks/junctions
pointing to the legacy checkpoint tree named by the ZETHUS_WAN2GP_ROOT
environment variable, preserving all presets and encoders while
consuming zero additional disk space on S:.
"""
import os
import sys
import shutil
import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_LEGACY = os.environ.get("ZETHUS_WAN2GP_ROOT", "")
if not _LEGACY:
    raise SystemExit("organize_models.py: set ZETHUS_WAN2GP_ROOT to the legacy checkpoint tree (the directory holding ckpts and profiles); no machine path is built in")
SRC_CKPTS = Path(_LEGACY) / "ckpts"
SRC_PROFILES = Path(_LEGACY) / "profiles"
DST_CKPTS = _REPO / "ckpts"
DST_PRESETS = _REPO / "backend" / "app" / "presets"

# Mapping of destination subfolder -> list of files/patterns or exact filenames
MODEL_MAP = {
    "wan_2_2": [
        "wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors",
        "wan2.2_image2video_14B_low_quanto_mbf16_int8.safetensors",
        "Wan2.2_VAE.safetensors",
        "lightvaew2_1.safetensors",
    ],
    "ltx_video/ltx_2_5": [
        "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
        "ltx-2.5-22b_video_vae_bf16.safetensors",
        "ltx-2.5-22b_audio_vae_bf16.safetensors",
        "ltx-2.5-22b_vocoder_bf16.safetensors",
        "ltx-2.5-22b_text_embedding_projection_bf16.safetensors",
        "ltx-2.5-22b_video_embeddings_connector_bf16.safetensors",
        "ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors",
        "ltx-2.5-22b_audio_embeddings_connector_bf16.safetensors",
        "ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors",
        "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors",
        "LTX-2.5-Licon-MSR-V1_slot_embeddings_bf16.safetensors",
    ],
    "ltx_video/ltx_2_3": [
        "ltx-2.3-22b-distilled_diffusion_model_quanto_int8.safetensors",
        "ltx-2.3-22b-distilled-1.1_diffusion_model_quanto_bf16_int8.safetensors",
        "ltx-2.3-22b-distilled-Q4_K_M_light.gguf",
        "ltx-2.3-22b-distilled-Q4_K_M_lightR.gguf",
        "ltxv23_uncensored_v1.4_Q6_K.gguf",
        "ltx-2.3-22b_vae.safetensors",
        "ltx-2.3-22b_PrunaAI_vae.safetensors",
        "ltx-2.3-22b_audio_vae.safetensors",
        "ltx-2.3-22b_vocoder.safetensors",
        "ltx-2.3-22b_text_embedding_projection.safetensors",
        "ltx-2.3-22b_embeddings_connector.safetensors",
        "ltx-2.3-22b-ic-lora-hdr-scene-emb.safetensors",
    ],
    "ltx_video/upscalers": [
        "ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors",
        "ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors",
        "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
        "ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
        "rife4.26.pkl",
    ],
    "qwen_2_1": [
        "qwen-image-2.1-turbo-int8-convrot.safetensors",
        "qwen_image_21_turbo_7B_int8_convrot.safetensors",
        "qwen_image_21_7B_int8_convrot.safetensors",
        "qwen_vae.safetensors",
        "qwen_vae_config.json",
        "PiD_v1pt5_res2kto4k_sr4x_official_qwenimage_distill_4step_quanto_bf16_int8.safetensors",
    ],
    "minimax_h3": [
        "MiniMax-H3-FL2VA_int8_convrot.safetensors",
        "10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors",
        "minimax_h3_fl2va_pdd_8step_heads_bf16.safetensors",
        "MiniMax-H3-video_vae_fp16.safetensors",
        "MiniMax-H3-audio_vae_fp32.safetensors",
    ],
    "sulphur": [
        "sulphur_dev_fp8mixed.safetensors",
        "flux_vae.safetensors",
    ],
}

# Directories (encoders & support models)
DIR_MAP = {
    "encoders/umt5-xxl": "umt5-xxl",
    "encoders/gemma4-12b-ltx-v1": "gemma4-12b-ltx-v1",
    "encoders/gemma-2-2b-it": "gemma-2-2b-it",
    "encoders/gemma-3-12b-it-qat-q4_0-unquantized": "gemma-3-12b-it-qat-q4_0-unquantized",
    "encoders/Qwen3_5_4B_Abliterated": "Qwen3_5_4B_Abliterated",
    "encoders/Qwen3_5_9B_Abliterated": "Qwen3_5_9B_Abliterated",
    "encoders/Qwen3-VL-4B-Instruct": "Qwen3-VL-4B-Instruct",
    "encoders/Qwen3-VL-8B-Instruct": "Qwen3-VL-8B-Instruct",
    "encoders/Qwen3-VL-32B-Instruct": "Qwen3-VL-32B-Instruct",
    "encoders/qwen_image_21": "qwen_image_21",
    "encoders/chinese-wav2vec2-base": "chinese-wav2vec2-base",
    "encoders/wav2vec": "wav2vec",
    "encoders/minimax_h3": "minimax_h3",
    "encoders/xlm-roberta-large": "xlm-roberta-large",
    "encoders/turbo_vae": "turbo_vae",
    "support/depth": "depth",
    "support/pose": "pose",
    "support/mask": "mask",
    "support/rembg": "rembg",
}

def make_file_symlink(target: Path, link: Path):
    if link.exists() or link.is_symlink():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link)
        print(f"[file link] {link.relative_to(DST_CKPTS)} -> {target.name}")
    except OSError:
        # Fallback to cmd mklink
        subprocess.run(["cmd", "/c", "mklink", str(link), str(target)], check=True, capture_output=True)
        print(f"[cmd link] {link.relative_to(DST_CKPTS)} -> {target.name}")

def make_dir_junction(target: Path, link: Path):
    if link.exists() or link.is_symlink():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    print(f"[dir junction] {link.relative_to(DST_CKPTS)} -> {target.name}")

def link_presets():
    DST_PRESETS.mkdir(parents=True, exist_ok=True)
    preset_sources = [
        SRC_PROFILES / "wan_2_2",
        SRC_PROFILES / "ltx2_distilled_presets",
        SRC_PROFILES / "ltx2_presets",
        SRC_PROFILES / "ltx2_25_dev_accelerators",
        SRC_PROFILES / "qwen21",
        SRC_PROFILES / "minimax_h3_fl2va",
    ]
    copied = 0
    for pdir in preset_sources:
        if not pdir.is_dir():
            continue
        for pfile in pdir.glob("*.json"):
            dst_file = DST_PRESETS / pfile.name
            if not dst_file.exists():
                shutil.copy2(pfile, dst_file)
                copied += 1
    print(f"[presets] Imported {copied} presets into {DST_PRESETS}")

def main():
    print(f"Organizing checkpoints from {SRC_CKPTS} into {DST_CKPTS}...")
    DST_CKPTS.mkdir(parents=True, exist_ok=True)

    # 1. Link files
    for subfolder, files in MODEL_MAP.items():
        sub_dir = DST_CKPTS / subfolder
        sub_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            src_file = SRC_CKPTS / fname
            if src_file.exists():
                dst_file = sub_dir / fname
                make_file_symlink(src_file, dst_file)
            else:
                print(f"[missing] {fname} not found in {SRC_CKPTS}")

    # 2. Link directories (encoders / support)
    for dst_rel, src_rel in DIR_MAP.items():
        src_dir = SRC_CKPTS / src_rel
        if src_dir.is_dir():
            dst_link = DST_CKPTS / dst_rel
            make_dir_junction(src_dir, dst_link)
        else:
            print(f"[missing dir] {src_rel} not found in {SRC_CKPTS}")

    # 3. Presets
    link_presets()
    print("Organization complete.")

if __name__ == "__main__":
    main()
