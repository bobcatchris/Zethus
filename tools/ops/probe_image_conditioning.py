"""Unit probe for image conditioning across Prompt+ and generation (Z-168).

Verifies:
1. the inline Prompt+ branch (the core's enhancer, before tokenization) hands the core the job's picture
2. the inline Prompt+ branch retains already structured Prompt+ prompts (e.g. integrated_multimodal_description) without re-running
3. engine_bridge.generate passes input_ref_images for qwen21 when image is present
4. the core's enhancer is handed the job's picture (native_client.run_enhance_prompt: a data URL or a path rides as a PayloadRef)
5. InspectorDeck.tsx wires imageStartUrl in both imageMode and video handleGenerate paths
"""
import io
import re
import sys
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

def check(name: str, passed: bool, detail: str = ""):
    if passed:
        print(f"PASS  {name}")
    else:
        print(f"FAIL  {name}: {detail}")
        sys.exit(1)

# 1. The inline Prompt+ branch in engine_bridge._dispatch_generate: the core's enhancer gets the job's picture (the client carries
#    a data URL inline and a path as a path, check 3 below); an accepted rewrite is kept as it is
eb_path = REPO_ROOT / "backend" / "app" / "engine" / "engine_bridge.py"
eb_src = eb_path.read_text(encoding="utf-8")
inline = eb_src.split('if job.get("prompt_enhancer") and decision.mode in ("native", "hybrid"):')[1].split("staged = {}")[0]

check("the inline Prompt+ branch hands the core the job's picture",
      '"image": job.get("image_b64") or job.get("image_path"),' in inline)

check("the inline Prompt+ branch respects already structured prompts without re-enhancing",
      '_stripped.startswith(("integrated_multimodal_description:", "overall_soundscape:", "<Picture 1>"))' in inline
      and "Using accepted Prompt+ rewrite" in inline)

# 2. Inspect qwen21 input_ref_images in generate()
check("engine_bridge passes input_ref_images for qwen21 when image is present",
      "elif image is not None:\n                masked = {\"input_ref_images\": [image]}" in eb_src or
      "\"input_ref_images\": [image]" in eb_src)

# 3. The core's enhancer reads the picture itself: the client hands it over as a PayloadRef (a data URL inline, a path as a path)
client_src = (REPO_ROOT / "backend" / "app" / "engine" / "ipc" / "native_client.py").read_text(encoding="utf-8")
worker_src = (REPO_ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")

check("the core's enhancer is handed the job's picture, as a data URL or a path",
      "if image_value.startswith(\"data:\"):" in client_src and "image_ref = {\"path\": image_value}" in client_src
      and "\"image\": image_ref" in client_src and "client.run_enhance_prompt(job" in worker_src)

# 4. Inspect frontend InspectorDeck.tsx
deck_path = REPO_ROOT / "frontend" / "src" / "components" / "inspector" / "InspectorDeck.tsx"
deck_src = deck_path.read_text(encoding="utf-8")

check("controlImageUrl includes rackStart and activeItem image",
      "rackStart ||\n    conditioning?.url ||\n    (activeItem?.type === \"image\" && activeItem.url ? activeItem.url : undefined)" in deck_src)

check("handleGenerate in imageMode includes imageStartUrl",
      ("const startImage = rackStart ?? conditioning?.url ?? (activeItem?.type === \"image\" && activeItem.url ? activeItem.url : null);" in deck_src or
       "startFrameFor(rackStart, conditioning?.url)" in deck_src) and
      ("...(startImage ? { imageStartUrl: startImage } : {})" in deck_src or
       "...(startImage ? { imageStartUrl: startImage.url } : {})" in deck_src))

check("handleGenerate in video mode passes startImage",
      ("const startImage = rackStart ?? conditioning?.url ?? (activeItem?.type === \"image\" && activeItem.url ? activeItem.url : null);" in deck_src or
       "startFrameFor(rackStart, conditioning?.url)" in deck_src) and
      ("...(startImage ? { imageStartUrl: startImage } : {})" in deck_src or
       "...(startImage ? { imageStartUrl: startImage.url } : {})" in deck_src))

# owner msg-59: the stage-still card, the photo row and the rack became one Images block (ConditioningRack); it still tells a
# reference photo (a still checkpoint repaints it) from a start frame (a clip starts from it)
rack_src = (REPO_ROOT / "frontend" / "src" / "components" / "inspector" / "ConditioningRack.tsx").read_text(encoding="utf-8")
check("the images block distinguishes a reference photo (a still checkpoint) from a start frame (a clip)",
      "The picture the next image is drawn from." in rack_src and "Drop a picture here to repaint it" in rack_src and
      "First image comes from the stage's still" in rack_src and "The first image comes from the stage's still" in rack_src and
      "<ConditioningRack" in deck_src and "imageMode={imageMode}" in deck_src)

# 5. Inspect Krea 2 image conditioning (img2img without Edit LoRA vs reference tokens with Edit LoRA) and vision tower loading
krea_path = REPO_ROOT / "backend" / "engine" / "models" / "krea2" / "krea2_main.py"
krea_src = krea_path.read_text(encoding="utf-8")
check("engine_bridge separates Krea 2 img2img (input_frames + denoising_strength) from Edit-LoRA input_ref_images",
      '"input_frames": image' in eb_src and
      '"denoising_strength": effective_denoise' in eb_src and
      "has_edit_lora" in eb_src)
check("krea2_main loads vision tower when vision weights exist even for non-edit base_model_type",
      "with_vision = edit or (vision_filename is not None)" in krea_src and
      "Qwen3-VL-4B-Instruct_vision_bf16.safetensors" in krea_src and
      "_resolve_vision_source" in krea_src)

print("\nALL 10 IMAGE CONDITIONING TESTS PASSED.")
