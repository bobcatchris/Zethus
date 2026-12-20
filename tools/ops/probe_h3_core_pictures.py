"""IPC 1.6 and the gateway's half of the core's own H3 picture stage (ZETHUS_H3_CORE_PICTURES), on the CPU with no model, no card and no core.

The core can make an H3 job's pictures itself (native/core/src/h3_pictures.cpp: the noise tape drawn with the job's seed, each picture encoded by the video VAE's
encoder, the pictures shown to the Qwen3-VL encoder through its vision tower with the prompt). The gateway then sends the pictures as raw pixels and the prompt as
ids with one placeholder per picture (GenerateSpec.first_picture_rgb and last_picture_rgb, tags 36 and 37), and nothing but those two files is staged: no worker
encoder, no worker VAE for the pictures, no noise tape, no text. This probe holds the contract that makes that safe:

  A. the protocol: the proto, protocol.py, messages.hpp and the golden frames speak one version (1.6); the two fields are tags 36 and 37 in all four places (the proto,
     the Python registry, the C++ encoder and decoder); the golden frame `command_generate_core_pictures` decodes to the pictures job it is and encodes back to its bytes;
     a 1.5 codec skips the two fields and reads the rest; the client sends the pixel files and the records beside them, and not the pictures' original bytes;
  B. who gets the core's pictures: an H3 family, a job with a first and/or last picture that is not a benchmark, and a core that advertised pictures.h3 (a core that did
     not: the job ends by name - nothing on this side makes a job's pictures, the worker's encoder and VAE are gone, handoff 2026-12-20). Then
     ZETHUS_H3_CORE_PICTURES decides: 0 is off (the job ends by name), 1 is on whatever the core claims, and when it says nothing only a core that claims the stage
     at the route table's minimum (e2e_verified) is used, unless the family is one the stage is the default of;
  C. the prompt: qwen_tokens makes the engine's presentation (label, markers, ONE placeholder per picture, then the prompt, each segment tokenised on its own), the
     rows a picture takes (picture_rows) are the C++ vision stage's own for every size in its golden file, and the expanded length is what the core will read;
  D. the pre-stage: h3_prestage writes the pictures as the engine shows them (upright, RGB, PIL resize to the job's size) as raw files and the ids as sent, stages no
     noise, no keyframe latents and no text, runs no model, keeps no component and asks the core to decode; a size that is not a multiple of 16, a prompt whose expanded
     length is over the core's window, a reference that cannot be read, a core without pictures.h3 or decode.h3, and ZETHUS_H3_CORE_PICTURES=0 all end the job by name
     with nothing staged - there is no worker's route to keep any more.

Run:  python tools/ops/probe_h3_core_pictures.py        (needs numpy and Pillow)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as bridge                      # noqa: E402
from app.engine.ipc import messages, native_client, wire            # noqa: E402
from app.engine.ipc import protocol as P                            # noqa: E402

os.environ["ZETHUS_TEXT_CACHE"] = "off"

CHECKS = {"pass": 0, "fail": 0}
BEACH = "A calm beach at sunrise, gentle waves rolling onto the sand, soft golden light, slow camera pan"
COMPONENTS = ("text_encoder", "video_vae", "audio_vae")


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


class _Env:
    """ZETHUS_H3_CORE_PICTURES set to a value (or removed) for a block."""

    def __init__(self, value):
        self.value, self.saved = value, os.environ.get("ZETHUS_H3_CORE_PICTURES")

    def __enter__(self):
        if self.value is None:
            os.environ.pop("ZETHUS_H3_CORE_PICTURES", None)
        else:
            os.environ["ZETHUS_H3_CORE_PICTURES"] = self.value

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop("ZETHUS_H3_CORE_PICTURES", None)
        else:
            os.environ["ZETHUS_H3_CORE_PICTURES"] = self.saved


# ------------------------------------------------------------------------------------------------ A. the protocol
def section_protocol() -> None:
    proto = (ROOT / "backend/app/engine/ipc/proto/zethus_ipc.proto").read_text(encoding="utf-8")
    hpp = (ROOT / "native/core/include/zethus/core/ipc/messages.hpp").read_text(encoding="utf-8")
    cpp = (ROOT / "native/core/src/ipc_messages.cpp").read_text(encoding="utf-8")
    golden = json.loads((ROOT / "backend/app/engine/ipc/proto/golden_frames.json").read_text(encoding="utf-8"))

    header = re.search(r"wire contract, version (\d+)\.(\d+)", proto)
    minor = re.search(r"kProtocolMinor\s*=\s*(\d+)", hpp)
    versions = {"proto": f"{header.group(1)}.{header.group(2)}" if header else "?", "protocol.py": f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}",
                "messages.hpp": f"1.{minor.group(1)}" if minor else "?", "golden": golden["_meta"]["protocol"]}
    check("the proto, protocol.py, messages.hpp and the golden frames speak one version, 1.6 or later",
          len(set(versions.values())) == 1 and P.PROTOCOL_MINOR >= 6, json.dumps(versions))
    for name, tag in (("first_picture_rgb", 36), ("last_picture_rgb", 37)):
        field = re.search(rf"PayloadRef\s+{name}\s*=\s*(\d+)\s*;", proto)
        check(f"the proto gives GenerateSpec.{name} tag {tag}", bool(field) and int(field.group(1)) == tag, str(field and field.group(0)))
        check(f"the Python registry has {name} at tag {tag} as a PayloadRef", messages.REGISTRY["GenerateSpec"].get(tag) == (name, "m:PayloadRef"),
              str(messages.REGISTRY["GenerateSpec"].get(tag)))
        check(f"the C++ encoder writes {name} at tag {tag}", f"w.put_message({tag}, encode_payload_ref(*s.{name}));" in cpp)
        check(f"the C++ decoder reads {name} from tag {tag}", f"case {tag}: return take_message(f, decode_payload_ref, &out.{name});" in cpp)
        check(f"messages.hpp declares {name} as an optional PayloadRef", f"std::optional<PayloadRef> {name};" in hpp)
    check("tag 35 stays unassigned in the registry and the proto", 35 not in messages.REGISTRY["GenerateSpec"] and not re.search(r"=\s*35\s*;", proto.split("message GenerateSpec")[1].split("message LoraSpec")[0]))

    vector = golden["command_generate_core_pictures"]
    command = wire.decode_message(messages.REGISTRY, "Command", bytes.fromhex(vector["payload_hex"]))
    spec = command["generate"]
    check("the golden frame decodes to a pictures job", spec.get("model_id") == "h3_eros" and spec.get("frames") == 22 and spec.get("decode_outputs") is True, str(spec))
    check("...with both pixel files by path and the records beside them",
          spec.get("first_picture_rgb", {}).get("path", "").endswith("first_picture.rgb") and spec.get("last_picture_rgb", {}).get("path", "").endswith("last_picture.rgb")
          and "image_start" in spec and "image_end" in spec, str(spec))
    check("...and nothing staged: no noise tape, no keyframe latents, no text states",
          not any(key in spec for key in ("initial_video_noise", "initial_audio_noise", "first_frame_latent", "end_frame_latent", "text_hidden_states", "text_token_tags")), str(sorted(spec)))
    check("it encodes back to its own bytes", wire.encode_message(messages.REGISTRY, "Command", command) == bytes.fromhex(vector["payload_hex"]))

    # a 1.5 peer: a registry without tags 36 and 37 skips the fields and reads everything else
    old = {**messages.REGISTRY, "GenerateSpec": {tag: spec_ for tag, spec_ in messages.REGISTRY["GenerateSpec"].items() if tag not in (36, 37)}}
    seen = wire.decode_message(old, "GenerateSpec", wire.encode_message(messages.REGISTRY, "GenerateSpec", spec))
    check("a 1.5 codec skips tags 36 and 37 and reads the rest of the job",
          "first_picture_rgb" not in seen and "last_picture_rgb" not in seen and seen.get("steps") == 20 and seen.get("decode_outputs") is True, str(seen))

    job = {"model_id": "h3_eros", "prompt": BEACH, "image_b64": "aGVsbG8=", "image_end_b64": "d29ybGQ=",
           "first_picture_rgb_path": "/stage/first_picture.rgb", "last_picture_rgb_path": "/stage/last_picture.rgb"}
    sent = native_client.ZethusCoreClient._generate_spec(None, job)
    check("the client sends both pixel files by path", sent.get("first_picture_rgb") == {"path": "/stage/first_picture.rgb"}
          and sent.get("last_picture_rgb") == {"path": "/stage/last_picture.rgb"}, str(sent))
    check("...with the records beside them naming the same files, and the pictures' original bytes are not sent a second time",
          sent.get("image_start") == {"path": "/stage/first_picture.rgb"} and sent.get("image_end") == {"path": "/stage/last_picture.rgb"}, str(sent))
    only_first = native_client.ZethusCoreClient._generate_spec(None, {**job, "image_end_b64": None, "last_picture_rgb_path": None})
    check("a job with only a first picture sends only that one", "first_picture_rgb" in only_first and "last_picture_rgb" not in only_first and "image_end" not in only_first, str(only_first))
    quiet = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "h3_eros", "prompt": BEACH, "image_b64": "aGVsbG8="})
    check("a job with no pixel files is the one it always was (the original rides as image_start, nothing new)",
          "first_picture_rgb" not in quiet and quiet.get("image_start") == {"inline_bytes": b"hello"}, str(quiet))
    back = wire.decode_message(messages.REGISTRY, "GenerateSpec", wire.encode_message(messages.REGISTRY, "GenerateSpec", sent))
    check("the spec survives the codec", back.get("first_picture_rgb") == {"path": "/stage/first_picture.rgb"} and back.get("last_picture_rgb") == {"path": "/stage/last_picture.rgb"})


# ------------------------------------------------------------------------------------------------ B. who gets the core's pictures
def section_who() -> None:
    caps = {"model.h3_eros": "build_verified", bridge.CORE_H3_PICTURES_CAPABILITY: "build_verified"}      # carries the stage, no claim for it
    claimed = {"model.h3_eros": "build_verified", bridge.CORE_H3_PICTURES_CAPABILITY: "e2e_verified"}
    higher = {bridge.CORE_H3_PICTURES_CAPABILITY: "production_enabled"}
    pictured = {"prompt": BEACH, "image_b64": "x"}
    end_only = {"prompt": BEACH, "image_end_path": "/p/end.png"}
    plain = {"prompt": BEACH}
    check("the capability is the one the core advertises", bridge.CORE_H3_PICTURES_CAPABILITY == "pictures.h3")
    with _Env(None):
        check("no word, no claim: the stage is not asked for (the job would end by name: nothing on this side makes a job's pictures)",
              not bridge.core_h3_pictures_wanted("h3_fl2va", pictured, caps) and not bridge.core_h3_pictures_wanted("h3_eros", pictured, caps) or bool(bridge.H3_CORE_PICTURES_DEFAULT_FAMILIES))
        for family in bridge.H3_CORE_PICTURES_DEFAULT_FAMILIES:
            check(f"no word, no claim: {family} uses the core's own stage (the default the list records)", bridge.core_h3_pictures_wanted(family, pictured, caps))
        check("no word, a claim at the minimum: the core's own stage is the default", bridge.core_h3_pictures_wanted("h3_eros", pictured, claimed))
        check("no word, a claim above the minimum: the default too", bridge.core_h3_pictures_wanted("h3_eros", pictured, higher))
        check("no word, a claim one rung short (graph_verified) is not enough for a family that is not a default",
              bridge.core_h3_pictures_wanted("h3_fl2va", pictured, {bridge.CORE_H3_PICTURES_CAPABILITY: "graph_verified"}) is False)
        check("the default is for every H3 family", all(bridge.core_h3_pictures_wanted(f, pictured, claimed) for f in ("h3_fl2va", "h3_eros", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")))
        check("a family that is not H3 never gets it", not bridge.core_h3_pictures_wanted("ltx25_distilled", pictured, claimed) and not bridge.core_h3_pictures_wanted("wan22", pictured, claimed))
        check("a job with no picture has nothing for the stage (the text stage takes it)", not bridge.core_h3_pictures_wanted("h3_eros", plain, claimed) and not bridge.core_h3_pictures_wanted("h3_eros", None, claimed))
        check("a job with only a last picture is a pictures job", bridge.core_h3_pictures_wanted("h3_eros", end_only, claimed))
        check("a core that did not advertise the stage is not asked", not bridge.core_h3_pictures_wanted("h3_eros", pictured, {"model.h3_eros": "e2e_verified"}))
        check("the text and decode stages' capabilities are not this one's",
              not bridge.core_h3_pictures_wanted("h3_eros", pictured, {bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified", bridge.CORE_H3_DECODE_CAPABILITY: "e2e_verified"}))
        check("the setting reads as None", bridge.core_h3_pictures_setting() is None)
    for word in ("0", "false", "no", "OFF", " off "):
        with _Env(word):
            check(f"ZETHUS_H3_CORE_PICTURES={word!r} is off, even for a core that claims the stage", not bridge.core_h3_pictures_wanted("h3_eros", pictured, claimed) and bridge.core_h3_pictures_setting() == "off")
    for word in ("1", "true", "Yes", "ON"):
        with _Env(word):
            check(f"ZETHUS_H3_CORE_PICTURES={word!r} is on", bridge.core_h3_pictures_wanted("h3_eros", pictured, caps) and bridge.core_h3_pictures_setting() == "on")
    with _Env("maybe"):
        check("a word that is neither says nothing: the default decides", bridge.core_h3_pictures_setting() is None and bridge.core_h3_pictures_wanted("h3_fl2va", pictured, claimed))
    with _Env("1"):
        check("on: a core that advertised the capability is asked, claimed or not", bridge.core_h3_pictures_wanted("h3_fl2va", pictured, caps) and bridge.core_h3_pictures_wanted("h3_fl2va", pictured, claimed))
        check("on: a core that did not advertise it is not asked", not bridge.core_h3_pictures_wanted("h3_eros", pictured, {"model.h3_eros": "e2e_verified"}))
        check("on: an empty capability value is not an advertisement", not bridge.core_h3_pictures_wanted("h3_eros", pictured, {bridge.CORE_H3_PICTURES_CAPABILITY: ""}))
        check("on: a family that is not H3 is never asked", not bridge.core_h3_pictures_wanted("ltx25_distilled", pictured, caps))
        check("on: a job with no picture is not asked", not bridge.core_h3_pictures_wanted("h3_eros", plain, caps))
        check("on: a benchmark or strict-backend run is not asked (the hybrid pre-stage refuses those)",
              not bridge.core_h3_pictures_wanted("h3_eros", {**pictured, "benchmark": True}, caps) and not bridge.core_h3_pictures_wanted("h3_eros", {**pictured, "strict_backend": True}, caps))
    with _Env(None):
        import app.engine.ipc as ipc_package
        real = ipc_package.connected_core_capabilities
        try:
            ipc_package.connected_core_capabilities = lambda *a, **k: None
            check("no core to ask: not asked", not bridge.core_h3_pictures_wanted("h3_eros", pictured))
            ipc_package.connected_core_capabilities = lambda *a, **k: dict(claimed)
            check("no capabilities given: the connected core is asked and a claimed stage is the default", bridge.core_h3_pictures_wanted("h3_eros", pictured))
        finally:
            ipc_package.connected_core_capabilities = real
    # the text stage keeps its own rule: a prompt with a picture is the pictures stage's job, not the text stage's
    check("the text stage still declines a job with a picture", not bridge.core_h3_text_wanted("h3_eros", pictured, {bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified"}))


# ------------------------------------------------------------------------------------------------ C. the prompt
class _Encoding:
    def __init__(self, ids):
        self.ids = ids


class _StubTokenizer:
    """Each character is one token (its code point): enough to see the structure of the presentation and which segments were tokenised on their own."""

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return _Encoding([ord(c) for c in text])


def stub_tokenizer():
    from app.engine import qwen_tokens
    tok = qwen_tokens.QwenPromptTokenizer.__new__(qwen_tokens.QwenPromptTokenizer)
    tok._tokenizer = _StubTokenizer()
    tok.path = "stub"
    return tok


def section_prompt() -> None:
    from app.engine import qwen_tokens as q

    tok = stub_tokenizer()
    label = lambda n: [ord(c) for c in f"<Picture {n}>: "]                  # noqa: E731
    markers = [q.VISION_START, q.IMAGE_PAD, q.VISION_END]
    check("the markers are the engine's (text_encoder.py: VISION_START, IMAGE_PAD, VISION_END)", (q.VISION_START, q.IMAGE_PAD, q.VISION_END) == (151652, 151655, 151653))
    text = [ord(c) for c in "a cat"]
    check("one picture: its label, the markers with ONE placeholder, then the prompt", tok.encode_with_pictures("a cat", 1) == label(1) + markers + text)
    check("two pictures: the first picture's presentation, then the last's (numbered 2), then the prompt", tok.encode_with_pictures("a cat", 2) == label(1) + markers + label(2) + markers + text)
    check("an empty prompt with pictures adds nothing after them (and is not the pad token)", tok.encode_with_pictures("", 1) == label(1) + markers)
    check("no picture and an empty prompt is the one pad token, as the text-only presentation has it", tok.encode_with_pictures("", 0) == [q.TEXT_PAD] and tok.encode("") == [q.TEXT_PAD])
    check("no picture is the text-only ids", tok.encode_with_pictures("a cat", 0) == tok.encode("a cat") == text)

    # the rows a picture takes: the vision stage's golden geometry (native/tests/data/h3_vision_golden.json) is the engine's own arithmetic
    golden = json.loads((ROOT / "native/tests/data/h3_vision_golden.json").read_text(encoding="utf-8"))
    geometry = golden["geometry"]
    wrong = [e for e in geometry if q.picture_rows(e["height"], e["width"]) != (e["grid_h"] // 2) * (e["grid_w"] // 2)]
    check(f"picture_rows is the vision stage's for all {len(geometry)} sizes of its golden file", not wrong, str(wrong[:3]))
    check("the product's sizes: 832x480 is 390 rows, 768x432 is 14 x 24, a thumbnail is scaled up to 64",
          q.picture_rows(480, 832) == 390 and q.picture_rows(432, 768) == 14 * 24 and q.picture_rows(32, 32) == 64 and q.picture_rows(1, 1) == 64)
    check("a huge picture is scaled down into the tower's bound", q.picture_rows(8000, 8000) * 32 * 32 <= q.PICTURE_MAX_SAMPLES)
    try:
        q.picture_rows(0, 5)
        refused = False
    except ValueError:
        refused = True
    check("a picture with no size is refused", refused)
    ids = tok.encode_with_pictures("a cat", 2)
    check("the expanded length is the ids with each placeholder repeated for its picture's rows",
          q.expanded_size(ids, 2, 480, 832) == len(ids) - 2 + 2 * 390)
    fixed = len(tok.encode_with_pictures("", 2))                            # both presentations, no prompt
    over = tok.encode_with_pictures("x" * (q.MAX_TOKENS + 1 - (fixed - 2 + 2 * 390)), 2)
    check("the core's window decides: a prompt one token over it once the pictures' rows are in is over, the one before it is not",
          q.expanded_size(over, 2, 480, 832) == q.MAX_TOKENS + 1 and q.expanded_size(over[:-1], 2, 480, 832) == q.MAX_TOKENS)

    # the real tokenizer, when this machine has the checkpoint folder: the presentation's text segments are the engine's own tokenizer's
    real = Path(os.environ.get("ZETHUS_CKPTS_DIR", "/home/chris/zethus-ckpts")) / "encoders" / "Qwen3-VL-32B-Instruct" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    if (real.parent / "tokenizer.json").is_file():
        try:
            real_tok = q.tokenizer_for(real)
            from tokenizers import Tokenizer
            engine_like = Tokenizer.from_file(str(real.parent / "tokenizer.json"))
            seg = lambda s: [int(i) for i in engine_like.encode(s, add_special_tokens=False).ids]   # noqa: E731
            want = seg("<Picture 1>: ") + markers + seg("<Picture 2>: ") + markers + seg(BEACH)
            check("with the real tokenizer the ids are the engine's: each picture's label and markers, then the prompt", real_tok.encode_with_pictures(BEACH, 2) == want)
            check("...and the label is not merged with the marker or the prompt (separate segments)", seg("<Picture 1>: ")[-1] != q.VISION_START and want[:len(seg("<Picture 1>: "))] == seg("<Picture 1>: "))
        except ImportError as error:
            print(f"[SKIP] real tokenizer: {error}")
    else:
        print("[SKIP] real tokenizer: no Qwen3-VL folder on this machine")


# ------------------------------------------------------------------------------------------------ D. the pre-stage
def picture_png(width: int, height: int, seed: int, orientation: int | None = None) -> bytes:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    image = Image.fromarray(pixels, "RGB")
    out = io.BytesIO()
    if orientation is None:
        image.save(out, format="PNG")
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        image.save(out, format="PNG", exif=exif)
    return out.getvalue()


def section_prestage() -> None:
    import base64
    import inspect

    import numpy as np
    from PIL import Image

    from app.engine import h3_hybrid, qwen_tokens

    job_ids = [f"h3_core_pictures_{i}" for i in range(1, 8)] + ["h3_core_pictures_refs", "h3_core_pictures_two_refs", "h3_core_pictures_bare"]
    real_tokenizer_for, real_tape_word = qwen_tokens.tokenizer_for, os.environ.get("ZETHUS_H3_CORE_TAPE")
    qwen_tokens.tokenizer_for = lambda encoder_file: stub_tokenizer()
    os.environ["ZETHUS_H3_CORE_TAPE"] = "0"          # this section is the pictures': a text-only job's tape is drawn here
    ran = {"draw": 0}
    stages = {bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified", bridge.CORE_H3_PICTURES_CAPABILITY: "e2e_verified",
              bridge.CORE_H3_DECODE_CAPABILITY: "e2e_verified"}

    def fake_draw(seed, geometry, condition_shapes=None):
        ran["draw"] += 1
        return {"video_noise": np.full((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]), 0.5, dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": [np.full(shape, 0.25, dtype="<f4") for shape in (condition_shapes or ())]}

    def refusal(job, **overrides) -> str:
        try:
            h3_hybrid.h3_prestage(job, **{**base, **overrides})
        except bridge.HybridStagingRefused as exc:
            return str(exc)
        return "returned a result"

    def nothing_staged(name: str) -> bool:
        return not (ROOT / "Temp" / "ipc_staging" / name).exists()

    with _Env(None):                                   # the word says nothing: the connected core's claims decide
        try:
            first_png, last_png = picture_png(120, 80, 1), picture_png(90, 140, 2)
            job = {"job_id": job_ids[0], "model_id": "10Eros_Max_H3_FL2VA-NVFP4-HQ", "prompt": BEACH, "resolution": "832x480", "frames": 22, "steps": 8, "seed": 1234,
                   "image_b64": base64.b64encode(first_png).decode(), "image_end_b64": base64.b64encode(last_png).decode()}
            base = dict(emit=lambda e: None, draw=fake_draw, flush=lambda note=None: {"policy": "injected"}, staging_root=ROOT,
                        encoder_file="enc.safetensors", core_capabilities=stages)
            staged = h3_hybrid.h3_prestage(job, **base)
            directory = Path(staged["staging"]["dir"])
            check("no model ran for the pictures: nothing is encoded or drawn on this side (the worker's encoder, its conditioning latents and its VAEs are gone)",
                  ran == {"draw": 0} and not hasattr(h3_hybrid, "encode_conditioning_latents") and not hasattr(h3_hybrid, "_encode_prompt_worker"), str(ran))
            first_file, last_file = directory / "first_picture.rgb", directory / "last_picture.rgb"
            check("the job carries both pixel files by path", staged.get("first_picture_rgb_path") == str(first_file) and staged.get("last_picture_rgb_path") == str(last_file), str(staged))
            width, height = 832, 480
            want_first = Image.open(io.BytesIO(first_png)).convert("RGB").resize((width, height)).tobytes()
            want_last = Image.open(io.BytesIO(last_png)).convert("RGB").resize((width, height)).tobytes()
            check("each file is the picture as the engine resizes it to the job's size: 8-bit RGB, rows from the top, height x width x 3 bytes",
                  first_file.read_bytes() == want_first and last_file.read_bytes() == want_last and len(want_first) == width * height * 3)
            check("the ids ride the job: the presentation with one placeholder per picture", staged.get("text_token_ids") == qwen_tokens.prompt_token_ids_with_pictures("enc", BEACH, 2),
                  str(staged.get("text_token_ids"))[:80])
            check("...the placeholders are in it exactly twice (the core repeats each one)", staged["text_token_ids"].count(qwen_tokens.IMAGE_PAD) == 2)
            staged_names = sorted(path.name for path in directory.iterdir())
            check("nothing else is staged: no noise tape, no keyframe latents, no text states or tags",
                  staged_names == ["first_picture.rgb", "last_picture.rgb", "manifest.json"], str(staged_names))
            check("the job names none of the inputs of the route this side no longer runs",
                  not any(key in staged for key in ("initial_video_noise_path", "initial_audio_noise_path", "first_frame_latent_path", "end_frame_latent_path", "text_hidden_states_path", "text_token_tags_path")),
                  str(sorted(staged)))
            check("the pre-stage keeps no component (the text, the pictures and the clip decode are the core's) and the job asks it to decode",
                  staged["hybrid_components"] == [] and staged.get("decode_outputs") is True, str(staged["hybrid_components"]))
            check("the manifest names who made the pictures and what they were",
                  staged["staging"].get("picture_stage") == "core" and staged["staging"].get("text_stage") == "core_qwen3vl" and staged["staging"].get("decode_stage") == "core"
                  and [p["anchor"] for p in staged["staging"]["pictures"]] == ["first", "end"] and staged["staging"]["pictures"][0]["bytes"] == width * height * 3
                  and len(staged["staging"]["pictures"][0]["sha256"]) == 64, str(staged["staging"]))
            check("the ids' digest is the one the core's receipt will give (staging.token_ids_sha256)",
                  staged["staging"]["token_ids_sha256"] == bridge.text_token_ids_digest(staged["text_token_ids"]))
            check("...and the token count it records is the one the core's encoder reports (encoder_tokens): both placeholders repeated for the 390 rows a picture takes at 832x480",
                  staged["staging"]["tokens"] == len(staged["text_token_ids"]) - 2 + 2 * qwen_tokens.picture_rows(480, 832)
                  == qwen_tokens.expanded_size(staged["text_token_ids"], 2, 480, 832), str(staged["staging"]["tokens"]))
            check("the pre-stage reports where its time went: tokens and pictures, no conditioning, encode or noise_draw",
                  {"tokenize_ms", "pictures_ms"} <= set(staged["prestage_breakdown"]["phases_ms"])
                  and not ({"conditioning_ms", "encode_ms", "noise_draw_ms"} & set(staged["prestage_breakdown"]["phases_ms"])),
                  str(staged["prestage_breakdown"]))
            spec = native_client.ZethusCoreClient._generate_spec(None, {**job, **staged})
            check("the spec built from the staged job sends the pixel files and the ids and none of the staged inputs",
                  spec.get("first_picture_rgb") == {"path": str(first_file)} and spec.get("last_picture_rgb") == {"path": str(last_file)} and "text_token_ids" in spec
                  and spec.get("image_start") == {"path": str(first_file)} and spec.get("decode_outputs") is True
                  and not any(key in spec for key in ("initial_video_noise", "initial_audio_noise", "first_frame_latent", "text_hidden_states")), str(sorted(spec)))

            only_last = h3_hybrid.h3_prestage({**job, "job_id": job_ids[1], "image_b64": None}, **base)
            check("a job with only a last picture stages only that file (one placeholder)",
                  "first_picture_rgb_path" not in only_last and only_last["last_picture_rgb_path"].endswith("last_picture.rgb")
                  and only_last["text_token_ids"].count(qwen_tokens.IMAGE_PAD) == 1
                  and qwen_tokens.IMAGE_PAD in only_last["text_token_ids"] and [ord(c) for c in "<Picture 1>: "] == only_last["text_token_ids"][:13])

            # Z-845 IPC 1.9: FastH3's reference pictures as raw RGB, with their own 32-snapped size.
            ref_job = {"job_id": "h3_core_pictures_refs",
                       "model_id": "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed", "prompt": BEACH,
                       "resolution": "832x480", "frames": 22, "seed": 1234,
                       "image_refs": ["data:image/png;base64," + base64.b64encode(picture_png(200, 80, 9)).decode()],
                       "image_refs_relative_size": 100}
            with_refs = h3_hybrid.h3_prestage(ref_job, **base)
            ref_files = [str(p) for p in Path(with_refs["staging"]["dir"]).glob("reference_0_*.rgb")]
            check("a references-only job stages the reference as raw RGB, with one placeholder and no model run",
                  len(ref_files) == 1 and with_refs.get("image_ref_latent_paths") == ref_files
                  and with_refs["text_token_ids"].count(qwen_tokens.IMAGE_PAD) == 1
                  and ran == {"draw": 0}
                  and "initial_video_noise_path" not in with_refs and "text_hidden_states_path" not in with_refs, str(ran))
            ref_name = re.fullmatch(r"reference_(\d+)_(\d+)x(\d+)\.rgb", Path(ref_files[0]).name) if ref_files else None
            check("the reference file is 8-bit RGB at the engine's 32-snapped size, as its name says",
                  ref_name is not None and Path(ref_files[0]).stat().st_size == int(ref_name[2]) * int(ref_name[3]) * 3, str([Path(p).name for p in ref_files]))
            ref_spec = native_client.ZethusCoreClient._generate_spec(None, {**ref_job, **with_refs})
            check("the spec sends the reference RGB paths in image_refs, not staged latents",
                  ref_spec.get("image_refs") == [{"path": p} for p in ref_files] and "text_token_ids" in ref_spec, str(ref_spec.get("image_refs")))

            # The name is the core's to read (native/core/src/ipc_engine.cpp, read_raw_reference_name): reference_<index>_<width>x<height>.rgb, the indices
            # counting from 0 in the order sent, each reference at its own size. The gateway named them ref<i>_..., a name the core never took; and it read
            # the canvas resolver's (height, width) as (width, height), so a landscape reference was staged on a portrait canvas.
            # 832x480 at 100 percent is a 399360 pixel budget: a 2.5:1 picture takes a 399.68 pixel short edge, snapped to 384 x 992.
            two = {**ref_job, "job_id": "h3_core_pictures_two_refs",
                   "image_refs": ["data:image/png;base64," + base64.b64encode(picture_png(200, 80, 9)).decode(),
                                  "data:image/png;base64," + base64.b64encode(picture_png(80, 200, 17)).decode()]}
            with_two = h3_hybrid.h3_prestage(two, **base)
            names = [Path(path).name for path in with_two["image_ref_latent_paths"]]
            check("each reference file is named as the core reads it: reference_<index>_<width>x<height>.rgb, the indices counting from 0 in the order sent",
                  names == ["reference_0_992x384.rgb", "reference_1_384x992.rgb"], str(names))
            check("...a landscape reference keeps a landscape canvas and a portrait one a portrait canvas, each file as large as its name says",
                  [(picture["width"], picture["height"]) for picture in with_two["staging"]["pictures"]] == [(992, 384), (384, 992)]
                  and [Path(path).stat().st_size for path in with_two["image_ref_latent_paths"]] == [992 * 384 * 3, 384 * 992 * 3],
                  str(with_two["staging"].get("pictures")))
            check("...and each file is its picture resized into that canvas, width by height, rows from the top",
                  Path(with_two["image_ref_latent_paths"][0]).read_bytes() == h3_hybrid.picture_pixels(two["image_refs"][0], None, width=992, height=384, resample=Image.Resampling.LANCZOS)
                  and Path(with_two["image_ref_latent_paths"][1]).read_bytes() == h3_hybrid.picture_pixels(two["image_refs"][1], None, width=384, height=992, resample=Image.Resampling.LANCZOS),
                  str(names))
            check("...the two placeholders sit in the ids, once per reference", with_two["text_token_ids"].count(qwen_tokens.IMAGE_PAD) == 2, str(with_two["text_token_ids"].count(qwen_tokens.IMAGE_PAD)))
            core_src = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8")
            check("the two sides read one name: the core reads reference_%d_%dx%d.rgb, and every file the gateway staged matches it",
                  '"reference_%d_%dx%d.rgb"' in core_src and all(re.fullmatch(r"reference_\d+_\d+x\d+\.rgb", name) for name in names)
                  and ref_name is not None, str(names))

            rotated = h3_hybrid.h3_prestage({**job, "job_id": job_ids[2], "image_b64": base64.b64encode(picture_png(60, 100, 3, orientation=6)).decode(), "image_end_b64": None},
                                            **base)
            upright = Image.open(io.BytesIO(picture_png(60, 100, 3))).convert("RGB").transpose(Image.ROTATE_270).resize((width, height)).tobytes()
            check("a picture with an EXIF orientation is turned upright before it is resized, as the engine does", Path(rotated["first_picture_rgb_path"]).read_bytes() == upright)

            # what ends the job by name: there is no worker's route to keep any more
            ran["draw"] = 0
            odd = refusal({**job, "job_id": job_ids[3], "resolution": "840x480"})
            check("a size that is not a multiple of 16 ends the job by name, with nothing staged and nothing run",
                  "multiple of 16" in odd and "840x480" in odd and "nothing on this side makes a job's pictures" in odd and nothing_staged(job_ids[3]) and ran["draw"] == 0, odd[:200])
            wordy = refusal({**job, "job_id": job_ids[4], "prompt": "x" * 1300})
            check("a prompt whose expanded length is over the core's window ends the job by name, naming the count",
                  "more than the core's window" in wordy and f"is {1332 - 2 + 2 * 390} tokens" in wordy and nothing_staged(job_ids[4]), wordy[:200])
            refs_dir = ROOT / "Temp" / "ipc_staging" / "h3_core_pictures_refs"
            before = sorted(path.name for path in refs_dir.iterdir())
            unreadable = refusal({**ref_job, "image_refs": ["/no/such/reference picture.png"]})
            check("a reference that cannot be read ends the job by name, by its place in the order given",
                  "reference picture 1 could not be read" in unreadable, unreadable[:200])
            check("...and the refusal came before anything was staged for it (the directory is as the job before it left it)",
                  sorted(path.name for path in refs_dir.iterdir()) == before, str(sorted(path.name for path in refs_dir.iterdir())))
            no_pictures = refusal({**job, "job_id": job_ids[5]}, core_capabilities={key: value for key, value in stages.items() if key != bridge.CORE_H3_PICTURES_CAPABILITY})
            check("a connected core without pictures.h3 ends the job by name (the worker's encoder and VAE that used to take it are gone)",
                  "pictures stage (pictures.h3)" in no_pictures and "the connected core does not advertise it" in no_pictures
                  and "nothing on this side makes a job's pictures" in no_pictures and nothing_staged(job_ids[5]), no_pictures[:200])
            no_decode = refusal({**job, "job_id": job_ids[6]}, core_capabilities={key: value for key, value in stages.items() if key != bridge.CORE_H3_DECODE_CAPABILITY})
            check("a connected core without decode.h3 ends the job by name too",
                  "decode stage (decode.h3)" in no_decode and "the connected core does not advertise it" in no_decode
                  and "nothing on this side decodes a clip" in no_decode and nothing_staged(job_ids[6]), no_decode[:200])
            parameters = inspect.signature(h3_hybrid.h3_prestage).parameters
            check("the pre-stage takes none of the old opt-ins: encode, conditions, hybrid_components and the core_* flags (every stage is the core's, and a core without one ends the job by name)",
                  not ({"encode", "conditions", "hybrid_components", "core_text", "core_pictures", "core_decode"} & set(parameters)), str(sorted(parameters)))

            bare = h3_hybrid.h3_prestage({"job_id": "h3_core_pictures_bare", "model_id": "10Eros_Max_H3_FL2VA-NVFP4-HQ", "prompt": BEACH, "resolution": "832x480", "frames": 22, "seed": 7},
                                         **base)
            check("a job with no picture is a text job: its ids, its tape drawn here (this core advertises no tape.h3), no picture file, no component",
                  "first_picture_rgb_path" not in bare and bare["text_token_ids"] == [ord(c) for c in BEACH] and "picture_stage" not in bare["staging"]
                  and ran["draw"] == 1 and "initial_video_noise_path" in bare and bare["hybrid_components"] == [] and bare.get("decode_outputs") is True,
                  f"{ran} {sorted(bare['staging'])}")
        finally:
            qwen_tokens.tokenizer_for = real_tokenizer_for
            if real_tape_word is None:
                os.environ.pop("ZETHUS_H3_CORE_TAPE", None)
            else:
                os.environ["ZETHUS_H3_CORE_TAPE"] = real_tape_word
            for name in job_ids:
                shutil.rmtree(ROOT / "Temp" / "ipc_staging" / name, ignore_errors=True)

    # the owner's word against the stage: the job ends by name, naming the word
    off_id = "h3_core_pictures_off"
    shutil.rmtree(ROOT / "Temp" / "ipc_staging" / off_id, ignore_errors=True)
    with _Env("0"):
        said = refusal({**job, "job_id": off_id})
    check("ZETHUS_H3_CORE_PICTURES=0 ends the job by name, naming the word (no other route is left to fall to)",
          "ZETHUS_H3_CORE_PICTURES=0 turns the core's stage off" in said and nothing_staged(off_id), said[:200])
    shutil.rmtree(ROOT / "Temp" / "ipc_staging" / off_id, ignore_errors=True)


    # the file helper on its own: no picture is None, the path form reads a file
    check("picture_pixels of nothing is None", h3_hybrid.picture_pixels(None, None, width=32, height=32) is None)


def main() -> int:
    for title, section in (("A. the protocol", section_protocol), ("B. who gets the core's pictures", section_who), ("C. the prompt", section_prompt), ("D. the pre-stage", section_prestage)):
        print(f"-- {title}")
        section()
    print(f"{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 0 if CHECKS["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
