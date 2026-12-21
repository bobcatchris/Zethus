"""CPU probe: the Composer's model list shows the checkpoints the engine renders with, and keeps raw weights out
of the way. No GPU, no torch.

  A  the catalogue the gateway serves (GET /api/v1/models): every entry carries a ``role``; the checkpoints are
     exactly the main weights of the pipelines that have a loader (one per pipeline), the LoRA adapters carry their
     own role (``lora``, applied to a checkpoint, never rendered with alone), everything else is raw.
  B  the files that made the list noisy (text encoders, vocoders, segmenters, a file called ``model``, the second
     Wan expert, the older LTX 2.3 distil, encoder GGUFs with no pipeline) are all raw, and no file a pipeline names
     for any other job than the transformer is ever a checkpoint. An uncensored LTX GGUF used to sit here as noise;
     Z-077 gave it a pipeline, so it is a checkpoint now and the noise list follows the catalogue.
  C  ``describe_model`` on made-up names: case, a folder hint, an unknown file.
  D  POST /api/v1/generate: a raw weights file is refused with 501 before anything reaches the worker; a checkpoint
     and a file of a known pipeline are not refused; an id that names neither a catalogue file nor a family
     ("auto", the unselected Studio value) is refused with 422 naming it (Z-415, probe_unknown_model_id.py).
  E  the Composer side, frontend/src/store/useModelStore.ts, bundled with the frontend's own esbuild and run under
     node (probe_model_list.mjs) against this very catalogue: the default list, the "Show all" switch, the filter,
     the grouping, which entries can be picked, and gateways that send no ``role``.
F  the weights are really there, and where they live: every checkpoint the catalogue offers is a file on disk
      (a symlink counts, because the bytes are readable), and the probe names any that link off-drive, since then
      the catalogue depends on that drive staying mounted (AGENTS.md rule 2: models live in S:\\Zethus\\ckpts).
   G  one file reached through a junction is one model (Z-764 / finding 66): a scratch store holding one file by
      two paths lists it once and prints no 'duplicate model id' line; the mutant that removes the same-file fold
      announces the pair again and is caught by name.

    python tools/ops/probe_model_list.py
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi import HTTPException                       # noqa: E402

from app import main as gateway                         # noqa: E402
from app.engine import engine_bridge as eb              # noqa: E402
from app.engine.ipc import routing                       # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def main_file(spec: dict) -> str:
    files = spec["files"]
    return files.get("transformer") or files["high"]


# -- A. the catalogue ---------------------------------------------------------------------------------
models = gateway._discover_models()
by_id = {m["model_id"]: m for m in models}
check(len(models) > 0, "the catalogue lists files", f"{len(models)} files under {gateway.config.CKPTS_DIR}")
check(all(m.get("role") in (eb.ROLE_CHECKPOINT, eb.ROLE_RAW, eb.ROLE_LORA) for m in models),
      "every entry carries a role (checkpoint, raw, or lora for an adapter)")
stems = [m["model_id"] for m in models]
duplicates = sorted({stem for stem in stems if stems.count(stem) > 1})
check(not duplicates, "no two files share one model id", "; ".join(duplicates) or "none")

on_disk = {m["file"].lower(): m["model_id"] for m in models}
expected = {family: on_disk[Path(main_file(spec)).name.lower()]
            for family, spec in eb.FAMILY_SPECS.items() if Path(main_file(spec)).name.lower() in on_disk}
checkpoints = {m["model_id"]: m for m in models if m["role"] == eb.ROLE_CHECKPOINT}
raw = {m["model_id"]: m for m in models if m["role"] == eb.ROLE_RAW}
loras = {m["model_id"]: m for m in models if m["role"] == eb.ROLE_LORA}
check(set(checkpoints) == set(expected.values()), "the checkpoints are exactly the main weights of the pipelines on disk",
      f"listed {sorted(checkpoints)} / expected {sorted(expected.values())}")
check(sorted(m["engine_family"] for m in checkpoints.values()) == sorted(expected),
      "one checkpoint per pipeline (the second Wan expert and the older LTX 2.3 distil are not extra rows)")
check(all(m["runnable"] and m["kind"] in ("image", "video") for m in checkpoints.values()),
      "every checkpoint has a loader and is an image or a video model")
check(len(checkpoints) + len(raw) + len(loras) == len(models), "every file is a checkpoint, a raw file or a LoRA adapter, and only one of them",
      f"{len(checkpoints)} + {len(raw)} + {len(loras)} = {len(models)}")
check(all(m["kind"] == "lora" and m["runnable"] and m["engine_family"] is None for m in loras.values()),
      "a LoRA adapter is applied to a checkpoint, never rendered with on its own: kind 'lora', runnable, no pipeline of its own",
      f"{len(loras)} adapters")
check(not [m["model_id"] for m in checkpoints.values() if m["kind"] == "lora"] and not [m["model_id"] for m in raw.values() if m["kind"] == "lora"],
      "no checkpoint and no raw file is called a LoRA")
# the folder is what tags an adapter (describe_model reads the file's top directory), so the two sets must be the same one: an
# adapter the catalogue stopped tagging would pass every check above as a raw file, and the drawer would lose it
in_lora_folder = {m["model_id"] for m in models if m["family"] in ("loras", "lora")}
if not in_lora_folder:
    print("[NOTE] no LoRA adapters on this install: the folder rule below has nothing to bind")
check(in_lora_folder == set(loras),
      "every file under a loras folder is a LoRA adapter and no other file is one",
      f"{len(in_lora_folder)} under a loras folder, {len(loras)} tagged; untagged {sorted(in_lora_folder - set(loras))[:4]}, "
      f"stray {sorted(set(loras) - in_lora_folder)[:4]}")
check(all(isinstance(m.get("route"), dict) and m["route"].get("mode") in ("native", "hybrid", "legacy")
          and m["route"].get("reason") for m in checkpoints.values()),
      "every checkpoint publishes where it runs and why (plan section 3.4)",
      str({name: (m.get("route") or {}).get("mode") for name, m in checkpoints.items()}))
check(all((m.get("route") or {}).get("mode") not in ("native", "hybrid") for m in raw.values()),
      "a raw file never claims the native core")
for family, model_id in sorted(expected.items()):
    print(f"       {family:<16} {model_id}")
absent = sorted(set(eb.FAMILY_SPECS) - set(expected))
print(f"       (main weights not on disk: {', '.join(absent) or 'none'})")

# -- B. the noise -------------------------------------------------------------------------------------
noise = ["gemma-2-2b-it_quanto_bf16_int8", "gemma-3-12b-it-qat-q4_0-unquantized", "models_t5_umt5-xxl-enc-bf16",
         "Qwen3-VL-8B-Instruct_bf16", "qwen3vl_32b_minimax_h3_nvfp4_awq", "ltx-2.3-22b_vocoder", "ltx-2.5-22b_vocoder_bf16",
         "ltx-2.3-22b_text_embedding_projection", "sam_vit_h_4b8939_fp16", "matanyone", "model",
         "ltx-2.3-22b-ic-lora-hdr-scene-emb", "minimax_h3_fl2va_pdd_8step_heads_bf16",
         "Qwen3.8-9B-Uncensored-Heretic-Q4_K_M", "minimax_h3_t2va_veda_predictor_int8_convrot"]
present = [n for n in noise if n in by_id]
for name in noise:
    if name not in by_id:
        print(f"[NOTE] {name} is not on this install")
check(len(present) > 0, "some of the files that made the list noisy are on this install", f"{len(present)} of {len(noise)}")
check(all(by_id[n]["role"] == eb.ROLE_RAW and not by_id[n]["runnable"] for n in present),
      "encoders, vocoders, projections, segmenters, adapters and an unsupported GGUF are raw and not runnable")
alternates = {"wan2.2_image2video_14B_low_quanto_mbf16_int8": "wan22",
              "ltx-2.3-22b-distilled_diffusion_model_quanto_int8": "ltx23_distilled"}
for name, family in alternates.items():
    if name in by_id:
        e = by_id[name]
        check(e["role"] == eb.ROLE_RAW and e["runnable"] and e["engine_family"] == family,
              f"{name}: raw, although the {family} pipeline claims it (it loads its own main file either way)",
              f"{e['role']} runnable={e['runnable']} family={e['engine_family']}")
    else:
        print(f"[NOTE] {name} is not on this install")
leaks = []
for family, spec in eb.FAMILY_SPECS.items():
    main = Path(main_file(spec)).stem.lower()
    for job, name in spec["files"].items():
        stem = Path(name).stem
        if stem.lower() == main:
            continue
        if eb.describe_model(stem, "support")["role"] != eb.ROLE_RAW:
            leaks.append(f"{family}.{job}: {stem}")
check(not leaks, "no file a pipeline names for another job (encoder, VAE, vocoder, expert, ...) is a checkpoint", str(leaks))
# a family is runnable when the route table has a row for it (no Python loader exists any more, handoff 2026-12-20): its main
# file is its checkpoint. A family without a row (h3_ref2va, the int8 export: only its W4A8 sibling has native rows) keeps the id
# known and answers not runnable, as a model that never had a runner always did.
_with_rows = {r["family"] for r in routing.load_manifest().get("routes", []) if r.get("mode") in ("native", "hybrid")}
for family, spec in eb.FAMILY_SPECS.items():
    stem = Path(main_file(spec)).stem
    got = eb.describe_model(stem, "x")
    if family in _with_rows:
        check(got["role"] == eb.ROLE_CHECKPOINT and got["runnable"] and got["engine_family"] == family,
              f"{family}: {stem} is its checkpoint", str(got["role"]))
    else:
        check(got["engine_family"] == family and not got["runnable"],
              f"{family}: {stem} has no core route on any cell: the id stays known and the model says not runnable (it ran on the Python worker)",
              f"runnable={got['runnable']} role={got['role']}")

# -- C. describe_model on made-up names ---------------------------------------------------------------
loud = eb.describe_model("WAN2.2_IMAGE2VIDEO_14B_HIGH_QUANTO_MBF16_INT8", "wan_2_2")
check(loud["role"] == eb.ROLE_CHECKPOINT, "the name is matched without regard to case (file systems here are case-blind)")
hint = eb.describe_model("a_new_image_model", "qwen_2_1")
check(hint["role"] == eb.ROLE_RAW and hint["kind"] == "image" and hint["runnable"] is False,
      "an image model with no pipeline yet (folder hint): raw, an image, not runnable", str(hint["role"]))
unknown = eb.describe_model("something_else", "encoders")
check(unknown["role"] == eb.ROLE_RAW and unknown["kind"] is None and unknown["runnable"] is False
      and unknown["engine_family"] is None and unknown["clip"] is None, "an unknown file: raw, no kind, not runnable")
check(all("role" in eb.describe_model(n, f) for n, f in (("x", "y"), ("wan2.2_image2video_14B_high", "wan_2_2"), ("a", "qwen_2_1"))),
      "the field is present on every shape describe_model returns, so the UI can tell it from an older gateway")

# -- C2. the quant tag the page's precision badges read -----------------------------------------------
# A W4A8 export is named `..._w4a8_mixed` and carries none of the older markers, so it used to fall through to the "bf16" default and the page lit
# BF16 on a 4-bit model (owner msg-54, 2026-11-09). Every shipped H3 file name is checked, and the families' own files table names them.
quant_names = {
    "10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors": "NVFP4-HQ",
    "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors": "W4A8",
    "minimax_h3_ref2va_pruned_w4a8_mixed.safetensors": "W4A8",
    "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors": "W4A8",
    "MiniMax-H3-FL2VA_int8_convrot.safetensors": "int8_convrot",
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors": "int8_convrot",
    "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors": "int8_convrot",
    "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors": "int8_convrot",
    "wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors": "int8",
    "ltx25_uncensored_v1.1-Q6_K.gguf": "Q6_K",
    "some_model_fp8_e4m3.safetensors": "fp8",
    "plain_model.safetensors": "bf16",
}
wrong_quant = {name: (gateway._quant_of(name), want) for name, want in quant_names.items() if gateway._quant_of(name) != want}
check(not wrong_quant, "the quant tag names what the file really holds (W4A8 is not bf16)", str(wrong_quant))
w4a8_families = [family for family, spec in eb.FAMILY_SPECS.items() if family.endswith("_w4a8")]
check(len(w4a8_families) >= 3 and all(gateway._quant_of(main_file(eb.FAMILY_SPECS[family])) == "W4A8" for family in w4a8_families),
      "every W4A8 family's own main file is tagged W4A8", ", ".join(w4a8_families))

# -- D. the request -----------------------------------------------------------------------------------
class FakeQueue:
    def __init__(self):
        self.items: list[dict] = []

    def put(self, item):
        self.items.append(item)


worker_calls = {"n": 0}


async def worker_up() -> bool:
    worker_calls["n"] += 1
    return True


def post(model_id: str):
    return asyncio.run(gateway.generate(gateway.GenerateRequest(model_id=model_id, prompt="probe", resolution="832x480")))


state = gateway.state
saved = (state.cmd_q, state.ensure_worker, state.active_job_id)
fake = FakeQueue()
state.cmd_q, state.ensure_worker = fake, worker_up      # the endpoint runs for real; only the worker is faked
try:
    for name in present[:6]:
        state.active_job_id = None
        before = worker_calls["n"]
        try:
            post(name)
            check(False, f"POST /api/v1/generate model_id={name} is refused")
        except HTTPException as exc:
            check(exc.status_code == 501 and name in str(exc.detail) and worker_calls["n"] == before and not fake.items,
                  f"POST /api/v1/generate model_id={name}: 501, the worker never hears of it", str(exc.detail))
    pending_entry = {**eb.describe_model("a_new_image_model", "qwen_2_1"), "model_id": "a_new_image_model"}
    real_discover = gateway._discover_models
    gateway._discover_models = lambda: real_discover() + [pending_entry]
    try:
        try:
            gateway._runnable_entry("a_new_image_model")
            check(False, "a known model with no pipeline is refused")
        except HTTPException as exc:
            check(exc.status_code == 501 and "no runnable pipeline" in str(exc.detail),
                  "a known model with no pipeline yet keeps its own refusal text", str(exc.detail))
    finally:
        gateway._discover_models = real_discover
    for name in list(checkpoints)[:1] + [n for n in alternates if n in by_id]:
        state.active_job_id = None
        reply = post(name)
        check(reply.get("status") == "queued" and fake.items[-1]["model_id"] == name,
              f"POST /api/v1/generate model_id={name} is accepted", str(reply))
    # Z-415: an id the catalogue does not list used to be queued and completed as a no-op (it read "auto" here)
    state.active_job_id = None
    before, queued = worker_calls["n"], len(fake.items)
    try:
        post("auto")
        check(False, "POST /api/v1/generate model_id=auto is refused")
    except HTTPException as exc:
        check(exc.status_code == 422 and "'auto'" in str(exc.detail)
              and worker_calls["n"] == before and len(fake.items) == queued,
              "POST /api/v1/generate model_id=auto: 422 naming the id, nothing queued, the worker never asked",
              str(exc.detail))
finally:
    state.cmd_q, state.ensure_worker, state.active_job_id = saved

# -- E. the Composer side -----------------------------------------------------------------------------
node = shutil.which("node")
if node is None:
    check(False, "node is on PATH to run the Composer's useModelStore.ts")
else:
    handoff = ROOT / "Temp" / "model_list_catalogue.json"
    handoff.parent.mkdir(parents=True, exist_ok=True)
    # the studio opens on a fast still checkpoint (Z-045): the Qwen 2.1 Turbo one when it is installed,
    # and only otherwise on the first family of its display order
    default = (next((m["model_id"] for m in checkpoints.values() if m["engine_family"] == "qwen21_turbo"), None)
               or next((m["model_id"] for m in checkpoints.values() if m["engine_family"] == "wan22"), None))
    handoff.write_text(json.dumps({
        "models": models,
        "checkpoints": sorted(checkpoints),
        "raw": sorted(raw),
        "loras": sorted(loras),
        "default": default,
    }), encoding="utf-8")
    run = subprocess.run([node, str(ROOT / "tools" / "ops" / "probe_model_list.mjs"), str(handoff)],
                         cwd=str(ROOT), capture_output=True, text=True)
    sys.stdout.write(run.stdout)
    if run.stderr.strip():
        sys.stdout.write(run.stderr)
    check(run.returncode == 0, "the Composer's model store agrees with the catalogue (node probe exit code)", str(run.returncode))

# -- F. the weights the catalogue advertises are really reachable, and where they live -----------------
# AGENTS.md rule 2: all models live in S:\Zethus\ckpts. A file there may be a symlink into another drive
# (this tree carries many, pointing at the decommissioned G: install). Python's stat follows the link, so
# size_gb and runnable are true, but the bytes are not local: unmount the target and the checkpoint the
# catalogue offers to render with is gone. This names the coupling instead of letting it stay hidden.
ckpts = Path(gateway.config.CKPTS_DIR)
advertised = [m for m in models if m["role"] == eb.ROLE_CHECKPOINT and m["size_gb"] > 0]
absent = [m["model_id"] for m in advertised if not (ckpts / m["relative_path"]).is_file()]
check(not absent, "every checkpoint the catalogue offers is a file that exists on disk",
      f"{len(advertised)} checkpoints checked" if not absent else f"absent: {absent}")

linked: dict[str, int] = {}
for entry in advertised:
    path = ckpts / entry["relative_path"]
    try:
        if not path.is_symlink():
            continue
        drive = str(path.resolve())[:1].upper()
    except OSError:
        continue
    linked[drive] = linked.get(drive, 0) + 1
off_drive = sorted(d for d in linked if d and d != str(ckpts.drive)[:1].upper())
if off_drive:
    total = sum(linked[d] for d in off_drive)
    detail = "; ".join(f"{d}: {linked[d]}" for d in off_drive)
    print(f"[NOTE] {total} of {len(advertised)} advertised checkpoints are symlinks to another drive "
          f"({detail}) - the catalogue depends on that drive being mounted")
else:
    print(f"[NOTE] all {len(advertised)} advertised checkpoints are local to {ckpts}")

# -- G. one file reached through a junction is one model, not a duplicate (Z-764 / finding 66) -------------
# The store on this host is full of junctions and links (ckpts/qwen_2_1 reaching the Zethus copy, download
# subfolders, the restored node_modules trees). When two catalogue paths stat to the same bytes, the scan must
# fold them into the single model they are. The fix is gateway._same_file (main.py) and the guard is the branch at
# "_same_file(path, root / kept)". A probe that only ever saw real duplicate files would stay green with that
# branch deleted, so this builds the junction pair in a scratch store and also runs the mutant that removes the
# fold: the good case keeps one row and prints no shadow line, the mutant announces the pair again.
import os as _os

scratch_g = Path(_os.environ.get("TEMP", str(ROOT / "Temp"))) / "probe_model_list_z764"
try:
    shutil.rmtree(scratch_g)
except OSError:
    pass
store = scratch_g / "ckpts"
real_dir = store / "h3"
real_dir.mkdir(parents=True, exist_ok=True)
payload = b"\0" * 64
# The duplicate branch keys on path.stem: two paths only collide when they carry the same file name, which is the
# real junction case (one file reached from two folders). So the alias is the SAME name in a second folder.
leaf_a = real_dir / "minimax_h3_dit.safetensors"     # the real file
alias_dir = store / "downloads" / "minimax_h3"       # a download folder, the host's idiom for a second path
alias_dir.mkdir(parents=True, exist_ok=True)
leaf_b = alias_dir / "minimax_h3_dit.safetensors"    # a link to the same bytes, same stem
leaf_a.write_bytes(payload)
same_bytes = False
try:
    _os.link(leaf_a, leaf_b)                         # a hard link is one file two names, the same arithmetic as a junction
    same_bytes = leaf_b.is_file()
except OSError:
    same_bytes = False
if not same_bytes:                                   # a host without hard links: try a symlink (may need a privilege)
    try:
        _os.symlink(leaf_a, leaf_b)
        same_bytes = leaf_b.is_file()
    except OSError:
        same_bytes = False
check(same_bytes, "the scratch store has one file reachable by two paths (junction or link)",
      "could not make a second path" if not same_bytes else "")

saved_root_g = gateway.config.CKPTS_DIR
saved_fold_g = gateway._same_file
try:
    gateway.config.CKPTS_DIR = store
    gateway._ANNOUNCED_SHADOWS.clear()
    import io as _io
    from contextlib import redirect_stdout as _redir
    buf = _io.StringIO()
    with _redir(buf):
        rows_folded = gateway._discover_models()
    stems_folded = [m["model_id"] for m in rows_folded]
    print_lines = [ln for ln in buf.getvalue().splitlines() if "[catalogue]" in ln]
    check(len(stems_folded) == len(set(stems_folded)), "the folded scan lists each model id once",
          f"{stems_folded}")
    check("minimax_h3_dit" in stems_folded, "the real file's model is listed", f"{stems_folded}")
    check(not print_lines, "one file through a junction prints no 'duplicate model id' line", f"{print_lines}")

    # the mutant: the fold is gone (every pair of paths reads as two files)
    gateway._ANNOUNCED_SHADOWS.clear()
    gateway._same_file = lambda a, b: False
    buf2 = _io.StringIO()
    with _redir(buf2):
        gateway._discover_models()
    shadow = [ln for ln in buf2.getvalue().splitlines() if "duplicate model id" in ln]
    check(any("minimax_h3_dit" in ln for ln in shadow),
          "mutant \"the junction fold is gone (one file counts as two)\" is caught by the shadow line it prints",
          f"{shadow}" if shadow else "no shadow line: the mutant is not caught")
finally:
    gateway.config.CKPTS_DIR = saved_root_g
    gateway._same_file = saved_fold_g
    gateway._ANNOUNCED_SHADOWS.clear()

print()
print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
sys.exit(1 if failures else 0)
