#!/usr/bin/env python3
"""The engine's own FastH3 forward, on the card, for the frozen anchor job: the FIRST model call's tensors, to be held against the
native core's diagnostic taps (ZETHUS_H3_TAPS) layer by layer.

Why: the native FastH3 run on the card passes every memory and kernel gate but its video latent is only cosine 0.77 from the legacy
anchor (the audio latent is 0.99). Whether that is a real difference of semantics in some layer, or the sensitivity of an 8 step
student to bf16 differences, is decided by the first call alone: if the hidden state of block 0, 1, 2 ... agrees with the engine's to
bf16 noise and then drifts smoothly, it is sensitivity; if one layer jumps, that layer is the bug.

What it does (the product's own functions, nothing re-implemented)
  * loads the family through the worker's own PipelineCache.ensure('h3_fasth3_omni') (the loader, the memory profile and the VSA wiring
    of the anchor run) and runs engine_bridge.generate() on the anchor's job (832x480, 175 frames, seed 1234, 8 steps, the frozen
    prompt) with the Prompt+ stage skipped, as the anchor run had it off;
  * torch forward hooks on the engine's own modules record, on that first call: the model's inputs (noisy video and audio latents, the
    two sigmas, the refined text rows, the token tags), the time embedding, the video and audio patch embeddings, every block's input
    (block 0 only: the hidden state before the first block) and the output of the blocks asked for, the two heads' rows, and the model's
    velocities; the VSA policy's own kept tile ids (block_index's `top`) for the layers asked for;
  * raises out of the first call's last hook, so the run costs one step, not eight.

It touches no weights and writes only under Temp/. Run it under the GPU lease with the ROCm interpreter:

    native/tools/gateway_session/h3_probe.ps1            (acquires the lease, runs this, releases it)

or by hand: <ROCm python> native/tools/h3_legacy_probe.py --out Temp/golden/h3_fasth3_step0_legacy.safetensors
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("TEMP", str(ROOT / "Temp"))
os.environ.setdefault("TMP", os.environ["TEMP"])
os.environ.setdefault("TMPDIR", os.environ["TEMP"])

FAMILY = "h3_fasth3_omni"
PROMPT = ("a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, "
          "warm rim light, fine dust in the air")


class ProbeDone(BaseException):
    """Raised out of the first model call, once everything asked for is recorded (a BaseException: no `except Exception` of the
    engine's may swallow it)."""


def parse_list(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item.strip() != ""]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "Temp" / "golden" / "h3_fasth3_step0_legacy.safetensors"))
    parser.add_argument("--blocks", default="0,1,2,3,5,8,12,16,24,32,40,49", help="blocks whose output is recorded")
    parser.add_argument("--selection", default="0,1,2,8,24,49", help="blocks whose VSA tile selection is recorded")
    parser.add_argument("--vsa-io", default="0,24", help="blocks whose whole VSA call is recorded (q, k, v and the gate in, the result "
                                                           "out: 1.5 GB each), so another implementation can be run on the same inputs")
    parser.add_argument("--frames", type=int, default=175)
    parser.add_argument("--resolution", default="832x480")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    blocks, selected, vsa_io = set(parse_list(args.blocks)), set(parse_list(args.selection)), set(parse_list(args.vsa_io))

    from app.engine import engine_bridge
    engine_bridge.set_environment_defaults()
    engine_bridge.prepare_environment()
    import torch
    from safetensors.torch import save_file

    recorded: dict = {}
    notes: dict = {"family": FAMILY, "blocks": sorted(blocks), "selection_blocks": sorted(selected), "vsa_io": sorted(vsa_io), "frames": args.frames,
                   "resolution": args.resolution, "seed": args.seed, "steps": args.steps, "prompt": args.prompt}

    def cpu(tensor, dtype=None):
        tensor = tensor.detach()
        if dtype is not None:
            tensor = tensor.to(dtype)
        return tensor.to("cpu").contiguous().clone()

    started = time.perf_counter()

    def note(message):
        print(f"[probe +{time.perf_counter() - started:6.1f}s] {message}", flush=True)

    cache = engine_bridge.PipelineCache()
    handle = cache.ensure(FAMILY, note)
    pipeline = handle["pipeline"]
    transformer = pipeline.transformer
    note(f"loaded; {len(transformer.blocks)} blocks, vsa policy {type(transformer.vsa_attention).__name__}")
    calls = {"model": 0}

    # ---- the model call: inputs on the way in, velocities on the way out, and the end of the probe
    def model_pre_hook(module, call_args, call_kwargs):
        calls["model"] += 1
        if calls["model"] > 1:
            raise ProbeDone
        names = ("video_x", "audio_x", "sigma_video", "sigma_audio", "context", "payload")
        values = dict(zip(names, call_args))
        values.update({name: call_kwargs[name] for name in names if name in call_kwargs})
        recorded["in.video_x"] = cpu(values["video_x"], torch.float32)
        recorded["in.audio_x"] = cpu(values["audio_x"], torch.float32)
        recorded["in.sigma_video"] = cpu(values["sigma_video"].flatten(), torch.float32)
        recorded["in.sigma_audio"] = cpu(values["sigma_audio"].flatten(), torch.float32)
        context = values["context"]
        recorded["in.text_embeds"] = cpu(context[0], torch.float32 if context[0].dtype != torch.bfloat16 else None)
        recorded["in.text_token_tags"] = cpu(values["payload"]["text_token_tags"].view(-1), torch.int64)
        notes["video_x_shape"] = list(values["video_x"].shape)
        notes["audio_x_shape"] = list(values["audio_x"].shape)
        notes["text_embeds_shape"] = list(context[0].shape)
        note(f"first model call: video {tuple(values['video_x'].shape)}, audio {tuple(values['audio_x'].shape)}, "
             f"text {tuple(context[0].shape)}, sigma_video {float(values['sigma_video'].flatten()[0]):.6f}, "
             f"sigma_audio {float(values['sigma_audio'].flatten()[0]):.6f}")

    def model_hook(module, call_args, call_kwargs, output):
        video_velocity, audio_velocity = output
        recorded["out.video_velocity"] = cpu(video_velocity, torch.float32)
        recorded["out.audio_velocity"] = cpu(audio_velocity, torch.float32)
        note("first model call done; recorded the velocities")
        raise ProbeDone

    transformer.register_forward_pre_hook(model_pre_hook, with_kwargs=True)
    transformer.register_forward_hook(model_hook, with_kwargs=True)

    # ---- the pieces of the call
    original_time_embedding = transformer._time_embedding

    def time_embedding(timesteps, table=None):
        result = original_time_embedding(timesteps, table) if table is not None else original_time_embedding(timesteps)
        if calls["model"] == 1 and "time_embedding" not in recorded:
            recorded["time_embedding"] = cpu(result, torch.float32)
            recorded["time_embedding.timesteps"] = cpu(timesteps, torch.float32)
        return result

    transformer._time_embedding = time_embedding

    def keep_output(name, dtype=None):
        def hook(module, call_args, output):
            if calls["model"] == 1 and name not in recorded:
                recorded[name] = cpu(output, dtype)
        return hook

    transformer.video_patch_proj.register_forward_hook(keep_output("video_embeds", torch.float32))
    transformer.audio_patch_proj.register_forward_hook(keep_output("audio_embeds", torch.float32))

    def heads_hook(module, call_args, output):
        if calls["model"] == 1 and "video_rows" not in recorded:
            video_rows, audio_rows = output
            recorded["video_rows"] = cpu(video_rows, torch.float32)
            recorded["audio_rows"] = cpu(audio_rows, torch.float32)

    transformer.final_layer.register_forward_hook(heads_hook)

    # the per-row timesteps the model derives from the two sigmas (what the time embedding is asked for), as the model makes them
    tmod = sys.modules[type(transformer).__module__]
    original_row_timesteps = tmod.build_row_timesteps

    def build_row_timesteps(layout, video_timestep, audio_timestep, condition_video_timestep, condition_audio_timestep, *rest, **kwargs):
        result = original_row_timesteps(layout, video_timestep, audio_timestep, condition_video_timestep, condition_audio_timestep, *rest, **kwargs)
        if calls["model"] == 1 and "row_timesteps" not in notes:
            unique = result[0]
            notes["row_timesteps"] = {"video": float(video_timestep), "audio": float(audio_timestep), "condition_video": float(condition_video_timestep),
                                      "condition_audio": float(condition_audio_timestep), "rest": [repr(x) for x in rest],
                                      "unique": [float(x) for x in unique.flatten().tolist()[:8]], "unique_count": int(unique.numel())}
            note(f"row timesteps: {notes['row_timesteps']}")
        return result

    tmod.build_row_timesteps = build_row_timesteps

    for index, block in enumerate(transformer.blocks):
        def adaln_hook(module, call_args, output, index=index):   # the six chunks of every block's modulation, [6, rows, hidden]: small, so every block
            if calls["model"] == 1 and f"adaln.{index}" not in recorded:
                recorded[f"adaln.{index}"] = cpu(torch.stack([chunk.float() for chunk in output]), torch.float32)
        block.adaln_proj.register_forward_hook(adaln_hook)
        if index == 0:
            def first_pre(module, call_args):
                if calls["model"] == 1 and "hidden" not in recorded:
                    recorded["hidden"] = cpu(call_args[0][0])      # the list is consumed by the block: copy before
            block.register_forward_pre_hook(first_pre)
        if index in blocks:
            def after(module, call_args, output, index=index):
                if calls["model"] == 1:
                    value = output[0] if isinstance(output, tuple) else output
                    recorded[f"block.{index}"] = cpu(value)
                    note(f"block {index} recorded")
            block.register_forward_hook(after)

    # ---- the VSA policy's own tile selection, per block and head chunk
    policy = transformer.vsa_attention
    original_block_index = policy.block_index
    where = {"layer": -1, "first": 0, "group_start": 0}
    selection: dict = {}

    def block_index(heads, top):
        if calls["model"] == 1 and where["layer"] in selected:
            absolute = where["group_start"] + where["first"]
            selection[f"vsa_top.{where['layer']}.{absolute}"] = cpu(top, torch.int16)
        return original_block_index(heads, top)

    policy.block_index = block_index

    def make_heads(vsa, original_heads):
        def heads(query, key, value, gate, first, local, result):
            where.update(layer=vsa.layer, first=int(first))
            return original_heads(query, key, value, gate, first, local, result)
        return heads

    for block in transformer.blocks:
        block.attn.vsa._heads = make_heads(block.attn.vsa, block.attn.vsa._heads)   # self._heads(...) finds the instance's attribute
    # a call of an instance is looked up on its type: the head group's first head is noted by a wrapper on the class's own __call__
    vsa_class = type(transformer.blocks[0].attn.vsa)
    class_call = vsa_class.__call__

    def routed_call(self, qkv_list, group, gate_list):
        where["group_start"] = int(group.q.start)
        keep = calls["model"] == 1 and self.layer in vsa_io
        stem = f"vsa_io.{self.layer}.{where['group_start']}"
        if keep:   # the call consumes its lists: copy before (q, k, v: [1, S, H', D] bf16 after the norms and the rotation)
            for name, tensor in zip(("q", "k", "v"), qkv_list):
                recorded[f"{stem}.{name}"] = cpu(tensor.squeeze(0))
            recorded[f"{stem}.gate"] = cpu(gate_list[0].squeeze(0))
        result = class_call(self, qkv_list, group, gate_list)
        if keep:
            recorded[f"{stem}.out"] = cpu(result.squeeze(0))
            note(f"block {self.layer}: the whole VSA call recorded (heads {group.q.start}..{group.q.stop - 1})")
        return result

    vsa_class.__call__ = routed_call

    # ---- the anchor's job, as the worker runs it, with Prompt+ off
    prompt = engine_bridge.camera_motion_prompt(args.prompt, None)
    job = {"job_id": "h3-legacy-probe", "model_id": "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot", "prompt": prompt,
           "negative_prompt": "", "steps": args.steps, "resolution": args.resolution, "seed": args.seed, "frames": args.frames}
    stage = {"prompt": prompt, "applied": False, "seconds": 0.0, "notes": []}

    def emit(event):
        if event.get("event") == "step_progress":
            note(f"step_progress {event.get('step')}/{event.get('total_steps')}")

    try:
        engine_bridge.generate(handle, job, None, emit, lambda: (0.0, 0.0), stage=stage)
        note("the job finished without the probe stopping it: nothing to compare")
        return 2
    except ProbeDone:
        note("stopped after the first model call")

    recorded.update(selection)
    notes["recorded"] = sorted(recorded)
    notes["seconds"] = round(time.perf_counter() - started, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(recorded, str(out), metadata={"probe": json.dumps(notes)})
    note(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(recorded)} tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
