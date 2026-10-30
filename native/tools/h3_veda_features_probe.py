#!/usr/bin/env python3
"""The legacy FL2VA job's own pooled Veda features, for DeepSeek's layer golden (Z-148, the stage-C features dump).

native/tools/h3_veda_layer_golden.py --features-from <file> turns a real job's features into the tables the engine's predictor and selection pick
from them; it asks for, per tile shape the job built a layout for, two F32 tensors `<grid>/<shape>/features_q` and `<grid>/<shape>/features_k`,
[56, n_video_tiles, 384]: what `attention.pool_tiles` returns for the layer's query and key in that shape's tile order (the mean, the max and the
min of each tile's real rows, [mean | high | low] over the 128 channels) and what VedaPolicy.forward hands the predictor. This writes them from the
engine's own first model call.

What it does (the product's own functions, nothing re-implemented)
  * loads FL2VA through the worker's PipelineCache.ensure('h3_fl2va') with the Veda wiring (the loader sets offload.shared_state["_attention"] to
    "veda"; this checks it), and runs engine_bridge.generate() on the Z-143 anchor's job (832x480, 22 frames, seed 1234, the frozen prompt, Prompt+
    off), as h3_legacy_probe.py does for FastH3;
  * a forward pre-hook on every block's `attn.veda` (VedaAttention) of the layers asked for runs, on the very query and key tensors the policy is
    about to consume, tiling.gather_tiles + attention.pool_tiles for every shape of the plan (`policy.layouts`) and all 56 heads, in the head
    chunks the engine itself bounds its tiled copies with (64 MiB), and keeps the F32 results;
  * the engine's own decision on those features is recorded beside them, from the same forward: preprocess.indices is wrapped (a pass-through)
    to keep, per head chunk, the predictor's raw tile scores it was handed and the compact `index` / `count` it returned, with the heads of the
    chunk (the shape groups and chunks are the ones VedaAttention.forward walks), as `<grid>/<shape>/engine_heads.<k>`, `engine_scores.<k>`
    (F32 [heads, n_video_tiles, n_video_tiles]), `engine_index.<k>` and `engine_count.<k>` (I32), k counting the chunks of that shape;
  * the first model call is the whole run: the probe raises out of the last layer asked for, so it costs one partial step.

One file per layer, `veda_features_L<layer>.safetensors`, with exactly the tensor names above; the file's metadata (and the sidecar
veda_features_geometry.json) says what the real job's layout was, because it is not the layout h3_veda_layer_golden builds for its stand-in case:
the studio's job has no keyframe, so the target span is the only tiled span (n_ref_tiles 0), and its text and audio rows are the job's own.

It touches no weights and writes only under Temp/. Run it under the GPU lease with the ROCm interpreter:

    native/tools/gateway_session/h3_veda_features.ps1      (acquires the lease, runs this, releases it)

or by hand: <ROCm python> native/tools/h3_veda_features_probe.py --out-dir Temp/golden/veda_features
"""
from __future__ import annotations

import argparse
import importlib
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

FAMILY = "h3_fl2va"
MODEL_ID = "MiniMax-H3-FL2VA_int8_convrot"
PROMPT = ("a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, "
          "warm rim light, fine dust in the air")
HEADS = 56


class ProbeDone(BaseException):
    """Raised out of the first model call once everything asked for is recorded (a BaseException: no `except Exception` of the engine's may
    swallow it)."""


def parse_list(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item.strip() != ""]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(ROOT / "Temp" / "golden" / "veda_features"))
    parser.add_argument("--layers", default="0,12,25,37,49", help="the layers whose features are written (the golden's own default set)")
    parser.add_argument("--frames", type=int, default=22)
    parser.add_argument("--resolution", default="832x480")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    layers = sorted(set(parse_list(args.layers)))

    from app.engine import engine_bridge
    engine_bridge.set_environment_defaults()
    modules = engine_bridge.prepare_environment()
    import torch
    from safetensors.torch import save_file

    started = time.perf_counter()

    def note(message):
        print(f"[veda-features +{time.perf_counter() - started:6.1f}s] {message}", flush=True)

    cache = engine_bridge.PipelineCache()
    handle = cache.ensure(FAMILY, note)
    transformer = handle["pipeline"].transformer
    policy = getattr(transformer, "veda_attention", None)
    if policy is None:
        note("the transformer was loaded without the Veda wiring (the studio's attention setting is not veda for this family): nothing to record")
        return 3
    modules["offload"].shared_state["_attention"] = "veda"
    veda_module = sys.modules[type(policy).__module__]
    tiling = sys.modules[type(policy).__module__.rsplit(".", 1)[0] + ".tiling"]
    note(f"loaded; {len(transformer.blocks)} blocks, policy {type(policy).__name__}, budgets target {policy.generated.describe()}, "
         f"references {policy.reference.describe()}")

    preprocess = importlib.import_module(type(policy).__module__.rsplit(".", 1)[0] + ".preprocess")   # VedaAttention.forward imports it lazily
    state: dict = {"model_calls": 0, "grid": None, "layers": {}, "engine": {}}
    notes: dict = {"family": FAMILY, "frames": args.frames, "resolution": args.resolution, "seed": args.seed, "steps": args.steps,
                   "prompt": args.prompt, "layers": layers}

    # ---- the engine's own decision on those features: what the predictor scored and which tiles the compact index kept, per head chunk
    capture: dict = {"layer": None, "calls": []}
    original_indices = preprocess.indices

    def indices(scores, layout, blocks):
        raw = scores.detach().float().cpu() if capture["layer"] is not None else None   # before the kernel masks it in place
        index, count = original_indices(scores, layout, blocks)
        if raw is not None:
            capture["calls"].append((raw, index.detach().to(torch.int32).cpu(), count.detach().to(torch.int32).cpu(), layout))
        return index, count

    preprocess.indices = indices

    # ---- the model call, and the geometry the policy is told
    def model_pre_hook(module, call_args, call_kwargs):
        state["model_calls"] += 1
        if state["model_calls"] > 1:
            raise ProbeDone

    transformer.register_forward_pre_hook(model_pre_hook, with_kwargs=True)

    original_begin = policy.begin_forward

    def begin_forward(layout, grid, payload, device, dtype):
        result = original_begin(layout, grid, payload, device, dtype)
        if state["model_calls"] == 1 and state["grid"] is None:
            state["grid"] = tuple(int(v) for v in grid)
            facts = {"grid": list(state["grid"]), "enabled": bool(policy.enabled),
                     "sequence_length": int(getattr(layout, "sequence_length", -1)),
                     "num_condition_video_rows": int(getattr(layout, "num_condition_video_rows", -1)),
                     "keyframes": len(payload.get("keyframes") or ()), "refs": len(payload.get("refs") or ())}
            notes["begin_forward"] = facts
            note(f"begin_forward: {facts}")
        return result

    policy.begin_forward = begin_forward

    # ---- the features, on the tensors the policy is about to consume
    def make_pre_hook(layer):
        def pre(module, call_args):
            if state["model_calls"] != 1 or layer in state["layers"]:
                return
            if not policy.enabled:
                raise SystemExit("the Veda policy is not enabled for this forward (offload.shared_state['_attention'] is not 'veda'): nothing to record")
            qkv_list = call_args[0]
            query, key = qkv_list[0].squeeze(0), qkv_list[1].squeeze(0)   # [S, 56, 128] bf16, after the norms and the rotation
            seq_len, heads, dim = query.shape
            if heads != HEADS:
                raise SystemExit(f"layer {layer}: the policy gets {heads} heads in this call, not {HEADS}")
            per_shape = {}
            for shape, layout in policy.layouts.items():
                chunk = max(1, min(policy.head_chunk, policy.chunk_bytes // (layout.num_slots * dim * query.element_size())))
                features_q, features_k = [], []
                for start in range(0, heads, chunk):
                    local = torch.arange(start, min(heads, start + chunk), device=query.device)
                    features_q.append(veda_module.pool_tiles(tiling.gather_tiles(query, layout, local), layout).float().cpu())
                    features_k.append(veda_module.pool_tiles(tiling.gather_tiles(key, layout, local), layout).float().cpu())
                per_shape[str(shape)] = (torch.cat(features_q).contiguous(), torch.cat(features_k).contiguous(), layout)
            state["layers"][layer] = per_shape
            state["device"], state["dim"], state["element_size"] = query.device, dim, query.element_size()
            heads_by_shape = [str(policy.plan.shapes[index]) for index in policy.plan.head_shape[layer]]
            notes.setdefault("head_shapes", {})[str(layer)] = heads_by_shape
            note(f"layer {layer}: features of {len(per_shape)} shapes ({', '.join(sorted(per_shape))}) over {heads} heads, sequence {seq_len}")
            capture["layer"], capture["calls"] = layer, []   # the engine's own selection on them is recorded while this layer's forward runs
        return pre

    def make_post_hook(layer):
        def post(module, call_args, output):
            if capture["layer"] != layer:
                return
            calls, capture["layer"] = capture["calls"], None
            group = call_args[1]
            plan = []   # the order VedaAttention.forward walks: shape groups, then head chunks bounded as the features' were
            for layout, head_ids, _ in policy.groups(layer, group.q, state["device"]):
                chunk = max(1, min(policy.head_chunk, policy.chunk_bytes // (layout.num_slots * state["dim"] * state["element_size"])))
                plan.extend((layout, head_ids[start:start + chunk]) for start in range(0, len(head_ids), chunk))
            if len(plan) != len(calls):
                note(f"layer {layer}: {len(calls)} selection calls for {len(plan)} head chunks: the engine's selection is not recorded")
            else:
                shape_of = {id(layout): str(shape) for shape, layout in policy.layouts.items()}
                ordinal: dict = {}
                recorded = []
                for (layout, ids), (scores, index, count, call_layout) in zip(plan, calls):
                    if call_layout is not layout or scores.shape[0] != len(ids):
                        note(f"layer {layer}: a selection call does not match its head chunk: the engine's selection is not recorded")
                        recorded = []
                        break
                    shape = shape_of[id(layout)]
                    k = ordinal.get(shape, 0)
                    ordinal[shape] = k + 1
                    recorded.append((shape, k, torch.tensor(list(ids), dtype=torch.int32), scores, index, count))
                state["engine"][layer] = recorded
                note(f"layer {layer}: the engine's scores, index and count recorded for {len(recorded)} head chunks")
            if len(state["layers"]) == len(layers):
                raise ProbeDone
        return post

    for index, block in enumerate(transformer.blocks):
        if index in layers:
            veda = getattr(block.attn, "veda", None)
            if veda is None:
                raise SystemExit(f"block {index} has no attn.veda: this transformer was not wired for Veda")
            veda.register_forward_pre_hook(make_pre_hook(veda.layer))
            veda.register_forward_hook(make_post_hook(veda.layer))

    # ---- the anchor's job, as the worker runs it, with Prompt+ off
    prompt = engine_bridge.camera_motion_prompt(args.prompt, None)
    job = {"job_id": "h3-veda-features-probe", "model_id": MODEL_ID, "prompt": prompt, "negative_prompt": "", "steps": args.steps,
           "resolution": args.resolution, "seed": args.seed, "frames": args.frames}
    stage = {"prompt": prompt, "applied": False, "seconds": 0.0, "notes": []}

    def emit(event):
        if event.get("event") == "step_progress":
            note(f"step_progress {event.get('step')}/{event.get('total_steps')}")

    try:
        engine_bridge.generate(handle, job, None, emit, lambda: (0.0, 0.0), stage=stage)
        note("the job finished without the probe stopping it: nothing recorded")
        return 2
    except ProbeDone:
        note("stopped after the layers asked for")

    if state["grid"] is None or len(state["layers"]) != len(layers):
        note(f"recorded {sorted(state['layers'])} of {layers}: the first model call never reached them")
        return 2
    grid_text = "x".join(str(v) for v in state["grid"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    geometry: dict = {"probe": notes, "grid": list(state["grid"]), "shapes": {}}
    first_layer = layers[0]
    for shape, (_, _, layout) in state["layers"][first_layer].items():
        geometry["shapes"][shape] = {"n_tiles": int(layout.n_tiles), "n_video_tiles": int(layout.n_video_tiles), "n_ref_tiles": int(layout.n_ref_tiles),
                                     "n_global_tiles": int(layout.n_global_tiles), "ref_tokens": int(layout.ref_tokens),
                                     "target_tokens": int(layout.target_tokens), "seq_len": int(layout.seq_len),
                                     "valid_count": [int(v) for v in layout.valid_count.cpu().tolist()]}
    for layer, per_shape in sorted(state["layers"].items()):
        tensors = {}
        for shape, (features_q, features_k, _) in per_shape.items():
            tensors[f"{grid_text}/{shape}/features_q"] = features_q
            tensors[f"{grid_text}/{shape}/features_k"] = features_k
        for shape, k, ids, scores, index, count in state["engine"].get(layer, []):
            tensors[f"{grid_text}/{shape}/engine_heads.{k}"] = ids
            tensors[f"{grid_text}/{shape}/engine_scores.{k}"] = scores.contiguous()
            tensors[f"{grid_text}/{shape}/engine_index.{k}"] = index.contiguous()
            tensors[f"{grid_text}/{shape}/engine_count.{k}"] = count.contiguous()
        path = out_dir / f"veda_features_L{layer}.safetensors"
        save_file(tensors, str(path), metadata={"probe": json.dumps({**notes, "layer": layer, "grid": list(state["grid"])}),
                                                "geometry": json.dumps(geometry["shapes"])})
        note(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(tensors)} tensors)")
    sidecar = out_dir / "veda_features_geometry.json"
    sidecar.write_text(json.dumps(geometry, indent=1) + "\n", encoding="utf-8")
    note(f"wrote {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
