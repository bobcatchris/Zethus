#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""CPU-only golden for the Veda layer's geometry and selection (the part of the native Veda module that must be
bit-exact): the tile plan, the permutation every kernel walks, the TripPool features and the Index/Count/Valid tables.

Why this is separate from h3_veda_golden.py
    h3_veda_golden.py pins the *kernel* (op 18) on tables that are given. This pins what produces those tables:
    `tiling.build_tile_layout` (the permutation, valid counts, tile/token counts), `attention.pool_tiles` (the FP32
    TripPool features) and the Veda selection rules in `selection.py` (the reference/target column split, the forced
    diagonal, the equal-cost ratio budget, the Bresenham spread, empty tiles never selected) turned into the ascending
    per-(head, query tile) lists op 18 takes.

What is recorded, and against what
    * plan choice (`plans.PlanTable.select`) and the per-(layer, head) shapes;
    * one tile layout per shape, exactly as `VedaPolicy.begin_forward` builds it (reference span = one keyframe grid,
      target span = the packed target grid);
    * the pooled features the predictor reads, computed with the engine's rule (`pool_tiles`: mean / max / min over
      the 128 rows of a tile, padding excluded from the extrema, zero for a tile with no real row);
    * the selection tables from a **documented score stand-in** (`scores = pooled_q[:, :128] @ pooled_k[:, :128].T /
      sqrt(128)`, i.e. the residual path with no predictor weights). The predictor's own int8 ConvRot arithmetic is not
      re-derived here: its score golden is captured from the engine's module, and this file records where to plug it in
      (`--scores`).
    * with `--capture` (GPU, lease): the engine's own `preprocess.indices` tables and its `sparse_bf16.attend` output
      for the same layout, scores and stand-in tables, so the Torch selection path this tool uses and the Triton path
      production runs are compared rather than assumed equal.

    No device is visible to the CPU path (CUDA_VISIBLE_DEVICES=""), and the tensors are small enough to review: a
    packed sequence of text | one keyframe grid | audio | the target grid. The default target grid (8, 16, 16) is
    the smallest one that exercises the top-k and the budget spread honestly: 16 reference and 16 target tiles, a
    budget of 1.6 tiles per row, so rows keep one or two tiles depending on the Bresenham step, and the kept set is
    not simply "every tile".

Usage
    python native/tools/h3_veda_layer_golden.py [--layers 0 49] [--grid 2 2 2] [--out-dir ...] [--summary ...]
    python native/tools/h3_veda_layer_golden.py --features-from job.safetensors   # a real job's pooled features
    python native/tools/h3_veda_layer_golden.py --capture          # + the Triton paths, under the lease
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "backend" / "engine"
GOLDEN_DIR = REPO / "Temp" / "golden" / "veda_layer"
SUMMARY_PATH = REPO / "native" / "tests" / "data" / "h3_veda_layer_golden.json"
SCHEMA = "zethus.native.h3_veda_layer_golden/2"
TILE = 128
HEADS = 56
HEAD_DIM = 128
PREDICTOR = REPO / "ckpts" / "minimax_h3" / "minimax_h3_t2va_veda_predictor_int8_convrot.safetensors"


# ------------------------------------------------------------------------------------------------ safetensors
def write_safetensors(path: Path, tensors: list[tuple[str, str, tuple[int, ...], bytes]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header["__metadata__"] = {"format": "pt", "generator": "native/tools/h3_veda_layer_golden.py"}
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * ((8 - (len(text) % 8)) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(text)))
        handle.write(text)
        for _, _, _, data in tensors:
            handle.write(data)


def tensor_record(name: str, dtype: str, shape: tuple[int, ...], data: bytes) -> dict:
    return {"name": name, "dtype": dtype, "shape": list(shape), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------ predictor scores
def read_header(path: Path) -> tuple[dict, int]:
    """The safetensors header of `path`, and the byte offset its tensor data starts at."""
    with open(path, "rb") as handle:
        text_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(text_len))
    return header, 8 + text_len


def read_f32(path: Path, name: str) -> np.ndarray:
    """One float32 tensor out of a safetensors file, by name. A legacy run's features dump is two of these per shape."""
    header, base = read_header(path)
    if name not in header:
        raise SystemExit(f"{path} has no tensor '{name}'")
    spec = header[name]
    with open(path, "rb") as handle:
        handle.seek(base + spec["data_offsets"][0])
        raw = handle.read(spec["data_offsets"][1] - spec["data_offsets"][0])
    return np.frombuffer(raw, dtype=np.float32).reshape(tuple(spec["shape"]))


def predictor_tensors(path: Path, layer: int, heads: int) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """proj_q and proj_k of one layer, straight out of the bundle: INT8 [128, 384] with a FP32 row scale each. Only the
    layer asked for is read; the file holds 50 x 56 x 2 of them."""
    header, base = read_header(path)
    rows: list[list[tuple[np.ndarray, np.ndarray]]] = []
    with open(path, "rb") as handle:
        for head in range(heads):
            pair = []
            for which in ("proj_q", "proj_k"):
                key = f"blocks.{layer}.attn.veda.heads.{head}.{which}.weight"
                w_spec, s_spec = header[key], header[key + "_scale"]
                handle.seek(base + w_spec["data_offsets"][0])
                w = np.frombuffer(handle.read(w_spec["data_offsets"][1] - w_spec["data_offsets"][0]), dtype=np.int8)
                handle.seek(base + s_spec["data_offsets"][0])
                s = np.frombuffer(handle.read(s_spec["data_offsets"][1] - s_spec["data_offsets"][0]), dtype=np.float32)
                pair.append((w.reshape(w_spec["shape"]), s.reshape(s_spec["shape"])))
            rows.append(pair)
    return rows


def make_predictor(torch):
    """The predictor's own scores, by the engine's rule (attention.PredictorHead.forward and the shared ConvRot path):
    rotate the pooled features by the checkpoint's group Hadamard, multiply by the dequantised INT8 weight (INT8 x FP32
    row scale), add the pooled mean back as the residual, and take the scaled dot product in FP32. Same convention
    h3_block_golden.py verified for the whole transformer."""
    try:
        from shared.qtypes import int8_convrot as convrot  # noqa: PLC0415
    except Exception as exc:  # the CPU stubs should let this import; if not, say why instead of guessing the rule
        return None, f"shared.qtypes.int8_convrot could not be imported: {exc}"
    group = convrot.convrot_group_size(3 * HEAD_DIM)
    rotate = convrot._rotate_activation
    cache: dict[int, tuple] = {}

    def weights(layer: int):
        if layer not in cache:
            rows = predictor_tensors(PREDICTOR, layer, HEADS)
            def stacked(index: int) -> "torch.Tensor":
                int8 = torch.tensor(np.stack([row[index][0] for row in rows]), dtype=torch.float32)
                scale = torch.tensor(np.stack([row[index][1] for row in rows]), dtype=torch.float32)
                return (int8 * scale).to(torch.bfloat16)

            cache[layer] = (stacked(0), stacked(1))
        return cache[layer]

    def predict(features_q, features_k, layer: int):
        """(scores, rotated_q, rotated_k, q_hat, k_hat): the intermediates are recorded as well, so a host
        implementation can be held to each step and not only to the final numbers."""
        wq, wk = weights(layer)
        rotated_q = rotate(features_q.to(torch.bfloat16), group)
        rotated_k = rotate(features_k.to(torch.bfloat16), group)
        q_hat = torch.bmm(rotated_q, wq.transpose(1, 2)).float() + features_q[:, :, :HEAD_DIM]
        k_hat = torch.bmm(rotated_k, wk.transpose(1, 2)).float() + features_k[:, :, :HEAD_DIM]
        return (torch.bmm(q_hat, k_hat.transpose(1, 2)) / math.sqrt(HEAD_DIM),
                rotated_q, rotated_k, q_hat, k_hat)

    return predict, f"int8_convrot, group Hadamard {group}, weight dequantised as INT8 x FP32 row scale", group


# ------------------------------------------------------------------------------------------------ the engine's rules
def answer_cuda_probes_for_cpu(torch) -> None:
    """The engine asks the CUDA runtime a few things at import time (compute capability, device properties, free
    memory). With every device hidden those calls raise; answer them as a roomy CPU stand-in, the same way
    native/tools/ltx_block_golden.py does. Capability (0, 0) keeps every GPU kernel ineligible. Under --capture the card
    is there for real, so do not answer for it: the receipt must name the device the Triton paths actually ran on."""
    if torch.cuda.is_available():
        return
    torch.cuda.get_device_capability = lambda *a, **k: (0, 0)
    torch.cuda.get_device_properties = lambda *a, **k: type(
        "CpuStandIn", (), {"name": "cpu", "major": 0, "minor": 0, "total_memory": 1 << 34, "multi_processor_count": 1})()
    torch.cuda.current_device = lambda: 0
    torch.cuda.mem_get_info = lambda *a, **k: (1 << 33, 1 << 34)
    torch.cuda.is_current_stream_capturing = lambda: False


def engine_modules():
    """plans / tiling / selection from the engine, with its import-time CUDA probes answered for a CPU process."""
    import torch  # noqa: PLC0415

    answer_cuda_probes_for_cpu(torch)
    if str(ENGINE) not in sys.path:
        sys.path.insert(0, str(ENGINE))
    from models.minimax_h3.veda import plans, selection, tiling  # noqa: PLC0415

    return plans, tiling, selection


def pool_features(tiling, q_tiles, layout):
    """`attention.pool_tiles`, the engine's own rule: FP32 TripPool over the real rows of every video tile.

    q_tiles is the gathered [n_tiles * 128, H', 128] tensor (tile order, padding zeroed); the result is
    [H', n_video_tiles, 3 * 128]: the mean, the max and the min over each tile's real rows, zero for empty tiles.
    """
    import torch  # noqa: PLC0415

    n_video = layout.n_video_tiles
    tiles = q_tiles[: n_video * TILE].view(n_video, TILE, *q_tiles.shape[1:])
    count = layout.valid_count[:n_video].clamp_min(1).float()
    mean = tiles.sum(1, dtype=torch.float32) / count[:, None, None]
    low, high = torch.aminmax(tiles, dim=1)
    partial = layout.partial_video_tiles
    if partial.numel():
        sub = tiles.index_select(0, partial)
        valid = torch.arange(TILE, device=q_tiles.device)[None, :] < layout.valid_count[partial, None]
        high.index_copy_(0, partial, sub.masked_fill(~valid[:, :, None, None], -torch.inf).amax(1))
        low.index_copy_(0, partial, sub.masked_fill(~valid[:, :, None, None], torch.inf).amin(1))
    with torch.no_grad():
        features = torch.cat((mean, high.float(), low.float()), -1)
        return torch.where(layout.kv_ok[:n_video, None, None], features, 0).permute(1, 0, 2).contiguous()


def stand_in_scores(features_q, features_k):
    """The documented stand-in: the residual path (the pooled first head_dim channels) with no predictor weights.

    The predictor itself is q_hat = proj_q(pooled) + pooled[:128] and scores = q_hat @ k_hat.T / sqrt(128); using
    pooled[:128] for both keeps the *geometry* of the selection exercisable without re-deriving the int8 ConvRot
    arithmetic. `--scores` replaces it with the engine's own scores when they are captured.
    """
    import torch  # noqa: PLC0415

    heads, tiles, _ = features_q.shape
    q = features_q[:, :, :HEAD_DIM]
    k = features_k[:, :, :HEAD_DIM]
    return torch.bmm(q, k.transpose(1, 2)) / math.sqrt(HEAD_DIM)


def read_metadata(path: Path) -> dict:
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    return header.get("__metadata__", {})


def budgets(metadata: dict):
    """`attention._budget`: `<prefix>_budget_kind`/`_value`, defaulting to the bundle's keep_ratio."""
    from models.minimax_h3.veda import selection  # noqa: PLC0415

    def one(prefix: str):
        kind = metadata.get(f"{prefix}_budget_kind", "ratio")
        value = float(metadata.get(f"{prefix}_budget_value", metadata.get("keep_ratio", "0.1")))
        return selection.Budget(**{kind: value})

    return one("target"), one("ref")


# ------------------------------------------------------------------------------------------------ the case
def build_case(plans, tiling, layers: list[int], grid: tuple[int, int, int], text_rows: int, audio_rows: int,
               keyframe: bool = True):
    """The packed sequence of the engine's `packing.build_packed_sequence`, reduced to one of each span kind.

    text | keyframe video | audio | target video. The keyframe is a real tiled span; text and audio are the global
    rows that make rules 1 (global tiles dense in both directions) and 5 (the forced diagonal) observable.

    `keyframe=False` builds the job a studio run actually feeds this layer when it asks for no keyframe and no
    reference: text | audio | target video, one target span, and the global rows in the single global tile the engine
    places after the video tiles (`n_ref_tiles` 0). Its layout is the dump a legacy probe writes, not the synthetic one.
    """
    import torch  # noqa: PLC0415

    metadata = read_metadata(PREDICTOR)
    plan_table = plans.PlanTable([plans.TilePlan.from_json(plan) for plan in json.loads(metadata["plans"]).values()])
    choice = plan_table.select(grid)
    plan = choice.plan
    keyframe_grid = (grid[0], grid[1], grid[2]) if keyframe else (0, 0, 0)
    keyframe_rows = keyframe_grid[0] * keyframe_grid[1] * keyframe_grid[2]
    target_rows = grid[0] * grid[1] * grid[2]
    keyframe_start = text_rows
    target_start = text_rows + keyframe_rows + audio_rows
    seq_len = target_start + target_rows
    generated, reference = budgets(metadata)
    return dict(metadata=metadata, plan=plan, choice=choice, keyframe_grid=keyframe_grid, keyframe_rows=keyframe_rows,
                keyframe_start=keyframe_start, target_start=target_start, seq_len=seq_len, generated=generated,
                reference=reference, layers=layers, grid=grid, text_rows=text_rows, audio_rows=audio_rows)


def case_tensors(tiling, case, shape, predictor=None, layer: int = 0, layers=None, features=None):
    """`features` is either one (features_q, features_k) pair for every layer, or a {layer: pair} mapping: the engine's
    pooled features are per layer, so a probe's dump arrives as one file a layer."""
    """Layout, features and selection of one shape, exactly as `VedaPolicy.begin_forward` + `forward` do them."""
    import torch  # noqa: PLC0415
    from models.minimax_h3.veda import selection  # noqa: PLC0415

    target_span = tiling.TiledSpan(case["target_start"], case["grid"], shape)
    spans = []
    if case["keyframe_rows"] > 0 and not case["reference"].keeps_all:
        spans.append(tiling.TiledSpan(case["keyframe_start"], case["keyframe_grid"],
                                      tiling.least_padding_shape(case["keyframe_grid"])))
    spans.append(target_span)
    layout = tiling.build_tile_layout(spans, case["seq_len"], "cpu")

    if features is None:
        generator = torch.Generator().manual_seed(4242 + shape.t * 100 + shape.h * 10 + shape.w)
        packed = torch.randn(case["seq_len"], HEADS, HEAD_DIM, generator=generator).bfloat16()
        heads = torch.arange(HEADS)
        q_tiles = tiling.gather_tiles(packed, layout, heads)
        k_tiles = tiling.gather_tiles(packed.flip(2).contiguous(), layout, heads)  # a different tensor, same layout
        features_q = pool_features(tiling, q_tiles, layout)
        features_k = pool_features(tiling, k_tiles, layout)
    else:
        # A real job's pooled features, handed over instead of pooled here: the tiles themselves are then not part of
        # this summary (nothing needs them for the predictor's tables), so the two tile tensors are left out.
        features_q, features_k = (features[min(features)] if isinstance(features, dict) else features)
        q_tiles = k_tiles = None
    stand_in = stand_in_scores(features_q, features_k)
    blocks = selection.column_blocks(layout, case["generated"], case["reference"])

    def chosen(layer_scores):
        index, keep = selection.select(layer_scores, layout, blocks)
        mask = selection.block_mask(index, keep, layout)
        table, count = selection.tile_index_list(mask)
        return dict(scores=layer_scores, index=index, keep=keep, mask=mask, table=table, count=count)

    # The layout does not depend on the layer; the scores do, because proj_q / proj_k are per (layer, head). Every
    # layer that shares this head-group shape gets its own tables, so a host implementation is held to more than one.
    by_layer: dict[int, dict] = {}
    for layer_index in ([layer] if layers is None else list(layers)):
        if isinstance(features, dict) and layer_index in features:
            layer_q, layer_k = features[layer_index]
        else:
            layer_q, layer_k = features_q, features_k
        parts = predictor(layer_q, layer_k, layer_index) if predictor is not None else None
        layer_scores = parts[0] if parts is not None else stand_in
        entry = chosen(layer_scores)
        if isinstance(features, dict) and layer_index in features:
            # Every layer of a real job has its own pooled features, so they travel with the layer's tables.
            entry["features_q_np"] = layer_q.numpy().astype(np.float32)
            entry["features_k_np"] = layer_k.numpy().astype(np.float32)
        if parts is not None:
            entry["rotated_q"], entry["rotated_k"], entry["q_hat"], entry["k_hat"] = parts[1], parts[2], parts[3], parts[4]
        by_layer[layer_index] = entry
    primary = by_layer[[layer] if layers is None else list(layers)[0]]
    scores, index, keep, mask, table, count = (primary[k] for k in ("scores", "index", "keep", "mask", "table", "count"))
    q_tiles_bits = None if q_tiles is None else q_tiles.view(torch.int16).numpy().view(np.uint16)
    return dict(layout=layout, q_tiles=q_tiles, q_tiles_bits=q_tiles_bits,
                k_tiles=k_tiles, features_q=features_q, features_k=features_k,
                scores=scores, scores_stand_in=stand_in, blocks=blocks, index=index, keep=keep, mask=mask,
                table=table, count=count, by_layer=by_layer)


# ------------------------------------------------------------------------------------------------ capture (GPU)
def capture(case, per_shape, out_dir: Path) -> dict:
    """The Triton selection tables and the Triton sparse output for the same layout, scores and selection."""
    if os.environ.get("ZETHUS_GPU_LEASE_HELD") != "1":
        raise SystemExit("--capture runs Triton on the GPU; take the lease first (tools/ops/gpu_lease.py acquire)")
    import torch  # noqa: PLC0415
    from models.minimax_h3.veda import preprocess, sparse_bf16  # noqa: PLC0415

    import dataclasses  # noqa: PLC0415

    def on_device(layout, device):
        """The layout with every tensor on `device`: the kernels read it as the engine's policy builds it (on device)."""
        moved = {}
        for field in dataclasses.fields(layout):
            value = getattr(layout, field.name)
            moved[field.name] = value.to(device) if isinstance(value, torch.Tensor) else value
        return dataclasses.replace(layout, **moved)

    records: list[tuple[str, str, tuple[int, ...], bytes]] = []
    compared: dict[str, dict] = {}
    engine = str(Path(os.environ.get("ZETHUS_REFERENCE_ENGINE", r"G:\1ai\Zethus")))
    for shape_key, data in per_shape.items():
        device = torch.device("cuda:0")
        layout = on_device(data["layout"], device)
        scores = data["scores"].to(device)
        index, count = preprocess.indices(scores, layout, data["blocks"])
        torch.cuda.synchronize()
        table_torch = data["table"].to(device)
        count_torch = data["count"].to(device)
        # Only the first count entries of a row are meaningful: the Torch path pads a row with the rest of its
        # argsort, the Triton one writes only the kept entries. Compare the prefixes the kernels actually read.
        entries = torch.arange(index.shape[-1], device=device)[None, None, :]
        prefix = entries < count_torch[..., None]
        equal = (index == table_torch) | ~prefix
        compared[shape_key] = {
            "heads": int(index.shape[0]),
            "tiles": int(index.shape[1]),
            "count_equal": int((count == count_torch).sum()),
            "count_total": int(count.numel()),
            "index_rows_equal": int(equal.all(-1).sum()),
            "index_rows_total": int(index.shape[0] * index.shape[1]),
            "kept_entries_equal": int(((index == table_torch) & prefix).sum()),
            "kept_entries_total": int(prefix.sum()),
        }
        records.append((f"{shape_key}/triton_index", "I32", tuple(index.shape), index.cpu().numpy().tobytes()))
        records.append((f"{shape_key}/triton_count", "I32", tuple(count.shape), count.cpu().numpy().tobytes()))
        # The engine's own attention on the Triton tables (the sparse kernel this repo's op 18 replaces).
        q = data["q_tiles"].to(device)
        k = data["k_tiles"].to(device)
        v = k
        out = sparse_bf16.attend(q, k, v, index, count, layout.valid_count.to(device))
        torch.cuda.synchronize()
        records.append((f"{shape_key}/triton_out", "BF16", tuple(out.shape), out.view(torch.int16).cpu().numpy().view(np.uint16).tobytes()))
        del scores, index, count, q, k, v, out
        torch.cuda.empty_cache()
    path = out_dir / "h3_veda_layer_triton.safetensors"
    write_safetensors(path, records)
    return {"present": True, "file": path.name, "file_sha256": sha256_of(path), "engine": engine,
            "device": torch.cuda.get_device_properties(0).name, "torch": torch.__version__,
            "hip": torch.version.hip or "", "compared_with_the_torch_path": compared,
            "tensors": [tensor_record(n, d, s, b) for n, d, s, b in records]}


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description="The Veda layer's geometry and selection, as bit-exact goldens.")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 49])
    parser.add_argument("--grid", type=int, nargs=3, action="append", default=None,
                        help="a target grid (t h w); repeat it to record several, each keyed by its own grid")
    parser.add_argument("--text-rows", type=int, default=20)
    parser.add_argument("--audio-rows", type=int, default=12)
    parser.add_argument("--no-keyframe", action="store_true",
                        help="the job has no keyframe and no reference: text | audio | target, one target span, the "
                             "global rows in the single global tile the engine places after the video tiles")
    parser.add_argument("--global-rows", type=int, default=114,
                        help="with --no-keyframe, the text + audio rows the job carries (the studio job of the "
                             "7x15x26 grid has 114, which is what makes its sequence 2844)")
    parser.add_argument("--out-dir", default=str(GOLDEN_DIR))
    parser.add_argument("--summary", default=str(SUMMARY_PATH))
    parser.add_argument("--no-predictor", action="store_true", help="use the pooled-mean stand-in instead of the "
                                                                    "predictor's own scores")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--scores", default="", help="a safetensors with <shape>/scores to use instead of the stand-in")
    parser.add_argument("--features-from", action="append", default=[],
                        help="a safetensors with <grid>/<shape>/features_q and .../features_k: the pooled features a real "
                             "job produced, instead of pooling a seeded sequence here (the tables are then the ones the "
                             "job's own features select, which is what a legacy run can be held to)")
    args = parser.parse_args()

    if not args.capture:
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plans, tiling, selection = engine_modules()
    grids = [tuple(int(v) for v in g) for g in (args.grid or [[8, 16, 16]])]
    text_rows, audio_rows = args.text_rows, args.audio_rows
    if args.no_keyframe:
        text_rows = min(args.text_rows, args.global_rows)
        audio_rows = args.global_rows - text_rows
    cases = {grid: build_case(plans, tiling, args.layers, grid, text_rows, audio_rows, keyframe=not args.no_keyframe)
             for grid in grids}
    case = cases[grids[0]]  # the summary's `case` block describes the first grid; every shape carries its own
    if not PREDICTOR.is_file():
        raise SystemExit(f"the Veda predictor bundle is absent: {PREDICTOR}")

    # A tile shape depends on the grid it was cut from, and the same shape recurs across grids (2x8x8 appears in both
    # 8x16x16 and 7x15x26 with different sequence lengths), so a shape is keyed by "<grid>/<shape>".
    shapes: dict[str, object] = {}
    case_of: dict[str, dict] = {}
    layer_of_shape: dict[str, int] = {}
    for grid, one in cases.items():
        prefix = "{}x{}x{}".format(*grid)
        for layer in args.layers:
            for shape in sorted(set(one["plan"].head_shape[layer])):
                key = f"{prefix}/{one['plan'].shapes[shape]}"
                shapes[key] = one["plan"].shapes[shape]
                case_of[key] = one
        for layer in args.layers:
            for shape_index in one["plan"].head_shape[layer]:
                layer_of_shape.setdefault(f"{prefix}/{one['plan'].shapes[shape_index]}", layer)
    import torch  # noqa: PLC0415
    predictor, predictor_rule, predictor_group = (make_predictor(torch) if not args.no_predictor
                                                  else (None, "disabled (--no-predictor)", 0))
    if predictor is None:
        print(f"[predictor] {predictor_rule}; the stand-in scores stand in for the real ones")
    else:
        print(f"[predictor] {PREDICTOR.name}: {predictor_rule}")
    if args.features_from and len(args.features_from) not in (1, len(args.layers)):
        raise SystemExit(f"--features-from was given {len(args.features_from)} times and --layers has {len(args.layers)}: "
                         f"give one file, or one for each layer in that order")
    if args.features_from and args.capture:
        raise SystemExit("--features-from writes the tables of a real job's features; --capture would need the tiles, "
                         "which a run that does not pool them here has none of")
    # One file, or one file per layer: a legacy probe dumps the pooled features of the layer it stopped in.
    file_of_layer = {}
    if len(args.features_from) == 1:
        file_of_layer = {one: Path(args.features_from[0]) for one in args.layers}
    elif args.features_from:
        file_of_layer = {one: Path(path) for one, path in zip(args.layers, args.features_from)}
    external: dict[str, object] = {}
    for key in shapes if file_of_layer else ():  # no --features-from: nothing is external, the shapes pool their own synthetic features
        if len(set(file_of_layer.values())) == 1:
            source = next(iter(file_of_layer.values()))
            external[key] = (torch.from_numpy(read_f32(source, f"{key}/features_q").copy()),
                             torch.from_numpy(read_f32(source, f"{key}/features_k").copy()))
        else:
            external[key] = {}
            for one, source in file_of_layer.items():
                if f"{key}/features_q" not in read_header(source)[0]:
                    continue  # this layer does not use this shape
                external[key][one] = (torch.from_numpy(read_f32(source, f"{key}/features_q").copy()),
                                      torch.from_numpy(read_f32(source, f"{key}/features_k").copy()))
    if external:
        print(f"[features] {len(external)} shapes pooled by a job, not here ({len(set(file_of_layer.values()))} files)")
    per_shape = {key: case_tensors(tiling, case_of[key], shape, predictor, layer_of_shape[key], args.layers,
                                   features=external.get(key))
                 for key, shape in shapes.items()}

    records: list[tuple[str, str, tuple[int, ...], bytes]] = []
    shape_docs: list[dict] = []
    for key, data in per_shape.items():
        case = case_of[key]
        layout = data["layout"]
        features_q = data["features_q"].numpy()
        features_k = data["features_k"].numpy()
        scores = data["scores"].numpy()
        stand_in_np = data["scores_stand_in"].numpy()
        table = data["table"].numpy().astype(np.int32)
        count = data["count"].numpy().astype(np.int32)
        records += [
            (f"{key}/perm", "I64", (layout.perm.numel(),), layout.perm.numpy().astype(np.int64).tobytes()),
            (f"{key}/gather_index", "I64", (layout.gather_index.numel(),), layout.gather_index.numpy().astype(np.int64).tobytes()),
            (f"{key}/scatter_index", "I64", (layout.scatter_index.numel(),), layout.scatter_index.numpy().astype(np.int64).tobytes()),
            (f"{key}/valid_count", "I32", (layout.valid_count.numel(),), layout.valid_count.numpy().astype(np.int32).tobytes()),
        ]
        if data["q_tiles"] is not None:
            records.append(
                (f"{key}/q_tiles", "BF16", (data["q_tiles"].shape[0], data["q_tiles"].shape[1], data["q_tiles"].shape[2]),
                 data["q_tiles_bits"].tobytes()))
        records += [
            (f"{key}/features_q", "F32", features_q.shape, features_q.astype(np.float32).tobytes()),
            (f"{key}/features_k", "F32", features_k.shape, features_k.astype(np.float32).tobytes()),
            (f"{key}/scores", "F32", scores.shape, scores.astype(np.float32).tobytes()),
            (f"{key}/scores_stand_in", "F32", stand_in_np.shape, stand_in_np.astype(np.float32).tobytes()),
            (f"{key}/index", "I32", table.shape, table.tobytes()),
            (f"{key}/count", "I32", count.shape, count.tobytes()),
        ]
        per_layer_tensors: dict[str, dict] = {}
        for where_layer, per in data["by_layer"].items():
            layer_scores = per["scores"].numpy().astype(np.float32)
            layer_table = per["table"].numpy().astype(np.int32)
            layer_count = per["count"].numpy().astype(np.int32)
            if "features_q_np" in per:
                for name in ("features_q", "features_k"):
                    values = per[name + "_np"]
                    records.append((f"{key}/{name}@{where_layer}", "F32", values.shape, values.tobytes()))
            records += [
                (f"{key}/scores@{where_layer}", "F32", layer_scores.shape, layer_scores.tobytes()),
                (f"{key}/index@{where_layer}", "I32", layer_table.shape, layer_table.tobytes()),
                (f"{key}/count@{where_layer}", "I32", layer_count.shape, layer_count.tobytes()),
            ]
            if per.get("rotated_q") is not None:
                rows = predictor_tensors(PREDICTOR, where_layer, HEADS)
                parts = {"wq_int8": np.stack([rows[h][0][0] for h in range(HEADS)]).astype(np.int8),
                         "wq_scale": np.stack([rows[h][0][1] for h in range(HEADS)]).reshape(HEADS, HEAD_DIM).astype(np.float32),
                         "wk_int8": np.stack([rows[h][1][0] for h in range(HEADS)]).astype(np.int8),
                         "wk_scale": np.stack([rows[h][1][1] for h in range(HEADS)]).reshape(HEADS, HEAD_DIM).astype(np.float32)}
                for name, source in (("rotated_q", per["rotated_q"]), ("rotated_k", per["rotated_k"])):
                    parts[name] = source.view(torch.int16).numpy().view(np.uint16)
                parts["q_hat"] = per["q_hat"].numpy().astype(np.float32)
                parts["k_hat"] = per["k_hat"].numpy().astype(np.float32)
                layer_tensors = {}
                for name, values in parts.items():
                    tag = f"{key}/{name}@{where_layer}"
                    kind = "BF16" if name.startswith("rotated") else ("I8" if name.endswith("int8") else "F32")
                    flat = np.ascontiguousarray(values).reshape(-1)
                    records.append((tag, kind, values.shape, flat.tobytes()))
                    layer_tensors[name] = tensor_record(tag, kind, tuple(values.shape), flat.tobytes())
                per_layer_tensors[str(where_layer)] = layer_tensors
        ref_shape = tiling.least_padding_shape(case["keyframe_grid"])
        shape_docs.append({
            "shape": key,
            "n_tiles": int(layout.n_tiles),
            "n_video_tiles": int(layout.n_video_tiles),
            "n_ref_tiles": int(layout.n_ref_tiles),
            "n_global_tiles": int(layout.n_global_tiles),
            "ref_tokens": int(layout.ref_tokens),
            "target_tokens": int(layout.target_tokens),
            "seq_len": int(layout.seq_len),
            "valid_count": [int(v) for v in layout.valid_count.tolist()],
            "partial_tiles": [int(v) for v in layout.partial_tiles.tolist()],
            "heads_sharing_it": [layer for layer in args.layers
                                 if key in {str(case["plan"].shapes[s]) for s in case["plan"].head_shape[layer]}],
            "budgets": {"generated": case["generated"].describe(), "reference": case["reference"].describe(),
                        "generated_ratio": case["generated"].ratio, "reference_ratio": case["reference"].ratio},
            "spans": {
                "reference": {"start": int(case["keyframe_start"]), "grid": [int(v) for v in case["keyframe_grid"]],
                              "shape": [int(v) for v in str(ref_shape).split("x")]},
                "target": {"start": int(case["target_start"]), "grid": [int(v) for v in case["grid"]],
                           "shape": [int(v) for v in str(key).split("/")[-1].split("x")]},
            },
            "features_source": "external" if data["q_tiles"] is None else "pooled here",
            "features": tensor_record(f"{key}/features_q", "F32", features_q.shape, features_q.astype(np.float32).tobytes()),
            "features_k": tensor_record(f"{key}/features_k", "F32", features_k.shape, features_k.astype(np.float32).tobytes()),
            "perm": tensor_record(f"{key}/perm", "I64", (layout.perm.numel(),), layout.perm.numpy().astype(np.int64).tobytes()),
            "gather_index": tensor_record(f"{key}/gather_index", "I64", (layout.gather_index.numel(),),
                                          layout.gather_index.numpy().astype(np.int64).tobytes()),
            "scatter_index": tensor_record(f"{key}/scatter_index", "I64", (layout.scatter_index.numel(),),
                                           layout.scatter_index.numpy().astype(np.int64).tobytes()),
            "valid_count": tensor_record(f"{key}/valid_count", "I32", (layout.valid_count.numel(),),
                                         layout.valid_count.numpy().astype(np.int32).tobytes()),
            "scores": tensor_record(f"{key}/scores", "F32", scores.shape, scores.astype(np.float32).tobytes()),
            "index": tensor_record(f"{key}/index", "I32", table.shape, table.tobytes()),
            "scores_stand_in": tensor_record(f"{key}/scores_stand_in", "F32", stand_in_np.shape,
                                            stand_in_np.astype(np.float32).tobytes()),
            "predictor_layer": layer_of_shape[key],
            "predictor_tensors": per_layer_tensors,
            "by_layer": [{"layer": l,
                          "scores": tensor_record(f"{key}/scores@{l}", "F32", per["scores"].shape,
                                                  per["scores"].numpy().astype(np.float32).tobytes()),
                          "index": tensor_record(f"{key}/index@{l}", "I32", per["table"].shape,
                                                 per["table"].numpy().astype(np.int32).tobytes()),
                          "count": tensor_record(f"{key}/count@{l}", "I32", per["count"].shape,
                                                 per["count"].numpy().astype(np.int32).tobytes()),
                          **({"features": tensor_record(f"{key}/features_q@{l}", "F32", per["features_q_np"].shape,
                                                        per["features_q_np"].tobytes()),
                              "features_k": tensor_record(f"{key}/features_k@{l}", "F32", per["features_k_np"].shape,
                                                          per["features_k_np"].tobytes())}
                             if "features_q_np" in per else {})}
                         for l, per in data["by_layer"].items()],
            "count": tensor_record(f"{key}/count", "I32", count.shape, count.tobytes()),
        })
    # The tile shapes belong to the plan, not to the layout.
    for doc in shape_docs:
        doc["tile_shape"] = [int(v) for v in str(doc["shape"]).split("/")[-1].split("x")]

    cases_path = out_dir / "h3_veda_layer_cases.safetensors"
    write_safetensors(cases_path, records)
    capture_doc: dict = {"present": False}
    if args.capture:
        capture_doc = capture(case, per_shape, out_dir)

    summary = {
        "schema": SCHEMA,
        "generator": "native/tools/h3_veda_layer_golden.py",
        "engine": "backend/engine/models/minimax_h3/veda",
        "rules": {
            "layout": "tiling.build_tile_layout, read through backend/engine/models/minimax_h3/veda/tiling.py",
            "pool": ("attention.pool_tiles: FP32 mean / max / min over a tile's real rows, padding excluded from the "
                     "extrema; the q side rides under /features and the k side the predictor reads under /features_k"),
            "selection": "selection.column_blocks + select + block_mask + tile_index_list (the Torch path; --capture "
                         "compares it with the Triton preprocess.indices production actually runs)",
            "scores": "the predictor's own scores: rotate the pooled features by the checkpoint's group Hadamard, "
                      "multiply by the dequantised INT8 weight, add the pooled mean back, dot in FP32 over sqrt(128) "
                      "(attention.PredictorHead.forward). /scores_stand_in holds the old pooled-mean stand-in, which "
                      "is recorded only to show the two paths differ and is not what the selection tables come from. "
                      "Every layer asked for gets its own /scores@<layer>, /index@<layer> and /count@<layer>, listed "
                      "under by_layer; the plain /scores, /index and /count are the first of them. Each layer also "
                      "carries what the predictor multiplied, under predictor_tensors keyed by layer: /wq_int8 and "
                      "/wk_int8 (I8, [heads, 128, 384]) with their /wq_scale and /wk_scale (F32, [heads, 128]), "
                      "/rotated_q and /rotated_k (BF16, the group Hadamard of the pooled features) and /q_hat and "
                      "/k_hat (F32, after the linear and the residual).",
        },
        "predictor": {"path": str(PREDICTOR.relative_to(REPO)), "sha256": sha256_of(PREDICTOR),
                      "format": case["metadata"].get("format"), "keep_ratio": case["metadata"].get("keep_ratio"),
                      "used": predictor is not None, "rule": predictor_rule,
                      "group_hadamard": predictor_group, "tensors_per_layer": HEADS * 2, "weight_shape": [HEAD_DIM, 3 * HEAD_DIM],
                      "num_layers": int(case["metadata"].get("num_layers") or 0),
                      "head_dim": int(case["metadata"].get("head_dim") or 0)},
        "case": {
            "packed_order": "text | keyframe video | audio | target video",
            "grid": list(case["grid"]), "keyframe_grid": list(case["keyframe_grid"]),
            "grids": [list(g) for g in grids],
            "text_rows": case["text_rows"], "audio_rows": case["audio_rows"],
            "keyframe_start": case["keyframe_start"], "target_start": case["target_start"], "seq_len": case["seq_len"],
            "layers": args.layers, "plan": case["plan"].name, "plan_grid": list(case["plan"].grid),
            "plan_exact": case["choice"].exact, "plan_how": case["choice"].how,
        },
        "shapes": shape_docs,
        "cases_file": cases_path.name,
        "cases_sha256": sha256_of(cases_path),
        "capture": capture_doc,
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[golden] {cases_path} ({cases_path.stat().st_size / 1e3:.1f} KB)")
    for doc in shape_docs:
        print(f"[shape] {doc['shape']:9s} tiles {doc['n_tiles']:3d} video {doc['n_video_tiles']:3d} "
              f"ref {doc['n_ref_tiles']:3d} global {doc['n_global_tiles']:3d} "
              f"valid {doc['valid_count']['shape'][0]} tiles ({doc['partial_tiles']})")
    print(f"[summary] {summary_path} ({summary_path.stat().st_size / 1e3:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
