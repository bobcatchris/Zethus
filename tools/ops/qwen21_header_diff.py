"""Z-432: compare two safetensors files by their HEADERS only (tensor names, dtypes, shapes). No weights are read, no torch, no GPU.

Built to put NoctQ_V4_int8_convrot beside qwen_image_21_7B_int8_convrot, so a second defect cannot hide behind the first one:
the first W4 run of qwen21_noctq died on the encoder file before the transformer was ever read.

  python tools/ops/qwen21_header_diff.py                      # NoctQ V4 against the 7B base, both resolved through the checkpoint catalogue
  python tools/ops/qwen21_header_diff.py A.safetensors B.safetensors
  python tools/ops/qwen21_header_diff.py --json out.json      # the full lists as JSON

Exit 0 always for a report; the Z-432 probe (probe_qwen21_encoder.py) holds the pass/fail checks.
"""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_A = "NoctQ_V4_int8_convrot.safetensors"
DEFAULT_B = "qwen_image_21_7B_int8_convrot.safetensors"
MAX_HEADER_BYTES = 256 * 1024 * 1024


def read_header(path: str | Path) -> dict:
    """The safetensors JSON header: ``{tensor: {dtype, shape, data_offsets}, '__metadata__': {...}}``. Eight length bytes and the JSON only."""
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        if n > MAX_HEADER_BYTES:
            raise ValueError(f"{path}: header length {n} is not a safetensors header")
        return json.loads(fh.read(n))


def tensors(header: dict) -> dict:
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items() if k != "__metadata__"}


def resolve(name: str) -> Path:
    p = Path(name)
    if p.is_file():
        return p
    sys.path.insert(0, str(ROOT / "backend"))
    from app import config
    for root in (config.CKPTS_DIR, config.REFERENCE_ENGINE_ROOT / "ckpts"):
        for cand in [root / p.name, *root.glob(f"*/{p.name}"), *root.glob(f"*/*/{p.name}")]:
            if cand.is_file():
                return cand
    raise FileNotFoundError(name)


def _shape_class(key: str) -> str:
    """A key with every layer number replaced by N: the structure of the file, not its depth."""
    return re.sub(r"\.\d+\.", ".N.", key)


def compare(a: dict, b: dict) -> dict:
    ta, tb = tensors(a), tensors(b)
    only_a, only_b = sorted(set(ta) - set(tb)), sorted(set(tb) - set(ta))
    both = sorted(set(ta) & set(tb))
    shape_diff = [(k, ta[k], tb[k]) for k in both if ta[k][1] != tb[k][1]]
    dtype_diff = [(k, ta[k][0], tb[k][0]) for k in both if ta[k][0] != tb[k][0]]
    return {"count_a": len(ta), "count_b": len(tb), "common": len(both), "only_a": only_a, "only_b": only_b,
            "shape_diff": shape_diff, "dtype_diff": dtype_diff,
            "meta_a": a.get("__metadata__") or {}, "meta_b": b.get("__metadata__") or {}}


def classes(keys: list[str]) -> dict:
    out: dict = {}
    for k in keys:
        out.setdefault(_shape_class(k), []).append(k)
    return {c: len(v) for c, v in sorted(out.items())}


def report(label_a: str, label_b: str, diff: dict, limit: int = 12) -> str:
    out = [f"A {label_a}: {diff['count_a']} tensors", f"B {label_b}: {diff['count_b']} tensors", f"in both: {diff['common']}",
           f"only in A: {len(diff['only_a'])}; only in B: {len(diff['only_b'])}; same name, different shape: {len(diff['shape_diff'])}; same name, different dtype: {len(diff['dtype_diff'])}"]
    for title, keys in (("only in A", diff["only_a"]), ("only in B", diff["only_b"])):
        if keys:
            out.append(f"{title}, by key pattern (layer numbers as N):")
            out += [f"  {n:>4} x {c}" for c, n in list(classes(keys).items())[:limit]]
    if diff["shape_diff"]:
        out.append("shape differences (first %d):" % limit)
        out += [f"  {k}: A {sa} B {sb}" for k, sa, sb in diff["shape_diff"][:limit]]
    if diff["dtype_diff"]:
        out.append("dtype differences, by key pattern:")
        out += [f"  {n:>4} x {c}" for c, n in list(classes([k for k, _, _ in diff["dtype_diff"]]).items())[:limit]]
    for tag in ("a", "b"):
        if diff["meta_" + tag]:
            out.append(f"__metadata__ {tag.upper()}: " + json.dumps({k: str(v)[:80] for k, v in diff["meta_" + tag].items()}))
    return "\n".join(out)


TRANSFORMER = ROOT / "backend" / "engine" / "models" / "qwen21" / "transformer.py"


def split_map() -> dict:
    """The transformer class's own ``split_linear_modules_map`` line, read as text (no torch): {"gate_up": {"mapped_modules": (...), "split_sizes": (...)}}."""
    import ast
    m = re.search(r"^    split_linear_modules_map = (\{.*\})\s*$", TRANSFORMER.read_text(encoding="utf-8"), re.M)
    if not m:
        raise ValueError(f"no class-level split_linear_modules_map line in {TRANSFORMER}")
    return ast.literal_eval(m.group(1))


def apply_split(t: dict, smap: dict) -> tuple[dict, list[str]]:
    """What the loader's fused split does to the HEADER of a file: a ``<base><suffix>.weight`` / ``.weight_scale`` of N rows becomes one tensor per mapped
    module with its share of the rows, ``.comfy_quant`` is copied to each. Returns (tensors after the split, problems): a row total that is not the sum of
    the split sizes is a problem, since the real loader would cut the wrong rows."""
    out, problems = {}, []
    for k, (dt, shape) in t.items():
        for suffix, info in smap.items():
            hit = re.match(rf"^(.*\.){re.escape(suffix)}\.(weight|weight_scale|comfy_quant)$", k)
            if hit:
                prefix, field = hit.groups()
                sizes = tuple(info["split_sizes"])
                if field != "comfy_quant" and shape[0] != sum(sizes):
                    problems.append(f"{k}: {shape[0]} rows against split sizes {sizes}")
                for name, n in zip(info["mapped_modules"], sizes):
                    out[f"{prefix}{name}.{field}"] = (dt, shape if field == "comfy_quant" else (n, *shape[1:]))
                break
        else:
            out[k] = (dt, shape)
    return out, problems


def main(argv: list[str]) -> int:
    args = [x for x in argv if not x.startswith("--")]
    js = argv[argv.index("--json") + 1] if "--json" in argv else None
    if js:
        args = [x for x in args if x != js]
    na, nb = (args + [DEFAULT_A, DEFAULT_B])[:2] if len(args) < 2 else args[:2]
    pa, pb = resolve(na), resolve(nb)
    ha, hb = read_header(pa), read_header(pb)
    diff = compare(ha, hb)
    print(report(str(pa), str(pb), diff))
    after, problems = apply_split(tensors(ha), split_map())
    rest = compare({k: {"dtype": d, "shape": list(s)} for k, (d, s) in after.items()}, hb)
    print(f"\nafter the loader's fused split ({json.dumps(split_map())}): A has {len(after)} tensors; only in A: {len(rest['only_a'])}, only in B: {len(rest['only_b'])}, "
          f"shape differences: {len(rest['shape_diff'])}, dtype differences: {len(rest['dtype_diff'])}; split problems: {len(problems)}")
    for line in problems[:5]:
        print("  " + line)
    if js:
        Path(js).write_text(json.dumps(diff, indent=1, default=list), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
