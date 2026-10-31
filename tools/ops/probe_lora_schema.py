"""Z-173 probe: GenerateRequest.loras validation against the adapter fixture (native/tests/data/lora_fixture.json).

CPU only, no torch, no GPU, no model file. The fixture is the frozen contract (Z-176/Z-179): its ``schema``
block states the descriptor envelope — adapter strength -1..2, rank 1..512, alpha 0..1024, at most 3
stacked — and its ``math`` block carries worked PEFT examples. This probe holds every layer that speaks
those numbers to the same values, and exercises the request schema itself:

  A. the fixture agrees with the code - its strength range / stack depth / rank and alpha limits are the
     ones the gateway (main.LoraRef), the engine (engine_bridge MAX_LORAS, LORA_STRENGTH_RANGE), the Studio
     (lib/lora.ts), the native declarations (models/adapters.hpp, manifests/adapters/*.json) and the IPC
     descriptor (messages.hpp LoraSpec: rank 0 / alpha 0 = not declared) all enforce
  B. the fixture's worked examples obey the PEFT rule they document (factor = alpha/rank * strength, and
     expected = base + factor * B·A), recomputed here in plain Python
  C. the request schema - GenerateRequest.loras accepts the valid shapes (omitted, empty, one, three,
     boundary weights, the default weight) and refuses what the wire refuses (a weight outside -1..2, a
     missing id, a non-list, a non-numeric weight); the stack depth itself is the engine layer's refusal
     (resolve_loras -> the gateway's 422), which this probe pins as the split it is

Run:  python tools/ops/probe_lora_schema.py
Exit: 0 every check passed; 1 a check failed. The receipt goes to outputs/receipts/<stamp>_lora_schema.json.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from pydantic import ValidationError                        # noqa: E402

from app import main as gateway                             # noqa: E402
from app.engine import engine_bridge                        # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

FIXTURE = ROOT / "native" / "tests" / "data" / "lora_fixture.json"
RECEIPTS = ROOT / "outputs" / "receipts"
RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def valid(payload: dict) -> bool:
    try:
        gateway.GenerateRequest(**payload)
        return True
    except ValidationError:
        return False


# ------------------------------------------------------------------------------------------------ A
def section_fixture_agreement(fixture: dict) -> None:
    print("-- A. the fixture agrees with the code")
    schema = fixture.get("schema", {})
    strength_range = schema.get("strength_range")
    max_stack = schema.get("max_stack")
    rank_range = schema.get("rank_range")
    descriptor = schema.get("adapter", {})
    check("the fixture states a strength range, a stack depth and a rank range",
          strength_range is not None and max_stack is not None and rank_range is not None,
          json.dumps(schema)[:200])
    low, high = (float(strength_range[0]), float(strength_range[1])) if strength_range else (None, None)

    check("the fixture's strength range is the engine's LORA_STRENGTH_RANGE",
          (low, high) == tuple(float(v) for v in engine_bridge.LORA_STRENGTH_RANGE),
          f"fixture {strength_range} / engine {engine_bridge.LORA_STRENGTH_RANGE}")
    check("the fixture's stack depth is the engine's MAX_LORAS",
          max_stack == engine_bridge.MAX_LORAS, f"fixture {max_stack} / engine {engine_bridge.MAX_LORAS}")

    lora_ref_fields = gateway.LoraRef.model_fields
    weight_field = lora_ref_fields["weight"]
    bounds = {c: getattr(weight_field, c, None) for c in ("ge", "le")}
    # pydantic v2 keeps the constraints on the field's metadata rather than as plain attributes
    if bounds["ge"] is None:
        for meta in getattr(weight_field, "metadata", []):
            bounds["ge"] = bounds["ge"] if bounds["ge"] is not None else getattr(meta, "ge", None)
            bounds["le"] = bounds["le"] if bounds["le"] is not None else getattr(meta, "le", None)
    check("GenerateRequest's LoraRef weight is bounded by the fixture's range (ge/le)",
          bounds["ge"] == low and bounds["le"] == high, f"LoraRef bounds {bounds} / fixture {strength_range}")
    check("LoraRef carries exactly the Studio's two spellings (id, weight) and defaults the weight to 1.0",
          set(lora_ref_fields) == {"id", "weight"} and weight_field.default == 1.0,
          f"fields {sorted(lora_ref_fields)} default {weight_field.default}")

    lora_ts = read(ROOT / "frontend" / "src" / "lib" / "lora.ts")
    ui = {name: float(value) for name, value in re.findall(r"export const (LORA_WEIGHT_MIN|LORA_WEIGHT_MAX|MAX_LORAS) = (-?[\d.]+);", lora_ts)}
    check("the Studio's slider range and stack depth are the fixture's numbers (no wider control than the wire accepts)",
          ui.get("LORA_WEIGHT_MIN") == low and ui.get("LORA_WEIGHT_MAX") == high and ui.get("MAX_LORAS") == max_stack,
          json.dumps(ui))

    adapters_hpp = read(ROOT / "native" / "models" / "include" / "zethus" / "models" / "adapters.hpp")
    rank_max = re.search(r"kAdapterRankMax\s*=\s*(\d+)", adapters_hpp)
    alpha_max = re.search(r"kAdapterAlphaMax\s*=\s*([\d.]+)", adapters_hpp)
    gw_stack = re.search(r"kGatewayMaxAdapters\s*=\s*(\d+)", adapters_hpp)
    gw_low = re.search(r"kGatewayAdapterStrengthMin\s*=\s*(-?[\d.]+)", adapters_hpp)
    gw_high = re.search(r"kGatewayAdapterStrengthMax\s*=\s*(-?[\d.]+)", adapters_hpp)
    check("the native header states the gateway limits and the descriptor limits (kAdapterRankMax, kAdapterAlphaMax)",
          all((rank_max, alpha_max, gw_stack, gw_low, gw_high)))
    if all((rank_max, alpha_max, gw_stack, gw_low, gw_high)):
        check("the fixture's rank range is the header's descriptor limit, its alpha bound the header's alpha limit",
              rank_range == [1, int(rank_max.group(1))]
              and f"(1..{rank_max.group(1)})" in descriptor.get("rank", "")
              and f"(0..{float(alpha_max.group(1)):g})" in descriptor.get("alpha", ""),
              f"fixture rank {descriptor.get('rank')!r} alpha {descriptor.get('alpha')!r} / header {rank_max.group(1)}, {alpha_max.group(1)}")
        check("the header's gateway constants are the fixture's range and depth",
              int(gw_stack.group(1)) == max_stack and float(gw_low.group(1)) == low and float(gw_high.group(1)) == high,
              f"header {gw_stack.group(1)}, {gw_low.group(1)}..{gw_high.group(1)}")

    for path in sorted((ROOT / "native" / "manifests" / "adapters").glob("*.json")):
        doc = json.loads(read(path))
        check(f"{path.stem}: the family declaration holds the fixture's range and depth",
              doc.get("strength_range") == [low, high] and doc.get("max_stack") == max_stack
              and doc.get("lora_compatible") is True,
              json.dumps({k: doc.get(k) for k in ("strength_range", "max_stack", "lora_compatible")}))

    messages_hpp = read(ROOT / "native" / "core" / "include" / "zethus" / "core" / "ipc" / "messages.hpp")
    check("the IPC descriptor's fallbacks are the fixture's (rank 0 / alpha 0 = not declared, read from the file)",
          "0 = not declared, else 1 to 512" in messages_hpp and "else to 1024" in messages_hpp
          and "0 takes the adapter file's rank" in schema.get("descriptor_fallbacks", {}).get("rank", "")
          and "0 takes the adapter file's alpha" in schema.get("descriptor_fallbacks", {}).get("alpha", ""),
          json.dumps(schema.get("descriptor_fallbacks"))[:160])
    check("the fixture's descriptor fallbacks state the settled alpha default (the file's alpha, else 1.0)",
          "or 1.0 when the file states none" in schema.get("descriptor_fallbacks", {}).get("alpha", ""),
          schema.get("descriptor_fallbacks", {}).get("alpha", ""))


# ------------------------------------------------------------------------------------------------ B
def section_fixture_math(fixture: dict) -> None:
    print("-- B. the fixture's worked examples obey the PEFT rule")
    cases = fixture.get("math", [])
    check("the fixture carries worked examples", len(cases) >= 3, f"{len(cases)} cases")
    for case in cases:
        rows, cols, rank = case["rows"], case["cols"], case["rank"]
        alpha, strength = case["alpha"], case["strength"]
        a, b = case["adapter_a"], case["adapter_b"]          # A is [rank, cols], B is [rows, rank], both flat
        base, expected = case["base_decoded"], case["expected"]
        factor_ok = math.isclose(case["factor"], alpha / rank * strength, rel_tol=0, abs_tol=1e-9)
        dims_ok = (len(a) == rank * cols and len(b) == rows * rank
                   and len(base) == rows * cols and len(expected) == rows * cols)
        # expected[i][j] = base[i][j] + factor * sum_r B[i][r] * A[r][j]
        worst = 0.0
        for i in range(rows):
            for j in range(cols):
                delta = sum(b[i * rank + r] * a[r * cols + j] for r in range(rank))
                worst = max(worst, abs(base[i * cols + j] + case["factor"] * delta - expected[i * cols + j]))
        strength_ok = engine_bridge.LORA_STRENGTH_RANGE[0] <= strength <= engine_bridge.LORA_STRENGTH_RANGE[1]
        check(f"{case['name']}: factor = alpha/rank * strength, dims agree, expected = base + factor * B·A",
              factor_ok and dims_ok and worst < 1e-5 and strength_ok,
              f"factor_ok={factor_ok} dims_ok={dims_ok} worst_err={worst:.2e} strength={strength}")


# ------------------------------------------------------------------------------------------------ C
def section_request_schema() -> None:
    print("-- C. GenerateRequest.loras")
    base = {"model_id": "some-checkpoint"}
    check("a request with no loras field is valid, and reads back as none",
          valid(base) and gateway.GenerateRequest(**base).loras is None)
    check("an explicit null and an empty stack are both valid",
          valid({**base, "loras": None}) and valid({**base, "loras": []}))
    req = gateway.GenerateRequest(**{**base, "loras": [{"id": "style"}]})
    check("one adapter with no weight takes the default weight 1.0",
          req.loras is not None and req.loras[0].weight == 1.0, str(req.loras))
    check("three adapters (the fixture's stack depth) are valid, in order",
          valid({**base, "loras": [{"id": n, "weight": 0.5} for n in ("a", "b", "c")]})
          and [e.id for e in gateway.GenerateRequest(**{**base, "loras": [{"id": n} for n in ("a", "b", "c")]}).loras] == ["a", "b", "c"])
    for strength in (-1.0, -0.5, 0.0, 0.75, 1.0, 2.0):
        check(f"a weight of {strength:g} (inside the fixture's range) is valid",
              valid({**base, "loras": [{"id": "a", "weight": strength}]}))
    for label, loras in (
            ("a weight above 2.0", [{"id": "a", "weight": 2.01}]),
            ("a weight below -1.0", [{"id": "a", "weight": -1.01}]),
            ("a missing id", [{"weight": 0.5}]),
            ("a non-numeric weight", [{"id": "a", "weight": "strong"}]),
            ("loras that is not a list", "style.safetensors"),
            ("a list of non-objects", [3])):
        check(f"{label} is refused by the schema", not valid({**base, "loras": loras}))

    # The depth is NOT the schema's refusal: GenerateRequest carries no max_length, and the gateway refuses a
    # fourth adapter one layer down (generate() -> resolve_loras -> LoraRefused -> 422). Pin the split, so
    # neither layer silently grows a second, different limit.
    four = [{"id": n, "weight": 1.0} for n in ("a", "b", "c", "d")]
    check("the schema itself carries a fourth adapter (the depth limit lives in the engine layer, pinned below)",
          valid({**base, "loras": four}))
    try:
        engine_bridge.resolve_loras([{"id": n, "weight": 1.0} for n in ("a", "b", "c", "d")])
        refused = ""
    except engine_bridge.LoraRefused as exc:
        refused = str(exc)
    check("the engine layer refuses the fourth adapter the schema carried",
          "at most 3" in refused, refused[:90])
    gateway_src = read(ROOT / "backend" / "app" / "main.py")
    check("the gateway maps that refusal to 422 before a job exists (generate -> resolve_loras -> HTTPException)",
          "engine_bridge.resolve_loras([lora.model_dump() for lora in req.loras])" in gateway_src
          and 'raise HTTPException(status_code=422, detail=f"loras: {exc}")' in gateway_src)
    check("what the schema dumps is what the engine layer reads ({id, weight} -> {name, strength})",
          gateway.GenerateRequest(**{**base, "loras": [{"id": "a", "weight": 0.5}]}).loras[0].model_dump()
          == {"id": "a", "weight": 0.5})


def main() -> int:
    started = time.time()
    print("== Z-173 LoRA schema probe ==")
    check("the adapter fixture is on disk", FIXTURE.is_file(), str(FIXTURE.relative_to(ROOT)))
    fixture = json.loads(read(FIXTURE)) if FIXTURE.is_file() else {}
    if fixture:
        section_fixture_agreement(fixture)
        section_fixture_math(fixture)
    section_request_schema()
    failed = [r for r in RESULTS if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_lora_schema.json"
    receipt.write_text(json.dumps({
        "task": "Z-173", "probe": "probe_lora_schema",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(RESULTS), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": RESULTS}, indent=2),
        encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
