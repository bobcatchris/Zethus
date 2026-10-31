"""Z-173 probe: LoRA discovery — recursive scanning, canonical family mapping, and resolve_loras matching.

CPU only, no torch, no GPU, no real checkpoint. Both stores are temporary trees under Temp/ (AGENTS.md
rule 2: nothing on the system drive), and ``config.CKPTS_DIR`` is pointed at them and restored after.

  A. the scan - ``GET /api/v1/models``' source (``main._discover_models``) walks ckpts/ recursively, so an
     adapter three folders deep under ``loras/`` is catalogued beside one at the top; only .safetensors /
     .gguf files are listed, and every file under ``loras/`` carries role ``lora``
  B. the mapping - the catalogue's family for a LoRA is the store's first segment (``loras``) whatever the
     depth, ``describe_model`` answers kind/engine_family/role canonically, and the Studio's folder table
     (``frontend/src/lib/lora.ts`` ``LORA_FOLDERS``) names only families the engine really has, under the
     canonical spelling the native ``canonical_family`` settles on
  C. the resolution - ``engine_bridge.resolve_loras`` matches a request by plain filename and by bare stem,
     at the top of the store and recursively below it (.safetensors and .gguf), prefers the file at the top
     over a nested namesake, and still refuses traversals, subpaths, absolute paths, missing files,
     out-of-range strengths and a fourth adapter

Run:  python tools/ops/probe_lora_discovery.py
Exit: 0 every check passed; 1 a check failed. The receipt goes to outputs/receipts/<stamp>_lora_discovery.json.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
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

from app import config                                      # noqa: E402
from app import main as gateway                             # noqa: E402
from app.engine import engine_bridge                        # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

RECEIPTS = ROOT / "outputs" / "receipts"
RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def stub(root: Path, rel: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"stub")
    return path


def refusal(entries) -> str | None:
    try:
        engine_bridge.resolve_loras(entries)
        return None
    except engine_bridge.LoraRefused as exc:
        return str(exc)


# ------------------------------------------------------------------------------------------------ A + B
def section_discovery(ckpts: Path) -> None:
    print("-- A. recursive scanning of ckpts/loras")
    stub(ckpts, "loras/loose.safetensors")
    stub(ckpts, "loras/krea2/krea_style.safetensors")
    stub(ckpts, "loras/krea2/nested/deep_style.gguf")
    stub(ckpts, "loras/ltx2/ltx_motion.safetensors")
    stub(ckpts, "loras/minimax_h3/h3_detail.safetensors")
    stub(ckpts, "loras/brand_new_folder/mystery.safetensors")
    stub(ckpts, "loras/krea2/readme.txt")                       # not weights: never catalogued
    stub(ckpts, "loras/krea2/notes.json")                       # not weights either
    stub(ckpts, "wan22/wan_checkpoint.safetensors")             # outside loras/: not an adapter row

    saved = config.CKPTS_DIR
    config.CKPTS_DIR = ckpts
    try:
        models = gateway._discover_models()
    finally:
        config.CKPTS_DIR = saved
    by_id = {m["model_id"]: m for m in models}
    loras = {m["model_id"]: m for m in models if m.get("role") == engine_bridge.ROLE_LORA}

    expected = {"loose", "krea_style", "deep_style", "ltx_motion", "h3_detail", "mystery"}
    check("every adapter under loras/ is discovered, at any depth", set(loras) == expected,
          f"found {sorted(loras)}")
    check("the scan is recursive: an adapter three folders deep is catalogued",
          by_id.get("deep_style", {}).get("relative_path") == "loras/krea2/nested/deep_style.gguf",
          json.dumps(by_id.get("deep_style", {}))[:160])
    check("relative paths travel with forward slashes, however deep",
          all("\\" not in m["relative_path"] for m in models),
          "; ".join(m["relative_path"] for m in models if "\\" in m["relative_path"]))
    check("non-weight files under loras/ are not catalogued",
          "readme" not in by_id and "notes" not in by_id, f"ids {sorted(by_id)}")
    check("a file outside loras/ is not given the adapter role",
          by_id.get("wan_checkpoint", {}).get("role") != engine_bridge.ROLE_LORA,
          json.dumps(by_id.get("wan_checkpoint", {}))[:140])
    check("every adapter row names its file and a size",
          all(m["file"] == Path(m["relative_path"]).name and isinstance(m["size_gb"], (int, float)) for m in loras.values()))

    print("-- B. canonical family mapping")
    check("the catalogue family of a nested adapter is the store's first segment, not its subfolder",
          all(m["family"] == "loras" for m in loras.values()),
          "; ".join(f"{m['model_id']}={m['family']}" for m in loras.values()))
    deep = engine_bridge.describe_model("deep_style", "loras")
    check("describe_model answers canonically for anything under loras/ (kind lora, no engine family, runnable)",
          deep == {"kind": "lora", "engine_family": None, "runnable": True, "role": engine_bridge.ROLE_LORA,
                   "features": {"prompt_enhancer": "none", "rgba": "none", "inpaint": "none"},
                   "clip": None, "route": None},
          json.dumps(deep))
    check("the singular spelling (lora/) maps the same way",
          engine_bridge.describe_model("x", "lora")["role"] == engine_bridge.ROLE_LORA)
    check("an unknown folder is raw, never an adapter",
          engine_bridge.describe_model("mystery_file", "somewhere")["role"] == engine_bridge.ROLE_RAW)
    check("an adapter in a folder the Studio has no opinion about is still discovered (unknown stays visible)",
          "mystery" in loras, f"found {sorted(loras)}")

    # The Studio's folder -> families table, read from its own source: every family it names must be one the
    # engine really has, spelled the canonical way (the native alias ltx2_5_distilled -> ltx25_distilled must
    # never leak into the table, or the filter would hide adapters under a spelling no checkpoint carries).
    lora_ts = (ROOT / "frontend" / "src" / "lib" / "lora.ts").read_text(encoding="utf-8")
    block = re.search(r"LORA_FOLDERS[^=]*=\s*\{(.*?)\n\};", lora_ts, re.S)
    check("the Studio's LORA_FOLDERS table was found in frontend/src/lib/lora.ts", block is not None)
    folders: dict[str, list[str]] = {}
    if block:
        for key, values in re.findall(r'(\w+):\s*\[([^\]]*)\]', block.group(1)):
            folders[key] = re.findall(r'"([^"]+)"', values)
    check("the table covers exactly the folders the store layout uses",
          set(folders) == {"krea2", "ltx2", "minimax_h3", "qwen21", "wan", "wan_i2v"},
          f"found {sorted(folders)}")
    named = sorted({family for families in folders.values() for family in families})
    missing = [family for family in named if family not in engine_bridge.FAMILY_SPECS]
    check("every family the table names is a real engine family (FAMILY_SPECS)", not missing,
          f"missing {missing} of {named}")
    manifest_cpp = (ROOT / "native" / "models" / "src" / "manifest.cpp").read_text(encoding="utf-8")
    check("the native canonical alias (ltx2_5_distilled -> ltx25_distilled) is the one the table avoids",
          '{"ltx2_5_distilled", "ltx25_distilled"}' in manifest_cpp
          and "ltx2_5_distilled" not in named and "ltx25_distilled" in named,
          f"named {named}")
    check("the gateway's own alias spellings agree with the native canonical key",
          engine_bridge._ALIAS_SPELLINGS.get("ltx2_5_distilled") == ("ltx25_distilled",),
          json.dumps(engine_bridge._ALIAS_SPELLINGS))


# ------------------------------------------------------------------------------------------------ C
def section_resolution(ckpts: Path) -> None:
    print("-- C. resolve_loras stem/filename matching")
    store = ckpts / "loras"
    stub(ckpts, "loras/loose.safetensors")
    stub(ckpts, "loras/krea2/krea_style.safetensors")
    stub(ckpts, "loras/krea2/nested/deep_style.gguf")
    stub(ckpts, "loras/ltx2/ltx_motion.gguf")
    stub(ckpts, "loras/dup.safetensors")
    stub(ckpts, "loras/krea2/dup.safetensors")                  # nested namesake: the top file must win

    saved = config.CKPTS_DIR
    config.CKPTS_DIR = ckpts
    try:
        def resolved(entries):
            return engine_bridge.resolve_loras(entries)

        def one(name, **kw):
            return resolved([{"name": name, "strength": 0.8, **kw}])[0]

        check("an empty request resolves to no adapters", resolved([]) == [] and resolved(None) == [])
        hit = one("loose.safetensors")
        check("an exact filename at the top of the store resolves there",
              Path(hit["path"]) == store / "loose.safetensors" and hit["name"] == "loose.safetensors",
              json.dumps(hit))
        check("a bare stem at the top resolves by adding .safetensors",
              Path(one("loose")["path"]) == store / "loose.safetensors", one("loose")["path"])
        check("a bare stem resolves by adding .gguf when that is what the store holds",
              Path(one("ltx_motion")["path"]) == store / "ltx2" / "ltx_motion.gguf", one("ltx_motion")["path"])
        check("a filename in a subfolder is found recursively",
              Path(one("krea_style.safetensors")["path"]) == store / "krea2" / "krea_style.safetensors",
              one("krea_style.safetensors")["path"])
        check("a bare stem in a subfolder is found recursively",
              Path(one("krea_style")["path"]) == store / "krea2" / "krea_style.safetensors",
              one("krea_style")["path"])
        check("a .gguf three folders deep is found by stem and by filename",
              Path(one("deep_style")["path"]) == store / "krea2" / "nested" / "deep_style.gguf"
              and Path(one("deep_style.gguf")["path"]) == store / "krea2" / "nested" / "deep_style.gguf",
              one("deep_style")["path"])
        check("the file at the top wins over a nested namesake (direct candidates precede the recursive walk)",
              Path(one("dup")["path"]) == store / "dup.safetensors"
              and Path(one("dup.safetensors")["path"]) == store / "dup.safetensors",
              one("dup")["path"])
        check("every resolved path is a real file inside the store",
              all(Path(e["path"]).is_file() and Path(e["path"]).is_relative_to(store)
                  for e in resolved([{"name": "loose", "strength": 1.0}, {"name": "deep_style", "strength": 1.0}])))
        studio = resolved([{"id": "krea_style", "weight": 0.75}])
        ipc = resolved([{"name": "krea_style", "strength": 0.75}])
        check("the Studio's {id, weight} and the IPC's {name, strength} resolve identically, recursively",
              studio == ipc and Path(studio[0]["path"]).name == "krea_style.safetensors",
              json.dumps(studio)[:140])
        check("the strength bounds themselves resolve (-1 and 2 are inside the range)",
              resolved([{"name": "loose", "strength": -1.0}])[0]["strength"] == -1.0
              and resolved([{"name": "loose", "strength": 2.0}])[0]["strength"] == 2.0)
        for label, entries, needle in (
                ("a traversal", [{"name": "../loose.safetensors", "strength": 0.5}], "plain filename"),
                ("a subpath (resolution is by bare name, never by path)", [{"name": "krea2/krea_style.safetensors", "strength": 0.5}], "plain filename"),
                ("an absolute path", [{"name": "C:/Windows/evil.safetensors", "strength": 0.5}], "plain filename"),
                ("a missing adapter", [{"name": "no_such_adapter", "strength": 0.5}], "no such adapter"),
                ("a strength above the range", [{"name": "loose", "strength": 2.01}], "outside"),
                ("a strength below the range", [{"name": "loose", "strength": -1.01}], "outside"),
                ("a fourth adapter", [{"name": "loose", "strength": 0.0}] * 4, "at most 3")):
            message = refusal(entries)
            check(f"{label} is refused by name", message is not None and needle in message, str(message)[:110])
    finally:
        config.CKPTS_DIR = saved


def main() -> int:
    started = time.time()
    print("== Z-173 LoRA discovery probe ==")
    temp_root = Path(tempfile.mkdtemp(prefix="lora_discovery_", dir=str(ROOT / "Temp")))
    try:
        section_discovery(temp_root / "discovery" / "ckpts")
        section_resolution(temp_root / "resolution" / "ckpts")
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
    failed = [r for r in RESULTS if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_lora_discovery.json"
    receipt.write_text(json.dumps({
        "task": "Z-173", "probe": "probe_lora_discovery",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(RESULTS), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": RESULTS}, indent=2),
        encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
