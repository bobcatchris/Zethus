"""CPU probe for Z-630: the per-model profile layer (hygiene only; the card receipt is the behaviour proof).

Precedence while the layer is on: user override > model-stated default > per-kind split. One switch,
ZETHUS_PROFILE_MODEL_LAYER (off restores the pre-Z-630 decision exactly).

  A  switch OFF: set_profile_for_kind equals the legacy decision for every family, kind and user value.
     The legacy config is read from git (commit cd493be0, the Z-630 base), never from a copy.
  B  switch ON: the layer that decides is named, and kind-beats-stated, stated-beats-user and the plain
     layers all hold.
  C  the table: one row per FAMILY_SPECS key; each stated row names a file that exists and reads the
     stated value; a bad value, a bool, a missing file or a bad row fails closed to the kind split.
  D  the call sites pass the family; the worker stamps memory_profile_layer on the job result and on
     each event beside memory_profile.
  E  config stays torch-free.
  M  mutants on exec'd copies of config.py, each must go RED by name:
       M1 kind beats stated (the kind split is checked before the model layer)
       M2 stated beats user (the model layer is checked before the user override)

    python tools/ops/probe_profile_layer.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "backend" / "app" / "config.py"
BRIDGE_PATH = ROOT / "backend" / "app" / "engine" / "engine_bridge.py"
WORKER_PATH = ROOT / "backend" / "app" / "engine" / "worker.py"
HYBRID_PATH = ROOT / "backend" / "app" / "engine" / "h3_hybrid.py"
LEGACY_REV = "cd493be0"  # the Z-630 base: the pre-change config.py, read from git

sys.path.insert(0, str(ROOT / "backend"))
from app import config  # noqa: E402

assert "torch" not in sys.modules, "config must stay importable without torch (AGENTS rule 3)"

total = 0
passed = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global total, passed
    total += 1
    passed += 1 if ok else 0
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def load_source(src: str, name: str, env: dict | None = None) -> types.ModuleType:
    """Exec a config.py source into a fresh module, with the given environment overrides (None deletes)."""
    env = env or {}
    saved = {k: os.environ.get(k) for k in env}
    for key, value in env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    try:
        mod = types.ModuleType(name)
        mod.__file__ = str(CONFIG_PATH)
        exec(compile(src, str(CONFIG_PATH), "exec"), mod.__dict__)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return mod


def git_show(rev: str, rel: str) -> str:
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{rel}"], capture_output=True, check=True)
    return out.stdout.decode("utf-8")


def bridge_families() -> list[str]:
    """Every key of the FAMILY_SPECS block in engine_bridge.py (read as text: the bridge imports torch)."""
    src = BRIDGE_PATH.read_text(encoding="utf-8")
    head = re.search(r"^FAMILY_SPECS\b[^\n]*=\s*\{", src, re.M)
    if head is None:
        return []
    end = src.find("\n}\n", head.end())
    block = src[head.end():end]
    return re.findall(r'^    "([a-z0-9_]+)": \{', block, re.M)


def run_cases(mod: types.ModuleType, cases: list) -> list[str]:
    bad = []
    for family, kind, user, want, want_layer in cases:
        mod._USER_MEMORY_PROFILE = user
        got = mod.set_profile_for_kind(kind, family)
        layer = mod.MEMORY_PROFILE_LAYER
        if got != want or layer != want_layer:
            bad.append(f"{family}/{kind}/user={user}: got {got}/{layer} want {want}/{want_layer}")
    return bad


# The stated profile each family's vendored reference defaults give, read through the table (pinned here so a
# change to a vendored file or to the table is a visible diff). None = states no profile.
EXPECT_STATED = {
    "wan22": 4, "h3_eros": 4, "h3_fl2va": None, "h3_fasth3_omni": None,
    "ltx25_uncensored": 4, "ltx23_uncensored": 4, "ltx25_distilled": 4, "ltx23_distilled": None,
    "sulphur": 4, "krea_noct": 4, "krea2_turbo": 4, "krea2_raw": 4,
    "qwen21_noctq": None, "qwen21_turbo": None, "qwen21_base": None,
}

# Cases the layer must decide, with the switch on: (family, kind, user, expected profile, expected layer).
ON_CASES = [
    ("krea2_turbo", "image", None, 4, "model"),       # model beats kind: the Krea reference states 4
    ("krea2_turbo", "image", 2, 2, "user"),           # user beats model
    ("krea_noct", "image", None, 4, "model"),
    ("krea2_raw", "image", 1, 1, "user"),
    ("qwen21_base", "image", None, 1, "kind"),        # states none: kind split
    ("qwen21_noctq", "image", None, 1, "kind"),       # table row None until the loader reads its file
    ("h3_fl2va", "video", None, 4, "kind"),           # states none: kind split (video 4)
    ("ltx25_distilled", "video", None, 4, "model"),   # video, stated 4 equals the kind default
    ("wan22", "video", 1, 1, "user"),
    ("no_such_family", "image", None, 1, "kind"),
    ("no_such_family", "video", None, 4, "kind"),
    (None, "image", None, 1, "kind"),
]

CURRENT_CHAIN = (  # the precedence chain as config.py writes it (the text the mutants replace)
    '    if _USER_MEMORY_PROFILE is not None:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = _USER_MEMORY_PROFILE, "user"\n'
    '    elif stated is not None:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = stated, "model"\n'
    '    elif kind == "image":\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = MEMORY_PROFILE_IMAGE_DEFAULT, "kind"\n'
    '    else:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = MEMORY_PROFILE_VIDEO_DEFAULT, "kind"\n'
)
MUTANT_M1 = (  # kind beats stated
    '    if _USER_MEMORY_PROFILE is not None:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = _USER_MEMORY_PROFILE, "user"\n'
    '    elif kind == "image":\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = MEMORY_PROFILE_IMAGE_DEFAULT, "kind"\n'
    '    elif stated is not None:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = stated, "model"\n'
    '    else:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = MEMORY_PROFILE_VIDEO_DEFAULT, "kind"\n'
)
MUTANT_M2 = (  # stated beats user
    '    if stated is not None:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = stated, "model"\n'
    '    elif _USER_MEMORY_PROFILE is not None:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = _USER_MEMORY_PROFILE, "user"\n'
    '    elif kind == "image":\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = MEMORY_PROFILE_IMAGE_DEFAULT, "kind"\n'
    '    else:\n'
    '        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = MEMORY_PROFILE_VIDEO_DEFAULT, "kind"\n'
)


def top_level_comma(args: str) -> bool:
    depth = 0
    for ch in args:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            return True
    return False


def set_profile_calls(src: str) -> list[str]:
    calls = []
    for m in re.finditer(r"config\.set_profile_for_kind\(", src):
        i, depth, j = m.end(), 1, m.end()
        while depth and j < len(src):
            depth += (src[j] == "(") - (src[j] == ")")
            j += 1
        calls.append(src[i:j - 1])
    return calls


def main() -> int:
    current_src = CONFIG_PATH.read_text(encoding="utf-8")
    families = bridge_families()
    check(len(families) == 15, "the engine's FAMILY_SPECS block lists 15 families (read from engine_bridge.py)",
          f"found {len(families)}")

    # --- A. switch OFF = the legacy decision, every family, kind and user value -------------------------
    legacy = load_source(git_show(LEGACY_REV, "backend/app/config.py"), "legacy_config")
    off = load_source(current_src, "config_off", env={"ZETHUS_PROFILE_MODEL_LAYER": "0"})
    check(off.PROFILE_MODEL_LAYER is False, "ZETHUS_PROFILE_MODEL_LAYER=0 turns the layer off (one switch)")
    mismatch = []
    cases = 0
    for family in families + [None]:
        for kind in ("image", "video"):
            for user in (None, 1, 2, 4):
                legacy._USER_MEMORY_PROFILE = user
                want = legacy.set_profile_for_kind(kind)
                off._USER_MEMORY_PROFILE = user
                got = off.set_profile_for_kind(kind, family)
                cases += 1
                if got != want or off.MEMORY_PROFILE_LAYER != ("user" if user is not None else "kind"):
                    mismatch.append(f"{family}/{kind}/user={user}: off {got}/{off.MEMORY_PROFILE_LAYER} "
                                    f"legacy {want}")
    check(not mismatch, f"switch OFF reproduces the legacy decision on all {cases} cases (regression table)",
          "; ".join(mismatch[:4]))
    check(off.model_stated_profile("krea2_turbo") is None,
          "switch OFF: the stated value is never read (model_stated_profile is None for a row that states 4)")

    # --- B. switch ON: the layer that decides is named ---------------------------------------------------
    on = load_source(current_src, "config_on", env={"ZETHUS_PROFILE_MODEL_LAYER": None})
    check(on.PROFILE_MODEL_LAYER is True, "the switch defaults to on when the variable is unset")
    bad = run_cases(on, ON_CASES)
    check(not bad, f"switch ON: all {len(ON_CASES)} decision cases hold (kind-beats-stated, stated-beats-user, layers named)",
          "; ".join(bad[:4]))

    # --- C. the table -------------------------------------------------------------------------------------
    check(set(on.MODEL_STATED_PROFILE_SOURCES) == set(families),
          "the table has exactly one row per FAMILY_SPECS key",
          f"missing {sorted(set(families) - set(on.MODEL_STATED_PROFILE_SOURCES))}, "
          f"extra {sorted(set(on.MODEL_STATED_PROFILE_SOURCES) - set(families))}")
    drift = []
    for family in families:
        source = on.MODEL_STATED_PROFILE_SOURCES.get(family)
        if source is not None and not (on.REFERENCE_ENGINE_ROOT / "defaults" / f"{source[0]}.json").is_file():
            drift.append(f"{family}: {source[0]}.json missing")
        if on.model_stated_profile(family) != EXPECT_STATED.get(family):
            drift.append(f"{family}: reads {on.model_stated_profile(family)}, pinned {EXPECT_STATED.get(family)}")
    check(not drift, "every stated row reads its vendored file (and every row states what the probe pins)",
          "; ".join(drift[:4]))

    saved_root, saved_table = on.REFERENCE_ENGINE_ROOT, on.MODEL_STATED_PROFILE_SOURCES
    with tempfile.TemporaryDirectory() as tmp:
        defaults = Path(tmp) / "defaults"
        defaults.mkdir()
        (defaults / "bad_value.json").write_text(json.dumps({"override_profile": 3}), encoding="utf-8")
        (defaults / "is_bool.json").write_text(json.dumps({"override_profile": True}), encoding="utf-8")
        (defaults / "good.json").write_text(json.dumps({"override_profile": 2}), encoding="utf-8")
        (defaults / "broken.json").write_text("{not json", encoding="utf-8")
        try:
            on.REFERENCE_ENGINE_ROOT = Path(tmp)
            on.MODEL_STATED_PROFILE_SOURCES = {
                "v_bad": ("bad_value", "override_profile"),
                "v_bool": ("is_bool", "override_profile"),
                "v_missing": ("no_such_file", "override_profile"),
                "v_broken": ("broken", "override_profile"),
                "v_good": ("good", "override_profile"),
                "v_none": None,
            }
            fail_closed = {f: on.model_stated_profile(f) for f in
                           ("v_bad", "v_bool", "v_missing", "v_broken", "v_none", None)}
            check(all(v is None for v in fail_closed.values()),
                  "a value outside (1, 2, 4), a bool, a missing or broken file and a None row all fail closed",
                  str(fail_closed))
            check(on.model_stated_profile("v_good") == 2, "a valid stated value (2) is read from the file")
        finally:
            on.REFERENCE_ENGINE_ROOT, on.MODEL_STATED_PROFILE_SOURCES = saved_root, saved_table

    # --- D. call sites and the receipt stamp --------------------------------------------------------------
    sites = {}
    for path in (WORKER_PATH, BRIDGE_PATH, HYBRID_PATH):
        sites[path.name] = set_profile_calls(path.read_text(encoding="utf-8"))
    all_calls = [c for calls in sites.values() for c in calls]
    check(len(all_calls) == 5, "five set_profile_for_kind call sites (worker 1, engine_bridge 2, h3_hybrid 2)",
          f"found {len(all_calls)} in {{{', '.join(f'{k}: {len(v)}' for k, v in sites.items())}}}")
    no_family = [c for c in all_calls if not top_level_comma(c)]
    check(not no_family, "every set_profile_for_kind call passes the family as its second argument",
          "; ".join(no_family))
    worker_src = WORKER_PATH.read_text(encoding="utf-8")
    check('result["memory_profile_layer"] = config.MEMORY_PROFILE_LAYER' in worker_src,
          "worker stamps memory_profile_layer on the job result beside memory_profile (both routes)")
    check('event.setdefault("memory_profile_layer", config.MEMORY_PROFILE_LAYER)' in worker_src,
          "worker stamps memory_profile_layer on each event beside memory_profile")

    # --- E. torch-free -----------------------------------------------------------------------------------
    check("torch" not in sys.modules, "config and its probes ran without importing torch")

    # --- M. mutants: each must go RED on the ON cases ----------------------------------------------------
    for label, chain in (("M1 kind beats stated", MUTANT_M1), ("M2 stated beats user", MUTANT_M2)):
        if current_src.count(CURRENT_CHAIN) != 1:
            check(False, f"{label}: the chain text is found exactly once in config.py")
            continue
        mutant_src = current_src.replace(CURRENT_CHAIN, chain)
        mutant = load_source(mutant_src, "config_mutant", env={"ZETHUS_PROFILE_MODEL_LAYER": None})
        red = run_cases(mutant, ON_CASES)
        check(bool(red), f"{label} goes RED ({len(red)} of {len(ON_CASES)} ON cases fail)",
              red[0] if red else "no case failed")

    print(f"\n{passed} of {total} pass")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
