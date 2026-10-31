"""Z-187/D4 server-side Fast & Quality preset recipes (Video Optimization Plan v3 §6.3).

A Studio preset choice ("fast" / "quality") is expanded SERVER-SIDE into the concrete
recipe a run applies, before the job is routed: the gateway attaches the recipe's
adapters (Wan 2.2's Lightning 1022 pair), sets the recipe's step count when the
request has no opinion of its own, and leaves everything the user did express
untouched. Quality is always the family's base recipe (no adapters, spec defaults) -
a preset the run cannot honour must never silently change the picture it draws.

The recipes live here and nowhere else: the catalog publishes their names
(``engine_bridge.family_catalog`` -> ``presets``), the dispatch expands them
(``engine_bridge.dispatch_generate`` -> :func:`expand_preset`), and the wan22
branch reads the expanded adapter order for its ``loras_slists`` schedules.

Torch-free: pure data and string/numpy-free resolution logic.
"""
from __future__ import annotations

# Per-family recipes. ``steps``/``cfg`` fill the request ONLY when it has no opinion
# (steps/cfg None or 0); ``loras`` are ckpts/loras-relative paths attached at load time
# in list order - that order is the ``loras_slists`` order the wan22 branch parses.
FAMILY_PRESETS: dict[str, dict[str, dict]] = {
    "wan22": {
        # the lightx2v 4-step Lightning pair for the i2v A14B experts: high-noise LoRA
        # keys land on the high expert, low-noise on the low one (mmgp matches by
        # state-dict keys); 4 steps at guidance 1.0 is the trained recipe
        "fast": {"steps": 4, "cfg": 1.0,
                 "loras": [{"name": "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
                            "strength": 1.0},
                           {"name": "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors",
                            "strength": 1.0}]},
    },
    "sulphur": {
        # the checkpoint is its own 8-step distilled recipe (distilled_8_steps_ancestral
        # is already the family solver); fast pins the step count to the distilled one
        "fast": {"steps": 8},
    },
    "h3_eros": {
        # Fast8: the community 8-step profile of the same Eros checkpoint - 8 Euler steps
        # at the family's shift, no distilled weights and no adapters (plan §6.3 row 3;
        # First Block Cache is a separate mechanism and is NOT switched here)
        "fast": {"steps": 8},
    },
}

PRESET_NAMES = ("fast", "quality")


def presets_for(family: str) -> list[str]:
    """The preset names a family publishes in the catalog: quality always exists
    (it is the base recipe), fast only when a recipe is defined here."""
    return ["fast", "quality"] if family in FAMILY_PRESETS else ["quality"]


def has_preset(family: str, preset) -> bool:
    """Whether the requested preset exists for the family. None/empty means the
    caller expressed no choice, which is always fine (the base recipe runs)."""
    if not preset:
        return True
    return str(preset).strip().lower() in presets_for(family)


def expand_preset(family: str, preset, job: dict) -> dict:
    """Expand one preset choice into the concrete job updates, honouring the
    request's own opinions.

    Returns ``{"loras": [resolved-entry...], "steps": int|None, "cfg": float|None,
    "notes": [str...]}``. The job is NOT mutated here - the dispatch applies the
    updates through its own seams (``set_pending_loras`` for the adapters, the
    job dict for steps/cfg) so the cache key, the receipt and the native
    passthrough all see one recorded expansion:
    - ``loras``: plain store filenames (resolve_loras rglobs the subfolders),
      ready for ``engine_bridge.resolve_loras``; the dispatch merges them ahead
      of the user's own adapters (recipe schedules first in ``loras_slists``
      order) and honours MAX_LORAS over the merged set.
    - ``steps``/``cfg``: the recipe's value ONLY when the request has no opinion
      (None or 0); an expressed value is never overruled.
    ``quality`` (or no choice) expands to an empty update.
    Raises ``ValueError`` for a preset the family does not publish.
    """
    name = (str(preset).strip().lower() if preset else "")
    if name in ("", "quality"):
        return {"loras": [], "steps": None, "cfg": None,
                "notes": []}
    if name != "fast":
        raise ValueError(f"{family}: unknown preset {preset!r} (published: "
                         f"{', '.join(presets_for(family))})")
    recipe = FAMILY_PRESETS.get(family, {}).get("fast")
    if recipe is None:
        raise ValueError(f"{family}: no fast recipe is defined server-side (published: "
                         f"{', '.join(presets_for(family))})")
    no_steps_opinion = job.get("steps") in (None, 0)
    no_cfg_opinion = job.get("cfg") in (None, 0)
    # Z-248: the notes say what the expansion did, field by field, including which of the
    # request's own values stood. The old single line claimed the recipe's step count even
    # when the request's own value ran (the ``or recipe.get("loras")`` branch), which is
    # exactly the never-overrule case a receipt must be able to read back.
    notes = []
    if "steps" in recipe:
        notes.append(f"preset fast: steps {recipe['steps']}" if no_steps_opinion
                     else f"preset fast: steps {job.get('steps')} kept (request had its own)")
    if "cfg" in recipe:
        notes.append(f"preset fast: cfg {recipe['cfg']}" if no_cfg_opinion
                     else f"preset fast: cfg {job.get('cfg')} kept (request had its own)")
    if recipe.get("loras"):
        notes.append(f"preset fast: {len(recipe['loras'])} adapters attached")
    return {"loras": [dict(entry) for entry in recipe.get("loras", [])],
            "steps": int(recipe["steps"]) if no_steps_opinion and "steps" in recipe else None,
            "cfg": float(recipe["cfg"]) if no_cfg_opinion and "cfg" in recipe else None,
            "notes": notes}


def expansion_record(preset, expansion: dict, attached=None) -> dict:
    """Z-248: the receipt record of one preset expansion - what the job did, nothing speculative.

    ``dispatch_generate`` expands the recipe (:func:`expand_preset`), resolves the adapters it
    is about to attach, keeps this on the job (``_preset_record``) and both routes stamp it on
    the result as ``preset``. A receipt is then judged against the recipe without the gateway
    log. The fields:

    - ``name``: the word the request carried, normalised (``fast`` / ``quality``);
    - ``applied``: whether the recipe contributed anything - Quality IS the family's empty
      recipe, so it applies nothing and says so rather than pretending it did;
    - ``notes``: the expansion's own account (``expand_preset``'s notes), including which of
      the request's own values stood;
    - ``loras``: the recipe's adapters in attach order, ``[{name, strength}]`` - the
      ``loras_applied`` vocabulary, and the strengths the profile was handed;
    - ``steps`` / ``cfg``: the recipe's value where it set one, ``None`` where the request's
      own value won (the never-overrule rule, readable on the record).

    ``attached`` is the dispatch's resolved adapter set (``engine_bridge.resolve_loras``);
    without it the recipe's plain entries are named (an expansion-only read, with no store
    to resolve against), so the record never invents an adapter the recipe does not carry.
    """
    entries = expansion.get("loras") if attached is None else attached
    entries = list(entries or [])
    return {"name": (str(preset).strip().lower() if preset else "quality"),
            "applied": bool(expansion.get("steps") is not None
                            or expansion.get("cfg") is not None or entries),
            "notes": list(expansion.get("notes") or []),
            "loras": [{"name": entry["name"], "strength": entry["strength"]} for entry in entries],
            "steps": expansion.get("steps"),
            "cfg": expansion.get("cfg")}


def loras_multipliers_string(resolved_loras) -> str:
    """The multiplier string the wan22 ``loras_slists`` parse consumes, one value per
    attached adapter in attach order (the schedules the engine expands per step).

    This is the Z-187 fix for the wan22 branch: the old call hardcoded
    ``parse_loras_multipliers("", 0, steps, ...)`` - zero adapters parsed, empty
    phase lists - so any attached adapter's schedule was never activated. The
    multipliers are each adapter's validated strength, which is exactly the scale
    the profile attached it with."""
    # one adapter per line: in this grammar a comma is one adapter's sub-value list
    # (per-step multipliers), whitespace is the adapter separator (preparse_loras_multipliers)
    return chr(10).join(f"{float(entry['strength']):g}"
                        for entry in (resolved_loras or []))
