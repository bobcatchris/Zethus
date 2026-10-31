// What a Studio preset did to a run, as the job itself recorded it (Z-247 / Z-248).
//
// `result.preset` is the gateway's record of the expansion (`engine_bridge.stamp_preset_record` ->
// `studio_presets.expansion_record`): the word the request carried, whether the recipe contributed anything, the
// recipe's step count and guidance where it set one, the adapters it attached in attach order, and the expansion's
// own notes naming any of the request's values that stood. The Mode row has promised since 07c7728 that "the
// receipt names what it applied" - this file is what makes that sentence true inside the app and not only in the
// receipt file on disk.
//
// Two readings are refused on purpose:
//
//   1. `steps: null` does NOT by itself mean "the request's own step count won". A recipe that sets no guidance
//      (`sulphur` and `h3_eros` are `{"steps": 8}` with no cfg key at all) also records null for the field it never
//      set, so the distinction lives only in the expansion's note - "steps 12 kept (request had its own)" - and a
//      "kept" row is drawn only when a note says so. Reading null as "kept" would tell a sulphur user they had
//      chosen the guidance the family's own solver picked.
//   2. `applied: false` is Quality (the family's empty recipe, `expand_preset` returns an empty update) or a word
//      nothing honoured. The panel then says the recipe contributed nothing instead of printing a row of zeros.
//
// No React and no store: `probe_attention_telemetry_ui.mjs` reads these rules against the two Z-247 receipts.

export interface PresetAdapter {
  name: string;
  strength: number;
}

export interface PresetOutcome {
  /** The word the request carried, normalised ("fast" / "quality"). */
  name: string;
  /** Whether the recipe contributed anything at all (Quality is the empty recipe and says false). */
  applied: boolean;
  /** The recipe's step count, where it set one and the request had no opinion of its own. */
  steps: number | null;
  /** The recipe's guidance, under the same rule. */
  cfg: number | null;
  /** The recipe's adapters, in attach order - the `loras_applied` vocabulary. */
  loras: PresetAdapter[];
  /** The expansion's own account, verbatim. */
  notes: string[];
  /** The request's own step count, read back from the expansion's note; null when the recipe simply sets none. */
  keptSteps: number | null;
  /** The request's own guidance, under the same rule. */
  keptCfg: number | null;
}

// `expand_preset` writes these two sentences (studio_presets.py). They are pinned by the probe: if the wording
// moves, the probe goes red rather than the panel silently losing the "kept" row.
const KEPT_STEPS = /steps\s+(\d+)\s+kept\b/i;
const KEPT_CFG = /cfg\s+(-?[0-9.]+)\s+kept\b/i;

function positiveInt(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value > 0 ? value : null;
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/**
 * Guidance the way the engine spells it: one decimal for a whole number ("cfg 1.0", the recipe's own word in
 * `expand_preset`'s note), the value as it stands otherwise ("cfg 3.5").
 */
function formatCfg(value: number): string {
  return Number.isInteger(value) ? value.toFixed(1) : String(value);
}

/**
 * The wire object -> PresetOutcome; null when the job recorded no preset (every run before Z-248, and every run
 * that carried no preset word). A record with no name is not a record: the panel draws nothing rather than an
 * unnamed row.
 */
export function parsePresetOutcome(raw: unknown): PresetOutcome | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const wire = raw as Record<string, unknown>;
  const name = typeof wire.name === "string" ? wire.name.trim().toLowerCase() : "";
  if (name.length === 0) return null;
  const notes = Array.isArray(wire.notes)
    ? wire.notes.filter((n): n is string => typeof n === "string" && n.trim().length > 0)
    : [];
  const loras = Array.isArray(wire.loras)
    ? wire.loras
        .filter((entry): entry is Record<string, unknown> => typeof entry === "object" && entry !== null)
        .map((entry) => ({
          name: typeof entry.name === "string" ? entry.name : "",
          strength: finiteNumber(entry.strength) ?? 1,
        }))
        .filter((entry) => entry.name.length > 0)
    : [];
  const keptSteps = notes.map((n) => KEPT_STEPS.exec(n)).find((m) => m !== null);
  const keptCfg = notes.map((n) => KEPT_CFG.exec(n)).find((m) => m !== null);
  return {
    name,
    applied: wire.applied === true,
    steps: positiveInt(wire.steps),
    cfg: finiteNumber(wire.cfg),
    loras,
    notes,
    keptSteps: keptSteps ? Number(keptSteps[1]) : null,
    keptCfg: keptCfg ? Number(keptCfg[1]) : null,
  };
}

export interface PresetRow {
  key: "steps" | "cfg" | "adapters" | "none";
  text: string;
}

/**
 * The receipt's rows, one per field the record can speak to. A field the recipe never set and no note claims is
 * left out rather than printed as "0" or "auto".
 */
export function presetRows(preset: PresetOutcome): PresetRow[] {
  if (!preset.applied) {
    return [{ key: "none", text: "the recipe contributed nothing to this run" }];
  }
  const rows: PresetRow[] = [];
  if (preset.steps !== null) rows.push({ key: "steps", text: `${preset.steps} steps from the recipe` });
  else if (preset.keptSteps !== null) rows.push({ key: "steps", text: `your ${preset.keptSteps} steps kept` });
  if (preset.cfg !== null) rows.push({ key: "cfg", text: `cfg ${formatCfg(preset.cfg)} from the recipe` });
  else if (preset.keptCfg !== null) rows.push({ key: "cfg", text: `your cfg ${formatCfg(preset.keptCfg)} kept` });
  if (preset.loras.length > 0) {
    rows.push({
      key: "adapters",
      text: `${preset.loras.length} recipe adapter${preset.loras.length === 1 ? "" : "s"} attached`,
    });
  }
  if (rows.length === 0) rows.push({ key: "none", text: "the record names no recipe field" });
  return rows;
}

/** The adapters' names and strengths, for the row's title: a count alone cannot be checked against the drawer. */
export function presetAdapterTitle(preset: PresetOutcome): string {
  return preset.loras.map((l) => `${l.name} @ ${l.strength}`).join("\n");
}

/** "Fast" / "Fast (not applied)": the panel's own word, never "quality" for a run that carried none. */
export function presetLabel(preset: PresetOutcome): string {
  const word = preset.name.charAt(0).toUpperCase() + preset.name.slice(1);
  return preset.applied ? word : `${word} (not applied)`;
}
