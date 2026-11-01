// What a core-served job's geometry rule did to the size the Studio asked for (Z-272).
//
// `result.geometry` is the gateway's own record of the snap (`engine_bridge.core_geometry` ->
// `stamp_geometry_record`): { requested, served, multiple, snapped }. On a native or hybrid route the core requires
// each side on a multiple of the family's grid - 64 for the two LTX families (`ipc_engine.cpp:451-452`) and 32 for
// H3 (`:542-549`) - and the gateway rounds UP before the pre-stage runs, so the size served is not always the size
// chosen.
//
// The Studio's size table (`types/canvas.ts`) sits on the 32 grid: 16:9 is 832x480, 9:16 is 480x832, 2.39:1 is
// 832x352. Those are exactly on H3's grid and off LTX's, so three of the five presets render at a size the panel
// never names. Nothing in the app read this field before this file: the shot kept the requested size, the stage
// box was built from it, and `object-fit: contain` absorbed the difference without a word. The receipt is the
// surface that says what actually happened (route, attention, preset, phases), so it says this too.
//
// Two readings are refused on purpose:
//
//   1. `snapped` is a snap only when the two sizes actually differ. `core_geometry` sets the flag exactly on a
//      difference, so a record claiming one while naming the same size twice is a record to show nothing for
//      rather than a sentence to print.
//   2. No record is not "unchanged". A worker-route job carries `geometry: null` on purpose (the legacy engine
//      applies its own per-family `size_snap`) and a job that predates Z-272 carries nothing at all; neither
//      measured a served size, so the receipt stays silent instead of echoing the request back as a measurement.
//
// No React and no store: `probe_attention_telemetry_ui.mjs` reads these rules against `engine_bridge.py`'s own
// `core_geometry` and the Studio's size table.

export interface CoreGeometry {
  /** The size the request carried, as the gateway recorded it ("832x480"). */
  requested: string;
  /** The size the core was actually served ("832x512"). */
  served: string;
  /** The family's core grid in pixels (64 for LTX, 32 for H3); null when the record did not name one. */
  multiple: number | null;
  /** Whether the served size differs from the requested one. */
  snapped: boolean;
}

/** The wire object -> CoreGeometry; null when the job recorded none, or recorded one with no served size. */
export function parseCoreGeometry(raw: unknown): CoreGeometry | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const wire = raw as Record<string, unknown>;
  const served = typeof wire.served === "string" ? wire.served.trim() : "";
  if (served.length === 0) return null;
  const requested = typeof wire.requested === "string" ? wire.requested.trim() : "";
  const multiple =
    typeof wire.multiple === "number" && Number.isInteger(wire.multiple) && wire.multiple > 0
      ? wire.multiple
      : null;
  // A flag without a difference is not a snap (see the header).
  const snapped = wire.snapped === true && requested.length > 0 && requested !== served;
  return { requested, served, multiple, snapped };
}

/** "832x512" -> "832 × 512": the receipt's own spacing, matching the deck's size readout. */
export function formatSize(size: string): string {
  const [width, height, ...rest] = size.split("x");
  if (rest.length > 0 || !width || !height) return size;
  return `${width.trim()} × ${height.trim()}`;
}

/**
 * The receipt's one line, or null when there is nothing to report. It names both sizes and the rule that moved
 * them, because "832 × 512 served" alone leaves the reader wondering what they asked for.
 */
export function geometryNote(geometry: CoreGeometry): string | null {
  if (!geometry.snapped) return null;
  const grid =
    geometry.multiple !== null ? `the ${geometry.multiple} px core grid` : "the family's core grid";
  const asked = geometry.requested.length > 0 ? `Asked for ${formatSize(geometry.requested)}, ` : "";
  return `${asked}served ${formatSize(geometry.served)}: ${grid} rounds each side up.`;
}
