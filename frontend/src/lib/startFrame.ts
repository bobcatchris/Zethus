// What an image or video run starts from (Z-169).
//
// Two things can name the picture a run is conditioned on, and only two:
//
//   rack  the conditioning rack's first-frame slot. Deliberate - the user put the picture there.
//   slot  the composer's conditioning slot: where a selected still lands by itself, and where the Stage's
//         Animate action puts the still it was pressed on.
//
// The stage's selected item is NOT a third source. The slot is already primed from it, so reading the item
// here as well only changes one case: after an explicit Clear. There it turns the Clear button into a no-op,
// because the picture the user just removed still travels as image_start. Z-168 added that fallback; Z-169
// drops it, so a cleared slot means a text-only run.

export type StartFrameSource = "rack" | "slot";

export interface StartFrame {
  url: string;
  source: StartFrameSource;
}

/** The picture this run starts from, or null for a text-only run. The rack wins: it is the narrower choice. */
export function startFrameFor(
  rackStart: string | null | undefined,
  slotUrl: string | null | undefined
): StartFrame | null {
  const rack = usable(rackStart);
  if (rack) return { url: rack, source: "rack" };
  const slot = usable(slotUrl);
  return slot ? { url: slot, source: "slot" } : null;
}

/** A blank or whitespace-only address is no address: an empty slot must read as "no picture", not "". */
function usable(url: string | null | undefined): string | null {
  return typeof url === "string" && url.trim().length > 0 ? url : null;
}
