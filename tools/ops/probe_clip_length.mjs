// CPU-only probe for the Composer's Length chip helpers, frontend/src/lib/clipLength.ts.
// It is run by tools/ops/probe_clip_length.py, which hands over the engine's frame grids, the count the engine
// rounds each of 1..400 requested frames to, and the rows the chip should list for each family:
//
//   node tools/ops/probe_clip_length.mjs Temp/clip_length_expected.json
//
// The chip itself (the pill and its list) needs a browser; that is checked in the real UI (see BOARD Z-019).
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const handoff = process.argv[2];
if (!handoff) {
  console.log("FAIL  usage: node tools/ops/probe_clip_length.mjs <expected.json> (run tools/ops/probe_clip_length.py)");
  process.exit(2);
}
const expected = JSON.parse(fs.readFileSync(handoff, "utf8"));

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, "clipLength.bundle.mjs");
await esbuild.build({
  entryPoints: [path.join(root, "frontend", "src", "lib", "clipLength.ts")],
  bundle: true,
  format: "esm",
  outfile: out,
  logLevel: "silent",
});
const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}

// --- the same rounding as the engine -------------------------------------------------------------------------
for (const [family, data] of Object.entries(expected.families)) {
  const wrong = expected.requested.filter((r) => lib.snapFrames(data.clip, r) !== data.snaps[String(r)]);
  check(`${family}: snapFrames equals engine_bridge.snap_frames for 1..${expected.requested.at(-1)} requested frames`,
    wrong.length === 0,
    `first mismatches: ${wrong.slice(0, 5).map((r) => `${r}: ${lib.snapFrames(data.clip, r)} vs ${data.snaps[String(r)]}`).join(", ")}`);
}

// --- the rows the chip lists ---------------------------------------------------------------------------------
for (const [family, data] of Object.entries(expected.families)) {
  // each family lists the durations its own envelope is rated for (Lead directive 19:52), so the rows are
  // those durations turned into counts on this grid
  const presets = data.presets ?? expected.presets;
  const rows = lib.clipOptions(data.clip, family);
  const frames = rows.map((r) => r.frames);
  check(`${family}: the chip lists ${JSON.stringify(data.rows)}`, JSON.stringify(frames) === JSON.stringify(data.rows), JSON.stringify(frames));
  check(`${family}: rows ascending, no duplicates, every one on the grid`,
    frames.every((f, i) => i === 0 || f > frames[i - 1])
      && frames.every((f) => f >= data.clip.min_frames && (f - data.clip.frame_offset) % data.clip.frame_step === 0));
  check(`${family}: a row stores an envelope duration and that duration gives the row's frames back`,
    rows.every((r) => presets.includes(r.preset) && lib.framesForSeconds(data.clip, r.preset) === r.frames),
    JSON.stringify(rows.map((r) => [r.frames, r.preset])));
  check(`${family}: a row keeps the shortest duration that lands on its frames`,
    rows.every((r) => r.preset === Math.min(...presets.filter((p) => lib.framesForSeconds(data.clip, p) === r.frames))),
    JSON.stringify(rows.map((r) => [r.frames, r.preset])));
  check(`${family}: seconds are frames / fps`,
    rows.every((r) => Math.abs(r.seconds - r.frames / data.clip.fps) < 1e-9));
  const start = lib.clipChoice(data.clip, lib.DEFAULT_CLIP_SECONDS, family);
  check(`${family}: the default length (${lib.DEFAULT_CLIP_SECONDS} s) lands on a listed row, so a fresh chip names a length that exists`,
    frames.includes(start.frames), `${start.frames} not in ${JSON.stringify(frames)}`);
  check(`${family}: every row is a count the engine renders as-is`,
    rows.every((r) => lib.snapFrames(data.clip, r.frames) === r.frames));
  check(`${family}: the length a chip names is the length that will run (frames are on the grid and round to themselves)`,
    rows.every((r) => lib.snapFrames(data.clip, r.frames) === r.frames));
}

// --- odd input -----------------------------------------------------------------------------------------------
const wan = expected.families.wan22.clip;
const h3 = expected.families.h3_eros.clip;
const ltx = expected.families.ltx25_distilled.clip;
check("one second is 17 frames on Wan 2.2 and 25 on LTX, so the same choice runs the same time, not the same count",
  lib.clipChoice(wan, 1).frames === 17 && lib.clipChoice(ltx, 1).frames === 25);
check("five seconds is 81 frames on Wan, 121 on LTX and 124 on MiniMax H3 (17k + 5 cannot land on a whole second)",
  lib.clipChoice(wan, 5).frames === 81 && lib.clipChoice(ltx, 5).frames === 121 && lib.clipChoice(h3, 5).frames === 124);
// owner msg-35: a length between the chips is honoured as asked (the Length box), on the family's grid; outside the envelope it
// still lands on the nearest row. (2.4 s used to snap to the 2 s chip; it is now 2.4 s = 37 frames on Wan 2.2.)
check("a stored duration inside the envelope is honoured on the family's grid, not snapped to a chip",
  lib.clipChoice(wan, 2.4).frames === lib.framesForSeconds(wan, 2.4) && lib.clipChoice(wan, 2.4).frames === 37
    && lib.clipChoice(wan, 2.4).preset === 2.4 && lib.clipChoice(wan, 2.6).preset === 2.6);
check("a stored duration outside the envelope lands on the nearest row",
  lib.clipChoice(wan, 99).preset === lib.CLIP_MAX_SECONDS && lib.clipChoice(wan, -4).preset === 1);
// --- the Length box (owner msg-35) -----------------------------------------------------------------------------
{
  const fam = "ltx25_distilled";
  check("the box accepts the family's envelope: LTX 5 to 30 s, FastH3 5 to 10 s, H3 1 to 5 s, the rest 1 to 5 s",
    JSON.stringify(lib.lengthRange(fam)) === '{"min":5,"max":30}'
      && JSON.stringify(lib.lengthRange("h3_fasth3_omni")) === '{"min":5,"max":10}'
      && JSON.stringify(lib.lengthRange("h3_fl2va")) === '{"min":1,"max":5}'
      && JSON.stringify(lib.lengthRange("wan22")) === '{"min":1,"max":5}');
  check("a typed 7 s on LTX runs 169 frames (7.04 s), 7,5 runs 177, 12 s runs 289",
    lib.typedChoice(ltx, "7", fam).frames === 169 && lib.typedChoice(ltx, "7,5", fam).frames === 177
      && lib.typedChoice(ltx, "12 s", fam).frames === 289,
    [lib.typedChoice(ltx, "7", fam).frames, lib.typedChoice(ltx, "7,5", fam).frames, lib.typedChoice(ltx, "12 s", fam).frames].join("/"));
  check("a typed length past the ceiling is the ceiling (40 s on LTX is the 30 s chip's 721 frames), under the floor is the floor (121)",
    lib.typedChoice(ltx, "40", fam).frames === 721 && lib.typedChoice(ltx, "1", fam).frames === 121);
  check("text that is not a number is refused, so the box can put the old value back",
    ["", "abc", "7 seconds x", "-3", "1e3", "5..5"].every((t) => lib.typedChoice(ltx, t, fam) === null));
  const chipFrames = lib.clipOptions(ltx, fam).map((r) => r.frames);
  check("typing a chip's own length gives that chip's count",
    [5, 10, 15, 20, 25, 30].every((sec) => chipFrames.includes(lib.typedChoice(ltx, String(sec), fam).frames)));
  let sweepOk = true;
  let sweepBad = "";
  for (const [family, clip] of [[fam, ltx], ["wan22", wan], ["h3_fl2va", h3], ["h3_fasth3_omni", h3]]) {
    const range = lib.lengthRange(family);
    const floor = lib.framesForSeconds(clip, range.min);
    const ceil = lib.framesForSeconds(clip, range.max);
    for (let t = 0; t <= 99; t += 0.25) {
      const o = lib.typedChoice(clip, String(t), family);
      const onGrid = o !== null && lib.snapFrames(clip, o.frames) === o.frames;
      // the stored duration comes back to the same count through the composer's own resolution
      const back = o !== null && lib.clipChoice(clip, lib.normalizeClipSeconds(o.preset), family).frames === o.frames;
      if (!(onGrid && back && o.frames >= floor && o.frames <= ceil)) {
        sweepOk = false;
        sweepBad = `${family} ${t}: ${JSON.stringify(o)}`;
        break;
      }
    }
  }
  check("every typed length 0 to 99 s on every family lands on the grid, inside the floor and the ceiling, and survives the composer", sweepOk, sweepBad);
}
{
  // the wiring of the box, pinned by source (it needs a browser to click; this holds what the click does)
  const deck = fs.readFileSync(path.join(root, "frontend", "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");
  const box = fs.readFileSync(path.join(root, "frontend", "src", "components", "inspector", "LengthBox.tsx"), "utf8");
  check("the deck shows the Length box beside the chips and a pick sets the composer's seconds and the rack's frames, as a chip does",
    /<LengthBox\s+clip=\{clip\}\s+family=\{family\}\s+frames=\{snappedFrames\}\s+limitSeconds=\{limitSeconds\}\s+onPick=\{\(option\) => \{\s+setClipSeconds\(option\.preset\);[\s\S]*?setRackFrames\(option\.frames\);/.test(deck));
  check("the box commits on Enter and on leaving it, Escape and non-numeric text put the old value back",
    /onBlur=\{commit\}/.test(box) && /event\.key === "Enter"/.test(box) && /event\.key === "Escape"/.test(box)
      && /const option = typedChoice\(clip, typed, family, limitSeconds\);\s+setTyped\(null\);\s+if \(option !== null\) onPick\(option\);/.test(box));
}
check("below the minimum, zero and negative requests give the shortest clip",
  [1, 0, -9].every((r) => lib.snapFrames(wan, r) === wan.min_frames && lib.snapFrames(h3, r) === h3.min_frames));
check("a non-number request (NaN, Infinity) falls back to the default length instead of poisoning the request",
  lib.snapFrames(wan, Number.NaN) === lib.snapFrames(wan, lib.DEFAULT_CLIP_FRAMES)
    && lib.snapFrames(wan, Number.POSITIVE_INFINITY) === lib.snapFrames(wan, lib.DEFAULT_CLIP_FRAMES));
check("a fractional request is rounded before snapping", lib.snapFrames(wan, 32.6) === lib.snapFrames(wan, 33));
check("snapping is idempotent", [5, 17, 22, 33, 39, 65, 73, 97].every((r) => {
  for (const d of Object.values(expected.families)) {
    const once = lib.snapFrames(d.clip, r);
    if (lib.snapFrames(d.clip, once) !== once) return false;
  }
  return true;
}));
check("a clip with no frame rate reads as zero seconds, not a division by zero",
  lib.clipSeconds({ fps: 0, frame_step: 4, frame_offset: 1, min_frames: 5 }, 33) === 0);

// --- wording -------------------------------------------------------------------------------------------------
const wording = [
  ["formatSeconds(5 / 16)", lib.formatSeconds(5 / 16), "0.3 s"],
  ["formatSeconds(33 / 16)", lib.formatSeconds(33 / 16), "2.1 s"],
  ["formatSeconds(65 / 24)", lib.formatSeconds(65 / 24), "2.7 s"],
  ["formatSeconds(12.4)", lib.formatSeconds(12.4), "12 s"],
  ["describeGrid(Wan 2.2)", lib.describeGrid(wan), "4n + 1 frames at 16 fps"],
  ["describeGrid(MiniMax H3)", lib.describeGrid(h3), "17n + 5 frames at 24 fps"],
  ["describeClip(Wan 2.2, 33)", lib.describeClip(wan, 33), "33 frames at 16 fps"],
  ["describeClip(LTX 2.5, 25)", lib.describeClip(ltx, 25), "25 frames at 24 fps"],
];
for (const [label, got, want] of wording) check(`${label} reads "${want}"`, got === want, `"${got}"`);

console.log(failures === 0 ? "node side: all passed" : `node side: ${failures} failed`);
process.exit(failures === 0 ? 0 : 1);
