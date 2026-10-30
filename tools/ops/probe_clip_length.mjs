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
check("a stored duration outside the presets lands on the nearest one",
  lib.clipChoice(wan, 2.4).preset === 2 && lib.clipChoice(wan, 2.6).preset === 3
    && lib.clipChoice(wan, 99).preset === lib.CLIP_MAX_SECONDS && lib.clipChoice(wan, -4).preset === 1);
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
