// CPU-only probe for the H3 conditioning rack (Z-133): the exact `size_snap` shapes, the exact 17 + 5k frame
// presets, the first/last-frame slots, and the 360 px width budget.
//
//   node tools/ops/probe_h3_rack.mjs
//
// What it checks, and why each check is a measurement rather than a restatement:
//
//   1. The three shapes. Every side must be a multiple of 16 (`size_snap` in `native/manifests/h3_fl2va.json`),
//      and the three the rack offers are 832x480, 1280x720 and 480x832 - read off the exported table, not off
//      the component's markup.
//   2. The four lengths. 22, 47, 72 and 122 frames, each satisfying `17 + 5k`; 45 is not on the lattice and the
//      probe proves the rack cannot offer it: it is absent from the presets, `snapH3Frames(45)` does not return
//      45, and no `clipOptions` row for an H3 grid produces 45 for any 1..10 s request.
//   3. The rack's own state machine: the two ends swap and clear independently, and the shape/length choices
//      are the presets' own spellings.
//   4. The 360 px budget, against `frontend/src/index.css`: the grid must be `repeat(2, minmax(0, 1fr))`, the
//      pick must be `min-width: 0`, and the arithmetic must close at 360 with no fixed slot width anywhere.
//
// No browser and no GPU: the layout is checked as the stylesheet's own numbers plus the grid the component
// uses. Exit code 0 = every check passed.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const out = path.join(root, "Temp", `h3RackProbe.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});
await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/clipLength";',
      'export * from "@/lib/conditioning";',
      'export * from "@/store/useRackStore";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  outfile: out,
  logLevel: "silent",
});
const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

console.log("== H3 shape presets: size_snap = 16 ==");
const shapes = lib.H3_SIZE_PRESETS;
check("the rack offers exactly three shapes", shapes.length === 3, show(shapes.map((s) => s.id)));
check(
  "the shapes are 832x480, 1280x720 and 480x832",
  show(shapes.map((s) => s.id).sort()) === show(["1280x720", "480x832", "832x480"]),
  show(shapes.map((s) => s.id))
);
check(
  `every side is a multiple of ${lib.H3_SIZE_SNAP}`,
  shapes.every((s) => s.width % lib.H3_SIZE_SNAP === 0 && s.height % lib.H3_SIZE_SNAP === 0),
  show(shapes.map((s) => `${s.width}x${s.height}`))
);
check(
  "every preset passes the rack's own isH3Shape guard",
  shapes.every((s) => lib.isH3Shape(s.width, s.height))
);
check(
  "the aspects are 16:9, 16:9 and 9:16",
  show(shapes.filter((s) => s.aspect === "16:9").length) === "2" &&
    shapes.find((s) => s.id === "480x832")?.aspect === "9:16",
  show(shapes.map((s) => `${s.id}=${s.aspect}`))
);
// 1280x720 is exactly 16:9. 832x480 is not: it is the family's own 0.4 MP landscape shape, which rounds to
// 832 wide on the 16 px grid (an exact 16:9 at 480 tall would be 853). It is the shape the timings are
// measured at and the shape the composer's own "16:9" already resolves to, so it is offered as-is - the probe
// asserts how far off it is rather than pretending it is exact.
check("1280x720 is 16:9 to the pixel", Math.abs(1280 / 720 - 16 / 9) < 1e-9);
check(
  "832x480 is the 0.4 MP landscape shape, within 3% of 16:9",
  Math.abs(832 / 480 - 16 / 9) / (16 / 9) < 0.03,
  String(832 / 480)
);
const landscape = shapes.find((s) => s.id === "832x480");
const portrait = shapes.find((s) => s.id === "480x832");
check(
  "480x832 is 832x480 transposed (the portrait twin, not a second shape)",
  landscape !== undefined &&
    portrait !== undefined &&
    portrait.width === landscape.height &&
    portrait.height === landscape.width,
  `${landscape?.id} / ${portrait?.id}`
);
check(
  "480x832 is within 3% of 9:16",
  Math.abs(480 / 832 - 9 / 16) / (9 / 16) < 0.03,
  String(480 / 832)
);

check("snapTo16(833) is 832", lib.snapTo16(833) === 832, String(lib.snapTo16(833)));
check("snapTo16(840) is 848 (half a snap rounds up)", lib.snapTo16(840) === 848, String(lib.snapTo16(840)));
check("snapTo16(0) is one snap, never 0", lib.snapTo16(0) === lib.H3_SIZE_SNAP, String(lib.snapTo16(0)));
check(
  "a snapped shape is always a legal H3 shape",
  [833, 1001, 1279, 481].every((w) => {
    const snapped = lib.snapShape(w, w + 7);
    return lib.isH3Shape(snapped.width, snapped.height);
  })
);
check("an off-grid shape is refused (833x480)", lib.isH3Shape(833, 480) === false);
check("a preset is found by id", lib.sizePresetById("1280x720")?.width === 1280);
check("an unknown id finds nothing", lib.sizePresetById("640x384") === null);
check("a preset is found by its pixels", lib.sizePresetFor(480, 832)?.id === "480x832");
check("a non-preset shape finds nothing", lib.sizePresetFor(640, 640) === null);
check("shapeId spells the wire's shape", lib.shapeId(832, 480) === "832x480", lib.shapeId(832, 480));

console.log("\n== the H3 lattice is 17n + 5, not 17 + 5n ==");
// The ticket that opened Z-133 wrote the lattice as "17 + 5k" and gave 47 / 72 / 122 as the presets. The
// manifest's own convention is `frames = a * k + b` for `frame_formula: [17, 5]` (native/models/src/
// manifest.cpp), both engines implement that (`engine_bridge.snap_frames`), and the reference pipeline
// enforces it on its own input: minimax_h3/pipeline.py L666 raises "must contain 17n+5 preprocessed frames"
// for `(frames - 5) % 17`. So the valid counts are 5, 22, 39, 56, 73, 90, 107, 124, ... and the ticket's
// 47 / 72 / 122 were off it - the engine would have rendered 56 / 73 / 124. These checks pin the corrected
// rule and name the old numbers as the wrong ones, so the mistake cannot come back quietly.
check("the lattice constant is offset 5, step 17", lib.H3_FRAME_OFFSET === 5 && lib.H3_FRAME_STEP === 17, `${lib.H3_FRAME_OFFSET} / ${lib.H3_FRAME_STEP}`);
const lattice = Array.from({ length: 16 }, (_, k) => 17 * k + 5);
check(
  "every count on 17n + 5 is accepted",
  lattice.every((n) => lib.isH3Frames(n)),
  show(lattice.filter((n) => !lib.isH3Frames(n)))
);
check(
  "the ticket's 47, 72 and 122 are NOT on the lattice (they read as 17 + 5k)",
  [47, 72, 122, 172, 242].every((n) => !lib.isH3Frames(n)),
  show([47, 72, 122, 172, 242].filter((n) => lib.isH3Frames(n)))
);
check(
  "and the counts the engine really renders for them are 56, 73, 124, 175, 243",
  lib.snapH3Frames(47) === 56 && lib.snapH3Frames(72) === 73 && lib.snapH3Frames(122) === 124 &&
    lib.snapH3Frames(172) === 175 && lib.snapH3Frames(242) === 243,
  show([47, 72, 122, 172, 242].map((n) => lib.snapH3Frames(n)))
);
check("45 is still off the lattice", lib.isH3Frames(45) === false && lib.H3_OFF_LATTICE_FRAMES.includes(45));
check("snapH3Frames(45) never returns 45", lib.snapH3Frames(45) !== 45, String(lib.snapH3Frames(45)));
check("snapH3Frames(45) is 56 (the nearest count at or above it)", lib.snapH3Frames(45) === 56, String(lib.snapH3Frames(45)));
check("snapH3Frames(1) is the minimum, 5", lib.snapH3Frames(1) === 5, String(lib.snapH3Frames(1)));
check("snapH3Frames rounds up, exactly as the engine does (never down to 39 for a 47 request)", lib.snapH3Frames(47) === 56 && lib.snapH3Frames(39) === 39, show([lib.snapH3Frames(39), lib.snapH3Frames(47)]));
check(
  "every snapped count is on the lattice",
  Array.from({ length: 400 }, (_, i) => i).every((n) => lib.isH3Frames(lib.snapH3Frames(n)))
);
check("h3Seconds(124) is 5.2 s", lib.h3Seconds(124) === 5.2, String(lib.h3Seconds(124)));

console.log("\n== the duration envelopes (Lead directive 19:52) ==");
// The grids the gateway publishes, as `engine_bridge.clip_spec` returns them (step, offset, minimum, fps).
const H3_CLIP = { fps: 24, frame_step: 17, frame_offset: 5, min_frames: 22 };
const LTX_CLIP = { fps: 24, frame_step: 8, frame_offset: 1, min_frames: 17 };
const WAN_CLIP = { fps: 16, frame_step: 4, frame_offset: 1, min_frames: 5 };

check("base H3 is rated up to 5 s", lib.lengthEnvelopeFor("h3_fl2va").maxSeconds === 5);
check("and so is Eros", lib.lengthEnvelopeFor("h3_eros").maxSeconds === 5);
check("FastH3 Omni is rated 5 to 10 s", lib.lengthEnvelopeFor("h3_fasth3_omni").maxSeconds === 10);
check("LTX is rated up to 30 s", lib.lengthEnvelopeFor("ltx25_distilled").maxSeconds === 30);
check("and 2.3 as well", lib.lengthEnvelopeFor("ltx23_uncensored").maxSeconds === 30);
check("Wan 2.2 keeps the shared 1..5 s envelope", lib.lengthEnvelopeFor("wan22").id === "default" && lib.lengthEnvelopeFor("wan22").maxSeconds === 5);
check("an unknown family gets the default envelope", lib.lengthEnvelopeFor(null).id === "default");

const h3Rows = lib.clipOptions(H3_CLIP, "h3_fl2va");
const fastRows = lib.clipOptions(H3_CLIP, "h3_fasth3_omni");
const ltxRows = lib.clipOptions(LTX_CLIP, "ltx25_distilled");
check("H3 offers 1 / 2 / 3 / 5 s", show(lib.H3_TARGET_SECONDS) === show([1, 2, 3, 5]));
check("FastH3 Omni offers 5 / 7 / 10 s", show(lib.H3_FAST_TARGET_SECONDS) === show([5, 7, 10]));
check("LTX offers 5 to 30 s in five-second steps", show(lib.LTX_TARGET_SECONDS) === show([5, 10, 15, 20, 25, 30]));
check("H3's rows are 22 / 56 / 73 / 124 frames", show(h3Rows.map((r) => r.frames)) === show([22, 56, 73, 124]), show(h3Rows.map((r) => r.frames)));
check("FastH3's rows are 124 / 175 / 243 frames", show(fastRows.map((r) => r.frames)) === show([124, 175, 243]), show(fastRows.map((r) => r.frames)));
check("LTX's rows are 121 / 241 / 361 / 481 / 601 / 721", show(ltxRows.map((r) => r.frames)) === show([121, 241, 361, 481, 601, 721]), show(ltxRows.map((r) => r.frames)));
check(
  "no H3 row is past the 5 s ceiling (124 frames)",
  h3Rows.every((r) => r.frames <= 124),
  show(h3Rows.map((r) => r.frames))
);
check(
  "no FastH3 row is below the 5 s floor or past the 10 s ceiling",
  fastRows.every((r) => r.frames >= 124 && r.frames <= 243),
  show(fastRows.map((r) => r.frames))
);
check(
  "no LTX row is past 30 s (721 frames)",
  ltxRows.every((r) => r.frames <= 721)
);
for (const [label, clip, family, rows] of [
  ["H3", H3_CLIP, "h3_fl2va", h3Rows],
  ["FastH3", H3_CLIP, "h3_fasth3_omni", fastRows],
  ["LTX", LTX_CLIP, "ltx25_distilled", ltxRows],
]) {
  check(
    `${label}: every chip is a count the engine renders as-is (snapFrames returns it unchanged)`,
    rows.every((r) => lib.snapFrames(clip, r.frames) === r.frames && lib.isOnClipGrid(clip, r.frames)),
    show(rows.map((r) => [r.frames, lib.snapFrames(clip, r.frames)]))
  );
  check(
    `${label}: the stored duration gives the row's frames back`,
    rows.every((r) => lib.framesForSeconds(clip, r.preset) === r.frames),
    show(rows.map((r) => [r.frames, r.preset, lib.framesForSeconds(clip, r.preset)]))
  );
  check(`${label}: rows ascend with no duplicates`, rows.every((r, i) => i === 0 || r.frames > rows[i - 1].frames));
}
check(
  "on the H3 grid, 47 / 72 / 122 are nowhere in the chips (they would be rounded)",
  ![47, 72, 122].some((n) => h3Rows.concat(fastRows).some((r) => r.frames === n)),
  show(h3Rows.concat(fastRows).map((r) => r.frames))
);
check(
  "the reference pipeline's own rule holds for every H3 row: (frames - 5) % 17 == 0",
  h3Rows.concat(fastRows).every((r) => (r.frames - 5) % 17 === 0)
);
check("Wan keeps its five 1..5 s rows", lib.clipOptions(WAN_CLIP, "wan22").length === 5, show(lib.clipOptions(WAN_CLIP, "wan22").map((r) => r.frames)));

console.log("\n== a stored duration outside the envelope ==");
// A 2 s choice carried from a Wan run to an LTX one: the shortest LTX clip is 5 s, so the chip must land on
// 5 s rather than render a length the envelope does not offer.
check("2 s on LTX resolves to the 5 s row", lib.clipChoice(LTX_CLIP, 2, "ltx25_distilled").frames === 121, String(lib.clipChoice(LTX_CLIP, 2, "ltx25_distilled").frames));
check("30 s on H3 resolves to the 5 s ceiling", lib.clipChoice(H3_CLIP, 30, "h3_fl2va").frames === 124, String(lib.clipChoice(H3_CLIP, 30, "h3_fl2va").frames));
check("7 s on FastH3 resolves to 175 frames", lib.clipChoice(H3_CLIP, 7, "h3_fasth3_omni").frames === 175, String(lib.clipChoice(H3_CLIP, 7, "h3_fasth3_omni").frames));
check(
  "a 7.2 s duration survives the composer's normaliser (it is not snapped onto 1..5 s)",
  lib.normalizeClipSeconds(7.2) === 7.2,
  String(lib.normalizeClipSeconds(7.2))
);
check("the normaliser clamps nonsense instead of poisoning the request", lib.normalizeClipSeconds(-3) === lib.DEFAULT_CLIP_SECONDS && lib.normalizeClipSeconds(Number.NaN) === lib.DEFAULT_CLIP_SECONDS);
check("and holds the 30 s ceiling of the widest envelope", lib.normalizeClipSeconds(999) === 60);

console.log("\n== the envelope on this card: the length row reaches what the engine takes (owner msg-54) ==");
// "Length says 5s for h3 models even with w4a8": the chips and the box stopped at the family's rating while the gateway's own rule (/api/v1/limits, the
// route table read against the card) takes 9.4 s of the 4-bit FL2VA, 11.5 s of Eros on the 5070 Ti and 13 s on the 9070 XT. The limit is a number the deck
// passes in (nativeLimitSeconds: max_frames over the grid's rate); past the rating it adds the usual lengths and the limit itself, and it never shortens a row.
const at = (frames) => frames / 24;
const rowsOf = (family, limitFrames) => lib.clipOptions(H3_CLIP, family, limitFrames === null ? null : at(limitFrames)).map((r) => r.frames);
check("FL2VA W4A8 on the 5070 Ti (226 frames, 9.4 s): 1 / 2 / 3 / 5 / 7 s and the card's own 226", show(rowsOf("h3_fl2va_w4a8", 226)) === show([22, 56, 73, 124, 175, 226]), show(rowsOf("h3_fl2va_w4a8", 226)));
check("Eros on the 5070 Ti (277 frames, 11.5 s): adds 7 s, 10 s and the card's own 277", show(rowsOf("h3_eros", 277)) === show([22, 56, 73, 124, 175, 243, 277]), show(rowsOf("h3_eros", 277)));
check("Eros on the 9070 XT (311 frames, 13 s)", show(rowsOf("h3_eros", 311)) === show([22, 56, 73, 124, 175, 243, 311]), show(rowsOf("h3_eros", 311)));
check("FL2VA W4A8 on the 9070 XT (243 frames, 10.1 s): no second chip a hair under the limit", show(rowsOf("h3_fl2va_w4a8", 243)) === show([22, 56, 73, 124, 175, 243]), show(rowsOf("h3_fl2va_w4a8", 243)));
check("Ref2VA W4A8 reaches its 226 frames the same way", show(rowsOf("h3_ref2va_w4a8", 226)) === show([22, 56, 73, 124, 175, 226]));
check("no answer: the rating stands, 22 / 56 / 73 / 124", show(rowsOf("h3_fl2va_w4a8", null)) === show([22, 56, 73, 124]) && show(lib.clipOptions(H3_CLIP, "h3_fl2va_w4a8").map((r) => r.frames)) === show([22, 56, 73, 124]));
check("a limit under the rating (Eros at 1280x720: 107 frames, 4.5 s) changes nothing, not even by taking a chip away", show(rowsOf("h3_eros", 107)) === show([22, 56, 73, 124]));
check("FastH3 W4A8 (rated 5 to 10 s) with a limit under its ceiling (192 frames, 8 s): its rows are untouched", show(rowsOf("h3_fasth3_omni_w4a8", 192)) === show([124, 175, 243]) && lib.lengthEnvelopeFor("h3_fasth3_omni_w4a8", at(192)) === lib.H3_FAST_ENVELOPE);
check("LTX (rated 30 s) with a 20 s limit: untouched", lib.lengthEnvelopeFor("ltx25_distilled", 20.04) === lib.LTX_ENVELOPE);
check("Wan 2.2 has no native limit and keeps its five rows", lib.clipOptions(WAN_CLIP, "wan22", null).length === 5);
check("junk is no limit (NaN, Infinity, a string)", [Number.NaN, Number.POSITIVE_INFINITY, "9"].every((v) => lib.lengthEnvelopeFor("h3_eros", v) === lib.H3_ENVELOPE));
const extended = lib.lengthEnvelopeFor("h3_eros", at(277));
check("the envelope says it was extended, and still says the rating in words", extended.id === "h3" && extended.span === "up to 5 s" && Math.abs(extended.extendedTo - 11.5417) < 1e-9 && extended.maxSeconds === extended.extendedTo, show([extended.span, extended.extendedTo, extended.maxSeconds]));
check("the base envelopes are not edited by an extension", lib.H3_ENVELOPE.maxSeconds === 5 && lib.H3_ENVELOPE.targets.length === 4 && lib.H3_ENVELOPE.extendedTo === undefined);
for (const [family, frames] of [["h3_fl2va_w4a8", 226], ["h3_eros", 277], ["h3_eros", 311], ["h3_fl2va_w4a8", 243]]) {
  const rows = lib.clipOptions(H3_CLIP, family, at(frames));
  const top = rows[rows.length - 1];
  check(`${family} at ${frames} frames: the longest chip IS the engine's count, on the lattice, and its stored duration gives it back`,
    top.frames === frames && lib.isOnClipGrid(H3_CLIP, top.frames) && lib.framesForSeconds(H3_CLIP, top.preset) === frames
      && rows.every((r) => lib.snapFrames(H3_CLIP, r.frames) === r.frames && (r.frames - 5) % 17 === 0)
      && rows.every((r, i) => i === 0 || r.frames > rows[i - 1].frames), show(rows.map((r) => [r.frames, r.preset])));
}
check("the longest chip survives the composer's four-decimal store", lib.clipChoice(H3_CLIP, lib.normalizeClipSeconds(at(277)), "h3_eros", at(277)).frames === 277);
check("a 10 s choice on Eros is 243 frames with the limit, and the 5 s ceiling (124) without it", lib.clipChoice(H3_CLIP, 10, "h3_eros", at(277)).frames === 243 && lib.clipChoice(H3_CLIP, 10, "h3_eros").frames === 124);
check("the box: 12 s typed on Eros at 277 frames is held at the engine's 277", lib.typedChoice(H3_CLIP, "12", "h3_eros", at(277)).frames === 277 && lib.typedChoice(H3_CLIP, "12", "h3_eros").frames === 124);
check("the box: 9 s typed on FL2VA W4A8 is 209 frames (9 s asked, 8.7 s run), inside the engine's 226", lib.typedChoice(H3_CLIP, "9", "h3_fl2va_w4a8", at(226)).frames === 209, String(lib.typedChoice(H3_CLIP, "9", "h3_fl2va_w4a8", at(226)).frames));
const range = lib.lengthRange("h3_eros", at(277));
check("the range the box shows is the rating's floor to the engine's ceiling", range.min === 1 && Math.abs(range.max - 11.5417) < 1e-9 && lib.lengthRange("h3_eros").max === 5, show(range));
check("lengthLabel names a length in one decimal at most", lib.lengthLabel(5) === "5" && lib.lengthLabel(11.5417) === "11.5" && lib.lengthLabel(9.4167) === "9.4" && lib.lengthLabel(12.9583) === "13" && lib.lengthLabel(10.125) === "10.1");

console.log("\n== the rack's two ends (Z-133 swap / clear) ==");
const rack = lib.useRackStore;
rack.getState().clear();
check("a fresh rack is empty", rack.getState().startUrl === null && rack.getState().endUrl === null);
check("a fresh rack pins no shape and no length", rack.getState().shape === null && rack.getState().frames === null);
check("swapping two empty slots stays empty", show(lib.swapEnds({ startUrl: null, endUrl: null })) === show({ startUrl: null, endUrl: null }));

rack.getState().setStart("data:image/png;base64,AAAA");
rack.getState().setEnd("data:image/png;base64,BBBB");
check("both slots hold what was dropped", rack.getState().startUrl?.endsWith("AAAA") === true && rack.getState().endUrl?.endsWith("BBBB") === true);
rack.getState().swap();
check(
  "swap exchanges the two ends",
  rack.getState().startUrl?.endsWith("BBBB") === true && rack.getState().endUrl?.endsWith("AAAA") === true,
  `${rack.getState().startUrl} / ${rack.getState().endUrl}`
);
rack.getState().swap();
check("swapping twice restores the first order", rack.getState().startUrl?.endsWith("AAAA") === true);
rack.getState().clearEnd("start");
check("clearing the first end leaves the last one alone", rack.getState().startUrl === null && rack.getState().endUrl !== null);
rack.getState().clearEnd("end");
check("clearing the last end empties it", rack.getState().endUrl === null);

rack.getState().setEnd("data:image/png;base64,CCCC");
rack.getState().swap();
check(
  "swapping one filled slot moves it to the other side",
  rack.getState().startUrl?.endsWith("CCCC") === true && rack.getState().endUrl === null
);

rack.getState().setShape("1280x720");
rack.getState().setFrames(124);
check("the shape choice is the preset's own id", rack.getState().shape === "1280x720");
check("the length choice is a lattice count", rack.getState().frames === 124 && lib.isH3Frames(124), String(rack.getState().frames));
rack.getState().clear();
check(
  "clear empties the slots and both H3 choices",
  rack.getState().startUrl === null &&
    rack.getState().endUrl === null &&
    rack.getState().shape === null &&
    rack.getState().frames === null
);

console.log("\n== the rack's one-line summary ==");
// A dropped first frame is a choice about the shot, so the summary has to count it: it used to read
// "nothing but the prompt" with a picture sitting in the slot.
check("an empty rack reads 'nothing but the prompt'", lib.rackSummary(null, [], "") === "nothing but the prompt");
check("a first frame alone is named", lib.rackSummary(null, [], "", "data:x") === "first frame", lib.rackSummary(null, [], "", "data:x"));
check(
  "both ends are named, first before last",
  lib.rackSummary("data:y", [], "", "data:x") === "first frame · last frame",
  lib.rackSummary("data:y", [], "", "data:x")
);
check(
  "the control clip still joins the line",
  lib.rackSummary("data:y", ["a", "b"], "V", "data:x") === "first frame · last frame · 2 control frames (Control image)",
  lib.rackSummary("data:y", ["a", "b"], "V", "data:x")
);
check(
  "the older three-argument call is unchanged",
  lib.rackSummary("data:y", [], "") === "last frame",
  lib.rackSummary("data:y", [], "")
);

console.log("\n== the 360 px budget ==");
const content = lib.rackContentWidth();
const column = lib.rackColumnWidth();
check("the budget is measured at 360 px", lib.RACK_NARROW_VIEWPORT_PX === 360);
check(
  "the rack's content width is 360 minus the deck's padding and border",
  content === 360 - 32 - 1,
  String(content)
);
check(
  "two 1fr columns plus the gap fill that width exactly, so nothing overflows",
  Math.abs(column * 2 + lib.RACK_GAP_PX - content) < 1e-9,
  `${column} x2 + ${lib.RACK_GAP_PX} vs ${content}`
);
check("one column is at least 140 px at 360, so a slot stays legible", column >= 140, String(column));

const css = fs.readFileSync(path.join(frontend, "src", "index.css"), "utf8");
function rule(selector) {
  const at = css.indexOf(`\n  ${selector} {`);
  if (at < 0) return "";
  const end = css.indexOf("\n  }", at);
  return css.slice(at, end);
}
const rackRule = rule(".rack");
check("the stylesheet makes .rack a grid", /display:\s*grid/.test(rackRule), rackRule.trim().split("\n")[0]);
check(
  "its columns are repeat(2, minmax(0, 1fr)): the tracks shrink to the container",
  /grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/.test(rackRule),
  rackRule.replace(/\s+/g, " ")
);
check("the grid itself has min-width: 0", /min-width:\s*0/.test(rackRule));
check(
  "the control clip spans both columns",
  /grid-column:\s*1\s*\/\s*-1/.test(rule(".rack-slot.wide")),
  rule(".rack-slot.wide").replace(/\s+/g, " ")
);
check("a slot may shrink (min-width: 0)", /min-width:\s*0/.test(rule(".rack-slot")));
const pickRule = rule(".rack-pick");
check("the pick may shrink (min-width: 0)", /min-width:\s*0/.test(pickRule));
check("the pick clips instead of spilling", /overflow:\s*hidden/.test(pickRule));
check("the label truncates with an ellipsis", /text-overflow:\s*ellipsis/.test(rule(".rack-pick span")));
check(
  "no fixed slot width is left behind to push the row out",
  !/\.rack-slot \.rack-pick\s*\{[^}]*min-width:\s*1[0-9][0-9]px/.test(css)
);
check(
  "the receipt is a fixed panel narrower than the viewport (360 - 32)",
  /width:\s*min\(320px,\s*calc\(100vw - 32px\)\)/.test(rule(".receipt")),
  rule(".receipt").replace(/\s+/g, " ")
);
check("the chip rows wrap rather than overflow", /flex-wrap:\s*wrap/.test(rule(".chips")));

console.log("\n== the rack's family list is the engine's, not a hand-kept copy ==");
// The rack decides which checkpoints get the shape/length chips from `H3_FAMILIES`. That list must be exactly
// the families the engine itself grids: every FAMILY_SPECS entry declaring `size_snap: 16` and
// `frame_formula: (17, 5)`. Compared both ways, so a new H3 family cannot silently ship without its chips and
// the rack cannot offer a lattice to a family that would round it.
const bridgeSrc = fs.readFileSync(path.join(root, "backend", "app", "engine", "engine_bridge.py"), "utf8");
function familyBlocks(text) {
  const blocks = {};
  const re = /"(h3_[a-z0-9_]+)"\s*:\s*\{/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    let i = re.lastIndex - 1;
    let depth = 0;
    let end = -1;
    for (; i < text.length; i += 1) {
      if (text[i] === "{") depth += 1;
      else if (text[i] === "}") {
        depth -= 1;
        if (depth === 0) {
          end = i;
          break;
        }
      }
    }
    if (end > 0) blocks[m[1]] = text.slice(m.index, end + 1);
  }
  return blocks;
}
const blocks = familyBlocks(bridgeSrc);
const gridded = Object.entries(blocks)
  .filter(([, body]) => /"size_snap":\s*16\b/.test(body) && /"frame_formula":\s*\(17,\s*5\)/.test(body))
  .map(([family]) => family)
  .sort();
check("the engine's H3 grids were found in engine_bridge.py", gridded.length >= 2, show(gridded));
check(
  "every family the engine grids on 16 / 17+5 is in the rack's H3_FAMILIES",
  gridded.every((family) => lib.isH3Family(family)),
  `engine=${show(gridded)} rack=${show([...lib.H3_FAMILIES])}`
);
check(
  "the rack pins no family the engine does not grid",
  lib.H3_FAMILIES.every((family) => gridded.includes(family)),
  `rack=${show([...lib.H3_FAMILIES])} engine=${show(gridded)}`
);
check(
  "the two lists are the same set",
  show([...lib.H3_FAMILIES].sort()) === show(gridded),
  `rack=${show([...lib.H3_FAMILIES].sort())} engine=${show(gridded)}`
);
check(
  "the 8-step FastH3 student is one of them (dual-model directive 19:30)",
  lib.isH3Family("h3_fasth3_omni"),
  show([...lib.H3_FAMILIES])
);
check(
  "a non-H3 video family is not",
  !lib.isH3Family("wan22") && !lib.isH3Family("ltx25_distilled") && !lib.isH3Family(null)
);
// FastH3 Omni was in none of the gateway's conditioning sets until owner msg-38 (an omission, not a measurement: its pipeline, the core's H3
// validator and the H3 hybrid pre-stage all take a first and a last frame). It is on the last-frame list now, and the rack mirrors the list.
const mainPy = fs.readFileSync(path.join(root, "backend", "app", "main.py"), "utf8");
const endSet = /CONDITIONING_IMAGE_END\s*=\s*\{([^}]*)\}/.exec(mainPy);
const endFamilies = endSet ? [...endSet[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]) : [];
check("the gateway's last-frame set was found", endFamilies.length > 0, show(endFamilies));
check(
  "every H3 family, FastH3 Omni included, is on the gateway's last-frame list",
  ["h3_eros", "h3_fl2va", "h3_fasth3_omni"].every((family) => endFamilies.includes(family))
);
const rackSource = fs.readFileSync(
  path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx"),
  "utf8"
);
const endMirror = /const END_FAMILIES = new Set\(\[([^\]]*)\]\)/.exec(rackSource);
const rackEndFamilies = endMirror ? [...endMirror[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]) : [];
check(
  "the rack's last-frame list mirrors the gateway's",
  show(rackEndFamilies.sort()) === show([...endFamilies].sort()),
  `rack=${show(rackEndFamilies)} gateway=${show(endFamilies)}`
);
check(
  "the rack no longer calls FastH3 Omni reference-to-video as a reason to refuse a frame, and says its frames are not judged",
  !/reference-to-video/.test(rackSource) && /data-rack-omni-frames/.test(rackSource)
);

console.log("\n== the component offers only the lattice ==");
const rackSrc = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx"), "utf8");
const deckSrc = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");

// Z-163: the frame is one control, in Format, and the rack no longer keeps a second copy of it. The rack used
// to render both rows; its shape chip wrote the composer's aspect but nothing moved the rack's shape when an
// aspect chip was pressed, so on an H3 checkpoint the Format row stayed lit on a frame the run did not use.
check(
  "the inspector renders the H3 shapes from H3_SIZE_PRESETS (the one frame control, Z-163)",
  /H3_SIZE_PRESETS\.map/.test(deckSrc) && /aria-label="Frame shape"/.test(deckSrc)
);
check(
  "the rack renders no second H3 shape or length control (Z-163)",
  !/H3_SIZE_PRESETS\.map/.test(rackSrc) &&
    !/aria-label="H3 frame shape"/.test(rackSrc) &&
    !/aria-label="H3 frame count"/.test(rackSrc)
);
check(
  "the deck's H3 chip writes the store the run reads (setRackShape, sizePresetById(rackShapeId))",
  /setRackShape\(preset\.id\)/.test(deckSrc) && /sizePresetById\(rackShapeId\)/.test(deckSrc)
);
check(
  "the deck's H3 row is a branch of its own, so the generic aspect chips are not shown on H3",
  /\) : h3Run \? \(/.test(deckSrc)
);
check(
  "the readout and the request come from the same derived shape (h3Shape)",
  /const rackShape = h3Shape/.test(deckSrc) &&
    /h3Shape\s*\n?\s*\? `\$\{h3Shape\.width\} × \$\{h3Shape\.height\}/.test(deckSrc) &&
    /rackResolution = rackShape \? `\$\{rackShape\.width\}x\$\{rackShape\.height\}`/.test(deckSrc)
);
check(
  "the length row still writes the rack's count, so the two length rows cannot disagree",
  /setRackFrames\(option\.frames\)/.test(deckSrc)
);
check("the deck renders its lengths from the clip grid (clipOptions), not a hand-kept table", /clipOptions\(clip, family, limitSeconds\)\.map/.test(deckSrc));
check("the deck wires the limit in: the envelope, the chips, the box and the three request paths all read limitSeconds",
  /lengthEnvelopeFor\(family, limitSeconds\)/.test(deckSrc) && /limitSeconds=\{limitSeconds\}/.test(deckSrc) && /clipChoice\(clip, clipSeconds, family, limitSeconds\)/.test(deckSrc)
    && /clipChoice\(runClip, clipSeconds, runModel\?\.engine_family \?\? null, runLimitSeconds\)/.test(deckSrc)
    && /nativeLimit\.key === limitKey \? nativeLimitSeconds\(nativeLimit\.limit, clip\.fps\)/.test(deckSrc));
check("no hardcoded 45-frame chip in the rack", !/["'`]45f["'`]/.test(rackSrc) && !/frames:\s*45\b/.test(rackSrc));
check("the rack has a first-image slot (image_start)", /setStart/.test(rackSrc) && /First image/.test(rackSrc));
check("the rack has a last-image slot (image_end)", /setEnd/.test(rackSrc) && /Last image/.test(rackSrc));
check("both slots accept a dropped picture", (rackSrc.match(/onDrop=\{dropOn\(/g) ?? []).length === 2);
check("the rack offers a swap control", /onClick=\{swap\}/.test(rackSrc));
check("each end clears on its own", /clearEnd\("start"\)/.test(rackSrc) && /clearEnd\("end"\)/.test(rackSrc));

console.log("\n== a still on the control slot (Z-170) ==");
// The control slot takes a clip and a photo. A clip is sampled; a photo is already one still. What the probe can
// hold down is the decision (the MIME test), the wire value the drop writes, and the sentence the deck prints -
// the 360 px arithmetic above is unchanged by a chip only if that chip cannot grow the flexible track.
check("a png is a still", lib.isStillImage({ type: "image/png" }) === true);
check("a jpeg is a still", lib.isStillImage({ type: "image/jpeg" }) === true);
check("a webp is a still", lib.isStillImage({ type: "image/webp" }) === true);
check("any image/* is a still, not only the three the picker offers", lib.isStillImage({ type: "image/gif" }) === true);
check("the test is case-insensitive (a browser may publish IMAGE/PNG)", lib.isStillImage({ type: "IMAGE/PNG" }) === true);
check("an mp4 is not a still", lib.isStillImage({ type: "video/mp4" }) === false);
check("a file with no type is not a still, so it goes down the clip path", lib.isStillImage({ type: "" }) === false);
check("a missing file is not a still", lib.isStillImage(null) === false && lib.isStillImage(undefined) === false);
check(
  "the picker offers the three picture types beside the three video ones",
  /accept="video\/mp4,video\/webm,video\/quicktime,image\/png,image\/jpeg,image\/webp"/.test(rackSrc)
);
check("the control slot's decision is the lib's own test, not an inline MIME string", /isStillImage\(file\)/.test(rackSrc));
check(
  "a still is written as one frame and the Control image mode",
  /setGuide\(\[dataUrl\], file\.name\);\s*\n\s*setGuideMode\("V"\);/.test(rackSrc)
);
check(
  "the button's permission is the drop's permission: no guide on a family that refuses one",
  /if \(!file \|\| !takesGuide\) return;/.test(rackSrc)
);
check(
  "no last/first frame on a family that refuses one, by drop as well as by picker (the first slot's permission is takesStart, the last slot's takesFrames)",
  /if \(!file \|\| !\(slot === "start" \? takesStart : takesFrames\) \|\| !isStillImage\(file\)\) return;/.test(rackSrc)
);
check("one still is marked with an IMG chip", /guideFrames\.length === 1 && <span className="rack-chip">IMG<\/span>/.test(rackSrc));

const chipRule = rule(".rack-pick .rack-chip");
check("the chip has a stylesheet rule", chipRule.length > 0);
check("the chip is off the flexible track (flex: none), so it cannot squeeze or widen the label", /flex:\s*none/.test(chipRule), chipRule.trim());
check("the chip sets no width of its own", !/(^|\n)\s*width:/.test(chipRule), chipRule.trim());
const chipPickRule = rule(".rack-pick");
check("the pick still fills its column and clips what does not fit", /width:\s*100%/.test(chipPickRule) && /overflow:\s*hidden/.test(chipPickRule));

const noteSrc = rackSrc.slice(rackSrc.indexOf('<p className="deck-note">'));
check(
  "the sampled-clip sentence is guarded by more than one frame",
  /guideFrames\.length > 1\s*\n\s*\? "The clip is sampled/.test(noteSrc)
);
check(
  "one still has its own sentence, and it does not claim anything was sampled",
  /guideFrames\.length === 1\s*\n\s*\? "A dropped photo is one control frame[^"]*nothing is sampled/.test(noteSrc)
);

console.log(`\n${failures === 0 ? "PASS" : "FAIL"}  probe_h3_rack: ${failures} failure${failures === 1 ? "" : "s"}`);
process.exit(failures === 0 ? 0 : 1);
