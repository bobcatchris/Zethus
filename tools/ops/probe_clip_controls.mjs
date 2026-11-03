// Z-348: the Studio against the four 30-second clips the long window will run (721 frames at 832x512, 512x832,
// 640x640 and 768x576). Three questions, each answered from the module the Studio actually runs rather than from a
// copy of its arithmetic:
//
//   1. can the owner ask for 721 frames?            -> `lib/clipLength.ts`'s own rows for an LTX checkpoint
//   2. can the owner ask for each of the four sizes? -> `types/canvas.ts`'s preset table + `lib/gateway.ts`'s
//                                                       `resolutionForAspect`, which is what the wire carries
//   3. what does a refused request look like?        -> `lib/coreDisconnect.ts`'s `failurePatchOf` over the core's
//                                                       own Z-318 sentence, then `lib/failureFace.ts`'s face
//
// The fourth check is the one worth having: the decoder's element limit is parsed out of the C++ header
// (`kVaeMaxElements`), not written down here, and the peak is computed as 8 x frames x width x height only after
// that formula has reproduced all three of Z-318's own quoted figures exactly. If Cursor's numbers ever move, this
// probe says so instead of agreeing with itself.
//
//   node tools/ops/probe_clip_controls.mjs
//
// CPU only: no gateway, no socket, no GPU, no browser.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");

/** The nearest ancestor of `start` (itself included) that holds `rel`, or null at the drive root. */
function findUp(start, rel) {
  let dir = path.resolve(start);
  for (;;) {
    const candidate = path.join(dir, rel);
    if (fs.existsSync(candidate)) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) return null;
    dir = parent;
  }
}

const esbuildDir = findUp(root, path.join("frontend", "node_modules", "esbuild"));
const depsRoot = esbuildDir === null ? root : path.resolve(esbuildDir, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const SRC = path.join(root, "frontend", "src");
const tempDir = path.join(root, "Temp", "probe_clip_controls");
fs.mkdirSync(tempDir, { recursive: true });
globalThis.__ZETHUS_ENV = {};

const ENTRY = path.join(tempDir, "controls.entry.ts");
fs.writeFileSync(
  ENTRY,
  [
    `export * from ${JSON.stringify(path.join(SRC, "lib", "clipLength.ts").replace(/\\/g, "/"))};`,
    `export { resolutionForAspect } from ${JSON.stringify(
      path.join(SRC, "lib", "gateway.ts").replace(/\\/g, "/")
    )};`,
    `export { ASPECT_RATIO_PRESETS } from ${JSON.stringify(
      path.join(SRC, "types", "canvas.ts").replace(/\\/g, "/")
    )};`,
    `export { failureFaceOf } from ${JSON.stringify(
      path.join(SRC, "lib", "failureFace.ts").replace(/\\/g, "/")
    )};`,
    `export { failurePatchOf } from ${JSON.stringify(
      path.join(SRC, "lib", "coreDisconnect.ts").replace(/\\/g, "/")
    )};`,
  ].join("\n")
);

const out = path.join(tempDir, "controls.bundle.mjs");
await esbuild.build({
  entryPoints: [ENTRY],
  bundle: true,
  format: "esm",
  outfile: out,
  logLevel: "silent",
  alias: { "@": SRC },
  define: { "import.meta.env": "globalThis.__ZETHUS_ENV" },
  nodePaths: [path.join(depsRoot, "frontend", "node_modules")],
});
const M = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

// --- the checks ----------------------------------------------------------------------------------------
let checks = 0;
const failures = [];
function check(name, ok, detail = "") {
  checks += 1;
  if (!ok) failures.push(`${name}${detail ? ` - ${detail}` : ""}`);
  console.log(`  ${ok ? "PASS" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
}

/**
 * The checkpoint's clip grid as the gateway publishes it (`engine_bridge.clip_spec`):
 * `{fps, frame_step, frame_offset, min_frames}` from `FAMILY_SPECS["ltx25_uncensored"]` -
 * fps 24.0, frame_formula (8, 1), frame_min 17. Read out of the Python rather than restated.
 */
function ltxClipSpec() {
  const source = fs.readFileSync(path.join(root, "backend", "app", "engine", "engine_bridge.py"), "utf8");
  const block = source.slice(source.indexOf('"ltx25_uncensored": {'));
  const read = (key) => {
    const at = block.indexOf(`"${key}"`);
    if (at < 0) return null;
    const rest = block.slice(at);
    const num = rest.match(/^\s*"[\w]+":\s*([0-9.]+)/);
    return num ? Number(num[1]) : null;
  };
  const fps = read("fps");
  const formula = block.match(/"frame_formula":\s*\((\d+),\s*(\d+)\)/);
  const min = block.match(/"frame_min":\s*(\d+)/);
  return {
    fps,
    frame_step: formula ? Number(formula[1]) : null,
    frame_offset: formula ? Number(formula[2]) : null,
    min_frames: min ? Number(min[1]) : null,
  };
}

const clip = ltxClipSpec();
console.log("1. the Length chip against LTX 2.5 uncensored");
check("clip grid read from engine_bridge", clip.fps === 24 && clip.frame_step === 8 && clip.frame_offset === 1,
  `fps ${clip.fps}, ${clip.frame_step}n + ${clip.frame_offset}, min ${clip.min_frames}`);

const rows = M.clipOptions(clip, "ltx25_uncensored");
check("LTX's envelope reaches 30 s", M.LTX_MAX_SECONDS === 30 && M.LTX_TARGET_SECONDS.includes(30));
check("the chips are six rows ending on 721 frames", rows.length === 6 && rows[rows.length - 1].frames === 721,
  rows.map((r) => `${r.preset}s=${r.frames}f`).join(" "));
check("no chip caps below 721", rows.every((r) => r.frames <= 721) && rows[rows.length - 1].frames === 721);
check("the 30 s row is the 721-frame row", rows.find((r) => r.preset === 30)?.frames === 721);
check("a stored 30 s resolves to 721 on the submit path",
  M.clipChoice(clip, 30, "ltx25_uncensored").frames === 721);
check("a stale 5 s from a Wan run resolves to 121 here",
  M.clipChoice(clip, 5, "ltx25_uncensored").frames === 121,
  `${M.clipChoice(clip, 5, "ltx25_uncensored").frames}f`);
check("721 is on the checkpoint's grid", M.isOnClipGrid(clip, 721) === true);

console.log("\n2. the four sizes the clip session asks for");
const wanted = [
  { id: "832x512", w: 832, h: 512 },
  { id: "512x832", w: 512, h: 832 },
  { id: "640x640", w: 640, h: 640 },
  { id: "768x576", w: 768, h: 576 },
];
const offered = M.ASPECT_RATIO_PRESETS.map((p) => ({ label: p.label, id: `${p.width}x${p.height}` }));
// A missing size is a FINDING, not a red: the row asks for the read, and adding a preset is a new control that waits
// on the owner's word (Z-348's Done-when). It is printed every run so a fix cannot land quietly, and the count is
// asserted below, so the day a fifth preset appears this probe says so.
for (const want of wanted) {
  const hit = offered.find((p) => p.id === want.id) ?? null;
  console.log(
    `  ${hit ? "OFFERED" : "FINDING"}  ${want.id}  ${hit ? `as the ${hit.label} chip` : "no chip sends these pixels"}`
  );
}
// what the wire really carries for each chip the Studio does offer
const wire = offered.map((p) => ({ chip: p.label, wire: `${M.resolutionForAspect(p.label).width}x${M.resolutionForAspect(p.label).height}` }));
console.log(`     wire sizes: ${wire.map((w) => `${w.chip}->${w.wire}`).join(", ")}`);
check("the 16:9 chip sends 832x480, not the session's 832x512",
  M.resolutionForAspect("16:9").width === 832 && M.resolutionForAspect("16:9").height === 480);
check("the 9:16 chip sends 480x832, not the session's 512x832",
  M.resolutionForAspect("9:16").width === 480 && M.resolutionForAspect("9:16").height === 832);
check("the 1:1 chip sends the session's 640x640",
  M.resolutionForAspect("1:1").width === 640 && M.resolutionForAspect("1:1").height === 640);
check("the 4:3 chip sends the session's 768x576",
  M.resolutionForAspect("4:3").width === 768 && M.resolutionForAspect("4:3").height === 576);
check("exactly two of the four session sizes are reachable from a chip",
  wanted.filter((w) => offered.some((p) => p.id === w.id)).length === 2);

console.log("\n3. what a refused request shows (Z-318's vae_decode refusal)");
const coreSentence =
  "JobFailed: the native pipeline failed: LTX 2.5 video decoder: a latent of 91 x 32 x 52 needs a tensor of " +
  "2457075712 elements, more than the operations index (2147483647); decode it in tiles";
const patch = M.failurePatchOf({ error: coreSentence });
check("the patch marks the shot failed", patch.status === "error");
// Z-353 fixed what this probe was written to observe. It used to read "the core's own sentence is NOT kept on the
// shot" and "there is no detail line to read" - the two findings that became the row. They are inverted here
// rather than deleted, so a regression puts the sentence back in the bin and this probe says so by name.
check("the core's own sentence is kept on the shot (Z-353)", patch.failure === coreSentence,
  patch.failure === undefined ? "dropped again" : `kept: ${patch.failure.slice(0, 40)}`);
check("it is classified as an engine failure, not a core disconnect", patch.failureKind === "engine_failure",
  String(patch.failureKind));
const face = M.failureFaceOf({ failureKind: patch.failureKind, failure: patch.failure, action: null });
check("the face heads 'Render failed'", face.heading === "Render failed", face.heading);
check("the face is crimson", face.tone === "crimson");
check("the sentence is unchanged (still the stage's own words)", face.sentence === "The engine rejected this shot. Adjust the prompt and regenerate.",
  face.sentence);
check("the core's sentence is printed in the detail line (Z-353)", face.detail === coreSentence,
  face.detail === null ? "no detail line" : `detail: ${String(face.detail).slice(0, 40)}`);

console.log("\n4. the decoder's element limit against each shape at 721 frames");
const header = fs.readFileSync(path.join(root, "native", "core", "src", "ltx25_vae_kit.hpp"), "utf8");
// Declared as `(std::uint64_t{1} << 31) - 1`, so the shift is evaluated rather than a decimal matched.
const limitMatch = header.match(/kVaeMaxElements\s*=\s*\(?std::uint64_t\{1\}\s*<<\s*(\d+)\)?\s*-\s*(\d+)/);
const limit = limitMatch
  ? (2 ** Number(limitMatch[1])) - Number(limitMatch[2])
  : NaN;
check("kVaeMaxElements parsed from ltx25_vae_kit.hpp", limit === 2147483647, String(limit));

// the formula is validated by the ticket's own three figures before it is used for anything
const peak = (frames, w, h) => 8 * frames * w * h;
const cursorFigures = [
  [832, 512, 2457075712],
  [768, 576, 2551578624],
  [640, 640, 2362572800],
];
check("8 x frames x w x h reproduces all three of Z-318's figures",
  cursorFigures.every(([w, h, quoted]) => peak(721, w, h) === quoted),
  cursorFigures.map(([w, h]) => peak(721, w, h)).join(" "));

const at721 = [...offered.map((p) => ({ id: p.id, chip: p.label })), ...wanted.map((w) => ({ id: w.id, chip: "session" }))];
const unique = [...new Map(at721.map((s) => [s.id, s])).values()];
// Whether a shape fits is a FINDING about the decoder, not a claim about the Studio; the counts below are what this
// probe asserts. Printed in full so the receipt of the first 721-frame clip can be read against it.
let fits = 0;
for (const shape of unique) {
  const [w, h] = shape.id.split("x").map(Number);
  const elements = peak(721, w, h);
  const ok = elements <= limit;
  if (ok) fits += 1;
  console.log(
    `  ${ok ? "FIT  " : "OVER "}  ${shape.id} at 721 frames  ${elements} vs ${limit}` +
      `  (${shape.chip}, ${(((elements - limit) / limit) * 100).toFixed(1)}% ${ok ? "under" : "over"})`
  );
}
check("only one of the shapes the Studio offers decodes at 721 frames", fits === 1,
  `${fits} of ${unique.length} fit`);
const lastOk = peak(601, 768, 576);
check("25 s (601 frames) at 768x576 does fit", lastOk <= limit, `${lastOk} vs ${limit}`);

console.log(`\n${checks - failures.length}/${checks} checks passed`);
if (failures.length > 0) {
  for (const failure of failures) console.log(`  RED: ${failure}`);
  process.exit(1);
}
