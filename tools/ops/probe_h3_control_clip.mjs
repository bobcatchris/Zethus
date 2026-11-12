// CPU-only probe for Z-682 (Argon msg-611, amended under QA's 13:58 gate and msg-616): the H3 control video's picture count,
// named and constrained in the Studio before submit.
//
//   node tools/ops/probe_h3_control_clip.mjs
//
// The gateway takes a control video (guide mode V) on h3_fl2va, h3_eros and h3_fasth3_omni only as 5 + 17n pictures, at
// most 64 (backend/app/main.py: H3_VIDEO_COUNT_FAMILIES, h3_video_count_ok, MAX_GUIDE_FRAMES). What it checks:
//
//   1. the rule itself: 5, 22, 39 and 56 are the counts inside the cap; nothing else is; the Studio's cap and family set are
//      read from backend/app/main.py, so a change on the gateway fails this probe rather than agreeing with itself
//   2. the activation, as the wire sends it (gateway.ts: "VG" only when the store says VG, otherwise "V"): a held clip is
//      constrained on an H3 control family under any mode but VG, the empty mode included; masked families default to VG,
//      which the gateway does not count; a clip-less or non-H3 run is never constrained
//   3. the lengths: on the H3 grid, 1 s and 2 s (22 and 56 frames) are offered while a control video is held; 3, 4 and 5 s
//      (73, 90, 124) are not
//   4. the two decisions as pure functions, by value: the chip decision (h3ControlChipCapped) and the sampling decision
//      (h3ControlSampleRefusal); the raw count of a 5 s clip (120) is refused before the clamp
//   5. the sentences: the count and the rule are named; the lengths they name are only those this family's own Length row
//      offers that take the rule (on FastH3 there are none, and the sentence says so); a held clip is said to be not
//      re-sampled; the pictures are never said to be changed
//   6. the wiring, read from the two components: the send gate, the title and hint, the chip call and its disable, the rack's
//      sampling call and its return, the refusal note; and the mutants of those sources, each of which must be caught
//   7. the lib mutants: the lib rebuilt with the activation back on the store's raw "V", the empty mode mapped to VG, the chip
//      decision ignoring the count, the sampling decision never refusing; each must fail the value pins
//
// Exit code 0 = every check passed. No browser, no GPU: the rule is run from the module the Studio bundles.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");
const libPath = path.join(frontend, "src", "lib", "h3ControlClip.ts");
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });

const bundleOptions = {
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  logLevel: "silent",
};

// bundles the given lib source (a path) with the Studio's own clip and conditioning modules, and imports it
let counter = 0;
async function loadLib(sourcePath) {
  counter += 1;
  const out = path.join(root, "Temp", `h3ControlClipProbe.${process.pid}.${counter}.bundle.mjs`);
  await esbuild.build({
    ...bundleOptions,
    stdin: {
      contents: [
        `export * from ${JSON.stringify(sourcePath)};`,
        'export * from "@/lib/clipLength";',
        'export * from "@/lib/conditioning";',
      ].join("\n"),
      resolveDir: path.join(frontend, "src"),
      loader: "ts",
    },
    outfile: out,
  });
  try {
    return await import(pathToFileURL(out).href + `?t=${Date.now()}`);
  } finally {
    fs.rmSync(out, { force: true });
  }
}

process.on("exit", () => {
  for (const name of fs.readdirSync(path.join(root, "Temp"))) {
    if (name.startsWith("h3ControlClipProbe.") && name.endsWith(".bundle.mjs")) fs.rmSync(path.join(root, "Temp", name), { force: true });
    if (name.startsWith("h3ControlClipMutant.") && name.endsWith(".ts")) fs.rmSync(path.join(root, "Temp", name), { force: true });
  }
});

const lib = await loadLib(libPath);

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

// --- 1. the rule, against the gateway's own constants ---------------------------------------------------------
const main = fs.readFileSync(path.join(root, "backend", "app", "main.py"), "utf8");
const capMatch = main.match(/^MAX_GUIDE_FRAMES\s*=\s*(\d+)/m);
const gatewayCap = capMatch ? Number(capMatch[1]) : NaN;
const famMatch = main.match(/^H3_VIDEO_COUNT_FAMILIES\s*=\s*frozenset\(\{([^}]*)\}\)/m);
const gatewayFamilies = famMatch ? [...famMatch[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]).sort() : [];

console.log("== the rule ==");
check("the Studio's cap is the gateway's MAX_GUIDE_FRAMES", lib.MAX_GUIDE_FRAMES === gatewayCap,
  `studio ${lib.MAX_GUIDE_FRAMES}, gateway ${gatewayCap}`);
check("the Studio's H3 control families are the gateway's H3_VIDEO_COUNT_FAMILIES",
  show([...lib.H3_CONTROL_VIDEO_FAMILIES].sort()) === show(gatewayFamilies),
  `studio ${show([...lib.H3_CONTROL_VIDEO_FAMILIES].sort())}, gateway ${show(gatewayFamilies)}`);
check("the counts inside the cap are 5, 22, 39, 56", show(lib.H3_CONTROL_PICTURE_COUNTS) === show([5, 22, 39, 56]),
  show(lib.H3_CONTROL_PICTURE_COUNTS));
const accepted = [];
for (let n = -2; n <= 200; n += 1) if (lib.isH3ControlPictureCount(n)) accepted.push(n);
check("over -2 to 200, the rule accepts exactly the counts 5 + 17n within the cap", show(accepted) === show([5, 22, 39, 56]),
  show(accepted));
check("a count one over the cap (65) and a count on the lattice over it (73) are refused",
  !lib.isH3ControlPictureCount(65) && !lib.isH3ControlPictureCount(73));
check("a fractional count is refused", !lib.isH3ControlPictureCount(22.5));

// --- 2. the activation, as the wire sends it -------------------------------------------------------------------
// the pins below are the value checks; they run on the real lib here and on every lib mutant in section 7
function libPins(l) {
  // the family's own Length rows, from the Studio's clipOptions on an H3 grid (FL2VA: 22, 56, 73, 124; FastH3: 124, 175, 243)
  const probeClip = { frame_step: 17, frame_offset: 5, fps: 24, min_frames: 5 };
  const fl2vaRows = l.clipOptions(probeClip, "h3_fl2va");
  const fasth3Rows = l.clipOptions(probeClip, "h3_fasth3_omni");
  return [
    ["FastH3 under V with a clip is constrained", l.h3ControlVideoActive("h3_fasth3_omni", "V", true) === true],
    ["FL2VA under V with a clip is constrained", l.h3ControlVideoActive("h3_fl2va", "V", true) === true],
    ["the empty mode sends nothing since Z-824: FastH3 with a clip and an empty mode is not constrained (the No control case)",
      l.h3ControlVideoActive("h3_fasth3_omni", "", true) === false],
    ["an undefined mode sends nothing since Z-824: FL2VA with a clip is not constrained", l.h3ControlVideoActive("h3_fl2va", undefined, true) === false],
    ["Eros under VG (its masked default) is not constrained: the gateway does not count VG",
      l.h3ControlVideoActive("h3_eros", "VG", true) === false],
    ["FastH3 under VG is not constrained", l.h3ControlVideoActive("h3_fasth3_omni", "VG", true) === false],
    ["no clip held is not constrained", l.h3ControlVideoActive("h3_fasth3_omni", "V", false) === false],
    ["a non-H3 family under V is not constrained", l.h3ControlVideoActive("ltx25_distilled", "V", true) === false],
    ["an empty family is not constrained", l.h3ControlVideoActive(null, "V", true) === false],
    ["the wire mode is VG only for VG: VG, empty, V and null map to VG, V, V, V",
      show([l.wireGuideMode("VG"), l.wireGuideMode(""), l.wireGuideMode("V"), l.wireGuideMode(null)]) === show(["VG", "V", "V", "V"])],
    // the length chips: disabled only while a control video is held, and only on a count the rule does not take
    ["the chip decision: held and 17 pictures is capped", l.h3ControlChipCapped(true, 17) === true],
    ["the chip decision: held and 73 pictures is capped", l.h3ControlChipCapped(true, 73) === true],
    ["the chip decision: held and 22 or 56 pictures is not capped", l.h3ControlChipCapped(true, 22) === false
      && l.h3ControlChipCapped(true, 56) === false],
    ["the chip decision: no control video is never capped", l.h3ControlChipCapped(false, 17) === false
      && l.h3ControlChipCapped(false, 73) === false],
    // the sampling decision: a clip sent as a counted control video is refused before the clamp, named by its count
    ["the sampling decision refuses a 3 s clip on FastH3 under V (72 pictures)",
      typeof l.h3ControlSampleRefusal("h3_fasth3_omni", "V", 3, 24) === "string"
      && l.h3ControlSampleRefusal("h3_fasth3_omni", "V", 3, 24).includes("72 pictures")],
    ["the sampling decision samples a 39-picture clip", l.h3ControlSampleRefusal("h3_fasth3_omni", "V", 39 / 24, 24) === null],
    ["the sampling decision refuses a 5 s clip on FL2VA (120 pictures, before the clamp to 64)",
      typeof l.h3ControlSampleRefusal("h3_fl2va", "V", 5, 24) === "string"
      && l.h3ControlSampleRefusal("h3_fl2va", "V", 5, 24).includes("120 pictures")],
    ["the sampling decision does not refuse on the empty mode (under Z-824 the clip does not travel, so the count rule does not bind)",
      l.h3ControlSampleRefusal("h3_fasth3_omni", "", 3, 24) === null],
    ["the sampling decision samples Eros under VG (the gateway does not count it)", l.h3ControlSampleRefusal("h3_eros", "VG", 3, 24) === null],
    ["the sampling decision samples a non-H3 family", l.h3ControlSampleRefusal("ltx25_distilled", "V", 3, 24) === null],
    // the advice names only the lengths this family's Length row offers that take the rule (Z-682 copy amendment, QA 14:28)
    ["the FL2VA Length row offers 22, 56, 73, 124 frames, and the rule rows are 22 and 56",
      show(fl2vaRows.map((r) => r.frames)) === show([22, 56, 73, 124])
      && show(l.h3ControlRuleRows(fl2vaRows).map((r) => r.frames)) === show([22, 56])],
    ["the FastH3 Length row offers 124, 175, 243 frames, and none of them takes the rule",
      show(fasth3Rows.map((r) => r.frames)) === show([124, 175, 243]) && l.h3ControlRuleRows(fasth3Rows).length === 0],
    ["the held sentence on FL2VA names 1 s or 2 s and says the clip is not re-sampled",
      (l.h3ControlCountProblem(73, fl2vaRows) ?? "").includes("Remove it and drop it again at 1 s or 2 s.")
      && (l.h3ControlCountProblem(73, fl2vaRows) ?? "").includes("The clip is not re-sampled when the length moves.")],
    ["the held sentence on FastH3 names no length and says no length on the family takes the count",
      (l.h3ControlCountProblem(124, fasth3Rows) ?? "").includes("No length on this family takes a control video's count, so remove the clip.")
      && !/\b[12] s\b/.test(l.h3ControlCountProblem(124, fasth3Rows) ?? "")],
    ["the refusal on FL2VA names 1 s or 2 s and no other length",
      (l.h3ControlSampleRefusal("h3_fl2va", "V", 5, 24, fl2vaRows) ?? "").includes("on this family (1 s or 2 s) and drop the clip again.")],
    ["the refusal on FastH3 names no length to pick and says the clip is not sampled",
      (l.h3ControlSampleRefusal("h3_fasth3_omni", "V", 3, 24, fasth3Rows) ?? "").includes("No length on this family takes a control video's count, so this clip is not sampled.")
      && !/\b[12] s\b/.test(l.h3ControlSampleRefusal("h3_fasth3_omni", "V", 3, 24, fasth3Rows) ?? "")],
    ["the Length note on FL2VA names 1 s or 2 s", l.h3ControlLengthNote(fl2vaRows).includes("the lengths that take it (1 s or 2 s)")],
    ["the Length note on FastH3 says no length takes it and a control video cannot be held there",
      l.h3ControlLengthNote(fasth3Rows).includes("cannot be held here") && !/\b[12] s\b/.test(l.h3ControlLengthNote(fasth3Rows))],
  ];
}

console.log("== activation, chip and sampling by value ==");
for (const [name, ok] of libPins(lib)) check(name, ok);

// --- 3. the lengths on the H3 grid -------------------------------------------------------------------------------
console.log("== lengths ==");
const h3Clip = { frame_step: 17, frame_offset: 5, fps: 24, min_frames: 5 };
const seconds = [1, 2, 3, 4, 5];
const frames = seconds.map((s) => lib.framesForSeconds(h3Clip, s));
check("the H3 chips for 1 to 5 s are 22, 56, 73, 90, 124 frames", show(frames) === show([22, 56, 73, 90, 124]), show(frames));
const offered = frames.filter((f) => !lib.h3ControlChipCapped(true, f));
check("while a control video is held, the chips offered are 1 s and 2 s (22 and 56)", show(offered) === show([22, 56]),
  show(offered));

// --- 4. the sampling guard, by its raw count --------------------------------------------------------------------
console.log("== sampling ==");
const raw5s = Math.round(5 * 24);
check("the raw count of a 5 s clip is 120, off the rule", !lib.isH3ControlPictureCount(raw5s) && lib.h3ControlCountProblem(raw5s) !== null,
  `raw ${raw5s}`);
const clamped = lib.sampleCountFor(5, 24);
check("the old path clamps that 5 s clip to 64, and 64 is off the rule (the failure the guard prevents)",
  clamped === 64 && !lib.isH3ControlPictureCount(clamped), `clamped ${clamped}`);

// --- 5. the sentences ---------------------------------------------------------------------------------------------
console.log("== sentences ==");
check("a valid count has no sentence", lib.h3ControlCountProblem(22) === null && lib.h3ControlCountProblem(56) === null);
const over = lib.h3ControlCountProblem(73) ?? "";
check("73 names the count and the cap", over.includes("73 pictures") && over.includes("over the 64-picture cap"), over);
const off = lib.h3ControlCountProblem(57) ?? "";
check("57 names the count and the rule", off.includes("57 pictures") && off.includes("not on the 5 + 17n rule"), off);
check("the sentence names the counts the rule takes", over.includes("5, 22, 39, 56"), over);
check("the sentence never claims the pictures were changed", !/snap|changed for you|rounded/i.test(over), over);

// --- 6. the wiring and the source mutants ------------------------------------------------------------------------
const deckPath = path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx");
const rackPath = path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx");
const normal = (s) => s.replace(/\r\n/g, "\n");
const deckSrc = normal(fs.readFileSync(deckPath, "utf8"));
const rackSrc = normal(fs.readFileSync(rackPath, "utf8"));

const wiring = (deck, rack) => [
  ["the activation reads the rack's own guide mode (VG on the masked families stays unconstrained)",
    deck.includes("h3ControlVideoActive(family, rackMode, rackGuide.length > 0)")],
  ["the send gate blocks Generate on a held count the rule refuses", deck.includes("|| !runnable || controlProblem !== null;")],
  ["the Generate title names the problem", deck.includes(": (controlProblem ?? (imageMode ?")],
  ["the hint line names the problem", deck.includes("controlProblem !== null\n      ? controlProblem")],
  ["the length chip decision is the lib's", deck.includes("const capped = h3ControlChipCapped(controlVideoOn, option.frames);")],
  ["the length chips are disabled when the lib says their count is off the rule", deck.includes("disabled={capped}")],
  ["the Length row says the rule while a control video is held", deck.includes("data-length-control-rule")],
  ["the Length note is the lib's, on the family's own Length rows", deck.includes("{h3ControlLengthNote(clip ? clipOptions(clip, family) : null)}")],
  ["the held-count sentence gets the family's own Length rows", deck.includes(".length, clip ? clipOptions(clip, family) : null)")],
  ["the rack's sampling decision is the lib's, on the mode the clip will carry and the family's own Length rows",
    rack.includes("h3ControlSampleRefusal(family, controlLetterFor(family), seconds, fps, clip ? clipOptions(clip, family) : null)")],
  ["the rack returns on a refusal, so the refused clip is not sampled", /setClipRefusal\(problem\);\n\s*return;/.test(rack)],
  ["the rack shows the refusal", rack.includes("data-rack-clip-refusal")],
];

console.log("== wiring ==");
for (const [name, ok] of wiring(deckSrc, rackSrc)) check(name, ok);

const sourceMutants = [
  ["M1 the send gate drops the rule", deckSrc, "|| !runnable || controlProblem !== null;", "|| !runnable;"],
  ["M2 the chips are not disabled", deckSrc, "disabled={capped}", "disabled={false}"],
  ["M3 the rack samples without the guard", rackSrc,
    "h3ControlSampleRefusal(family, controlLetterFor(family), seconds, fps, clip ? clipOptions(clip, family) : null)", "null"],
  ["M7 the held sentence loses the family's Length rows (back to the fixed 1 s or 2 s advice)", deckSrc,
    ".length, clip ? clipOptions(clip, family) : null)", ".length)"],
  ["M8 the Length note loses the family's Length rows", deckSrc,
    "{h3ControlLengthNote(clip ? clipOptions(clip, family) : null)}", "{h3ControlLengthNote(null)}"],
  ["M4 the activation ignores the mode", deckSrc, "h3ControlVideoActive(family, rackMode, rackGuide.length > 0)",
    'h3ControlVideoActive(family, "V", rackGuide.length > 0)'],
  ["M5 the inspector's chip decision is bypassed", deckSrc, "const capped = h3ControlChipCapped(controlVideoOn, option.frames);",
    "const capped = false;"],
  ["M6 the sampling guard does not return (the refused clip is sampled anyway)", rackSrc,
    "setClipRefusal(problem);\n        return;", "setClipRefusal(problem);"],
];
console.log("== source mutants ==");
for (const [name, source, anchor, replacement] of sourceMutants) {
  const count = source.split(anchor).length - 1;
  if (count !== 1) {
    check(`${name}: the anchor is found once`, false, `found ${count} times`);
    continue;
  }
  const mutated = source.replace(anchor, replacement);
  const deck = source === deckSrc ? mutated : deckSrc;
  const rack = source === rackSrc ? mutated : rackSrc;
  const survived = wiring(deck, rack).every(([, ok]) => ok);
  check(`${name}: caught`, !survived);
}

// --- 7. the lib mutants: each lib, rebuilt with one change, must fail the value pins -------------------------------
const libSrc = normal(fs.readFileSync(libPath, "utf8"));
const libMutants = [
  ["L1 the activation consults the empty mode again (the pre-Z-824 wire: No control travelled as V)", '&& mode === "V"', '&& wireGuideMode(mode) === "V"'],
  ["L2 the wire mode maps the empty mode to VG", 'return mode === "VG" ? "VG" : "V";', 'return mode === "VG" || mode === "" ? "VG" : "V";'],
  ["L3 the chip decision ignores the count", "return controlVideoOn && !isH3ControlPictureCount(frames);", "return controlVideoOn && false;"],
  ["L4 the sampling decision never refuses", "  return isH3ControlPictureCount(count) ? null : refusalSentence(count, offered);", "  return null;"],
  ["L5 the rule rows are empty: every family reads as having no length that takes the rule",
    "return offered.filter((row) => isH3ControlPictureCount(row.frames)).sort((a, b) => a.frames - b.frames);", "return [];"],
  ["L6 the held sentence drops the not-re-sampled statement", "The clip is not re-sampled when the length moves. ${next}", "${next}"],
];
console.log("== lib mutants ==");
for (const [name, anchor, replacement] of libMutants) {
  const count = libSrc.split(anchor).length - 1;
  if (count !== 1) {
    check(`${name}: the anchor is found once`, false, `found ${count} times`);
    continue;
  }
  counter += 1;
  const mutantPath = path.join(root, "Temp", `h3ControlClipMutant.${process.pid}.${counter}.ts`);
  fs.writeFileSync(mutantPath, libSrc.replace(anchor, replacement), "utf8");
  try {
    const mutantLib = await loadLib(mutantPath);
    const survived = libPins(mutantLib).every(([, ok]) => ok);
    check(`${name}: caught by the value pins`, !survived);
  } finally {
    fs.rmSync(mutantPath, { force: true });
  }
}

console.log(failures === 0 ? "\nprobe_h3_control_clip: 0 failures" : `\nprobe_h3_control_clip: ${failures} failure(s)`);
process.exit(failures === 0 ? 0 : 1);
