// CPU-only probe for Z-682 (Argon msg-611): the H3 control video's picture count, named and constrained in the Studio.
//
//   node tools/ops/probe_h3_control_clip.mjs
//
// The gateway takes a control video (guide mode V) on h3_fl2va, h3_eros and h3_fasth3_omni only as 5 + 17n pictures, at
// most 64 (backend/app/main.py: H3_VIDEO_COUNT_FAMILIES, h3_video_count_ok, MAX_GUIDE_FRAMES). What it checks:
//
//   1. the rule itself: 5, 22, 39, 56 are the counts inside the cap; nothing else is; the Studio's cap and family set are
//      read from backend/app/main.py, so a change on the gateway fails this probe rather than agreeing with itself
//   2. the activation: a held clip is constrained only on an H3 control family under V (masked families default to VG, which
//      the gateway does not count; a clip-less or non-H3 run is never constrained)
//   3. the lengths: on the H3 grid, 1 s and 2 s (22 and 56 frames) are offered while a control video is held; 3, 4 and 5 s
//      (73, 90, 124) are not, because the rack sampled them to 64, which is off the rule
//   4. the sampling guard: the raw count of a 5 s clip (120) is off the rule, and the old clamp returned 64, also off it,
//      so the guard has to name the count before the clamp
//   5. the wiring, read from the two components: the send gate, the title and hint, the chip disable, the rack's refusal
//      and its note; and four text mutants of those sources, each of which must be caught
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

const out = path.join(root, "Temp", `h3ControlClipProbe.${process.pid}.bundle.mjs`);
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
      'export * from "@/lib/h3ControlClip";',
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
check("over 0 to 200, the rule accepts exactly the counts 5 + 17n within the cap", show(accepted) === show([5, 22, 39, 56]),
  show(accepted));
check("a count one over the cap (65) and a count on the lattice over it (73) are refused",
  !lib.isH3ControlPictureCount(65) && !lib.isH3ControlPictureCount(73));
check("a fractional count is refused", !lib.isH3ControlPictureCount(22.5));

// --- 2. the activation -------------------------------------------------------------------------------------------
console.log("== activation ==");
check("FastH3 under V with a clip is constrained", lib.h3ControlVideoActive("h3_fasth3_omni", "V", true) === true);
check("FL2VA under V with a clip is constrained", lib.h3ControlVideoActive("h3_fl2va", "V", true) === true);
check("Eros under VG (its masked default) is not constrained: the gateway does not count VG",
  lib.h3ControlVideoActive("h3_eros", "VG", true) === false);
check("FastH3 under VG is not constrained", lib.h3ControlVideoActive("h3_fasth3_omni", "VG", true) === false);
check("no clip held is not constrained", lib.h3ControlVideoActive("h3_fasth3_omni", "V", false) === false);
check("a non-H3 family under V is not constrained", lib.h3ControlVideoActive("ltx25_distilled", "V", true) === false);
check("an empty family is not constrained", lib.h3ControlVideoActive(null, "V", true) === false);

// --- 3. the lengths on the H3 grid -------------------------------------------------------------------------------
console.log("== lengths ==");
const h3Clip = { frame_step: 17, frame_offset: 5, fps: 24, min_frames: 5 };
const seconds = [1, 2, 3, 4, 5];
const frames = seconds.map((s) => lib.framesForSeconds(h3Clip, s));
check("the H3 chips for 1 to 5 s are 22, 56, 73, 90, 124 frames", show(frames) === show([22, 56, 73, 90, 124]), show(frames));
const offered = frames.filter((f) => lib.isH3ControlPictureCount(f));
check("while a control video is held, the chips offered are 1 s and 2 s (22 and 56)", show(offered) === show([22, 56]),
  show(offered));

// --- 4. the sampling guard ----------------------------------------------------------------------------------------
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

// --- 6. the wiring and the mutants ------------------------------------------------------------------------------
const deckPath = path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx");
const rackPath = path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx");
const deckSrc = fs.readFileSync(deckPath, "utf8");
const rackSrc = fs.readFileSync(rackPath, "utf8");

const wiring = (deck, rack) => [
  ["the activation reads the rack's own guide mode (VG on the masked families stays unconstrained)",
    deck.includes("h3ControlVideoActive(family, rackMode, rackGuide.length > 0)")],
  ["the send gate blocks Generate on a held count the rule refuses", deck.includes("|| !runnable || controlProblem !== null;")],
  ["the Generate title names the problem", deck.includes(": (controlProblem ?? (imageMode ?")],
  ["the hint line names the problem", deck.includes("controlProblem !== null\n      ? controlProblem")
    || deck.includes("controlProblem !== null\r\n      ? controlProblem")],
  ["the length chips are disabled when their count is off the rule", deck.includes("disabled={capped}")],
  ["the Length row says the rule while a control video is held", deck.includes("data-length-control-rule")],
  ["the rack refuses to sample a clip whose count the rule refuses", rack.includes("h3ControlCountProblem(Math.round(seconds * (fps ?? 24)))")],
  ["the rack shows the refusal", rack.includes("data-rack-clip-refusal")],
];

console.log("== wiring ==");
for (const [name, ok] of wiring(deckSrc, rackSrc)) check(name, ok);

const mutants = [
  ["M1 the send gate drops the rule", deckSrc, "|| !runnable || controlProblem !== null;", "|| !runnable;"],
  ["M2 the chips are not disabled", deckSrc, "disabled={capped}", "disabled={false}"],
  ["M3 the rack samples without the guard", rackSrc,
    "h3ControlCountProblem(Math.round(seconds * (fps ?? 24)))", "null"],
  ["M4 the activation ignores the mode", deckSrc, "h3ControlVideoActive(family, rackMode, rackGuide.length > 0)",
    "h3ControlVideoActive(family, \"V\", rackGuide.length > 0)"],
];
console.log("== mutants ==");
for (const [name, source, anchor, replacement] of mutants) {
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

console.log(failures === 0 ? "\nprobe_h3_control_clip: 0 failures" : `\nprobe_h3_control_clip: ${failures} failure(s)`);
process.exit(failures === 0 ? 0 : 1);
