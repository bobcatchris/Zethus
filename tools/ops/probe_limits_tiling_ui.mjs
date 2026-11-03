// Z-374: the Studio's length readout, rendered from the GATEWAY'S OWN answers in both decode-tiling states. Torch-free, no socket, no card.
//
// `probe_limits_tiling.py` calls the real route as a function with ZETHUS_DECODE_TILED unset and then `0` and writes the two answers to
// Temp/probe_limits_tiling/answers.json (this probe runs it first, so the file is never stale). This one bundles the Studio's own
// `frontend/src/lib/limits.ts` and prints the line the deck would print for each, so the two halves are read against each other instead of
// against a hand-written payload (the UI probe's `TILING_OFF` says 630 frames, a number no receipt gives; the route says 601).
//
// limits.ts lives on swarm/ui/z374-length-readout until that branch lands. This probe reads the working tree's copy when there is one and the
// branch's file through `git show` when there is not, and says which it used.
//
//   node tools/ops/probe_limits_tiling_ui.mjs
//
// Two mutants of limits.ts (the two-decimal seconds; the over-limit comparison) must turn it red.

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const UI_BRANCH = "swarm/ui/z374-length-readout";
const SOURCE_REL = path.join("frontend", "src", "lib", "limits.ts");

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
if (esbuildDir === null) {
  console.error("FAIL: frontend/node_modules/esbuild not found - run npm ci in frontend/");
  process.exit(1);
}
const depsRoot = path.resolve(esbuildDir, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp", "probe_limits_tiling");
fs.mkdirSync(tempDir, { recursive: true });

let pass = 0;
const failures = [];
function check(name, ok, detail, quiet = false) {
  if (ok) {
    pass += 1;
    if (!quiet) console.log(`PASS  ${name}`);
  } else {
    if (!quiet) {
      failures.push(`${name}${detail ? ` - ${detail}` : ""}`);
      console.log(`FAIL  ${name}${detail ? ` - ${detail}` : ""}`);
    }
  }
  return ok;
}

// 1. the gateway's two answers, fresh
const pythonCandidates = [
  process.env.ZETHUS_PYTHON,
  path.join(root, "backend", ".venv", "Scripts", "python.exe"),
  findUp(root, path.join("backend", ".venv", "Scripts", "python.exe")),
  "python",
].filter(Boolean);
let ran = null;
for (const py of pythonCandidates) {
  const r = spawnSync(py, [path.join(root, "tools", "ops", "probe_limits_tiling.py")], { cwd: root, encoding: "utf8" });
  if (r.error === undefined) {
    ran = { py, status: r.status, out: r.stdout + r.stderr };
    break;
  }
}
if (ran === null || ran.status !== 0) {
  console.error("FAIL: probe_limits_tiling.py did not pass, so there are no answers to render\n" + (ran ? ran.out.split("\n").slice(-12).join("\n") : "no python found"));
  process.exit(1);
}
const answers = JSON.parse(fs.readFileSync(path.join(tempDir, "answers.json"), "utf8"));

// 2. the Studio's own parser and renderer
let sourceText;
let sourceFrom;
const here = path.join(root, SOURCE_REL);
if (fs.existsSync(here)) {
  sourceText = fs.readFileSync(here, "utf8");
  sourceFrom = `working tree ${SOURCE_REL}`;
} else {
  const g = spawnSync("git", ["-C", root, "show", `${UI_BRANCH}:${SOURCE_REL.replaceAll("\\", "/")}`], { encoding: "utf8", maxBuffer: 1 << 24 });
  if (g.status !== 0) {
    console.error(`FAIL: ${SOURCE_REL} is not in this tree and not on ${UI_BRANCH}: ${g.stderr}`);
    process.exit(1);
  }
  sourceText = g.stdout;
  sourceFrom = `git show ${UI_BRANCH}:${SOURCE_REL.replaceAll("\\", "/")}`;
}
console.log(`== Z-374: the length readout from the gateway's own answers (limits.ts from ${sourceFrom}; answers by ${path.basename(ran.py)}) ==`);

async function load(text, tag) {
  const src = path.join(tempDir, `${tag}.ts`);
  fs.writeFileSync(src, text, "utf8");
  const out = path.join(tempDir, `${tag}.bundle.mjs`);
  await esbuild.build({ entryPoints: [src], bundle: true, format: "esm", platform: "node", outfile: out, logLevel: "silent" });
  return import(`${pathToFileURL(out).href}?v=${Date.now()}${tag}`);
}

const FPS = 24;

function readAll(mod, quiet) {
  let ok = true;
  const on = mod.parseLimits(answers.on);
  const off = mod.parseLimits(answers.off);
  const other = mod.parseLimits(answers.off_other_size);
  ok &= check("both gateway answers parse", on !== null && off !== null && other !== null, "", quiet);
  if (on === null || off === null || other === null) return false;

  const onFits = mod.lengthReadout(on, 721, FPS);
  if (!quiet) console.log(`      tiling on : ${onFits.head} | ${onFits.detail}`);
  ok &= check("tiling on: the line reads 721 frames, 30.04 s", onFits.head === "721 frames · 30.04 s", onFits.head, quiet);
  ok &= check("tiling on: the 30 s pick (721) fits", onFits.state === "fits" && onFits.fits === true, onFits.state, quiet);
  ok &= check("tiling on: the detail is the receipt sentence, with no claim about the core", /receipt/.test(String(onFits.detail)) && !/refus/.test(String(onFits.detail)), String(onFits.detail), quiet);
  ok &= check("tiling on: the parsed state says tiling is enabled", on.tiling === true && on.maxFramesTiled === 721, `${on.tiling} ${on.maxFramesTiled}`, quiet);

  const offOver = mod.lengthReadout(off, 721, FPS);
  const offFits = mod.lengthReadout(off, 601, FPS);
  if (!quiet) console.log(`      tiling off: ${offOver.head} | ${offOver.detail}`);
  ok &= check("tiling off: the line reads 601 frames, 25.04 s (the longest whole-decode receipt)", offOver.head === "601 frames · 25.04 s", offOver.head, quiet);
  ok &= check("tiling off: the 30 s pick (721) is over, and the detail is the gateway's sentence verbatim",
    offOver.state === "over" && offOver.fits === false && offOver.detail === answers.off.reason, `${offOver.state} ${offOver.fits}`, quiet);
  ok &= check("tiling off: the sentence carries the refusal's figures and names the switch", /2457075712/.test(offOver.detail) && /2147483647/.test(offOver.detail) && /ZETHUS_DECODE_TILED=0/.test(offOver.detail), offOver.detail, quiet);
  ok &= check("tiling off: the 25 s pick (601) fits", offFits.state === "fits" && offFits.fits === true, offFits.state, quiet);
  ok &= check("tiling off: the parsed state says tiling is not enabled and keeps the tiled figure", off.tiling === false && off.maxFramesTiled === 721, `${off.tiling} ${off.maxFramesTiled}`, quiet);

  const none = mod.lengthReadout(other, 721, FPS);
  ok &= check("tiling off at a size with no whole-decode receipt: no ceiling is named, nothing reads as a refusal",
    none.head === "No ceiling known at this size" && none.state === "unmeasured" && none.fits === true, `${none.head} ${none.state}`, quiet);
  ok &= check("...and the detail still says why, with the core's Z-318 limit", /Z-318/.test(String(none.detail)) && /ZETHUS_DECODE_TILED=0/.test(String(none.detail)), String(none.detail), quiet);
  return Boolean(ok);
}

const real = await load(sourceText, "real");
readAll(real, false);

console.log("-- mutants: each must turn it red --");
function mutate(text, from, to) {
  if (!text.includes(from)) throw new Error(`mutation anchor missing: ${from}`);
  return text.replace(from, to);
}
const noDecimals = await load(mutate(sourceText, "value.toFixed(2)", "value.toFixed(0)"), "mut_decimals");
check("MUTANT [seconds to the whole number] turns the readout red", !readAll(noDecimals, true));
const looseCompare = await load(mutate(sourceText, "wantedFrames > limit.maxFrames", "wantedFrames > limit.maxFrames + 120"), "mut_compare");
check("MUTANT [the over-limit comparison loosened] turns the readout red", !readAll(looseCompare, true));
const swapped = answers.off;
answers.off = answers.on;
check("MUTANT [the gateway answers the tiled number with tiling off] turns the readout red", !readAll(real, true));
answers.off = swapped;

console.log(failures.length === 0 ? `ALL PASS (${pass} checks)` : `FAILED (${failures.length}):\n  ${failures.join("\n  ")}`);
process.exit(failures.length === 0 ? 0 : 1);
