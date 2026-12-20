// CPU-only probe for the stage's "develop" helpers:
//   frontend/src/lib/crc32.ts    must equal the gateway's job hash (binascii.crc32) bit for bit,
//                                or the stale-frame guard in LatentHero would drop live frames
//   frontend/src/lib/develop.ts  the sharpening curve (blur, saturation, zoom)
//   frontend/src/lib/jobFeatures.ts  what a still job reports about Prompt+ and RGBA, and the chip wording
//
//   node tools/ops/probe_develop.mjs
import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });

async function load(name) {
  const out = path.join(tempDir, `${name}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [path.join(root, "frontend", "src", "lib", `${name}.ts`)],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

const { crc32 } = await load("crc32");
const dev = await load("develop");
const jf = await load("jobFeatures");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const near = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;

// --- crc32: standard vectors -------------------------------------------------
check("crc32('') = 0", crc32("") === 0, `got ${crc32("")}`);
check("crc32('a') = 0xE8B7BE43", crc32("a") === 0xe8b7be43, `got ${crc32("a").toString(16)}`);
check("crc32('123456789') = 0xCBF43926", crc32("123456789") === 0xcbf43926, `got ${crc32("123456789").toString(16)}`);

// --- crc32 against the gateway's own function, on real-looking and awkward ids ----
const ids = ["stub_068681d9", "zethus_mock_job", "20261025-223025_ltx25", "job-0", "é-ñ-ß-日本語", "x".repeat(300)];
const python = process.env.ZETHUS_PYTHON || "G:\\1ai\\ZETHUS_REFERENCE\\zethus-env\\Scripts\\python.exe";
let expected = null;
try {
  const code = [
    "import sys, json",
    `sys.path.insert(0, ${JSON.stringify(path.join(root, "backend"))})`,
    "from app.engine.preview import job_id_hash",
    "ids = json.loads(sys.stdin.read())",
    "print(json.dumps([job_id_hash(i) for i in ids]))",
  ].join("\n");
  expected = JSON.parse(
    execFileSync(python, ["-c", code], { input: JSON.stringify(ids), encoding: "utf8", env: { ...process.env, PYTHONIOENCODING: "utf-8" } })
  );
} catch (error) {
  console.log(`SKIP  gateway comparison (python not runnable: ${String(error.message).split("\n")[0]})`);
}
if (expected) {
  ids.forEach((id, index) => {
    const got = crc32(id);
    check(`crc32 == gateway job_id_hash for ${JSON.stringify(id.slice(0, 24))}`, got === expected[index], `got ${got} expected ${expected[index]}`);
  });
}

// --- the develop curve ---------------------------------------------------------
const side = 324;
check("blur at step 0 = 3.5% of the shorter side", near(dev.developBlur(0, side), side * 0.035), `got ${dev.developBlur(0, side)}`);
check("blur at the last step = 0", dev.developBlur(1, side) === 0);
check("blur never negative past the end", dev.developBlur(1.5, side) === 0);
check("blur clamps below zero progress", near(dev.developBlur(-3, side), dev.developBlur(0, side)));
check("blur of a zero-size box = 0", dev.developBlur(0, 0) === 0);
check("blur ignores NaN progress (treated as 0)", near(dev.developBlur(Number.NaN, side), dev.developBlur(0, side)));
let monotonic = true;
let previous = Infinity;
for (let p = 0; p <= 1.0001; p += 0.05) {
  const b = dev.developBlur(p, side);
  if (b > previous + 1e-12) monotonic = false;
  previous = b;
}
check("blur never grows as the render progresses", monotonic);
const halfWay = dev.developBlur(0.5, side) / dev.developBlur(0, side);
check("still soft halfway (about a third of the blur left)", halfWay > 0.3 && halfWay < 0.36, `ratio ${halfWay.toFixed(3)}`);
check("blur scales with the box", near(dev.developBlur(0.2, 648) / dev.developBlur(0.2, 324), 2));

check("saturation starts washed (0.6)", near(dev.developSaturation(0), 0.6));
check("saturation ends full (1)", near(dev.developSaturation(1), 1));
check("saturation is monotonic", dev.developSaturation(0.3) < dev.developSaturation(0.7));

check("no zoom when nothing is blurred", dev.developScale(0, side) === 1);
check("no zoom for a zero-size box", dev.developScale(10, 0) === 1);
const zoom = dev.developScale(dev.developBlur(0, side), side);
check("zoom pushes the blur fringe out of the box (2.4 radii over the side)", near(zoom, 1 + (side * 0.035 * 2.4) / side), `got ${zoom}`);

// --- progress across a job's phases (what the real engine reports; the stub gateway replays it) ----
const sample = (status, step, totalSteps) => ({ status, step, totalSteps });
let state = dev.DEVELOP_IDLE;
const feed = (jobKey, s) => { state = dev.advanceDevelop(state, jobKey, s); return state.progress; };

check("idle: no job, no progress", dev.advanceDevelop(dev.DEVELOP_IDLE, null, null) === dev.DEVELOP_IDLE);
check("a job with no sample yet starts at 0", feed("a", null) === 0);
check("Prompt+ tokens do not move the curve (200/768)", feed("a", sample("enhancing", 200, 768)) === 0);
check("loading layers do not move the curve (7/24)", feed("a", sample("loading", 7, 24)) === 0);
check("loading all layers does not either (24/24)", feed("a", sample("loading", 24, 24)) === 0);
check("denoising 2/8 = 0.25", near(feed("a", sample("denoising", 2, 8)), 0.25));
check("denoising 6/8 = 0.75", near(feed("a", sample("denoising", 6, 8)), 0.75));
check("a second pass restarting at 1/3 does not rewind", near(feed("a", sample("denoising", 1, 3)), 0.75));
check("second pass 3/3 finishes the curve (1)", near(feed("a", sample("denoising", 3, 3)), 1));
check("decoding tiles (2/9) hold the finished picture", near(feed("a", sample("decoding_vae", 2, 9)), 1));
check("a late loading event cannot rewind either", near(feed("a", sample("loading", 1, 24)), 1));

const idleState = state;
check("same sample again returns the same state object (no render loop)", dev.advanceDevelop(state, "a", sample("decoding_vae", 9, 9)) === idleState);
check("a new job restarts from 0", feed("b", sample("loading", 3, 24)) === 0);
check("the new job develops from its own steps", near(feed("b", sample("denoising", 1, 4)), 0.25));
check("a zero total is ignored", near(feed("b", sample("denoising", 5, 0)), 0.25));
check("overshoot clamps at 1", near(feed("b", sample("denoising", 9, 4)), 1));
check("the job ending resets to idle", dev.advanceDevelop(state, null, null) === dev.DEVELOP_IDLE);

// A whole real-looking job, step by step: the develop blur must never come back up.
{
  const phases = [
    ...Array.from({ length: 12 }, (_, i) => sample("enhancing", (i + 1) * 20, 768)),
    ...Array.from({ length: 24 }, (_, i) => sample("loading", i + 1, 24)),
    ...Array.from({ length: 8 }, (_, i) => sample("denoising", i + 1, 8)),
    ...Array.from({ length: 3 }, (_, i) => sample("denoising", i + 1, 3)),
    ...Array.from({ length: 9 }, (_, i) => sample("decoding_vae", i + 1, 9)),
  ];
  let s = dev.DEVELOP_IDLE;
  let last = Infinity;
  let rose = false;
  for (const p of phases) {
    s = dev.advanceDevelop(s, "job", p);
    const b = dev.developBlur(s.progress, side);
    if (b > last + 1e-12) rose = true;
    last = b;
  }
  check("blur over a Prompt+ rewrite, a 24-layer load, 8+3 steps and 9 decode tiles never rises", !rose);
  check("and ends fully sharp", last === 0);
}

check("item progress: a step ahead is applied", dev.isFurtherAlong({ step: 2, totalSteps: 8 }, { step: 3, totalSteps: 8 }));
check("item progress: the same step is applied", dev.isFurtherAlong({ step: 3, totalSteps: 8 }, { step: 3, totalSteps: 8 }));
check("item progress: a restarted second pass (1/3 after 8/8) is refused", !dev.isFurtherAlong({ step: 8, totalSteps: 8 }, { step: 1, totalSteps: 3 }));
check("item progress: second pass catching up (3/3 after 8/8) is applied", dev.isFurtherAlong({ step: 8, totalSteps: 8 }, { step: 3, totalSteps: 3 }));
check("item progress: a fresh item (no step yet) always takes the first sample", dev.isFurtherAlong({ totalSteps: 8 }, { step: 1, totalSteps: 8 }));
check("item progress: unknown total takes the sample", dev.isFurtherAlong({}, { step: 1, totalSteps: 8 }));

check("counter: loading reads 'Loading 7/24'", dev.counterLabel("loading", 7, 24) === "Loading 7/24");
check("counter: denoising reads 'Step 3/8'", dev.counterLabel("denoising", 3, 8) === "Step 3/8");
check("counter: decoding reads 'Decoding 2/9'", dev.counterLabel("decoding_vae", 2, 9) === "Decoding 2/9");
check("counter: no total yet reads just the phase", dev.counterLabel("loading", 0, 0) === "Loading");
check("counter: Prompt+ reads 'Writing prompt', not a token fraction that stops short",
  dev.counterLabel("enhancing", 190, 768) === "Writing prompt" && dev.counterLabel("enhancing", 0, 0) === "Writing prompt");

// --- job features: the terminal event's result.features, as the engine bridge writes it --------------
const wire = {
  prompt_enhancer_applied: true, rgba_applied: true, prompt_used: "  A long rewrite.  ",
  prompt_enhancer_seconds: 12.1, notes: [],
};
const parsed = jf.parseJobFeatures(wire);
check("features: the wire object maps field for field (prompt trimmed)",
  parsed && parsed.promptEnhancerApplied === true && parsed.rgbaApplied === true
    && parsed.promptUsed === "A long rewrite." && parsed.notes.length === 0, JSON.stringify(parsed));
check("features: nothing reported (a clip, a failed job) is null",
  jf.parseJobFeatures(undefined) === null && jf.parseJobFeatures(null) === null && jf.parseJobFeatures("x") === null);
const skipped = jf.parseJobFeatures({
  prompt_enhancer_applied: false, rgba_applied: false,
  notes: ["Prompt+ could not run (the language model could not be loaded); the original prompt was used", "", 7, null],
});
check("features: a skipped Prompt+ keeps its reason, drops empty and non-text notes",
  skipped && skipped.promptUsed === null && skipped.notes.length === 1 && skipped.notes[0].startsWith("Prompt+ could not run"),
  JSON.stringify(skipped));
check("features: a blank rewrite is no rewrite", jf.parseJobFeatures({ prompt_used: "   " }).promptUsed === null);
check("features: missing fields read as not applied, no notes",
  (() => { const f = jf.parseJobFeatures({}); return !f.promptEnhancerApplied && !f.rgbaApplied && f.notes.length === 0; })());
check("chip: no notes, no chip", jf.noticeLabel(true, "text", []) === null && jf.noticeLabel(false, undefined, undefined) === null);
check("chip: Prompt+ asked for and not written reads 'Prompt+ skipped'",
  jf.noticeLabel(true, undefined, ["Prompt+ could not run (x); the original prompt was used"]) === "Prompt+ skipped");
check("chip: any other note reads 'Note'",
  jf.noticeLabel(false, undefined, ["RGBA is not available for wan22 yet; the output is opaque"]) === "Note"
    && jf.noticeLabel(true, "A rewrite.", ["RGBA is not available"]) === "Note");

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
