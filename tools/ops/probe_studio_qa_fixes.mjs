// CPU-only probe for the 2026-11-22 browser QA findings NW-3/NW-4/NW-5 (Z-844):
//   frontend/src/lib/seedInput.ts        the seed field's parse: a value outside 0..2^31-1 clamps
//                                        INTO the range and names the value it clamped from, so the
//                                        row can say it (NW-5: "-5" used to become 0 in silence)
//   frontend/src/components/inspector/InspectorDeck.tsx
//                                        the seed row shows the clamp sentence; an empty prompt is
//                                        refused in words - the hint line and the button's tooltip
//                                        both say "Type a prompt first" (NW-4/S-5)
//   frontend/src/components/inspector/PresetManager.tsx
//                                        onSave catches what it calls: a save that throws leaves a
//                                        sentence, never a silent no-op (NW-3/S-4)
//
//   node tools/ops/probe_studio_qa_fixes.mjs

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
// A worktree checkout has no node_modules; resolve the dependency from a tree that has one (Z-331).
function dependencyDir() {
  const local = path.join(root, "frontend");
  if (fs.existsSync(path.join(local, "node_modules", "esbuild"))) return local;
  try {
    const { execFileSync } = require("node:child_process");
    const common = execFileSync("git", ["rev-parse", "--git-common-dir"], { cwd: path.join(root, "tools", "ops"), encoding: "utf8" }).trim();
    let dir = path.resolve(path.join(root, "tools", "ops"), common);
    for (let i = 0; i < 6; i += 1) {
      if (fs.existsSync(path.join(dir, "frontend", "node_modules", "esbuild"))) return path.join(dir, "frontend");
      dir = path.dirname(dir);
    }
  } catch { /* fall through to the local tree */ }
  return local;
}
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = createRequire(path.join(dependencyDir(), "package.json"))("esbuild");

const tempDir = path.join(root, "Temp", "probe_studio_qa_fixes");
fs.mkdirSync(tempDir, { recursive: true });

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  ok ? (passes += 1) : (failures += 1);
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}

async function importSeedInput() {
  const out = path.join(tempDir, "seedInput.mjs");
  esbuild.buildSync({
    entryPoints: [path.join(frontend, "src", "lib", "seedInput.ts")],
    bundle: true,
    format: "esm",
    platform: "node",
    outfile: out,
    logLevel: "silent",
  });
  return import(pathToFileURL(out));
}

async function main() {
  // ---- NW-5: the seed parse and its sentence (the library the field reads) ----
  const seed = await importSeedInput();
  const cases = [
    ["", { value: null, clampedFrom: null }, "a cleared field is a random seed"],
    ["42", { value: 42, clampedFrom: null }, "a legal seed passes through"],
    ["0", { value: 0, clampedFrom: null }, "zero is a seed, not a clamp"],
    ["-5", { value: 0, clampedFrom: -5 }, "a negative seed clamps to 0 and says so"],
    ["-1", { value: 0, clampedFrom: -1 }, "minus one clamps too"],
    ["2147483647", { value: 2147483647, clampedFrom: null }, "the ceiling itself is legal"],
    ["3000000000", { value: 2147483647, clampedFrom: 3000000000 }, "an overlong seed clamps to the ceiling"],
  ];
  for (const [raw, want, why] of cases) {
    const got = seed.parseSeedInput(raw);
    check(`NW-5  parseSeedInput(${JSON.stringify(raw)}) - ${why}`,
          got.value === want.value && got.clampedFrom === want.clampedFrom,
          `got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
  }
  check("NW-5  the clamp sentence names both numbers",
        seed.seedClampSentence(-5) === "Seeds run 0 to 2,147,483,647: -5 was clamped to 0.",
        seed.seedClampSentence(-5) ?? "(null)");
  check("NW-5  a clean edit has no sentence", seed.seedClampSentence(null) === null);

  // ---- NW-4/S-5: the empty prompt is refused in words ----
  const deck = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");
  check("NW-4  the seed row parses through lib/seedInput",
        deck.includes("parseSeedInput(e.target.value)") && deck.includes("seedClampSentence(parsed.clampedFrom)"),
        "the seed field must go through the shared parse, not its own Math.max");
  check("NW-4  the clamp sentence is rendered on the row", deck.includes("{seedClampNote !== null && ("),
        "a clamp no one can read is the finding again");
  check("NW-4  an empty prompt is refused in the hint line",
        deck.includes('emptyPrompt\n      ? "Type a prompt first"') || deck.includes('"Type a prompt first"'),
        "the hint above the button must say why nothing will run");
  check("NW-4  an empty prompt is refused in the button's tooltip",
        deck.includes("Type a prompt first - an empty prompt starts nothing"));

  // ---- NW-3/S-4: a Save that throws is a sentence, never a silent no-op ----
  const panel = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "PresetManager.tsx"), "utf8");
  const onSave = panel.slice(panel.indexOf("const onSave"), panel.indexOf("const onExport"));
  check("NW-3  onSave wraps its save in a try", onSave.includes("try {") && onSave.includes("save(name, current)"));
  check("NW-3  a thrown failure becomes the panel's error text",
        onSave.includes("catch (failure)") && onSave.includes("The preset could not be saved."),
        "an uncaught throw is exactly the silent no-op the sweep saw");

  // ---- S-2: Escape closes the hardware diagnostics flyout ----
  const pill = fs.readFileSync(path.join(frontend, "src", "components", "hud", "HardwareStatusPill.tsx"), "utf8");
  check("S-2   Escape closes the diagnostics flyout",
        pill.includes('e.key === "Escape"') && pill.includes("setIsOpen(false)"),
        "outside click only: a keyboard could not dismiss it");

  console.log(failures === 0 ? "ALL PASSED" : `${failures} FAILED`);
  return failures === 0 ? 0 : 1;
}

process.exit(await main());
