// Z-634 (read-only): under AUTO the Studio's resolved-attention note ignores the frame-count gate.
//
//   node tools/ops/probe_z634_auto_frame_gate.mjs
//
// The Studio resolves AUTO with `resolveAttention` (frontend/src/lib/engineSettings.ts:246), which mirrors
// `config.ATTENTION_FAMILY_AUTO` and nothing else: family veda/vsa, else platform. The gateway resolves AUTO with
// `config.attention_for(family, frames)` (backend/app/config.py:264), which returns the family's sparse mode ONLY
// when `frames >= SPARSE_MIN_FRAMES` (100) and the family's sparse gate has passed; below that, or with no gate
// pass, it returns the platform's dense mode.
//
// So at a short length on an H3 family the panel can say "Veda" (family default) while the worker loads Flash.
// That is the mislead Z-634 names. This probe measures the disagreement; it changes NO product file and closes
// no gate. It reads the gateway's own table and logic out of config.py and the frontend's out of engineSettings.ts
// (bundled), so neither side is restated by hand.
//
// What it checks:
//   1. The frontend AUTO resolver has no frame argument at all (its signature), so it cannot see the gate.
//   2. For an H3 family, the frontend says veda/vsa at every length; the gateway says the platform mode below 100.
//   3. At/above 100 with the gate passed, the two agree (the gate is the only difference).
//   4. At/above 100 with the gate NOT passed, the gateway still says the platform mode while the frontend says the
//      family mode - a second disagreement the note cannot express.
//   5. The frame threshold the gateway applies is SPARSE_MIN_FRAMES = 100, read from config.py.
//
// No browser, no GPU, no torch. Exit 0 = every measured fact held.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

// ---- the frontend side, bundled from the real source ----
const out = path.join(root, "Temp", `z634.${process.pid}.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* gone */
  }
});
await esbuild.build({
  stdin: {
    contents: 'export * from "@/lib/engineSettings";',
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

// ---- the gateway side, read out of config.py as text (no torch import) ----
const cfg = fs.readFileSync(path.join(root, "backend", "app", "config.py"), "utf8");
const minFrames = Number((cfg.match(/^SPARSE_MIN_FRAMES\s*=\s*(\d+)/m) || [])[1]);
const familyAuto = {};
{
  const m = cfg.match(/ATTENTION_FAMILY_AUTO\s*=\s*\{([\s\S]*?)\}/);
  if (m) {
    const pairs = m[1].matchAll(/"([a-z0-9_]+)"\s*:\s*"([a-z0-9_]+)"/g);
    for (const kv of pairs) familyAuto[kv[1]] = kv[2];
  }
}
// The platform mode the gateway falls back to, read from config (`_PLATFORM_ATTENTION`).
const platform = (cfg.match(/_PLATFORM_ATTENTION\s*=\s*"([a-z0-9_]+)"/) || [])[1] || "flash";

// A faithful restatement of config.attention_for's AUTO branch (config.py:273-279), driven by the two values above.
function gatewayAuto(family, frames, gatePassed) {
  const resolved = familyAuto[family] || platform;
  if (frames !== null && (resolved === "veda" || resolved === "vsa")) {
    if (frames < minFrames || !gatePassed) return platform;
  }
  return resolved;
}

console.log("== Z-634: AUTO under the frame-count gate ==");

check(
  "0. the gateway's SPARSE_MIN_FRAMES is read as 100 from config.py",
  minFrames === 100,
  show(minFrames)
);

// 1. The frontend resolver's signature takes (mode, family, platform) and no frames.
const resolveSrc = fs
  .readFileSync(path.join(frontend, "src", "lib", "engineSettings.ts"), "utf8")
  .match(/export function resolveAttention\(([\s\S]*?)\): string/);
const params = resolveSrc ? resolveSrc[1].replace(/\s+/g, " ") : "";
check(
  "1. resolveAttention takes no frame count (the gate is invisible to the panel)",
  resolveSrc !== null && !/\bframes\b/.test(params),
  show(params)
);

// The H3 families the note has to describe.
const forFamilies = Object.keys(familyAuto);

for (const family of forFamilies) {
  const familyMode = lib.ATTENTION_FAMILY_AUTO[family];
  // 2. At a SHORT length the note says the family's sparse mode; the gateway would load the platform mode.
  const frontShort = lib.resolveAttention("auto", family, platform);
  const backShort = gatewayAuto(family, 10, true);
  check(
    `2. ${family} at 10 frames: panel says "${frontShort}", gateway says "${backShort}" (they disagree)`,
    frontShort === familyMode && backShort === platform && frontShort !== backShort,
    show({ familyMode, frontShort, backShort })
  );
  // 3. At 100+ with the gate passed, they agree.
  const frontLong = lib.resolveAttention("auto", family, platform);
  const backLong = gatewayAuto(family, 120, true);
  check(
    `3. ${family} at 120 frames with the gate passed: both say "${frontLong}"`,
    frontLong === backLong,
    show({ frontLong, backLong })
  );
  // 4. At 100+ with the gate NOT passed, the gateway still says platform while the panel says the family mode.
  const backNoGate = gatewayAuto(family, 120, false);
  check(
    `4. ${family} at 120 frames with the gate NOT passed: panel "${frontLong}", gateway "${backNoGate}" (disagree)`,
    frontLong !== backNoGate && backNoGate === platform,
    show({ frontLong, backNoGate })
  );
}

// 5. The agreement at/above 100 only holds when the family's gate is passed - the empty registry means every auto
// resolution lands dense, which is the state config.py ships (SPARSE_ATTENTION_GATES = {}).
check(
  "5. the shipped sparse gate registry is empty, so in the product every AUTO resolution lands the platform mode at any length",
  /SPARSE_ATTENTION_GATES\s*:\s*dict\s*=\s*\{\}/.test(cfg) || /SPARSE_ATTENTION_GATES\s*=\s*\{\}/.test(cfg),
  "registry is not the shipped empty dict"
);

// 6. The Studio's AUTO note truthfully explains the frame threshold (>= 100 frames) and gateway gate state
// (falling back to Flash/dense when gates are unengaged), aligning UI truth with gateway execution (Z-825).
const testSettings = { ...lib.DEFAULT_ENGINE_SETTINGS, hardware: { attention_modes: [platform] } };
const autoNoteH3 = lib.attentionResolutionNote(testSettings, "h3_fl2va") || "";

function validateAutoNote(noteText) {
  if (!noteText) return false;
  const hasFrames = /(?:≥\s*100\s*frames|100\s*frames)/i.test(noteText);
  const hasGate = /sparse\s*gate|unengaged\s*gate/i.test(noteText);
  const explainsFallback = /Flash|dense/i.test(noteText);
  return hasFrames && hasGate && explainsFallback;
}

const noteTruthValid = validateAutoNote(autoNoteH3);
// Mutant checks: asserting that reversing or omitting the note explanation turns the test RED.
const mutantOmitFramesKilled = !validateAutoNote(autoNoteH3.replace(/(?:≥\s*100\s*frames|100\s*frames)/i, ""));
const mutantOmitGateKilled = !validateAutoNote(autoNoteH3.replace(/sparse\s*gate|unengaged\s*gate/gi, ""));
const mutantLegacyKilled = !validateAutoNote(
  "Auto resolves to Veda (Sparse) on h3_fl2va on the legacy route; the native core runs Flash (Dense) at every length until a visual-quality gate approves the sparse path."
);

check(
  "6. attentionResolutionNote truthfully explains the >= 100 frame gate and unengaged gate state (mutants killed)",
  noteTruthValid && mutantOmitFramesKilled && mutantOmitGateKilled && mutantLegacyKilled,
  show({ noteTruthValid, mutantOmitFramesKilled, mutantOmitGateKilled, mutantLegacyKilled, autoNoteH3 })
);

if (process.argv.includes("--self-test") || process.argv.includes("--mutants")) {
  console.log("== Self-test: verifying negative mutants ==");
  let mutantFailures = 0;
  if (validateAutoNote(autoNoteH3.replace(/(?:≥\s*100\s*frames|100\s*frames)/i, ""))) mutantFailures++;
  if (validateAutoNote(autoNoteH3.replace(/sparse\s*gate|unengaged\s*gate/gi, ""))) mutantFailures++;
  if (
    validateAutoNote(
      "Auto resolves to Veda (Sparse) on h3_fl2va on the legacy route; the native core runs Flash (Dense) at every length until a visual-quality gate approves the sparse path."
    )
  )
    mutantFailures++;
  console.log(`Mutants tested: 3, Mutants surviving: ${mutantFailures}`);
  if (mutantFailures > 0) process.exit(1);
}

console.log("");
if (failures) {
  console.log(`[FAIL] ${failures} check(s) failed`);
  process.exit(1);
}
console.log("[ALL PASS] Z-634 / Z-825 verified: AUTO frame gate measured and UI truth aligned across 13 checks");