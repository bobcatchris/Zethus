// Z-387: what the Studio says while a rewrite is in flight, checked as a pure function.
//
// The defect: `POST /api/v1/prompt/enhance` showed a spinner and nothing else for two minutes and then a 504, so a
// cold 9B load was indistinguishable from a hang. The fix is a line that says how long the click has been open.
//
// The checks that matter are the ones about what the line may NOT say:
//   * it never names a gateway bound (the 120 s total becomes an idle timeout plus a ceiling in ZCode-1's design,
//     so a number here is wrong the hour it lands);
//   * it always carries a duration once past the first seconds - a sentence with no number is the spinner again;
//   * the first attempt is told what it is paying for, and a later one is not.
//
//   node tools/ops/probe_enhance_wait.mjs
//
// CPU only: no socket, no gateway, no card.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");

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
  console.error("FAIL: frontend/node_modules/esbuild not found - run pnpm install in frontend/");
  process.exit(1);
}
const depsRoot = path.resolve(esbuildDir, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const SOURCE = path.join(root, "frontend", "src", "lib", "enhanceProgress.ts");
const deckSrc = path.join(root, "frontend", "src", "components", "inspector", "InspectorDeck.tsx");
const tempDir = path.join(root, "Temp", "probe_enhance_wait");
fs.mkdirSync(tempDir, { recursive: true });

let pass = 0;
const failures = [];
function check(name, ok, detail) {
  if (ok) {
    pass += 1;
    console.log(`PASS  ${name}`);
  } else {
    failures.push(`${name}${detail ? ` - ${detail}` : ""}`);
    console.log(`FAIL  ${name}${detail ? ` - ${detail}` : ""}`);
  }
}

async function load(entry, tag) {
  const out = path.join(tempDir, `${tag}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    platform: "node",
    outfile: out,
    logLevel: "silent",
  });
  return import(`${pathToFileURL(out).href}?v=${Date.now()}`);
}

const lib = await load(SOURCE, "real");
const at = (seconds, first = true) => lib.enhanceWaitText(seconds * 1000, first);

// --- the clock ---------------------------------------------------------------
check("under a minute reads in seconds", lib.waitClock(42) === "42 s", lib.waitClock(42));
check("a minute and a half reads 1:30", lib.waitClock(90) === "1:30", lib.waitClock(90));
check("six minutes reads 6:00", lib.waitClock(360) === "6:00", lib.waitClock(360));
check("a negative or zero never reads backwards", lib.waitClock(-5) === "0 s" && lib.waitClock(0) === "0 s", lib.waitClock(-5));

// --- the line, by stage of the wait ------------------------------------------
check("the first second says it is sending, not waiting", /Sending the rewrite/.test(at(0)), at(0));
check("ten seconds names the model and the clock", at(10) === "Waiting on the language model - 10 s.", at(10));
check("twenty-five seconds says still waiting, with the clock", /^Still waiting at 25 s\./.test(at(25)), at(25));
check(
  "the first attempt is told what it is paying for",
  at(25, true).includes(lib.FIRST_USE_NOTE),
  at(25, true)
);
check(
  "a later attempt is not told about a cold load",
  !at(25, false).includes(lib.FIRST_USE_NOTE) && /has not answered yet/.test(at(25, false)),
  at(25, false)
);
check(
  "past a minute the clock is mm:ss, not a growing second count",
  /Still waiting at 1:05\./.test(at(65, false)),
  at(65, false)
);
check(
  "the first attempt at 1:05 keeps the cold-load note",
  at(65, true).includes(lib.FIRST_USE_NOTE),
  at(65, true)
);

// --- what the line may never say ---------------------------------------------
const EVERY = [0, 2.9, 3, 19.9, 20, 45, 59.9, 60, 90, 115, 119, 120, 300, 900];
check(
  "no line ever names the gateway's bound (the bound is the gateway's, and it is changing)",
  EVERY.every((s) => !/120|900|90 s/.test(lib.enhanceWaitText(s * 1000, true))),
  EVERY.map((s) => lib.enhanceWaitText(s * 1000, true)).find((t) => /120|900|90 s/.test(t)) ?? ""
);
check(
  "every line past the first seconds carries a duration",
  EVERY.filter((s) => s >= 3).every((s) => /[0-9]/.test(lib.enhanceWaitText(s * 1000, false))),
  EVERY.filter((s) => s >= 3)
    .map((s) => lib.enhanceWaitText(s * 1000, false))
    .find((t) => !/[0-9]/.test(t)) ?? ""
);
check(
  "no line is empty or a bare word",
  EVERY.every((s) => lib.enhanceWaitText(s * 1000, true).trim().length > 12)
);
check(
  "the line never claims a stage the client cannot see",
  EVERY.every((s) => !/tokens|step [0-9]|encoding/i.test(lib.enhanceWaitText(s * 1000, true)))
);
check(
  "a negative elapsed is treated as zero, not as a wrapped clock",
  at(-30) === lib.enhanceWaitText(0, true),
  at(-30)
);

// --- the first-use warning ----------------------------------------------------
check("the first attempt has a warning", lib.firstUseWarning(true) === lib.FIRST_USE_NOTE);
check("a later attempt has none", lib.firstUseWarning(false) === null);
check(
  "the warning names both costs it is warning about",
  /loads the language model/.test(lib.FIRST_USE_NOTE) && /compiles its kernels/.test(lib.FIRST_USE_NOTE),
  lib.FIRST_USE_NOTE
);
check(
  "the warning promises the second click is quick, which is the measured fact",
  /Later clicks are seconds/.test(lib.FIRST_USE_NOTE),
  lib.FIRST_USE_NOTE
);

// --- the panel actually renders it -------------------------------------------
const deck = fs.readFileSync(deckSrc, "utf8").split(String.fromCharCode(13)).join("");
check(
  "the panel renders the wait line while the call is open",
  /isEnhancingPrompt && \(\s*\n\s*<p[^>]*data-enhance-wait/.test(deck),
  "the wait paragraph moved or lost its marker"
);
check(
  "the panel renders the first-use warning before the first attempt",
  /firstUseWarning\(enhanceFirstAttempt\) !== null/.test(deck),
  "the first-use paragraph moved"
);
check(
  "the clock is cleared when the call ends, so the next click starts at zero",
  /if \(!isEnhancingPrompt\) \{\s*\n\s*setEnhanceElapsedMs\(0\);/.test(deck),
  "the reset branch moved"
);
check(
  "the first attempt is spent in the finally, whatever the call returned",
  /setEnhanceFirstAttempt\(false\)/.test(deck) && /finally \{/.test(deck),
  "the first-attempt flag is not spent"
);

// --- the mutants --------------------------------------------------------------
const MUTANTS = [
  ["the clock keeps counting seconds past a minute", 'if (whole < 60) return `${whole} s`;', 'if (whole < 6000) return `${whole} s`;', "clock"],
  ["the first-use note is never shown", "return firstAttempt ? FIRST_USE_NOTE : null;", "return null;", "first"],
  ["a later attempt still gets the cold-load note", "firstAttempt\n      ? FIRST_USE_NOTE", "true\n      ? FIRST_USE_NOTE", "later"],
];
for (const [name, from, to, kind] of MUTANTS) {
  const source = fs.readFileSync(SOURCE, "utf8").split(String.fromCharCode(13)).join("");
  if (!source.includes(from)) {
    check(`mutant "${name}" applies`, false, "the line it patches is not in the file");
    continue;
  }
  const copy = path.join(tempDir, `mutant_${kind}.ts`);
  fs.writeFileSync(copy, source.replace(from, to), "utf8");
  let mod;
  try {
    mod = await load(copy, `mutant_${kind}`);
  } catch (err) {
    check(`mutant "${name}" bundles`, false, String(err).slice(0, 120));
    continue;
  }
  let caught = false;
  if (kind === "clock") caught = mod.waitClock(90) !== "1:30";
  else if (kind === "first") caught = mod.firstUseWarning(true) !== lib.FIRST_USE_NOTE;
  else caught = !mod.enhanceWaitText(25 * 1000, false).includes(lib.FIRST_USE_NOTE);
  check(`mutant "${name}" reds`, caught, "survived");
}

console.log(`\n${failures.length === 0 ? "ALL PASS" : "FAILURES"} - ${pass}/${pass + failures.length} checks`);
for (const f of failures) console.log(`  ${f}`);
process.exit(failures.length === 0 ? 0 : 1);
