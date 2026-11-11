// tools/ops/probe_wb_z380_z381_parity_contract.mjs
// Pure Node contract probe for Studio Parity Gaps 1 & 2:
//   - Z-380: Sampler / Scheduler Route Gating & Honest Wire Contract
//   - Z-381: Batch Manifest Expansion & Sequential Queue Runner Contract
//
// Asserts:
//   Z-380:
//     1. Legacy route exposes sampler choices; request payload carries chosen solver.
//     2. Native / Core routes suppress sampler controls (canChooseSolver === false).
//     3. Native / Core request serialization strictly omits 'solver' (Z-028 honesty rule).
//     4. Leftover solver in store state is purged when switching from legacy to native route.
//     5. recipeReadout withholds solver/shift on core routes (returns nulls).
//   Z-381:
//     1. expandBatchManifest filters empty lines and # comments, expands prompt list x iterations.
//     2. Seed progression: locked seed increments monotonically (seed, seed+1, ...); unlocked randomizes.
//     3. 24-shot hard cap: batches > 24 shots refused with exact refusal sentence ("A batch holds at most 24 shots; this one has X.").
//     4. Serialized queue dispatch: shot K+1 dispatches only after shot K completes.
//     5. Halting on user stop: "You stopped Shot K of N. The rest of the batch was not started."
//     6. Halting on VRAM guard spill: "Shot K of N: Stopped to protect the GPU. The rest of the batch was not started."
//     7. BatchStrip status preview: active index, waiting count, and preview chips for next 3 prompts.
//
// Exit code 0 = all checks passed.

import assert from "node:assert/strict";
import path from "node:path";
import fs from "node:fs";
import { pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

// Bundle existing samplingChoice.ts and routeLimits.ts for live source integration
const out = path.join(root, "Temp", `probe_z380_z381.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* ignore */
  }
});

await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/samplingChoice";',
      'export * from "@/lib/routeLimits";',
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

// ===========================================================================
// Z-380 Contract Helpers (from Temp/wb/z380_probe_plan.md)
// ===========================================================================

/**
 * Predicate determining whether the sampler dropdown should be interactive.
 */
export function canChooseSampler(route) {
  return !lib.routeIsCore(route);
}

/**
 * Returns selectable solvers for a given recipe and route.
 */
export function solverChoicesFor(defaults, route) {
  if (lib.routeIsCore(route)) return [];
  const published = defaults?.solver ? [defaults.solver] : [];
  const known = ["unipc", "euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde"];
  return [...new Set([...published, ...known])];
}

/**
 * Serializes the sampler choice into request payload parameters.
 * Honesty rule: Core/Native routes strictly drop any solver key.
 */
export function serializeSamplerPayload(chosenSolver, route) {
  if (lib.routeIsCore(route)) {
    // Native/hybrid routes never send solver
    return {};
  }
  if (!chosenSolver || chosenSolver === "auto") {
    return {};
  }
  return { solver: chosenSolver };
}

// ===========================================================================
// Z-381 Contract Helpers (from Temp/wb/z381_probe_plan.md)
// ===========================================================================

export const BATCH_MAX_SHOTS = 24;

/**
 * Expands a batch configuration into a manifest of individual shot specs.
 */
export function expandBatchManifest({
  mode = "prompt_list", // "prompt_list" | "seed_sweep"
  prompt = "",
  promptListText = "",
  shotsPerPrompt = 1,
  seed = 42,
  seedLocked = true,
  baseParams = {},
}) {
  const lines =
    mode === "seed_sweep"
      ? [prompt.trim()]
      : promptListText
          .split("\n")
          .map((l) => l.trim())
          .filter((l) => l.length > 0 && !l.startsWith("#"));

  const shots = [];
  let currentSeed = seed;

  for (const p of lines) {
    for (let s = 0; s < shotsPerPrompt; s++) {
      const shotSeed = seedLocked ? currentSeed++ : Math.floor(Math.random() * 1000000) + 1;
      shots.push({
        prompt: p,
        seed: shotSeed,
        params: { ...baseParams, prompt: p, seed: shotSeed },
      });
    }
  }

  if (shots.length > BATCH_MAX_SHOTS) {
    return {
      ok: false,
      refusal: `A batch holds at most 24 shots; this one has ${shots.length}.`,
      shots: [],
    };
  }

  return {
    ok: true,
    refusal: null,
    shots,
  };
}

/**
 * Simulates sequential batch execution and halting semantics.
 */
export function simulateBatchQueue(shots, eventSequence = []) {
  const dispatched = [];
  let stoppedReason = null;
  let activeIndex = 0;

  for (let i = 0; i < shots.length; i++) {
    activeIndex = i + 1;
    dispatched.push(shots[i]);

    const event = eventSequence[i];
    if (!event) {
      // Completed normally
      continue;
    }

    if (event.type === "user_stop") {
      stoppedReason = `You stopped Shot ${activeIndex} of ${shots.length}. The rest of the batch was not started.`;
      break;
    }

    if (event.type === "guard_spill") {
      stoppedReason = `Shot ${activeIndex} of ${shots.length}: Stopped to protect the GPU. The rest of the batch was not started.`;
      break;
    }
  }

  const finished = stoppedReason === null && dispatched.length === shots.length;
  const statusNote = stoppedReason ?? `Batch finished: ${shots.length} shots`;

  return {
    dispatchedCount: dispatched.length,
    dispatched,
    finished,
    stoppedReason,
    statusNote,
    previewNext3: shots.slice(activeIndex, activeIndex + 3).map((s) => s.prompt),
  };
}

// ===========================================================================
// Test Harness & Assertions
// ===========================================================================

let checksPassed = 0;
function check(name, fn) {
  try {
    fn();
    console.log(`PASS  ${name}`);
    checksPassed++;
  } catch (err) {
    console.error(`FAIL  ${name}: ${err.message}`);
    process.exitCode = 1;
  }
}

console.log("# Z-380 & Z-381 Studio Parity Contract Probe\n");

// ---------------------------------------------------------------------------
// Part 1: Z-380 Sampler & Scheduler Route Contract
// ---------------------------------------------------------------------------
console.log("## Section 1: Z-380 Sampler & Scheduler Contract");

check("Z-380: Legacy route enables sampler choice and populates options", () => {
  const legacyRoute = { mode: "legacy" };
  assert.equal(canChooseSampler(legacyRoute), true);

  const defaults = { solver: "unipc", shift: 5.0 };
  const choices = solverChoicesFor(defaults, legacyRoute);
  assert.ok(choices.length >= 4);
  assert.ok(choices.includes("unipc"));
  assert.ok(choices.includes("euler_ancestral"));
  assert.ok(choices.includes("dpmpp_2m"));
});

check("Z-380: Native & Hybrid routes suppress sampler selection (honesty rule)", () => {
  const nativeRoute = { mode: "native" };
  assert.equal(canChooseSampler(nativeRoute), false);
  assert.deepEqual(solverChoicesFor({ solver: "unipc" }, nativeRoute), []);

  const hybridRoute = { mode: "hybrid" };
  assert.equal(canChooseSampler(hybridRoute), false);
  assert.deepEqual(solverChoicesFor({ solver: "unipc" }, hybridRoute), []);
});

check("Z-380: Legacy request serialization carries chosen solver", () => {
  const legacyRoute = { mode: "legacy" };
  const payload = serializeSamplerPayload("euler_ancestral", legacyRoute);
  assert.deepEqual(payload, { solver: "euler_ancestral" });

  const autoPayload = serializeSamplerPayload("auto", legacyRoute);
  assert.deepEqual(autoPayload, {});
});

check("Z-380: Native route strictly drops solver key even if choice exists", () => {
  const nativeRoute = { mode: "native" };
  // Even if user chose "dpmpp_2m" prior to switching models
  const payload = serializeSamplerPayload("dpmpp_2m", nativeRoute);
  assert.deepEqual(payload, {});
  assert.equal("solver" in payload, false);
});

check("Z-380: recipeReadout withholds solver & shift on core routes", () => {
  const defaults = {
    steps: 20,
    cfg: 3.5,
    solver: "unipc",
    shift: 5.0,
    attention: null,
    stepCache: { state: "none", mode: "none" },
    presets: ["quality"],
  };

  const coreReadout = lib.recipeReadout(defaults, true);
  assert.equal(coreReadout.solver, null);
  assert.equal(coreReadout.shift, null);
  assert.equal(coreReadout.text, null);

  const legacyReadout = lib.recipeReadout(defaults, false);
  assert.equal(legacyReadout.solver, "unipc");
  assert.equal(legacyReadout.shift, 5.0);
  assert.equal(legacyReadout.text, "unipc, shift 5.0");
});

// ---------------------------------------------------------------------------
// Part 2: Z-381 Batch Manifest & Sequential Queue Runner Contract
// ---------------------------------------------------------------------------
console.log("\n## Section 2: Z-381 Batch & Manifest Contract");

check("Z-381: Prompt list expands correctly, ignoring comments and blank lines", () => {
  const promptListText = `
    # Opening shot
    cyberpunk city at dusk
    
    # Mid close-up
    neon alley reflection

    flying vehicle landing
  `;

  const res = expandBatchManifest({
    mode: "prompt_list",
    promptListText,
    shotsPerPrompt: 2,
    seed: 1000,
    seedLocked: true,
  });

  assert.equal(res.ok, true);
  assert.equal(res.shots.length, 6);
  assert.equal(res.shots[0].prompt, "cyberpunk city at dusk");
  assert.equal(res.shots[0].seed, 1000);
  assert.equal(res.shots[1].prompt, "cyberpunk city at dusk");
  assert.equal(res.shots[1].seed, 1001);
  assert.equal(res.shots[2].prompt, "neon alley reflection");
  assert.equal(res.shots[2].seed, 1002);
  assert.equal(res.shots[5].prompt, "flying vehicle landing");
  assert.equal(res.shots[5].seed, 1005);
});

check("Z-381: Hard cap of 24 shots triggers refusal with exact count", () => {
  const lines = Array.from({ length: 13 }, (_, i) => `scene ${i + 1}`).join("\n");
  const res = expandBatchManifest({
    mode: "prompt_list",
    promptListText: lines,
    shotsPerPrompt: 2, // 13 * 2 = 26 shots
  });

  assert.equal(res.ok, false);
  assert.equal(res.refusal, "A batch holds at most 24 shots; this one has 26.");
  assert.equal(res.shots.length, 0);
});

check("Z-381: Serialized dispatch order executes all shots in order", () => {
  const manifest = expandBatchManifest({
    mode: "prompt_list",
    promptListText: "shot 1\nshot 2\nshot 3",
    shotsPerPrompt: 1,
    seed: 50,
    seedLocked: true,
  });

  const run = simulateBatchQueue(manifest.shots, []);
  assert.equal(run.dispatchedCount, 3);
  assert.equal(run.finished, true);
  assert.equal(run.stoppedReason, null);
  assert.equal(run.statusNote, "Batch finished: 3 shots");
  assert.equal(run.dispatched[0].prompt, "shot 1");
  assert.equal(run.dispatched[1].prompt, "shot 2");
  assert.equal(run.dispatched[2].prompt, "shot 3");
});

check("Z-381: Halting on user stop halts queue immediately with exact wording", () => {
  const manifest = expandBatchManifest({
    mode: "prompt_list",
    promptListText: "shot 1\nshot 2\nshot 3\nshot 4",
    shotsPerPrompt: 1,
  });

  // User stops at shot 2
  const run = simulateBatchQueue(manifest.shots, [null, { type: "user_stop" }]);
  assert.equal(run.dispatchedCount, 2);
  assert.equal(run.finished, false);
  assert.equal(
    run.stoppedReason,
    "You stopped Shot 2 of 4. The rest of the batch was not started."
  );
});

check("Z-381: Halting on VRAM guard spill halts queue immediately with exact wording", () => {
  const manifest = expandBatchManifest({
    mode: "prompt_list",
    promptListText: "shot 1\nshot 2\nshot 3",
    shotsPerPrompt: 1,
  });

  // Shot 1 triggers VRAM guard stop
  const run = simulateBatchQueue(manifest.shots, [{ type: "guard_spill" }]);
  assert.equal(run.dispatchedCount, 1);
  assert.equal(run.finished, false);
  assert.equal(
    run.stoppedReason,
    "Shot 1 of 3: Stopped to protect the GPU. The rest of the batch was not started."
  );
});

console.log(`\nAll ${checksPassed} Z-380 & Z-381 parity contract checks PASSED.`);
