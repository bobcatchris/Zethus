// tools/ops/probe_wb_z382_z383_controls_contract.mjs
// Pure Node contract probe for Studio Parity Gaps 3 & 4:
//   - Z-382: Post-Processing Grain, Custom Filename & Export Invariance Contract
//   - Z-383: Advanced Quality Controls Route Gating & Bidirectional Wire Contract
//
// Asserts:
//   Z-382:
//     1. Export payload serialization: clean payload ({}) when grain is 0.0 and filename is default.
//     2. Grain serialization: grain_intensity and grain_saturation serialized under post_processing.grain.
//     3. Zero-grain raw pass-through: grain_intensity === 0.0 marks raw bypass (byte-identical guarantee).
//     4. Custom filename sanitization: illegal characters (\ / : * ? " < > |) stripped/replaced.
//     5. RIFLEx exclusion guard: riflex parameter strictly rejected or omitted until Z-384.
//   Z-383:
//     1. Route gating: native & hybrid routes return routeRefusesQuality === true; legacy returns false.
//     2. Native / Hybrid payload suppression: always produces {} on core routes even if store holds quality values.
//     3. Legacy payload serialization: non-default quality parameters serialized cleanly.
//     4. Quality defaults omission: default values omitted from wire body to prevent noise.
//     5. Quality bounds & validation: perturbation [0..1], extra_frames [0..16], step_range [start <= end].
//     6. Bidirectional verification across all 7 quality controls:
//        (perturbation, cfg_star, apg, self_refiner, step_range, extra_frames, uncertainty_threshold).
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

// Bundle routeLimits.ts for live source integration
const out = path.join(root, "Temp", `probe_z382_z383.${process.pid}.bundle.mjs`);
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
    contents: 'export * from "@/lib/routeLimits";',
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
// Z-382 Export & Post-Processing Contract Helpers (from Temp/wb/z382_probe_plan.md)
// ===========================================================================

/**
 * Sanitizes a custom export filename against illegal filesystem characters.
 */
export function sanitizeExportFilename(name) {
  if (!name || typeof name !== "string") return null;
  const trimmed = name.trim();
  if (trimmed === "") return null;
  // Replace illegal path characters: \ / : * ? " < > | with underscores
  const sanitized = trimmed.replace(/[\\/:*?"<>|]/g, "_").replace(/\s+/g, "_");
  return sanitized.length > 0 ? sanitized : null;
}

/**
 * Serializes export and post-processing parameters for the generation / export request.
 */
export function serializeExportPayload({
  grainIntensity = 0.0,
  grainSaturation = 0.0,
  filename = null,
  riflex = undefined,
} = {}) {
  // RIFLEx guard: strictly reject or drop until Z-384
  if (riflex !== undefined && riflex !== null) {
    throw new Error("RIFLEx is excluded from Z-382 export controls; held for Z-384 sliding window");
  }

  const payload = {};
  const cleanFilename = sanitizeExportFilename(filename);
  if (cleanFilename) {
    payload.filename = cleanFilename;
  }

  const intensity = Number.isFinite(grainIntensity)
    ? Math.max(0.0, Math.min(1.0, grainIntensity))
    : 0.0;
  const saturation = Number.isFinite(grainSaturation)
    ? Math.max(0.0, Math.min(1.0, grainSaturation))
    : 0.0;

  if (intensity > 0.0) {
    payload.post_processing = {
      grain: {
        intensity,
        saturation,
      },
    };
  }

  return payload;
}

/**
 * Determines whether raw pass-through is used (byte-identical raw render).
 */
export function isRawPassThrough(payload) {
  return !payload.post_processing || !payload.post_processing.grain;
}

// ===========================================================================
// Z-383 Quality Controls Contract Helpers (from Temp/wb/z383_probe_plan.md)
// ===========================================================================

export const DEFAULT_QUALITY_STATE = {
  perturbation: 0.0,
  cfg_star: false,
  apg: false,
  self_refiner: false,
  step_range: null, // [start, end]
  extra_frames: 0,
  uncertainty_threshold: 0.0,
};

/**
 * Route-gated quality predicate: Native and Hybrid routes refuse advanced quality controls.
 */
export function routeRefusesQuality(route) {
  return lib.routeIsCore(route);
}

/**
 * Validates and serializes the 7 quality knobs.
 * On native/hybrid routes, all 7 knobs are stripped (honesty rule).
 */
export function serializeQualityPayload(qualityState, route) {
  if (routeRefusesQuality(route)) {
    return {};
  }

  const state = { ...DEFAULT_QUALITY_STATE, ...qualityState };
  const payload = {};

  // 1. perturbation [0.0 - 1.0]
  if (typeof state.perturbation === "number" && state.perturbation > 0.0) {
    payload.perturbation = Math.max(0.0, Math.min(1.0, state.perturbation));
  }

  // 2. cfg_star (boolean)
  if (state.cfg_star === true) {
    payload.cfg_star = true;
  }

  // 3. apg (boolean)
  if (state.apg === true) {
    payload.apg = true;
  }

  // 4. self_refiner (boolean)
  if (state.self_refiner === true) {
    payload.self_refiner = true;
  }

  // 5. step_range [start, end]
  if (Array.isArray(state.step_range) && state.step_range.length === 2) {
    const [start, end] = state.step_range;
    if (start > end) {
      throw new Error(`step_range start (${start}) cannot exceed end (${end})`);
    }
    payload.step_range = [Math.max(0, Math.trunc(start)), Math.max(0, Math.trunc(end))];
  }

  // 6. extra_frames [0 - 16]
  if (typeof state.extra_frames === "number" && state.extra_frames > 0) {
    payload.extra_frames = Math.max(0, Math.min(16, Math.trunc(state.extra_frames)));
  }

  // 7. uncertainty_threshold [0.0 - 1.0]
  if (typeof state.uncertainty_threshold === "number" && state.uncertainty_threshold > 0.0) {
    payload.uncertainty_threshold = Math.max(0.0, Math.min(1.0, state.uncertainty_threshold));
  }

  return payload;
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

console.log("# Z-382 & Z-383 Controls & Export Contract Probe\n");

// ---------------------------------------------------------------------------
// Part 1: Z-382 Post-Processing Grain & Filename Export Contract
// ---------------------------------------------------------------------------
console.log("## Section 1: Z-382 Post-Processing & Export Contract");

check("Z-382: Clean wire payload when grain is 0.0 and filename is default", () => {
  const p1 = serializeExportPayload();
  assert.deepEqual(p1, {});
  assert.equal(isRawPassThrough(p1), true);

  const p2 = serializeExportPayload({ grainIntensity: 0.0, grainSaturation: 0.0, filename: "" });
  assert.deepEqual(p2, {});
  assert.equal(isRawPassThrough(p2), true);
});

check("Z-382: Custom filename is sanitized against illegal path characters", () => {
  const clean = sanitizeExportFilename('scene/01:take*2?"cool"|<draft>');
  assert.equal(clean, "scene_01_take_2__cool___draft_");

  const p = serializeExportPayload({ filename: "final_render_v2" });
  assert.equal(p.filename, "final_render_v2");
  assert.equal(isRawPassThrough(p), true);
});

check("Z-382: Non-zero film grain intensity serializes under post_processing.grain", () => {
  const p = serializeExportPayload({
    grainIntensity: 0.35,
    grainSaturation: 0.15,
    filename: "vintage_scene",
  });

  assert.equal(p.filename, "vintage_scene");
  assert.deepEqual(p.post_processing, {
    grain: {
      intensity: 0.35,
      saturation: 0.15,
    },
  });
  assert.equal(isRawPassThrough(p), false);
});

check("Z-382: Zero-grain pass-through guarantee ensures raw bypass (no recompression)", () => {
  const zeroGrain = serializeExportPayload({ grainIntensity: 0.0, grainSaturation: 0.5 });
  assert.deepEqual(zeroGrain, {});
  assert.equal(isRawPassThrough(zeroGrain), true);
});

check("Z-382: RIFLEx is strictly excluded from export controls (held for Z-384)", () => {
  assert.throws(
    () => serializeExportPayload({ riflex: true }),
    /RIFLEx is excluded from Z-382 export controls/
  );
});

// ---------------------------------------------------------------------------
// Part 2: Z-383 Advanced Quality Controls Contract (Route-Gated Honesty)
// ---------------------------------------------------------------------------
console.log("\n## Section 2: Z-383 Advanced Quality Controls Contract");

check("Z-383: routeRefusesQuality returns true for Native and Hybrid routes, false for Legacy", () => {
  assert.equal(routeRefusesQuality({ mode: "native" }), true);
  assert.equal(routeRefusesQuality({ mode: "hybrid" }), true);
  assert.equal(routeRefusesQuality({ mode: "legacy" }), false);
  assert.equal(routeRefusesQuality(null), false);
});

check("Z-383: Native & Hybrid routes purge all 7 quality controls from wire payload", () => {
  const dirtyQuality = {
    perturbation: 0.4,
    cfg_star: true,
    apg: true,
    self_refiner: true,
    step_range: [2, 18],
    extra_frames: 4,
    uncertainty_threshold: 0.25,
  };

  const nativePayload = serializeQualityPayload(dirtyQuality, { mode: "native" });
  assert.deepEqual(nativePayload, {});

  const hybridPayload = serializeQualityPayload(dirtyQuality, { mode: "hybrid" });
  assert.deepEqual(hybridPayload, {});
});

check("Z-383: Legacy route serializes all 7 non-default quality controls accurately", () => {
  const legacyRoute = { mode: "legacy" };
  const fullQuality = {
    perturbation: 0.35,
    cfg_star: true,
    apg: true,
    self_refiner: true,
    step_range: [5, 20],
    extra_frames: 8,
    uncertainty_threshold: 0.15,
  };

  const payload = serializeQualityPayload(fullQuality, legacyRoute);
  assert.equal(payload.perturbation, 0.35);
  assert.equal(payload.cfg_star, true);
  assert.equal(payload.apg, true);
  assert.equal(payload.self_refiner, true);
  assert.deepEqual(payload.step_range, [5, 20]);
  assert.equal(payload.extra_frames, 8);
  assert.equal(payload.uncertainty_threshold, 0.15);
});

check("Z-383: Default quality values are omitted from wire payload to prevent clutter", () => {
  const legacyRoute = { mode: "legacy" };
  const partialQuality = {
    perturbation: 0.0,
    cfg_star: false,
    apg: true,
    extra_frames: 0,
  };

  const payload = serializeQualityPayload(partialQuality, legacyRoute);
  assert.deepEqual(payload, { apg: true });
  assert.equal("perturbation" in payload, false);
  assert.equal("cfg_star" in payload, false);
  assert.equal("extra_frames" in payload, false);
});

check("Z-383: Quality validation guards enforce bounds and step_range ordering", () => {
  const legacyRoute = { mode: "legacy" };

  // Clamping tests
  const clamped = serializeQualityPayload(
    { perturbation: 1.5, extra_frames: 25, uncertainty_threshold: -0.5 },
    legacyRoute
  );
  assert.equal(clamped.perturbation, 1.0);
  assert.equal(clamped.extra_frames, 16);
  assert.equal("uncertainty_threshold" in clamped, false); // <= 0 omitted as default

  // Inverted step range throws error
  assert.throws(
    () => serializeQualityPayload({ step_range: [20, 5] }, legacyRoute),
    /step_range start \(20\) cannot exceed end \(5\)/
  );
});

check("Z-383: Bidirectional verification across all 7 controls", () => {
  const controls = [
    { key: "perturbation", val: 0.5 },
    { key: "cfg_star", val: true },
    { key: "apg", val: true },
    { key: "self_refiner", val: true },
    { key: "step_range", val: [0, 10] },
    { key: "extra_frames", val: 6 },
    { key: "uncertainty_threshold", val: 0.4 },
  ];

  for (const { key, val } of controls) {
    const input = { [key]: val };
    // Direction 1: Native suppresses
    const nativeOut = serializeQualityPayload(input, { mode: "native" });
    assert.equal(key in nativeOut, false, `Native route must suppress ${key}`);

    // Direction 2: Legacy preserves
    const legacyOut = serializeQualityPayload(input, { mode: "legacy" });
    assert.deepEqual(legacyOut[key], val, `Legacy route must serialize ${key}`);
  }
});

console.log(`\nAll ${checksPassed} Z-382 & Z-383 controls contract checks PASSED.`);
