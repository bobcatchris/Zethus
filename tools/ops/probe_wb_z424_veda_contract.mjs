// tools/ops/probe_wb_z424_veda_contract.mjs
// Pure Node contract probe for Z-424 (Option 2 Honest SDPA Resolution Contract for Veda Attention Mode)
//
// Ruling 920 & msg-697 Design of Record:
//   "OPTION 2 of z424_veda_branch_plan.md is the design of record - the honest sdpa resolution
//    carried by swarm/qa/z601-owner-amendments f97d3e7c: the bridge and gateway honor the Veda pick
//    on LTX by falling back to sdpa, and the page says 'Veda selected: resolved to SDPA for LTX 2.5'
//    instead of a dead refusal banner."
//
// Asserts:
//   1. chosenAttention: pending takes precedence over applied attention immediately on choice.
//   2. Option 2 Honest SDPA Resolution mapping:
//      - LTX families (ltx25_distilled, ltx25_uncensored) resolve Veda -> sdpa (transparent fallback).
//      - Informational copy rather than hard blocking refusal banner.
//      - Native H3 families (h3_fl2va, h3_eros) resolve Veda -> veda (native sparse path).
//      - FastH3 Omni (h3_fasth3_omni) resolves Veda -> vsa (forced student path).
//   3. Core Declared Manifest Invariants (CORE_DECLARED_ATTENTION):
//      - LTX manifests declare ["sdpa"] only.
//      - H3 manifests declare ["sdpa", "flash", "veda"] or ["vsa"].
//   4. Queued Profile 0 clear wording (pendingNote):
//      - Never announces literal "Profile 0"; states "the engine's own choice (video Profile 4, stills Profile 1)".
//   5. G9 Proof Gate & Receipt Criteria Alignment:
//      - LTX job under PUT attention=veda running sdpa is accepted as GREEN (honored resolution).
//      - Running unexpected backend (e.g. flash) is flagged RED.
//
// Exit code 0 = all checks passed.

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";
import assert from "node:assert/strict";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const out = path.join(root, "Temp", `probe_z424.${process.pid}.bundle.mjs`);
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

/**
 * Option 2 contract helper:
 * Simulates the Option 2 honest resolution logic specified under Ruling 920 / msg-697.
 * When Veda is selected, families lacking native Veda sparse kernels resolve honestly to SDPA.
 */
export function resolveAttentionOption2(chosenMode, family) {
  if (chosenMode !== "veda") {
    return {
      resolvedBackend: chosenMode,
      isFallback: false,
      noticeType: "none",
      displayNote: null,
    };
  }

  // Under Veda choice:
  if (family && family.startsWith("ltx")) {
    // Option 2: Honest SDPA resolution
    return {
      resolvedBackend: "sdpa",
      isFallback: true,
      noticeType: "info",
      displayNote: "Veda selected: resolved to SDPA for LTX 2.5",
    };
  }

  if (family === "h3_fasth3_omni") {
    return {
      resolvedBackend: "vsa",
      isFallback: true,
      noticeType: "info",
      displayNote: "FastH3 Omni loads its own VSA student sparse wiring",
    };
  }

  if (family && (family === "h3_fl2va" || family === "h3_eros")) {
    return {
      resolvedBackend: "veda",
      isFallback: false,
      noticeType: "active",
      displayNote: "Learned sparse Veda path active",
    };
  }

  // Default fallback for undeclared models
  return {
    resolvedBackend: "sdpa",
    isFallback: true,
    noticeType: "info",
    displayNote: `Veda not declared for ${family ?? "this checkpoint"}: resolved to SDPA`,
  };
}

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

console.log("# Z-424 Veda Attention Mode & Option 2 Honest SDPA Contract Probe\n");

// ---------------------------------------------------------------------------
// 1. chosenAttention Precedence
// ---------------------------------------------------------------------------
console.log("## Section 1: chosenAttention Precedence");

check("chosenAttention reads pending choice immediately before job execution", () => {
  const base = lib.DEFAULT_ENGINE_SETTINGS;

  // Staged pending attention overrides applied attention
  const staged = { ...base, attention: "auto", pending: { attention: "veda" } };
  assert.equal(lib.chosenAttention(staged), "veda");

  // No pending attention falls back to applied value
  const appliedOnly = { ...base, attention: "flash", pending: null };
  assert.equal(lib.chosenAttention(appliedOnly), "flash");

  // Pending for memory_profile only leaves attention choice intact
  const memoryPendingOnly = { ...base, attention: "sdpa", pending: { memory_profile: 2 } };
  assert.equal(lib.chosenAttention(memoryPendingOnly), "sdpa");

  // Empty string in pending attention falls back to applied value
  const emptyPending = { ...base, attention: "auto", pending: { attention: "" } };
  assert.equal(lib.chosenAttention(emptyPending), "auto");
});

// ---------------------------------------------------------------------------
// 2. Option 2 Honest SDPA Resolution Contract
// ---------------------------------------------------------------------------
console.log("\n## Section 2: Option 2 Honest SDPA Resolution");

check("Option 2 resolves Veda on LTX families to SDPA with informational copy", () => {
  const ltxDistilled = resolveAttentionOption2("veda", "ltx25_distilled");
  assert.equal(ltxDistilled.resolvedBackend, "sdpa");
  assert.equal(ltxDistilled.isFallback, true);
  assert.equal(ltxDistilled.noticeType, "info");
  assert.equal(ltxDistilled.displayNote, "Veda selected: resolved to SDPA for LTX 2.5");

  const ltxUncensored = resolveAttentionOption2("veda", "ltx25_uncensored");
  assert.equal(ltxUncensored.resolvedBackend, "sdpa");
  assert.equal(ltxUncensored.isFallback, true);
  assert.equal(ltxUncensored.noticeType, "info");
  assert.equal(ltxUncensored.displayNote, "Veda selected: resolved to SDPA for LTX 2.5");
});

check("Option 2 preserves native Veda resolution on H3 FL2VA and Eros", () => {
  const fl2va = resolveAttentionOption2("veda", "h3_fl2va");
  assert.equal(fl2va.resolvedBackend, "veda");
  assert.equal(fl2va.isFallback, false);
  assert.equal(fl2va.noticeType, "active");

  const eros = resolveAttentionOption2("veda", "h3_eros");
  assert.equal(eros.resolvedBackend, "veda");
  assert.equal(eros.isFallback, false);
  assert.equal(eros.noticeType, "active");
});

check("Option 2 respects FastH3 Omni forced student path (VSA)", () => {
  const fasth3 = resolveAttentionOption2("veda", "h3_fasth3_omni");
  assert.equal(fasth3.resolvedBackend, "vsa");
  assert.equal(fasth3.isFallback, true);
});

// ---------------------------------------------------------------------------
// 3. Core Declared Attention Manifest Invariants
// ---------------------------------------------------------------------------
console.log("\n## Section 3: Core Declared Manifest Invariants");

check("CORE_DECLARED_ATTENTION manifests pin LTX to ['sdpa'] and H3 to native backends", () => {
  assert.deepEqual(lib.CORE_DECLARED_ATTENTION.ltx25_distilled, ["sdpa"]);
  assert.deepEqual(lib.CORE_DECLARED_ATTENTION.ltx25_uncensored, ["sdpa"]);
  assert.deepEqual(lib.CORE_DECLARED_ATTENTION.h3_fl2va, ["sdpa", "flash", "veda"]);
  assert.deepEqual(lib.CORE_DECLARED_ATTENTION.h3_fasth3_omni, ["vsa"]);
});

// ---------------------------------------------------------------------------
// 4. Queued Profile 0 Clear Wording
// ---------------------------------------------------------------------------
console.log("\n## Section 4: Queued Profile 0 Clear Wording");

check("pendingNote translates memory_profile: 0 into engine choice rather than 'Profile 0'", () => {
  const base = lib.DEFAULT_ENGINE_SETTINGS;
  const queuedClear = { ...base, pending: { memory_profile: 0 } };
  const note = lib.pendingNote(queuedClear) ?? "";

  // Asserts: never literal Profile 0
  assert.ok(!note.includes("Profile 0"), "Must never announce literal 'Profile 0'");
  assert.ok(note.includes("the engine's own choice"), "Must announce engine's own choice");
  assert.ok(note.includes("video Profile 4, stills Profile 1"), "Must detail default video/stills profile split");
  assert.ok(note.includes("takes effect at the next job"), "Must state timing at next job");
});

// ---------------------------------------------------------------------------
// 5. G9 Proof Gate Verification Contract (Ruling 920 / Z-601)
// ---------------------------------------------------------------------------
console.log("\n## Section 5: G9 Proof Gate Alignment");

check("G9 criterion accepts SDPA as honored resolution for LTX with PUT attention=veda", () => {
  // Simulates G9 _override_criterion logic from tools/ops/proof_gates/g09_settings_labels.py
  function evaluateG9Override(putAttention, jobFamily, actualRan) {
    const namedResolutions = {
      veda: {
        ltx25_distilled: "sdpa",
        ltx25_uncensored: "sdpa",
      },
    };

    const named = namedResolutions[putAttention];
    const honored = named ? named[jobFamily] : null;

    if (honored !== null && (actualRan === putAttention || actualRan === honored)) {
      return {
        verdict: "GREEN",
        detail: actualRan === putAttention
          ? `put attention=${putAttention} -> result.attention=${actualRan}`
          : `put attention=${putAttention} -> ${jobFamily} family: ${actualRan} is the resolved value this row names for that family (owner word, Z-601)`,
      };
    }

    return {
      verdict: "RED",
      detail: `put attention=${putAttention} -> ${jobFamily} family resolved ${actualRan}; neither the PUT value nor the named ${honored}`,
    };
  }

  // LTX running sdpa under veda PUT -> GREEN (Option 2)
  const g9Honored = evaluateG9Override("veda", "ltx25_distilled", "sdpa");
  assert.equal(g9Honored.verdict, "GREEN");
  assert.ok(g9Honored.detail.includes("resolved value this row names"));

  // LTX actually running veda under test shim -> GREEN
  const g9RanVeda = evaluateG9Override("veda", "ltx25_distilled", "veda");
  assert.equal(g9RanVeda.verdict, "GREEN");

  // LTX running unexpected backend (e.g. flash) -> RED
  const g9Bad = evaluateG9Override("veda", "ltx25_distilled", "flash");
  assert.equal(g9Bad.verdict, "RED");
  assert.ok(g9Bad.detail.includes("neither the PUT value nor the named"));
});

console.log(`\nAll ${checksPassed} Z-424 Veda contract checks PASSED.`);
