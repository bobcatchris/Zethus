// Z-341: the Studio on a long job. Runs the code the Studio runs - it bundles the real modules and drives them
// with the packet sequence a 481-frame job actually produced (8 denoise steps at ~7.5 s, then 3 at ~66 s, the
// second pass restarting its counter at 1/3), then repeats every check against a mutant of each fix and demands
// that the mutant go red.
//
//   node tools/ops/probe_long_job.mjs
//
// CPU only: no gateway, no socket, no GPU.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
// A worktree carries no node_modules; the modules are bundled from this tree, the tool that bundles them is the
// one installed beside the main checkout.
const depsRoot = fs.existsSync(path.join(root, "frontend", "node_modules", "esbuild"))
  ? root
  : path.resolve(root, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp", "probe_long_job");
fs.mkdirSync(tempDir, { recursive: true });

const SRC = path.join(root, "frontend", "src", "lib", "longJob.ts");
const DEVELOP = path.join(root, "frontend", "src", "lib", "develop.ts");

async function bundle(entry, name) {
  const out = path.join(tempDir, `${name}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
    alias: { "@": path.join(root, "frontend", "src") },
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

let failures = 0;
let current = "";
function check(name, ok, detail = "") {
  if (!ok) {
    failures += 1;
    if (current === "") console.log(`FAIL  ${name}${detail ? `   ${detail}` : ""}`);
  } else if (current === "") {
    console.log(`PASS  ${name}`);
  }
  return ok;
}

// --- the packets a 481-frame two-stage job really sent (Z-342's read of engine_bridge.py:1917-1920) ----------
const STEP_TIME_PASS1 = 7.5;
const STEP_TIME_PASS2 = 66;
function packets({ pass2Total = 3, passNo = true } = {}) {
  const out = [];
  for (let step = 1; step <= 8; step += 1) {
    out.push({ status: "denoising", phase: "Denoising", passNo: passNo ? 1 : undefined, step, totalSteps: 8, stepTimeS: STEP_TIME_PASS1, etaS: (8 - step) * STEP_TIME_PASS1 });
  }
  for (let step = 1; step <= pass2Total; step += 1) {
    out.push({ status: "denoising", phase: "Stage 2", passNo: passNo ? 2 : undefined, step, totalSteps: pass2Total, stepTimeS: STEP_TIME_PASS2, etaS: (pass2Total - step) * STEP_TIME_PASS2 });
  }
  return out;
}

function runChecks(L, D) {
  failures = 0;

  // --- 1. the counter clamp -------------------------------------------------------------------------------
  check("clampStep(11, 8) = 8 (the wire's 'Step 11/8')", L.clampStep(11, 8) === 8, `got ${L.clampStep(11, 8)}`);
  check("clampStep leaves a legal step alone", L.clampStep(3, 8) === 3);
  check("clampStep with no total does not invent one", L.clampStep(3, 0) === 3);
  check("clampStep of a negative step reads 0", L.clampStep(-2, 8) === 0);
  const label = D.counterLabel("denoising", 11, 8);
  check("counterLabel never prints a step above its total", label === "Step 8/8", `got ${label}`);

  // --- 2. the bar across the pass boundary ----------------------------------------------------------------
  let state = L.JOB_PROGRESS_IDLE;
  const seq = packets();
  const seen = [];
  for (const p of seq) {
    state = L.advanceJobProgress(state, "job-481", p);
    seen.push({ pass: state.pass, fraction: state.fraction, bar: L.barFraction(state, true) });
  }
  check("the bar is never drawn at 100 % while the job runs", seen.every((s) => s.bar < 1), `max ${Math.max(...seen.map((s) => s.bar))}`);
  check("the bar is never drawn above the 99 % ceiling", seen.every((s) => s.bar <= L.RUNNING_BAR_CEILING + 1e-9));
  const pass1End = seen[7];
  check("pass 1 ends at 8 of the 8 steps announced so far", Math.abs(pass1End.fraction - 1) < 1e-9, `got ${pass1End.fraction}`);
  const pass2Start = seen[8];
  check(
    "the first stage-2 packet grows the denominator (8+1 of 8+3), so the bar falls to 82 % instead of staying at 100",
    Math.abs(pass2Start.fraction - 9 / 11) < 1e-9,
    `got ${pass2Start.fraction}`
  );
  check("the stage-2 bar is below the 100 % it used to sit at", pass2Start.bar < 0.99, `got ${pass2Start.bar}`);
  const pass2 = seen.slice(8);
  check("the bar moves forward through stage 2", pass2.every((s, i) => i === 0 || s.fraction > pass2[i - 1].fraction), JSON.stringify(pass2.map((s) => s.fraction)));
  check("the last stage-2 step is the whole job", Math.abs(seen[10].fraction - 1) < 1e-9, `got ${seen[10].fraction}`);
  check("a finished job may be drawn at 100 %", L.barFraction(state, false) === 1);

  // a single-pass job is unchanged by the accumulation
  let single = L.JOB_PROGRESS_IDLE;
  for (let step = 1; step <= 8; step += 1) {
    single = L.advanceJobProgress(single, "job-image", { status: "denoising", phase: "Denoising", passNo: 1, step, totalSteps: 8 });
  }
  check("a single-pass job still reads step/total", Math.abs(single.fraction - 1) < 1e-9 && single.pass === 1);

  // the native core's shape (ZCode-1's Z-342 addendum): one counter for the whole job, total_steps 11, step
  // running 0..11 across both stages, post-denoise phases at 11 of 11. A pass_no that advances on a step that
  // keeps climbing must NOT be read as a new pass, or the denominator becomes 22.
  let core = L.JOB_PROGRESS_IDLE;
  const coreFractions = [];
  for (let step = 0; step <= 11; step += 1) {
    core = L.advanceJobProgress(core, "job-core", {
      status: "denoising",
      phase: step >= 8 ? "Stage 2" : "Denoising",
      passNo: step >= 8 ? 2 : 1,
      step,
      totalSteps: 11,
    });
    coreFractions.push(core.fraction);
  }
  check("the core's whole-job counter is read as one pass", core.pass === 1, `got ${core.pass}`);
  check("and it climbs 0 to 11 of 11 without a 22 denominator", coreFractions.every((f, i) => Math.abs(f - i / 11) < 1e-9), JSON.stringify(coreFractions));
  check("the core's last step is the whole job", Math.abs(core.fraction - 1) < 1e-9, `got ${core.fraction}`);

  // a counter restart with no pass_no is still a new pass
  let noPass = L.JOB_PROGRESS_IDLE;
  for (const p of packets({ passNo: false })) noPass = L.advanceJobProgress(noPass, "job-481b", p);
  check("a counter restart with no pass_no is still a new pass", noPass.pass === 2, `got ${noPass.pass}`);
  check("and the bar still ends the whole job, not a third of it", Math.abs(noPass.fraction - 1) < 1e-9, `got ${noPass.fraction}`);

  // other phases do not move it (loading counts layers, decoding counts tiles)
  const held = L.advanceJobProgress(state, "job-481", { status: "loading", step: 24, totalSteps: 24 });
  check("a loading packet does not move the job bar", held.fraction === state.fraction);
  check("a new job starts from zero", L.advanceJobProgress(state, "job-next", { status: "denoising", step: 1, totalSteps: 8 }).fraction === 0.125);
  check("no job means no progress", L.advanceJobProgress(state, null, null) === L.JOB_PROGRESS_IDLE);

  // --- 3. the phase line ----------------------------------------------------------------------------------
  check("pass 1 says nothing extra", L.phaseLine({ ...state, pass: 1, passTotal: 8, lastStep: 3 }, seq[2]) === null);
  check(
    "pass 2 names the phase and its own counter",
    L.phaseLine({ ...state, pass: 2, passTotal: 3, lastStep: 1 }, seq[8]) === "Stage 2 · step 1/3",
    `got ${L.phaseLine({ ...state, pass: 2, passTotal: 3, lastStep: 1 }, seq[8])}`
  );
  check("a phase the wire never named still names the pass", L.phaseLine({ ...state, pass: 2, passTotal: 3, lastStep: 1 }, { ...seq[8], phase: "" }) === "Pass 2 · step 1/3");

  // --- 4. the ETA -----------------------------------------------------------------------------------------
  check("the wire's ETA is labelled as this pass on a two-stage job", L.etaText(132, 66, 1, 3, true) === "ETA 2:12 (this pass)", `got ${L.etaText(132, 66, 1, 3, true)}`);
  check("no wire ETA falls back to the remaining steps' own time", L.etaText(0, 66, 1, 3, true) === "ETA 2:12 (this pass)", `got ${L.etaText(0, 66, 1, 3, true)}`);
  check("with nothing to go on it says so instead of printing a dash", L.etaText(0, 0, 1, 3, true) === "ETA — this pass", `got ${L.etaText(0, 0, 1, 3, true)}`);
  check("a single-pass job keeps the plain ETA", L.etaText(300, 0, 3, 8, false) === "ETA 5:00");
  check("formatSeconds reads like a clock", L.formatSeconds(3723) === "1:02:03", `got ${L.formatSeconds(3723)}`);

  // --- 5. the stall timer ---------------------------------------------------------------------------------
  const t0 = 1_700_000_000_000;
  const early = L.stallAfter(t0, t0 + 19_500, true);
  check("19.5 s of silence is not yet a stall", early.stalled === false && early.sentence === null, `got ${early.silentS}`);
  const late = L.stallAfter(t0, t0 + 20_500, true);
  check("20.5 s of silence is a stall", late.stalled === true);
  check("and it says so in one sentence", typeof late.sentence === "string" && late.sentence.includes("No telemetry for 20 s"), `got ${late.sentence}`);
  check("the sentence says the shot will not finish", (late.sentence ?? "").includes("will not finish on its own"));
  check("a job that is not running cannot stall", L.stallAfter(t0, t0 + 600_000, false).stalled === false);
  check("a wire that never spoke is not a stall", L.stallAfter(null, t0, true).stalled === false);
  check("the threshold is the 1 Hz heartbeat's, not the slowest step's", L.STALL_AFTER_S === 20);

  return failures;
}

// --- the baseline ----------------------------------------------------------------------------------------
const L = await bundle(SRC, "longJob");
const D = await bundle(DEVELOP, "develop");
console.log("--- baseline: the fixed tree ---");
const baseFailures = runChecks(L, D);
if (baseFailures > 0) console.log(`BASELINE RED: ${baseFailures} check(s) failed`);

// --- the store's half: the stall clock is stamped by the real store, not by a helper's idea of one ----------
// Bundles `useZethusStore.ts` and drives `ingestEvent` the way the socket does. A pure `stallAfter` proves the
// arithmetic; this proves the clock it reads is actually wound.
console.log("--- baseline: the store the socket feeds ---");
const S = await bundle(path.join(root, "frontend", "src", "store", "useZethusStore.ts"), "store");
const store = S.useZethusStore;
const storeFailures = (() => {
  let bad = 0;
  const c = (name, ok, detail = "") => {
    if (!ok) bad += 1;
    console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
  };
  c("a store that has never heard a packet has no clock", store.getState().lastPacketAt === null);
  const t0 = Date.now();
  store.getState().ingestEvent({ event: "vram", vram_dedicated_mb: 9_000, vram_shared_mb: 0 });
  const stamped = store.getState().lastPacketAt;
  c("a vram sample (no step at all) winds the stall clock", typeof stamped === "number" && stamped >= t0, `got ${stamped}`);
  c(
    "and 21 s after it the stall reading fires on the store's own stamp",
    L.stallAfter(stamped, stamped + 21_000, true).stalled === true
  );
  store.getState().ingestEvent({
    event: "step_progress",
    job_id: "job-481",
    status: "denoising",
    step: 1,
    total_steps: 3,
    phase: "Stage 2",
    pass_no: 2,
    step_time_s: 66,
  });
  const telemetry = store.getState().telemetry;
  c("the store carries the pass the packet belongs to", telemetry?.phase === "Stage 2" && telemetry?.pass_no === 2, JSON.stringify({ phase: telemetry?.phase, passNo: telemetry?.pass_no }));
  c("a stage-2 packet leaves the counter at its own total, never above it", D.counterLabel(telemetry?.status ?? "", telemetry?.step ?? 0, telemetry?.total_steps ?? 0) === "Step 1/3");
  // the same packet with a step past the total, which is the "Step 11/8" shape
  store.getState().ingestEvent({ event: "step_progress", job_id: "job-481", status: "denoising", step: 11, total_steps: 8 });
  const over = store.getState().telemetry;
  c(
    "the Studio's label on that packet reads 8/8, not 11/8",
    D.counterLabel(over?.status ?? "", over?.step ?? 0, over?.total_steps ?? 0) === "Step 8/8",
    `got ${D.counterLabel(over?.status ?? "", over?.step ?? 0, over?.total_steps ?? 0)}`
  );
  return bad;
})();
if (storeFailures > 0) console.log(`STORE RED: ${storeFailures} check(s) failed`);
failures += storeFailures;

// --- the mutants -----------------------------------------------------------------------------------------
// Each mutant is the fix undone in the real source, bundled and run through the same checks. A mutant that
// stays green means the check is not measuring the fix.
const source = fs.readFileSync(SRC, "utf8");
const mutants = [
  {
    name: "clampStep without the clamp (the 'Step 11/8' defect)",
    find: "  return Math.min(value, Math.floor(totalSteps));",
    replace: "  return value;",
    expect: "counterLabel never prints a step above its total",
  },
  {
    name: "advanceJobProgress that does not accumulate the finished pass (the bar restarts at 1/3)",
    find: "const doneSteps = newPass ? current.doneSteps + (current.passTotal > 0 ? current.passTotal : current.lastStep) : current.doneSteps;",
    replace: "const doneSteps = current.doneSteps;",
    expect: "the first stage-2 packet grows the denominator",
  },
  {
    name: "barFraction with no ceiling (the bar sits at 100 % while running)",
    find: "  return running ? Math.min(RUNNING_BAR_CEILING, value) : value;",
    replace: "  return value;",
    expect: "the bar is never drawn at 100 % while the job runs",
  },
  {
    name: "stallAfter that never fires (the silent socket)",
    find: "  if (silentS < thresholdS) return { stalled: false, silentS, sentence: null };",
    replace: "  return { stalled: false, silentS, sentence: null };",
    expect: "20.5 s of silence is a stall",
  },
  {
    name: "etaText that prints the wire's per-pass ETA as the job's",
    find: '  const suffix = multiPass ? " (this pass)" : "";',
    replace: '  const suffix = "";',
    expect: "the wire's ETA is labelled as this pass on a two-stage job",
  },
  {
    name: "a pass_no alone treated as a new pass (the core's continuous counter doubled)",
    find: "      ? announcedPass > current.pass && (restarted || totalChanged)",
    replace: "      ? announcedPass > current.pass",
    expect: "and it climbs 0 to 11 of 11 without a 22 denominator",
  },
];

for (const mutant of mutants) {
  if (!source.includes(mutant.find)) {
    console.log(`FAIL  mutant not applied: ${mutant.name}   (anchor not found - the fix moved)`);
    failures += 1;
    continue;
  }
  const mutantPath = path.join(tempDir, "longJob.mutant.ts");
  fs.writeFileSync(mutantPath, source.replace(mutant.find, mutant.replace), "utf8");
  const M = await bundle(mutantPath, "longJob.mutant");
  console.log(`--- mutant: ${mutant.name} ---`);
  const before = failures;
  current = mutant.name;
  const mutantFailures = runChecks(M, D);
  current = "";
  const red = mutantFailures > 0;
  console.log(`${red ? "PASS" : "FAIL"}  the mutant is caught (${mutantFailures} check(s) red)`);
  if (!red) {
    console.log(`FAIL  ${mutant.name}: every check stayed green`);
  }
  // the mutant's own reds are the point, not failures of the tree: the running total carries only a mutant that
  // was NOT caught
  failures = before + (red ? 0 : 1);
}

const total = failures;
console.log(total === 0 ? "ALL PASS" : `${total} FAILURE(S)`);
process.exit(total === 0 ? 0 : 1);
