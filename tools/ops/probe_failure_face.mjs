// CPU-only probe for Z-307 and Z-310: what a stopped or refused shot says to the person who asked for it.
//
//   node tools/ops/probe_failure_face.mjs
//
// Two defects, one face:
//
//   * Z-310 - `postJob` wrote the gateway's 409 `detail` to `failure`, the caller set `status: "error"`, and the
//     stage printed it under **"Render failed"** although nothing was rendered and nothing failed.
//   * Z-307 - a job the runtime spill guard stopped arrived as a plain `job_cancelled` with no reason and no code
//     (`backend/app/engine/worker.py`), so the shot settled as a cancel: it kept spinning, and a later load told
//     the person *they* had stopped a render the machine stopped for them.
//
// What this measures, and against what:
//
//   * BEHAVIOUR - the real `lib/failureFace.ts` and `lib/guardStop.ts`, bundled from source with esbuild, called
//     directly. The ordinary face is compared against the stage's own literals from before this change, so
//     "every other failure is unchanged" is a string equality, not a promise.
//   * PINS - four source pins for the wiring that cannot be driven without a browser (gateway's 409 tag, the
//     stage's use of the face, the store recording the guard's reason, App applying it by job id). These are
//     text pins and are labelled as such in their own check names; they prove the call is present, not that it
//     runs.
//   * MUTANTS - each mapping removed in a temporary copy of the module, and the probe requires the checks it
//     guards to go RED. A green that cannot discriminate reads as evidence, so every mutant is executed here.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/.
import path from "node:path";
import fs from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND
  ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND)
  : path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const scratch = path.join(root, "Temp", `probeFailureFace.${process.pid}`);
fs.mkdirSync(scratch, { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(scratch, { recursive: true, force: true });
  } catch {
    /* already gone */
  }
});

async function bundle(entry) {
  const out = path.join(scratch, `${path.basename(entry, ".ts")}.${Math.random().toString(36).slice(2)}.mjs`);
  await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    platform: "node",
    outfile: out,
    logLevel: "silent",
  });
  return import(pathToFileURL(out).href);
}

const face = await bundle(path.join(frontend, "src", "lib", "failureFace.ts"));
const guard = await bundle(path.join(frontend, "src", "lib", "guardStop.ts"));

const readSrc = (rel) => fs.readFileSync(path.join(frontend, "src", rel), "utf8");

// The stage's own words before this change (Stage.tsx, the `status === "error"` branch). Copied here as the
// reference, so a rewording of the ordinary face fails this probe instead of quietly passing.
const BEFORE = {
  render: "The engine rejected this shot. Adjust the prompt and regenerate.",
  upscale:
    "The engine could not enlarge this shot. It may already be as large as the upscaler goes. Regenerate repeats the upscale.",
  inpaint: "The engine could not redraw the painted area. Regenerate tries it again.",
};

let failures = 0;
function check(name, ok, extra) {
  if (ok) {
    console.log(`ok   ${name}`);
  } else {
    failures += 1;
    console.log(`FAIL ${name}${extra ? ` - ${extra}` : ""}`);
  }
}

/** The behavioural checks, as a list of [name, ok] so a mutant can be run through exactly the same set. */
function faceChecks(m) {
  const busy = m.failureFaceOf({ failureKind: "busy", failure: "a job is already running (job 3f2a)" });
  const busyBare = m.failureFaceOf({ failureKind: "busy" });
  const guardFace = m.failureFaceOf({
    failureKind: "vram_violation",
    failure: "shared GPU memory spill: 812.4 MB (limit 0.0 MB)",
  });
  const guardBare = m.failureFaceOf({ failureKind: "vram_violation" });
  const plain = m.failureFaceOf({ failure: "CUDA out of memory" });
  const plainBare = m.failureFaceOf({});
  const up = m.failureFaceOf({ action: "upscale" });
  const inp = m.failureFaceOf({ action: "inpaint" });
  const unanswered = m.failureFaceOf({
    failureKind: "reattach_unknown",
    failure: "the job record read timed out after 4000 ms. Whether this shot finished is unknown, so nothing here was changed.",
  });

  return [
    ["409 earns the busy kind", m.refusalKindOf(409) === "busy"],
    [
      "422 / 500 / 503 / 400 / 200 earn no kind",
      [422, 500, 503, 400, 200].every((s) => m.refusalKindOf(s) === null),
    ],
    [
      "busy heading is Z-310's sentence, verbatim",
      busy.heading === "Not started: a job is already running",
      busy.heading,
    ],
    ["busy face is neutral, not a failed render", busy.tone === "neutral", busy.tone],
    ["busy keeps the gateway's detail line", busy.detail === "a job is already running (job 3f2a)", String(busy.detail)],
    ["busy with no detail still says what happened", busyBare.heading === "Not started: a job is already running" && busyBare.detail === null],
    [
      "guard heading says it was stopped, not that it failed",
      guardFace.heading === "Stopped to protect the GPU",
      guardFace.heading,
    ],
    ["guard face is neutral", guardFace.tone === "neutral", guardFace.tone],
    [
      "guard sentence names shared GPU memory",
      /shared GPU memory/i.test(guardFace.sentence),
      guardFace.sentence,
    ],
    [
      "guard keeps the worker's reason as detail",
      guardFace.detail === "shared GPU memory spill: 812.4 MB (limit 0.0 MB)",
      String(guardFace.detail),
    ],
    ["guard with no reason keeps its sentence and no detail", guardBare.detail === null && /shared GPU memory/i.test(guardBare.sentence)],
    ["ordinary failure keeps 'Render failed'", plain.heading === "Render failed", plain.heading],
    ["ordinary failure keeps crimson", plain.tone === "crimson", plain.tone],
    ["ordinary failure keeps the gateway's words", plain.sentence === "CUDA out of memory", plain.sentence],
    ["ordinary failure with no words keeps the old sentence", plainBare.sentence === BEFORE.render, plainBare.sentence],
    ["upscale face is unchanged", up.heading === "Upscale failed" && up.sentence === BEFORE.upscale],
    ["repaint face is unchanged", inp.heading === "Repaint failed" && inp.sentence === BEFORE.inpaint],
    ["an unclassified failure carries no detail line", plain.detail === null],
    [
      "an unanswered re-attach keeps Z-300's heading and stays neutral",
      unanswered.heading === "Outcome not confirmed" && unanswered.tone === "neutral",
      unanswered.heading,
    ],
    [
      "an unanswered re-attach keeps the shot's own sentence",
      unanswered.sentence.startsWith("the job record read timed out"),
      unanswered.sentence,
    ],
  ];
}

function guardChecks(m) {
  const event = {
    event: "vram_violation",
    job_id: "job-42",
    reason: "shared GPU memory spill: 812.4 MB (limit 0.0 MB)",
    process: "worker",
  };
  const stop = m.readGuardStop(event);
  const patch = m.guardStopPatch(stop);
  const bare = m.readGuardStop({ event: "vram_violation", job_id: "job-43" });
  return [
    ["the guard event is read with its job id", stop !== null && stop.jobId === "job-42"],
    ["the guard reason is kept verbatim", stop !== null && stop.reason === event.reason],
    ["whose counter breached is kept", stop !== null && stop.process === "worker"],
    ["a plain vram reading is not a guard stop", m.readGuardStop({ ...event, event: "vram" }) === null],
    ["an event with no job id is not attributed", m.readGuardStop({ ...event, job_id: "" }) === null],
    ["a guard stop with no reason is still read", bare !== null && bare.reason === ""],
    [
      "the patch tags the shot vram_violation and keeps the reason",
      patch.failureKind === "vram_violation" && patch.failure === event.reason,
    ],
    [
      "a reasonless guard stop writes no empty failure line",
      m.guardStopPatch(bare).failure === undefined,
    ],
  ];
}

console.log("--- behaviour: the face and the guard's record ---");
for (const [name, ok, extra] of faceChecks(face)) check(name, ok, extra);
for (const [name, ok, extra] of guardChecks(guard)) check(name, ok, extra);

console.log("--- pins: the wiring that needs a browser to run ---");
const gatewaySrc = readSrc(path.join("lib", "gateway.ts"));
const stageSrc = readSrc(path.join("components", "stage", "Stage.tsx"));
const zethusSrc = readSrc(path.join("store", "useZethusStore.ts"));
const appSrc = readSrc("App.tsx");

// Each pin is a predicate so a mutant can be run through the SAME predicate - a pin tested by re-asserting the
// string it just removed proves nothing.
const pinGateway = (src) => /refusalKindOf\(res\.status\)/.test(src) && /failureKind:\s*kind/.test(src);
const pinStage = (src) =>
  /failureFaceOf\(/.test(src) &&
  /\{failureFace\.heading\}/.test(src) &&
  /\{failureFace\.sentence\}/.test(src) &&
  // the wording has one home: the old literals must not linger in the component as a second copy
  !src.includes("The engine rejected this shot");
const pinStore = (src) => /readGuardStop\(raw\)/.test(src) && /set\(\{\s*guardStop\s*\}\)/.test(src);
// Z-314: the guard reaches a job id, and it leaves a shot that is no longer generating alone; the outcome effect completes a
// shot the guard marked and clears the marks with it. Split so each half has its own case and its own mutant.
const pinAppGuard = (src) =>
  /shot\.status === "generating"/.test(src) && /guardStopPatch\(guardStop\)/.test(src);
const pinAppOutcome = (src) =>
  /failureKind === "vram_violation"/.test(src) &&
  /\.\.\.\(item\.failureKind === "vram_violation" \? \{ failure: undefined, failureKind: undefined \} : \{\}\)/.test(src);

check("pin: postJob tags the refusal with refusalKindOf(res.status)", pinGateway(gatewaySrc));
check("pin: the stage renders the face module's heading and sentence, and owns no copy of the wording", pinStage(stageSrc));
check("pin: the store records the guard's reason on vram_violation", pinStore(zethusSrc));
check("pin: the app applies a guard stop to the shot that owns the job, only while it is generating", pinAppGuard(appSrc));
check("pin: a completed job completes the shot the guard marked, and clears its marks", pinAppOutcome(appSrc));

// ---- mutants: each one must turn its checks red, or the probe is decoration ------------------------------
console.log("--- mutants: each mapping removed must go RED ---");

async function mutatedModule(sourceRel, from, to, checks) {
  const original = fs.readFileSync(path.join(frontend, "src", sourceRel), "utf8");
  if (!original.includes(from)) {
    check(`mutant source found in ${sourceRel}`, false, `"${from.slice(0, 40)}" not present`);
    return null;
  }
  const copy = path.join(scratch, `mutant-${path.basename(sourceRel, ".ts")}.ts`);
  fs.writeFileSync(copy, original.replace(from, to), "utf8");
  const mod = await bundle(copy);
  return checks(mod).filter(([, ok]) => !ok).map(([name]) => name);
}

// M1: the busy branch removed - a 409 falls through to "Render failed" again.
const m1 = await mutatedModule(
  path.join("lib", "failureFace.ts"),
  'if (item.failureKind === "busy") {',
  'if (false as boolean) {',
  faceChecks
);
check(
  "mutant: busy mapping removed -> the busy checks go red",
  m1 !== null && m1.includes("busy heading is Z-310's sentence, verbatim") && m1.includes("busy face is neutral, not a failed render"),
  m1 === null ? "mutant not built" : `still green: ${m1.join(", ") || "nothing"}`
);

// M2: the guard face painted crimson - it would read as a failed render again.
const m2 = await mutatedModule(
  path.join("lib", "failureFace.ts"),
  'return { heading: GUARD_HEADING, tone: "neutral", sentence: guardSentence(item.frames), detail };',
  'return { heading: GUARD_HEADING, tone: "crimson", sentence: guardSentence(item.frames), detail };',
  faceChecks
);
check(
  "mutant: guard tone back to crimson -> the neutral check goes red",
  m2 !== null && m2.includes("guard face is neutral"),
  m2 === null ? "mutant not built" : `still green: ${m2.join(", ") || "nothing"}`
);

// M3: the 409 rule dropped - the gateway would tag nothing.
const m3 = await mutatedModule(
  path.join("lib", "failureFace.ts"),
  'return status === 409 ? "busy" : null;',
  "return null;",
  faceChecks
);
check(
  "mutant: the 409 rule dropped -> the status check goes red",
  m3 !== null && m3.includes("409 earns the busy kind"),
  m3 === null ? "mutant not built" : `still green: ${m3.join(", ") || "nothing"}`
);

// M4: any event treated as a guard stop - every cancel would claim the guard did it.
const m4 = await mutatedModule(
  path.join("lib", "guardStop.ts"),
  'if (text(wire.event) !== "vram_violation") return null;',
  "",
  guardChecks
);
check(
  "mutant: the event check dropped -> a plain vram reading becomes a guard stop",
  m4 !== null && m4.includes("a plain vram reading is not a guard stop"),
  m4 === null ? "mutant not built" : `still green: ${m4.join(", ") || "nothing"}`
);

// M5: the stage heading put back as a literal - the stage pin must see it through its own predicate.
const stageMutant = stageSrc.replace("{failureFace.heading}", "Render failed");
check(
  "mutant: heading literal back in the stage -> the stage pin goes red",
  pinStage(stageSrc) && !pinStage(stageMutant),
  "the pin's own predicate no longer discriminates"
);

check(
  "mutant: the generating guard dropped -> the guard pin goes red",
  pinAppGuard(appSrc) && !pinAppGuard(appSrc.replace('if (shot && shot.status === "generating")', "if (shot)")),
  "the pin's own predicate no longer discriminates"
);

// M7: the completion no longer clears the guard's marks - a finished shot would keep "Stopped to protect the GPU".
const outcomeMutant = appSrc.replace(
  '...(item.failureKind === "vram_violation" ? { failure: undefined, failureKind: undefined } : {}),',
  "...{}"
);
check(
  "mutant: the marks not cleared -> the outcome pin goes red",
  pinAppOutcome(appSrc) && !pinAppOutcome(outcomeMutant),
  "the pin's own predicate no longer discriminates"
);

console.log("");
console.log(`${failures} failure${failures === 1 ? "" : "s"}`);
process.exit(failures === 0 ? 0 : 1);
