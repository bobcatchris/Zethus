// CPU-only probe for Z-043's decision module (BOARD Z-043; promoted from the owner's round-9 directive):
//   frontend/src/lib/reattach.ts   how a page load decides what became of a render it interrupted
//   frontend/src/lib/sessions.ts   the note that marks a shot as page-interrupted (INTERRUPTED_NOTE)
//
// No browser, no gateway: the real modules are bundled with esbuild and driven from node. The browser
// scenarios (a real shot, the socket, the stage) live in the author's scratch harness and screenshots; this
// probe pins the decision table so a change to reattach.ts cannot quietly regress it.
//
//   node tools/ops/probe_reattach.mjs
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `reattachProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

globalThis.localStorage = {
  getItem: () => null,
  setItem: () => {},
  removeItem: () => {},
};

await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/reattach";',
      'export { INTERRUPTED_NOTE, NEVER_STARTED_NOTE } from "@/lib/sessions";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: {
    "import.meta.env.DEV": "false",
    "import.meta.env.VITE_ZETHUS_MOCK": '""',
  },
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
const { jobStateOf, isInterrupted, interruptedShots, planReattach, INTERRUPTED_NOTE } = m;

let passes = 0;
let failures = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);

const shot = (over = {}) => ({
  id: over.id ?? "shot-a",
  type: "image",
  url: "",
  thumbnailUrl: "",
  prompt: "a lighthouse in fog",
  seed: 1,
  aspectRatio: "16:9",
  status: "error",
  failure: INTERRUPTED_NOTE,
  jobId: "zethus_job_1",
  ...over,
});
// Z-300's fourth state: the plan now takes what each read ANSWERED, not a nullable pair, because "the gateway
// answered that there is nothing" and "the gateway did not answer" are different facts. Every case in this probe
// is an answered one, so a null argument is the gateway answering "none" - the unanswered case lives in
// probe_catalogue_degraded.mjs, where a real stalling socket can produce it.
const gateway = (activeJobId = null, job = null) => ({
  active: activeJobId === null ? { kind: "none" } : { kind: "job", jobId: activeJobId },
  record: job === null ? { kind: "none" } : { kind: "record", record: job },
});

// ---- job records: status, then event, then unknown ---------------------------------------------------------
check("a job record reads its status (running/queued/started)", jobStateOf({ status: "running" }) === "running"
  && jobStateOf({ status: "QUEUED" }) === "running" && jobStateOf({ status: "started" }) === "running");
check("a terminal status reads completed/cancelled/failed/rejected", jobStateOf({ status: "completed" }) === "completed"
  && jobStateOf({ status: "done" }) === "completed" && jobStateOf({ status: "cancelled" }) === "cancelled"
  && jobStateOf({ status: "failed" }) === "failed" && jobStateOf({ status: "rejected" }) === "rejected");
check("without a status, the last event decides", jobStateOf({ event: "job_started" }) === "running"
  && jobStateOf({ event: "step_progress" }) === "running" && jobStateOf({ event: "job_completed" }) === "completed"
  && jobStateOf({ event: "job_cancelled" }) === "cancelled" && jobStateOf({ event: "job_failed" }) === "failed"
  && jobStateOf({ event: "job_rejected" }) === "rejected");
check("no record, an empty record or an unknown word is 'unknown'",
  jobStateOf(null) === "unknown" && jobStateOf(undefined) === "unknown" && jobStateOf({}) === "unknown"
  && jobStateOf({ status: "mystery" }) === "unknown");
check("an unknown status falls back to the event, not to a guess",
  jobStateOf({ status: "mystery", event: "job_completed" }) === "completed");

// ---- what counts as a shot the page left behind ------------------------------------------------------------
check("a page-interrupted shot with a job id is re-attachable",
  isInterrupted(shot()) === true);
check("a real failure is not (different note)", isInterrupted(shot({ failure: "the engine ran out of VRAM" })) === false);
check("a shot with no job id is not (stored before job ids existed)", isInterrupted(shot({ jobId: undefined })) === false
  && isInterrupted(shot({ jobId: "" })) === false);
check("only an error status is a candidate", isInterrupted(shot({ status: "completed" })) === false
  && isInterrupted(shot({ status: "generating" })) === false);
check("interruptedShots keeps exactly the candidates", (() => {
  const items = [shot({ id: "a" }), shot({ id: "b", failure: "real failure" }), shot({ id: "c", jobId: undefined })];
  return interruptedShots(items).map((i) => i.id).join(",") === "a";
})());

// ---- the plan: record first, active_job_id as the fallback -------------------------------------------------
let plan = planReattach(shot(), gateway(null, { status: "running" }));
check("a record that says running resumes the shot", plan.action === "resume"
  && plan.patch.status === "generating" && plan.patch.failure === undefined && plan.jobId === "zethus_job_1",
  show(plan));
check("...and the note says where that came from", plan.note.includes("job record") && plan.note.includes("re-attached"), plan.note);

plan = planReattach(shot(), gateway("zethus_job_1", null));
check("with no record, active_job_id for this job resumes it", plan.action === "resume" && plan.note.includes("active_job_id"), show(plan));

// A record whose status this build has no word for is not an answer about the job: the lock still is one (Z-300).
plan = planReattach(shot(), gateway("zethus_job_1", { status: "mystery" }));
check("a record in a status this build does not know yields to the lock: the job is running",
  plan.action === "resume" && plan.note.includes("active_job_id"), show(plan));
plan = planReattach(shot(), gateway(null, { status: "mystery" }));
check("...and with no lock to fall back on it leaves the shot and says the status is unknown to this build",
  plan.action === "leave" && Object.keys(plan.patch).length === 0 && plan.note.includes("does not know"), show(plan));

plan = planReattach(shot(), gateway("zethus_job_1", { status: "running" }));
check("the record decides when both agree", plan.action === "resume" && plan.note.includes("job record"), plan.note);

plan = planReattach(shot(), gateway("zethus_job_1", { status: "failed", error: "the engine ran out of VRAM" }));
check("the record wins over a stale active_job_id (failed, not resumed)", plan.action === "fail"
  && plan.patch.failure === "the engine ran out of VRAM", show(plan));

plan = planReattach(shot({ jobId: "zethus_job_1" }), gateway("zethus_job_OTHER", null));
check("active_job_id for a different job is not a match", plan.action === "leave" && plan.patch.status === undefined, show(plan));

plan = planReattach(shot(), gateway(null, { status: "completed", image_url: "/outputs/videos/lighthouse.png", codec: "png", result: { width: 1376, height: 768 } }));
check("a job that finished while away completes with its still", plan.action === "complete"
  && plan.patch.status === "completed" && plan.patch.url === "/outputs/videos/lighthouse.png"
  && plan.patch.type === "image" && plan.patch.width === 1376 && plan.patch.height === 768
  && plan.patch.failure === undefined, show(plan));

plan = planReattach(shot(), gateway(null, { status: "completed", result: { video_url: "/outputs/videos/clip.mp4", width: 832, height: 480 } }));
check("a completed clip keeps its video type and shape", plan.action === "complete"
  && plan.patch.type === undefined && plan.patch.url === "/outputs/videos/clip.mp4"
  && plan.patch.width === 832 && plan.patch.height === 480, show(plan));

plan = planReattach(shot(), gateway(null, { status: "completed" }));
check("a completed record with no file leaves the shot alone", plan.action === "leave" && plan.patch.status === undefined
  && plan.note.includes("no file"), show(plan));

plan = planReattach(shot(), gateway(null, { status: "cancelled" }));
check("a stopped job reads as stopped", plan.action === "cancel" && plan.patch.status === "cancelled"
  && plan.patch.failure === undefined, show(plan));

plan = planReattach(shot(), gateway(null, { status: "failed" }));
check("a failure with no words falls back to a plain line", plan.action === "fail" && plan.patch.failure === "The render failed.", show(plan));

plan = planReattach(shot(), gateway(null, { status: "rejected" }));
check("a rejected job says the gateway refused it", plan.action === "fail" && plan.patch.failure === "The gateway refused this job.", show(plan));

plan = planReattach(shot(), gateway(null, { status: "rejected", reason: "a job is already running" }));
check("a rejection reason from the gateway is preferred", plan.action === "fail" && plan.patch.failure === "a job is already running", show(plan));

plan = planReattach(shot(), gateway(null, null));
check("an unreachable gateway and an unknown job leave the shot exactly as found",
  plan.action === "leave" && Object.keys(plan.patch).length === 0 && plan.note.includes("no record"), show(plan));

plan = planReattach(shot({ status: "completed" }), gateway("zethus_job_1", { status: "running" }));
check("a shot that is not interrupted is left alone, whatever the gateway says", plan.action === "leave"
  && plan.note.includes("not a shot the page left behind"), show(plan));

check("every plan carries the shot id and job id, even when it leaves", (() => {
  const p = planReattach(shot({ id: "x", jobId: "j" }), gateway(null, null));
  return p.itemId === "x" && p.jobId === "j";
})());

console.log(`\n${passes} PASS / ${failures} FAIL`);
if (failures > 0) process.exitCode = 1;
