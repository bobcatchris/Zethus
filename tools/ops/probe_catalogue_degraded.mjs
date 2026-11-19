// CPU-only probe for Z-292 criterion 6: the Studio shows a degraded state on a hung catalogue instead of
// spinning on it.
//
//   node tools/ops/probe_catalogue_degraded.mjs
//
// The criterion is about a gateway that ACCEPTS the connection and never answers - not one that is away.
// A rejection was always handled (the catalogue set `status: "error"`, health mapped it to `{}`); a hang was
// not, because `fetch` has no timeout and every await on it stayed pending:
//
//   * the catalogue sat at `status: "loading"`, where the panel spins, its own rescan is disabled
//     (`ModelSelector` disables the refresh button while loading) and the RETRY button - which lives in the
//     error branch - is unreachable, so the panel never recovers and never even says what happened;
//   * `readHealth` never returned, so `refreshHealth` never reset the pill: it kept its last claim on a dead
//     gateway, and the 10 s poll stacked one more pending request per tick.
//
// So this probe measures against a REAL stalling socket (an http server that accepts and never writes), not
// against a stubbed fetch: the abort path is the thing under test, and a stub would test my own stub. Only
// the base URL is rewritten, because the store asks for "/api/v1/models" and node needs an origin.
//
// Checks: the read settles inside its bound, the failure is reported as a timeout rather than as an absent
// gateway, the state it lands in is the one whose RETRY is reachable, the pill drops a stale claim, the poll
// does not stack, and a healthy gateway still reads exactly as before (the bound must cost nothing).
//
// Z-300's fourth state (Argon msg-128 section 3) is measured here too, because it needs the same stalling
// socket. Bounding the re-attach reads was not enough: `readActiveJob` returned `null` for both "no job is
// running" and "the gateway never answered", so a hung read told the user their render was gone. The reads now
// answer job / none / unknown, `planReattach` has a fourth state that writes the criterion-6 sentence and marks
// the shot so the next load asks again, and an answered absence still leaves the shot alone.
//
// Required red: map a timeout to `{ kind: "none" }` in `readActiveJob` (gateway.ts) and the unknown checks and
// the unanswered plan checks must go red. A version of this probe that stayed green under that mutant would be
// pinning the defect rather than the fix.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/.
import http from "node:http";
import { createRequire } from "node:module";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND
  ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND)
  : path.join(root, "frontend");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `catalogueDegraded.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

await esbuild.build({
  stdin: {
    contents: [
      'export { useModelStore } from "@/store/useModelStore";',
      'export { useEngineStore } from "@/store/useEngineStore";',
      'export { engineIdentity, resolveEngineKind } from "@/lib/engineKind";',
      'export { readActiveJob, readJobRecord } from "@/lib/gateway";',
      'export { planReattach, isInterrupted } from "@/lib/reattach";',
      'export { INTERRUPTED_NOTE } from "@/lib/sessions";',
      'export { CATALOGUE_TIMEOUT_MS, HEALTH_TIMEOUT_MS, SMALL_READ_TIMEOUT_MS, boundedFetch } from "@/lib/boundedFetch";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: { "import.meta.env.DEV": "false", "import.meta.env.VITE_ZETHUS_MOCK": '""' },
  outfile: out,
  logLevel: "silent",
});

const {
  useModelStore,
  useEngineStore,
  engineIdentity,
  resolveEngineKind,
  CATALOGUE_TIMEOUT_MS,
  HEALTH_TIMEOUT_MS,
  SMALL_READ_TIMEOUT_MS,
  readActiveJob,
  readJobRecord,
  planReattach,
  isInterrupted,
  INTERRUPTED_NOTE,
} = await import(`file://${out.replace(/\\/g, "/")}`);

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}

// --- the stalling endpoint -------------------------------------------------------------------------------
// mode "stall": accept, never write a byte, hold the socket open. mode "answer": serve the gateway's shapes.
const JOB_ID = "probe-job";
// the gateway's own shape (`lib/reattach.ts` JobRecord), not a fixture invented here
const JOB_RECORD = { job_id: JOB_ID, status: "completed", video_url: "/outputs/probe.mp4" };
const HEALTH_BODY = {
  status: "ok",
  active_job_id: JOB_ID,
  native_core: { connected: true, families: ["ltx25"] },
};
let mode = "stall";
// what health serves, and what the job endpoint answers with: the "answered absence" case needs a health body
// with no `active_job_id` and a 404, which is the gateway answering that it has nothing (Z-300)
let servedHealth = HEALTH_BODY;
let jobStatus = 200;
// a slow answer, for the superseded-read check: what a catalogue under load does while the user hits rescan
let delayMs = 0;
let catalogueModelId = "probe-image-checkpoint";
/** Every catalogue answer this server actually served, in order - so a check can prove it discriminated. */
const served = [];
let connections = 0;
const server = http.createServer((req, res) => {
  if (mode === "stall") return; // no write, no end: this is the hang
  if (req.url === "/api/v1/models") {
    // captured at arrival, so a change made while this answer is in flight does not leak into it
    const wait = delayMs;
    const modelId = catalogueModelId;
    const answer = () => {
      served.push(modelId);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          ckpts_dir: "S:/Zethus/ckpts",
          models: [
            {
              model_id: modelId,
              family: "wan_2_2",
              relative_path: "wan_2_2/probe.safetensors",
              quant: "bf16",
              role: "checkpoint",
            },
          ],
        })
      );
    };
    if (wait > 0) setTimeout(answer, wait);
    else answer();
    return;
  }
  // the page's own poll asks for the card too (`?card=1`, owner msg-61); this gateway has no card to give and answers the same body
  if (req.url === "/api/v1/system/health" || req.url === "/api/v1/system/health?card=1") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(servedHealth));
    return;
  }
  if (req.url === `/api/v1/jobs/${JOB_ID}`) {
    if (jobStatus !== 200) {
      res.writeHead(jobStatus);
      res.end();
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(JOB_RECORD));
    return;
  }
  if (req.url === "/api/v1/settings") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ memory_profile: 1, attention: "auto" }));
    return;
  }
  res.writeHead(404);
  res.end();
});
server.on("connection", () => {
  connections += 1;
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const origin = `http://127.0.0.1:${server.address().port}`;

// Only the base is rewritten: the store asks for "/api/v1/..." and node's fetch needs an origin. The request
// itself - socket, headers, abort - is the real one, which is the whole point.
const realFetch = globalThis.fetch;
globalThis.fetch = (input, init) =>
  realFetch(typeof input === "string" && input.startsWith("/") ? origin + input : input, init);

const elapsed = async (fn) => {
  const t0 = Date.now();
  const value = await fn();
  return { value, ms: Date.now() - t0 };
};
const SLACK_MS = 4000; // scheduling, JSON parse, and a busy machine - not a second bound
// Z-376: Pin the expected timeout bounds to literals so mutant inflation or deflation cannot survive (Argon msg-260)
const EXPECTED_CATALOGUE_TIMEOUT_MS = 15_000;
const EXPECTED_HEALTH_TIMEOUT_MS = 4_000;

// --- 1. the catalogue read settles at all, inside its bound ----------------------------------------------
useModelStore.setState({ models: [], status: "idle", error: null, selectedModelId: null });
const catalogue = await elapsed(() => useModelStore.getState().fetchModels());
const cat = useModelStore.getState();

check(
  "a hung catalogue read returns instead of waiting forever",
  catalogue.ms >= EXPECTED_CATALOGUE_TIMEOUT_MS - 250 && catalogue.ms <= EXPECTED_CATALOGUE_TIMEOUT_MS + SLACK_MS,
  `settled after ${catalogue.ms} ms against a ${EXPECTED_CATALOGUE_TIMEOUT_MS} ms bound`
);

// --- 2. it is reported as a timeout, not as an absent gateway --------------------------------------------
// "unreachable" is a different fact, and a different repair: the owner would go and restart a backend that is
// running fine. The sentence has to name the wait.
check(
  "the failure is named as a timeout",
  cat.status === "error" && /did not answer within \d+ s/i.test(cat.error ?? ""),
  `status=${cat.status} error=${JSON.stringify(cat.error)}`
);
check(
  "a timeout is not reported as an unreachable gateway",
  !/unreachable/i.test(cat.error ?? ""),
  `error=${JSON.stringify(cat.error)}`
);

// --- 3. the state it lands in is the one whose way out exists -------------------------------------------
// `loading` is the spinner: the panel's rescan is disabled there and RETRY is only in the error branch. The
// claim is behavioural - not a text pin on the JSX - because the property that matters is which state the
// store leaves the panel in, whatever the panel renders for it.
check(
  "the catalogue leaves the spinner state, so its RETRY is reachable",
  cat.status !== "loading" && cat.status === "error",
  `status=${cat.status}`
);

// --- 4. the pill drops a stale claim when health stops answering ----------------------------------------
// Seed a live claim, then let health hang: the pill must stop asserting it.
const liveClaim = engineIdentity(resolveEngineKind({ native_core: { connected: true } }));
useEngineStore.setState({ engine: liveClaim });
const seeded = useEngineStore.getState().engine;
const health = await elapsed(() => useEngineStore.getState().refreshHealth());
const after = useEngineStore.getState().engine;

check(
  "a health read against a hung gateway settles inside its bound",
  health.ms >= EXPECTED_HEALTH_TIMEOUT_MS - 250 && health.ms <= EXPECTED_HEALTH_TIMEOUT_MS + SLACK_MS,
  `settled after ${health.ms} ms against a ${EXPECTED_HEALTH_TIMEOUT_MS} ms bound`
);
check(
  "the pill stops claiming an engine the gateway no longer confirms",
  seeded.kind !== "unknown" && after.kind === "unknown",
  `before=${seeded.kind} after=${after.kind}`
);

// --- 5. an unanswered read is not an answer (Z-300's fourth state) ---------------------------------------
// `readActiveJob` and `readJobRecord` run at page load, before anything is drawn (Z-043): unbounded, a gateway
// that accepts and never answers is a Studio that never finishes opening. Bounding them was not enough - the
// first version returned `null` for both "no job is running" and "the gateway never answered", so a hung read
// wrote nothing and the shot kept the sentence the closed page had left on it, which reads as a verdict.
// On a stalling socket the reads must say `unknown`, and the plan made from them must not be `leave`.
const stalledActive = await elapsed(() => readActiveJob());
const stalledRecord = await elapsed(() => readJobRecord(JOB_ID));
check(
  "the health read gives up inside its bound",
  stalledActive.ms >= EXPECTED_HEALTH_TIMEOUT_MS - 250 && stalledActive.ms <= EXPECTED_HEALTH_TIMEOUT_MS + SLACK_MS,
  `settled after ${stalledActive.ms} ms against a ${EXPECTED_HEALTH_TIMEOUT_MS} ms bound`
);
check(
  "the record read gives up inside its bound",
  stalledRecord.ms <= SMALL_READ_TIMEOUT_MS + SLACK_MS,
  `settled after ${stalledRecord.ms} ms against a ${SMALL_READ_TIMEOUT_MS} ms bound`
);
check(
  "a hung health read says unknown, not none",
  stalledActive.value.kind === "unknown",
  `kind=${JSON.stringify(stalledActive.value.kind)}`
);
check(
  "a hung record read says unknown, not none",
  stalledRecord.value.kind === "unknown",
  `kind=${JSON.stringify(stalledRecord.value.kind)}`
);
check(
  "the unknown carries the criterion-6 sentence",
  /did not answer within \d+ s/i.test(stalledActive.value.why ?? ""),
  `why=${JSON.stringify(stalledActive.value.why)}`
);

// The shot a closed page leaves behind: failed, the page's own note, and the job id it was waiting for.
const interruptedItem = {
  id: "probe-item",
  status: "error",
  failure: INTERRUPTED_NOTE,
  jobId: JOB_ID,
};
const stalledPlan = planReattach(interruptedItem, {
  active: stalledActive.value,
  record: stalledRecord.value,
});
check(
  "an unanswered re-attach is its own state, not a leave",
  stalledPlan.action === "unanswered",
  `action=${JSON.stringify(stalledPlan.action)} note=${JSON.stringify(stalledPlan.note)}`
);
check(
  "it writes the criterion-6 sentence on the shot",
  /did not answer within \d+ s/i.test(stalledPlan.patch.failure ?? ""),
  `failure=${JSON.stringify(stalledPlan.patch.failure)}`
);
check(
  "and marks the shot so the next page load asks again",
  stalledPlan.patch.failureKind === "reattach_unknown" &&
    isInterrupted({ ...interruptedItem, ...stalledPlan.patch }),
  `failureKind=${JSON.stringify(stalledPlan.patch.failureKind)}`
);
check(
  "it never claims the job is gone and never resumes it",
  !/no record|knows nothing/i.test(stalledPlan.patch.failure ?? "") &&
    stalledPlan.patch.status !== "generating",
  `patch=${JSON.stringify(stalledPlan.patch)}`
);

// --- 6. the poll does not stack pending reads -----------------------------------------------------------
// Five calls in the same tick: one read goes out, the rest are skipped. Before the guard each one opened its
// own socket, so a hung gateway accumulated a request per tick for as long as the tab stayed open.
connections = 0;
await Promise.all(Array.from({ length: 5 }, () => useEngineStore.getState().refreshHealth()));
check(
  "five overlapping health reads open one request, not five",
  connections === 1,
  `${connections} connections for 5 calls`
);

// --- 7. a gateway that answers reads exactly as before ---------------------------------------------------
// The bound must cost nothing on the working path: this is the regression the fix could plausibly cause.
mode = "answer";
useModelStore.setState({ models: [], status: "idle", error: null, selectedModelId: null });
await useModelStore.getState().fetchModels();
const ok = useModelStore.getState();
check(
  "a gateway that answers still fills the catalogue",
  ok.status === "ready" && ok.models.length === 1 && ok.error === null,
  `status=${ok.status} models=${ok.models.length} error=${JSON.stringify(ok.error)}`
);

useEngineStore.setState({ engine: engineIdentity(resolveEngineKind(null)) });
await useEngineStore.getState().refreshHealth();
const healthy = useEngineStore.getState();
// Against the resolver's own answer for the body the server serves, not against my guess at it: the claim
// here is that a live read still reaches the pill, and that the kind is the one the producer derives.
const expected = resolveEngineKind(HEALTH_BODY).kind;
check(
  "a gateway that answers still sets the pill",
  healthy.engine.kind === expected && expected !== "unknown",
  `kind=${healthy.engine.kind} expected=${expected}`
);

// the re-attach reads, on a gateway that answers: the bound must cost nothing here either
const answeredActive = await readActiveJob();
const answeredRecord = await readJobRecord(JOB_ID);
check(
  "a gateway that answers still names the job it is running",
  answeredActive.kind === "job" && answeredActive.jobId === JOB_ID,
  `read=${JSON.stringify(answeredActive)}`
);
check(
  "a gateway that answers still returns the job's record",
  answeredRecord.kind === "record" && answeredRecord.record.job_id === JOB_ID,
  `read=${JSON.stringify(answeredRecord)}`
);
const answeredPlan = planReattach(interruptedItem, { active: answeredActive, record: answeredRecord });
check(
  "a shot whose job finished while the tab was away still comes back completed",
  answeredPlan.action === "complete" && answeredPlan.patch.url === JOB_RECORD.video_url,
  `action=${JSON.stringify(answeredPlan.action)} url=${JSON.stringify(answeredPlan.patch.url)}`
);

// --- 8. none and unknown are different answers ----------------------------------------------------------
// The other half of the fourth state: a gateway that answers "no job is running, and I have no record of that
// job" has told us something. The shot is left exactly as the reload found it, with the note it already had -
// and specifically without the unknown sentence, which would be a claim about a read that did answer.
servedHealth = { status: "ok", native_core: { connected: true, families: ["ltx25"] } };
jobStatus = 404;
const absentActive = await readActiveJob();
const absentRecord = await readJobRecord(JOB_ID);
check(
  "a gateway with no job running says none",
  absentActive.kind === "none",
  `read=${JSON.stringify(absentActive)}`
);
check(
  "a 404 on the record is an answer, not an unknown",
  absentRecord.kind === "none",
  `read=${JSON.stringify(absentRecord)}`
);
const absentPlan = planReattach(interruptedItem, { active: absentActive, record: absentRecord });
check(
  "an answered absence leaves the shot alone",
  absentPlan.action === "leave",
  `action=${JSON.stringify(absentPlan.action)} note=${JSON.stringify(absentPlan.note)}`
);
check(
  "and it does not wear the unknown sentence",
  absentPlan.patch.failureKind === undefined && !/did not answer/i.test(absentPlan.patch.failure ?? ""),
  `patch=${JSON.stringify(absentPlan.patch)}`
);
servedHealth = HEALTH_BODY;
jobStatus = 200;

// --- 9. a superseded read cannot overwrite a newer one --------------------------------------------------
// Two rescans overlap: the first is slow, the second answers first. The list on screen must be the second
// one's, and the first answer must not land on top of it a second later.
useModelStore.setState({ models: [], status: "idle", error: null, selectedModelId: null });
served.length = 0;
delayMs = 1200;
catalogueModelId = "slow-first-answer";
const slow = useModelStore.getState().fetchModels();
await new Promise((resolve) => setTimeout(resolve, 150)); // let the slow request reach the server
delayMs = 0;
catalogueModelId = "fast-second-answer";
await useModelStore.getState().fetchModels();
const afterFast = useModelStore.getState().models.map((m) => m.model_id);
await slow;
const afterSlow = useModelStore.getState().models.map((m) => m.model_id);
// The check has to prove it exercised the case: the slow answer must have been served AND landed after the fast
// one. `served` records answers, not arrivals, so the order below is the one that matters - the fast read's
// answer first, the slow one's second, on the same store. A green here without both is a green that means
// nothing (this check passed under a mutant that removed a guard the slow path never reached).
const discriminated =
  served.length === 2 &&
  served[0] === "fast-second-answer" &&
  served[1] === "slow-first-answer";
check(
  "the late answer of a superseded read is dropped",
  discriminated &&
    afterFast[0] === "fast-second-answer" &&
    afterSlow[0] === "fast-second-answer",
  `served=${JSON.stringify(served)} after the fast read=${JSON.stringify(afterFast)} after the slow one settled=${JSON.stringify(afterSlow)}`
);

// --- 10. a refused read is still a refusal, not a timeout ------------------------------------------------
// 404 is the gateway answering; the sentence must not claim it waited.
const refused = await (async () => {
  const read = await (await import(`file://${out.replace(/\\/g, "/")}`)).boundedFetch(
    "/api/v1/nothing-here",
    {},
    HEALTH_TIMEOUT_MS
  );
  return read;
})();
check(
  "an answered refusal is reported as a response, not a timeout",
  refused.kind === "ok" && refused.res.status === 404,
  `kind=${refused.kind}`
);

server.closeAllConnections?.();
await new Promise((resolve) => server.close(resolve));

console.log(`\n${passes} passed / ${failures} failed`);
process.exit(failures === 0 ? 0 : 1);
