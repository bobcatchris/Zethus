// Z-346: the elapsed clock. A 30-second clip runs 10 to 35 minutes (msg-153, unmeasured on the core route until
// window 2b) and the Studio showed a bar and no time at all: `eta_s` is absent on the core route, so the one number
// an owner wants on a long job did not exist anywhere in `frontend/src`.
//
// This probe drives the code the Studio runs, not a copy of its arithmetic: the real `lib/jobClock.ts` for the
// stamp, the real store (`useZethusStore.ingestEvent`) for where the stamp is taken and frozen, and the real
// `reattachShot` - with the gateway's two reads stubbed - for the mid-job reload. Three sequences, as Argon asked:
// a real start (a submit, a queue wait, packets), a mid-job reload (a fresh page that meets a running job), and a
// stall (a wire that stops speaking while the job does not). Then every check is repeated against a mutant of each
// decision, and a mutant that does not go red is a check that proves nothing.
//
//   node tools/ops/probe_job_clock.mjs
//
// CPU only: no gateway, no socket, no GPU, no browser.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");

/**
 * The nearest ancestor of `start` (itself included) that holds `rel`, or null at the drive root.
 *
 * A worktree does not sit at a fixed depth (`Temp\worktrees\ui-z346-...` here, `Temp\worktrees\_land\Z_346-...`
 * when QA replays the landing), so a fixed number of hops up would be a probe of its author's tree.
 */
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

// A worktree carries no node_modules; the tool that bundles is the one installed beside the checkout that has them.
const esbuildDir = findUp(root, path.join("frontend", "node_modules", "esbuild"));
const depsRoot = esbuildDir === null ? root : path.resolve(esbuildDir, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const SRC = path.join(root, "frontend", "src");
const tempDir = path.join(root, "Temp", "probe_job_clock");
fs.mkdirSync(tempDir, { recursive: true });

/** What Vite's `import.meta.env` stands in for here: no dev flag, no mock, no WS override. */
globalThis.__ZETHUS_ENV = {};

/**
 * Bundle one module, optionally over a mutated copy of a source file it imports.
 *
 * The mutant is a file the bundler resolves in place of the real one, not a patch applied at run time: the store
 * reads `adoptPacket` inside `ingestEvent`, and swapping an imported module afterwards cannot reach a call made
 * inside another module's body.
 */
async function bundle(entry, name, mutant = null) {
  const out = path.join(tempDir, `${name}.bundle.mjs`);
  const plugins = [];
  if (mutant !== null) {
    const dir = path.join(tempDir, `mutant_${name}`);
    fs.mkdirSync(dir, { recursive: true });
    const source = fs.readFileSync(path.join(SRC, mutant.file), "utf8");
    if (!source.includes(mutant.from)) {
      throw new Error(`mutant text not found in ${mutant.file}: ${mutant.from.slice(0, 60)}`);
    }
    const mutantPath = path.join(dir, path.basename(mutant.file));
    fs.writeFileSync(mutantPath, source.replace(mutant.from, mutant.to));
    // The specifier esbuild hands a plugin is the one written in the source (`@/lib/jobClock`), before the alias
    // and the extension are resolved, so the filter matches the module's name at the end of the specifier.
    const filter = new RegExp(`${path.basename(mutant.file).replace(/\.ts$/, "")}$`);
    plugins.push({
      name: "mutant",
      setup(build) {
        build.onResolve({ filter }, () => ({ path: mutantPath }));
      },
    });
  }
  await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
    alias: { "@": SRC },
    // `gateway.ts` reads `import.meta.env.DEV` at module scope, which Vite replaces and Node does not have. It is
    // pointed at an empty env - the dev server with no flags set, so the mock simulator is off - because esbuild's
    // define only takes a literal or an identifier, not an object.
    define: { "import.meta.env": "globalThis.__ZETHUS_ENV" },
    // the stores import zustand: in a worktree those packages live beside the main checkout, not here
    nodePaths: [path.join(depsRoot, "frontend", "node_modules")],
    plugins,
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

/**
 * The page's own module graph, as one entry.
 *
 * One bundle, not six: `reattachShot` and the store it writes are two modules that must be the *same* instances, and
 * esbuild inlines a copy per bundle - six separate bundles would give the probe six stores, and a re-attach that
 * wrote one while the probe read another. This is also what makes a mutant honest: the whole page runs over the
 * mutated file, not a corner of it.
 */
const ENTRY = path.join(tempDir, "page.entry.ts");
fs.writeFileSync(
  ENTRY,
  [
    'export { submitClock, adoptPacket, reattachClock, stopClock, elapsedSeconds, elapsedLabel, JOB_CLOCK_IDLE } from "@/lib/jobClock";',
    'export { stallAfter } from "@/lib/longJob";',
    'export { useZethusStore } from "@/store/useZethusStore";',
    'export { useStudioStore } from "@/store/useStudioStore";',
    'export { reattachShot } from "@/lib/reattachRun";',
    'export { INTERRUPTED_NOTE } from "@/lib/sessions";',
  ].join("\n"),
  "utf8"
);

const real = await bundle(ENTRY, "page");

// --- the times ------------------------------------------------------------------------------------------------
// A fixed base, because the arithmetic takes `now` as an argument and a probe that read the wall clock would be
// asserting against its own drift. T0 is a submit; everything after it is a whole number of seconds.
const T0 = 1_800_000_000_000;
const s = (n) => T0 + n * 1000;
const JOB = "zethus_job_346a";
const OTHER = "zethus_job_346b";

/** A gateway answer, as `boundedFetch` sees one: a status and a JSON body. */
function answer(body, status = 200) {
  return { ok: status >= 200 && status < 300, status, json: async () => body };
}

/**
 * Every check, run against whatever modules are passed in.
 *
 * The same function runs over the real modules and over each mutant, which is what makes a mutant meaningful: it
 * is not "does this text still compile" but "does the check that claims this behaviour go red without it".
 */
async function runSuite(mods) {
  const results = [];
  const check = (name, ok, detail = "") => {
    results.push({ name, ok: Boolean(ok), detail });
    return ok;
  };
  const {
    submitClock,
    adoptPacket,
    reattachClock,
    stopClock,
    elapsedSeconds,
    elapsedLabel,
    JOB_CLOCK_IDLE,
  } = mods;

  // --- a real start: the click, the queue wait, the packets -----------------------------------------------
  const submitted = submitClock(T0);
  check("a submit stamps the clock at the click", submitted.jobId === null && submitted.startedAtMs === T0);
  check("... and reads ELAPSED 0:00", elapsedLabel(submitted, T0) === "ELAPSED 0:00", elapsedLabel(submitted, T0));

  // The core route's longest wait is between the POST and the first packet (cold load). It must count.
  check("the queue wait counts, with no job id yet", elapsedSeconds(submitted, s(8)) === 8);
  check("... and reads 0:08", elapsedLabel(submitted, s(8)) === "ELAPSED 0:08", elapsedLabel(submitted, s(8)));

  const adopted = adoptPacket(submitted, JOB, s(8));
  check(
    "the first packet adopts the job and keeps the submit's start",
    adopted.jobId === JOB && adopted.startedAtMs === T0,
    JSON.stringify(adopted)
  );
  check("... so the reading is still measured from the click", elapsedSeconds(adopted, s(8)) === 8);

  // --- a mid-job reload: a page that meets a running job ---------------------------------------------------
  const reattached = reattachClock(JOB);
  check(
    "a re-attach has no reading until the wire speaks",
    elapsedSeconds(reattached, s(600)) === null && elapsedLabel(reattached, s(600)) === null,
    String(elapsedLabel(reattached, s(600)))
  );

  const seen = adoptPacket(reattached, JOB, s(3));
  check(
    "the first packet after a re-attach starts the clock there",
    seen.startedAtMs === s(3) && elapsedSeconds(seen, s(3)) === 0,
    JSON.stringify(seen)
  );
  check("... ten seconds later it reads ten", elapsedSeconds(seen, s(13)) === 10);
  // The one that matters: a six-minute job met five seconds ago must not be called six minutes old, and must not be
  // called five seconds old either without saying what the five seconds are.
  check(
    "a re-attached job is never called ELAPSED",
    !String(elapsedLabel(seen, s(13))).includes("ELAPSED"),
    String(elapsedLabel(seen, s(13)))
  );
  check("... it says what it measures", elapsedLabel(seen, s(13)) === "WATCHING 0:10", String(elapsedLabel(seen, s(13))));

  // --- a stall: the wire stops, the job does not ------------------------------------------------------------
  const beforeStall = adoptPacket(submitClock(T0), JOB, s(5));
  check("a stalled wire does not stop the clock", elapsedSeconds(beforeStall, s(40)) === 40);
  check("... it reads 0:40 while the wire has said nothing for 30 s", elapsedLabel(beforeStall, s(40)) === "ELAPSED 0:40");
  // Z-341's sentence and this clock have to agree about the same 40 s: one says the wire is silent, the other says
  // how long the render has been going. If the clock froze with the wire, the two would contradict each other.
  const stall = mods.stallAfter(s(10), s(40), true);
  check("... and Z-341's stall sentence is up at the same moment", stall.stalled === true && stall.sentence !== null);

  // --- the end ----------------------------------------------------------------------------------------------
  const stopped = stopClock(beforeStall, s(20));
  check("the terminal event freezes the clock", elapsedSeconds(stopped, s(60)) === 20, String(elapsedSeconds(stopped, s(60))));
  check("a stopped clock stays stopped", stopClock(stopped, s(90)).stoppedAtMs === s(20));

  // --- the clock cannot leak onto the next job --------------------------------------------------------------
  const other = adoptPacket(stopped, OTHER, s(100));
  check(
    "another job takes the clock over rather than inheriting it",
    other.jobId === OTHER && other.startedAtMs === s(100) && other.restarted === true,
    JSON.stringify(other)
  );
  check("... and it is not called ELAPSED either", !String(elapsedLabel(other, s(110))).includes("ELAPSED"));
  check("a heartbeat does not rewrite the clock", adoptPacket(seen, JOB, s(99)) === seen);
  check(
    "no clock is not a zero",
    elapsedSeconds(JOB_CLOCK_IDLE, T0) === null && elapsedLabel(JOB_CLOCK_IDLE, T0) === null
  );

  // --- the length this exists for: a 721-frame job at 35 minutes (Argon, msg-164) ---------------------------
  // 10 to 35 minutes is the range msg-153 gives for 721 frames, so the reading has to survive the far end of it:
  // 35:00 exactly, and the hour boundary after it, rather than wrapping at some smaller modulus.
  const longOne = adoptPacket(submitClock(T0), JOB, s(1));
  check("a 35-minute job reads 35:00", elapsedLabel(longOne, s(2100)) === "ELAPSED 35:00", String(elapsedLabel(longOne, s(2100))));
  check(
    "... and 59:59 then 1:00:00 across the hour",
    elapsedLabel(longOne, s(3599)) === "ELAPSED 59:59" && elapsedLabel(longOne, s(3600)) === "ELAPSED 1:00:00",
    `${elapsedLabel(longOne, s(3599))} / ${elapsedLabel(longOne, s(3600))}`
  );

  // --- the store: where the stamp is taken, kept and frozen -------------------------------------------------
  const z = mods.useZethusStore;
  z.setState({ jobClock: JOB_CLOCK_IDLE, telemetry: null, lastPacketAt: null, connection: "open" });
  const before = Date.now();
  z.getState().startJobClock();
  const afterSubmit = z.getState().jobClock;
  check(
    "the store stamps the clock at submit",
    afterSubmit.jobId === null && afterSubmit.startedAtMs !== null && afterSubmit.startedAtMs >= before,
    JSON.stringify(afterSubmit)
  );

  z.getState().ingestEvent({ event: "job_started", job_id: JOB, total_steps: 11, dispatch_ms: 63.7 });
  const afterStarted = z.getState().jobClock;
  check(
    "the store adopts the job from its first event, keeping the submit's start",
    afterStarted.jobId === JOB && afterStarted.startedAtMs === afterSubmit.startedAtMs,
    JSON.stringify(afterStarted)
  );

  z.getState().ingestEvent({ event: "vram", job_id: JOB, vram_dedicated_mb: 148.7, vram_shared_mb: 0 });
  check("a 1 Hz vram sample leaves the clock's identity alone", z.getState().jobClock === afterStarted);

  z.getState().ingestEvent({ event: "job_completed", job_id: JOB, video_url: "/out/clip.mp4" });
  check("the terminal event freezes the store's clock", z.getState().jobClock.stoppedAtMs !== null);

  // --- the reload, end to end: the real re-attach, with the gateway's two reads stubbed ---------------------
  const item = {
    id: "studio_z346",
    type: "video",
    url: "",
    thumbnailUrl: "",
    prompt: "a red bicycle rolling down a cobbled street",
    seed: 1234,
    aspectRatio: "16:9",
    frames: 721,
    status: "error",
    failure: mods.INTERRUPTED_NOTE,
    jobId: OTHER,
    step: 0,
    totalSteps: 11,
  };
  mods.useStudioStore.setState({ items: [item] });
  z.setState({ jobClock: JOB_CLOCK_IDLE, telemetry: null });
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    const url = String(input);
    if (url.includes("/api/v1/system/health")) return answer({ active_job_id: OTHER });
    if (url.includes("/api/v1/jobs/")) return answer({ detail: "no such job" }, 404);
    return answer({ detail: "not stubbed" }, 500);
  };
  let plan = null;
  try {
    plan = await mods.reattachShot(item);
  } finally {
    globalThis.fetch = realFetch;
  }
  check("the re-attach resumes the shot", plan !== null && plan.action === "resume", JSON.stringify(plan));
  check(
    "the re-attach points the clock at the job it came back to",
    z.getState().jobClock.jobId === OTHER,
    JSON.stringify(z.getState().jobClock)
  );
  check(
    "... with no start until the wire speaks",
    z.getState().jobClock.startedAtMs === null && elapsedLabel(z.getState().jobClock, Date.now()) === null
  );

  z.getState().ingestEvent({
    event: "step_progress",
    job_id: OTHER,
    status: "denoise",
    step: 2,
    total_steps: 11,
    step_time_s: 10.2,
  });
  const afterPacket = z.getState().jobClock;
  check(
    "... and the first packet after it starts the clock",
    afterPacket.startedAtMs !== null && afterPacket.restarted === true,
    JSON.stringify(afterPacket)
  );
  check(
    "... and the reading is WATCHING, not ELAPSED",
    elapsedLabel(afterPacket, afterPacket.startedAtMs + 1000) === "WATCHING 0:01",
    String(elapsedLabel(afterPacket, afterPacket.startedAtMs + 1000))
  );

  return results;
}

function report(results, label) {
  let failures = 0;
  for (const r of results) {
    if (r.ok) continue;
    failures += 1;
    console.log(`FAIL  ${label}${r.name}${r.detail ? `   ${r.detail}` : ""}`);
  }
  return failures;
}

console.log(`probe_job_clock: ${root}`);
const realResults = await runSuite(real);
const realFailures = report(realResults, "");
console.log(`${realFailures === 0 ? "PASS" : "FAIL"}  ${realResults.length} checks on the real modules, ${realFailures} failed`);

// --- the mutants ----------------------------------------------------------------------------------------------
// Each one removes one decision the checks above claim. A mutant with no red check means the check was measuring
// the wrong thing, so the probe fails on that too.
const MUTANTS = [
  {
    name: "a re-attached job is called ELAPSED",
    file: "lib/jobClock.ts",
    from: "return `${clock.restarted ? WATCHED_WORD : ELAPSED_WORD} ${formatSeconds(seconds)}`;",
    to: "return `${ELAPSED_WORD} ${formatSeconds(seconds)}`;",
  },
  {
    name: "another job inherits the clock's start",
    file: "lib/jobClock.ts",
    from: "  return { jobId, startedAtMs: nowMs, restarted: true, stoppedAtMs: null };",
    to: "  return { ...clock, jobId };",
  },
  {
    name: "the terminal event does not freeze the clock",
    file: "lib/jobClock.ts",
    from: "  if (clock.startedAtMs === null || clock.stoppedAtMs !== null) return clock;",
    to: "  return clock;",
  },
  {
    name: "no start reads as a number instead of no reading",
    file: "lib/jobClock.ts",
    from: "  if (clock.startedAtMs === null || !Number.isFinite(nowMs)) return null;",
    to: "  if (!Number.isFinite(nowMs)) return null;",
  },
  {
    name: "a submit claims to be a re-attach",
    file: "lib/jobClock.ts",
    from: "  return { jobId: null, startedAtMs: nowMs, restarted: false, stoppedAtMs: null };",
    to: "  return { jobId: null, startedAtMs: nowMs, restarted: true, stoppedAtMs: null };",
  },
  {
    name: "the store never adopts the job the wire names",
    file: "store/useZethusStore.ts",
    from: "      const clock = adoptPacket(get().jobClock, speakingJob, Date.now());",
    to: "      const clock = get().jobClock;",
  },
];

let mutantFailures = 0;
for (const [i, mutant] of MUTANTS.entries()) {
  // The whole page over the mutated file: the store, the re-attach and the reading all run the mutant, so a check
  // cannot pass because it happened to read an unmutated copy.
  const mutated = await bundle(ENTRY, `mutant${i}`, {
    file: mutant.file,
    from: mutant.from,
    to: mutant.to,
  });
  const results = await runSuite(mutated);
  const red = results.filter((r) => !r.ok).map((r) => r.name);
  const caught = red.length > 0;
  if (!caught) mutantFailures += 1;
  console.log(`${caught ? "PASS" : "FAIL"}  mutant: ${mutant.name}${caught ? ` -> ${red.length} check(s) red, e.g. "${red[0]}"` : " -> nothing went red"}`);
}

console.log(
  `probe_job_clock: ${realResults.length} checks, ${MUTANTS.length} mutants, ${realFailures + mutantFailures === 0 ? "ALL PASS" : `${realFailures + mutantFailures} FAILED`}`
);
process.exit(realFailures + mutantFailures === 0 ? 0 : 1);
