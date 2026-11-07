// owner msg-35: "We should be able to see the elapsed time of a generation after it's done."
// The clock pill lived only while a clip rendered; the shot kept no time. A finished shot now keeps `tookS`, read from the job clock at
// the terminal event, and the stage prints it beside the size.
//
// This probe runs the real `lib/jobClock.ts` (`tookSeconds`, `formatTook`) and pins the wiring by source: the terminal outcome carries
// `tookS`, the completion writes it on the shot, a shot is stored with it, and the stage prints it only for a completed shot.
//
//   node tools/ops/probe_took_time.mjs
//
// CPU only: no gateway, no socket, no GPU, no browser.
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
const depsRoot = esbuildDir === null ? root : path.resolve(esbuildDir, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const SRC = path.join(root, "frontend", "src");
const tempDir = path.join(root, "Temp", "probe_took_time");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, "jobClock.bundle.mjs");
await esbuild.build({
  entryPoints: [path.join(SRC, "lib", "jobClock.ts")],
  outfile: out,
  bundle: true,
  format: "esm",
  platform: "node",
  alias: { "@": SRC },
  logLevel: "silent",
});
const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`[${ok ? "PASS" : "FAIL"}] ${name}${detail ? ` - ${detail}` : ""}`);
}

// -- the arithmetic ------------------------------------------------------------------------------------------------
const submitted = lib.submitClock(1_000_000);
const named = lib.adoptPacket(submitted, "job-1", 1_004_000);
check("a submitted job took the time from the click to the terminal event (queue wait and cold load count)",
  lib.tookSeconds(named, "job-1", 1_047_300) === 47.3, String(lib.tookSeconds(named, "job-1", 1_047_300)));
const stopped = lib.stopClock(named, 1_090_000);
check("a stopped clock keeps its stop, whatever 'now' says later", lib.tookSeconds(stopped, "job-1", 9_999_999) === 90);
check("a job this page only met in flight has no time it took (time watched is not time taken)",
  lib.tookSeconds(lib.adoptPacket(lib.reattachClock("job-9"), "job-9", 2_000_000), "job-9", 2_050_000) === null);
check("a clock that is about another job gives nothing", lib.tookSeconds(named, "job-2", 1_050_000) === null);
check("an idle clock gives nothing", lib.tookSeconds(lib.JOB_CLOCK_IDLE, "job-1", 1_050_000) === null);
check("a submit the wire has not named yet still counts for the job that ends (id adopted at the terminal)",
  lib.tookSeconds(submitted, "job-1", 1_020_000) === 20);

// -- the words -----------------------------------------------------------------------------------------------------
check("under a minute reads in seconds", lib.formatTook(47.3) === "47 s", lib.formatTook(47.3));
check("minutes carry two-digit seconds", lib.formatTook(125) === "2 min 05 s", lib.formatTook(125));
check("hours carry two-digit minutes", lib.formatTook(3725) === "1 h 02 min", lib.formatTook(3725));
check("a nonsense value reads as nothing", lib.formatTook(-1) === "" && lib.formatTook(Number.NaN) === "");

// -- the wiring, pinned by source ----------------------------------------------------------------------------------
const read = (...p) => fs.readFileSync(path.join(SRC, ...p), "utf8");
const store = read("store", "useZethusStore.ts");
check("the terminal outcome carries tookS, null for a failure",
  /tookS: number \| null;/.test(store) && /tookS: raw\.event === "job_failed" \? null : tookSeconds\(get\(\)\.jobClock, jobId, Date\.now\(\)\)/.test(store));
const app = read("App.tsx");
check("a completed job writes tookS on the shot, set outright", /tookS: jobOutcome\.tookS \?\? undefined,/.test(app));
check("a shot keeps tookS in the studio store", /tookS\?: number;/.test(read("store", "useStudioStore.ts")));
const stage = read("components", "stage", "Stage.tsx");
check("the stage prints the time for a completed shot only",
  /activeItem\.status === "completed" && typeof activeItem\.tookS === "number"/.test(stage) && /took \{formatTook\(activeItem\.tookS\)\}/.test(stage));

console.log(failures === 0 ? "ALL PASS  probe_took_time" : `${failures} FAILED  probe_took_time`);
process.exit(failures === 0 ? 0 : 1);
