// tools/ops/probe_route_target_guard.mjs
// Feature gap (the routing decision's shot, App.tsx's route effect): a route_selected for another job (a stale tail, a second tab,
// the previous job's late event) used to be given to whichever shot was generating, so the generating shot showed another job's engine.
// lib/routeTarget.ts (routeTargetId) is the rule the App effect now calls; this probe pins it.
//   frontend/src/lib/routeTarget.ts   routeTargetId: a non-empty job id that is not the linked job is dropped (null); the linked job's
//                                     decision goes to its own shot; a decision with no job id goes to the linked shot, or to the
//                                     first generating shot when no job is linked
//
//   node tools/ops/probe_route_target_guard.mjs
//
// Re-homed (WorkBuddy, after the landed-UI audit's finding): this probe used to run its checks through headless Chrome via
// tools/ops/bred_harness.mjs, a module that never landed on main (it lives on the harness branches), so the probe crashed on main
// before any check. routeTargetId is a pure function with no DOM and no timer, so the same seven checks and the same two named
// mutants now run in plain Node: the good case bundles the real frontend/src, each mutant applies its recorded text edit to a copy
// in Temp and must flip exactly the check the audit names. Exit 0 = the good case green and both mutants caught.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const scratch = path.join(root, "Temp", `probe_route_target.${process.pid}`);
fs.mkdirSync(path.join(scratch, "lib"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(scratch, { force: true, recursive: true });
  } catch {
    /* ignore */
  }
});

const checks = [
  ["a route for this job reaches its own shot", "job-A", { jobId: "job-A", itemId: "item-A" }, [{ id: "item-A", status: "generating" }, { id: "item-B", status: "completed" }], "item-A"],
  ["a route for another job leaves the generating shot alone", "job-OLD", { jobId: "job-A", itemId: "item-A" }, [{ id: "item-A", status: "generating" }, { id: "item-B", status: "completed" }], null],
  ["a stale route (job-OLD) after a new link (job-B) is dropped too", "job-OLD", { jobId: "job-B", itemId: "item-B" }, [{ id: "item-A", status: "generating" }, { id: "item-B", status: "completed" }], null],
  ["with no job linked, a route for a named job is dropped (not the generating shot)", "job-X", null, [{ id: "item-A", status: "generating" }, { id: "item-B", status: "completed" }], null],
  ["an older gateway's route with no job id goes to the linked shot", "", { jobId: "job-A", itemId: "item-A" }, [{ id: "item-A", status: "generating" }, { id: "item-B", status: "completed" }], "item-A"],
  ["with no job id and no link, the first generating shot is the target", "", null, [{ id: "item-A", status: "generating" }, { id: "item-B", status: "completed" }], "item-A"],
  ["with nothing generating and no link, there is no target", "", null, [{ id: "item-B", status: "completed" }], null],
];

/** Bundle routeTarget.ts from `srcDir` and run the seven checks against it; returns the list of failed check names. */
async function judge(srcDir) {
  const out = path.join(scratch, `bundle.${path.basename(srcDir)}.${Math.random().toString(36).slice(2)}.mjs`);
  await esbuild.build({
    stdin: { contents: 'export * from "./lib/routeTarget";', resolveDir: srcDir, loader: "ts" },
    bundle: true,
    platform: "node",
    format: "esm",
    outfile: out,
    logLevel: "silent",
  });
  const mod = await import(pathToFileURL(out).href);
  fs.rmSync(out, { force: true });
  const bad = [];
  for (const [name, jobId, link, items, want] of checks) {
    if (mod.routeTargetId(jobId, link, items) !== want) bad.push(name);
  }
  return bad;
}

// The good case: the real frontend/src.
const goodBad = await judge(path.join(frontend, "src"));
let failed = 0;
for (const [name] of checks) {
  if (goodBad.includes(name)) {
    failed += 1;
    console.error(`FAIL  ${name}`);
  } else {
    console.log(`PASS  ${name}`);
  }
}

// The two recorded mutants: each must flip exactly the check the audit names.
const mutants = [
  {
    key: "guard-removed",
    label: "a route for another job is given to the generating shot (the guard removed)",
    from: 'if (announcedJobId !== "" && (link === null || announcedJobId !== link.jobId)) return null;',
    to: "// guard removed",
    expect: "a route for another job leaves the generating shot alone",
  },
  {
    key: "own-job-dropped",
    label: "the job's own route is dropped (its shot never shows the engine)",
    from: "if (link !== null) return link.itemId;",
    to: "if (link !== null) return null;",
    expect: "a route for this job reaches its own shot",
  },
];

const source = fs.readFileSync(path.join(frontend, "src", "lib", "routeTarget.ts"), "utf8");
for (const mutant of mutants) {
  if (!source.includes(mutant.from)) {
    failed += 1;
    console.error(`FAIL  mutant ${mutant.key}: its anchor is gone from src/lib/routeTarget.ts`);
    continue;
  }
  const dir = path.join(scratch, `mutant.${mutant.key}`, "lib");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "routeTarget.ts"), source.replace(mutant.from, mutant.to), "utf8");
  const bad = await judge(path.join(dir, ".."));
  if (bad.includes(mutant.expect)) {
    console.log(`PASS  mutant ${mutant.key} caught by "${mutant.expect}"`);
  } else {
    failed += 1;
    console.error(`FAIL  mutant ${mutant.key} was NOT caught (expected "${mutant.expect}" to fail)`);
  }
}

console.log(failed === 0 ? "\nprobe_route_target_guard: ALL PASS" : `\nprobe_route_target_guard: ${failed} failure(s)`);
process.exit(failed === 0 ? 0 : 1);
