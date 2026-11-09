// Feature gap (the routing decision's shot, App.tsx's route effect): a route_selected for another job (a stale tail, a second tab,
// the previous job's late event) used to be given to whichever shot was generating, so the generating shot showed another job's engine.
// lib/routeTarget.ts (routeTargetId) is the rule the App effect now calls; this probe pins it.
//   frontend/src/lib/routeTarget.ts   routeTargetId: a non-empty job id that is not the linked job is dropped (null); the linked job's
//                                     decision goes to its own shot; a decision with no job id goes to the linked shot, or to the
//                                     first generating shot when no job is linked
//
//   node tools/ops/probe_route_target_guard.mjs
//
// Headless Chrome (tools/ops/bred_harness.mjs), a pure function: no DOM, no timer, no wait. It stands in for the App effect's
// target choice, not for App itself (App is the whole studio and cannot be mounted here). Exit 0 = the good case green and both
// mutants caught.
import { runBred } from "./bred_harness.mjs";

const entry = `
import { routeTargetId } from "@/lib/routeTarget";

const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });

const items = [
  { id: "item-A", status: "generating" },
  { id: "item-B", status: "completed" },
];
const linkA = { jobId: "job-A", itemId: "item-A" };

function main() {
  check("a route for this job reaches its own shot", routeTargetId("job-A", linkA, items) === "item-A", String(routeTargetId("job-A", linkA, items)));
  check("a route for another job leaves the generating shot alone", routeTargetId("job-OLD", linkA, items) === null, String(routeTargetId("job-OLD", linkA, items)));
  check("a stale route (job-OLD) after a new link (job-B) is dropped too", routeTargetId("job-OLD", { jobId: "job-B", itemId: "item-B" }, items) === null, String(routeTargetId("job-OLD", { jobId: "job-B", itemId: "item-B" }, items)));
  check("with no job linked, a route for a named job is dropped (not the generating shot)", routeTargetId("job-X", null, items) === null, String(routeTargetId("job-X", null, items)));
  check("an older gateway's route with no job id goes to the linked shot", routeTargetId("", linkA, items) === "item-A", String(routeTargetId("", linkA, items)));
  check("with no job id and no link, the first generating shot is the target", routeTargetId("", null, items) === "item-A", String(routeTargetId("", null, items)));
  check("with nothing generating and no link, there is no target", routeTargetId("", null, [{ id: "item-B", status: "completed" }]) === null, "");

  const s = document.createElement("script");
  s.type = "application/json";
  s.id = "bred-result";
  s.textContent = JSON.stringify(results).split("<").join("\\u003c");
  document.body.appendChild(s);
}
try {
  main();
} catch (err) {
  results.push({ name: "page ran to the end", ok: false, detail: String(err && err.stack) });
  const s = document.createElement("script");
  s.type = "application/json";
  s.id = "bred-result";
  s.textContent = JSON.stringify(results).split("<").join("\\u003c");
  document.body.appendChild(s);
}
`;

const mutants = [
  {
    key: "guard-removed",
    label: "a route for another job is given to the generating shot (the guard removed)",
    fileEnd: "src/lib/routeTarget.ts",
    from: "if (announcedJobId !== \"\" && (link === null || announcedJobId !== link.jobId)) return null;",
    to: "// guard removed",
    expect: "a route for another job leaves the generating shot alone",
  },
  {
    key: "own-job-dropped",
    label: "the job's own route is dropped (its shot never shows the engine)",
    fileEnd: "src/lib/routeTarget.ts",
    from: "if (link !== null) return link.itemId;",
    to: "if (link !== null) return null;",
    expect: "a route for this job reaches its own shot",
  },
];

const code = await runBred({ name: "route_target_guard", entry, mutants });
process.exit(code);
