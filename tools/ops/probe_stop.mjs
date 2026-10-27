// CPU-only probe for stopping a render (BOARD Z-044):
//   frontend/src/lib/stopJob.ts     which shot a Stop control acts on, what a stopped shot looks like
//   frontend/src/lib/gateway.ts     POST /api/v1/cancel, and dropping the job link once it is taken
// No browser and no gateway: `fetch` is faked, and the studio store is the real one. The button itself (the
// inspector's primary action turning into Stop, the chip in the stage's corner) is checked in the real UI.
//
//   node tools/ops/probe_stop.mjs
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

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);

function makeStorage() {
  const map = new Map();
  return {
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => void map.set(key, String(value)),
    removeItem: (key) => void map.delete(key),
  };
}

const out = path.join(tempDir, `stopProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

globalThis.localStorage = makeStorage();
await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/stopJob";',
      'export { dispatchCancel, dispatchGenerate, getActiveJobLink, clearActiveJobLink } from "@/lib/gateway";',
      'export { useStudioStore } from "@/store/useStudioStore";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  // import.meta.env exists under vite; under node the bundle needs the two keys the modules read
  define: {
    "import.meta.env.DEV": "false",
    "import.meta.env.VITE_ZETHUS_MOCK": '""',
  },
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
const {
  isStoppable, stopTarget, stopTargetId, cancelledPatch, stopGeneration,
  STOP_LABEL, STOP_CHIP_LABEL, STOP_REFUSED_NOTE,
  dispatchCancel, dispatchGenerate, getActiveJobLink, clearActiveJobLink, useStudioStore,
} = m;

const shot = (over = {}) => ({
  id: over.id ?? "a",
  type: "image",
  url: "",
  thumbnailUrl: "",
  prompt: "a fox",
  seed: 1,
  aspectRatio: "16:9",
  status: "completed",
  ...over,
});

// ---- which shot a Stop control acts on ---------------------------------------------------------------------
check("a rendering shot is stoppable; a finished, failed, idle or stopped one is not",
  isStoppable(shot({ status: "generating" }))
    && !isStoppable(shot({ status: "completed" }))
    && !isStoppable(shot({ status: "error" }))
    && !isStoppable(shot({ status: "cancelled" }))
    && !isStoppable(null));
check("the job the gateway took wins over the stage (a render started before '+ New')",
  stopTargetId([shot({ id: "a", status: "generating" }), shot({ id: "b", status: "generating" })], "b") === "b");
check("with no link, the first shot still rendering on the stage is stopped",
  stopTargetId([shot({ id: "a" }), shot({ id: "b", status: "generating" })], null) === "b");
check("a link to a shot that is no longer rendering falls back to the one that is",
  stopTargetId([shot({ id: "a", status: "generating" })], "gone") === "a");
check("nothing rendering means no Stop control at all",
  stopTargetId([shot({ id: "a" }), shot({ id: "b", status: "error" })], null) === null);
check("a stopped shot is not picked up as the next stop target",
  stopTarget([shot({ id: "c", status: "cancelled" })], "c") === null);

// ---- what a stopped shot looks like ------------------------------------------------------------------------
{
  const base = shot({ id: "s", status: "generating", step: 4, totalSteps: 8, failure: "old", url: "/outputs/a.png", thumbnailUrl: "/outputs/a.png" });
  const patch = cancelledPatch(base);
  check("a stopped shot reads 'cancelled', not 'error'", patch.status === "cancelled", show(patch.status));
  check("its progress is dropped (no animation keeps running)", patch.step === undefined && patch.totalSteps === undefined);
  check("a refusal message from an earlier run does not survive as the stop reason", patch.failure === undefined);
  check("a Regenerate stops on the picture it was replacing, so the card is not left empty",
    patch.url === "/outputs/a.png" && patch.thumbnailUrl === "/outputs/a.png");
}

// ---- the request -------------------------------------------------------------------------------------------
{
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, body: JSON.parse(init.body) });
    return { ok: true, status: 200, json: async () => ({ status: "cancelled", latency_ms: 3 }) };
  };
  const ok = await dispatchCancel("job-1");
  check("a cancel is POSTed to /api/v1/cancel with the job id", ok && calls.length === 1 && calls[0].url === "/api/v1/cancel" && calls[0].body.job_id === "job-1", show(calls));
  check("an empty job id is not sent at all", (await dispatchCancel("")) === false && calls.length === 1);
}
{
  globalThis.fetch = async () => ({ ok: false, status: 409, json: async () => ({}) });
  check("a gateway that refuses the cancel reports it (the shot is not called stopped)", (await dispatchCancel("job-2")) === false);
}
{
  globalThis.fetch = async () => {
    throw new Error("gateway gone");
  };
  check("a gateway that cannot be reached reports it instead of throwing", (await dispatchCancel("job-3")) === false);
}

// ---- stopping, end to end, through the real studio store ---------------------------------------------------
const studio = () => useStudioStore.getState();
function freshStudio(items) {
  useStudioStore.setState({ sessionId: "S0", sessionName: "", sessionCreatedAt: 1, items, activeItemId: items[0]?.id ?? null, sessions: [] });
}

// the gateway takes a generate, so the module really holds a job link for that shot
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ job_id: "job-live", status: "queued" }) });
freshStudio([shot({ id: "live", status: "generating", step: 2, totalSteps: 8 })]);
check("a dispatched job leaves a link to its shot", (await dispatchGenerate({ prompt: "p", itemId: "live" })) && getActiveJobLink()?.jobId === "job-live");

{
  let cancelled = null;
  globalThis.fetch = async (url, init) => {
    cancelled = { url, body: JSON.parse(init.body) };
    return { ok: true, status: 200, json: async () => ({ status: "cancelled" }) };
  };
  const ok = await stopGeneration("live");
  check("stopping the shot the gateway is running stops it", ok && studio().items[0].status === "cancelled");
  check("…and names that job on the wire", cancelled?.url === "/api/v1/cancel" && cancelled?.body.job_id === "job-live", show(cancelled));
  check("…and the link is dropped, so no later packet is attributed to it", getActiveJobLink() === null);
  check("stopping a shot that is not rendering does nothing", (await stopGeneration("live")) === false);
}

{
  // a refusal puts the shot back exactly as it was, with the reason. The link has to exist: it is what
  // names the job, and the studio only stops a job it dispatched.
  clearActiveJobLink();
  freshStudio([shot({ id: "stuck", status: "generating", step: 5, totalSteps: 8 })]);
  globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ job_id: "job-stuck" }) });
  await dispatchGenerate({ prompt: "p", itemId: "stuck" });
  globalThis.fetch = async () => ({ ok: false, status: 503, json: async () => ({}) });
  const ok = await stopGeneration("stuck");
  const after = studio().items[0];
  check("a refused stop leaves the shot rendering", ok === false && after.status === "generating", show(after));
  check("…with its progress where it was, and the reason on the card",
    after.step === 5 && after.totalSteps === 8 && after.failure === STOP_REFUSED_NOTE, show(after));
  check("…and the link is kept, so the same job can be stopped again", getActiveJobLink()?.jobId === "job-stuck");
}

{
  // no link: the gateway was never told about this shot, so there is nothing to ask it to stop
  clearActiveJobLink();
  freshStudio([shot({ id: "unlinked", status: "generating" })]);
  let asked = 0;
  globalThis.fetch = async () => {
    asked += 1;
    return { ok: true, status: 200, json: async () => ({}) };
  };
  const ok = await stopGeneration("unlinked");
  check("a shot the gateway was never told about is flagged stopped without a request",
    ok === true && asked === 0 && studio().items[0].status === "cancelled");
}

check("without an id, Stop acts on the shot the gateway named, then on the one on the stage",
  (() => {
    clearActiveJobLink();
    freshStudio([shot({ id: "stage-shot", status: "generating" })]);
    return stopTarget(studio().items, getActiveJobLink()?.itemId ?? null)?.id === "stage-shot";
  })());
check("the labels the two controls show are the ones asked for", STOP_LABEL === "Stop Generation" && STOP_CHIP_LABEL === "Stop");

console.log(failures === 0 ? `all passed (${passes})` : `${failures} failed of ${passes + failures}`);
process.exit(failures === 0 ? 0 : 1);
