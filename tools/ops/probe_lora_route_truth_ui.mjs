// The studio half of tools/ops/probe_lora_route_truth.py: what the real frontend code answers, as JSON.
//
//   node tools/ops/probe_lora_route_truth_ui.mjs <request.json>      (the answer goes to stdout)
//
// This file judges nothing. It bundles the modules the LoRA drawer is made of (`lib/routeLimits`, `lib/lora`, both
// stores, `components/inspector/LoraDrawer`) with esbuild, renders the real drawer server-side against the real
// stores, and prints what came out, so the Python probe can hold it against the native core and the gateway's
// catalogue without re-implementing a single rule of the studio.
//
// Request (every key optional):
//   models      the catalogue entries the drawer sees (the gateway's `GET /api/v1/models` shape)
//   predicates  [{ mode, family }]              -> routeRefusesLoras / routeIsCore / routeRefusesCameraMove / coreRefusedSampling
//   drawers     [{ id, mode, stack: [{id, weight}], verdicts?, tag? }]  -> the drawer rendered with that checkpoint selected
//               on that route. `verdicts` ({ adapterId: { family: { fit, reason } } }) is what the gateway attaches to the
//               catalogue's LoRA rows when a core has answered (`core_verdicts`, Z-216); without it the rows carry none.
//               `tag` is echoed back so one request can hold the same checkpoint rendered both ways.
//   offers      [{ family, scope, verdicts?, tag? }]  -> filterLoras(models, { family, scope }). `verdicts` is the same map the
//               drawers take: what a connected core has told the gateway about each adapter, attached to the catalogue's rows
//               before the filter runs (Z-216). Without it every row is unasked and "This model" keeps all of them, because
//               the absence of an answer is not a refusal; the door filter only has something to filter once rows carry answers.
//               `tag` is echoed back.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the bundle at a copy of frontend/ (the mutation runner uses it).
// ZETHUS_PROBE_NODE_MODULES=<dir> names the frontend/node_modules to bundle against when this tree has none (a worktree).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
// A lane or land worktree has the code and none of the packages: ZETHUS_PROBE_NODE_MODULES names the shared checkout's
// frontend/node_modules (the Python half sets it when this tree has none).
const modules = process.env.ZETHUS_PROBE_NODE_MODULES
  ? path.resolve(process.env.ZETHUS_PROBE_NODE_MODULES)
  : path.join(root, "frontend", "node_modules");
const require = createRequire(path.join(modules, "..", "package.json"));
const esbuild = require("esbuild");

const requestPath = process.argv[2];
if (!requestPath) {
  console.error("usage: node probe_lora_route_truth_ui.mjs <request.json>");
  process.exit(2);
}
const request = JSON.parse(fs.readFileSync(requestPath, "utf8"));

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `loraTruthUi.${process.pid}.bundle.mjs`);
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
      'export * from "@/lib/routeLimits";',
      'export * from "@/lib/lora";',
      'export { LoraDrawer } from "@/components/inspector/LoraDrawer";',
      'export { useModelStore } from "@/store/useModelStore";',
      'export { useLoraStore } from "@/store/useLoraStore";',
      'export { createElement } from "react";',
      'export { renderToStaticMarkup } from "react-dom/server";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  jsx: "automatic",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [modules],
  define: { "import.meta.env.DEV": "false", "import.meta.env.VITE_ZETHUS_MOCK": '""' },
  // react-dom/server is CommonJS and asks for node built-ins; give the ES module a `require` of its own
  banner: { js: "import { createRequire as __zcr } from 'node:module'; const require = __zcr(import.meta.url);" },
  outfile: out,
  logLevel: "error",
});

const ui = await import(pathToFileURL(out).href);
const models = Array.isArray(request.models) ? request.models : [];
const result = { taking: [...ui.LORA_TAKING_FAMILIES].sort(), refusals: {}, predicates: [], drawers: [], offers: [] };

result.refusals = {
  lora: ui.LORA_REFUSAL,
  cfg: ui.CFG_REFUSAL,
  denoise: ui.DENOISE_REFUSAL,
  negative: ui.NEGATIVE_REFUSAL,
  camera: ui.cameraMoveRefusal("tilt_up"),
};

for (const q of request.predicates ?? []) {
  const route = q.mode === null || q.mode === undefined ? null : { mode: q.mode };
  const family = q.family === undefined ? undefined : q.family;
  result.predicates.push({
    mode: q.mode ?? null,
    family: family ?? null,
    refusesLoras: ui.routeRefusesLoras(route, family),
    isCore: ui.routeIsCore(route),
    refusesCamera: ui.routeRefusesCameraMove(route),
    // Z-665 (msg-512): the Studio no longer pins sampling to the core's values; it reports the values this run would send
    // that the core refuses (the backend routes such a job to the worker), for a styled-negative H3-shaped run
    refusedSampling: ui.coreRefusedSampling(route, family, { cfg: 3, denoisingStrength: 0.5, negative: "blurry, low quality" }),
  });
}

// zustand hands react-dom/server its *initial* state (the server snapshot), so the same values go into both
function seed(store, patch) {
  store.setState(patch);
  Object.assign(store.getInitialState(), patch);
}

for (const q of request.drawers ?? []) {
  const entry = models.find((m) => m.model_id === q.id);
  if (!entry) {
    result.drawers.push({ id: q.id, mode: q.mode ?? null, error: "no such catalogue entry" });
    continue;
  }
  const shown = { ...entry, route: q.mode === null || q.mode === undefined ? null : { mode: q.mode, reason: "probe" } };
  const verdicts = q.verdicts ?? {};
  const asAnswered = (m) =>
    verdicts[m.model_id] ? { ...m, core_verdicts: { ...(m.core_verdicts ?? {}), ...verdicts[m.model_id] } } : m;
  seed(ui.useModelStore, {
    models: models.map((m) => asAnswered(m.model_id === q.id ? shown : m)),
    selectedModelId: q.id,
  });
  seed(ui.useLoraStore, { stack: q.stack ?? [] });
  const html = ui.renderToStaticMarkup(ui.createElement(ui.LoraDrawer, {}));
  result.drawers.push({
    id: q.id,
    mode: q.mode ?? null,
    tag: q.tag ?? null,
    family: entry.engine_family ?? null,
    stack: (q.stack ?? []).map((s) => s.id),
    refused: html.includes("data-lora-refused"),                 // the family-level refusal: this route takes no list at all
    applied: html.includes("data-lora-applied"),                 // "The core applies this stack" (every member a verdict `fit`)
    doorRefused: html.includes("data-lora-door-refused"),        // the core refused at least one stacked adapter (Z-216)
    doorUnasked: html.includes("data-lora-door-unasked"),        // nothing was said about the stack: nothing is promised
  });
}

for (const q of request.offers ?? []) {
  const verdicts = q.verdicts ?? {};
  const asAnswered = (m) =>
    verdicts[m.model_id] ? { ...m, core_verdicts: { ...(m.core_verdicts ?? {}), ...verdicts[m.model_id] } } : m;
  const list = ui.filterLoras(models.map(asAnswered), { family: q.family ?? null, scope: q.scope ?? "all" });
  result.offers.push({ family: q.family ?? null, scope: q.scope ?? "all", tag: q.tag ?? null, ids: list.map((m) => m.model_id) });
}

process.stdout.write(JSON.stringify(result));
