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
//   predicates  [{ mode, family }]              -> routeRefusesLoras / routeIsCore / routeRefusesCameraMove / coreFixedSampling
//   drawers     [{ id, mode, stack: [{id, weight}] }]  -> the drawer rendered with that checkpoint selected on that route
//   offers      [{ family, scope }]             -> filterLoras(models, { family, scope })
//
// ZETHUS_PROBE_FRONTEND=<dir> points the bundle at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
const require = createRequire(path.join(root, "frontend", "package.json"));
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
  nodePaths: [path.join(root, "frontend", "node_modules")],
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
    fixedSampling: ui.coreFixedSampling(route),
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
  seed(ui.useModelStore, { models: models.map((m) => (m.model_id === q.id ? shown : m)), selectedModelId: q.id });
  seed(ui.useLoraStore, { stack: q.stack ?? [] });
  const html = ui.renderToStaticMarkup(ui.createElement(ui.LoraDrawer, {}));
  result.drawers.push({
    id: q.id,
    mode: q.mode ?? null,
    family: entry.engine_family ?? null,
    stack: (q.stack ?? []).map((s) => s.id),
    refused: html.includes("data-lora-refused"),
    applied: html.includes("data-lora-applied"),
  });
}

for (const q of request.offers ?? []) {
  const list = ui.filterLoras(models, { family: q.family ?? null, scope: q.scope ?? "all" });
  result.offers.push({ family: q.family ?? null, scope: q.scope ?? "all", ids: list.map((m) => m.model_id) });
}

process.stdout.write(JSON.stringify(result));
