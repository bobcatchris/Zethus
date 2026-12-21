// CPU-only probe for Z-121's route and component badges in the model list:
//   frontend/src/types/zethus.ts        ModelInfo.route / ModelInfo.components (the gateway's shape)
//   frontend/src/store/useModelStore.ts routeOfModel / routeBadgeOf / routeTooltipOf / componentReadinessOf
//   frontend/src/components/models/ModelSelector.tsx  the NATIVE / HYBRID / WORKER badge and its width budget
//
// No browser: the real store module is bundled with esbuild and driven from node, with a stubbed `fetch` that
// answers like `GET /api/v1/models` does once ZCode-1's Z-113 publishes `route` and `components`. The two things
// worth pinning are the honesty rule (no route published -> no badge, never a guess) and the width budget the
// badge has to fit inside at 360 px.
//
//   node tools/ops/probe_model_routes_ui.mjs
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND
  ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND)
  : path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `modelRoutesUiProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

const storage = new Map();
globalThis.localStorage = {
  getItem: (key) => (storage.has(key) ? storage.get(key) : null),
  setItem: (key, value) => void storage.set(key, String(value)),
  removeItem: (key) => void storage.delete(key),
};

await esbuild.build({
  stdin: {
    contents: ['export * from "@/store/useModelStore";', 'export * from "@/types/zethus";'].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  define: {
    "import.meta.env.DEV": "false",
    "import.meta.env.VITE_ZETHUS_MOCK": '""',
  },
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let passes = 0;
let failures = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);

/** A catalogue row as GET /api/v1/models sends it, before and after Z-113. */
const model = (over = {}) => ({
  model_id: "ltx-2.5-22b-distilled_int8_convrot",
  file: "ltx_2_5/model.safetensors",
  relative_path: "ltx_2_5/model.safetensors",
  family: "ltx_video",
  quant: "int8_convrot",
  size_gb: 25.04,
  kind: "video",
  engine_family: "ltx25_distilled",
  runnable: true,
  role: "checkpoint",
  ...over,
});

const nativeRoute = {
  mode: "native",
  reason: "manifest qualifies ltx25_distilled on windows+gfx1100",
  qualification: "parity_verified",
  forced: false,
};

// =============================================================================================================
// 1. The route a row can badge
// =============================================================================================================
check(
  "no route published -> no route, no badge (an older gateway is not guessed at)",
  m.routeOfModel(model()) === null && m.routeBadgeOf(model()) === null,
  show([m.routeOfModel(model()), m.routeBadgeOf(model())])
);
check(
  "a null model or a raw file carries no route either",
  m.routeOfModel(null) === null && m.routeBadgeOf(undefined) === null && m.routeOfModel({}) === null
);
check(
  "the three modes badge as NATIVE / HYBRID / WORKER",
  m.routeBadgeOf(model({ route: { mode: "native", reason: "r" } })) === "NATIVE" &&
    m.routeBadgeOf(model({ route: { mode: "hybrid", reason: "r" } })) === "HYBRID" &&
    m.routeBadgeOf(model({ route: { mode: "legacy", reason: "r" } })) === "WORKER",
  show(
    ["native", "hybrid", "legacy"].map((mode) => m.routeBadgeOf(model({ route: { mode, reason: "r" } })))
  )
);
check(
  "an unknown mode word is not drawn as one of the three",
  m.routeBadgeOf(model({ route: { mode: "quantum", reason: "r" } })) === null,
  show(m.routeBadgeOf(model({ route: { mode: "quantum", reason: "r" } })))
);
check(
  "a route with no reason still badges (the word is the fact, the reason is the colour)",
  m.routeBadgeOf(model({ route: { mode: "native" } })) === "NATIVE"
);

// The drawn words. A `legacy` decision is a checkpoint nothing renders (the Python worker is gone, 2026-12-20), so its badge
// no longer says WORKER: the enum key stays (data-route, the tone), the word on the row is drawn from one table.
const labels = ["NATIVE", "HYBRID", "WORKER"].map((key) => m.ROUTE_BADGE_WORD[key]);
check(
  "the drawn badge words are NATIVE / HYBRID / NONE (nothing renders a checkpoint no core route takes)",
  JSON.stringify(labels) === JSON.stringify(["NATIVE", "HYBRID", "NONE"]),
  show(labels)
);
check(
  "every drawn badge fits the one fixed width (six characters of 9 px mono)",
  labels.every((label) => label.length <= 6),
  show(labels.map((label) => label.length))
);
const selectorSrc = fs.readFileSync(path.join(frontend, "src", "components", "models", "ModelSelector.tsx"), "utf8");
check(
  "the row draws its word from that table, not the enum key",
  selectorSrc.includes("{ROUTE_BADGE_WORD[routeBadge]}") && selectorSrc.includes('data-route={routeBadge}'),
  "ModelSelector.tsx"
);

// =============================================================================================================
// 2. The tooltip: the reason, the qualification, the override, the parts
// =============================================================================================================
let tip = m.routeTooltipOf(model({ route: nativeRoute }));
check(
  "the tooltip leads with the route in words, then the gateway's own reason",
  tip.startsWith("Native: the core renders this checkpoint") && tip.includes(nativeRoute.reason),
  show(tip)
);
check(
  "...and names the qualification the manifest granted",
  tip.includes("Qualification: parity_verified"),
  show(tip)
);
tip = m.routeTooltipOf(model({ route: { mode: "legacy", reason: "no manifest route for this family", forced: true } }));
check(
  "a forced route says an override decided it, not the manifest",
  tip.includes("No route: nothing renders this checkpoint") && !/Python inference worker/.test(tip) &&
    tip.includes("Forced by an environment override"),
  show(tip)
);
tip = m.routeTooltipOf(model({ route: { mode: "hybrid", reason: "text encoder stays on the compatibility path" } }));
check(
  "the hybrid tooltip says the core takes every stage under a historical label",
  tip.includes("Hybrid: the core takes every stage") && !/Python compatibility path/.test(tip),
  show(tip)
);
check(
  "a row with no route has an empty tooltip (nothing to say, so nothing is said)",
  m.routeTooltipOf(model()) === "" && m.routeTooltipOf(null) === ""
);

// =============================================================================================================
// 3. Component readiness (Z-113's `components`, which may be partial or absent)
// =============================================================================================================
const full = model({
  route: nativeRoute,
  components: {
    declared: 10,
    present: 10,
    local: 10,
    missing: [],
    manifest: "verified",
    routes: { text_encoder: "native", denoise: "native" },
  },
});
let readiness = m.componentReadinessOf(full);
check(
  "a full provenance block reads as declared / present / missing / manifest / routes",
  readiness?.declared === 10 &&
    readiness.present === 10 &&
    readiness.missing.length === 0 &&
    readiness.manifest === "verified" &&
    Object.keys(readiness.routes ?? {}).length === 2,
  show(readiness)
);
check(
  "the summary reads '10 of 10 components on disk · manifest verified'",
  m.componentSummaryOf(full) === "10 of 10 components on disk · manifest verified",
  m.componentSummaryOf(full)
);
check(
  "the tooltip carries the component line after the route",
  m.routeTooltipOf(full).endsWith("10 of 10 components on disk · manifest verified"),
  show(m.routeTooltipOf(full))
);

const partial = m.componentReadinessOf(model({ components: { declared: 9 } }));
check(
  "a partial block reads only what it carries (no invented present count)",
  partial?.declared === 9 && partial.present === null && partial.missing.length === 0,
  show(partial)
);
check(
  "...and its summary says '9 components declared'",
  m.componentSummaryOf(model({ components: { declared: 9 } })) === "9 components declared",
  m.componentSummaryOf(model({ components: { declared: 9 } }))
);

check(
  "'local' stands in for 'present' when the gateway counts local files instead",
  m.componentReadinessOf(model({ components: { declared: 10, local: 7 } }))?.present === 7,
  show(m.componentReadinessOf(model({ components: { declared: 10, local: 7 } })))
);
check(
  "missing components are named",
  m.componentSummaryOf(model({ components: { declared: 10, present: 9, missing: ["vocoder"] } })).includes(
    "missing: vocoder"
  ),
  m.componentSummaryOf(model({ components: { declared: 10, present: 9, missing: ["vocoder"] } }))
);
check(
  "an empty or absent components block reads as nothing",
  m.componentReadinessOf(model()) === null &&
    m.componentReadinessOf(model({ components: {} })) === null &&
    m.componentSummaryOf(model()) === "",
  show([m.componentReadinessOf(model()), m.componentReadinessOf(model({ components: {} }))])
);
check(
  "a components block of the wrong shape does not throw or invent numbers",
  m.componentReadinessOf(model({ components: { declared: "ten", present: null, missing: "vocoder" } })) === null,
  show(m.componentReadinessOf(model({ components: { declared: "ten" } })))
);

// =============================================================================================================
// 4. The width budget: the badge has to fit at 360 px without pushing the row out
// =============================================================================================================
check(
  "the row's furniture plus the badge plus a readable id fits inside 360 px",
  m.MODEL_ROW_FIXED_PX + m.ROUTE_BADGE_PX + m.MIN_NAME_PX <= 360,
  show({
    fixed: m.MODEL_ROW_FIXED_PX,
    badge: m.ROUTE_BADGE_PX,
    name: m.MIN_NAME_PX,
    total: m.MODEL_ROW_FIXED_PX + m.ROUTE_BADGE_PX + m.MIN_NAME_PX,
  })
);
check(
  "the badge is the 44 px its six characters need and no more",
  m.ROUTE_BADGE_PX === 44 && m.ROUTE_BADGE_PX <= 6 * 6 + 8,
  show(m.ROUTE_BADGE_PX)
);
check(
  "...which leaves the id at least 148 px at 360 px (truncating, never overflowing)",
  360 - m.MODEL_ROW_FIXED_PX - m.ROUTE_BADGE_PX >= 148,
  show(360 - m.MODEL_ROW_FIXED_PX - m.ROUTE_BADGE_PX)
);

// =============================================================================================================
// 5. Brand purity (Operating Law 7) - the badge, its headlines and the tooltips
// =============================================================================================================
const BANNED = ["zethus", "zethus", "kokon", "comfyui", "automatic1111", "sd-webui"];
const uiText = [
  ...labels,
  m.routeTooltipOf(model({ route: nativeRoute, components: { declared: 10, present: 10 } })),
  m.routeTooltipOf(model({ route: { mode: "hybrid", reason: "text encoder stays on the compatibility path" } })),
  m.routeTooltipOf(model({ route: { mode: "legacy", reason: "no manifest route", forced: true } })),
].join(" ");
check(
  "every badge, headline and tooltip line is brand-pure",
  BANNED.every((term) => !uiText.toLowerCase().includes(term)),
  uiText
);

// =============================================================================================================
// 6. The catalogue the store actually holds: a stubbed GET /api/v1/models
// =============================================================================================================
const catalogue = [
  model({
    model_id: "ltx-2.5-22b-distilled_int8_convrot",
    route: nativeRoute,
    components: { declared: 10, present: 10, manifest: "verified" },
  }),
  model({
    model_id: "qwen-image-2.1-turbo-int8-convrot",
    family: "qwen_2_1",
    kind: "image",
    quant: "int8_convrot",
    engine_family: "qwen21_turbo",
    route: { mode: "legacy", reason: "no manifest route for qwen21_turbo" },
  }),
  model({
    model_id: "ltx-2.5-22b-hybrid_probe",
    route: { mode: "hybrid", reason: "text encoder stays on the compatibility path" },
  }),
  // an older gateway row: no route, no components at all
  model({ model_id: "wan-2.2-14b-bf16", family: "wan_2_2", quant: "bf16", engine_family: "wan_2_2" }),
];

globalThis.fetch = async (url) => {
  if (String(url).includes("/api/v1/models")) {
    return { ok: true, status: 200, json: async () => ({ models: catalogue, ckpts_dir: "S:\\Zethus\\ckpts" }) };
  }
  return { ok: false, status: 404, json: async () => ({}) };
};

await m.useModelStore.getState().fetchModels();
const held = m.useModelStore.getState().models;
check(
  "the store keeps the catalogue as the gateway sent it (four rows, routes and all)",
  held.length === 4 && held.filter((row) => row.route !== undefined).length === 3,
  show(held.map((row) => [row.model_id, row.route?.mode]))
);
check(
  "each row badges from what it publishes: NATIVE, WORKER, HYBRID, and no badge on the old row",
  held.map((row) => m.routeBadgeOf(row)).join(",") === "NATIVE,WORKER,HYBRID,",
  show(held.map((row) => m.routeBadgeOf(row)))
);
check(
  "a row without a route is still listed and still selectable (nothing is hidden for lacking provenance)",
  (() => {
    const view = m.listModels(held, "", false);
    const wan = held.find((row) => row.model_id === "wan-2.2-14b-bf16");
    return view.shown.length === 4 && wan !== undefined && m.isCheckpoint(wan) && m.isRunnable(wan);
  })(),
  show(m.listModels(held, "", false).shown.map((row) => row.model_id))
);
check(
  "the default pick is still a runnable checkpoint, route or no route",
  m.useModelStore.getState().selectedModelId === "qwen-image-2.1-turbo-int8-convrot",
  show(m.useModelStore.getState().selectedModelId)
);
check(
  "the tooltip works off the row the store holds, not a copy",
  (() => {
    const row = held.find((entry) => entry.model_id === "ltx-2.5-22b-distilled_int8_convrot");
    const text = m.routeTooltipOf(row);
    return text.includes(nativeRoute.reason) && text.includes("10 of 10 components on disk");
  })(),
  show(m.routeTooltipOf(held[0]))
);

console.log(`\n${passes} PASS / ${failures} FAIL`);
if (failures > 0) process.exitCode = 1;
