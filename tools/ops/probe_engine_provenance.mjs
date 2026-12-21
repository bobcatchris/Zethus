// CPU-only probe for Z-119's engine pill and per-shot receipt:
//   frontend/src/lib/engineKind.ts       which engine the gateway says is running (native / hybrid / python / unknown)
//   frontend/src/lib/engineProvenance.ts how a shot's route and component breakdown are read, merged and worded
//   frontend/src/store/useStudioStore.ts the four provenance fields a StudioItem keeps, and whether they survive a save
//
// No browser, no gateway: the real modules are bundled with esbuild and driven from node. The health bodies below
// are the shapes `GET /api/v1/system/health` publishes today (`engine_kind`, `native_core`, `native_routes` from
// Z-102) and the route payloads are `RouteDecision.as_dict()`'s (`{mode, reason, forced, ...}`).
//
//   node tools/ops/probe_engine_provenance.mjs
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
const out = path.join(tempDir, `engineProvenanceProbe.${process.pid}.bundle.mjs`);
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
    contents: [
      'export * from "@/lib/engineKind";',
      'export * from "@/lib/cardFree";',
      'export * from "@/lib/engineProvenance";',
      'export { useStudioStore, newStudioItemId } from "@/store/useStudioStore";',
      'export { readStored, toStored } from "@/lib/sessions";',
    ].join("\n"),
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

// =============================================================================================================
// 1. The engine pill: four modes, from what /api/v1/system/health actually publishes
// =============================================================================================================
const identity = (health) => m.engineIdentity(m.resolveEngineKind(health));

// the gateway's wire word for "no core connected" is still python_worker (its default); nothing renders without a core since the
// Python engine left (2026-12-20), so the pill says what is true of that state: no core.
const pythonGateway = { engine_kind: "python_worker", worker_pid: 4212, torch: "2.9.0+rocm6.4" };
let id = identity(pythonGateway);
check(
  "a gateway up with no core connected reads 'No Core', declared, and its detail says nothing can run",
  id.kind === "python" && id.label === "No Core" && id.declared === true && id.field === "engine_kind" &&
    /no native core connected/i.test(id.detail) && !/Python/i.test(id.label + id.detail),
  show(id)
);

id = identity({ engine_kind: "native_core", native_core: { connected: true } });
check(
  "a gateway declaring the native core with the core connected reads 'Native Core'",
  id.kind === "native" && id.label === "Native Core" && id.declared === true,
  show(id)
);

id = identity({ engine_kind: "hybrid", native_core: { connected: true } });
check(
  "a gateway declaring hybrid reads 'Hybrid Core'",
  id.kind === "hybrid" && id.label === "Hybrid Core" && id.declared === true && id.field === "engine_kind",
  show(id)
);

id = identity({});
check(
  "a gateway that answered but named nothing reads 'Engine Unknown' with no claim",
  id.kind === "unknown" && id.label === "Engine Unknown" && id.declared === false && id.field === null,
  show(id)
);
id = identity(null);
check(
  "an unreachable gateway reads 'Engine Unknown' too (no stale claim)",
  id.kind === "unknown" && id.label === "Engine Unknown" && id.declared === false,
  show(id)
);

// -- the hybrid case the directive names: a core connected alongside the Python worker ----------------------
id = identity({ engine_kind: "python_worker", native_core: { connected: true }, worker_pid: 4212 });
check(
  "a connected core beside a gateway that declares the Python worker reads 'Hybrid Core'",
  id.kind === "hybrid" && id.declared === true && id.coreConnected === true,
  show(id)
);
check(
  "...and its detail says the manifest, not the pill, decides which engine runs a job",
  id.detail.includes("route manifest") && id.detail.includes("native_core.connected"),
  id.detail
);

id = identity({ worker_pid: 4212, native_core: { connected: true } });
check(
  "a connected core with nothing declared is still hybrid (the connection is the published fact)",
  id.kind === "hybrid" && id.declared === true && id.field === "native_core.connected",
  show(id)
);

id = identity({ engine_kind: "python_worker", native_routes: { core_connected: true, core_families: ["model.ltx25"] } });
check(
  "a gateway publishing only native_routes.core_connected is read the same way",
  id.kind === "hybrid" && id.coreConnected === true && id.field === "native_routes.core_connected",
  show(id)
);
check(
  "...and the qualified family count rides on the identity and its detail",
  id.nativeFamilies === 1 && id.detail.includes("1 family qualified"),
  show({ families: id.nativeFamilies, detail: id.detail })
);

id = identity({ engine_kind: "python_worker", native_core: { connected: true }, native_routes: { core_families: ["a", "b"] } });
check(
  "two qualified families read '2 families qualified'",
  id.nativeFamilies === 2 && id.detail.includes("2 families qualified"),
  id.detail
);

id = identity({ engine_kind: "python_worker", native_core: { engine_kind: "hybrid", connected: true } });
check(
  "a core that calls itself hybrid makes the gateway hybrid",
  id.kind === "hybrid" && id.field === "native_core.engine_kind",
  show(id)
);

// -- the live gateway's own shape: native_core.connected is a constant false (ZCode-2, Z-100) ----------------
id = identity({
  engine_kind: "python_worker",
  native_core: { connected: false },
  native_routes: { core_connected: true, core_families: ["model.ltx25_distilled"] },
});
check(
  "a hardcoded native_core.connected=false does not hide a core the route probe reports connected (Z-100)",
  id.kind === "hybrid" && id.coreConnected === true && id.field === "native_routes.core_connected",
  show(id)
);
check(
  "...and the disagreement is reported, not silently resolved",
  id.coreConflict === true && id.detail.includes("disagree") && id.detail.includes("native_routes.core_connected"),
  id.detail
);

id = identity({
  engine_kind: "native_core",
  native_core: { connected: false },
  native_routes: { core_connected: true },
});
check(
  "a declared native engine is honoured when the measured probe says the core is up",
  id.kind === "native" && id.declared === true,
  show(id)
);

id = identity({
  engine_kind: "native_core",
  native_core: { connected: true },
  native_routes: { core_connected: false },
});
check(
  "...and the measured probe wins the other way too: a core it cannot reach is not drawn as native",
  id.kind === "unknown" && id.coreConflict === true,
  show(id)
);

// -- no false claims: a declared native engine over a disconnected core ------------------------------------
id = identity({ engine_kind: "native_core", native_core: { connected: false }, worker_pid: 4212 });
check(
  "a declared native engine with the core disconnected is NOT reported as 'Native Core'",
  id.kind === "python" && id.declared === false && id.field === "worker_pid",
  show(id)
);
id = identity({ engine_kind: "native_core", native_core: { connected: false } });
check(
  "...and with no worker evidence either it degrades to 'Engine Unknown' instead of a guess",
  id.kind === "unknown" && id.declared === false,
  show(id)
);
check(
  "...and the detail says the core it names is disconnected",
  id.detail.includes("disconnected"),
  id.detail
);

// -- the word itself ---------------------------------------------------------------------------------------
check(
  "'zethus-core' and 'legacy' are recognised as the engines they name",
  m.resolveEngineKind({ engine_kind: "zethus-core" }).kind === "native" &&
    m.resolveEngineKind({ engine_kind: "legacy" }).kind === "python",
  show({
    native: m.resolveEngineKind({ engine_kind: "zethus-core" }),
    python: m.resolveEngineKind({ engine_kind: "legacy" }),
  })
);
check(
  "a worker-scoped engine word is read too (worker.engine_kind)",
  m.resolveEngineKind({ worker: { engine_kind: "native" } }).field === "worker.engine_kind"
);
check(
  "with no declared word, worker_pid alone infers the Python worker",
  (() => {
    const r = m.resolveEngineKind({ worker_pid: 99 });
    return r.kind === "python" && r.declared === false && r.field === "worker_pid";
  })()
);
check(
  "with no declared word, a torch build alone infers the Python worker",
  (() => {
    const r = m.resolveEngineKind({ torch: "2.9.0" });
    return r.kind === "python" && r.field === "torch";
  })()
);
check(
  "the four labels are exactly the four the directive names",
  JSON.stringify([
    m.engineIdentity({ kind: "native", declared: true, field: "engine_kind" }).label,
    m.engineIdentity({ kind: "hybrid", declared: true, field: "engine_kind" }).label,
    m.engineIdentity({ kind: "python", declared: true, field: "engine_kind" }).label,
    m.engineIdentity({ kind: "unknown", declared: false, field: null }).label,
  ]) === JSON.stringify(["Native Core", "Hybrid Core", "No Core", "Engine Unknown"])
);
check(
  "the identity before the first health answer makes no claim",
  m.UNKNOWN_ENGINE.kind === "unknown" && m.UNKNOWN_ENGINE.declared === false && m.UNKNOWN_ENGINE.label === "Engine Unknown"
);

// -- brand purity (Operating Law 7) ------------------------------------------------------------------------
const BANNED = ["zethus", "zethus", "kokon", "comfyui", "automatic1111", "sd-webui"];
const labelsAndDetails = [
  m.engineIdentity({ kind: "native", declared: true, field: "engine_kind" }),
  m.engineIdentity({ kind: "hybrid", declared: true, field: "engine_kind", nativeFamilies: 2 }),
  m.engineIdentity({ kind: "python", declared: false, field: "worker_pid" }),
  m.engineIdentity({ kind: "unknown", declared: false, field: null, coreConnected: false }),
].map((entry) => `${entry.label} ${entry.detail}`);
check(
  "every pill label and detail is brand-pure",
  labelsAndDetails.every((text) => BANNED.every((term) => !text.toLowerCase().includes(term))),
  show(labelsAndDetails)
);

// -- the pill says what the card has free (owner msg-61: "5070 Ti - 13.8 GB free" in place of the engine's name) ------------------
console.log("\n# the top bar's pill reads the card, not the engine");
const card = m.parseCard({ total_mb: 15900, used_mb: 1800, free_mb: 14100, engine_mb: 1200, others_mb: 600, budget_mb: 15300, source: "nvidia-smi" });
const hw5070 = { vendor: "NVIDIA", backend: "cuda", device: "NVIDIA GeForce RTX 5070 Ti", total_vram_mb: 15900 };
const hw9070 = { vendor: "AMD", backend: "rocm", device: "AMD Radeon RX 9070 XT", total_vram_mb: 16304 };
const hybridId = m.engineIdentity({ kind: "hybrid", declared: true, field: "engine_kind" });
check(
  "the gateway's card block is read into megabytes",
  card !== null && card.freeMb === 14100 && card.totalMb === 15900 && card.usedMb === 1800 && card.engineMb === 1200 && card.othersMb === 600 && card.budgetMb === 15300,
  show(card)
);
check(
  "a missing, empty or unreadable card block is no reading",
  m.parseCard(null) === null && m.parseCard(undefined) === null && m.parseCard({}) === null && m.parseCard("x") === null &&
    m.parseCard({ total_mb: 0, free_mb: 0 }) === null && m.parseCard({ total_mb: "15900", free_mb: 14100 }) === null && m.parseCard({ total_mb: 15900, free_mb: -1 }) === null
);
check(
  "the figures the gateway leaves out are worked out from the ones it sent, never invented",
  (() => {
    const c = m.parseCard({ total_mb: 16000, free_mb: 10000 });
    return c !== null && c.usedMb === 6000 && c.engineMb === 0 && c.othersMb === 6000 && c.budgetMb === 10000;
  })()
);
check(
  "the card's name loses the vendor, the family word and the series prefix",
  m.topCardName(hw5070) === "5070 Ti" && m.topCardName(hw9070) === "9070 XT" && m.topCardName(null) === "" && m.topCardName({ device: "" }) === ""
);
check("a figure is gigabytes with one decimal, the unit the rest of the Studio uses", m.gb(14100) === "13.8" && m.gb(21280) === "20.8" && m.gb(0) === "0.0");
const view = m.pillView(hybridId, hw5070, card);
check("with a reading the pill says the card and what is free", view.label === "5070 Ti - 13.8 GB free" && view.tone === "ok", show(view));
check(
  "the engine's name is no longer the label; it is in the hover",
  !/Hybrid|Native|Worker/.test(view.label) && /Engine: Hybrid Core/.test(view.title),
  show(view)
);
check(
  "the hover says what holds the rest of the card and what one run can take",
  /This engine holds 1\.2 GB/.test(view.title) && /everything else \(the desktop, other programs\) holds 0\.6 GB/.test(view.title) && /A run can take up to 14\.9 GB/.test(view.title),
  view.title
);
check(
  "without a reading the pill names the card alone, and is not amber",
  m.pillView(hybridId, hw5070, null).label === "5070 Ti" && m.pillView(hybridId, hw5070, null).tone === "ok"
);
check(
  "with nothing answering at all it says so, dashed",
  (() => {
    const v = m.pillView(m.UNKNOWN_ENGINE, null, null);
    return v.label === "Engine unknown" && v.tone === "unknown";
  })()
);
check(
  "amber only when one run could take less than 2 GB",
  m.pillView(hybridId, hw5070, m.parseCard({ total_mb: 15900, free_mb: 1500, engine_mb: 0, budget_mb: 1500 })).tone === "low" &&
    m.pillView(hybridId, hw5070, m.parseCard({ total_mb: 15900, free_mb: 2100, engine_mb: 0, budget_mb: 2100 })).tone === "ok" &&
    view.tone === "ok"
);
check("the same card on the other vendor reads the same way", m.pillView(hybridId, hw9070, card).label === "9070 XT - 13.8 GB free");

const pillSrc = fs.readFileSync(path.join(frontend, "src", "components", "shell", "EngineStatusPill.tsx"), "utf8");
check(
  "the pill keeps its hooks (data-engine-pill, data-kind, role=status) and prints the view's label",
  /data-engine-pill/.test(pillSrc) && /data-kind=\{engine\.kind\}/.test(pillSrc) && /role="status"/.test(pillSrc) && /\{view\.label\}/.test(pillSrc) && /pillView\(engine, hardware, card\)/.test(pillSrc)
);
const engineStoreSrc = fs.readFileSync(path.join(frontend, "src", "store", "useEngineStore.ts"), "utf8");
check(
  "the store asks for the card only while the tab is in view, and keeps the last reading while it is not",
  /document\.visibilityState !== "hidden"/.test(engineStoreSrc) && /"\/api\/v1\/system\/health\?card=1"/.test(engineStoreSrc) &&
    /card: inView \? parseCard\(health\.card\) : state\.card/.test(engineStoreSrc)
);
const gatewayMain = fs.readFileSync(path.join(root, "backend", "app", "main.py"), "utf8");
check(
  "the gateway reads the card only when asked (?card=1), off the event loop, through the engine's own reader (the one a job's start uses)",
  /async def system_health\(card: bool = False\)/.test(gatewayMain) && /if card:\s*\n\s*health\["card"\] = await _card_now\(\)/.test(gatewayMain) &&
    /await asyncio\.to_thread\(engine_bridge\.with_live_card, worker_block, worker_pid=getattr\(state\.proc, "pid", None\)\)/.test(gatewayMain)
);

// =============================================================================================================
// 2. The shot's receipt: reading route_selected and job_completed, merging, wording
// =============================================================================================================
// route_selected: {"event":"route_selected","job_id":"j1","route":{"mode":"native","reason":"...","forced":false}}
const routeNative = m.readProvenance({
  event: "route_selected",
  job_id: "j1",
  route: { mode: "native", reason: "manifest qualifies ltx25_distilled on windows+gfx1100", forced: false },
});
check(
  "a route_selected payload gives the mode and the gateway's reason",
  routeNative?.executionMode === "native" &&
    routeNative.routeReason === "manifest qualifies ltx25_distilled on windows+gfx1100",
  show(routeNative)
);

const routeHybrid = m.readProvenance({
  event: "route_selected",
  job_id: "j2",
  route: { mode: "hybrid", reason: "text encoder stays on the compatibility path", forced: true },
});
check(
  "a hybrid route reads as hybrid",
  routeHybrid?.executionMode === "hybrid" && routeHybrid.routeReason.includes("compatibility"),
  show(routeHybrid)
);

// job_completed from the core (mock_core's own payload shape): the report nested under result
const completed = m.readProvenance({
  event: "job_completed",
  job_id: "j2",
  result: {
    execution_mode: "hybrid",
    component_routes: { text_encoder: "python_compatibility", denoise: "native", vae_decode: "native" },
    kernel_ids: ["gemm.convrot.v1", "rmsnorm.v1"],
  },
});
check(
  "a job_completed report gives the mode, the component routes and the kernel ids",
  completed?.executionMode === "hybrid" &&
    completed.componentRoutes?.text_encoder === "python_compatibility" &&
    completed.componentRoutes?.denoise === "native" &&
    completed.kernelIds?.length === 2,
  show(completed)
);
check(
  "the compatibility path keeps the gateway's own word",
  completed?.componentRoutes?.text_encoder === "python_compatibility",
  show(completed?.componentRoutes)
);

const flat = m.readProvenance({
  execution_mode: "legacy",
  component_routes: { denoise: "python" },
  kernel_ids: ["k1"],
});
check(
  "the same fields at the top level read the same way",
  flat?.executionMode === "legacy" && flat.componentRoutes?.denoise === "python" && flat.kernelIds?.[0] === "k1",
  show(flat)
);
check(
  "the worker's spellings of its own mode land on 'legacy'",
  m.readProvenance({ execution_mode: "python_worker" })?.executionMode === "legacy" &&
    m.readProvenance({ execution_mode: "worker" })?.executionMode === "legacy",
  show([
    m.readProvenance({ execution_mode: "python_worker" }),
    m.readProvenance({ execution_mode: "worker" }),
  ])
);
check(
  "an unknown mode word is not guessed at (the reason still comes through)",
  (() => {
    const p = m.readProvenance({ execution_mode: "quantum", route: { reason: "nobody knows" } });
    return p?.executionMode === undefined && p.routeReason === "nobody knows";
  })()
);
check(
  "an object carrying none of it reads as no provenance",
  m.readProvenance({}) === null && m.readProvenance(null) === null && m.readProvenance("nope") === null
);

// -- merging the announcement with the terminal report -----------------------------------------------------
const merged = m.mergeProvenance(routeHybrid, completed);
check(
  "the announcement's reason and the report's components are merged, not replaced",
  merged?.executionMode === "hybrid" &&
    merged.routeReason.includes("compatibility path") &&
    merged.componentRoutes?.denoise === "native" &&
    merged.kernelIds?.length === 2,
  show(merged)
);
const kept = m.mergeProvenance(merged, { executionMode: "native" });
check(
  "a later report wins field by field and does not erase what it did not mention",
  kept?.executionMode === "native" &&
    kept.routeReason === merged?.routeReason &&
    kept.componentRoutes?.denoise === "native" &&
    kept.kernelIds?.length === 2,
  show(kept)
);
check(
  "merging two nothings is nothing",
  m.mergeProvenance(null, null) === null && m.mergeProvenance(undefined, undefined) === null
);
check(
  "a lone announcement survives a null report",
  m.mergeProvenance(routeNative, null)?.executionMode === "native"
);

// -- wording -----------------------------------------------------------------------------------------------
check(
  "the pill's word is Native / Hybrid / Worker",
  m.provenanceLabel({ executionMode: "native" }) === "Native" &&
    m.provenanceLabel({ executionMode: "hybrid" }) === "Hybrid" &&
    m.provenanceLabel({ executionMode: "legacy" }) === "Worker",
  show(["native", "hybrid", "legacy"].map((mode) => m.provenanceLabel({ executionMode: mode })))
);
check(
  "a shot with no mode gets no word (no pill rather than a guess)",
  m.provenanceLabel({}) === null && m.provenanceLabel(null) === null
);
check(
  "a component route reads as Native / Python compatibility",
  m.routePlaceLabel("native") === "Native" &&
    m.routePlaceLabel("python_compatibility") === "Python compatibility" &&
    m.routePlaceLabel("python") === "Python compatibility" &&
    m.routePlaceLabel("") === "Not reported",
  show(["native", "python_compatibility", "python", ""].map(m.routePlaceLabel))
);

const rows = m.receiptRows(completed);
check(
  "the receipt lists native components first, then the compatibility path, alphabetical inside each",
  JSON.stringify(rows.map((row) => `${row.component}:${row.where}`)) ===
    JSON.stringify([
      "denoise:Native",
      "vae_decode:Native",
      "text_encoder:Python compatibility",
    ]),
  show(rows)
);
check(
  "the rows mark the compatibility ones for the amber tone",
  rows.filter((row) => row.compatibility).map((row) => row.component).join(",") === "text_encoder",
  show(rows)
);
check(
  "the counts agree with the rows",
  m.nativeComponentCount(completed) === 2 && m.compatibilityComponentCount(completed) === 1,
  show([m.nativeComponentCount(completed), m.compatibilityComponentCount(completed)])
);
check(
  "a receipt with no component routes has no rows and no counts",
  m.receiptRows(routeNative).length === 0 &&
    m.nativeComponentCount(routeNative) === 0 &&
    m.compatibilityComponentCount(routeNative) === 0
);

const hybridDetail = m.provenanceDetail(merged);
check(
  "the hybrid detail names the split and the reason",
  hybridDetail.includes("shared this shot") &&
    hybridDetail.includes("2 components native") &&
    hybridDetail.includes("1 on the Python compatibility path") &&
    hybridDetail.includes("2 kernel ids") &&
    hybridDetail.includes("Route: text encoder stays on the compatibility path"),
  hybridDetail
);
check(
  "the legacy detail says the Python worker rendered it",
  m.provenanceDetail({ executionMode: "legacy" }).includes("Python worker rendered this shot"),
  m.provenanceDetail({ executionMode: "legacy" })
);
// A receipt under the hybrid word whose every recorded component is the core's (or not used) is an all-core shot: the video lanes
// still label them hybrid. Only a receipt that names a component on the compatibility path says the two engines shared it.
const allCoreHybrid = {
  executionMode: "hybrid",
  componentRoutes: { text_encoder: "native", transformer: "native", video_vae: "native", audio_vae: "not_used" },
  kernelIds: ["hip.gemm", "hip.conv"],
};
const allCoreDetail = m.provenanceDetail(allCoreHybrid);
check(
  "an all-core shot under the hybrid word is not said to be shared with a Python worker",
  !/shared this shot|Python worker/i.test(allCoreDetail) && /Every recorded component ran on the native core/.test(allCoreDetail) &&
    allCoreDetail.includes("3 components native, 0 on the Python compatibility path."),
  allCoreDetail
);
check(
  "a receipt that names a compatibility component still says the two engines shared it (an older shot)",
  /shared this shot/.test(m.provenanceDetail({ executionMode: "hybrid", componentRoutes: { text_encoder: "python_compatibility", transformer: "native" } }))
);
check(
  "the pill's hybrid detail names no Python worker",
  !/Python worker/.test(m.engineIdentity({ kind: "hybrid", declared: true, field: "engine_kind" }).detail),
  m.engineIdentity({ kind: "hybrid", declared: true, field: "engine_kind" }).detail
);
check(
  "the native detail says every component ran on the core",
  m.provenanceDetail({ executionMode: "native" }).includes("Every component ran on the native core"),
  m.provenanceDetail({ executionMode: "native" })
);
check(
  "a shot with no provenance says so instead of inventing a mode",
  m.provenanceDetail(null).includes("did not report how this shot ran"),
  m.provenanceDetail(null)
);
check(
  "every receipt line is brand-pure",
  [hybridDetail, m.provenanceDetail({ executionMode: "legacy" }), m.provenanceDetail({ executionMode: "native" })]
    .every((text) => BANNED.every((term) => !text.toLowerCase().includes(term))),
  hybridDetail
);

// =============================================================================================================
// 3. The shot keeps its receipt: StudioItem persistence
// =============================================================================================================
const studio = m.useStudioStore;
const baseItem = {
  id: m.newStudioItemId(),
  type: "image",
  url: "/outputs/videos/probe_shot.png",
  thumbnailUrl: "/outputs/videos/probe_shot.png",
  prompt: "a lighthouse in fog",
  seed: 7,
  aspectRatio: "16:9",
  status: "generating",
};
studio.getState().addItem(baseItem);
check(
  "a fresh shot carries no provenance (nothing to claim yet)",
  m.provenanceOf(studio.getState().itemById(baseItem.id)) === null
);

studio.getState().updateItem(baseItem.id, { ...routeHybrid });
let stored = studio.getState().itemById(baseItem.id);
check(
  "the route announcement is written onto the shot while it renders",
  stored?.executionMode === "hybrid" && stored.routeReason.includes("compatibility path"),
  show({ mode: stored?.executionMode, reason: stored?.routeReason })
);

studio.getState().updateItem(baseItem.id, { status: "completed", ...merged });
stored = studio.getState().itemById(baseItem.id);
check(
  "the terminal report lands on the shot: mode, reason, component routes and kernel ids",
  stored?.executionMode === "hybrid" &&
    typeof stored.routeReason === "string" &&
    stored.componentRoutes?.text_encoder === "python_compatibility" &&
    stored.componentRoutes?.denoise === "native" &&
    stored.kernelIds?.length === 2,
  show(stored)
);
check(
  "the rest of the shot is untouched by the provenance patch",
  stored?.prompt === baseItem.prompt && stored.seed === 7 && stored.status === "completed" && stored.url === baseItem.url,
  show(stored)
);
check(
  "the stage reads the shot's receipt back out of the item",
  (() => {
    const read = m.provenanceOf(stored);
    return read?.executionMode === "hybrid" && m.provenanceLabel(read) === "Hybrid" && m.receiptRows(read).length === 3;
  })(),
  show(m.provenanceOf(stored))
);

// a saved session is what a page load reopens: the receipt has to survive the trip through storage
const state = studio.getState();
const saved = m.toStored(
  {
    sessionId: state.sessionId,
    sessionName: state.sessionName,
    sessionCreatedAt: state.sessionCreatedAt,
    items: state.items,
    activeItemId: state.activeItemId,
  },
  [],
  2
);
const reopened = m.readStored(JSON.parse(JSON.stringify(saved)));
const roundTripped = reopened.live?.items.find((item) => item.id === baseItem.id);
check(
  "the receipt survives being saved and read back (a page load reopens it)",
  roundTripped?.executionMode === "hybrid" &&
    roundTripped.componentRoutes?.text_encoder === "python_compatibility" &&
    roundTripped.kernelIds?.length === 2,
  show(roundTripped)
);

console.log(`\n${passes} PASS / ${failures} FAIL`);
if (failures > 0) process.exitCode = 1;
