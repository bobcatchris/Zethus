// CPU-only probe for the Composer's model list, frontend/src/store/useModelStore.ts. It is run by
// tools/ops/probe_model_list.py, which hands over the catalogue the gateway serves (GET /api/v1/models) and
// the ids it expects on each side of the checkpoint / raw divide:
//
//   node tools/ops/probe_model_list.mjs Temp/model_list_catalogue.json
//
// The list itself (rows, the switch, the greyed raw files) needs a browser; that is checked in the real UI
// (see BOARD Z-021).
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const handoff = process.argv[2];
if (!handoff) {
  console.log("FAIL  usage: node tools/ops/probe_model_list.mjs <catalogue.json> (run tools/ops/probe_model_list.py)");
  process.exit(2);
}
const data = JSON.parse(fs.readFileSync(handoff, "utf8"));

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, "modelList.bundle.mjs");
await esbuild.build({
  entryPoints: [path.join(root, "frontend", "src", "store", "useModelStore.ts")],
  bundle: true,
  platform: "node",
  format: "esm",
  outfile: out,
  alias: { "@": path.join(root, "frontend", "src") },     // the store's own "@/..." value imports (samplingChoice since Z-184); a bare bundle cannot resolve them
  logLevel: "silent",
});
const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
const store = lib.useModelStore;

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const ids = (list) => list.map((m) => m.model_id);
const same = (a, b) => JSON.stringify([...a].sort()) === JSON.stringify([...b].sort());

/** Serve a catalogue to the store, as the gateway would, and let it fetch. */
async function load(models) {
  globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ models, ckpts_dir: "ckpts" }) });
  await store.getState().fetchModels();
  return store.getState();
}

const models = data.models;
const checkpoints = models.filter((m) => data.checkpoints.includes(m.model_id));
const raws = models.filter((m) => data.raw.includes(m.model_id));
// a LoRA adapter (role "lora", Z-031) is a catalogue file the drawer stacks and not a checkpoint the studio renders with, so the store
// keeps it out of the default list with the raw files and counts it in what "Show all" would add (rawTotal / rawHidden)
const loras = models.filter((m) => (data.loras || []).includes(m.model_id));
const hideable = raws.length + loras.length;
check("the handoff carries checkpoints and raw files", checkpoints.length > 0 && raws.length > 0,
  `${checkpoints.length} checkpoints, ${raws.length} raw, ${loras.length} lora`);

// --- which entries are checkpoints ---------------------------------------------------------------------------
check("isCheckpoint: true for every checkpoint, false for every raw file and every LoRA adapter",
  checkpoints.every((m) => lib.isCheckpoint(m)) && raws.every((m) => !lib.isCheckpoint(m)) && loras.every((m) => !lib.isCheckpoint(m)));
check("isCheckpoint: an entry with no role (an older gateway) and no entry at all count as checkpoints",
  lib.isCheckpoint({ ...checkpoints[0], role: undefined }) && lib.isCheckpoint(null) && lib.isCheckpoint(undefined));

// --- the default list, "Show all", the filter ----------------------------------------------------------------
const plain = lib.listModels(models, "", false);
check("the default list is the checkpoints and nothing else", same(ids(plain.shown), data.checkpoints),
  `${ids(plain.shown).length} shown`);
check("the default list counts the raw files and adapters it hides", plain.rawTotal === hideable && plain.rawHidden === hideable,
  `${plain.rawTotal} / ${plain.rawHidden} (expected ${hideable}: ${raws.length} raw + ${loras.length} lora)`);
const all = lib.listModels(models, "", true);
check("Show all lists every file and hides none", all.shown.length === models.length && all.rawHidden === 0 && all.rawTotal === hideable,
  `${all.shown.length} of ${models.length}, hidden ${all.rawHidden}, total ${all.rawTotal}`);
check("the default list has no encoder, vocoder or segmenter in it",
  !plain.shown.some((m) => /gemma|t5|qwen3|vocoder|sam_|matanyone|^model$|scene-emb|projection/i.test(m.model_id)),
  ids(plain.shown).join(", "));

const wanQuery = lib.listModels(models, "wan", false);
check("filter 'wan': the default list keeps the checkpoints that match, and says how many raw files also match",
  wanQuery.shown.every((m) => lib.isCheckpoint(m) && /wan/i.test([m.model_id, m.file, m.family, m.quant, m.relative_path].join(" ")))
    && wanQuery.rawHidden === models.filter((m) => !lib.isCheckpoint(m) && /wan/i.test([m.model_id, m.file, m.family, m.quant, m.relative_path].join(" "))).length,
  `${wanQuery.shown.length} shown, ${wanQuery.rawHidden} hidden`);
const encoderQuery = lib.listModels(models, "  GEMMA ", false);
check("filter '  GEMMA ': case and spaces do not matter; nothing is listed and the raw matches are counted",
  encoderQuery.shown.length === 0 && encoderQuery.rawHidden > 0, `${encoderQuery.shown.length} / ${encoderQuery.rawHidden}`);
check("the same filter with Show all lists those raw files",
  lib.listModels(models, "gemma", true).shown.length === encoderQuery.rawHidden);

// --- grouping -------------------------------------------------------------------------------------------------
const groupsDefault = lib.groupModels(plain.shown);
check("default list groups: every row is a checkpoint, each appears once",
  groupsDefault.every((g) => g.models.every(lib.isCheckpoint))
    && groupsDefault.reduce((n, g) => n + g.models.length, 0) === data.checkpoints.length,
  groupsDefault.map((g) => `${g.label} ${g.models.length}`).join(", "));
const groupsAll = lib.groupModels(all.shown);
check("Show all: inside a family the checkpoints come before the raw files",
  groupsAll.every((g) => {
    const flags = g.models.map((m) => (lib.isCheckpoint(m) ? 0 : 1));
    return flags.every((f, i) => i === 0 || f >= flags[i - 1]);
  }));
const known = groupsAll.findIndex((g) => lib.FAMILY_ORDER.includes(g.label));
const firstUnknown = groupsAll.findIndex((g) => !lib.FAMILY_ORDER.includes(g.label));
check("Show all: the known families still come first, the folders of raw files after them",
  known === 0 && (firstUnknown === -1 || groupsAll.slice(0, firstUnknown).every((g) => lib.FAMILY_ORDER.includes(g.label))),
  groupsAll.map((g) => g.label).join(", "));

// --- what can be picked --------------------------------------------------------------------------------------
let s = await load(models);
check("showAll is off until it is switched on", s.showAll === false);
s.setShowAll(true);
check("setShowAll(true) switches the raw files on", store.getState().showAll === true);
store.getState().setShowAll(false);

check("the default model is a checkpoint, and the fast still one the studio opens on (Qwen 2.1 Turbo when installed)",
  lib.isCheckpoint(s.models.find((m) => m.model_id === s.selectedModelId)) && (data.default === null || s.selectedModelId === data.default),
  String(s.selectedModelId));
const first = s.selectedModelId;
const rawId = raws[0].model_id;
store.getState().selectModel(rawId);
check("a raw file cannot be picked", store.getState().selectedModelId === first, `${store.getState().selectedModelId} after picking ${rawId}`);
for (const r of raws) store.getState().selectModel(r.model_id);
check("none of the raw files can be picked", store.getState().selectedModelId === first);
store.getState().selectModel("not_in_the_catalogue");
check("an id the catalogue does not list cannot be picked", store.getState().selectedModelId === first);
const other = checkpoints.find((m) => m.model_id !== first);
if (other) {
  store.getState().selectModel(other.model_id);
  check("another checkpoint can be picked", store.getState().selectedModelId === other.model_id);
}

await load(models);
check("a rescan keeps a picked checkpoint", store.getState().selectedModelId === (other ? other.model_id : first));
store.setState({ selectedModelId: rawId });
await load(models);
check("a rescan does not keep a raw file as the active model: it falls back to the default",
  lib.isCheckpoint(store.getState().models.find((m) => m.model_id === store.getState().selectedModelId))
    && store.getState().selectedModelId === first, String(store.getState().selectedModelId));

store.setState({ selectedModelId: checkpoints.find((m) => m.kind === "image")?.model_id ?? first });
const video = store.getState().selectVideoModel();
const videoEntry = store.getState().models.find((m) => m.model_id === video);
check("selectVideoModel never lands on a raw file (raw files of unknown kind count as video)",
  videoEntry && lib.isCheckpoint(videoEntry) && videoEntry.kind === "video", String(video));

// --- shapes the gateway can take -----------------------------------------------------------------------------
const older = models.map(({ role, ...rest }) => rest);
s = await load(older);
check("a gateway that sends no role lists everything, as before",
  lib.listModels(older, "", false).shown.length === older.length && lib.listModels(older, "", false).rawTotal === 0);
check("...and still gets a default model", s.selectedModelId !== null);
store.setState({ selectedModelId: null });
await load(models.filter((m) => !lib.isCheckpoint(m)));
check("a weight store with raw files only: nothing to pick, no default, and the list says how many raw files exist",
  store.getState().selectedModelId === null && lib.listModels(raws, "", false).shown.length === 0
    && lib.listModels(raws, "", false).rawHidden === raws.length);
const pending = { ...raws.find((m) => m.kind === null), model_id: "later_image_model", kind: "image", runnable: false, role: "raw" };
store.setState({ selectedModelId: null });
await load([pending, ...checkpoints]);
check("a known model with no pipeline yet is raw, so it is never the default",
  store.getState().selectedModelId !== "later_image_model" && lib.isCheckpoint(store.getState().models.find((m) => m.model_id === store.getState().selectedModelId)));
await load([]);
check("an empty weight store: nothing selected", store.getState().selectedModelId === null);

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
