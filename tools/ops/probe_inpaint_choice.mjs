// CPU-only probe for the frontend side of the inpaint engine path (BOARD Z-022):
//   frontend/src/store/useModelStore.ts  canInpaint / chooseInpaintModel: which checkpoint the mask editor
//                                        redraws with, and the words it uses when none can
//   frontend/src/lib/jobFeatures.ts      the "inpaint_applied" flag of a finished job
//   frontend/src/store/useZethusStore.ts a repaint reports the size of its picture (resultSize), like an upscale
// The editor's footer, the stage and the apply event need a browser; those are checked in the real UI
// (screenshots under outputs/receipts/ui/z022_*.png).
//
//   node tools/ops/probe_inpaint_choice.mjs
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });

async function load(entry, name) {
  const out = path.join(tempDir, `${name}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [path.join(root, "frontend", "src", ...entry)],
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": path.join(root, "frontend", "src") },     // the app's own "@/..." imports
    outfile: out,
    logLevel: "silent",
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

const models = await load(["store", "useModelStore.ts"], "inpaintChoiceModels");
const features = await load(["lib", "jobFeatures.ts"], "inpaintChoiceFeatures");
const zethus = await load(["store", "useZethusStore.ts"], "inpaintChoiceZethus");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}

/** A catalogue entry shaped like the gateway's (backend/app/engine/engine_bridge.describe_model). */
function entry(id, over = {}) {
  return {
    model_id: id, file: `${id}.safetensors`, relative_path: `x/${id}.safetensors`, family: "qwen_2_1", quant: "int8_convrot",
    size_gb: 7, kind: "image", engine_family: "qwen21_turbo", runnable: true, role: "checkpoint",
    features: { prompt_enhancer: "ready", rgba: "ready", inpaint: "ready" }, ...over,
  };
}
const turbo = entry("qwen-turbo");
const base = entry("qwen-base");
const video = entry("wan-video", { family: "wan_2_2", kind: "video", engine_family: "wan", features: { prompt_enhancer: "none", rgba: "none", inpaint: "none" } });
const soon = entry("krea-soon", { features: { prompt_enhancer: "pending", inpaint: "pending" } });
const noPipeline = entry("new-image-model", { runnable: false, engine_family: null });
const encoder = entry("text-encoder", { role: "raw", kind: null, runnable: false, features: undefined });
const catalogue = [video, soon, noPipeline, encoder, turbo, base];

// --- canInpaint --------------------------------------------------------------------------------------------------
check("canInpaint: a runnable checkpoint whose inpaint is ready", models.canInpaint(turbo) && models.canInpaint(base));
check("canInpaint: not a video model, not a pending one, not a model with no pipeline, not a raw file",
  !models.canInpaint(video) && !models.canInpaint(soon) && !models.canInpaint(noPipeline) && !models.canInpaint(encoder));
check("canInpaint: not an entry the gateway sent without features (an older gateway), not no entry at all",
  !models.canInpaint({ ...turbo, features: undefined }) && !models.canInpaint(null) && !models.canInpaint(undefined));
check("canInpaint: a ready inpaint on a raw file or a model with no pipeline does not count",
  !models.canInpaint({ ...turbo, role: "raw" }) && !models.canInpaint({ ...turbo, runnable: false }));

// --- chooseInpaintModel: which model redraws ------------------------------------------------------------------
const pick = (...ids) => models.chooseInpaintModel(catalogue, ids);
check("the first candidate that can repaint is used, and nothing is blocked",
  pick("qwen-base", "qwen-turbo").model?.model_id === "qwen-base" && pick("qwen-base", "qwen-turbo").blocker === null);
check("a candidate that cannot repaint is skipped for the next one (a video model selected, the still's own model after it)",
  pick("wan-video", "qwen-turbo").model?.model_id === "qwen-turbo");
check("an id the catalogue does not hold, null and undefined are skipped",
  pick(null, undefined, "gone", "qwen-base").model?.model_id === "qwen-base");
check("a pending model is skipped like a video model",
  pick("krea-soon", "qwen-turbo").model?.model_id === "qwen-turbo");

// --- chooseInpaintModel: the refusal and its words -----------------------------------------------------------
const blocked = pick("wan-video", null);
check("a video model: nothing repaints, the blocker names it and offers an installed model that can",
  blocked.model === null && blocked.blocker === "wan-video cannot repaint a picture." && blocked.alternative?.model_id === "qwen-turbo",
  JSON.stringify(blocked.blocker));
check("a pending model says 'yet' instead",
  pick("krea-soon").blocker === "krea-soon cannot repaint yet.", pick("krea-soon").blocker);
check("with no model selected or known the blocker says so",
  pick(null, "gone").blocker === "No model is selected." && pick().model === null);
const onlyVideo = models.chooseInpaintModel([video, encoder], ["wan-video"]);
check("with no installed model that can repaint, the blocker says that and offers nothing",
  onlyVideo.model === null && onlyVideo.alternative === null && onlyVideo.blocker === "wan-video cannot repaint a picture, and no installed model can.",
  JSON.stringify(onlyVideo.blocker));
check("an empty catalogue (not loaded yet) is its own message",
  models.chooseInpaintModel([], ["qwen-turbo"]).blocker === "The model list has not loaded yet.");
check("the alternative is never a model that cannot repaint",
  [pick("wan-video"), pick("krea-soon"), pick(null)].every((c) => c.alternative !== null && models.canInpaint(c.alternative)));

// --- the job's own report ------------------------------------------------------------------------------------
check("jobFeatures: inpaint_applied is read, and absent means false",
  features.parseJobFeatures({ inpaint_applied: true }).inpaintApplied === true
  && features.parseJobFeatures({}).inpaintApplied === false
  && features.parseJobFeatures({ inpaint_applied: "yes" }).inpaintApplied === false);

// Z-157: the engine times the rewrite (`prompt_plus.rewrite` -> "seconds", stamped by
// `engine_bridge.feature_outcome` as `prompt_enhancer_seconds`) and the panel used to answer with a
// constant range instead. The measured figure must survive the parse, and a non-measurement must not.
check("jobFeatures: prompt_enhancer_seconds is read as the rewrite's own time",
  features.parseJobFeatures({ prompt_enhancer_seconds: 4.16 }).promptEnhancerSeconds === 4.16
  && features.parseJobFeatures({ prompt_enhancer_seconds: 1.88 }).promptEnhancerSeconds === 1.88);
check("jobFeatures: no measurement reads as null, never as an instant rewrite",
  features.parseJobFeatures({}).promptEnhancerSeconds === null
  && features.parseJobFeatures({ prompt_enhancer_seconds: 0 }).promptEnhancerSeconds === null
  && features.parseJobFeatures({ prompt_enhancer_seconds: -1 }).promptEnhancerSeconds === null
  && features.parseJobFeatures({ prompt_enhancer_seconds: "4.16" }).promptEnhancerSeconds === null
  && features.parseJobFeatures({ prompt_enhancer_seconds: null }).promptEnhancerSeconds === null);

const deckSource = fs.readFileSync(path.join(root, "frontend", "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");
check("the deck shows the measured rewrite time, and no longer promises a fixed 20-40 s",
  deckSource.includes("Rewritten in {formatSeconds(rewrittenSeconds)}.")
  && deckSource.includes("lastRewriteSeconds")
  && !deckSource.includes("20-40 s"));

const record = (raw) => {
  zethus.useZethusStore.getState().recordJobOutcome(raw);
  return zethus.useZethusStore.getState().jobOutcome;
};
const repaint = record({ event: "job_completed", job_id: "j1", result: {
  image_url: "/outputs/videos/a.png", codec: "png", width: 1280, height: 720,
  features: { inpaint_applied: true, notes: ["Inpaint: repainted 5% of the picture"] } } });
check("a repaint reports the size of its picture (resultSize) and its note",
  repaint.resultSize?.width === 1280 && repaint.resultSize?.height === 720 && repaint.image === true
  && repaint.features.inpaintApplied === true && repaint.features.notes.length === 1);
const plain = record({ event: "job_completed", job_id: "j2", result: {
  image_url: "/outputs/videos/b.png", codec: "png", width: 1376, height: 768, features: { inpaint_applied: false, notes: [] } } });
check("an ordinary still has no resultSize (its shape is the one it was asked for)", plain.resultSize === null);
const enlarged = record({ event: "job_completed", job_id: "j3", result: {
  image_url: "/outputs/videos/c.png", codec: "png", mode: "fast4x", width: 5504, height: 3072 } });
check("an upscale still reports its size through the same field",
  enlarged.resultSize?.width === 5504 && enlarged.resultSize?.height === 3072);
const noSize = record({ event: "job_completed", job_id: "j4", result: {
  image_url: "/outputs/videos/d.png", codec: "png", features: { inpaint_applied: true, notes: [] } } });
check("a repaint that reports no size leaves the item's own", noSize.resultSize === null);

// The same field has to survive the terminal event the store records, not just the parser.
const promptPlusRun = record({ event: "job_completed", job_id: "j5", result: {
  image_url: "/outputs/videos/e.png", codec: "png",
  features: { prompt_enhancer_applied: true, prompt_used: "a rewrite", prompt_enhancer_seconds: 4.16, notes: [] } } });
check("a Prompt+ run carries what it wrote and how long it took",
  promptPlusRun.features.promptUsed === "a rewrite" && promptPlusRun.features.promptEnhancerSeconds === 4.16);
const noPromptPlus = record({ event: "job_completed", job_id: "j6", result: {
  image_url: "/outputs/videos/f.png", codec: "png", features: { prompt_enhancer_applied: false, notes: [] } } });
check("a run without Prompt+ reports no rewrite time", noPromptPlus.features.promptEnhancerSeconds === null);

console.log(failures === 0 ? "ALL PASS" : `${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
