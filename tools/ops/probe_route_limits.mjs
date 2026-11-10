// CPU-only probe for what a core route refuses (Z-177, Z-178, Z-179):
//   frontend/src/lib/routeLimits.ts   the predicate and the values a core route accepts
//   frontend/src/lib/stylePresets.ts  why the negative guard matters: every shipped style adds an avoidance clause
//   native/core/src/ipc_engine.cpp    the refusals themselves, which the module quotes
//
//   node tools/ops/probe_route_limits.mjs
//
// The point of the probe is that the Studio's claim and the core's behaviour are measured against the *same*
// source. Each predicate below is pinned to the sentence the core returns, and the deck is checked to send the
// neutral value rather than the one the panel happens to hold. If a route starts accepting a field, the sentence
// disappears from the core, the pin fails, and the corresponding warning has to go with it.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND
  ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND)
  : path.join(root, "frontend");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `routeLimits.${process.pid}.bundle.mjs`);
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
      'export * from "@/lib/stylePresets";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: { "import.meta.env.DEV": "false" },
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
const {
  routeIsCore, routeRefusesLoras, routeRefusesCameraMove, routeRefusesGuides, routeRefusesImages, coreFixedSampling,
  cameraMoveRefusal, CFG_REFUSAL, DENOISE_REFUSAL, NEGATIVE_REFUSAL, LORA_REFUSAL, GUIDES_REFUSAL, IMAGES_REFUSAL,
  imagesRefusal, H3_VALIDATOR_FAMILIES, routeFailsOnImages, routeMovesImagesToWorker, IMAGES_TO_WORKER_NOTE,
  routeHoldsFirstFrame, LAST_FRAME_TO_WORKER_NOTE, FIRST_FRAME_ON_CORE_NOTE,
  routeHoldsLastFrame, FIRST_FRAME_TO_WORKER_NOTE, FIRST_FRAME_ON_CORE_BASE, LAST_FRAME_ON_CORE_BASE, LAST_FRAME_ON_CORE_NOTE,
  BOTH_FRAMES_ON_CORE_NOTE, rackFrameNote,
  STYLE_PRESETS, composeStyledNegative,
  takesGuidance, takesNegativePrompt, stepsFixedByModel, stepsFixedReason,
} = m;

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

// Read as text with the line endings normalised: this checkout has core.autocrlf=true, and a `\n`-anchored pattern
// matches nothing in a CRLF file while still looking like a rule that holds (Z-234's lesson, learned the hard way).
const readSrc = (rel) => fs.readFileSync(path.join(root, rel), "utf8").replace(/\r\n/g, "\n");
const core = readSrc(path.join("native", "core", "src", "ipc_engine.cpp"));
const count = (pattern) => (core.match(pattern) ?? []).length;

console.log("# the core's refusals, still in its source");
// Both validators (validate_two_stage_job and validate_h3_job) carry each sentence, so each appears twice.
check("a LoRA list is refused, in both validators", count(/LoRAs\) are not defined by this route/g) === 2, String(count(/LoRAs\) are not defined by this route/g)));
check("a camera move is refused, in both validators", count(/camera move '.*' is not defined by this route/g) === 2);
check("a guide other than 1.0 is refused", count(/cfg must be 1\.0 for this route/g) >= 1, String(count(/cfg must be 1\.0 for this route/g)));
check("a partial denoise is refused", count(/denoising_strength is not defined by this route/g) >= 1);
check("negative conditioning is refused on the H3 route", count(/negative conditioning is not defined by this route/g) === 1);

console.log("\n# the module quotes the same sentences");
check("the LoRA sentence is the core's", LORA_REFUSAL.startsWith("conditioning inputs") && core.includes(LORA_REFUSAL));
check("the camera sentence is the core's, with the move in it", core.includes("the camera move '") && cameraMoveRefusal("tilt_up").includes("tilt_up"));
check("the CFG sentence is the core's", core.includes(CFG_REFUSAL));
check("the denoise sentence is the core's", core.includes(DENOISE_REFUSAL));
check("the negative sentence is the core's", core.includes(NEGATIVE_REFUSAL));
check("the guides sentence is the core's", core.includes(GUIDES_REFUSAL));

console.log("\n# which routes are core routes");
check("native and hybrid are core routes", routeIsCore({ mode: "native" }) === true && routeIsCore({ mode: "hybrid" }) === true);
check("legacy is not", routeIsCore({ mode: "legacy" }) === false);
check("an unpublished route makes no claim", routeIsCore(null) === false && routeIsCore(undefined) === false);
check("the LoRA and move predicates agree with it",
  routeRefusesLoras({ mode: "hybrid" }) === true && routeRefusesCameraMove({ mode: "hybrid" }) === true &&
  routeRefusesLoras({ mode: "legacy" }) === false && routeRefusesCameraMove({ mode: "legacy" }) === false);
check("a route that publishes camera_motion takes the move (M1-048), a forced one does not, and a LoRA stack is not affected",
  routeRefusesCameraMove({ mode: "hybrid", camera_motion: true }) === false && routeRefusesCameraMove({ mode: "hybrid", forced: true, camera_motion: true }) === true &&
  routeRefusesLoras({ mode: "hybrid", camera_motion: true }) === true);

console.log("\n# the values a core route accepts");
check("a core route fixes the guide at 1.0 and the denoise at 1.0", show(coreFixedSampling({ mode: "hybrid" })) === show({ cfg: 1, denoisingStrength: 1, negative: false }));
check("a legacy route fixes nothing", coreFixedSampling({ mode: "legacy" }) === null && coreFixedSampling(null) === null);

console.log("\n# which sampling controls a model uses (owner msg-59, msg-60, msg-61: a control it cannot use is not drawn)");
check("a core route takes no guidance and no negative prompt, whatever the family's guide is",
  takesGuidance({ mode: "hybrid" }, 3.5) === false && takesGuidance({ mode: "native" }, 4) === false &&
  takesNegativePrompt({ mode: "hybrid" }, 3.5) === false && takesNegativePrompt({ mode: "native" }, 4) === false);
check("a worker family whose own guide is above 1.0 takes both (Wan 2.2 3.5, Sulphur 4.0, Qwen Image Base 4.0)",
  [3.5, 4, 1.5].every((cfg) => takesGuidance({ mode: "legacy" }, cfg) === true && takesNegativePrompt({ mode: "legacy" }, cfg) === true));
check("a worker family that runs at 1.0 reads neither (the distilled and few-step recipes)",
  takesGuidance({ mode: "legacy" }, 1) === false && takesNegativePrompt({ mode: "legacy" }, 1) === false);
check("a catalogue that has not named the guidance makes no claim, so the control stays",
  [null, undefined, 0, -1, Number.NaN].every((cfg) => takesGuidance({ mode: "legacy" }, cfg) === true) && takesGuidance(null, undefined) === true);
check("the negative follows the guidance exactly (it is the unconditional half of guidance)",
  [null, 0, 1, 1.5, 3.5].every((cfg) => takesNegativePrompt({ mode: "legacy" }, cfg) === takesGuidance({ mode: "legacy" }, cfg)));

console.log("\n# which models fix the step count (owner msg-60, msg-61: the Steps row is locked there)");
check("a distilled or turbo solver fixes it, for the model's own sake",
  stepsFixedReason({ mode: "legacy" }, "qwen_image", "distilled_8_steps_ancestral") === "model" &&
  stepsFixedReason({ mode: "legacy" }, "qwen_image", "qwen21_turbo") === "model" && stepsFixedReason({ mode: "legacy" }, "sulphur", "distilled_8_steps_ancestral") === "model");
check("FastH3 Omni fixes it by name: its PDD heads were distilled for exactly 8 steps",
  stepsFixedReason({ mode: "hybrid" }, "h3_fasth3_omni", null) === "model" && stepsFixedReason({ mode: "hybrid" }, "h3_fasth3_omni_w4a8", null) === "model");
check("an LTX family on a core route fixes it for the model's sake (locked sigma schedules); the same family on the worker only by its own name",
  stepsFixedReason({ mode: "native" }, "ltx25_distilled", null) === "model" && stepsFixedReason({ mode: "hybrid" }, "ltx25_uncensored", null) === "model" &&
  stepsFixedReason({ mode: "legacy" }, "ltx25_uncensored", null) === null);
check("every other model on a core route is locked for the engine's sake until a native run shows a count of the user's honoured (the promise made with msg-61)",
  ["h3_fl2va", "h3_eros", "h3_ref2va", "h3_fl2va_w4a8"].every((family) => stepsFixedReason({ mode: "hybrid" }, family, null) === "engine") &&
  stepsFixedReason({ mode: "native" }, "wan22", "unipc") === "engine");
check("the old worker takes a count of its own: Wan 2.2 and the base H3 families routed there",
  stepsFixedReason({ mode: "legacy" }, "wan22", "unipc") === null && ["h3_fl2va", "h3_eros", "h3_ref2va"].every((family) => stepsFixedReason({ mode: "legacy" }, family, null) === null));
check("the boolean is the reason being present", ["model", "engine", null].every((reason) => {
  const probes = { model: [{ mode: "legacy" }, "qwen_image", "qwen21_turbo"], engine: [{ mode: "hybrid" }, "h3_eros", null], null: [{ mode: "legacy" }, "wan22", "unipc"] };
  const [route, family, solver] = probes[reason];
  return stepsFixedByModel(route, family, solver) === (reason !== null);
}));
check("an unpublished route and an unknown family make no claim", stepsFixedByModel(null, null, null) === false && stepsFixedByModel(undefined, undefined, undefined) === false);

console.log("\n# why the negative guard is the important one");
// Every shipped style appends an avoidance clause, so a style alone makes the negative non-empty. Without the
// guard, picking any style on an H3 checkpoint staged negative conditioning and the core failed the job.
check("every shipped style adds a negative clause", STYLE_PRESETS.every((style) => composeStyledNegative("", [style.id]) !== ""),
  show(STYLE_PRESETS.map((s) => [s.id, composeStyledNegative("", [s.id])]).filter(([, v]) => v === "")));
check("a style with an empty typed negative still composes one",
  composeStyledNegative("", ["moody-noir"]) !== "" && composeStyledNegative("", ["moody-noir"]).length > 0,
  composeStyledNegative("", ["moody-noir"]));

console.log("\n# the deck sends what the route takes");
const deck = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");
// Z-184 (3e8c246) wrapped the same decision in cfgForRequest(slider, pinned): the route's pin still wins when there is one,
// and "no choice" travels as 0. The pin below follows the real expression; probe_control_image_ui.mjs section 8 executes it.
check("the guide sent is the route's, not the slider's", /cfg: cfgInEffect/.test(deck) && /const cfgInEffect = cfgForRequest\(guidanceUsed \? cfgScale : null, coreSampling \? coreSampling\.cfg : null\)/.test(deck));
check("the denoise sent is the route's", /denoisingStrength: denoiseInEffect/.test(deck) && /const denoiseInEffect = coreSampling \? coreSampling\.denoisingStrength : denoisingStrength/.test(deck));
const guarded = (deck.match(/negativePrompt: (?:negativeInEffect|runNegative)\(styledNegative\)/g) ?? []).length;
check("every dispatch sends the guarded negative", guarded === 5, String(guarded));
check("an animate run guards by the checkpoint it lands on, not the selected one",
  (deck.match(/negativePrompt: runNegative\(styledNegative\)/g) ?? []).length === 2 &&
  /const runNegative = \(composed: string\) => \(takesNegativePrompt\(runModel\?\.route \?\? null, runFamilyCfg\) \? composed : ""\)/.test(deck) &&
  /const runGuidanceUsed = takesGuidance\(runModel\?\.route \?\? null, runFamilyCfg\)/.test(deck) &&
  /cfg: cfgForRequest\(runGuidanceUsed \? cfgScale : null, runCoreSampling \? runCoreSampling\.cfg : null\)/.test(deck));
check("the negative sent is the guarded one: a model that reads none is sent none",
  /const negativeInEffect = \(composed: string\) => \(negativeUsed \? composed : ""\)/.test(deck) &&
  /const negativeUsed = takesNegativePrompt\(selectedModel\?\.route \?\? null, familyRecipe\?\.cfg \?\? null\)/.test(deck));
check("no dispatch still sends the raw negative", !/negativePrompt: styledNegative,/.test(deck));
check("the sliders show and carry the in-effect values", /value=\{cfgInEffect\}/.test(deck) && /value=\{denoiseInEffect\}/.test(deck));
check("the sliders are not drawn where the model or the route fixes the value (owner msg-59: remove what is unsupported)",
  /\{guidanceUsed && \(\s*<div className="adv-row">/.test(deck) && /\{coreSampling === null && \(\s*<div className="adv-row">/.test(deck) &&
  !/disabled=\{coreSampling !== null\}/.test(deck));
check("the negative box is a fold drawn only for a model that reads a negative prompt", /\{negativeUsed && \(\s*<Fold\s+title="Negative prompt"/.test(deck));
check("the panel says why, in the core's words", /CFG_REFUSAL/.test(deck) && /DENOISE_REFUSAL/.test(deck) && /NEGATIVE_REFUSAL/.test(deck));

console.log("\n# guide frames (Z-273)");
check("a native route refuses a control clip", routeRefusesGuides({ mode: "native" }) === true);
check("a hybrid route refuses a control clip", routeRefusesGuides({ mode: "hybrid" }) === true);
check("a legacy route takes one", routeRefusesGuides({ mode: "legacy" }) === false);
check("an unpublished route makes no claim", routeRefusesGuides(null) === false && routeRefusesGuides(undefined) === false);

const rack = readSrc(path.join("frontend", "src", "components", "inspector", "ConditioningRack.tsx"));
check("the rack's control clip is gated on the family AND the route", /const takesGuide = familyTakesGuide && !guidesRefused/.test(rack));
check("the rack says why the slot is off", /data-rack-guides-refused/.test(rack) && /GUIDES_REFUSAL/.test(rack));
check("a drop obeys the same gate as the button", /if \(!file \|\| !takesGuide\) return/.test(rack));

const deckForGuides = readSrc(path.join("frontend", "src", "components", "inspector", "InspectorDeck.tsx"));
check("the run drops the guide fields on a refusing route",
  /guideFrames: guidesRefused \? null : rack\.guideFrames/.test(deckForGuides) &&
  /guideMode: guidesRefused \? \("" as const\) : rack\.guideMode/.test(deckForGuides));
check("both dispatch sites send the guarded guide payload",
  (deckForGuides.match(/guideFrames: (?:rackForRun|runRack)\.guideFrames/g) ?? []).length === 2,
  String((deckForGuides.match(/guideFrames: (?:rackForRun|runRack)\.guideFrames/g) ?? []).length));
check("the deck hands the rack the route", /route=\{selectedModel\?\.route \?\? null\}/.test(deckForGuides));

// -----------------------------------------------------------------------------------------------------------
// Z-275: a first or last frame. This is the one refusal that depends on *which* validator runs, not on the route
// alone, so the probe derives the set from the core's own dispatch rather than restating it here.
// -----------------------------------------------------------------------------------------------------------
console.log("\n# first and last frames (Z-275)");
check("the core dispatches a family to one validator or the other",
  /is_h3_family\(found->family\)\s*\n?\s*\?\s*validate_h3_job\(spec, manifest, found->family,/.test(core) &&
  /:\s*validate_two_stage_job\(spec, found->family, manifest\)/.test(core));
check("the two-stage validator refuses the guides, a mask and a base image, and a frame unless the job carries its staged picture and the family has the stage",
  /if \(\(spec\.image_start && !first_frame\) \|\| \(spec\.image_end && !last_frame\) \|\| spec\.mask \|\| spec\.base_image \|\| !spec\.guide_frames\.empty\(\) \|\|/.test(core) &&
  /const bool first_frame = static_cast<bool>\(spec\.image_start\) && has_core_first_frame_stage\(family\);/.test(core) &&
  /const bool last_frame = static_cast<bool>\(spec\.image_end\) && has_core_last_frame_stage\(family\);/.test(core));
check("the H3 validator takes them through their staged latents, or the prepared pixels of the core's own picture encoder, instead",
  /if \(first_frame && !spec\.first_frame_pixels && !staged_by_path\(spec\.first_frame_latent\)\)/.test(core) &&
  /if \(last_frame && !spec\.end_frame_pixels && !staged_by_path\(spec\.end_frame_latent\)\)/.test(core));

// The module's set is read back out of `is_h3_family`, `is_fasth3_family` and `is_curve_family` (one line each in `ipc_engine.cpp`), so a
// third H3 family added to the core reds this pin instead of silently being treated as a two-stage one.
const h3Fns = core.match(/bool is_(?:fasth3|curve|h3)_family\(std::string_view family\) \{[^\n]*\}/g) ?? [];
const h3Names = [...new Set(h3Fns.flatMap((fn) => [...fn.matchAll(/canonical_family\(family\) == "([a-z0-9_]+)"/g)].map((x) => x[1])))].sort();
check("the module's H3 set is the core's is_h3_family",
  h3Names.length > 0 && show([...H3_VALIDATOR_FAMILIES].sort()) === show(h3Names),
  `${show([...H3_VALIDATOR_FAMILIES].sort())} vs ${show(h3Names)}`);

check("a native two-stage family refuses both frames", routeRefusesImages({ mode: "native" }, "ltx25_distilled") === true);
check("the hybrid LTX route refuses them too (same validator)", routeRefusesImages({ mode: "hybrid" }, "ltx25_uncensored") === true);
check("the H3 route takes them", routeRefusesImages({ mode: "hybrid" }, "h3_fl2va") === false);
check("a legacy route takes them", routeRefusesImages({ mode: "legacy" }, "ltx25_distilled") === false);
check("an unpublished route makes no claim", routeRefusesImages(null, "ltx25_distilled") === false && routeRefusesImages(undefined, "h3_fl2va") === false);
check("a core route whose family is not named refuses (the conservative side)",
  routeRefusesImages({ mode: "hybrid" }) === true && routeRefusesImages({ mode: "hybrid" }, "") === true);
check("the module quotes the core's image sentences",
  core.includes(imagesRefusal("ltx25_distilled")) && core.includes(IMAGES_REFUSAL));
check("the spelling follows the family's adapters, as the core's ternary does",
  imagesRefusal("ltx25_distilled") === "conditioning inputs (images, guides, mask) are not defined by this route" &&
  imagesRefusal("h3_fl2va") === "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route" &&
  imagesRefusal(null) === IMAGES_REFUSAL);

check("the rack gates both frame slots on the family AND the route", /const takesFrames = takesEnd && !imagesRefused/.test(rack));
check("both pick buttons carry the gate", (rack.match(/disabled=\{!takesStart\}/g) ?? []).length === 1 && (rack.match(/disabled=\{!takesFrames\}/g) ?? []).length === 1,
  `${(rack.match(/disabled=\{!takesStart\}/g) ?? []).length} / ${(rack.match(/disabled=\{!takesFrames\}/g) ?? []).length}`);
check("a drop on a frame slot obeys the same gate as its button (the first slot's is takesStart: a still checkpoint's reference photo or a frame)",
  /const takesStart = imageMode \|\| takesFrames;/.test(rack) &&
  /if \(!file \|\| !\(slot === "start" \? takesStart : takesFrames\) \|\| !isStillImage\(file\)\) return/.test(rack));
check("the swap hides with the slots", /\{takesFrames && !imageMode && \(effectiveStart !== null \|\| endUrl !== null\) && \(/.test(rack));
check("the rack says why the slots are off, in the core's words", /data-rack-images-refused/.test(rack) && /imagesRefusal\(family\)/.test(rack));

check("the run drops the end frame on a route that refuses images",
  /imageEndUrl: imagesRefused \? null : rack\.imageEndUrl/.test(deckForGuides) &&
  /imageEndUrl: runImagesRefused \? null : rack\.imageEndUrl/.test(deckForGuides));
check("the generate dispatch sends no first frame on such a route",
  /const startImage = imagesRefused \? null : startFrameFor\(rackStart, conditioning\?\.url\)/.test(deckForGuides));
check("the animate dispatch sends none either",
  /\.\.\.\(runImagesRefused \? \{\} : \{ imageStartUrl: rackStart \?\? conditioning\.url \}\)/.test(deckForGuides));
check("no dispatch sends imageStartUrl unguarded",
  !/^\s+imageStartUrl: rackStart \?\? conditioning\.url,$/m.test(deckForGuides));
check("the animate run follows the checkpoint it lands on, not the selected one",
  /const runImagesRefused = routeFailsOnImages\(runModel\?\.route \?\? null, runModel\?\.engine_family \?\? null\)/.test(deckForGuides) &&
  /guideFrames: runGuidesRefused \? null : rack\.guideFrames/.test(deckForGuides) &&
  /guideFrames: runRack\.guideFrames/.test(deckForGuides));

// -----------------------------------------------------------------------------------------------------------
// Z-411 meets Z-275: a frame on a two-stage route is not a job that dies, it is a job the gateway sends to the worker.
// The rack's claim ("the job then runs on the Python worker") is pinned to the gateway's own source, the way every other
// claim here is pinned to the core's, so the day the gateway stops moving it the rack's slots have to go off again.
// -----------------------------------------------------------------------------------------------------------
console.log("\n# a frame moves the job to the worker (Z-411), unless the route is forced native");
const routing = readSrc(path.join("backend", "app", "engine", "ipc", "routing.py"));
const shipped = JSON.parse(readSrc(path.join("backend", "app", "engine", "ipc", "native_routes.json")));
check("the gateway reads a first and last frame off the request",
  /"image_start": bool\(job\.get\("image_b64"\) or job\.get\("image_path"\)\)/.test(routing) &&
  /"image_end": bool\(job\.get\("image_end_b64"\) or job\.get\("image_end_path"\)\)/.test(routing));
check("the two-stage kind checks both frames",
  /"two_stage": \("cfg", "denoising_strength", "image_start", "image_end",/.test(routing));
check("only the staged (H3) kind skips them",
  /if name in \("image_start", "image_end"\) and staged_frames:\n\s+continue/.test(routing) &&
  /staged_frames = kind == "h3_staged"/.test(routing));
check("a refused input answers 'the supervised Python worker runs it', with the reason",
  /first_frame, first_frame_why = first_frame_stage\(entry, core_capabilities, minimum\)\n\s+last_frame, last_frame_why = last_frame_stage\(entry, core_capabilities, minimum\)\n\s+if inputs:\n\s+refused = _refused_input\(entry, inputs, first_frame=first_frame, last_frame=last_frame\)\n\s+if refused is not None:[\s\S]{0,700}the supervised Python worker runs it/.test(routing));
const forcedAt = routing.indexOf('if forced == "native":');
const refusedAt = routing.indexOf("refused = _refused_input(entry, inputs, first_frame=first_frame, last_frame=last_frame)");
check("a forced native route returns before that check, so the core gets the job as it is",
  forcedAt > 0 && refusedAt > forcedAt && /forced=True/.test(routing.slice(forcedAt, refusedAt)));
const ltxRoutes = shipped.routes.filter((r) => /^ltx/.test(r.family));
check("every shipped LTX route declares the two-stage kind",
  ltxRoutes.length > 0 && ltxRoutes.every((r) => r.accepts && r.accepts.kind === "two_stage"), show(ltxRoutes.map((r) => [r.family, r.accepts])));
check("every shipped H3 route declares the staged kind (it takes the frames through their latents)",
  shipped.routes.filter((r) => /^h3/.test(r.family)).every((r) => r.accepts && r.accepts.kind === "h3_staged"));

check("a frame on the LTX core route moves the job to the worker",
  routeMovesImagesToWorker({ mode: "hybrid" }, "ltx25_distilled") === true && routeMovesImagesToWorker({ mode: "native" }, "ltx25_uncensored") === true &&
  routeFailsOnImages({ mode: "hybrid" }, "ltx25_distilled") === false && routeFailsOnImages({ mode: "native" }, "ltx25_uncensored") === false);
check("a route forced native fails on it instead",
  routeFailsOnImages({ mode: "native", forced: true }, "ltx25_distilled") === true && routeMovesImagesToWorker({ mode: "native", forced: true }, "ltx25_distilled") === false);
check("the H3 core route takes it: nothing moves, nothing fails",
  routeMovesImagesToWorker({ mode: "hybrid" }, "h3_fl2va") === false && routeFailsOnImages({ mode: "hybrid" }, "h3_fl2va") === false &&
  routeMovesImagesToWorker({ mode: "hybrid" }, "h3_fasth3_omni") === false && routeFailsOnImages({ mode: "native", forced: true }, "h3_fasth3_omni") === false);
check("a legacy route and an unpublished route are neither",
  [{ mode: "legacy" }, { mode: "legacy", forced: true }, null, undefined].every((route) =>
    routeMovesImagesToWorker(route, "ltx25_distilled") === false && routeFailsOnImages(route, "ltx25_distilled") === false));
check("the two answers never both hold, and together they are the core's refusal",
  [{ mode: "native" }, { mode: "hybrid" }, { mode: "native", forced: true }, { mode: "hybrid", forced: true }, { mode: "legacy" }, null].every((route) =>
    ["ltx25_distilled", "ltx25_uncensored", "h3_fl2va", "h3_fasth3_omni", "wan22", ""].every((family) => {
      const moves = routeMovesImagesToWorker(route, family);
      const fails = routeFailsOnImages(route, family);
      return !(moves && fails) && (moves || fails) === routeRefusesImages(route, family);
    })));
check("the rack's note says the job runs on the worker", IMAGES_TO_WORKER_NOTE.includes("Python worker") && IMAGES_TO_WORKER_NOTE.includes("slower"));
check("the rack offers the slots on a route that moves the job, and takes the note under them from the one chooser, which counts only the pictures in the slots",
  /const imagesRefused = routeFailsOnImages\(route, family\);/.test(rack) &&
  /const startToWorker = routeMovesImagesToWorker\(route, family, "start"\);/.test(rack) && /const endToWorker = routeMovesImagesToWorker\(route, family, "end"\);/.test(rack) &&
  /const frameNote = takesEnd && !imageMode \? rackFrameNote\(route, family, \{ start: effectiveStart !== null, end: endUrl !== null \}\) : null;/.test(rack) &&
  /\{frameNote !== null && frameNote\.where === "worker" && \(\n\s+<p className="deck-note" role="note" data-rack-images-worker>\n\s+\{frameNote\.text\}/.test(rack) &&
  !/routeMovesImagesToWorker\(route, family\)/.test(rack));
check("both pickers say in their tooltip what happens to the job: the worker for a picture that moves it, or that the core holds or guides with it",
  (rack.match(/\+ startTail/g) ?? []).length === 1 && (rack.match(/\+ endTail/g) ?? []).length === 1 && !/\+ workerTail/.test(rack) &&
  /const workerTail = " - the job then runs on the Python worker";/.test(rack) &&
  /const startTail = startToWorker \? workerTail : firstFrameOnCore \? " - the C\+\+ engine holds the clip's first frame at it" : "";/.test(rack) &&
  /const endTail = endToWorker \? workerTail : lastFrameOnCore \? " - the C\+\+ engine guides the clip with it" : "";/.test(rack) &&
  /const lastFrameOnCore = routeHoldsLastFrame\(route, family\);/.test(rack));

// -----------------------------------------------------------------------------------------------------------
// The core holds a first frame itself (capability ltx.first_frame, route.first_frame): a start picture no longer moves the job.
// The flag is the gateway's (routing.first_frame_stage decides it and RouteDecision.as_dict publishes it, only when true);
// the page reads it and says so, and a last frame (appended keyframe tokens, not built) still moves the job.
// -----------------------------------------------------------------------------------------------------------
console.log("\n# the core holds the first frame (route.first_frame)");
const held = { mode: "hybrid", first_frame: true };
check("a route that holds the first frame does not move the job for a start picture, and does for a last frame or for either",
  routeMovesImagesToWorker(held, "ltx25_distilled", "start") === false && routeMovesImagesToWorker(held, "ltx25_distilled", "end") === true &&
  routeMovesImagesToWorker(held, "ltx25_distilled") === true && routeMovesImagesToWorker(held, "ltx25_uncensored", "start") === false);
check("a route without the flag moves the job for either frame, as it did",
  [undefined, false].every((flag) => ["start", "end", undefined].every((frame) =>
    routeMovesImagesToWorker({ mode: "hybrid", first_frame: flag }, "ltx25_distilled", frame) === true)));
check("the flag changes nothing about which routes fail or are refused",
  routeFailsOnImages(held, "ltx25_distilled") === false && routeRefusesImages(held, "ltx25_distilled") === true &&
  routeFailsOnImages({ mode: "native", forced: true, first_frame: true }, "ltx25_distilled") === true);
check("a forced native route and a legacy route hold nothing, whatever the flag says",
  routeHoldsFirstFrame({ mode: "native", forced: true, first_frame: true }, "ltx25_distilled") === false &&
  routeMovesImagesToWorker({ mode: "native", forced: true, first_frame: true }, "ltx25_distilled", "start") === false &&
  [{ mode: "legacy", first_frame: true }, { mode: "legacy", forced: true, first_frame: true }, null, undefined].every((route) =>
    routeHoldsFirstFrame(route, "ltx25_distilled") === false));
check("only a route that refuses a frame at the core can hold one: the H3 route takes both and needs no flag",
  routeHoldsFirstFrame(held, "ltx25_distilled") === true && routeHoldsFirstFrame(held, "ltx25_uncensored") === true &&
  routeHoldsFirstFrame({ mode: "hybrid", first_frame: true }, "h3_fl2va") === false && routeHoldsFirstFrame({ mode: "hybrid" }, "ltx25_distilled") === false &&
  routeHoldsFirstFrame({ mode: "hybrid", first_frame: false }, "ltx25_distilled") === false && routeHoldsFirstFrame(held) === true);
check("the rack's notes: the core holds the first frame; a last frame sends the job to the worker",
  FIRST_FRAME_ON_CORE_NOTE.includes("C++ engine") && FIRST_FRAME_ON_CORE_NOTE.includes("first frame") && FIRST_FRAME_ON_CORE_NOTE.includes("A last frame") &&
  LAST_FRAME_TO_WORKER_NOTE.startsWith("A last frame sends this job to the Python worker") && LAST_FRAME_TO_WORKER_NOTE.includes("slower") &&
  !IMAGES_TO_WORKER_NOTE.includes("holds a first frame"));
check("the rack shows what the core does with the pictures under its own mark, from the one chooser (the truth table is below)",
  /\{frameNote !== null && frameNote\.where === "core" && \(\n\s+<p className="deck-note" role="note" data-rack-frames-core>\n\s+\{frameNote\.text\}/.test(rack) &&
  /const firstFrameOnCore = routeHoldsFirstFrame\(route, family\);/.test(rack));
check("the type declares the flag, and the gateway publishes it only when true",
  /first_frame\?: boolean;/.test(readSrc(path.join("frontend", "src", "types", "zethus.ts"))) &&
  /if self\.first_frame:\n\s+out\["first_frame"\] = True/.test(routing) &&
  /if self\.last_frame:\n\s+out\["last_frame"\] = True/.test(routing) &&
  /hybrid_components=components,\n\s+first_frame=first_frame, last_frame=last_frame,\n\s+camera_motion=bool\(\(entry\.get\("accepts"\) or \{\}\)\.get\("camera_motion"\)\)\)/.test(routing) &&
  /if self\.camera_motion:\n\s+out\["camera_motion"\] = True/.test(routing));
check("the flag is the stage's own decision, made once from the route entry and the core's advertisement",
  /first_frame, first_frame_why = first_frame_stage\(entry, core_capabilities, minimum\)\n\s+last_frame, last_frame_why = last_frame_stage\(entry, core_capabilities, minimum\)\n\s+if inputs:/.test(routing) &&
  /if not \(\(entry or \{\}\)\.get\("accepts"\) or \{\}\)\.get\(flag\):/.test(routing) &&
  /return _picture_stage\(entry, core_capabilities, minimum, flag="first_frame", capability=FIRST_FRAME_CAPABILITY,/.test(routing) &&
  /return _picture_stage\(entry, core_capabilities, minimum, flag="last_frame", capability=LAST_FRAME_CAPABILITY,/.test(routing));
// -----------------------------------------------------------------------------------------------------------
// The core guides the clip with the last frame (capability ltx.last_frame, route.last_frame): an end picture no longer moves
// the job either. The stage is the gateway's own (routing.last_frame_stage decides it and RouteDecision.as_dict publishes it,
// only when true), judged and claimed apart from the first frame's, so a core can hold either picture, both or neither and the
// page says which picture would still move the job.
// -----------------------------------------------------------------------------------------------------------
console.log("\n# the core guides the clip with the last frame (route.last_frame)");
const heldLast = { mode: "hybrid", last_frame: true };
const heldBoth = { mode: "hybrid", first_frame: true, last_frame: true };
check("a route that holds the last frame does not move the job for an end picture, and does for a first frame or for either",
  routeMovesImagesToWorker(heldLast, "ltx25_distilled", "end") === false && routeMovesImagesToWorker(heldLast, "ltx25_distilled", "start") === true &&
  routeMovesImagesToWorker(heldLast, "ltx25_distilled") === true && routeMovesImagesToWorker(heldLast, "ltx25_uncensored", "end") === false);
check("a route that holds both moves the job for neither picture, and for neither of them asked together",
  ["start", "end", undefined].every((frame) => routeMovesImagesToWorker(heldBoth, "ltx25_distilled", frame) === false));
check("the two flags are two: the first frame's takes no end picture, the last frame's no start picture",
  routeMovesImagesToWorker(held, "ltx25_distilled", "end") === true && routeMovesImagesToWorker(heldLast, "ltx25_distilled", "start") === true &&
  routeHoldsLastFrame(held, "ltx25_distilled") === false && routeHoldsFirstFrame(heldLast, "ltx25_distilled") === false);
check("a route with neither flag moves the job for either picture, as it did",
  [undefined, false].every((flag) => ["start", "end", undefined].every((frame) =>
    routeMovesImagesToWorker({ mode: "hybrid", first_frame: flag, last_frame: flag }, "ltx25_distilled", frame) === true)));
check("the flag changes nothing about which routes fail or are refused",
  routeFailsOnImages(heldLast, "ltx25_distilled") === false && routeRefusesImages(heldLast, "ltx25_distilled") === true &&
  routeFailsOnImages({ mode: "native", forced: true, last_frame: true }, "ltx25_distilled") === true);
check("a forced native route and a legacy route hold nothing, whatever the flag says",
  routeHoldsLastFrame({ mode: "native", forced: true, last_frame: true }, "ltx25_distilled") === false &&
  routeMovesImagesToWorker({ mode: "native", forced: true, last_frame: true }, "ltx25_distilled", "end") === false &&
  [{ mode: "legacy", last_frame: true }, { mode: "legacy", forced: true, last_frame: true }, null, undefined].every((route) =>
    routeHoldsLastFrame(route, "ltx25_distilled") === false));
check("only a route that refuses a frame at the core can hold one: the H3 route takes both and needs no flag",
  routeHoldsLastFrame(heldLast, "ltx25_distilled") === true && routeHoldsLastFrame(heldLast, "ltx25_uncensored") === true &&
  routeHoldsLastFrame({ mode: "hybrid", last_frame: true }, "h3_fl2va") === false && routeHoldsLastFrame({ mode: "hybrid" }, "ltx25_distilled") === false &&
  routeHoldsLastFrame({ mode: "hybrid", last_frame: false }, "ltx25_distilled") === false && routeHoldsLastFrame(heldLast) === true);

// The one note the rack shows, for every stage state and every set of pictures in the slots.
const note = (route, start, end, family = "ltx25_distilled") => rackFrameNote(route, family, { start, end });
const neither = { mode: "hybrid" };
const truth = [
  // [route, start picture, end picture, where, text]
  [neither, true, false, "worker", IMAGES_TO_WORKER_NOTE], [neither, false, true, "worker", IMAGES_TO_WORKER_NOTE], [neither, true, true, "worker", IMAGES_TO_WORKER_NOTE],
  [held, true, false, "core", FIRST_FRAME_ON_CORE_NOTE], [held, false, true, "worker", LAST_FRAME_TO_WORKER_NOTE], [held, true, true, "worker", LAST_FRAME_TO_WORKER_NOTE],
  [heldLast, true, false, "worker", FIRST_FRAME_TO_WORKER_NOTE], [heldLast, false, true, "core", LAST_FRAME_ON_CORE_NOTE], [heldLast, true, true, "worker", FIRST_FRAME_TO_WORKER_NOTE],
  [heldBoth, true, false, "core", FIRST_FRAME_ON_CORE_BASE], [heldBoth, false, true, "core", LAST_FRAME_ON_CORE_BASE], [heldBoth, true, true, "core", BOTH_FRAMES_ON_CORE_NOTE],
];
const wrong = truth.filter(([route, start, end, where, text]) => {
  const got = note(route, start, end);
  return !(got && got.where === where && got.text === text);
}).map(([route, start, end, where]) => `${show(route)} start=${start} end=${end} want ${where}: ${show(note(route, start, end))?.slice(0, 80)}`);
check("the rack's note for each of the four stage states and each of the three sets of pictures is the one that tells the truth about where the clip runs",
  wrong.length === 0, wrong.join(" | "));
check("no picture in the slots, no note: on every route",
  [neither, held, heldLast, heldBoth, { mode: "native", forced: true }, { mode: "legacy" }, null, undefined].every((route) => note(route, false, false) === null));
check("a forced native route says nothing here (its own note says the slots are off), and neither do the H3 route and a legacy route, with pictures in both slots",
  [{ mode: "native", forced: true, first_frame: true, last_frame: true }, { mode: "native", forced: true }].every((route) => note(route, true, true) === null) &&
  [heldBoth, neither, held, heldLast].every((route) => note(route, true, true, "h3_fl2va") === null && note(route, true, true, "h3_fasth3_omni") === null) &&
  [{ mode: "legacy", first_frame: true, last_frame: true }, null, undefined].every((route) => note(route, true, true) === null));
check("the sentences say what they mean: a worker note names the picture that moves the job, a core note what the core does with the pictures (and no sentence says a picture the core takes would move the job)",
  FIRST_FRAME_TO_WORKER_NOTE.startsWith("A first frame sends this job to the Python worker") && FIRST_FRAME_TO_WORKER_NOTE.includes("takes a last frame but no first one") && FIRST_FRAME_TO_WORKER_NOTE.includes("slower") &&
  LAST_FRAME_TO_WORKER_NOTE.includes("holds a first frame but takes no last one") &&
  LAST_FRAME_ON_CORE_BASE.includes("guides this clip with your last frame") && LAST_FRAME_ON_CORE_BASE.includes("C++ engine") && !LAST_FRAME_ON_CORE_BASE.includes("would send") &&
  LAST_FRAME_ON_CORE_NOTE === `${LAST_FRAME_ON_CORE_BASE} A first frame would send the job to the Python worker.` &&
  FIRST_FRAME_ON_CORE_NOTE === `${FIRST_FRAME_ON_CORE_BASE} A last frame would send the job to the Python worker.` && !FIRST_FRAME_ON_CORE_BASE.includes("would send") &&
  BOTH_FRAMES_ON_CORE_NOTE.includes("first frame") && BOTH_FRAMES_ON_CORE_NOTE.includes("last one") && !BOTH_FRAMES_ON_CORE_NOTE.includes("would send") && !BOTH_FRAMES_ON_CORE_NOTE.includes("Python worker"));
check("the rack's tooltips and the chooser know the last frame's stage",
  /const lastFrameOnCore = routeHoldsLastFrame\(route, family\);/.test(rack) && /const endToWorker = routeMovesImagesToWorker\(route, family, "end"\);/.test(rack));
check("the type declares the flag",
  /last_frame\?: boolean;/.test(readSrc(path.join("frontend", "src", "types", "zethus.ts"))));

check("the shipped table lets exactly three entries hold a first frame: the distilled routes of the two Linux cells (the NVIDIA cell's, then the AMD cell's, which declares it ahead of its stage claims) and the uncensored route of the NVIDIA cell",
  show(shipped.routes.filter((r) => r.accepts && r.accepts.first_frame).map((r) => [r.family, r.capability_cell])) ===
    show([["ltx25_distilled", "linux+sm120+single"], ["ltx25_distilled", "linux+gfx1201"], ["ltx25_uncensored", "linux+sm120+single"]]));
check("... and exactly those three hold a last frame (the Windows AMD cell's routes and numerics are untouched)",
  show(shipped.routes.filter((r) => r.accepts && r.accepts.last_frame).map((r) => [r.family, r.capability_cell])) ===
    show([["ltx25_distilled", "linux+sm120+single"], ["ltx25_distilled", "linux+gfx1201"], ["ltx25_uncensored", "linux+sm120+single"]]));
check("exactly the NVIDIA cell's two LTX routes take a camera move (M1-048); no H3 route, no AMD cell and no Windows route declares it",
  show(shipped.routes.filter((r) => r.accepts && r.accepts.camera_motion).map((r) => [r.family, r.capability_cell])) ===
    show([["ltx25_distilled", "linux+sm120+single"], ["ltx25_uncensored", "linux+sm120+single"]]));

check("the deck sends the frame unless the route would fail on it",
  /const imagesRefused = routeFailsOnImages\(selectedModel\?\.route \?\? null, selectedModel\?\.engine_family \?\? null\);/.test(deckForGuides) &&
  !/routeRefusesImages/.test(deckForGuides));

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
