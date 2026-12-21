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
  routeIsCore, routeRefusesLoras, routeRefusesCameraMove, routeRefusesGuides, routeRefusesImages, workerRouteNote, workerSamplingNote, coreRefusedSampling,
  cameraWorkerNote, promptPlusRunsOnWorker,
  cameraMoveRefusal, CFG_REFUSAL, CFG_REFUSAL_TWO_STAGE, cfgRefusalFor, DENOISE_REFUSAL, NEGATIVE_REFUSAL, LORA_REFUSAL, GUIDES_REFUSAL, IMAGES_REFUSAL,
  imagesRefusal, H3_VALIDATOR_FAMILIES, rackFrameNote,
  STYLE_PRESETS, composeStyledNegative,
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
check("the CFG sentence is the core's (H3 validator, ipc_engine.cpp:861)", core.includes(CFG_REFUSAL));
check("the two-stage CFG sentence is the core's (ipc_engine.cpp:642)", core.includes(CFG_REFUSAL_TWO_STAGE));
check("cfgRefusalFor: the H3 family gets the H3 spelling, the LTX family the two-stage one, no family the H3 one",
  cfgRefusalFor("h3_fasth3_omni") === CFG_REFUSAL && cfgRefusalFor("ltx25_distilled") === CFG_REFUSAL_TWO_STAGE &&
  cfgRefusalFor("ltx2_5_distilled") === CFG_REFUSAL_TWO_STAGE && cfgRefusalFor(null) === CFG_REFUSAL);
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

// Z-665 (msg-512, the same rule as the guide and the frames). Was: "a core route fixes the guide at 1.0 and the denoise at
// 1.0" and "a legacy route fixes nothing" (the Studio pinned the core's values on every core route). Now the Studio sends
// the owner's values and the backend routes a job the core would refuse to the worker; coreRefusedSampling answers for the note.
console.log("\n# the sampling a core route refuses (Z-665 msg-512)");
const OWN_RUN = { cfg: 3, denoisingStrength: 0.5, negative: "blurry, low quality" };
check("a legacy route refuses no sampling value, and an unpublished route makes no claim",
  coreRefusedSampling({ mode: "legacy" }, "h3_fl2va", OWN_RUN).length === 0 && coreRefusedSampling(null, "h3_fl2va", OWN_RUN).length === 0);
check("the family's own guidance (0 or none), a full denoise and an empty negative are taken on a core route",
  coreRefusedSampling({ mode: "hybrid" }, "ltx25_distilled", { cfg: 0, denoisingStrength: 1, negative: "" }).length === 0 &&
  coreRefusedSampling({ mode: "hybrid" }, "h3_fl2va", { cfg: null, denoisingStrength: null, negative: "" }).length === 0 &&
  coreRefusedSampling({ mode: "native" }, "ltx25_distilled", { cfg: 1, denoisingStrength: 1, negative: "" }).length === 0);
check("a guidance other than 0 or 1.0 is refused on a core route, in the core's words (two-stage: ipc_engine.cpp:642)",
  show(coreRefusedSampling({ mode: "hybrid" }, "ltx25_distilled", { cfg: 3, denoisingStrength: 1, negative: "" })) === show([CFG_REFUSAL_TWO_STAGE]));
check("a guidance other than 0 or 1.0 on the H3 route is refused in the H3 words (ipc_engine.cpp:861)",
  show(coreRefusedSampling({ mode: "hybrid" }, "h3_fasth3_omni", { cfg: 3, denoisingStrength: 1, negative: "" })) === show([CFG_REFUSAL]));
check("a partial denoise is refused on a core route, in the core's words",
  show(coreRefusedSampling({ mode: "hybrid" }, "ltx25_distilled", { cfg: 1, denoisingStrength: 0.5, negative: "" })) === show([DENOISE_REFUSAL]));
check("a styled negative is refused on the H3 route, first (the H3 validator checks it first, ipc_engine.cpp:541)",
  show(coreRefusedSampling({ mode: "hybrid" }, "h3_fl2va", OWN_RUN)) === show([NEGATIVE_REFUSAL, CFG_REFUSAL, DENOISE_REFUSAL]));
check("the two-stage validator takes a styled negative (it has no negative check)",
  coreRefusedSampling({ mode: "hybrid" }, "ltx25_distilled", { cfg: 1, denoisingStrength: 1, negative: "blurry" }).length === 0);
check("with no family named, a styled negative counts as refused (the conservative side)",
  coreRefusedSampling({ mode: "hybrid" }, null, { cfg: 1, denoisingStrength: 1, negative: "blurry" }).includes(NEGATIVE_REFUSAL));
check("the note names the core's sentences and says the job is refused",
  (() => {
    const n = workerSamplingNote({ mode: "hybrid" }, "h3_fl2va", OWN_RUN);
    return n !== null && n.startsWith("The gateway refuses this run's sampling, so the job is not started: ") &&
      !n.includes("Python worker") && n.includes(NEGATIVE_REFUSAL) && n.includes(CFG_REFUSAL);
  })());
check("no note when the core takes everything the run sends",
  workerSamplingNote({ mode: "hybrid" }, "h3_fl2va", { cfg: 1, denoisingStrength: 1, negative: "" }) === null &&
  workerSamplingNote({ mode: "legacy" }, "h3_fl2va", OWN_RUN) === null);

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
// Z-665 (msg-512): the deck pins nothing to the core. Was: cfgForRequest(slider, coreSampling.cfg), the denoise forced to
// the core's 1.0, the negative guarded to "" on a core route, and the sliders locked there. The backend now routes the
// refused values to the worker, so the deck sends the drawer's own values and the note below says which ones go there.
check("the guidance sent is the drawer's on every route (0 = the family's own, the route pins nothing)",
  /cfg: cfgInEffect/.test(deck) && /const cfgInEffect = cfgForRequest\(cfgScale, null\)/.test(deck));
check("the denoise sent is the drawer's on every route", /denoisingStrength: denoiseInEffect/.test(deck) && /const denoiseInEffect = denoisingStrength;/.test(deck));
check("the animate run sends the drawer's guidance and denoise too",
  /cfg: cfgForRequest\(cfgScale, null\)/.test(deck) && /const runDenoise = denoisingStrength;/.test(deck));
const sentNegative = (deck.match(/negativePrompt: styledNegative,/g) ?? []).length;
check("every dispatch sends the styled negative (the backend routes a refused one to the worker)", sentNegative === 5, String(sentNegative));
check("no pin left in the deck: no coreSampling, runCoreSampling, negativeInEffect or runNegative",
  !/coreSampling|runCoreSampling|negativeInEffect|runNegative|coreFixedSampling/.test(deck));
check("the sliders are not locked on a core route", !/disabled=\{coreSampling !== null\}/.test(deck));
check("the sliders show and carry the in-effect values", /value=\{cfgInEffect\}/.test(deck) && /value=\{denoiseInEffect\}/.test(deck));
check("the note under the sliders says which values go to the worker, in the core's words",
  /workerSamplingNote\(selectedModel\?\.route \?\? null, family, \{/.test(deck) && /data-sampling-worker-route/.test(deck) && /samplingNote !== null && \(/.test(deck));

// Z-665 F1 (msg-511, the judges change to the Z-411 model). Was: "a native route refuses a control clip" (the route
// alone). Z-411 (957039d2) made the answer depend on the job: route_for sends a job carrying a clip to the Python
// worker, so on a core route with a family named the clip is not refused. With no family named the answer stays
// "refused", the conservative side.
console.log("\n# guide frames (Z-273, decided by the family since Z-411)");
check("with no family named, a native route refuses a control clip (the conservative side)", routeRefusesGuides({ mode: "native" }) === true);
check("with no family named, a hybrid route refuses a control clip", routeRefusesGuides({ mode: "hybrid" }) === true);
check("a named family on a core route takes the clip: the worker takes it (Z-411)",
  routeRefusesGuides({ mode: "hybrid" }, "ltx25_uncensored") === false &&
  routeRefusesGuides({ mode: "native" }, "ltx25_distilled") === false &&
  routeRefusesGuides({ mode: "hybrid" }, "h3_fl2va") === false);
check("a legacy route takes one", routeRefusesGuides({ mode: "legacy" }) === false);
check("an unpublished route makes no claim", routeRefusesGuides(null) === false && routeRefusesGuides(undefined) === false);

const rack = readSrc(path.join("frontend", "src", "components", "inspector", "ConditioningRack.tsx"));
check("the rack's control clip is gated on the family AND the route", /const takesGuide = familyTakesGuide && !guidesRefused/.test(rack));
check("the rack asks the route with the family named (Z-411)",
  /routeRefusesGuides\(route, family\)/.test(rack) && /routeRefusesImages\(route, family\)/.test(rack));
check("the rack shows the worker note where it used to strip silently (Z-665 F2)",
  /data-rack-worker-route/.test(rack) && /workerRouteNote\(route, family, \{/.test(rack) && /guide: guideFrames\.length > 0/.test(rack));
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
  /:\s*validate_two_stage_job\(spec, found->family, manifest[^)]*\)/.test(core));
check("the two-stage validator refuses both frames, with the guides",
  /if \(spec\.image_start \|\| spec\.image_end \|\| spec\.mask \|\| spec\.base_image \|\| !spec\.guide_frames\.empty\(\) \|\|/.test(core));
check("the H3 validator takes them through their staged latents instead",
  /if \(spec\.image_start && !staged_by_path\(spec\.first_frame_latent\)\)/.test(core) &&
  /if \(spec\.image_end && !staged_by_path\(spec\.end_frame_latent\)\)/.test(core));

// The module's set is read back out of `is_h3_family` and `is_fasth3_family` (`ipc_engine.cpp:99`/`:101`), so a
// third H3 family added to the core reds this pin instead of silently being treated as a two-stage one.
const h3Fns = core.match(/bool is_(?:fasth3|h3)_family\(std::string_view family\) \{[^\n]*\}/g) ?? [];
const h3Names = [...new Set(h3Fns.flatMap((fn) => [...fn.matchAll(/canonical_family\(family\) == "([a-z0-9_]+)"/g)].map((x) => x[1])))].sort();
check("the module's H3 set is the core's is_h3_family",
  h3Names.length > 0 && show([...H3_VALIDATOR_FAMILIES].sort()) === show(h3Names),
  `${show([...H3_VALIDATOR_FAMILIES].sort())} vs ${show(h3Names)}`);

// Z-665 F1: was "a native two-stage family refuses both frames" and "the hybrid LTX route refuses them too" (the core's
// answer alone). Z-411 made it the job's: a two-stage entry declares no frame as taken, so route_for sends a first or
// last frame to the Python worker (Z-411 receipt 20261103-054711_w3_ltx25_first_pass.json: the legacy first-frame PASS).
check("a native two-stage family takes both frames: the worker takes them (Z-411)", routeRefusesImages({ mode: "native" }, "ltx25_distilled") === false);
check("the hybrid LTX route takes them too: the worker takes them (Z-411)", routeRefusesImages({ mode: "hybrid" }, "ltx25_uncensored") === false);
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

check("the last-frame gate is the family AND the route", /const takesFrames = takesEnd && !imagesRefused/.test(rack));
// Z-673: the uncensored pair is in END_FAMILIES, so its first- and last-frame gates are both the end list's (the pair's
// worker takes both pictures, msg-529). START_ONLY_FAMILIES is gone; the pair is not a special case any more.
check("the first-frame gate is the end list's gate, and START_ONLY_FAMILIES is gone (Z-673)",
  /const takesStart = takesEnd && !imagesRefused/.test(rack) && !/START_ONLY_FAMILIES/.test(rack) &&
  /"ltx25_uncensored", "ltx23_uncensored"\]\);?\s*$|"sulphur", "ltx25_uncensored", "ltx23_uncensored"\]\)/m.test(rack));
check("the last-frame picker carries the last-frame gate", (rack.match(/disabled=\{!takesFrames\}/g) ?? []).length === 1,
  String((rack.match(/disabled=\{!takesFrames\}/g) ?? []).length));
check("the first-frame picker carries the first-frame gate", (rack.match(/disabled=\{!takesStart\}/g) ?? []).length === 1,
  String((rack.match(/disabled=\{!takesStart\}/g) ?? []).length));
check("a drop on a frame slot obeys that slot's own gate", /const slotOpen = slot === "start" \? takesStart : takesFrames;/.test(rack) &&
  (rack.match(/if \(!file \|\| !slotOpen \|\| !isStillImage\(file\)\) return/g) ?? []).length === 2);
check("the swap hides with the slots", /\{takesFrames && \(effectiveStart !== null \|\| endUrl !== null\) && \(/.test(rack));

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
  /const runImagesRefused = routeRefusesImages\(runModel\?\.route \?\? null, runModel\?\.engine_family \?\? null\)/.test(deckForGuides) &&
  /guideFrames: runGuidesRefused \? null : rack\.guideFrames/.test(deckForGuides) &&
  /guideFrames: runRack\.guideFrames/.test(deckForGuides));

// Z-665 F1: the deck asks the guide gate with the family named, on the selected checkpoint and on the one an animate run lands on.
check("the deck asks the guide gate with the family, both for the selected and the landing checkpoint (Z-411)",
  /routeRefusesGuides\(selectedModel\?\.route \?\? null, selectedModel\?\.engine_family \?\? null\)/.test(deckForGuides) &&
  /routeRefusesGuides\(runModel\?\.route \?\? null, runModel\?\.engine_family \?\? null\)/.test(deckForGuides));

// Z-665 F2 (msg-511): a run whose input the core would not take says what happens to the job, in the core's words, instead
// of stripping the input silently. Since the Python engine left (2026-12-20) nothing runs such a job somewhere else: the
// gateway's route decision makes it not runnable and the dispatch fails it with the reason (routing.py route_for,
// _refused_input). The note is pinned here by value, so the wording cannot drift from the predicate.
console.log("\n# the route note (Z-411, Z-665 F2; no Python worker since 2026-12-20)");
const REFUSED_LEAD = "The gateway refuses this run, so the job is not started: ";
const noteStill = workerRouteNote({ mode: "hybrid" }, "ltx25_uncensored", { still: true, guide: false });
check("a first frame on the uncensored hybrid route says the gateway refuses the job, in the core's words, and names no Python worker",
  noteStill !== null && noteStill.startsWith(REFUSED_LEAD) && noteStill.includes(imagesRefusal("ltx25_uncensored")) && !noteStill.includes("Python worker"),
  show(noteStill));
const noteGuide = workerRouteNote({ mode: "native" }, "h3_fl2va", { still: false, guide: true });
check("a control clip on a core route says the gateway refuses the job, in the core's words",
  noteGuide !== null && noteGuide.startsWith(REFUSED_LEAD) && noteGuide.includes(GUIDES_REFUSAL) && !noteGuide.includes("Python worker"), show(noteGuide));
const noteBoth = workerRouteNote({ mode: "hybrid" }, "ltx25_uncensored", { still: true, guide: true });
// Z-669 (the Z-667 wording nit): a still and a clip together read as ONE clause, not one per input kind.
check("a still and a clip together name one clause, the core's spelling with both inputs' lists",
  noteBoth === REFUSED_LEAD + "conditioning inputs (images, guides, mask, base image, LoRAs) are not defined by this route. Nothing is stripped.",
  show(noteBoth));
check("the joined note repeats 'are not defined by this route' once, not once per input kind",
  noteBoth !== null && noteBoth.split("are not defined by this route").length === 2, show(noteBoth));
check("the route note leads with what happens to the job, then the core's reason (Z-667)",
  noteStill !== null && noteStill.startsWith(REFUSED_LEAD + imagesRefusal("ltx25_uncensored")), show(noteStill));

console.log("\n# the uncensored pair's last-frame title (Z-667 wording, retired by Z-673)");
const rackSrc = readSrc(path.join("frontend", "src", "components", "inspector", "ConditioningRack.tsx"));
check("the Z-667 'a last frame is not wired' title is replaced in the same commit as the gate opens (Z-673)",
  !rackSrc.includes("a last frame is not wired for it yet") && !/startOnly/.test(rackSrc));
check("an H3 first frame is taken natively, so it gets no note", workerRouteNote({ mode: "hybrid" }, "h3_fl2va", { still: true, guide: false }) === null);
check("a legacy route carries no note", workerRouteNote({ mode: "legacy" }, "ltx25_uncensored", { still: true, guide: true }) === null);
check("no family named, no note", workerRouteNote({ mode: "hybrid" }, null, { still: true, guide: true }) === null);
check("a run with nothing carried has no note", workerRouteNote({ mode: "hybrid" }, "ltx25_uncensored", { still: false, guide: false }) === null);

// Z-692 part 2 follow-up (Argon 22:03): each core-route sentence says what happens on a route forced native (the core takes the job as it
// is and refuses the field, so it fails) and, on an unforced route, that the gateway refuses the job (Z-411's move to the Python
// worker ended with that worker).
console.log("\n# forced native vs unforced: the core-route sentences (guides, camera, sampling, Prompt+)");
const FORCED_NATIVE = { mode: "native", forced: true };
const PLAIN_NATIVE = { mode: "native" };
const FORCED_LEGACY = { mode: "legacy", forced: true };
const neutral = { cfg: 1, denoisingStrength: 1, negative: "" };
const guideNote = (route) => workerRouteNote(route, "h3_fasth3_omni", { still: false, guide: true });
check("guides, forced: the core refuses them and the job fails", (guideNote(FORCED_NATIVE) ?? "").includes("on this route, so the job will fail."), show(guideNote(FORCED_NATIVE)));
check("guides, unforced: the gateway refuses the job", (guideNote(PLAIN_NATIVE) ?? "").startsWith(REFUSED_LEAD), show(guideNote(PLAIN_NATIVE)));
check("guides, forced legacy: no note", guideNote(FORCED_LEGACY) === null);
// The family here is one whose route takes no move: an H3 family folds the move into its prompt and gets no note (M1-060).
const camNote = (route) => cameraWorkerNote(route, "ltx25_distilled", "zoom_in");
check("camera, forced: the core refuses the move and the job fails", camNote(FORCED_NATIVE) === "The core refuses the camera move 'zoom_in' on this route, so the job will fail.", show(camNote(FORCED_NATIVE)));
check("camera, unforced: the gateway refuses the job, and names no Python worker",
  camNote(PLAIN_NATIVE) === "The gateway refuses this run, so the job is not started: the camera move 'zoom_in' is not defined by this checkpoint's route (it takes \"static\" only).",
  show(camNote(PLAIN_NATIVE)));
check("camera, forced static: no note (nothing to refuse)", cameraWorkerNote(FORCED_NATIVE, "ltx25_distilled", "static") === null);
const sampNote = (route, family, run) => workerSamplingNote(route, family, run);
const cfgRun = { cfg: 4, denoisingStrength: 1, negative: "" };
check("sampling cfg, forced (ltx25_distilled): the core refuses the cfg and the job fails",
  (sampNote({ mode: "native", forced: true }, "ltx25_distilled", cfgRun) ?? "").startsWith("The core refuses this run's sampling on this route, so the job will fail: ") &&
  (sampNote({ mode: "native", forced: true }, "ltx25_distilled", cfgRun) ?? "").includes(CFG_REFUSAL_TWO_STAGE), show(sampNote({ mode: "native", forced: true }, "ltx25_distilled", cfgRun)));
check("sampling cfg, unforced: the gateway refuses the job, in the core's words, and names no Python worker",
  (sampNote(PLAIN_NATIVE, "ltx25_distilled", cfgRun) ?? "").startsWith("The gateway refuses this run's sampling, so the job is not started: ") &&
  (sampNote(PLAIN_NATIVE, "ltx25_distilled", cfgRun) ?? "").includes(CFG_REFUSAL_TWO_STAGE) && !(sampNote(PLAIN_NATIVE, "ltx25_distilled", cfgRun) ?? "").includes("Python worker"),
  show(sampNote(PLAIN_NATIVE, "ltx25_distilled", cfgRun)));
check("sampling, forced neutral: no note", sampNote(FORCED_NATIVE, "ltx25_distilled", neutral) === null && sampNote(FORCED_NATIVE, "h3_fasth3_omni", neutral) === null);
check("sampling negative, forced (H3): the core refuses it and the job fails",
  (sampNote(FORCED_NATIVE, "h3_fasth3_omni", { cfg: 1, denoisingStrength: 1, negative: "blurry" }) ?? "").includes("negative conditioning is not defined by this route") &&
  (sampNote(FORCED_NATIVE, "h3_fasth3_omni", { cfg: 1, denoisingStrength: 1, negative: "blurry" }) ?? "").includes("the job will fail"), show(sampNote(FORCED_NATIVE, "h3_fasth3_omni", { cfg: 1, denoisingStrength: 1, negative: "blurry" })));
check("Prompt+: no predicate is left (the core's own enhancer rewrites on every core route, owner report 2026-12-13)",
  promptPlusRunsOnWorker === undefined);

console.log("\n# the rack's frame notes (a picture the route does not take gets the job refused; one it takes is the core's own encode)");
const takesNone = rackFrameNote({ mode: "native" }, null, { start: true, end: false });
check("a first frame on a route that takes neither picture: the gateway refuses the job",
  takesNone?.where === "worker" &&
  takesNone.text === "A first or last frame makes the gateway refuse this job: this checkpoint's route takes neither picture, so the job is not started.", show(takesNone));
const holdsFirst = rackFrameNote({ mode: "native", first_frame: true }, null, { start: true, end: false });
check("a first frame the core holds: the core's own encoder makes its latents, and a last frame would get the job refused",
  holdsFirst?.where === "core" && holdsFirst.text ===
  "The C++ engine holds this clip's first frame at your picture: the core's video encoder turns it into latents once, before the denoise, and the clip is rendered on the core. " +
  "A last frame would make the gateway refuse the job.", show(holdsFirst));
const lastMoves = rackFrameNote({ mode: "native", first_frame: true }, null, { start: false, end: true });
check("a last frame where the core holds only the first: the gateway refuses the job, and the note says which picture it does take",
  lastMoves?.where === "worker" &&
  lastMoves.text === "A last frame makes the gateway refuse this job: the C++ engine holds a first frame but takes no last one, so the job is not started.", show(lastMoves));
check("no frame note names a Python worker or the old worker's encoder",
  [takesNone, holdsFirst, lastMoves].every((n) => n !== null && !/Python worker|worker's video encoder/.test(n.text)));

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
