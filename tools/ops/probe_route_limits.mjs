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
  routeIsCore, routeRefusesLoras, routeRefusesCameraMove, routeRefusesGuides, coreFixedSampling,
  cameraMoveRefusal, CFG_REFUSAL, DENOISE_REFUSAL, NEGATIVE_REFUSAL, LORA_REFUSAL, GUIDES_REFUSAL,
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

const core = fs.readFileSync(path.join(root, "native", "core", "src", "ipc_engine.cpp"), "utf8");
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

console.log("\n# the values a core route accepts");
check("a core route fixes the guide at 1.0 and the denoise at 1.0", show(coreFixedSampling({ mode: "hybrid" })) === show({ cfg: 1, denoisingStrength: 1, negative: false }));
check("a legacy route fixes nothing", coreFixedSampling({ mode: "legacy" }) === null && coreFixedSampling(null) === null);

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
check("the guide sent is the route's, not the slider's", /cfg: cfgInEffect/.test(deck) && /const cfgInEffect = cfgForRequest\(cfgScale, coreSampling \? coreSampling\.cfg : null\)/.test(deck));
check("the denoise sent is the route's", /denoisingStrength: denoiseInEffect/.test(deck) && /const denoiseInEffect = coreSampling \? coreSampling\.denoisingStrength : denoisingStrength/.test(deck));
const guarded = (deck.match(/negativePrompt: (?:negativeInEffect|runNegative)\(styledNegative\)/g) ?? []).length;
check("every dispatch sends the guarded negative", guarded === 5, String(guarded));
check("an animate run guards by the checkpoint it lands on, not the selected one",
  (deck.match(/negativePrompt: runNegative\(styledNegative\)/g) ?? []).length === 2 &&
  /const runNegative = \(composed: string\) => \(runCoreSampling && !runCoreSampling\.negative \? "" : composed\)/.test(deck));
check("no dispatch still sends the raw negative", !/negativePrompt: styledNegative,/.test(deck));
check("the sliders show and carry the in-effect values", /value=\{cfgInEffect\}/.test(deck) && /value=\{denoiseInEffect\}/.test(deck));
check("the sliders are disabled on a core route", (deck.match(/disabled=\{coreSampling !== null\}/g) ?? []).length === 2);
check("the panel says why, in the core's words", /CFG_REFUSAL/.test(deck) && /DENOISE_REFUSAL/.test(deck) && /NEGATIVE_REFUSAL/.test(deck));

console.log("\n# guide frames (Z-273)");
check("a native route refuses a control clip", routeRefusesGuides({ mode: "native" }) === true);
check("a hybrid route refuses a control clip", routeRefusesGuides({ mode: "hybrid" }) === true);
check("a legacy route takes one", routeRefusesGuides({ mode: "legacy" }) === false);
check("an unpublished route makes no claim", routeRefusesGuides(null) === false && routeRefusesGuides(undefined) === false);

const rack = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx"), "utf8");
check("the rack's control clip is gated on the family AND the route", /const takesGuide = familyTakesGuide && !guidesRefused/.test(rack));
check("the rack says why the slot is off", /data-rack-guides-refused/.test(rack) && /GUIDES_REFUSAL/.test(rack));
check("a drop obeys the same gate as the button", /if \(!file \|\| !takesGuide\) return/.test(rack));

const deckForGuides = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");
check("the run drops the guide fields on a refusing route",
  /rackForRun = guidesRefused && rack \? \{ \.\.\.rack, guideFrames: null, guideMode: "" \} : rack/.test(deckForGuides));
check("both dispatch sites send the guarded payload",
  (deckForGuides.match(/guideFrames: rackForRun\.guideFrames/g) ?? []).length === 2,
  String((deckForGuides.match(/guideFrames: rackForRun\.guideFrames/g) ?? []).length));
check("the end frame still travels (the H3 route conditions from its staged latent)", /imageEndUrl: rackForRun\.imageEndUrl/.test(deckForGuides));
check("the deck hands the rack the route", /route=\{selectedModel\?\.route \?\? null\}/.test(deckForGuides));

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
