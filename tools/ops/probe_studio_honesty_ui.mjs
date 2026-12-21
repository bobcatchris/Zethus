// CPU-only page probe for the Studio honesty fixes (Z-692 part 2, Argon msg 19:27):
//   (a) the negative prompt on the two LTX native routes says "Negative prompt is not used by this model."
//   (b) the LoRA warning on a native checkpoint says the gateway refuses the run (no "will fail"; no Python worker since 2026-12-20)
//   (c) continue video, reference pictures, the painted area and Prompt+ (FastH3) show the same worker line
//       the start and end pictures already show
//
//   node tools/ops/probe_studio_honesty_ui.mjs
//
// Each fix is checked on the bad case (the note fires) and the good case (it stays silent). The decisions are
// executed by bundling frontend/src/lib/routeLimits.ts with esbuild; the components are pinned by reading their
// source (the same way probe_control_image_ui pins its drop handlers), since no browser runs here.
// Exit code 0 = every check passed.
import { createRequire } from "node:module";
import { bundlePage, runPageInChrome } from "./bred_harness.mjs";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp", "probe_studio_honesty");
fs.mkdirSync(tempDir, { recursive: true });

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}

// Bundle the lib (type-only imports are erased) and load it.
const outFile = path.join(tempDir, "routeLimits.mjs");
await esbuild.build({
  entryPoints: [path.join(frontend, "src", "lib", "routeLimits.ts")],
  bundle: true,
  format: "esm",
  platform: "neutral",
  outfile: outFile,
  logLevel: "silent",
});
const rl = await import(pathToFileURL(outFile).href);

const native = { mode: "native" };
const hybrid = { mode: "hybrid" };
const legacy = { mode: "legacy" };

// (a) negative prompt on the two LTX native routes
check("(a) bad: LTX distilled native says negative not used", rl.negativeNotUsed(hybrid, "ltx25_distilled") === true);
check("(a) bad: LTX uncensored native says negative not used", rl.negativeNotUsed(hybrid, "ltx25_uncensored") === true);
check("(a) good: worker-route LTX stays silent", rl.negativeNotUsed(legacy, "ltx23_uncensored") === false);
check("(a) good: FastH3 native stays silent (its sampling note already says so)", rl.negativeNotUsed(hybrid, "h3_fasth3_omni") === false);
check("(a) good: no family makes no claim", rl.negativeNotUsed(hybrid, null) === false);
check("(a) wording is the owner's sentence", rl.NEGATIVE_NOT_USED_NOTE === "Negative prompt is not used by this model.");

// (c) the one route line, and where it fires. Since the Python engine left (2026-12-20) nothing runs a job the core would not
// take: the gateway makes it not runnable and the dispatch fails it with the reason, so the line says that.
const still = rl.workerRouteNote(hybrid, "ltx25_distilled", { still: true, guide: false });
check("(c) start picture shows the gateway-refuses line (bad case)", typeof still === "string" && still.startsWith("The gateway refuses this run, so the job is not started:"));
check("(c) the start picture line ends with the shared sentence", still.endsWith(". Nothing is stripped."));
check("(c) the line names no Python worker", typeof still === "string" && !still.includes("Python worker"));
check("(c) good: worker route shows no route line", rl.workerRouteNote(legacy, "ltx23_uncensored", { still: true, guide: false }) === null);
check("(c) good: Prompt+ has no route line (the core's own enhancer rewrites on every core route, owner report 2026-12-13)", typeof rl.promptPlusRunsOnWorker === "undefined");

// Source pins: each surface uses the helper, and the old wording is gone.
const src = (rel) => fs.readFileSync(path.join(frontend, "src", rel), "utf8");
const deck = src("components/inspector/InspectorDeck.tsx");
const cont = src("components/inspector/ContinuePanel.tsx");
const refs = src("components/inspector/ReferencePicker.tsx");
const rack = src("components/inspector/ConditioningRack.tsx");
const lora = src("components/inspector/LoraDrawer.tsx");
const inpaint = src("components/inpaint/InpaintEditor.tsx");

check("(a) deck shows the negative line under the negative field", deck.includes("data-negative-not-used") && deck.includes("negativeNotUsed(selectedModel?.route ?? null, family)"));
check("(b) LoRA warning, unforced: says the gateway refuses the run and nothing is stripped", lora.includes("The gateway refuses this run, so the job is not started: nothing is stripped. Clear the stack to run."));
check("(b) LoRA warning names no Python worker", !/Python worker/.test(lora));
check("(b) LoRA warning, forced: says the run will fail, and why", lora.includes("This route is forced native, so the core gets the stack as it is and the run will fail."));
check("(b) LoRA warning splits on route.forced (the forced sentence is the one that says will fail)", lora.includes("const forcedRoute = selected?.route?.forced === true;") && /forcedRoute\s*\r?\n?\s*\?\s*"This route is forced native/.test(lora) && !/"[^"]*will fail/.test(lora.replace(/"This route is forced native[^"]*"/, "")));
check("(b) LoRA stack's Clear button is kept (feature kept)", lora.includes("Clear the stack"));
// The deck's <ContinuePanel> element carries its own route. Matched inside that element only (not anywhere in the file).
const continueRoutePinned = (src) => {
  const el = src.match(/<ContinuePanel\b[\s\S]*?\/>/);
  return !!el && el[0].includes("route={selectedModel?.route ?? null}");
};
check("(c) the deck's continue panel element gets the selected route", continueRoutePinned(deck));
// The continue note is rendered by the real panel (see the render checks below), not read from the source.
check("(c) reference picker gets the route from the rack", rack.includes("route={route}") && refs.includes("data-reference-worker-note"));
check("(c) reference note fires only once a picture is picked, and only where the route does not take the pictures (the route record's image_refs)",
  refs.includes("refs.length > 0 && routeIsCore(route) && route !== null && route.image_refs !== true && route.forced !== true"));
check("(c) the reference picker claims no background removal (nothing removes a picture's background since the Python engine left)", !/background behind people or objects is removed/i.test(refs));
check("(c) painted-area note on the inpaint editor, silent when blocked", inpaint.includes("data-inpaint-worker-note") && inpaint.includes("!blocker && routeIsCore"));
check("(c) good: the deck carries no Prompt+ route line", !deck.includes("data-prompt-plus-worker-note") && !deck.includes("promptPlusRunsOnWorker"));

// (c) the continue note, rendered by the REAL panel: ContinuePanel is bundled from frontend/src and server-rendered
// with a chosen source, so a dead continue block (a `{false && (` in the panel) or a dropped route cannot pass.
const WORKER_LINE_CONTINUE = "the native core does not take a continuation video";
// The panel is rendered in headless Chrome (react-dom/client), not on the server: zustand's React hook reads the
// store's initial state during a server render, so a choice set before the render would not reach the panel.
function panelEntry(family, route, source) {
  return `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { ContinuePanel } from "@/components/inspector/ContinuePanel";
import { useContinuationStore } from "@/store/useContinuationStore";
const results = [];
useContinuationStore.setState({
  source: ${JSON.stringify(source)},
  uploadData: ${JSON.stringify(source === "upload" ? "data:video/mp4;base64,AAAA" : null)},
  uploadName: ${JSON.stringify(source === "upload" ? "clip.mp4" : null)},
  videoPath: null,
  truncate: 0,
});
const div = document.createElement("div");
document.getElementById("root").appendChild(div);
flushSync(() => createRoot(div).render(React.createElement(ContinuePanel, { family: ${JSON.stringify(family)}, hasStartImage: false, route: ${JSON.stringify(route)} })));
results.push({ name: "rendered", ok: true, detail: div.textContent });
const s = document.createElement("script");
s.type = "application/json";
s.id = "bred-result";
s.textContent = JSON.stringify(results).split("<").join("\\u003c");
document.body.appendChild(s);
`;
}
async function renderPanel(name, plugins, family, route, source) {
  const htmlPath = await bundlePage(name, panelEntry(family, route, source), plugins);
  return runPageInChrome(htmlPath).map((r) => r.detail).join("\n");
}
// A plugin that rewrites one anchor in one source file while bundling (the file on disk is untouched).
function anchorMutant(fileEnd, from, to) {
  return {
    name: "anchor:" + fileEnd,
    setup(build) {
      build.onLoad({ filter: /\.(tsx?|jsx?)$/ }, async (args) => {
        if (!args.path.replace(/\\/g, "/").endsWith(fileEnd)) return undefined;
        const text = fs.readFileSync(args.path, "utf8");
        if (!text.includes(from)) throw new Error("mutant anchor not found in " + fileEnd);
        return { contents: text.replace(from, to), loader: args.path.endsWith(".tsx") ? "tsx" : "ts" };
      });
    },
  };
}
const HYBRID = { mode: "hybrid" };
const LEGACY = { mode: "legacy" };
const panelGood = await renderPanel("panel-good", [], "ltx25_distilled", HYBRID, "upload");
check("(c) continue note shows on a native LTX route once a source is chosen", panelGood.includes(WORKER_LINE_CONTINUE), "rendered panel has no continue worker line");
const panelWorker = await renderPanel("panel-worker-route", [], "ltx25_distilled", LEGACY, "upload");
check("(c) continue note stays silent on a worker route", !panelWorker.includes(WORKER_LINE_CONTINUE), "the continue worker line shows on a worker route");
const panelNoSource = await renderPanel("panel-no-source", [], "ltx25_distilled", HYBRID, "none");
check("(c) continue note stays silent with no source chosen", !panelNoSource.includes(WORKER_LINE_CONTINUE), "the continue worker line shows with no source chosen");

// Mutants (each must flip the check it names).
const deadContinueBlock = await renderPanel("panel-mutant-dead-block", [anchorMutant("src/components/inspector/ContinuePanel.tsx", "{continueOnWorker && (", "{false && (")], "ltx25_distilled", HYBRID, "upload");
check('mutant "continue block is dead ({false && (" in the panel)" is caught by "(c) continue note shows on a native LTX route once a source is chosen"', !deadContinueBlock.includes(WORKER_LINE_CONTINUE), "the mutant still shows the note");
const deckDroppedRoute = deck.replace(/(<ContinuePanel\b[\s\S]*?)route=\{selectedModel\?\.route \?\? null\}/, "$1route={null}");
check('mutant "the deck drops the route from the continue panel element" is caught by "(c) the deck\'s continue panel element gets the selected route"', deckDroppedRoute !== deck && !continueRoutePinned(deckDroppedRoute), "the element pin still passes with the route dropped");

console.log(`\n${passes} passed, ${failures} failed`);
process.exit(failures === 0 ? 0 : 1);
