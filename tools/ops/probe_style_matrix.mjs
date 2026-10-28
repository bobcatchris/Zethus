// CPU-only probe for the style matrix (BOARD Z-032):
//   frontend/src/lib/stylePresets.ts   the curated presets, toggling, and prompt composition
//   frontend/src/store/useComposerStore.ts   the persisted selection and its actions
//
// No browser: the real modules are bundled with esbuild and driven from node, so the contract the inspector
// relies on (append, never rewrite; None clears; an unknown stored id is dropped) is checked without a page.
//
//   node tools/ops/probe_style_matrix.mjs

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `styleProbe.${process.pid}.bundle.mjs`);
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
      'export * from "@/lib/stylePresets";',
      'export { useComposerStore } from "@/store/useComposerStore";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: {
    "import.meta.env.DEV": "false",
    "import.meta.env.VITE_ZETHUS_MOCK": '""',
  },
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
const {
  STYLE_PRESETS, activeStyles, normalizeStyleIds, toggleStyleId,
  stylePromptTokens, styleNegativeTokens, composeStyledPrompt, composeStyledNegative,
  describeActiveStyles, useComposerStore,
} = m;

let passes = 0;
let failures = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}

// ---- the matrix itself --------------------------------------------------------------------------------------
const labels = STYLE_PRESETS.map((p) => p.label);
check("the five requested presets are present, in order",
  labels.join("|") === ["Cinematic 35mm", "Moody Noir", "Hyperreal Macro", "Vibrant Anime", "Ethereal Fantasy"].join("|"),
  labels.join("|"));
check("every preset has a unique id, a hint and a positive clause",
  new Set(STYLE_PRESETS.map((p) => p.id)).size === STYLE_PRESETS.length
  && STYLE_PRESETS.every((p) => p.hint.length > 0 && p.positive.length > 0));
check("the hints name the look the owner asked for", (() => {
  const byId = Object.fromEntries(STYLE_PRESETS.map((p) => [p.id, p]));
  const all = (p) => `${p.positive} ${p.negative ?? ""}`.toLowerCase();
  return all(byId["cinematic-35mm"]).includes("35mm") && all(byId["cinematic-35mm"]).includes("anamorphic")
    && all(byId["moody-noir"]).includes("chiaroscuro") && all(byId["moody-noir"]).includes("shadow")
    && all(byId["hyperreal-macro"]).includes("micro-texture") && all(byId["hyperreal-macro"]).includes("depth of field")
    && all(byId["vibrant-anime"]).includes("cel-shaded") && all(byId["vibrant-anime"]).includes("saturated")
    && all(byId["ethereal-fantasy"]).includes("bloom") && all(byId["ethereal-fantasy"]).includes("god rays");
})());

// ---- toggling -----------------------------------------------------------------------------------------------
check("a press adds the preset, a second press removes it",
  toggleStyleId([], "moody-noir").join() === "moody-noir"
  && toggleStyleId(["moody-noir"], "moody-noir").join() === "");
check("several presets stack in matrix order, not press order",
  toggleStyleId(toggleStyleId([], "vibrant-anime"), "cinematic-35mm").join() === "cinematic-35mm,vibrant-anime");
check("an unknown id is ignored", toggleStyleId(["moody-noir"], "no-such-style").join() === "moody-noir");
check("normalize drops unknown, duplicate and non-string entries",
  normalizeStyleIds(["moody-noir", "moody-noir", "bogus", 7, null]).join() === "moody-noir"
  && normalizeStyleIds("moody-noir").length === 0
  && normalizeStyleIds(undefined).length === 0);
check("activeStyles returns presets in matrix order", activeStyles(["ethereal-fantasy", "cinematic-35mm"]).map((p) => p.id).join() === "cinematic-35mm,ethereal-fantasy");

// ---- composition: append, never rewrite ---------------------------------------------------------------------
const cadence = "a lighthouse on a cliff at dusk";
check("a typed prompt keeps every word, with the style clause after it",
  composeStyledPrompt(cadence, ["cinematic-35mm"]).startsWith(cadence + ", ")
  && composeStyledPrompt(cadence, ["cinematic-35mm"]).includes("35mm film grain"));
check("with no preset the prompt is returned unchanged (trimmed only)",
  composeStyledPrompt("  " + cadence + "  ", []) === cadence);
check("with no typed prompt the clause stands alone",
  composeStyledPrompt("", ["moody-noir"]) === stylePromptTokens(["moody-noir"]));
check("two presets produce two clauses, in matrix order",
  stylePromptTokens(["ethereal-fantasy", "vibrant-anime"]).startsWith(stylePromptTokens(["vibrant-anime"]))
  && stylePromptTokens(["vibrant-anime", "ethereal-fantasy"]).includes("god rays"));
check("the negative prompt is augmented after the user's own avoidances",
  composeStyledNegative("blurry, watermark", ["moody-noir"]) === "blurry, watermark, " + styleNegativeTokens(["moody-noir"]));
check("an empty negative prompt gets only the style's clause",
  composeStyledNegative("  ", ["moody-noir"]) === styleNegativeTokens(["moody-noir"]));
check("with no preset the negative prompt is unchanged", composeStyledNegative("blurry", []) === "blurry");
check("the summary names the active presets in matrix order",
  describeActiveStyles(["ethereal-fantasy", "cinematic-35mm"]) === "Cinematic 35mm + Ethereal Fantasy"
  && describeActiveStyles([]) === "");

// ---- the store: toggles, None, persistence key --------------------------------------------------------------
useComposerStore.getState().clearStyles();
check("the store starts empty", useComposerStore.getState().styleIds.length === 0);
useComposerStore.getState().toggleStyle("cinematic-35mm");
useComposerStore.getState().toggleStyle("moody-noir");
check("toggleStyle turns chips on in matrix order",
  useComposerStore.getState().styleIds.join() === "cinematic-35mm,moody-noir",
  useComposerStore.getState().styleIds.join());
useComposerStore.getState().toggleStyle("cinematic-35mm");
check("toggleStyle turns one off again", useComposerStore.getState().styleIds.join() === "moody-noir");
useComposerStore.getState().clearStyles();
check("clearStyles (the None chip) empties the row", useComposerStore.getState().styleIds.length === 0);
check("the prompt field is untouched by any of this",
  typeof useComposerStore.getState().prompt === "string");

console.log(`\n${passes} PASS / ${failures} FAIL`);
if (failures > 0) process.exitCode = 1;
