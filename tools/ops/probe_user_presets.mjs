// CPU-only probe for user presets (Z-166): frontend/src/lib/presets.ts, the list store, and the two stores a
// preset is applied through.
//
//   node tools/ops/probe_user_presets.mjs
//
// It bundles the real modules with esbuild and imports them in Node, the same way probe_style_matrix.mjs reads
// the composer store. That matters: "Apply" is judged by calling `applyPreset` with the *composer*, *settings*
// and *rack* stores' own actions and then reading their state back, so the check is that a preset lands in the
// stores the inspector draws from - not that a mock received the values.
//
// What is deliberately not here: the panel's DOM (a browser is needed; the wiring is checked in source at the
// end) and the file download (a browser API). The file *format* is judged here, because that is the part that
// has to survive being edited by hand and shipped between machines.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, "user_presets.bundle.mjs");
await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/presets";',
      'export { usePresetStore } from "@/store/usePresetStore";',
      'export { useComposerStore } from "@/store/useComposerStore";',
      'export { useSettingsStore } from "@/store/useSettingsStore";',
      'export { useRackStore } from "@/store/useRackStore";',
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
const {
  PRESET_VERSION,
  CFG_RANGE,
  DENOISE_RANGE,
  captureConfig,
  presetName,
  makePreset,
  sameConfig,
  serializePresets,
  parsePresets,
  mergePresets,
  sortPresets,
  presetFileName,
  applyPreset,
  usePresetStore,
  useComposerStore,
  useSettingsStore,
  useRackStore,
} = m;

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

const base = {
  aspect: "9:16",
  tier: "1.5k",
  clipSeconds: 3,
  styleIds: ["moody-noir", "cinematic-35mm"],
  cameraMotion: "zoom_in",
  promptPlus: true,
  rgba: true,
  negativePrompt: "blurry, text",
  cfgScale: 7.5,
  denoisingStrength: 0.45,
  seedLocked: true,
  shape: "480x832",
  frames: 73,
};

console.log("== what a preset holds ==");
const captured = captureConfig(base);
check(
  "captureConfig keeps every field a preset is meant to hold",
  captured.aspect === "9:16" &&
    captured.tier === "1.5k" &&
    captured.clipSeconds === 3 &&
    show(captured.styleIds) === show(["cinematic-35mm", "moody-noir"]) &&
    captured.cameraMotion === "zoom_in" &&
    captured.promptPlus === true &&
    captured.rgba === true &&
    captured.negativePrompt === "blurry, text" &&
    captured.cfgScale === 7.5 &&
    captured.denoisingStrength === 0.45 &&
    captured.seedLocked === true &&
    captured.shape === "480x832" &&
    captured.frames === 73,
  show(captured)
);
check(
  "the prompt is not a field of a preset (applying one never rewrites what was typed)",
  !Object.prototype.hasOwnProperty.call(captured, "prompt") && !("prompt" in captured)
);
check(
  "an empty input takes the composer's own defaults, not zeroes",
  captureConfig({}).aspect === "16:9" &&
    captureConfig({}).tier === "auto" &&
    captureConfig({}).cfgScale === 1 &&
    captureConfig({}).denoisingStrength === 1 &&
    captureConfig({}).clipSeconds === 5 &&
    captureConfig({}).shape === null &&
    captureConfig({}).frames === null,
  show(captureConfig({}))
);
check(
  "CFG is clamped to the slider's own range and snapped to its step",
  captureConfig({ cfgScale: 99 }).cfgScale === CFG_RANGE.max &&
    captureConfig({ cfgScale: -5 }).cfgScale === CFG_RANGE.min &&
    captureConfig({ cfgScale: 7.26 }).cfgScale === 7.5,
  `${captureConfig({ cfgScale: 99 }).cfgScale} / ${captureConfig({ cfgScale: -5 }).cfgScale} / ${captureConfig({ cfgScale: 7.26 }).cfgScale}`
);
check(
  "denoise is clamped to 0.05..1 and snapped to 0.05",
  captureConfig({ denoisingStrength: 0 }).denoisingStrength === DENOISE_RANGE.min &&
    captureConfig({ denoisingStrength: 9 }).denoisingStrength === 1 &&
    captureConfig({ denoisingStrength: 0.46 }).denoisingStrength === 0.45,
  show([captureConfig({ denoisingStrength: 0 }).denoisingStrength, captureConfig({ denoisingStrength: 9 }).denoisingStrength])
);
check(
  "an unknown tier falls back to auto instead of travelling as a typo",
  captureConfig({ tier: "8k" }).tier === "auto"
);
check(
  "a style list is de-duplicated and comes back in the matrix order the chips use",
  show(captureConfig({ styleIds: ["moody-noir", "moody-noir", "cinematic-35mm"] }).styleIds) === show(["cinematic-35mm", "moody-noir"])
);
check(
  "an unknown camera move falls back to the still that holds",
  captureConfig({ cameraMotion: "barrel_roll" }).cameraMotion === "static"
);
check(
  "a frame count that is not a positive number is null, not NaN",
  captureConfig({ frames: -3 }).frames === null && captureConfig({ frames: "22" }).frames === 22
);

console.log("\n== names ==");
check("a name is trimmed and its whitespace collapsed", presetName("  Night   shot  ") === "Night shot");
check("an empty name is refused", (() => { try { presetName("   "); return false; } catch { return true; } })());
check("a 61-character name is refused", (() => { try { presetName("x".repeat(61)); return false; } catch { return true; } })());
check("a 60-character name is accepted", presetName("x".repeat(60)).length === 60);

console.log("\n== the list: save, replace by name, delete ==");
const store = usePresetStore;
store.getState().clear();
const first = store.getState().save("Night shot", base);
check("save returns the stored preset", first.ok && first.preset.name === "Night shot", show(first));
check("the list holds it", store.getState().presets.length === 1);
const again = store.getState().save("night SHOT", { ...base, cfgScale: 3 });
check(
  "saving the same name again updates that preset instead of stacking a twin, and keeps the name it had",
  store.getState().presets.length === 1 &&
    store.getState().presets[0].id === first.preset.id &&
    store.getState().presets[0].config.cfgScale === 3 &&
    store.getState().presets[0].name === "Night shot",
  show(store.getState().presets.map((p) => [p.id, p.name, p.config.cfgScale]))
);
const refused = store.getState().save("  ", base);
check("a save with no name is refused with a reason and changes nothing", !refused.ok && store.getState().presets.length === 1, show(refused));
const second = store.getState().save("Day shot", { ...base, aspect: "16:9", cfgScale: 2 });
check("a second name is a second preset", second.ok && store.getState().presets.length === 2);
store.getState().remove(second.preset.id);
check("delete removes exactly that one", store.getState().presets.length === 1 && store.getState().presets[0].name === "Night shot");

console.log("\n== apply: the real stores, not a mock ==");
// Reset the three stores to something that is *not* the preset, then apply it.
useComposerStore.setState({ aspect: "1:1", tier: "auto", clipSeconds: 1, promptPlus: false, rgba: false, styleIds: [], cameraMotion: "static" });
useSettingsStore.setState({ negativePrompt: "", cfgScale: 1, denoisingStrength: 1, seedLocked: false });
useRackStore.setState({ shape: null, frames: null });
const preset = store.getState().presets[0];
applyPreset(preset, {
  setAspect: useComposerStore.getState().setAspect,
  setTier: useComposerStore.getState().setTier,
  setClipSeconds: useComposerStore.getState().setClipSeconds,
  setPromptPlus: useComposerStore.getState().setPromptPlus,
  setRgba: useComposerStore.getState().setRgba,
  setStyles: useComposerStore.getState().setStyles,
  setCameraMotion: useComposerStore.getState().setCameraMotion,
  setNegativePrompt: useSettingsStore.getState().setNegativePrompt,
  setCfgScale: useSettingsStore.getState().setCfgScale,
  setDenoisingStrength: useSettingsStore.getState().setDenoisingStrength,
  setSeedLocked: useSettingsStore.getState().setSeedLocked,
  setShape: useRackStore.getState().setShape,
  setFrames: useRackStore.getState().setFrames,
});
const composer = useComposerStore.getState();
const settings = useSettingsStore.getState();
const rack = useRackStore.getState();
check(
  "the composer store carries the preset's frame, length and look",
  composer.aspect === preset.config.aspect &&
    composer.tier === preset.config.tier &&
    composer.clipSeconds === preset.config.clipSeconds &&
    show(composer.styleIds) === show(preset.config.styleIds) &&
    composer.cameraMotion === preset.config.cameraMotion &&
    composer.promptPlus === preset.config.promptPlus &&
    composer.rgba === preset.config.rgba,
  show({ aspect: composer.aspect, tier: composer.tier, clip: composer.clipSeconds, styles: composer.styleIds })
);
check(
  "the settings store carries the preset's negative and sampling",
  settings.negativePrompt === preset.config.negativePrompt &&
    settings.cfgScale === preset.config.cfgScale &&
    settings.denoisingStrength === preset.config.denoisingStrength &&
    settings.seedLocked === preset.config.seedLocked,
  show({ neg: settings.negativePrompt, cfg: settings.cfgScale, den: settings.denoisingStrength })
);
check(
  "the rack store carries the preset's H3 frame",
  rack.shape === preset.config.shape && rack.frames === preset.config.frames,
  show({ shape: rack.shape, frames: rack.frames })
);
check(
  "applying leaves the prompt alone",
  useComposerStore.getState().prompt === composer.prompt
);

console.log("\n== export and import ==");
const text = store.getState().exportText();
const parsed = JSON.parse(text);
check("the file is versioned and holds the list", parsed.version === PRESET_VERSION && Array.isArray(parsed.presets) && parsed.presets.length === 1, show(parsed.version));
const round = parsePresets(text);
check("a file round-trips to the same configuration", round.presets.length === 1 && sameConfig(round.presets[0].config, preset.config));
check("serializePresets ends with a newline (a text file, not a blob)", serializePresets(store.getState().presets).endsWith("\n"));

const merged = mergePresets(store.getState().presets, [{ ...preset, config: { ...preset.config, cfgScale: 5 } }]);
check("an id already in the list is replaced, not duplicated", merged.presets.length === 1 && merged.replaced === 1 && merged.added === 0, show(merged.added + "/" + merged.replaced));
const renamed = mergePresets(store.getState().presets, [{ ...preset, id: "other-id" }]);
check("a second preset with the same name is kept and disambiguated", renamed.added === 1 && renamed.presets.length === 2 && /\(2\)$/.test(renamed.presets.find((p) => p.id === "other-id").name), show(renamed.presets.map((p) => p.name)));

const imported = store.getState().importText(text);
check("importing a file through the store reports what it did", imported.added === 0 && imported.replaced === 1, show(imported));
let threw = false;
try { parsePresets("{ not json"); } catch { threw = true; }
check("a file that is not JSON is refused whole", threw);
threw = false;
try { parsePresets(JSON.stringify({ version: 1, nope: [] })); } catch { threw = true; }
check("a JSON file with no preset list is refused whole", threw);
const partial = parsePresets(JSON.stringify({
  version: PRESET_VERSION,
  presets: [{ id: "good", name: "Good", config: { cfgScale: 2 } }, { id: "", name: "No id" }, { id: "bad", name: "   " }],
}));
check(
  "one unreadable row does not cost the rest of the file",
  partial.presets.length === 1 && partial.rejected.length === 2 && partial.presets[0].id === "good",
  show({ kept: partial.presets.length, rejected: partial.rejected })
);
const future = parsePresets(JSON.stringify({ version: PRESET_VERSION, presets: [{ id: "f", name: "Future", version: PRESET_VERSION + 1, config: {} }] }));
check("a preset from a newer build is refused rather than misread", future.presets.length === 0 && future.rejected.length === 1, show(future.rejected));

console.log("\n== order and file names ==");
const older = makePreset("Older", captured, "a", "2026-10-01T00:00:00.000Z");
const newer = makePreset("Newer", captured, "b", "2026-10-30T00:00:00.000Z");
check("the list is newest first", show(sortPresets([older, newer]).map((p) => p.name)) === show(["Newer", "Older"]));
check("a name becomes a safe file name", presetFileName("Night shot / v2") === "zethus-preset-night-shot-v2.json", presetFileName("Night shot / v2"));
check("a name with nothing usable still names a file", presetFileName("///") === "zethus-preset-untitled.json");

console.log("\n== the panel is wired to these functions ==");
const deck = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");
const panel = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "PresetManager.tsx"), "utf8");
check("the deck captures from the stores that own each field", /captureConfig\(\{/.test(deck) && /shape: h3Shape \? h3Shape\.id : null/.test(deck));
check("the deck applies through the shared function with the stores' own setters", /applyPreset\(preset, \{/.test(deck) && /setShape: setRackShape/.test(deck));
check("the panel renders a save row, the list, and the import/export pair", /aria-label="Preset name"/.test(panel) && /aria-label="Saved presets"/.test(panel) && /Import presets from a JSON file/.test(panel));
check("the panel says a preset does not hold the prompt", /never rewrites what you typed/.test(panel));
check("the deck renders the panel", /<PresetManager current=\{presetConfig\}/.test(deck));

console.log(`\n${failures === 0 ? "PASS" : "FAIL"}  probe_user_presets: ${failures} failure${failures === 1 ? "" : "s"}`);
process.exit(failures === 0 ? 0 : 1);
