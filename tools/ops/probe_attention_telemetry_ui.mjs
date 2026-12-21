// CPU-only probe for the attention selector and the shot receipt's telemetry (Z-134).
//
//   node tools/ops/probe_attention_telemetry_ui.mjs
//
// Two things are checked, both against something outside the UI that could disagree with it:
//
//   A. The attention chips. The four labels the panel must show are pinned exactly, and the resolution of
//      "auto" is compared with the worker's own rule: `config.ATTENTION_FAMILY_AUTO` and `config.attention_for`
//      are read out of backend/app/config.py and the table the panel uses must agree with them key for key.
//      A UI that says "Auto (Veda on H3)" while the worker resolves auto to flash on H3 would be worse than no
//      label at all, so that is what this section is for.
//
//   B. The receipt's timing. The Phase 2 exit receipt on disk
//      (outputs/receipts/20261029-091140_z094_phase2_exit_pass.json) is the ground truth: the five phase
//      figures are compared with the receipt's own numbers, and the converged step time is compared with the
//      receipt's own `step_times_s` history - including the claim that dropping the cold first step changes the
//      figure, which is the whole reason the readout is a median over the tail rather than a mean.
//
// No browser, no GPU, no gateway. Exit code 0 = every check passed.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { execFileSync } from "node:child_process";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
// Source text is compared as it reads, not as it is stored. `core.autocrlf=true` in this checkout means a file git
// rewrote carries CRLF while a file an editor wrote carries LF, so a `\n    },` pin would pass or fail on how the
// file was checked out rather than on what it says. Measured 2026-10-31: `afa0f12` re-wrote engine_bridge.py with
// CRLF and seven green pins went red with nothing changed in the code they check.
const readSrc = (p) => fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
/** Every `.py` file under a directory, so a claim about "no backend file" is walked rather than sampled. */
const pyFiles = (dir) =>
  fs.existsSync(dir)
    ? fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
        const p = path.join(dir, e.name);
        if (e.isDirectory()) return e.name === "__pycache__" ? [] : pyFiles(p);
        return e.name.endsWith(".py") ? [p] : [];
      })
    : [];

const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const out = path.join(root, "Temp", `attnTelemetryProbe.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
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
      'export * from "@/lib/engineSettings";',
      'export * from "@/lib/shotTiming";',
      'export * from "@/lib/engineProvenance";',
      'export * from "@/lib/enhancedPrompt";',
      'export * from "@/lib/unloadOutcome";',
      'export * from "@/lib/lastGeneration";',
      'export * from "@/lib/startFrame";',
      'export * from "@/lib/samplingChoice";',
      'export * from "@/lib/stepCache";',
      'export * from "@/lib/presetOutcome";',
      'export * from "@/lib/geometryOutcome";',
      'export * from "@/lib/routeLimits";',
      // namespaced on purpose: lib/lora re-exports routeIsCore/routeRefusesLoras, and a second star export of the
      // same names would be ambiguous rather than additive
      'export * as loraDoor from "@/lib/lora";',
      'export * from "@/store/useZethusStore";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  outfile: out,
  logLevel: "silent",
});
const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

// -----------------------------------------------------------------------------------------------------------
// A. The attention selector (Z-134)
// -----------------------------------------------------------------------------------------------------------
console.log("== the four chips ==");
check("auto names no backend with no family and no platform in hand", lib.attentionChipLabel("auto") === "Auto", lib.attentionChipLabel("auto"));
check("veda reads 'Veda (Sparse)'", lib.attentionChipLabel("veda") === "Veda (Sparse)", lib.attentionChipLabel("veda"));
check("flash reads 'Flash (Dense)'", lib.attentionChipLabel("flash") === "Flash (Dense)", lib.attentionChipLabel("flash"));
check("sdpa reads 'SDPA'", lib.attentionChipLabel("sdpa") === "SDPA", lib.attentionChipLabel("sdpa"));
// The fifth backend, added by the 2026-10-29 19:30 dual-model directive: FastH3 Omni's own sparse student.
check("vsa reads 'VSA (Sparse)'", lib.attentionChipLabel("vsa") === "VSA (Sparse)", lib.attentionChipLabel("vsa"));
check("vsa has a hint of its own", lib.attentionHint("vsa").length > 30 && /sparse/i.test(lib.attentionHint("vsa")), lib.attentionHint("vsa"));
check("an unknown backend is shown as the wire sent it", lib.attentionChipLabel("triton") === "TRITON");
check(
  "each of the five has a hint that says what it trades",
  ["auto", "veda", "vsa", "flash", "sdpa"].every((id) => lib.attentionHint(id).length > 30)
);

const base = lib.DEFAULT_ENGINE_SETTINGS;
const hw = {
  vendor: "AMD",
  backend: "rocm",
  device: "AMD Radeon RX 7900 XTX",
  total_vram_mb: 24560,
  vram_cap_mb: 20876,
  attention_modes: ["auto", "veda", "flash", "sdpa"],
};
const settings = { ...base, hardware: hw, attention_modes: base.attention_modes };
const offered = lib.attentionOptions(settings).map((o) => o.id);
check("a machine with veda/flash/sdpa is offered all four, auto first", show(offered) === show(["auto", "veda", "flash", "sdpa"]), show(offered));
const sageBox = { ...settings, hardware: { ...hw, attention_modes: ["auto", "veda", "flash", "sage", "sdpa"] } };
check(
  "sage appears only when the worker reports it",
  lib.attentionOptions(sageBox).some((o) => o.id === "sage") && !offered.includes("sage")
);
check(
  "the chips the panel shows for this machine are the four the ticket names",
  show(offered.map((id) => lib.attentionChipLabel(id))) ===
    show(["Auto", "Veda (Sparse)", "Flash (Dense)", "SDPA"]),
  show(offered.map((id) => lib.attentionChipLabel(id)))
);
// VSA is a real backend the worker can run, so it appears exactly when the machine reports it - the same rule
// as Sage, and the reason no component change was needed for the fifth mode.
const vsaBox = { ...settings, hardware: { ...hw, attention_modes: ["auto", "veda", "vsa", "flash", "sdpa"] } };
check(
  "vsa appears once the worker reports it",
  lib.attentionOptions(vsaBox).some((o) => o.id === "vsa") && !offered.includes("vsa")
);
check(
  "vsa's chip reads 'VSA (Sparse)' in the panel's own list",
  lib.attentionChipLabel(lib.attentionOptions(vsaBox).find((o) => o.id === "vsa").id) === "VSA (Sparse)"
);

console.log("\n== auto's resolution, against the worker's own rule ==");
const configPy = readSrc(path.join(root, "backend", "app", "config.py"));
const tableMatch = /ATTENTION_FAMILY_AUTO\s*=\s*\{([^}]*)\}/.exec(configPy);
const workerTable = {};
if (tableMatch) {
  for (const pair of tableMatch[1].split(",")) {
    const m = /"([^"]+)"\s*:\s*"([^"]+)"/.exec(pair);
    if (m) workerTable[m[1]] = m[2];
  }
}
check("the worker's auto table was found in config.py", Object.keys(workerTable).length > 0, show(workerTable));
check(
  "the panel's auto table is the worker's, key for key",
  show(Object.entries(lib.ATTENTION_FAMILY_AUTO).sort()) === show(Object.entries(workerTable).sort()),
  `ui=${show(lib.ATTENTION_FAMILY_AUTO)} worker=${show(workerTable)}`
);
check(
  "config.py still resolves auto per family (the rule this mirrors)",
  /def attention_for\(/.test(configPy) && /ATTENTION_FAMILY_AUTO\.get\(family/.test(configPy)
);
check("auto on h3_fl2va resolves to veda", lib.resolveAttention("auto", "h3_fl2va", "flash") === "veda");
check("auto on h3_eros resolves to veda", lib.resolveAttention("auto", "h3_eros", "flash") === "veda");
check("auto on wan22 resolves to the platform kernel", lib.resolveAttention("auto", "wan22", "flash") === "flash");
// The two H3 models take different sparse paths, which is the whole point of the dual-model directive.
check("auto on h3_fasth3_omni resolves to vsa", lib.resolveAttention("auto", "h3_fasth3_omni", "flash") === "vsa", lib.resolveAttention("auto", "h3_fasth3_omni", "flash"));
check("auto with no family resolves to the platform kernel", lib.resolveAttention("auto", null, "flash") === "flash");
check("an explicit choice wins on every family", ["veda", "vsa", "flash", "sdpa"].every((m) => lib.resolveAttention(m, "h3_fl2va", "flash") === m));
check("the platform kernel is read from the health, not assumed", lib.platformAttention({ ...hw, attention_modes: ["auto", "sdpa"] }) === "sdpa");
check("flash wins when the health reports it", lib.platformAttention(hw) === "flash");
check("nothing reported means sdpa, the portable one", lib.platformAttention(null) === "sdpa");
check(
  "with no checkpoint the note reads as a table of families, not as this selection (Z-389)",
  lib.attentionResolutionNote(settings) ===
    "No checkpoint selected: Auto resolves per family - Veda on MiniMax H3 (FL2VA), VSA on FastH3 Omni, Flash (Dense) everywhere else.",
  String(lib.attentionResolutionNote(settings))
);
check(
  "the note names both H3 paths, since they resolve differently",
  /Veda on MiniMax H3/.test(lib.attentionResolutionNote(settings)) &&
    /VSA on FastH3 Omni/.test(lib.attentionResolutionNote(settings))
);
check(
  "the note names the family on screen, the frame threshold and the gate state, and the core's own rule (no legacy route since 2026-12-20)",
  lib.attentionResolutionNote(settings, "h3_fl2va") ===
    "Auto resolves to Veda (Sparse) on h3_fl2va only from 100 frames up and with the sparse gate engaged (with unengaged gates, the gateway falls back to Flash (Dense)); the native core runs Flash (Dense) at every length until a visual-quality gate approves the sparse path.",
  String(lib.attentionResolutionNote(settings, "h3_fl2va"))
);
check(
  "and the other H3 path on screen resolves to VSA (the family declares no dense mode; no legacy route is described)",
  lib.attentionResolutionNote(settings, "h3_fasth3_omni") ===
    "Auto resolves to VSA (Sparse) on h3_fasth3_omni: the family declares no dense mode, so auto is its sparse mode.",
  String(lib.attentionResolutionNote(settings, "h3_fasth3_omni"))
);
check(
  "no attention note names a legacy route, a legacy loader or a legacy worker (the Python engine left on 2026-12-20)",
  ["h3_fl2va", "h3_fasth3_omni", "wan22", "ltx25_distilled"].every(
    (fam) => !/legacy|Python worker/i.test(String(lib.attentionResolutionNote(settings, fam)))
  ) &&
    !/legacy loader/i.test(String(lib.attentionRefusalNote("ltx25_distilled", "vsa"))) &&
    !/legacy loader/i.test(String(lib.attentionResolutionNote({ ...settings, attention: "vsa" }, "h3_fl2va"))) &&
    !/legacy loader/i.test(String(lib.attentionResolutionNote({ ...settings, attention: "veda" }, "h3_fl2va"))),
  [
    String(lib.attentionResolutionNote(settings, "h3_fl2va")),
    String(lib.attentionResolutionNote({ ...settings, attention: "vsa" }, "h3_fl2va")),
    String(lib.attentionRefusalNote("ltx25_distilled", "vsa")),
  ].join(" || ")
);
// a0aa46a / `auto_for_family` (native/core/src/ipc_engine.cpp:101): a manifest that declares no dense mode never
// gets a dense `auto`, and h3_fasth3_omni.json declares only ["vsa"]. The note promised Flash (Dense) there.
check(
  "FastH3's note does not promise a dense native run the manifest forbids",
  !/native core runs Flash \(Dense\)/i.test(String(lib.attentionResolutionNote(settings, "h3_fasth3_omni"))) &&
    /no dense mode/i.test(String(lib.attentionResolutionNote(settings, "h3_fasth3_omni"))),
  String(lib.attentionResolutionNote(settings, "h3_fasth3_omni"))
);
// The mirror of `auto_for_family` reads the manifests: only FastH3 has nowhere dense to fall. If a manifest gains
// a dense mode, this table and the note go stale together, so the probe pins the table against the files.
check(
  "the native-auto table names only the families whose manifest declares no dense mode",
  JSON.stringify(Object.keys(lib.NATIVE_AUTO_SPARSE)) === JSON.stringify(["h3_fasth3_omni", "h3_fasth3_omni_w4a8"]) &&
    lib.NATIVE_AUTO_SPARSE.h3_fasth3_omni === "vsa" &&
    lib.NATIVE_AUTO_SPARSE.h3_fasth3_omni_w4a8 === "vsa",
  JSON.stringify(lib.NATIVE_AUTO_SPARSE)
);
check(
  "a dense-mode family still gets the dense caveat",
  /native core runs Flash \(Dense\) at every length/.test(String(lib.attentionResolutionNote(settings, "h3_fl2va"))),
  String(lib.attentionResolutionNote(settings, "h3_fl2va"))
);
// d15edd7: `auto` is dense flash at every length in the native core, and 30bd7dc sets the legacy key from the
// loaded wiring with no tile-budget test. A note promising a short-clip fallback is false on both routes.
check(
  "no note promises a short-clip fallback any more",
  !/short clip|tile budget allows/i.test(String(lib.attentionResolutionNote(settings, "h3_fl2va"))) &&
    !/short clip|tile budget allows/i.test(String(lib.attentionResolutionNote(settings, "h3_fasth3_omni"))),
  String(lib.attentionResolutionNote(settings, "h3_fasth3_omni"))
);
check(
  "a dense family's note carries no budget caveat",
  lib.attentionResolutionNote(settings, "wan22") === "Auto resolves to Flash (Dense) on wan22.",
  String(lib.attentionResolutionNote(settings, "wan22"))
);
check(
  "auto's hint no longer promises a short-clip fallback",
  !/fall back to Flash/i.test(lib.attentionHint("auto")),
  lib.attentionHint("auto")
);
check(
  "auto's hint says the native core runs dense at every length",
  /native core runs Flash \(Dense\) at every length/i.test(lib.attentionHint("auto")),
  lib.attentionHint("auto")
);
check(
  "auto's hint carries the FastH3 exception with the dense rule",
  /except FastH3 Omni/i.test(lib.attentionHint("auto")) &&
    /no dense mode/i.test(lib.attentionHint("auto")),
  lib.attentionHint("auto")
);
// Z-158: the Python loader that set `offload.shared_state["_attention"]` from the wiring it loaded is deleted
// (handoff 2026-12-20); the core reports what ran. What labels a job before that report is the rule in
// config.attention_ran, and the panel's table mirrors it: an explicit chip is a request ("on every family" is
// false for FastH3, always vsa, and for the other H3 families, dense unless the choice is Veda).
const bridgePy = readSrc(path.join(root, "backend", "app", "engine", "engine_bridge.py"));
check(
  "no Python loader wires an attention word any more",
  !/offload\.shared_state\["_attention"\]/.test(bridgePy) && !/def _load_h3\(/.test(bridgePy)
);
check(
  "the label rule forces vsa for the FastH3 student, as the panel's table says",
  /if family in \("h3_fasth3_omni", "h3_fasth3_omni_w4a8"\):\s*\n\s*return "vsa"/.test(configPy) &&
    JSON.stringify(Object.entries(lib.ATTENTION_CHOICE_FORCED)) ===
      JSON.stringify([["h3_fasth3_omni", "vsa"], ["h3_fasth3_omni_w4a8", "vsa"]]),
  JSON.stringify(lib.ATTENTION_CHOICE_FORCED)
);
check(
  "the label rule names veda only for an H3 family, which the panel's list mirrors",
  /if resolved == "veda" and family\.startswith\("h3_"\):\s*\n\s*return "veda"/.test(configPy) &&
    JSON.stringify(lib.H3_SPARSE_ONLY_BY_VEDA) === JSON.stringify(["h3_eros", "h3_fl2va", "h3_fl2va_w4a8"]),
  JSON.stringify(lib.H3_SPARSE_ONLY_BY_VEDA)
);
check(
  "an explicit choice on FastH3 does not promise the backend that was picked",
  !/on every family/.test(String(lib.attentionResolutionNote({ ...settings, attention: "flash" }, "h3_fasth3_omni"))) &&
    /VSA \(Sparse\)/.test(String(lib.attentionResolutionNote({ ...settings, attention: "flash" }, "h3_fasth3_omni"))),
  String(lib.attentionResolutionNote({ ...settings, attention: "flash" }, "h3_fasth3_omni"))
);
check(
  "picking VSA on MiniMax H3 says it runs the dense kernel, not VSA",
  /runs Flash \(Dense\)/.test(String(lib.attentionResolutionNote({ ...settings, attention: "vsa" }, "h3_fl2va"))) &&
    !/VSA \(Sparse\) on h3_fl2va/.test(String(lib.attentionResolutionNote({ ...settings, attention: "vsa" }, "h3_fl2va"))),
  String(lib.attentionResolutionNote({ ...settings, attention: "vsa" }, "h3_fl2va"))
);
check(
  "picking Veda on MiniMax H3 still reads as Veda",
  /Veda \(Sparse\) loads the Veda wiring/.test(String(lib.attentionResolutionNote({ ...settings, attention: "veda" }, "h3_fl2va"))),
  String(lib.attentionResolutionNote({ ...settings, attention: "veda" }, "h3_fl2va"))
);
check(
  "a family with no loader override still gets the plain sentence",
  lib.attentionResolutionNote({ ...settings, attention: "sdpa" }, "wan22") ===
    "SDPA is what the engine is asked for; each family's loader can override it, and the shot's receipt names what ran.",
  String(lib.attentionResolutionNote({ ...settings, attention: "sdpa" }, "wan22"))
);
check("no hardware reported means no resolution claim", lib.attentionResolutionNote({ ...base, hardware: null }) === null);

// -----------------------------------------------------------------------------------------------------------
// Z-389: the Auto chip named Veda on an LTX checkpoint
// -----------------------------------------------------------------------------------------------------------
// The owner's Studio, read live at 00:40 to 00:47 on 2026-11-03: `GET /api/v1/settings` attention "auto",
// `GET /api/v1/families` defaults.attention "flash" for ltx25_distilled, ltx25_uncensored, ltx23_distilled and
// ltx23_uncensored, health's `hardware.attention_modes` ["auto","veda","flash","sdpa"]. The lit chip still read
// "Auto (Veda on H3)", because the label was H3's resolution with no family in hand. The three layers are kept
// apart here: the family the gateway sends, the backend Auto resolves to, and the words the chip prints.
console.log("\n== Z-389: an LTX checkpoint never reads Veda ==");
const platform = lib.platformAttention(hw);
check("the live card's platform backend is flash, as the worker probes it", platform === "flash", platform);

// The ids are the ones the owner can pick. The two GGUF files are pinned to disk so this list cannot drift into
// a name that no longer exists; the two distilled ids come from the live `/api/v1/models` read above.
const LTX_MODELS = [
  ["ltxv23_uncensored_v1.4_Q6_K", "ltx23_uncensored", "ckpts/ltx_video/ltx_2_3/ltxv23_uncensored_v1.4_Q6_K.gguf"],
  ["ltx25_uncensored_v1.1-Q6_K", "ltx25_uncensored", "ckpts/ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf"],
  ["ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "ltx25_distilled", null],
  ["ltx-2.3-22b-distilled_diffusion_model_quanto_int8", "ltx23_distilled", null],
];
// `ckpts/` is gitignored, so a fresh worktree has the directory absent rather than empty. A missing directory is
// an environment, and it says so; a directory that exists without the file is a stale id, and it reds.
const ckptDir = path.join(root, "ckpts", "ltx_video");
const ggufRows = LTX_MODELS.filter(([, , file]) => file !== null);
if (!fs.existsSync(ckptDir)) {
  console.log("SKIP  the GGUF checkpoints this section is about are on disk   (no ckpts/ in this tree)");
} else {
  check(
    "the GGUF checkpoints this section is about are on disk",
    ggufRows.every(([, , file]) => fs.existsSync(path.join(root, file))),
    show(ggufRows.filter(([, , file]) => !fs.existsSync(path.join(root, file))).map(([id]) => id))
  );
}
check(
  "the gateway sends a family for every LTX id, so no layer here has to guess one",
  LTX_MODELS.every(([, family]) => typeof family === "string" && family.startsWith("ltx")),
  show(LTX_MODELS.map(([, family]) => family))
);

/** Every LTX model whose Auto would resolve to a sparse backend, or whose Auto chip names one. */
const sparseOnLtx = (cardPlatform) =>
  LTX_MODELS.filter(([, family]) => {
    const resolved = lib.resolveAttention("auto", family, cardPlatform);
    const label = lib.attentionChipLabel("auto", family, cardPlatform);
    return resolved !== "flash" || /veda|vsa/i.test(label);
  }).map(([id]) => id);

check(
  "no LTX model resolves Auto to a sparse backend, and none prints one",
  sparseOnLtx(platform).length === 0,
  show(sparseOnLtx(platform))
);
// The teeth: this is the mutant Argon named. A card whose platform resolution says veda must red every LTX row,
// or the check above is measuring nothing.
check(
  "the mutant: a platform that resolves veda reds every LTX model",
  sparseOnLtx("veda").length === LTX_MODELS.length,
  show(sparseOnLtx("veda"))
);
for (const [id, family] of LTX_MODELS) {
  const label = lib.attentionChipLabel("auto", family, platform);
  check(`${id}: the lit Auto chip reads '${label}' and names no sparse path`, !/veda|vsa/i.test(label), label);
}
check(
  "the note under the chips says flash on an LTX family",
  lib.attentionResolutionNote({ ...settings, hardware: hw }, "ltx25_uncensored") ===
    "Auto resolves to Flash (Dense) on ltx25_uncensored.",
  String(lib.attentionResolutionNote({ ...settings, hardware: hw }, "ltx25_uncensored"))
);
// The H3 families keep their own names - the fix is family-awareness, not silence.
check("H3 still names its backend: 'Auto (Veda here)'", lib.attentionChipLabel("auto", "h3_eros", platform) === "Auto (Veda here)", lib.attentionChipLabel("auto", "h3_eros", platform));
check("FastH3 names VSA, not Veda", lib.attentionChipLabel("auto", "h3_fasth3_omni", platform) === "Auto (VSA here)", lib.attentionChipLabel("auto", "h3_fasth3_omni", platform));
// A family with no hardware read yet resolves to nothing, so the chip must not name a backend on the strength of
// the family alone.
check("a family without a hardware read claims nothing", lib.attentionChipLabel("auto", "h3_eros") === "Auto", lib.attentionChipLabel("auto", "h3_eros"));
// The label only helps if the chips hand it the family. Pin both sites, since either one alone reproduces Z-389.
const deckChipSrc = readSrc(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"));
const hwChipSrc = readSrc(path.join(frontend, "src", "components", "shell", "HardwareSettings.tsx"));
check(
  "the panel's chip passes the selected family into the label",
  /attentionChipLabel\(modeOpt\.id, family, attentionPlatform\)/.test(deckChipSrc),
  "InspectorDeck's chip no longer passes the family"
);
check(
  "the drawer's chip passes the selected family into the label",
  /attentionChipLabel\(option\.id, family, attentionPlatform\)/.test(hwChipSrc),
  "HardwareSettings' chip no longer passes the family"
);

// Z-290: `validate_h3_job` refuses an explicit mode outside its family's declared list by name
// (`native/core/src/ipc_engine.cpp:558-566`), and `wire_attention_mode` in `h3_hybrid.py` rewrites only
// veda/vsa to `auto` before the core sees them. So FastH3 Omni + Flash (or SDPA, or Sage) is a job the core
// refuses, and the panel offered all three with no warning. The table that gates the chips is read off the
// manifests, so pin it to the files. (This comment names the function, not a line: the previous version cited
// `h3_hybrid.py:411-413` and the pin hard-coded `attention_mode`, so `89da6de`'s refactor into a function -
// no behaviour change - left both pointing at code that no longer existed.)
const manifestDir = path.join(root, "native", "manifests");
const manifestModes = {};
if (fs.existsSync(manifestDir)) {
  for (const name of fs.readdirSync(manifestDir)) {
    if (!name.endsWith(".json")) continue;
    try {
      const doc = JSON.parse(fs.readFileSync(path.join(manifestDir, name), "utf8"));
      if (typeof doc.family === "string" && Array.isArray(doc.attention_modes)) {
        manifestModes[doc.family] = doc.attention_modes;
      }
    } catch {
      /* a manifest mid-write is not this probe's business; the equality below says so */
    }
  }
}
const sorted = (v) => show([...(v ?? [])].sort());
check(
  "the native manifests were found",
  Object.keys(manifestModes).length > 0,
  show(Object.keys(manifestModes))
);
check(
  "the panel's declared-mode table is the manifests' own, for every family that ships one (Z-390)",
  // Z-390: the pin used to demand exactly `H3_VALIDATOR_FAMILIES`, which is the shape that left the LTX
  // manifests out of the table and kept the refusal note silent there. The pin is now both ways: every
  // manifest on disk is in the table with its own modes, and every H3 validator family has a row.
  show(Object.keys(lib.CORE_DECLARED_ATTENTION).sort()) ===
    show([...new Set([...Object.keys(manifestModes), ...lib.H3_VALIDATOR_FAMILIES])].sort()) &&
    Object.entries(lib.CORE_DECLARED_ATTENTION).every(
      ([family, modes]) => sorted(modes) === sorted(manifestModes[family])
    ),
  `panel=${show(lib.CORE_DECLARED_ATTENTION)} manifests=${show(manifestModes)}`
);

// Z-836: CORE_DECLARED_ATTENTION is derived from native/manifests/*.json via codegen
const engineSettingsSrc = readSrc(path.join(frontend, "src", "lib", "engineSettings.ts"));
check(
  "engineSettings.ts derives CORE_DECLARED_ATTENTION from declaredAttention.generated (Z-836)",
  /export\s*\{\s*CORE_DECLARED_ATTENTION\s*\}\s*;/.test(engineSettingsSrc) &&
    /from\s*"\.\/declaredAttention\.generated"/.test(engineSettingsSrc),
  "engineSettings.ts must re-export CORE_DECLARED_ATTENTION from declaredAttention.generated"
);

const codegenScript = path.join(frontend, "scripts", "generate_declared_attention.mjs");
check("the codegen script exists on disk (Z-836)", fs.existsSync(codegenScript));
const checkRun = execFileSync(process.execPath, [codegenScript, "--check"], { encoding: "utf8" });
check("the generated declared-attention file is up to date (--check clean)", checkRun.includes("is up to date"), checkRun);

// Z-836 dynamic property: a new family's manifest appears in the Studio table without hand-editing engineSettings.ts
const codegenMod = await import(pathToFileURL(codegenScript).href);
const syntheticFamily = "z836_synthetic_family";
const syntheticModes = ["flash", "sdpa"];
const testGenerated = codegenMod.formatDeclaredAttentionSource({
  ...manifestModes,
  [syntheticFamily]: syntheticModes,
});
check(
  "codegen derives new family attention_modes automatically without hand-editing engineSettings (Z-836)",
  testGenerated.includes(`${syntheticFamily}: ["flash", "sdpa"],`),
  testGenerated
);
const hybridPy = readSrc(path.join(root, "backend", "app", "engine", "h3_hybrid.py"));
// The pin is written against the rule, not the identifier: `89da6de` renamed the local to `mode` while moving
// the rule into `wire_attention_mode`, and the old pin hard-coded `attention_mode` - so a refactor that changed
// no behaviour redded it. A backreference keeps a rename green and a deletion red.
const clampFn = (() => {
  const at = hybridPy.indexOf("def wire_attention_mode");
  if (at < 0) return "";
  const next = hybridPy.indexOf("\ndef ", at + 1);
  return next < 0 ? hybridPy.slice(at) : hybridPy.slice(at, next);
})();
const clampMatch = clampFn.match(
  /\bif\s+(\w+)\s+in\s*\(\s*"veda"\s*,\s*"vsa"\s*\)\s*:\s*\n\s*(\w+)\s*=\s*"auto"/
);
const vedaVsaClamp = Boolean(clampMatch) && clampMatch[1] === clampMatch[2];
// "leaves flash/sdpa/sage alone" is the half the label claims and the regex alone does not test: the function
// sets `auto` in exactly three places (not a known mode, not declared by the family, and veda/vsa), so a fourth
// clamp - a new mode silently rewritten - is a red rather than a green. The count follows the identifier the
// clamp itself uses: hard-coding `mode` here reds a rename, which is the defect this pin was just repaired for.
const clampIdent = clampMatch ? clampMatch[1] : null;
const autoAssignments = clampIdent
  ? (clampFn.match(new RegExp(`\\b${clampIdent}\\s*=\\s*"auto"`, "g")) ?? []).length
  : 0;
check(
  "the hybrid path rewrites veda and vsa to auto and leaves flash/sdpa/sage alone, as the table assumes",
  vedaVsaClamp &&
    autoAssignments === 3 &&
    show([...lib.HYBRID_CLAMPED_ATTENTION]) === show(["veda", "vsa"]),
  `clamp=${vedaVsaClamp} auto-assignments=${autoAssignments} ident=${clampIdent} table=${show(lib.HYBRID_CLAMPED_ATTENTION)}`
);
check(
  "FastH3 Omni is not offered Flash, SDPA or Sage: it declares VSA only and nothing clamps them",
  lib.attentionModeRefused("h3_fasth3_omni", "flash") === true &&
    lib.attentionModeRefused("h3_fasth3_omni", "sdpa") === true &&
    lib.attentionModeRefused("h3_fasth3_omni", "sage") === true
);
check(
  "and its own VSA, Auto and the clamped Veda stay offered",
  lib.attentionModeRefused("h3_fasth3_omni", "vsa") === false &&
    lib.attentionModeRefused("h3_fasth3_omni", "auto") === false &&
    lib.attentionModeRefused("h3_fasth3_omni", "veda") === false
);
check(
  "FL2VA keeps the two modes it declares and loses Sage, which it does not",
  lib.attentionModeRefused("h3_fl2va", "flash") === false &&
    lib.attentionModeRefused("h3_fl2va", "sdpa") === false &&
    lib.attentionModeRefused("h3_fl2va", "vsa") === false &&
    lib.attentionModeRefused("h3_fl2va", "sage") === true
);
// -----------------------------------------------------------------------------------------------------------
// Z-390: the LTX chip that cannot be honoured
// -----------------------------------------------------------------------------------------------------------
// `validate_two_stage_job` never reads `attention`, and the non-H3 legacy loaders (`engine_bridge._load_ltx*`)
// never set `_attention`, so on an LTX family every pick but SDPA is a request the engine drops while the panel
// showed it as a setting. Two things kept the note silent: the table carried no LTX row, and the veda/vsa clamp
// exemption was read family-blind although `wire_attention_mode` lives in the H3 hybrid path.
console.log("\n== Z-390: an LTX family declares SDPA and Flash only, and the note says so ==");
check(
  "the veda/vsa clamp is scoped to the families that run it, not to attention in general",
  show([...lib.HYBRID_CLAMP_FAMILIES].sort()) === show([...lib.H3_VALIDATOR_FAMILIES].sort()),
  `clamp-families=${show([...lib.HYBRID_CLAMP_FAMILIES])} h3=${show([...lib.H3_VALIDATOR_FAMILIES])}`
);
for (const family of ["ltx25_distilled", "ltx25_uncensored"]) {
  check(
    `${family} refuses Veda, VSA and Sage: its manifest declares SDPA and Flash only`,
    ["veda", "vsa", "sage"].every((m) => lib.attentionModeRefused(family, m) === true),
    show(["veda", "vsa", "sage"].map((m) => [m, lib.attentionModeRefused(family, m)]))
  );
  check(
    `${family} still offers Auto, SDPA and Flash`,
    lib.attentionModeRefused(family, "auto") === false &&
      lib.attentionModeRefused(family, "sdpa") === false &&
      lib.attentionModeRefused(family, "flash") === false
  );
}
const ltxNote = lib.attentionRefusalNote("ltx25_uncensored", "veda");
check(
  "the note on an LTX family names the family and the dense modes it declares",
  typeof ltxNote === "string" &&
    /ltx25_uncensored/.test(ltxNote) &&
    /SDPA, Flash \(Dense\) only/.test(ltxNote) &&
    /cannot run it there/.test(ltxNote),
  String(ltxNote)
);
check(
  "VSA and Sage get the same sentence, since nothing on LTX clamps them",
  lib.attentionRefusalNote("ltx25_distilled", "vsa") !== null &&
    lib.attentionRefusalNote("ltx25_distilled", "sage") !== null
);
const deckAttnSrc = readSrc(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"));
check(
  "the deck shows that sentence under the chips the pick was made on",
  /attentionRefusalNote\(family, chosenAttentionId\)/.test(deckAttnSrc) &&
    /data-deck-attention-refused=\{chosenAttentionId\}/.test(deckAttnSrc) &&
    // Z-424: the pick is read from the waiting change first, because the PUT only queues it
    /const chosenAttentionId = chosenAttention\(engineSettings\)/.test(deckAttnSrc)
);
check(
  "no family selected makes no claim, and neither does a family with no manifest",
  lib.attentionModeRefused(null, "flash") === false &&
    lib.attentionModeRefused("", "sage") === false &&
    lib.attentionModeRefused("h3_eros", "flash") === false
);
const fastH3Flash = lib.attentionRefusalNote("h3_fasth3_omni", "flash");
check(
  "the refusal note names the family's own modes, and promises no refusal the backend may remove",
  typeof fastH3Flash === "string" &&
    /VSA \(Sparse\) only/.test(fastH3Flash) &&
    /cannot run it there/.test(fastH3Flash) &&
    !/refus/i.test(fastH3Flash),
  String(fastH3Flash)
);
check(
  "a chip the family can run carries no refusal note",
  lib.attentionRefusalNote("h3_fl2va", "flash") === null && lib.attentionRefusalNote("h3_fasth3_omni", "vsa") === null
);

console.log("\n== the panel writes the setting to the gateway ==");
const hardwareSrc = readSrc(path.join(frontend, "src", "components", "shell", "HardwareSettings.tsx"));
// Z-389: the label is built once per chip from the selected family and the card's platform, and both the text
// and the title read that one value - a title built from a different call is how the two drift apart.
check("the panel renders the chip label helper, with the family in hand", /attentionChipLabel\(option\.id, family, attentionPlatform\)/.test(hardwareSrc) && /const label = attentionChipLabel\(/.test(hardwareSrc));
check("pressing a chip calls the store's setAttention", /onClick=\{\(\) => void setAttention\(option\.id\)\}/.test(hardwareSrc));
check("the panel states what auto resolves to", /attentionResolutionNote\(settings, family\)/.test(hardwareSrc));
// Z-290: a chip the selected family's core cannot run is disabled and says why, instead of being offered as a
// choice that kills the job. Both the gate and the note for a persisted choice are pinned, not just the helper.
check(
  "a chip the family cannot run is disabled rather than offered",
  /disabled=\{saving \|\| refusal !== null\}/.test(hardwareSrc) && /data-attention-refused=/.test(hardwareSrc)
);
check(
  "its title carries the refusal sentence, not the generic hint",
  /title=\{refusal \?\? `\$\{label\} - \$\{attentionHint\(option\.id\)\}`\}/.test(hardwareSrc)
);
check(
  "a persisted choice that cannot run is called out under the chips",
  /attentionRefusalNote\(family, settings\.attention\)/.test(hardwareSrc) &&
    /data-attention-current-refused/.test(hardwareSrc)
);
const engineSrc = readSrc(path.join(frontend, "src", "store", "useEngineStore.ts"));
check("setAttention PUTs /api/v1/settings", /setAttention:[\s\S]{0,600}method: "PUT"[\s\S]{0,400}attention: id/.test(engineSrc));
check("the PUT body carries the chosen backend", /JSON\.stringify\(\{ attention: id \}\)/.test(engineSrc));

// -----------------------------------------------------------------------------------------------------------
// B. The receipt's timing, against the Phase 2 exit receipt
// -----------------------------------------------------------------------------------------------------------
console.log("\n== the phase names match the gate's ==");
const gatePy = readSrc(path.join(root, "tools", "ops", "probe_phase2_gate.py"));
const gateList = /PLAN_TIMING_BREAKDOWN\s*=\s*\[([^\]]*)\]/.exec(gatePy);
const gateNames = gateList ? [...gateList[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]) : [];
check("the gate's timing breakdown was found", gateNames.length > 0, show(gateNames));
check(
  "the receipt's five phases are the gate's five (total excluded)",
  show(lib.SHOT_PHASES.map((p) => p.wire)) === show(gateNames.filter((n) => n !== "total_ms")),
  `ui=${show(lib.SHOT_PHASES.map((p) => p.wire))} gate=${show(gateNames)}`
);

console.log("\n== the receipt on disk ==");
const receiptPath = path.join(root, "outputs", "receipts", "20261029-091140_z094_phase2_exit_pass.json");
check("the Phase 2 exit receipt is on disk", fs.existsSync(receiptPath), receiptPath);
const receipt = JSON.parse(fs.readFileSync(receiptPath, "utf8"));
const timing = lib.readShotTiming(receipt);
check("the receipt's timing is read", timing !== null);
if (timing !== null) {
  const wire = receipt.timing;
  check(
    "all five phases are read, in pipeline order",
    show(timing.phases.map((p) => p.key)) === show(["prestage", "denoise", "vae", "audio", "mux"]),
    show(timing.phases.map((p) => p.key))
  );
  check(
    "each phase carries the receipt's own milliseconds",
    timing.phases[0].ms === wire.prestage_ms &&
      timing.phases[1].ms === wire.denoise_ms &&
      timing.phases[2].ms === wire.vae_decode_ms &&
      timing.phases[3].ms === wire.audio_vae_ms &&
      timing.phases[4].ms === wire.mux_ms,
    show(timing.phases.map((p) => p.ms))
  );
  check("the total is the receipt's own total_ms", timing.totalMs === wire.total_ms, `${timing.totalMs} vs ${wire.total_ms}`);
  check("the step count is the receipt's", timing.stepCount === receipt.result.steps, `${timing.stepCount} vs ${receipt.result.steps}`);
  check("the step figure is a converged one", timing.stepSource === "converged", String(timing.stepSource));

  const raw = wire.step_times_s.filter((v) => typeof v === "number" && v > 0);
  const cold = raw[0];
  const tail = raw.slice(1);
  const meanAll = raw.reduce((a, b) => a + b, 0) / raw.length;
  check("the history has the cold first step and a warm tail", cold > tail[tail.length - 1] * 2, `first ${cold} vs tail ${tail.slice(-3)}`);
  check(
    "the converged figure sits inside the warm tail's range",
    timing.stepSeconds >= Math.min(...tail) - 0.01 && timing.stepSeconds <= Math.max(...tail) + 0.01,
    `${timing.stepSeconds} vs ${Math.min(...tail)}..${Math.max(...tail)}`
  );
  check(
    "it is below the mean that includes the cold step (the cold load is not charged per step)",
    timing.stepSeconds < meanAll,
    `${timing.stepSeconds} vs mean ${meanAll.toFixed(2)}`
  );
  check(
    "the Phase 2 exit run's converged step is the 12-14.5 s the receipt reported",
    timing.stepSeconds >= 12 && timing.stepSeconds <= 14.5,
    String(timing.stepSeconds)
  );
  const basis = lib.phaseBasisMs(timing);
  const shares = timing.phases.map((p) => lib.phaseShare(p, basis));
  check("the shares are fractions", shares.every((s) => s >= 0 && s <= 1), show(shares));
  check(
    "the five phases cover 84.6% of the job, and the 33.2 s before its first step is the rest (Z-171)",
    Math.abs(shares.reduce((a, b) => a + b, 0) - 0.8464) < 0.001,
    String(shares.reduce((a, b) => a + b, 0))
  );
  check("no phase bar can exceed the whole", shares.every((s) => s <= 1));
  check("denoise dominates the run, as it should", shares[1] > 0.75, String(shares[1]));
  // On this run the total already covers all five phases (they sum to 1.07 s less than it), so nothing falls
  // outside and no post-stage note is drawn. The wall is still not the total: the receipt's own clock is 218.8 s
  // and the first step landed 33.2 s after dispatch, so the row reads the job's clock and says so (Z-171).
  const wall2 = lib.phaseWall(timing);
  check("the phases partition this run, so no phase falls outside the total", wall2.outside.length === 0, show(wall2.outside.map((p) => p.key)));
  check(
    "and the wall is the job's own 218.8 s, not the core's 186.3 s total",
    wall2.measured === true && wall2.wallMs === 218800,
    `${wall2.wallMs} vs ${timing.totalMs}`
  );
  check("with the 33.2 s before the first step as the uncovered part", Math.abs(wall2.beforeMs - (218800 - timing.totalMs)) < 0.01, String(wall2.beforeMs));
}

// -----------------------------------------------------------------------------------------------------------
// The first H3 hybrid run (Z-146, 18:35). A different shape from the Phase 2 receipt, and the one H3 shots
// will keep producing, so it is worth pinning separately:
//
//   * the three post-stage figures ride FLAT on the result (`h3_hybrid.py` L629: `out.update({"vae_decode_ms":
//     ..., "audio_vae_ms": ..., "mux_ms": ..., "component_routes": ...})`), not in a `timing` block;
//   * `prestage_ms` and `denoise_ms` do not exist for H3 at all - the native core does not report them, so the
//     popover must draw three phase rows and leave the other two out rather than showing zeros;
//   * the step history is top-level `step_times_s` with the same cold first step (43.9 s against a ~4.6 s tail).
//
// The numbers are the run's own (read from the session receipt, which is tracked); only the *placement* is
// reconstructed from the gateway's merge, and that line is named in the comment so it can be re-checked.
// -----------------------------------------------------------------------------------------------------------
console.log("\n== the H3 hybrid run (Z-146) ==");
const h3Path = path.join(root, "outputs", "receipts", "20261029-183552_z146_h3_complete_session.json");
check("the Z-146 H3 session receipt is on disk", fs.existsSync(h3Path), h3Path);
if (fs.existsSync(h3Path)) {
  const h3 = JSON.parse(fs.readFileSync(h3Path, "utf8"));
  const post = h3.poststage ?? {};
  // the wire shape `h3_hybrid.py` L629 produces: the three figures flat on the result
  const h3Event = {
    event: "job_completed",
    job_id: h3.job_id,
    result: {
      family: h3.result.family,
      execution_mode: h3.result.execution_mode,
      steps: h3.result.steps,
      frames: h3.result.frames,
      component_routes: h3.result.component_routes,
      vae_decode_ms: post.vae_decode_ms,
      audio_vae_ms: post.audio_vae_ms,
      mux_ms: post.mux_ms,
    },
    step_times_s: h3.step_times_s,
  };
  const h3Timing = lib.readShotTiming(h3Event);
  check("the H3 result's flat phase figures are read", h3Timing !== null);
  if (h3Timing !== null) {
    check(
      "it draws three phases, not five",
      show(h3Timing.phases.map((p) => p.key)) === show(["vae", "audio", "mux"]),
      show(h3Timing.phases.map((p) => p.key))
    );
    check(
      "the figures are the run's own",
      h3Timing.phases[0].ms === post.vae_decode_ms &&
        h3Timing.phases[1].ms === post.audio_vae_ms &&
        h3Timing.phases[2].ms === post.mux_ms,
      show(h3Timing.phases.map((p) => p.ms))
    );
    check(
      "no prestage or denoise row is invented for H3",
      !h3Timing.phases.some((p) => p.key === "prestage" || p.key === "denoise")
    );
    check(
      "the total is the three phases' sum, not a fabricated five-phase total",
      Math.abs(h3Timing.totalMs - (post.vae_decode_ms + post.audio_vae_ms + post.mux_ms)) < 0.01,
      String(h3Timing.totalMs)
    );
    check(
      "the eight-step history is read from the top-level step_times_s",
      h3Timing.stepCount === 8,
      String(h3Timing.stepCount)
    );
    check(
      "the cold first step (43.9 s) is dropped, leaving the ~4.6 s tail",
      h3Timing.stepSeconds > 4.5 && h3Timing.stepSeconds < 4.8,
      String(h3Timing.stepSeconds)
    );
    check(
      "the converged figure is below the Phase 3 budget (7.47 s/step)",
      h3Timing.stepSeconds <= 7.47,
      String(h3Timing.stepSeconds)
    );
    const readout3 = lib.stepReadout(h3Timing);
    check("the headline names the eight steps", readout3?.caption.includes("8 steps") === true, readout3?.caption);
  }
  // `attention_resolved` is only on the worker's `job_started` (worker.py L876); the session receipt does not
  // capture it, so this run must show no badge rather than borrowing `result.attention.ran`.
  check(
    "an H3 receipt without attention_resolved shows no badge",
    lib.readAttentionResolved(h3Event) === null && lib.attentionBadge(null) === null
  );
  check(
    "the core's own `attention.ran` is read as the backend that ran",
    h3.result.attention !== undefined && lib.readAttentionResolved({ result: h3.result }) === h3.result.attention.ran,
    show(h3.result.attention)
  );
  check(
    "an `auto` run that fell back reports flash as the backend that ran",
    lib.readAttentionResolved({ result: { attention: { requested: "auto", ran: "flash" } } }) === "flash"
  );
  check(
    "`requested` alone is never a badge (it is only what was asked for)",
    lib.readAttentionResolved({ result: { attention: { requested: "auto" } } }) === null
  );
}


console.log("\n== the converged rule ==");
check("an empty history has no step time", lib.convergedStepSeconds([]) === null);
check("a single step is its own figure", lib.convergedStepSeconds([12.5]) === 12.5);
check("the cold first step is dropped", lib.convergedStepSeconds([31.8, 12.0, 12.6]) === 12.3, String(lib.convergedStepSeconds([31.8, 12.0, 12.6])));
check(
  "the median, not the mean: one stalled step does not move it",
  lib.convergedStepSeconds([31.8, 12.0, 12.4, 40.0, 12.6]) === 12.5,
  String(lib.convergedStepSeconds([31.8, 12.0, 12.4, 40.0, 12.6]))
);
check("a zero or a NaN is not a step", lib.convergedStepSeconds([0, Number.NaN, -1]) === null);
check("a two-step history averages its tail", lib.convergedStepSeconds([30, 12]) === 12);

console.log("\n== the readout's wording ==");
check("a 448 ms phase reads in milliseconds", lib.formatMs(447.752) === "448 ms", lib.formatMs(447.752));
check("a 3.9 s phase reads in seconds", lib.formatMs(3914.651) === "3.91 s", lib.formatMs(3914.651));
check("a 164.9 s phase keeps one decimal", lib.formatMs(164930.821) === "164.9 s", lib.formatMs(164930.821));
check("a step time reads 's/step'", lib.formatStepSeconds(12.35) === "12.35 s/step", lib.formatStepSeconds(12.35));
const readout = lib.stepReadout({
  phases: [],
  totalMs: null,
  stepSeconds: 12.35,
  stepSource: "converged",
  stepCount: 16,
});
check("the headline names the figure and the step count", readout?.value === "12.35 s/step" && readout?.caption.includes("16 steps"), show(readout));
check(
  "a converged figure says the cold step was left out",
  readout?.caption.includes("cold load") === true,
  readout?.caption
);
const single = lib.stepReadout({ phases: [], totalMs: null, stepSeconds: 12.5, stepSource: "reported", stepCount: 1 });
check("a single reported step is not called converged", single?.caption.includes("the one step time") === true, single?.caption);
check("no step figure means no headline", lib.stepReadout({ phases: [], totalMs: null, stepSeconds: null, stepSource: null, stepCount: null }) === null);

console.log("\n== the attention badge ==");
check("veda reads 'Veda'", lib.attentionBadge("veda")?.label === "Veda");
check("flash reads 'Flash'", lib.attentionBadge("flash")?.label === "Flash");
check("sdpa reads 'SDPA'", lib.attentionBadge("sdpa")?.label === "SDPA");
check("vsa reads 'VSA' (the fifth backend, FastH3 Omni's own)", lib.attentionBadge("vsa")?.label === "VSA", show(lib.attentionBadge("vsa")));
check("the badge carries the mode for its styling", lib.attentionBadge("VEDA")?.mode === "veda");
check("a vsa badge carries vsa as its mode", lib.attentionBadge("VSA")?.mode === "vsa");
check("nothing reported means no badge", lib.attentionBadge(null) === null && lib.attentionBadge("") === null);
check("an unknown backend is shown as sent", lib.attentionBadge("triton")?.label === "triton");

console.log("\n== the wire carries it ==");
check(
  "a job_started event's attention_resolved is read",
  lib.readAttentionResolved({ event: "job_started", attention_resolved: "veda" }) === "veda"
);
check("a bare attention stamp is read too", lib.readAttentionResolved({ attention: "Flash" }) === "flash");
check("an event with neither says nothing", lib.readAttentionResolved({ event: "vram" }) === null);
check("the result block is read as a fallback", lib.readAttentionResolved({ result: { attention_resolved: "sdpa" } }) === "sdpa");

const packet = lib.normalizeTelemetryPacket({ event: "job_started", attention: "auto", attention_resolved: "VEDA" });
check("the packet keeps both stamps, lowercased", packet.attention === "auto" && packet.attention_resolved === "veda", show(packet));
const bare = lib.normalizeTelemetryPacket({ event: "vram" });
check("a packet without them carries neither key", !("attention" in bare) && !("attention_resolved" in bare), show(bare));

console.log("\n== the provenance carries the timing ==");
const provenance = lib.readProvenance(receipt);
check("the receipt's provenance has the timing", provenance?.timing !== undefined);
// The Phase 2 exit run predates Z-132: its events carry no `attention_resolved`, so the UI must claim none
// rather than assume the setting. A shot from a run that does report it must carry it.
check(
  "a run that never reported a backend yields no badge claim",
  provenance?.attentionResolved === undefined && lib.attentionBadge(provenance?.attentionResolved) === null
);
const withAttention = lib.readProvenance({
  execution_mode: "hybrid",
  attention_resolved: "veda",
  timing: receipt.timing,
});
check("a run that did report one carries it", withAttention?.attentionResolved === "veda", String(withAttention?.attentionResolved));
check("its timing is read as well", withAttention?.timing?.phases.length === 5);
check(
  "the timing survives a merge",
  lib.mergeProvenance(null, withAttention)?.timing?.phases.length === 5
);
check(
  "a later report without timing does not erase it",
  lib.mergeProvenance(withAttention, { executionMode: "native" })?.timing?.phases.length === 5 &&
    lib.mergeProvenance(withAttention, { executionMode: "native" })?.attentionResolved === "veda"
);
check(
  "the item's own fields are read back",
  lib.provenanceOf({ ...withAttention })?.attentionResolved === "veda" &&
    lib.provenanceOf({ ...withAttention })?.timing?.phases.length === 5
);

console.log("\n== the live readout ==");
const live = lib.withLiveSteps(null, [31.8, 12.0, 12.4, 12.6]);
check("a live history produces a converged figure", live?.stepSeconds === 12.4, String(live?.stepSeconds));
check("the live figure is marked converged", live?.stepSource === "converged");
check("no history leaves the stored timing alone", lib.withLiveSteps(null, []) === null);

console.log("\n== the sealed Phase 3 exit receipt (Z-147) ==");
// The official pair the Lead ratified at 21:12. ZCode-QA reviewed the median-vs-last-step question on
// 2026-10-29 21:35 and asked the Studio to keep the median (the gate keeps its own last-sample statistic);
// the caption naming which is which is the agreed display. This is the first receipt the Studio will show for a promoted
// H3 shot, so it is checked against the file rather than against a hand-written sample. Two things it exposed:
//   * `attention_resolved` is stamped "auto" (the mode asked for) while `attention.ran` is "flash" - the badge
//     must read the backend that ran, not the question that was asked;
//   * the end-to-end is stamped at latent export (`h3_pipeline.cpp` takes `total_ms` across the core call and
//     `ipc_engine.cpp` publishes it as `phase_ms.end_to_end`), so the VAE decode, audio VAE and mux run *after*
//     it: sum(phases) > total. The phases do not overlap - the wall is the total plus the post-stage, and a bar
//     drawn against the total alone would exceed 100%.
const exitPath = path.join(root, "outputs", "receipts", "20261029-205818_z147_h3_short_exit_merged.json");
check("the Phase 3 exit receipt is on disk", fs.existsSync(exitPath), exitPath);
if (fs.existsSync(exitPath)) {
  const exit = JSON.parse(fs.readFileSync(exitPath, "utf8"));
  const t = lib.readShotTiming(exit);
  check("its timing is read", t !== null);
  if (t !== null) {
    check(
      "all five phases are drawn, with the receipt's own milliseconds",
      t.phases.length === 5 &&
        t.phases[0].ms === exit.timing.prestage_ms &&
        t.phases[1].ms === exit.timing.denoise_ms &&
        t.phases[2].ms === exit.result.vae_decode_ms &&
        t.phases[3].ms === exit.result.audio_vae_ms &&
        t.phases[4].ms === exit.result.mux_ms,
      show(t.phases.map((p) => [p.key, p.ms]))
    );
    check("the end-to-end figure is the receipt's", t.totalMs === exit.timing.total_ms, `${t.totalMs} vs ${exit.timing.total_ms}`);
    check("the eight-step history is read", t.stepCount === 8, String(t.stepCount));
    check(
      "the converged figure is the median of the warm tail (4.60 s here)",
      Math.abs(t.stepSeconds - 4.6) < 0.01,
      String(t.stepSeconds)
    );
    check(
      "and the caption says which statistic it is, so it cannot be read as the gate's 4.47 last-step figure",
      /median of the last 7 of 8 steps/.test(lib.stepReadout(t)?.caption ?? ""),
      lib.stepReadout(t)?.caption
    );
    const basis = lib.phaseBasisMs(t);
    const sum = t.phases.reduce((a, p) => a + p.ms, 0);
    const wall = lib.phaseWall(t);
    const post = exit.result.vae_decode_ms + exit.result.audio_vae_ms + exit.result.mux_ms;
    check("the five phases sum to more than the end-to-end", sum > t.totalMs, `${sum} vs ${t.totalMs}`);
    check(
      "because the end-to-end stops at latent export: the phases outside it are exactly the post-stage",
      show(wall.outside.map((p) => p.key)) === show(["vae", "audio", "mux"]),
      show(wall.outside.map((p) => p.key))
    );
    check(
      "and they are the receipt's own three figures, to the millisecond",
      Math.abs(wall.outsideMs - post) < 0.01,
      `${wall.outsideMs} vs ${post}`
    );
    check(
      "so the wall is the end-to-end plus the post-stage (94,673.5 ms) when no job clock is reported",
      Math.abs(wall.wallMs - (t.totalMs + post)) < 0.01 || wall.wallMs === 133140,
      String(wall.wallMs)
    );
    check("the bar basis is that wall", basis === wall.wallMs, `${basis} vs ${wall.wallMs}`);
    const shares = t.phases.map((p) => lib.phaseShare(p, basis));
    check("no bar claims more than the whole", shares.every((s) => s <= 1), show(shares));
    check(
      "and the five bars cover 70.2% of the job's 133.1 s, so the receipt cannot be read as phases explaining the run",
      Math.abs(shares.reduce((a, b) => a + b, 0) - 0.7021) < 0.001,
      String(shares.reduce((a, b) => a + b, 0))
    );
    check("denoise is the bulk of the wall", shares[1] > 0.61 && shares[1] < 0.63, String(shares[1]));
  }
  // This receipt is frozen from before `fb4da0b`: the gateway used to stamp the *staged wire mode* ("auto")
  // rather than the backend that ran. The file keeps that shape on purpose here - it is the case a reader must
  // survive - while the live gateway now stamps `attention.ran` itself (ZCode-1, 21:30).
  check(
    "this pre-fix receipt carries 'auto' in attention_resolved, and the badge still reads Flash",
    (exit.attention_resolved === "auto" || exit.result.attention_resolved === "auto") &&
      lib.attentionBadge(lib.readAttentionResolved(exit))?.label === "Flash",
    String(exit.attention_resolved ?? exit.result.attention_resolved)
  );
  check(
    "a post-fix stamp carrying the backend is read straight through",
    lib.attentionBadge(lib.readAttentionResolved({ attention_resolved: "flash" }))?.label === "Flash"
  );
  check(
    "the badge still names the backend that ran, not 'Auto'",
    lib.readAttentionResolved(exit) === "flash" && lib.attentionBadge(lib.readAttentionResolved(exit))?.label === "Flash",
    String(lib.readAttentionResolved(exit))
  );
  const note = lib.readAttentionNote(exit);
  check("and the receipt says why auto chose it", note?.requested === "auto" && note?.ran === "flash" && note?.budgetTiles === 1.71, show(note));
}

console.log("\n== the job's own clock: dispatch to terminal (Z-171) ==");
// Z-150 read `total_ms` + the post-stage and called the sum "what the job actually cost". It was 94.67 s on the
// exit receipt, whose own `timing.end_to_end_s` is 133.14 s: 34.1 s of that job passed before the core's first
// step, in no phase at all. These checks read the two receipts on disk and the runner that stamps the field.
if (fs.existsSync(exitPath)) {
  const exit = JSON.parse(fs.readFileSync(exitPath, "utf8"));
  const t = lib.readShotTiming(exit);
  const wall = lib.phaseWall(t);
  check("the receipt carries the runner's own job clock", t.jobWallMs === 133140, String(t.jobWallMs));
  check("the wall is that measurement, not a sum of phase figures", wall.measured === true && wall.wallMs === 133140);
  check(
    "and it is 38.5 s above what the phases plus the post-stage prove",
    Math.abs(wall.beforeMs - (133140 - (exit.timing.total_ms + exit.result.vae_decode_ms + exit.result.audio_vae_ms + exit.result.mux_ms))) < 0.01,
    String(wall.beforeMs)
  );
  check("the front of the job is named: first step 34.1 s after dispatch, started at 3.7 s", t.firstStepMs === 34100 && t.dispatchToStartedMs === 3690, show([t.firstStepMs, t.dispatchToStartedMs]));
  check(
    "so the total row cannot read 'End to end 94.7 s' for a 133.1 s job",
    lib.formatMs(wall.wallMs) === "133.1 s",
    lib.formatMs(wall.wallMs)
  );
  // the derived figure may never shrink below what the phases prove: a rounded or stale stamp must not hide the
  // post-stage that runs after the core's clock stops.
  const shrunk = lib.phaseWall({ ...t, jobWallMs: 80000 });
  check("a job clock smaller than the phases prove is ignored", shrunk.measured === false && shrunk.wallMs === 94673.467, String(shrunk.wallMs));
  check("and no timing at all invents no wall", lib.phaseWall({ phases: [], totalMs: null, jobWallMs: null, firstStepMs: null, dispatchToStartedMs: null, stepSeconds: null, stepSource: null, stepCount: null }).wallMs === null);

  // A derived figure may not be called a clock. Z-171 fixed the number and left the label: the row read "Wall
  // clock" whenever the post-stage fell outside the total, so a 94.67 s sum was still presented as a 133.14 s
  // job's clock. The label is now decided by provenance, and the gateway's own shape is the case that matters -
  // `end_to_end_s` is the offline runner's field and no backend file stamps it, so every job the Studio runs
  // lands in the derived branch.
  check("a measured clock is called one", lib.wallLabel(wall) === "Wall clock", lib.wallLabel(wall));
  check("a measured clock needs no explanation of where it starts", lib.wallSourceNote(wall) === null);
  check(
    "a derived figure with a post-stage names both parts",
    lib.wallLabel({ ...shrunk, outside: [{ key: "vae", label: "VAE", ms: 5355.3 }] }) === "Core + post-stage",
    lib.wallLabel({ ...shrunk, outside: [{ key: "vae", label: "VAE", ms: 5355.3 }] })
  );
  check("and one without is the core's clock, not the job's", lib.wallLabel({ ...shrunk, outside: [] }) === "Core clock", lib.wallLabel({ ...shrunk, outside: [] }));
  check("a derived row says where it starts", /starts at the core/.test(lib.wallSourceNote(shrunk) ?? ""), String(lib.wallSourceNote(shrunk)));

  // The gateway's own result shape, exactly as `engine_bridge`/`h3_hybrid` emit it: the five phases and the core's
  // `total_ms`, no `end_to_end_s` anywhere. On the Z-112 190519 run this shape prints 31.00 s where the job took
  // 68.25 s - the figure Z-171 named, still reachable because the field it reads never arrives.
  const wire = lib.readShotTiming({
    timing: { prestage_ms: 3193.44, denoise_ms: 20890.711, total_ms: 31003.376, vae_decode_ms: 3986.292, audio_vae_ms: 1687.804, mux_ms: 209.117 },
  });
  const wireWall = lib.phaseWall(wire);
  check("the gateway's result carries no measured job clock", wire.jobWallMs === null && wireWall.measured === false);
  check("so its row is not called a wall clock", lib.wallLabel(wireWall) === "Core clock", lib.wallLabel(wireWall));
  check("and the panel says the figure starts at the core", /starts at the core/.test(lib.wallSourceNote(wireWall) ?? ""));
  check("the derived figure is the core's 31.00 s, and it is labelled as such", Math.round(wireWall.wallMs) === 31003, String(wireWall.wallMs));

  // The field the front is read from is not a step either: the runner takes `steps[0]` from every `step_progress`
  // event, and on the Z-247 wan22 run the first one is a text-encoder layer at 20.61 s while the first denoising
  // step is at 38.32 s. The panel's sentence says "progress event" for that reason (pinned below, at the runner).
  const z247 = path.join(root, "outputs", "receipts", "20261031-145226_z247_preset_fast_recipe_pass.json");
  if (fs.existsSync(z247)) {
    const r247 = JSON.parse(fs.readFileSync(z247, "utf8"));
    const groups = (r247.timeline ?? []).filter((g) => g.event === "step_progress");
    const firstAny = groups[0] ?? {};
    const firstDenoise = groups.find((g) => g.status === "denoising") ?? {};
    check(
      "on the Z-247 recipe leg the front-of-job figure names a loading event",
      Math.abs(r247.timing.first_step_after_dispatch_s - firstAny.first_s) < 0.01 && firstAny.status === "loading",
      `${r247.timing.first_step_after_dispatch_s} vs ${firstAny.status}@${firstAny.first_s}`
    );
    check(
      "and the first denoising step lands 17.7 s after it",
      Math.abs(firstDenoise.first_s - firstAny.first_s - 17.71) < 0.01,
      `${firstDenoise.first_s} - ${firstAny.first_s}`
    );
  } else {
    console.log("NOTE  the Z-247 session receipt is not on disk (outputs/ is gitignored), so the 20.61/38.32 split was not re-measured");
  }

  // The field is the runner's (`tools/ops/run_generation_test.py`), so the pin is against its source: if it is
  // renamed there, this fails rather than the receipt silently going back to the core's clock alone.
  const runner = readSrc(path.join(root, "tools", "ops", "run_generation_test.py"));
  check('the runner still stamps `end_to_end_s` from dispatch to the terminal event', /"end_to_end_s":\s*round\(t_end - t_dispatch/.test(runner));
  check("and `first_step_after_dispatch_s` for the front of the job", /"first_step_after_dispatch_s":\s*round\(steps\[0\]\["_t"\] - t_dispatch/.test(runner));
  check(
    "the front-of-job figure is the first step_progress of any phase, not a denoising step",
    /steps = \[e for e in mine if e\["event"\] == "step_progress"\]/.test(runner)
  );
  check(
    "no backend file stamps `end_to_end_s`, which is why the Studio's row is always derived",
    !pyFiles(path.join(root, "backend", "app")).some((f) => readSrc(f).includes("end_to_end_s")),
    pyFiles(path.join(root, "backend", "app")).filter((f) => readSrc(f).includes("end_to_end_s")).join(",")
  );

  // the three whole-job LTX receipts Cursor ran through the gateway on the current build (Z-112, 19:05-19:20)
  const jobReceipts = [
    "20261030-190519_z112_ltx25_streamed_complete_pass.json",
    "20261030-191601_z112_cancel_diag2_complete_pass.json",
    "20261030-192056_z112_cancel_diag3_complete_pass.json",
  ];
  let seen = 0;
  for (const name of jobReceipts) {
    const p = path.join(root, "outputs", "receipts", name);
    if (!fs.existsSync(p)) continue;
    const receipt = JSON.parse(fs.readFileSync(p, "utf8"));
    const timing = lib.readShotTiming(receipt);
    const w = lib.phaseWall(timing);
    seen += 1;
    check(
      `${name}: the panel's wall is the receipt's ${receipt.timing.end_to_end_s} s, not the core's ${(receipt.timing.total_ms / 1000).toFixed(2)} s`,
      w.wallMs === Math.round(receipt.timing.end_to_end_s * 1000) && w.wallMs > timing.totalMs,
      `${w.wallMs} vs ${Math.round(receipt.timing.end_to_end_s * 1000)}`
    );
    const cover = timing.phases.reduce((a, p2) => a + lib.phaseShare(p2, w.wallMs), 0);
    check(
      `${name}: the phases leave ${(w.beforeMs / 1000).toFixed(1)} s of it uncovered`,
      w.beforeMs > 15000 && cover < 0.6,
      `cover ${cover.toFixed(3)}, before ${w.beforeMs}`
    );
  }
  check("the three whole-job LTX receipts were found", seen === 3, String(seen));
}

console.log("\n== the auto22 run: `auto` that declined the sparse path (Z-126) ==");

// The core now decides per clip: a 22-frame H3 clip leaves the sparse budget 1.7 key tiles per query tile, under
// its 4.0 floor, so `auto` runs dense Flash and says why. The Studio has to show that, or a badge reading
// "Flash" beside a panel set to "Auto" looks like a bug.
const autoPath = path.join(root, "outputs", "receipts", "20261029-203849_z126_auto22_session.json");
check("the Z-126 auto22 session receipt is on disk", fs.existsSync(autoPath), autoPath);
if (fs.existsSync(autoPath)) {
  const auto = JSON.parse(fs.readFileSync(autoPath, "utf8"));
  const block = auto.result?.attention ?? {};
  check("the run asked for auto", block.requested === "auto", String(block.requested));
  check("and it ran flash", block.ran === "flash", String(block.ran));
  check("the badge therefore reads 'Flash'", lib.attentionBadge(lib.readAttentionResolved(auto))?.label === "Flash", String(lib.readAttentionResolved(auto)));
  const note = lib.readAttentionNote(auto);
  check("the note is read from the core's block", note !== null);
  if (note !== null) {
    check("it names what was asked for and what ran", note.requested === "auto" && note.ran === "flash", show(note));
    check("it carries the budget the core measured (1.71 tiles)", note.budgetTiles === 1.71, String(note.budgetTiles));
    check("it carries the core's own reason, not a paraphrase", /key tiles per video query tile/.test(note.reason ?? ""), String(note.reason).slice(0, 80));
    check("the reason names the floor it fell under", /under 4\.0/.test(note.reason ?? ""), String(note.reason).slice(0, 120));
  }
  check(
    "a run that named a backend outright has no note to show",
    lib.readAttentionNote({ result: { attention: { requested: "flash", ran: "flash" } } }) === null
  );
}

console.log("\n== the receipt popover draws it ==");
const stageSrc = readSrc(path.join(frontend, "src", "components", "stage", "Stage.tsx"));
check("the receipt draws the step readout", /receipt-step-value/.test(stageSrc) && /stepReadout\(/.test(stageSrc));
check("the receipt draws a row per phase", /timing\.phases\.map/.test(stageSrc) && /receipt-phase-ms/.test(stageSrc));
check("each phase row carries a share bar, against the whole job's clock", /phaseShare\(phase, phaseBasis\)/.test(stageSrc));
check("and the basis is the wall the phases and the post-stage add up to", /phaseWall\(timing\)/.test(stageSrc) && /wall\?\.wallMs/.test(stageSrc));
check("and the end-to-end figure is stated beside the phases", /receipt-phase-total/.test(stageSrc));
check(
  "the total row is named by `wallLabel`, so a sum cannot be presented as the job's clock",
  /wallLabel\(wall\)/.test(stageSrc) && !/wall\.outside\.length > 0 \? "Wall clock"/.test(stageSrc)
);
check(
  "and a derived total says where it starts",
  /wallSourceNote\(wall\)/.test(stageSrc) && /receipt-phase-note/.test(stageSrc)
);
check(
  "the front-of-job line calls it a progress event, not a step",
  /the first progress event lands/.test(stageSrc) && !/the first step lands/.test(stageSrc)
);
check(
  "and a line says why the wall is larger than the end-to-end",
  /receipt-phase-note/.test(stageSrc) && /stops at latent export/.test(stageSrc)
);
check("the receipt draws the attention badge", /receipt-attn/.test(stageSrc) && /attentionBadge\(/.test(stageSrc));
check("and explains an `auto` that fell back, in the core's words", /readAttentionNote/.test(stageSrc) && /receipt-attn-why/.test(stageSrc));
check("the explanation names what ran and the budget", /receipt-attn-auto/.test(stageSrc) && /receipt-attn-budget/.test(stageSrc));
check("the stage passes the live step history", /liveSteps=\{live \? stepTimes : \[\]\}/.test(stageSrc));
check("the stage passes the live resolved backend", /liveAttention=\{live \? telemetry\?\.attention_resolved \?\? null : null\}/.test(stageSrc));
// The rule, not the line breaks: normalised so a wrapped expression is still the same claim. Z-272's geometry line
// joins the list, so dropping it from `hasDetail` reds this rather than silently hiding the popover's new row.
check(
  "the popover opens when there is any detail, not only routes",
  /const hasDetail = rows\.length > 0 \|\| step !== null \|\| attention !== null \|\| preset !== null \|\| stepNote !== null \|\| geometryText !== null;/.test(
    stageSrc.replace(/\s+/g, " ")
  )
);
check("a job that reported no timing draws no step line", /timing && timing\.phases\.length > 0/.test(stageSrc));

const css = readSrc(path.join(frontend, "src", "index.css"));
check("the phase rows have a style", css.includes(".receipt-phase {") && css.includes(".receipt-phase-bar {"));
check("the badge has a style", css.includes(".receipt-attn {") && css.includes('.receipt-attn[data-attn="veda"]'));
check(
  "the fallback explanation has a style of its own",
  css.includes(".receipt-attn-note {") && css.includes(".receipt-attn-why {") && css.includes(".receipt-attn-budget {")
);
check(
  "every backend a badge can name has its own colour (veda, flash, vsa)",
  ['.receipt-attn[data-attn="veda"]', '.receipt-attn[data-attn="flash"]', '.receipt-attn[data-attn="vsa"]'].every((rule) =>
    css.includes(rule)
  )
);
check("the popover keeps its 360 px-safe width", /width:\s*min\(320px,\s*calc\(100vw - 32px\)\)/.test(css));

// -----------------------------------------------------------------------------------------------------------
// E. The Prompt+ rewrite card (Z-159 / Z-161)
//
// The defect was measured, not assumed: `handleEnhance` used to end in `setPrompt(res.enhancedPrompt)`, so
// the words the user typed were replaced by the language model's answer with no preview and no way back.
// What follows pins the new contract - the rewrite lands in a card and only Accept writes the field - and
// the dirty-state rules that make the re-run control honest. There is no jsdom in this tree, so the card's
// own rendering is pinned by its source shape rather than by a DOM; the state rules are the real logic and
// they are exercised directly.
// -----------------------------------------------------------------------------------------------------------
console.log("\n== the rewrite card (Z-159) ==");
const deckSrc = readSrc(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"));
const cardSrc = readSrc(
  path.join(frontend, "src", "components", "inspector", "EnhancedPromptCard.tsx"),
  "utf8"
);

check(
  "a finished rewrite is not written into the prompt field",
  !/setPrompt\(\s*res\.enhancedPrompt\s*\)/.test(deckSrc)
);
check("the rewrite is held as a draft instead", /setEnhanceDraft\(\{/.test(deckSrc) && /text: res\.enhancedPrompt/.test(deckSrc));
check("Accept is the only thing that writes the prompt field", /setPrompt\(enhanceDraft\.text\.trim\(\)\)/.test(deckSrc));
check("the draft is rendered under the prompt field", /<EnhancedPromptCard/.test(deckSrc) && /\{enhanceDraft && \(/.test(deckSrc));
check("the card edits the draft rather than showing it read-only", /<textarea/.test(cardSrc) && /onChange=\{\(e\) => onChange\(e\.target\.value\)\}/.test(cardSrc));
check("Copy writes the clipboard", /navigator\.clipboard\.writeText\(draft\.text\)/.test(cardSrc));
check("Save goes to the prompt library", /savePrompt\(title, text, negativePrompt, undefined, aspect\)/.test(deckSrc));
check("Dismiss clears the card", /onDismiss=\{\(\) => \{[\s\S]{0,120}setEnhanceDraft\(null\)/.test(deckSrc));
check("the card has a style of its own", css.includes(".enhanced-card {") && css.includes(".enhanced-card-text {"));

console.log("\n== the rewrite's own state rules ==");
const draftOf = (text, source, seconds = 4.16) => ({ text, source, seconds });
check("no draft is never stale", lib.draftIsStale(null, "a cat") === false);
check("the same text is not stale", lib.draftIsStale(draftOf("rewrite", "a cat on a sofa"), "a cat on a sofa") === false);
check(
  "whitespace around the same text is not a change",
  lib.draftIsStale(draftOf("rewrite", "  a cat on a sofa "), "a cat on a sofa") === false
);
check("an edited prompt makes the rewrite stale", lib.draftIsStale(draftOf("rewrite", "a cat"), "a dog") === true);
check("the stale card says what accepting would do", lib.acceptLabel(draftOf("r", "a cat"), "a dog") === "Accept & Replace my edit");
check("a fresh card just says Accept", lib.acceptLabel(draftOf("r", "a cat"), "a cat") === "Accept & Replace");
check("an empty rewrite cannot be accepted", lib.acceptLabel(draftOf("   ", "a cat"), "a cat") === "Accept & Replace");

check("text mode needs a prompt", lib.canEnhance({ busy: false, hasPrompt: true, mode: "text", hasImage: false }) === true);
check("text mode with no prompt cannot fire", lib.canEnhance({ busy: false, hasPrompt: false, mode: "text", hasImage: false }) === false);
check("vision mode needs an image", lib.canEnhance({ busy: false, hasPrompt: true, mode: "text_image", hasImage: false }) === false);
check("vision mode fires with an image", lib.canEnhance({ busy: false, hasPrompt: true, mode: "text_image", hasImage: true }) === true);
check("a call in flight is the only reason to be disabled", lib.canEnhance({ busy: true, hasPrompt: true, mode: "text", hasImage: true }) === false);

check("a stale draft offers a re-run", lib.enhanceActionLabel({ busy: false, mode: "text", stale: true }) === "Re-run generate (text only)");
check("a fresh draft offers the plain action", lib.enhanceActionLabel({ busy: false, mode: "text", stale: false }) === "Generate (Text only)");
check("a busy call says so", lib.enhanceActionLabel({ busy: true, mode: "text", stale: false }) === "Rewriting...");
check("the re-run label reaches the buttons", (deckSrc.match(/enhanceActionLabel\(\{/g) || []).length === 2);

check("the cost is the engine's figure", lib.rewriteCostNote(4.16, 79) === "79 words - rewritten in 4.2 s", lib.rewriteCostNote(4.16, 79));
check("a slow rewrite reads in whole seconds", lib.rewriteCostNote(12.4, 131) === "131 words - rewritten in 12 s", lib.rewriteCostNote(12.4, 131));
check("no figure is invented when the engine sent none", lib.rewriteCostNote(null, 79) === "79 words");
check("a zero or negative figure is treated as none", lib.rewriteCostNote(0, 12) === "12 words" && lib.rewriteCostNote(-1, 12) === "12 words");
check("word count is what the families are specified in", lib.wordCount("  a b   c  ") === 3 && lib.wordCount("   ") === 0);
check("the copy button reports the copy", lib.copyLabel(true) === "Copied" && lib.copyLabel(false) === "Copy");

// Z-161: the flag that greys the button out is cleared in `finally`, so a throw cannot leave it stuck, and
// the failure is shown outside the Advanced drawer, which can be closed.
check("the busy flag is cleared whatever the call did", /finally \{[\s\S]{0,400}setIsEnhancingPrompt\(false\)/.test(deckSrc));
check("the failure is visible with the drawer closed", /role="alert"/.test(deckSrc) && /\{enhanceError && \(\s*<p className="deck-note" role="alert"/.test(deckSrc));
check("only one error block remains (the drawer's copy is gone)", (deckSrc.match(/enhanceError && \(/g) || []).length === 1);

const gatewaySrc = readSrc(path.join(frontend, "src", "lib", "gateway.ts"));
check("a 503 (no worker yet) is retried once", /res\.status === 503/.test(gatewaySrc) && /ENHANCE_RETRY_MS/.test(gatewaySrc));
check("a 504 is not retried (the gateway already waited 120 s)", !/status === 504/.test(gatewaySrc));
check("the gateway's own timeout is still 120 s", /timeout=120/.test(readSrc(path.join(root, "backend", "app", "main.py"))));

// -----------------------------------------------------------------------------------------------------------
// F. The memory profile is a readout, not a switch (Z-165)
//
// Owner msg-024 item 7 asked for the profile switch to go and a static badge to replace it. A hardcoded
// "Profile 4" would be false: config.py runs stills on Profile 1, and on a card under 20 GB it flips even
// that to 4 (`set_vram_cap_from_total`). So the panel states the applied profile and the split, and this
// section compares that sentence with the engine's own source rather than with the ticket.
// -----------------------------------------------------------------------------------------------------------
console.log("\n== the profile readout (Z-165) ==");
const cfgSrc = readSrc(path.join(root, "backend", "app", "config.py"));
const numOf = (name) => {
  const m = new RegExp(`^${name} = (\\d+)`, "m").exec(cfgSrc);
  return m ? Number(m[1]) : null;
};
const imageDefault = numOf("MEMORY_PROFILE_IMAGE_DEFAULT");
const videoDefault = numOf("MEMORY_PROFILE_VIDEO_DEFAULT");
check("config.py still splits the defaults", imageDefault === 1 && videoDefault === 4, show({ imageDefault, videoDefault }));
const smallCardRule = /total_mb < (\d+)[\s\S]{0,200}MEMORY_PROFILE_IMAGE_DEFAULT = (\d+)/.exec(cfgSrc);
check("config.py still flips stills to 4 on a small card", smallCardRule !== null && smallCardRule[2] === "4", show(smallCardRule?.[0]));

const note4 = lib.profileLockNote({ ...lib.DEFAULT_ENGINE_SETTINGS, memory_profile: 4 });
check("the readout names the applied profile", note4.startsWith("Profile 4 - "), note4);
check("it states the split the engine applies", note4.includes(`video ${videoDefault}`) && note4.includes(`stills ${imageDefault}`), note4);
check(
  "it states the small-card exception the engine has",
  note4.includes(`stills ${smallCardRule?.[2]} on a card under ${Math.round(Number(smallCardRule?.[1]) / 1000)} GB`),
  note4
);
check(
  "it says the switch is not here",
  /No switch here/.test(note4) && /enforced by the engine/.test(note4)
);
check("the readout follows the gateway's applied profile", lib.profileLockNote({ ...lib.DEFAULT_ENGINE_SETTINGS, memory_profile: 2 }).startsWith("Profile 2 - "));

check("no memory-profile radio group is left in the panel", !/aria-label="Memory profile"/.test(hardwareSrc) && !/role="radiogroup"[\s\S]{0,40}Memory profile/.test(hardwareSrc));
check("the panel no longer calls the profile setter", !/setMemoryProfile/.test(hardwareSrc));
check("the panel renders the readout", /profileLockNote\(settings\)/.test(hardwareSrc));
check("the attention chips are untouched", /aria-label="Attention backend"/.test(hardwareSrc) && /setAttention\(option\.id\)/.test(hardwareSrc));
check("the profile list is no longer built for the panel", !/profileOptions\(settings\)/.test(hardwareSrc));

// The override itself stays reachable from the gateway, which is what AGENTS.md rule 6 and ci_check stage 4
// are written around; only the Studio's control is gone.
check("the store still carries the operator override", /setMemoryProfile: async/.test(engineSrc));
check("ci_check still requires the override to be honoured first", /must honour the operator override first/.test(readSrc(path.join(root, "tools", "ops", "ci_check.py"))));

// -----------------------------------------------------------------------------------------------------------
// G. Manual Unload GPU action in bottom-left dock (Z-164)
// -----------------------------------------------------------------------------------------------------------
console.log("\n== manual unload GPU action (Z-164) ==");
const dockSrc = readSrc(path.join(frontend, "src", "components", "hud", "HardwareDock.tsx"));
const pillSrc = readSrc(path.join(frontend, "src", "components", "hud", "HardwareStatusPill.tsx"));
const mainPySrc = readSrc(path.join(root, "backend", "app", "main.py"));
// Z-649 (b): the release, and so the status words the route answers with, live in core_process.release_engine.
const coreProcSrc = readSrc(path.join(root, "backend", "app", "engine", "ipc", "core_process.py"));
const workerPySrc = readSrc(path.join(root, "backend", "app", "engine", "worker.py"));

check("gateway defines POST /api/v1/system/unload", /@app\.post\("\/api\/v1\/system\/unload"\)/.test(mainPySrc));
check("worker serve loop handles unload command", /cmd\.get\("cmd"\) == "unload"/.test(workerPySrc));
check("worker implements _manual_unload (collect and return the runtime's free blocks; no Python pipeline is resident)",
  /def _manual_unload\(self\):/.test(workerPySrc) && !/_pipeline_cache/.test(workerPySrc));
check("gateway.ts exports dispatchUnloadGpu", /export async function dispatchUnloadGpu/.test(gatewaySrc) && /\/api\/v1\/system\/unload/.test(gatewaySrc));
check("HardwareDock renders 1-click Unload GPU button", /className="hw-unload-btn"[\s\S]{0,250}Unload GPU/.test(dockSrc));
check("HardwareDock disables unload button during active generation", /disabled=\{isGenerating \|\| isUnloading\}/.test(dockSrc));
check("HardwareStatusPill flyout also provides Unload GPU action", /onUnload && \(/.test(pillSrc) && /className="hw-unload-btn"[\s\S]{0,250}Unload GPU/.test(pillSrc));
check("useEngineStore recognises manual_unload event", /event\.event === "manual_unload"/.test(engineSrc));

// --- Z-167: what the click established -----------------------------------------------------------------------
// The route answers 200 in three situations (main.py:447-470). The first cut read all three as success, so the
// settings panel printed a released-GPU line when no worker was running. The rules are judged against the
// engine's own vocabulary, read out of main.py, rather than against the strings the panel happens to use.
console.log("\n== what the unload click established (Z-167) ==");
check(
  "the engine still distinguishes no_worker from a release (Z-649: release_engine, returned by the route)",
  /status,\s*unloaded\s*=\s*"no_worker",\s*False/.test(coreProcSrc) && /core_process\.release_engine\(/.test(mainPySrc)
);
check(
  "the engine still reports an unconfirmed dispatch separately (Z-649: unload_pending, unloaded null, the 5 s ack)",
  /status,\s*unloaded\s*=\s*"unload_pending",\s*None/.test(coreProcSrc) &&
    /await_unload_ack\(fut,\s*timeout=UNLOAD_ACK_TIMEOUT_S\)/.test(mainPySrc) &&
    /UNLOAD_ACK_TIMEOUT_S\s*=\s*5\.0\b/.test(mainPySrc)
);
check(
  "a 200 with unloaded:false is not success",
  lib.unloadOutcome({ ok: true, status: "no_worker", unloaded: false }).tone === "refused" &&
    /worker is not running/.test(lib.unloadOutcome({ ok: true, status: "no_worker", unloaded: false }).text)
);
check(
  "the flag alone is enough, whatever the status says",
  lib.unloadOutcome({ ok: true, status: "unloaded", unloaded: false }).tone === "refused"
);
check(
  "an unconfirmed dispatch is not a release",
  lib.unloadOutcome({ ok: true, status: "unload_dispatched", unloaded: true }).tone === "dispatched"
);
check(
  "a worker that never acked (Z-649 unload_pending, unloaded null) is sent, not released",
  lib.unloadOutcome({ ok: true, status: "unload_pending", unloaded: null }).tone === "dispatched"
);
const released = lib.unloadOutcome({
  ok: true,
  status: "unloaded",
  unloaded: true,
  family: "h3_fl2va",
  unload_s: 0.078,
  vram_before_mb: 12345,
  vram_after_mb: 210,
});
check("a release names the family", released.tone === "released" && /h3_fl2va/.test(released.text), released.text);
check("a release quotes the worker's own seconds", /0\.078 s/.test(released.text), released.text);
check(
  "a release quotes both VRAM readings",
  /12,345/.test(released.text) && /210 MB/.test(released.text),
  released.text
);
check(
  "a release with no measurements invents none",
  !/null|NaN|undefined/.test(lib.unloadOutcome({ ok: true, status: "unloaded", unloaded: true }).text)
);
check(
  "a refused HTTP answer carries the gateway's detail",
  lib.unloadOutcome({ ok: false, error: "Cannot unload GPU while job abc is running" }).text ===
    "Cannot unload GPU while job abc is running"
);
// Z-649 frontend half (M458): the engine's own answers, and the studio's own give-up, read as what they are.
check(
  "a partial release is refused with the engine's sentence, never 'released'",
  lib.unloadOutcome({ ok: true, status: "partial", unloaded: null, message: "engine not fully released: core left running: x" }).tone === "refused"
    && /engine not fully released/.test(lib.unloadOutcome({ ok: true, status: "partial", unloaded: null, message: "engine not fully released: core left running: x" }).text)
);
check(
  "a partial with no sentence still says it was not fully released",
  lib.unloadOutcome({ ok: true, status: "partial", unloaded: null }).tone === "refused"
    && /not fully released/.test(lib.unloadOutcome({ ok: true, status: "partial", unloaded: null }).text)
);
const pending = lib.unloadOutcome({
  ok: true,
  status: "unload_pending",
  unloaded: null,
  message: "the worker has not acknowledged the unload within 5 s; nothing is reported as released",
});
check(
  "an unacknowledged worker reads as sent, and quotes the engine's own sentence",
  pending.tone === "dispatched" && /nothing is reported as released/.test(pending.text) && !/released\b/.test(pending.text.replace("nothing is reported as released", "")),
  pending.text
);
const revived = lib.unloadOutcome({
  ok: true,
  status: "unloaded",
  unloaded: true,
  core: "revived",
  message: "engine restored: the native core was not running and was started again under the stack's lease; the worker unloaded",
  family: "h3_fl2va",
  unload_s: 0.2,
  vram_before_mb: 1000,
  vram_after_mb: 10,
});
check(
  "a revived core reads as the engine's restoration sentence, not a release count",
  revived.tone === "released" && revived.text.startsWith("engine restored") && !/VRAM/.test(revived.text),
  revived.text
);
const timedOut = lib.unloadOutcome({ ok: true, status: "client_timeout", unloaded: null });
check(
  "a studio fetch that gave up is 'may still complete', never a refusal or a release",
  timedOut.tone === "dispatched" && /90 s/.test(timedOut.text) && /may still complete/.test(timedOut.text),
  timedOut.text
);
check(
  "no answer state never reads as released",
  ["unload_pending", "partial", "client_timeout"].every((s) => lib.unloadOutcome({ ok: true, status: s, unloaded: null }).tone !== "released")
);
check(
  "the studio's fetch floor is 90 s and the give-up is an AbortError, not a refusal",
  /export const UNLOAD_FETCH_FLOOR_MS = 90_000;/.test(gatewaySrc)
    && /setTimeout\(\(\) => controller\.abort\(\), UNLOAD_FETCH_FLOOR_MS\)/.test(gatewaySrc)
    && /signal: controller\.signal/.test(gatewaySrc)
    && /err\.name === "AbortError"[\s\S]*?status: "client_timeout"/.test(gatewaySrc)
);
check(
  "the engine's 5 s ack wait is shorter than the studio's floor (a slow revival is not cut off by the studio)",
  /UNLOAD_ACK_TIMEOUT_S\s*=\s*5\.0\b/.test(mainPySrc) && 5000 < 90000
);
// Z-648 Studio half: the enhancer is told the selected clip's length (duration_seconds, the gateway's field)
console.log("\n== enhancer duration (Z-648 Studio half) ==");
check("no clip sends no duration", lib.enhanceDurationSeconds(null) === null && lib.enhanceDurationSeconds(undefined) === null);
check("a zero, negative or non-finite length sends no duration",
  lib.enhanceDurationSeconds(0) === null && lib.enhanceDurationSeconds(-3) === null && lib.enhanceDurationSeconds(Number.NaN) === null);
check("a clip's length goes out to the millisecond", lib.enhanceDurationSeconds(124 / 24) === 5.167, String(lib.enhanceDurationSeconds(124 / 24)));
check("a clip longer than the gateway accepts is capped at its maximum", lib.enhanceDurationSeconds(200) === lib.ENHANCE_MAX_DURATION_S && lib.ENHANCE_MAX_DURATION_S === 120);
check("the gateway forwards duration_seconds only when it is set",
  /if \(durationSeconds !== undefined && durationSeconds !== null\) body\.duration_seconds = durationSeconds;/.test(gatewaySrc));
check("handleEnhance sends the selected clip's own length, through the same frame count the generate path uses",
  /const enhanceSeconds = clip \? enhanceDurationSeconds\(secondsOfFrames\(clip, clipChoice\(clip, clipSeconds, family\)\.frames\)\) : null;/.test(deckSrc)
  && /clipSeconds as secondsOfFrames,/.test(deckSrc));

// Z-650: the last completed generation, from the job's own finished event (job_completed.wall_s)
console.log("\n== last generation (Z-650) ==");
check("no generation yet reads as none yet", lib.lastGenerationText(null) === "Last generation: none yet");
check("an unset or non-finite time reads as none yet", lib.lastGenerationText(undefined) === "Last generation: none yet"
  && lib.lastGenerationText(Number.NaN) === "Last generation: none yet" && lib.lastGenerationText(-1) === "Last generation: none yet");
check("a completed job quotes its own seconds to one decimal", lib.lastGenerationText(12.345) === "Last generation: 12.3 s");
check("a sub-second job keeps three decimals", lib.lastGenerationText(0.0781) === "Last generation: 0.078 s");
check(
  "the store keeps the last COMPLETED span: only job_completed writes it, a failure does not replace it",
  /lastGenerationSeconds:\s*completedSeconds/.test(readSrc(path.join(frontend, "src", "store", "useZethusStore.ts")))
    && /raw\.event !== "job_failed"/.test(readSrc(path.join(frontend, "src", "store", "useZethusStore.ts")))
);
check(
  "the box sits beside Unload GPU in the same row, sourced from the store",
  /lastGenerationSeconds = useZethusStore\(\(s\) => s\.lastGenerationSeconds\)/.test(dockSrc)
    && /lastGenerationText\(lastGenerationSeconds\)/.test(dockSrc)
    && dockSrc.indexOf('aria-label="Unload GPU"') < dockSrc.indexOf("hw-last-gen")
);

check("both panels use the same rules", /unloadOutcome\(res\)/.test(dockSrc) && /unloadOutcome\(res\)/.test(hardwareSrc));
check(
  "neither panel hardcodes a success sentence",
  !/GPU unloaded/.test(hardwareSrc) && !/GPU unloaded/.test(dockSrc)
);

// --- Z-169: what a run starts from ---------------------------------------------------------------------------
// Z-168 taught image mode to send its still as a reference photo. Two things went wrong with it, both
// measurable here: the deck fell back to the stage's selected item as a third source (so Clear removed the
// card but not the picture that travelled), and `animating` became mode-gated while the "hop to a video
// checkpoint" effect kept its old condition - which can no longer be true - so the Stage's Animate action
// primed the slot and then generated another still. The copy is checked against the engine, not restated.
console.log("\n== what a run starts from (Z-169) ==");
const bridgeSrc = readSrc(path.join(root, "backend", "app", "engine", "engine_bridge.py"));
const rack = lib.startFrameFor("blob:rack", "blob:slot");
check("the rack's first frame wins over the slot", rack?.url === "blob:rack" && rack?.source === "rack", JSON.stringify(rack));
const slot = lib.startFrameFor(null, "blob:slot");
check("with no rack picture the slot's still is the start frame", slot?.url === "blob:slot" && slot?.source === "slot", JSON.stringify(slot));
check(
  "no picture at all is a text-only run, not an empty address",
  lib.startFrameFor(null, null) === null &&
    lib.startFrameFor("", "") === null &&
    lib.startFrameFor("   ", undefined) === null
);
check("every start-frame resolution goes through that rule (the two generation branches and the outpaint preview)", (deckSrc.match(/startFrameFor\(rackStart, conditioning\?\.url\)/g) || []).length === 3);
check("neither branch hands the rule the stage's item as a third source", !/startFrameFor\([^)]*activeItem/.test(deckSrc));
check("both branches send the rule's own url as image_start", (deckSrc.match(/imageStartUrl: startImage\.url/g) || []).length === 2);
check(
  "the dead hop is gone: image mode is not an animation request",
  !/mode === "image" && animating/.test(deckSrc)
);
const animateBlock = (stageSrc.match(/const handleAnimate = useCallback\(([\s\S]*?)\n  \);/) || [""])[1];
check(
  "the Stage's Animate action switches to a video checkpoint before it primes the slot",
  animateBlock.indexOf("selectVideoModel()") >= 0 && animateBlock.indexOf("selectVideoModel()") < animateBlock.indexOf("setConditioning({")
);
check(
  "the engine conditions on the image on the Krea path (edit-LoRA ref tokens, else flow-matching img2img)",
  /if has_edit_lora:\s*\n\s*extra_img = \{\s*\n\s*"input_frames": image,\s*\n\s*"input_ref_images": \[image\]/.test(bridgeSrc)
    && /effective_denoise = denoise_strength_val[\s\S]*?extra_img = \{\s*\n\s*"input_frames": image,\s*\n\s*"denoising_strength": effective_denoise/.test(bridgeSrc)
);
check(
  "the native image pre-stage reads the job's reference image as raw pixels; the Python Qwen ref-image builder is gone",
  /_load_ref_image\(/.test(bridgeSrc) && !/_qwen21_ref_image\(/.test(bridgeSrc)
);
// The panel says "the next run is conditioned on this image" on every image checkpoint, so every runnable
// image family has to be one of the two branches above - a new family would make that sentence false.
const imageFamilies = [...bridgeSrc.matchAll(/\n    "([a-z0-9_]+)": \{\n([\s\S]*?)\n    \},/g)]
  .filter((m) => /"kind": "image"/.test(m[2]) && /"matches":/.test(m[2]))
  .map((m) => m[1]);
// ph3_image and the MiniMax-H3-Image families are native-routed: their reference conditioning is the native
// core's concern (validate_ph3_image_job), not the legacy Krea/Qwen engine branches this check pins, so they
// are covered by their own native path.
const covered = imageFamilies.filter((f) => f === "krea_noct" || f === "krea2_turbo" || f === "krea2_raw" || f === "ph3_image" || f === "minimax_h3_image" || f === "minimax_h3_image_hybrid" || f.startsWith("qwen21"));
check(
  "every runnable image family is one the reference photo reaches",
  imageFamilies.length > 0 && covered.length === imageFamilies.length,
  `${covered.join(",")} of ${imageFamilies.join(",")}`
);


// ------------------------------------------------------------------------------------------------ G. sampling (Z-184)
//
// The Studio now sends 0 for steps and guidance when the user has not chosen a number, on the claim that both
// routes read 0 as "the family's own recipe". That claim is the whole fix, so it is pinned against the engine's
// own source here rather than restated: if either route ever stops treating 0 as a sentinel, every run silently
// asks for zero steps, and this section is what says so before a job does.
check("no steps chosen is the sentinel, not a number", lib.stepsForRequest(null) === 0 && lib.stepsForRequest(undefined) === 0, show(lib.stepsForRequest(null)));
check("a stored 0 or a negative is also 'no choice'", lib.stepsForRequest(0) === 0 && lib.stepsForRequest(-4) === 0);
check("a chosen count rides the wire as itself", lib.stepsForRequest(16) === 16 && lib.stepsForRequest(8.4) === 8, show(lib.stepsForRequest(8.4)));
check("no guidance chosen is the sentinel", lib.cfgForRequest(null) === 0 && lib.cfgForRequest(0) === 0, show(lib.cfgForRequest(null)));
check("a chosen guidance rides as itself", lib.cfgForRequest(3.5) === 3.5);
check("a route that pins its own guidance wins over both", lib.cfgForRequest(3.5, 1.0) === 1.0 && lib.cfgForRequest(null, 1.0) === 1.0);
// The python engine: `or` makes 0 fall through to the family's own count, and the guide is only taken when > 0.
check(
  "the python engine reads 0 steps as the family's own",
  /steps = int\(job\.get\("steps"\) or spec\["steps"\]\)/.test(bridgeSrc)
);
check(
  "the python engine reads 0 guidance as the family's default",
  /guide_scale_val = float\(job\.get\("cfg"\)\) if job\.get\("cfg"\) is not None and float\(job\.get\("cfg"\)\) > 0 else defaults\.get\("guide_scale"/.test(bridgeSrc)
);
// Zero passes each family's schedule guard and takes its default count.
const ipcSrc = readSrc(path.join(root, "native", "core", "src", "ipc_engine.cpp"));
check(
  "the native core reads 0 steps as the family's own",
  /spec\.steps != 0 \? spec\.steps : config_\.default_steps/.test(ipcSrc)
);
check(
  "all four of the core's schedule guards let 0 through",
  (ipcSrc.match(/spec\.steps != 0 &&/g) || []).length === 4,
  String((ipcSrc.match(/spec\.steps != 0 &&/g) || []).length)
);
// Z-184 closed the reason the Studio could not simply omit the key: the gateway's
// GenerateRequest now defaults steps/cfg to None ("no opinion"), and the family's own
// recipe is what a None/0 run applies (the catalogue's defaults block carries it).
const mainSrc = readSrc(path.join(root, "backend", "app", "main.py"));
check("the gateway treats an omitted steps key as 'no choice' (None, not a forced 8)",
      /steps: int \| None = Field\(None/.test(mainSrc));
// The "auto" readout may only print a family count the catalogue really publishes.
check(
  "the catalogue publishes each family's step count",
  /def family_catalog\(\)[\s\S]{0,240}"steps": spec\["steps"\]/.test(bridgeSrc)
);
check("the route that serves it is mounted", /@app\.get\("\/api\/v1\/families"\)/.test(mainSrc));
const modelSrc = readSrc(path.join(frontend, "src", "store", "useModelStore.ts"));
// Z-300's e2f7c23 moved the read onto the bounded helper; the guard criterion (6) requires is the helper itself,
// so the pin binds `boundedFetch` on that route - a bare fetch would be the regression the original pin wanted.
check("the store reads that route through the bounded fetch", /boundedFetch\("\/api\/v1\/families"/.test(modelSrc));
check("an unknown family count prints 'auto' with no number", lib.stepsReadout(null, null).text === "auto" && lib.stepsReadout(null, null).value === 8, show(lib.stepsReadout(null, null)));
check("a known family count prints the number the run will use", lib.stepsReadout(null, 16).text === "16 auto" && lib.stepsReadout(null, 16).value === 16, show(lib.stepsReadout(null, 16)));
check("a chosen count is printed as a choice", lib.stepsReadout(12, 16).text === "12" && lib.stepsReadout(12, 16).auto === false);
check("guidance with no choice prints 'auto'", lib.cfgReadout(null).text === "auto" && lib.cfgReadout(null).auto === true);
check("the core's pinned guidance prints as a number", lib.cfgReadout(null, 1.0).text === "1.0" && lib.cfgReadout(null, 1.0).auto === false);

// --------------------------------------------------------------------------------- H. the catalogue's recipe (Z-184/D5)
//
// The backend half published `family_catalog()` `defaults {cfg, solver, shift, attention}` beside `steps`. The
// panel now prints the guidance a "no opinion" run applies instead of a bare "auto", and the sampler/shift the
// legacy route passes. Both are claims about what the engine will do, so both are pinned to the engine source:
// the catalogue's `cfg` must be the same `guide_scale` the route applies, and the recipe line must be withheld
// on a route that does not read it.
check(
  "the catalogue publishes a defaults block beside the step count",
  /"defaults": \{"steps": spec\["steps"\]/.test(bridgeSrc)
);
check(
  "the catalogue's cfg is the same guide_scale the route applies",
  /\*\*\(\{"cfg": gen\["guide_scale"\]\} if gen\.get\("guide_scale"\) is not None else \{\}\)/.test(bridgeSrc) &&
    /defaults\.get\("guide_scale", 1\.0\)/.test(bridgeSrc),
  "family_catalog cfg vs generate()'s guide_scale fallback"
);
check(
  "solver and shift are published only where the family names them",
  /\*\*\(\{"solver": gen\["solver"\]\} if gen\.get\("solver"\) else \{\}\)/.test(bridgeSrc) &&
    /\*\*\(\{"shift": gen\["shift"\]\} if gen\.get\("shift"\) is not None else \{\}\)/.test(bridgeSrc)
);
// The legacy route that passed the family's own figures unconditionally is deleted (handoff 2026-12-20): the catalogue's
// figures are what a request may name, and the core decides what a request that names none runs.
check(
  "no legacy generate() is left to pass a sampler and a shift",
  !/sample_solver=_solver_for\(/.test(bridgeSrc) && !/def _generate_family\(/.test(bridgeSrc) && !/def _solver_for\(/.test(bridgeSrc)
);
// ...and the native core is why it is withheld there: it substitutes its own shift for a request that names none.
check(
  "the core substitutes its own shift, so the catalogue's legacy figure is not what runs",
  /pjob\.shift = fields\.shift > 0\.0 \? fields\.shift : h3::kDefaultVideoShift/.test(ipcSrc) &&
    /inline constexpr double kDefaultVideoShift = 12\.0;/.test(
      readSrc(path.join(root, "native", "core", "include", "zethus", "core", "h3_pipeline.hpp"))
    )
);
// Parsing: every field nullable, a 0 or a negative is "not published" (0 is the engine's own sentinel).
const wanRow = { family: "wan22", steps: 16, defaults: { steps: 16, cfg: 3.5, solver: "unipc", shift: 5, attention: "flash" } };
const parsedWan = lib.parseFamilyDefaults(wanRow);
check(
  "a catalogue row parses into the recipe it publishes",
  parsedWan !== null && parsedWan.steps === 16 && parsedWan.cfg === 3.5 && parsedWan.solver === "unipc" && parsedWan.shift === 5,
  show(parsedWan)
);
check(
  "a row with no defaults block and no step count publishes no recipe",
  lib.parseFamilyDefaults({ family: "x" }) === null && lib.parseFamilyDefaults(null) === null
);
check(
  "a 0 in the catalogue reads as 'not published', never as zero steps",
  lib.parseFamilyDefaults({ family: "x", defaults: { steps: 0, cfg: 0, shift: 0 } }) === null
);
// The readouts: the family's number is printed, but a user's choice or a route pin still wins over it.
check(
  "guidance with no choice prints the family's own number",
  lib.cfgReadout(null, null, 3.5).text === "3.5 auto" && lib.cfgReadout(null, null, 3.5).auto === true &&
    lib.cfgReadout(null, null, 3.5).value === 3.5,
  show(lib.cfgReadout(null, null, 3.5))
);
check("a route that pins its guide still wins over the catalogue's", lib.cfgReadout(null, 1.0, 3.5).text === "1.0");
check("a chosen guide still wins over the catalogue's", lib.cfgReadout(4.0, null, 3.5).text === "4.0");
check("a family with no published guide still prints 'auto'", lib.cfgReadout(null, null, null).text === "auto");
const recipe = { steps: 16, cfg: 3.5, solver: "unipc", shift: 5, attention: "flash" };
check(
  "the recipe line names the sampler and shift the legacy route passes",
  lib.recipeReadout(recipe, false).text === "unipc, shift 5.0",
  show(lib.recipeReadout(recipe, false))
);
check("a family with neither prints no line", lib.recipeReadout({ steps: 8, cfg: 1, solver: null, shift: null, attention: "flash" }, false).text === null);
check("the line is withheld on the core, whose own pipeline owns the sampler", lib.recipeReadout(recipe, true).text === null);
check("no catalogue, no line", lib.recipeReadout(null, false).text === null);
// The store keeps the whole recipe, and the deck reads it - the two ends of the same wire.
check("the store parses the catalogue's defaults", /const parsed = parseFamilyDefaults\(row\);/.test(modelSrc));
check(
  "the deck hands the family's guide to the readout",
  // Z-665 (msg-512): the readout is the drawer's own scale (nothing pinned to the core)
  /cfgReadout\(cfgScale, null, familyRecipe\?\.cfg \?\? null\)/.test(
    readSrc(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"))
  )
);

// Z-187/D4: the Studio's mode is a *name* the gateway expands, so the Studio holds no recipe numbers - and it must
// not send a mode the family does not publish, because the gateway refuses an unknown preset at the door. Measured
// on the publication rule itself (backend/app/engine/studio_presets.py, torch-free): fast for wan22 and
// h3_eros; quality only for sulphur (its distilled LoRA left the weight store, so its fast recipe went with it),
// ltx25_distilled, h3_fl2va and qwen21_base.
const wanModes = lib.parseFamilyDefaults({ family: "wan22", steps: 16, defaults: { steps: 16 }, presets: ["fast", "quality"] });
const ltxModes = lib.parseFamilyDefaults({ family: "ltx25_distilled", steps: 20, defaults: { steps: 20 }, presets: ["quality"] });
check(
  "a row's presets are the modes it publishes",
  wanModes?.presets.join(",") === "fast,quality" && ltxModes?.presets.join(",") === "quality",
  `${show(wanModes?.presets)} / ${show(ltxModes?.presets)}`
);
check("fast is sent where the family publishes it", lib.presetForRequest("fast", wanModes) === "fast");
check(
  "...and a mode picked for another checkpoint is not sent (the door refuses an unknown preset)",
  lib.presetForRequest("fast", ltxModes) === null && lib.presetForRequest("quality", ltxModes) === null
);
check("no choice sends nothing", lib.presetForRequest(null, wanModes) === null && lib.presetForRequest(undefined, wanModes) === null);
check(
  "a gateway that publishes no presets offers no mode at all",
  lib.parseFamilyDefaults({ family: "x", steps: 8, defaults: { steps: 8 } })?.presets.length === 0
);
check(
  "a junk preset list is filtered to the two modes the gateway defines, deduped",
  lib.parseFamilyDefaults({ family: "x", steps: 8, defaults: { steps: 8 }, presets: ["FAST", " turbo ", 3, "fast"] })
    ?.presets.join(",") === "fast"
);
const deckSrc187 = readSrc(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"));
check(
  "the deck shows the control only where the family publishes fast",
  /\{fastAvailable && \(/.test(deckSrc187) && /data-studio-mode="fast"/.test(deckSrc187)
);
check(
  "all three dispatch paths carry the mode",
  (deckSrc187.match(/preset: modeForRequest,/g) ?? []).length === 3,
  `${(deckSrc187.match(/preset: modeForRequest,/g) ?? []).length} call site(s)`
);
// And the three call sites that used to force 8 / 1.0 are the ones that changed.
const gwSrc = readSrc(path.join(frontend, "src", "lib", "gateway.ts"));
check(
  "the wire leaves 'no mode' out rather than sending a default",
  /call\.preset === "fast" \|\| call\.preset === "quality" \? \{ preset: call\.preset \} : \{\}/.test(gwSrc)
);

// The Mode note is a promise about what the gateway will do, and the drawer cannot know a recipe's content: the
// catalogue publishes the preset *names* (`presets`), never what one carries. Measured 2026-11-14 against
// `studio_presets.FAMILY_PRESETS`: two fast recipes, and one of them (`h3_eros`) is a step count with
// no `loras` key at all - expanded with no opinion it returns steps 8, cfg None, 0 adapters, where wan22 returns
// steps 4, cfg 1.0, 2 adapters. (Sulphur's steps-only recipe was removed: the distilled LoRA it pinned the steps
// for is not in the weight store.) The note used to say Fast "attaches <family>'s own recipe adapters", which on
// the steps-only family promised an adapter the gateway never attaches. Read the table as text: this probe is
// CPU-only and has no interpreter, and the pin is about which recipes carry adapters, not about their values.
const presetSrc = readSrc(path.join(root, "backend", "app", "engine", "studio_presets.py"));
const tableSrc = presetSrc.slice(presetSrc.indexOf("FAMILY_PRESETS"), presetSrc.indexOf("PRESET_NAMES ="));
const familyAt = [...tableSrc.matchAll(/^ {4}"(\w+)": \{/gm)].map((m) => ({ name: m[1], at: m.index }));
const fastRecipes = familyAt.map((f, i) => {
  const body = tableSrc.slice(f.at, i + 1 < familyAt.length ? familyAt[i + 1].at : tableSrc.length);
  return { family: f.name, adapters: /"loras"\s*:/.test(body) };
});
check(
  "the fast recipes are not all adapter recipes, so the drawer may not promise one",
  fastRecipes.length === 2 && fastRecipes.filter((r) => !r.adapters).length === 1,
  `${fastRecipes.length} fast recipe(s): ${fastRecipes.map((r) => `${r.family}${r.adapters ? " +adapters" : " steps-only"}`).join(", ")}`
);
const fastNote = (deckSrc187.match(/modeForRequest === "fast"\s*\?\s*`([^`]*)`/) ?? [])[1] ?? "";
check(
  "...and the fast note names no mechanism the drawer cannot know",
  fastNote.length > 0 && !/adapter/i.test(fastNote),
  fastNote ? fastNote.slice(0, 110) : "no fast note found"
);
check(
  "...while it still promises the overrule the engine implements (expand_preset: steps 0 -> the recipe, a stated count kept)",
  /still wins/.test(fastNote) && /receipt names what it applied/.test(fastNote)
);
check(
  "the fast button's tooltip promises no adapter either",
  !/fast recipe: its adapters/.test(deckSrc187) && /fast recipe, applied wherever you have not set/.test(deckSrc187)
);
check(
  "the quality note keeps its claim, which the empty recipe does honour",
  /Quality is \$\{[^}]*\}'s base recipe: its own step count and no recipe adapters\./.test(deckSrc187)
);

check("the request sends the sentinel, not the store's raw value", /steps: stepsForRequest\(stepsFixed \? null : settings\.steps\)/.test(gwSrc));
// The six dit2d families are exempt from the lock: their core validator honours any count
// (dit2d::plan), so the turbo/noct name regex must not force the sentinel for them.
check("dit2d families are exempt from the steps lock (core honours any count)",
  /family\.startsWith\("qwen21"\) \|\| family\.startsWith\("krea"\)/.test(readSrc(path.join(frontend, "src", "lib", "routeLimits.ts"))) && /return null;\s*\n\s*if \(typeof solver/.test(readSrc(path.join(frontend, "src", "lib", "routeLimits.ts"))));
check("the request sends the route-pinned guidance", /cfg: cfgForRequest\(call\.cfg \?\? settings\.cfgScale\)/.test(gwSrc));
const topBarSrc = readSrc(path.join(frontend, "src", "components", "shell", "TopBar.tsx"));
check("the popover's sliders print the readout, not a raw number", /format=\{\(\) => stepsShown\.text\}/.test(topBarSrc) && /format=\{\(\) => cfgShown\.text\}/.test(topBarSrc));
check("no slider is handed a nullable value", !/value=\{steps\}/.test(topBarSrc) && !/value=\{cfgScale\}/.test(topBarSrc));
const timelineSrc = readSrc(path.join(frontend, "src", "components", "stage", "Timeline.tsx"));
check("the rail never divides by a null step count", /const totalSteps = useSettingsStore\(\(s\) => s\.steps\) \?\? 0;/.test(timelineSrc));

// -----------------------------------------------------------------------------------------------------------
// G. What the core does with a LoRA stack (Z-179 item 4, found by Cursor 2026-10-31 01:57)
//
// The drawer warned that *any* core route refuses a LoRA list. Since Z-179 item 4 that is false for the one family
// whose adapter naming is ported: `validate_two_stage_job` gates the list on `adapter_naming_known(family)` and
// binds it, while `validate_h3_job` still refuses it unconditionally. These assertions read the core's own source,
// so the predicate cannot outlive its reason.
// -----------------------------------------------------------------------------------------------------------
console.log("\n== the core's LoRA gate ==");
const coreSrc = readSrc(path.join(root, "native", "core", "src", "ipc_engine.cpp"));
const bindingSrc = readSrc(path.join(root, "native", "models", "src", "adapter_binding.cpp"));
const manifestSrc = readSrc(path.join(root, "native", "models", "src", "manifest.cpp"));

// The predicate the core gates on, read from its definition rather than assumed.
const namingBlock = /bool adapter_naming_known\([^)]*\)[^{]*\{([\s\S]*?)\}/.exec(bindingSrc);
check("the core's adapter predicate was found", namingBlock !== null, namingBlock ? "" : "adapter_binding.cpp: adapter_naming_known");
const coreFamilies = namingBlock
  ? [...namingBlock[1].matchAll(/==\s*"([a-z0-9_]+)"/g)].map((m) => m[1]).sort()
  : [];
const uiFamilies = [...lib.LORA_TAKING_FAMILIES].filter((f) => f !== "ltx2_5_distilled").sort();
check(
  "the UI's allow-list is the core's own predicate, not a longer one",
  coreFamilies.length > 0 && uiFamilies.join(",") === coreFamilies.join(","),
  `core: ${coreFamilies.join(",")} · ui: ${uiFamilies.join(",")}`
);
const alias = /static constexpr Alias kAliases\[\]\s*=\s*\{\{"([a-z0-9_]+)",\s*"([a-z0-9_]+)"\}\}/.exec(manifestSrc);
check("canonical_family folds exactly one alias onto it", alias !== null && coreFamilies.includes(alias[2]), alias ? alias[0] : "no alias table");
check(
  "...and the UI accepts the alias the core folds",
  alias !== null && lib.LORA_TAKING_FAMILIES.has(alias[1]),
  alias ? alias[1] : ""
);

// The two validators, split at their definitions so "which one refuses what" is measured, not remembered.
const twoStage = coreSrc.slice(coreSrc.indexOf("std::string validate_two_stage_job("));
const twoStageBody = twoStage.slice(0, twoStage.indexOf("\n}"));
const h3Start = coreSrc.indexOf("std::string validate_h3_job(");
const h3Body = coreSrc.slice(h3Start, coreSrc.indexOf("\n}", h3Start));
check(
  "the two-stage path gates the list on the family's adapter naming",
  /takes_adapters\s*=\s*models::adapter_naming_known\(family\)/.test(twoStageBody) &&
    /!spec\.loras\.empty\(\)\s*&&\s*!takes_adapters/.test(twoStageBody)
);
check(
  "the H3 path still refuses the list unconditionally",
  /!spec\.loras\.empty\(\)/.test(h3Body) && !/takes_adapters/.test(h3Body)
);

// The answers the drawer prints, per route and family.
const native = { mode: "native" };
const hybrid = { mode: "hybrid" };
const legacy = { mode: "legacy" };
check("native + ltx25_distilled takes the stack", lib.routeRefusesLoras(native, "ltx25_distilled") === false);
check("hybrid + ltx25_distilled takes it too (the transformer is on the core)", lib.routeRefusesLoras(hybrid, "ltx25_distilled") === false);
check("the alias answers the same", lib.routeRefusesLoras(hybrid, "ltx2_5_distilled") === false);
check("native + h3_fl2va takes the stack", lib.routeRefusesLoras(native, "h3_fl2va") === false);
check("hybrid + h3_fasth3_omni takes the stack", lib.routeRefusesLoras(hybrid, "h3_fasth3_omni") === false);
check("ltx25_uncensored takes the stack (shares LTX naming)", lib.routeRefusesLoras(native, "ltx25_uncensored") === false);
check("a family the caller did not name is refused, not waved through", lib.routeRefusesLoras(native) === true && lib.routeRefusesLoras(native, null) === true);
check("the legacy worker takes them on every family", lib.routeRefusesLoras(legacy, "h3_fl2va") === false && lib.routeRefusesLoras(legacy, "ltx25_distilled") === false);
check("a route the gateway did not publish makes no claim", lib.routeRefusesLoras(null, "h3_fl2va") === false);

// The native/hybrid answer is the one that matters on this machine: that is how the family is routed.
const routes = JSON.parse(fs.readFileSync(path.join(root, "backend", "app", "engine", "ipc", "native_routes.json"), "utf8"));
const distilledRoute = (routes.routes ?? []).find((r) => r.family === "ltx25_distilled");
check(
  "ltx25_distilled is routed native or hybrid, so the core branch is the live one",
  distilledRoute !== undefined && (distilledRoute.mode === "native" || distilledRoute.mode === "hybrid"),
  distilledRoute ? distilledRoute.mode : "no route entry"
);
// And the stack reaches the spec on that route rather than being dropped at the gateway.
const clientSrc = readSrc(path.join(root, "backend", "app", "engine", "ipc", "native_client.py"));
check("the gateway forwards the stack into the core's spec", /if job\.get\("loras"\):/.test(clientSrc) && /spec\["loras"\]\s*=/.test(clientSrc));

// The drawer asks with the family, and only claims what the route it lands on does.
const drawerSrc = readSrc(path.join(frontend, "src", "components", "inspector", "LoraDrawer.tsx"));
check(
  "the drawer hands the family to the predicate",
  /routeRefusesLoras\(selected\?\.route \?\? null, family\)/.test(drawerSrc),
  drawerSrc.match(/routeRefusesLoras\([^)]*\)/)?.[0] ?? "no call"
);
check(
  "the refusal note names the family it refuses for, not the mode alone",
  // Z-424 msg-737: 281a78c4 reworded the note to "does not take LoRAs on the native core for <family>" and added the
  // forced/worker halves; the family requirement below is unchanged, only the sentence the pin reads is the current one.
  /does not take LoRAs on the native core for/.test(drawerSrc) && /familyName \?\? "this family"/.test(drawerSrc)
);
check(
  "the family that takes adapters says so instead of warning",
  /data-lora-applied/.test(drawerSrc) && /const applied = routeIsCore\(/.test(drawerSrc)
);

// -----------------------------------------------------------------------------------------------------------
// H. The inference-cache switch against the engine's own answer (Z-201)
//
// The Studio used to offer "Inference Cache" on every family and send the flag on every job. The flag does
// travel the wire - `GenerateRequest.teacache` (main.py:173) -> field tag 12 "B" (messages.py:81) - but nothing
// applies it, and `family_catalog()` publishes that fact as `features.step_cache`. This section pins the UI's
// gate to those three sources so the panel cannot re-promise a speed-up the engine does not deliver.
// -----------------------------------------------------------------------------------------------------------
console.log("\n== the inference cache: what the engines do with the flag ==");
check(
  "the catalogue publishes step_cache as a per-family capability: first_block on h3_eros, none elsewhere (Z-642)",
  /"features":\s*\{"step_cache":\s*"first_block" if key == "h3_eros" else "none"\}/.test(bridgeSrc),
  "family_catalog() no longer publishes features.step_cache as the conditional on h3_eros"
);
check(
  "and its note names both engines as ignoring the flag",
  /engines ignore it/.test(bridgeSrc) && /never reads job\["teacache"\]/.test(bridgeSrc)
);

// Wan refuses the unsupported flag; no native inference path applies it.
const teacacheWireSrc = readSrc(path.join(root, "native", "core", "src", "ipc_messages.cpp"));
check(
  "the core decodes tag 12 into a bool",
  /\.put_bool\(12,/.test(teacacheWireSrc) && /case 12:\s*return take\(wire::as_bool/.test(teacacheWireSrc)
);
const coreTeacacheFiles = [];
const walkCore = (dir) => {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walkCore(full);
    else if (/\.(cpp|hpp|h)$/.test(entry.name)) coreTeacacheFiles.push(full);
  }
};
walkCore(path.join(root, "native", "core", "src"));
const coreMentions = coreTeacacheFiles.filter((f) => /teacache/i.test(readSrc(f)));
check(
  "only the decoder and the Wan validator name the legacy cache flag",
  coreMentions.length === 2 &&
    coreMentions.some((f) => path.basename(f) === "ipc_messages.cpp") &&
    coreMentions.some((f) => path.basename(f) === "ipc_engine.cpp"),
  show(coreMentions.map((f) => path.relative(root, f)))
);
const wanValidatorStart = ipcSrc.indexOf("std::string validate_wan22_job(");
const wanValidator = ipcSrc.slice(wanValidatorStart, ipcSrc.indexOf("\n}  // namespace", wanValidatorStart));
const wanCacheRefusal = 'if (spec.teacache) return "teacache is not defined by the wan22 route";';
// ph3_image refuses the legacy flag too (its route defines neither teacache nor RGBA export); a refusal is not an application
const ph3CacheRefusal = 'if (spec.teacache || spec.rgba) return "teacache and RGBA export are not defined by this route";';
check(
  "Wan refuses TeaCache before start and no native inference path applies it",
  wanValidatorStart >= 0 && wanValidator.includes(wanCacheRefusal) &&
    !/teacache/i.test(ipcSrc.replace(wanCacheRefusal, "").replace(ph3CacheRefusal, ""))
);
// The legacy worker: the job dict carries the key, and the loader never reads it. Comment lines are stripped
// first, so the catalogue's own note about the gap cannot satisfy this check.
const bridgeCode = bridgeSrc
  .split("\n")
  .filter((line) => !/^\s*#/.test(line))
  .join("\n");
check(
  "the legacy loader never reads the flag either",
  !/job\["teacache"\]/.test(bridgeCode) && !/job\.get\("teacache"\)/.test(bridgeCode),
  "engine_bridge.py reads job[\"teacache\"] in code, not just in the note"
);

console.log("\n== the switch's gate ==");
check("a family that publishes no cache is not offered the switch", lib.stepCacheControl(["none"]).offered === false);
check(
  "and the panel says why in its place",
  lib.stepCacheControl(["none"]).note === lib.STEP_CACHE_ABSENT_NOTE &&
    /applies nothing/.test(lib.STEP_CACHE_ABSENT_NOTE),
  lib.stepCacheControl(["none"]).note
);
check("an empty catalogue (no gateway) offers nothing", lib.stepCacheControl([]).offered === false);
check("the all-15 answer today is 'not offered'", lib.stepCacheControl(new Array(15).fill("none")).offered === false);
check("one family publishing a cache offers it", lib.stepCacheControl(["none", "first_block"]).offered === true);
check("and then there is no note to show", lib.stepCacheControl(["first_block"]).note === null);
check("a missing state is not a promise", lib.stepCacheControl([undefined]).offered === false);

check(
  "the catalogue's word parses through",
  lib.parseStepCache("first_block") === "first_block" && lib.parseStepCache("none") === "none"
);
check(
  "an unknown or absent word reads as 'none', never as a capability",
  ["", "NATIVE", null, undefined, 1, {}, []].every((v) => lib.parseStepCache(v) === "none")
);

check("a family with no cache gets no Skip Steps keys, whatever the selector says",
  Object.keys(lib.skipStepsFields(0.1, "none")).length === 0);
check("an unanswered catalogue gets no Skip Steps keys", Object.keys(lib.skipStepsFields(0.1, undefined)).length === 0);
check("Off (null) sends no keys even on a family that has a cache", Object.keys(lib.skipStepsFields(null, "first_block")).length === 0);
check("a listed strength on first_block sends both keys",
  JSON.stringify(lib.skipStepsFields(0.08, "first_block")) === JSON.stringify({ step_cache: "first_block", step_cache_strength: 0.08 }));
check("a strength the gateway does not list is never sent", Object.keys(lib.skipStepsFields(0.07, "first_block")).length === 0);
check("the offered strengths are exactly the gateway's five",
  JSON.stringify(lib.SKIP_STEPS_STRENGTHS) === JSON.stringify([0.06, 0.08, 0.1, 0.12, 0.14]));

const catalogueRow = {
  family: "wan_2_2",
  steps: 16,
  defaults: { steps: 16, cfg: 3.5, attention: "flash" },
  features: { step_cache: "none" },
};
const parsedRow = lib.parseFamilyDefaults(catalogueRow);
check("the catalogue row carries the cache state into the Studio's map", parsedRow?.stepCache === "none", show(parsedRow));
check(
  "a row that publishes a cache reads as one",
  lib.parseFamilyDefaults({ ...catalogueRow, features: { step_cache: "first_block" } })?.stepCache === "first_block"
);
check(
  "a row from a gateway that predates the field reads as 'none'",
  lib.parseFamilyDefaults({ ...catalogueRow, features: undefined })?.stepCache === "none"
);
const byFamilyMap = { wan_2_2: parsedRow };
check("the gateway resolves a job's family to its cache state", lib.stepCacheStateFor(byFamilyMap, "wan_2_2") === "none");
check(
  "an unnamed or unknown family resolves to nothing",
  lib.stepCacheStateFor(byFamilyMap, null) === undefined && lib.stepCacheStateFor(byFamilyMap, "ltx_video") === undefined
);

console.log("\n== the wire and the panels ==");
check(
  "the request gates the Skip Steps keys on the family's cache state (the legacy teacache flag is always false)",
  /teacache: false,/.test(gatewaySrc) && /\.\.\.skipStepsFields\(settings\.skipStepsStrength, stepCache\)/.test(gatewaySrc),
  gatewaySrc.match(/teacache:[^\n]*/)?.[0] ?? "no teacache line"
);
check("and the switch's raw value is no longer sent", !/teacache:\s*settings\.teacacheEnabled/.test(gatewaySrc));
check(
  "the request resolves the family it gates on",
  /models\.models\.find\(/.test(gatewaySrc) &&
    /\?\.engine_family/.test(gatewaySrc) &&
    /stepCacheStateFor\(models\.familyDefaults/.test(gatewaySrc),
  gatewaySrc.match(/const family =[\s\S]{0,160}/)?.[0] ?? "no family resolution"
);

check(
  "the popover renders the gate's verdict rather than a bare switch",
  /cacheControl\.offered \?/.test(topBarSrc) && /\{cacheControl\.note\}/.test(topBarSrc)
);
check(
  "the switch's handler sits inside that branch",
  topBarSrc.indexOf("setSkipStepsStrength(strength)") > topBarSrc.indexOf("cacheControl.offered ?"),
  "the toggle is still rendered unconditionally"
);

const hudSrc = readSrc(path.join(frontend, "src", "components", "hud", "HardwareHUD.tsx"));
check(
  "the HUD's skip counter is gated on the same fact",
  /teacacheSkips > 0 && cacheControl\.offered/.test(hudSrc),
  hudSrc.match(/\{teacacheSkips[^\n]*/)?.[0] ?? "no badge condition"
);

// Recorded, not gated: StudioSettingsDrawer is a second set of TeaCache controls that no module imports - dead
// since the initial commit - so it is not a surface a user can reach. Wiring it would put those controls back on
// screen, and the gate above would have to cover it too.
const settingsDrawerPath = path.join(frontend, "src", "components", "studio", "StudioSettingsDrawer.tsx");
const drawerImporters = [];
const walkFrontend = (dir) => {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walkFrontend(full);
    else if (/\.(ts|tsx)$/.test(entry.name) && full !== settingsDrawerPath) {
      if (/StudioSettingsDrawer/.test(readSrc(full))) drawerImporters.push(path.relative(frontend, full));
    }
  }
};
walkFrontend(path.join(frontend, "src"));
console.log(
  drawerImporters.length === 0
    ? "NOTE  StudioSettingsDrawer.tsx is imported by no module (dead since 39f10a6), so its TeaCache controls are not on screen"
    : `NOTE  StudioSettingsDrawer.tsx is now imported by ${show(drawerImporters)} - its TeaCache controls are back on screen`
);

// -----------------------------------------------------------------------------------------------------------
// I. The core's own verdict on the LoRA stack (Z-216, found by OpenCode 2026-10-31 06:12)
//
// The drawer said "The core applies this stack" without ever asking the core. Measured on the live
// `ltx25_distilled` route (hybrid, e2e_verified): 39 adapters sit in the folder made for it and the core refuses
// 2 of them, so the job dies at the door after the note promised it would run. The gateway now relays the core's
// own `inspect-adapter` answer per adapter; this section pins the drawer's reading of that answer - the field
// names against the gateway that writes them, and the one rule that matters: silence is not a fit.
// -----------------------------------------------------------------------------------------------------------
console.log("\n== the core's verdict on a stack ==");
const mainPy = readSrc(path.join(root, "backend", "app", "main.py"));
const cliSrc = readSrc(path.join(root, "native", "core", "src", "cli.cpp"));

// The wire. The drawer is useless if it reads a key nothing writes, so the key and both fields are pinned to the
// gateway's source rather than to a ticket.
//
// Z-216's gateway half is ZCode-1's and is NOT on main: it was parked verbatim at 07:40 (`af1ce80` on
// `swarm/bridge/z187-parked`, msg-049) after being written against the shared tree. The pins therefore split the
// same way the drawer does. While the gateway publishes the verdict, its key names are checked; while it publishes
// nothing, the check is that it publishes nothing under the name either (so a differently-spelled publication
// still goes red) and the note says which branch is live. A probe that stayed red until another lane landed would
// stop reporting on this lane's own regressions - and the ticket's own rule is that silence must read as silence.
const gatewayPublishesVerdicts = /core_verdicts/.test(mainPy);
if (gatewayPublishesVerdicts) {
  check("the gateway publishes the verdict under `core_verdicts`", /setdefault\("core_verdicts", \{\}\)/.test(mainPy));
  check("...one entry per family", /verdicts\[family\] = cached/.test(mainPy));
  check(
    "...carrying `fit` and `reason`",
    /\{"fit": status == "fits", "reason":/.test(mainPy),
    mainPy.match(/\{"fit"[^\n]*/)?.[0] ?? "no verdict literal"
  );
  // And silence has three documented causes, each of which must stay silence rather than become a fit.
  // Z-297's rewrite serves the verdict from cache and moved the words; the behaviour is the same three causes,
  // read here from the landed function itself (each pin binds the early return that makes the block absent):
  const attachSrc = mainPy.slice(mainPy.indexOf("def _attach_core_verdicts"), mainPy.indexOf("def _discover_presets"));
  check(
    "no connected core means no verdict, not a default",
    /if caps is None:\s*\n\s*return\s+# no core connected: no verdict, no promise/.test(attachSrc)
  );
  check(
    "a stale or missing binary means the same",
    /if caps is not _UNKNOWN and exe is None:\s*\n\s*return\s+# no built core to ask/.test(attachSrc) &&
      /fresh is False:\s*\n\s*return\s+# stale binary: it will not answer/.test(attachSrc)
  );
  check(
    "an unreadable answer is dropped rather than counted as a fit",
    /verdicts\[family\] = \{"pending": True, "reason": _PENDING_REASON\}/.test(attachSrc) &&
      /if cached\.get\("failed"\):\s*\n\s*continue/.test(attachSrc) &&
      !/"fit":/.test(attachSrc)
  );
} else {
  check(
    "no adapter verdict is published under any spelling while the gateway half is parked",
    !/verdict/i.test(mainPy),
    mainPy.match(/[^\n]*verdict[^\n]*/i)?.[0] ?? "main.py: no verdict"
  );
  console.log(
    "NOTE  the gateway publishes no per-adapter verdict yet (Z-216 gateway half parked, `af1ce80` on " +
      "`swarm/bridge/z187-parked`): the drawer runs its `unasked` branch, which says the core has not answered, " +
      "and the six key pins above activate on the commit that lands it"
  );
}
// The word the gateway compares against is the core's own: cli.cpp prints "fits" for Status::Fits. This half is on
// main (it is the core, not the gateway), so it is checked whether or not the verdict travels yet.
check(
  "the fit test speaks the core's vocabulary, not the door's",
  /return status == Status::Fits \? "fits"/.test(cliSrc),
  cliSrc.match(/return status == Status::Fits[^\n]*/)?.[0] ?? "cli.cpp: no status string"
);

// The two refusals OpenCode measured, with the core's own sentences
// (`outputs/receipts/20261031-065218_lora_route_truth_probe.json`, `every_adapter_against_ltx25_distilled`).
const BOUNCE_REASON =
  "adapter 1 (bounceV2_5_LTX23_I2V.comfy): bias delta of module 'diffusion_model.transformer_blocks.0.ff.net.0.proj': the model's module has no bias; it is likely this adapter was made for another version of this model (96 problems in all)";
const LTX20_REASON =
  "adapter 1 (ltx-2-19b-distilled-lora-384): module 'diffusion_model.adaln_single.linear': the adapter's factors take 4096 inputs and give 24576 outputs, and the model's module takes 4096 and gives 36864";
const mkAdapter = (id, folder, verdicts) => ({
  model_id: id,
  file: `${id}.safetensors`,
  relative_path: `loras/${folder}/${id}.safetensors`,
  family: folder,
  quant: "bf16",
  size_gb: 0.4,
  role: "lora",
  core_verdicts: verdicts,
});
const { coreVerdict, doorFit, doorNote, stackDoorState, filterLoras, doorRefusedLoras, doorCoverage } =
  lib.loraDoor;
const FAM = "ltx25_distilled";
const fitsOne = mkAdapter("ltx-2.3-22b-distilled-lora-384", "ltx2", { [FAM]: { fit: true, reason: "" } });
const bounce = mkAdapter("bounceV2_5_LTX23_I2V.comfy", "ltx2", { [FAM]: { fit: false, reason: BOUNCE_REASON } });
const ltx20 = mkAdapter("ltx-2-19b-distilled-lora-384", "ltx2", { [FAM]: { fit: false, reason: LTX20_REASON } });
const silent = mkAdapter("LTX2.3_Crisp_Enhance", "ltx2", undefined);

check("the core's fit reads as a fit", doorFit(fitsOne, FAM) === "fits", doorFit(fitsOne, FAM));
check("the core's refusal reads as a refusal", doorFit(bounce, FAM) === "refused", doorFit(bounce, FAM));
check("a refusal keeps the core's own sentence", coreVerdict(bounce, FAM)?.reason === BOUNCE_REASON);
check("the second refused adapter is refused for its own reason", coreVerdict(ltx20, FAM)?.reason === LTX20_REASON);
// The rule the whole section exists for.
check("an adapter nobody asked about is 'unasked', never 'fits'", doorFit(silent, FAM) === "unasked", doorFit(silent, FAM));
check(
  "a verdict for a different family does not answer for this one",
  doorFit(mkAdapter("x", "ltx2", { h3_fl2va: { fit: true, reason: "" } }), FAM) === "unasked"
);
check("no family on screen means no answer", doorFit(fitsOne, null) === "unasked" && doorFit(fitsOne, "") === "unasked");
check(
  "a malformed verdict is no answer, not an accusation",
  doorFit(mkAdapter("y", "ltx2", { [FAM]: { fit: "yes", reason: "" } }), FAM) === "unasked"
);
check(
  "a refusal with no reason still refuses",
  doorFit(mkAdapter("z", "ltx2", { [FAM]: { fit: false } }), FAM) === "refused"
);
check(
  "a checkpoint is never given an adapter's verdict",
  doorFit({ ...fitsOne, role: "checkpoint" }, FAM) === "unasked"
);

// The stack as one set: the core loads it whole, so one adapter it will not bind is a job it will not run.
const models = [fitsOne, bounce, ltx20, silent];
const entry = (id) => ({ id, weight: 1 });
check("an empty stack establishes nothing", stackDoorState([], models, FAM).state === "unasked");
check("a stack of fits applies", stackDoorState([entry(fitsOne.model_id)], models, FAM).state === "applies");
check(
  "one refused member refuses the stack",
  stackDoorState([entry(fitsOne.model_id), entry(bounce.model_id)], models, FAM).state === "refused"
);
check(
  "...and is named with its reason",
  stackDoorState([entry(bounce.model_id)], models, FAM).refused[0]?.id === bounce.model_id &&
    stackDoorState([entry(bounce.model_id)], models, FAM).refused[0]?.reason === BOUNCE_REASON
);
check(
  "a fit beside an unasked one is not a promise",
  stackDoorState([entry(fitsOne.model_id), entry(silent.model_id)], models, FAM).state === "unasked"
);
check(
  "a refusal outranks an unasked member",
  stackDoorState([entry(silent.model_id), entry(ltx20.model_id)], models, FAM).state === "refused"
);
check(
  "a stacked id the catalogue no longer lists is unasked, not assumed",
  stackDoorState([entry("gone-from-the-store")], models, FAM).state === "unasked"
);

// Z-234: the state above is about the stack's *members*; the note is about whether there is a stack to speak of.
// An empty stack is `unasked` because nothing was asked, and the drawer printed that as "the core has not said
// whether these 0 adapters fit" - only the promise branch carried a length guard, so the two disagreed.
check(
  "an empty stack owes no door note, whatever the state says",
  doorNote("unasked", 0) === "none" && doorNote("applies", 0) === "none" && doorNote("refused", 0) === "none",
  [doorNote("unasked", 0), doorNote("applies", 0), doorNote("refused", 0)].join("/")
);
check(
  "one member and the state is what gets printed",
  doorNote("unasked", 1) === "unasked" && doorNote("applies", 2) === "applies" && doorNote("refused", 1) === "refused"
);
check(
  "...and a negative length is not a stack either",
  doorNote("applies", -1) === "none"
);

// The drawer's three surfaces, from its own source: one decision, read by all three, with no branch that can
// print a note the guard did not allow.
const doorNoteBranches = drawerSrc.match(/applied && note === "(applies|refused|unasked)"/g) ?? [];
check(
  "all three door notes read the same guarded decision",
  doorNoteBranches.length === 3,
  `${doorNoteBranches.length} branch(es): ${show(doorNoteBranches)}`
);
check(
  "no door note bypasses the guard",
  !/applied && door\.state ===/.test(drawerSrc) && !/applied && stack\.length > 0/.test(drawerSrc),
  drawerSrc.match(/\{applied &&[^\n]*/)?.[0] ?? "no applied guard"
);
check(
  "a refused stack gets the core's reason, not the promise",
  /data-lora-door-refused/.test(drawerSrc) && /data-lora-door-reason=/.test(drawerSrc)
);
check(
  "an unasked stack says the core has not answered",
  /data-lora-door-unasked/.test(drawerSrc) && /has not said whether/.test(drawerSrc)
);
// Z-269: the door can only refuse what it was told, and the gateway answers in batches. Measured on the catalogue
// session (`outputs/receipts/20261031-184414_z247_catalogue_check_pass.json`): fifteen reads to answer 88 adapters,
// six per read (6, 12, 18 ... 88), the first read 103.24 s against 0.22 s once warm, because
// `_CORE_VERDICT_BUDGET = 12` is six adapters across the two live families and the cache is in memory. The Studio
// reads the catalogue once on mount, so on a fresh gateway the drawer's gate covers six of eighty-eight and the
// rest read "unasked" for the session's life. `probe_lora_drawer` pins the count's arithmetic, the cap against the
// backend's own budget and the action's bounds; the two here are the ones it does not carry.
const store88 = Array.from({ length: 88 }, (_, i) => {
  const id = `adapter-${String(i).padStart(2, "0")}`;
  return mkAdapter(id, "ltx2", i < 6 ? { [FAM]: { fit: i % 2 === 0, reason: "" } } : undefined);
});
const coverage88 = doorCoverage(store88, FAM);
check(
  "at the store's real size, the first read's six answers read as six of eighty-eight",
  coverage88.answered === 6 && coverage88.total === 88 && coverage88.missing === 82,
  `${coverage88.answered}/${coverage88.total}, ${coverage88.missing} missing`
);
check(
  "a gateway that refused the read is not reported as the core declining to answer",
  /status === "error"/.test(drawerSrc) && /gateway refused the read/.test(drawerSrc),
  drawerSrc.match(/setAskNote\("The gateway[^"]*/)?.[0] ?? "no gateway branch"
);
// Z-216, second half: the filter belongs in `filterLoras`, because that is the function `probe_lora_route_truth`
// calls to ask what the drawer offers. A door filter kept only in the component left that measurement answering a
// different question from the screen (39 offered, 2 of them refused). Measured here on the fixture above, not
// counted in a regex: the refused two leave "This model", the fit and the unasked one stay, "All" still shows the
// store, and the note's list is the same two.
const offeredFamily = filterLoras(models, { family: FAM, scope: "family" }).map((m) => m.model_id);
const offeredAll = filterLoras(models, { family: FAM, scope: "all" }).map((m) => m.model_id);
const refusedOffered = doorRefusedLoras(models, { family: FAM, scope: "family" }).map((m) => m.model_id);
check(
  "the list under \"This model\" drops what the core refuses",
  !offeredFamily.includes(bounce.model_id) && !offeredFamily.includes(ltx20.model_id),
  offeredFamily.join(", ")
);
check(
  "...and keeps the adapter that fits and the one nobody asked about",
  offeredFamily.includes(fitsOne.model_id) && offeredFamily.includes(silent.model_id),
  offeredFamily.join(", ")
);
check(
  "\"All\" still shows the store, refusals included",
  offeredAll.length === models.length && offeredAll.includes(bounce.model_id),
  `${offeredAll.length} of ${models.length}`
);
check(
  "the note counts exactly the two the list withheld, with their ids",
  refusedOffered.length === 2 && refusedOffered.includes(bounce.model_id) && refusedOffered.includes(ltx20.model_id),
  refusedOffered.join(", ")
);
check(
  "the drawer does not narrow the list a second time (one filter, in one place)",
  (drawerSrc.match(/doorFit\(model, family\) !== "refused"/g) ?? []).length === 1 &&
    /const shown = byFolder/.test(drawerSrc),
  `${(drawerSrc.match(/doorFit\(model, family\) !== "refused"/g) ?? []).length} narrowing(s) in the drawer`
);
check(
  "the scope note counts what it withheld and why",
  /the core refuses/.test(drawerSrc) && /data-lora-door-hidden=/.test(drawerSrc)
);

// Measured, when the probe's receipt is still on disk: the split the ticket quotes, from the artifact itself.
const receiptDir = path.join(root, "outputs", "receipts");
const loraReceipts = fs.existsSync(receiptDir)
  ? fs.readdirSync(receiptDir).filter((f) => /_lora_route_truth_probe\.json$/.test(f)).sort()
  : [];
// The newest receipt is not always the one that measured this: a run whose live groups were skipped (the core
// would not serve) writes a receipt with only `detail.u1b_verdicts`. Asserting against that table is asserting
// against `{}` - two reds that say the split is wrong when nothing measured the split. Take the newest receipt
// that actually carries the table, and name the ones that did not.
const withTable = [];
for (const f of [...loraReceipts].reverse()) {
  try {
    const j = JSON.parse(fs.readFileSync(path.join(receiptDir, f), "utf8"));
    const t = j?.detail?.every_adapter_against_ltx25_distilled;
    if (t && Object.keys(t).length > 0) withTable.push({ file: f, table: t });
  } catch {
    /* an unreadable receipt is not a measurement either */
  }
}
if (loraReceipts.length === 0) {
  console.log("NOTE  no lora_route_truth receipt on disk (outputs/ is gitignored), so the 37/2 split was not re-measured");
} else if (withTable.length === 0) {
  console.log(
    `NOTE  ${loraReceipts.length} lora_route_truth receipt(s) on disk, none carrying detail.every_adapter_against_ltx25_distilled, so the 37/2 split was not re-measured`
  );
} else {
  const { file: receiptFile, table } = withTable[0];
  const skipped = loraReceipts.length - 1 - loraReceipts.indexOf(receiptFile);
  if (skipped > 0) {
    console.log(
      `NOTE  the ${skipped} newer receipt(s) carry no full adapter table (live groups skipped), so the split is read from ${receiptFile}`
    );
  }
  const refusedIds = Object.entries(table)
    .filter(([, row]) => row?.inspect_adapter === "refused")
    .map(([id]) => id);
  const fitsCount = Object.values(table).filter((row) => row?.inspect_adapter === "fits").length;
  check(
    `the receipt's split is 37 fit / ${refusedIds.length} refused of ${Object.keys(table).length} (${receiptFile})`,
    fitsCount === 37 && Object.keys(table).length === 88,
    `fits ${fitsCount} · total ${Object.keys(table).length}`
  );
  check(
    "the two adapters this section quotes are the two the core refused in the ltx2 folder",
    refusedIds.includes("bounceV2_5_LTX23_I2V.comfy") && refusedIds.includes("ltx-2-19b-distilled-lora-384"),
    show(refusedIds.filter((id) => /bounceV2|19b-distilled-lora-384/.test(id)))
  );
}

// -----------------------------------------------------------------------------------------------------------
// J. What a Studio preset did to the run (Z-247)
//
// The Mode row has promised since 07c7728 that "the receipt names what it applied". The artifact that proves it is
// Cursor's Z-247 session: two leased wan22 jobs, the recipe leg (`--preset fast --steps 0`, no cfg, no adapters)
// and the control (the same word, 12 steps and cfg 3.5 and one adapter of its own). Both receipts carry
// `result.preset`, so this section reads the panel's rules against the engine's own record - and against
// `studio_presets.py`, which is where the pair's order and the "kept" sentences come from.
// -----------------------------------------------------------------------------------------------------------
console.log("\n== what the preset record says, against the session's own receipts ==");
const z247RecipePath = path.join(receiptDir, "20261031-145226_z247_preset_fast_recipe_pass.json");
const z247ControlPath = path.join(receiptDir, "20261031-145415_z247_preset_fast_control_pass.json");
const haveZ247 = fs.existsSync(z247RecipePath) && fs.existsSync(z247ControlPath);
if (!haveZ247) {
  console.log("NOTE  the Z-247 session receipts are not on disk (outputs/ is gitignored), so the preset read was not re-measured");
} else {
  const recipeJob = JSON.parse(fs.readFileSync(z247RecipePath, "utf8"));
  const controlJob = JSON.parse(fs.readFileSync(z247ControlPath, "utf8"));
  const recipePreset = lib.parsePresetOutcome(recipeJob.result.preset);
  const controlPreset = lib.parsePresetOutcome(controlJob.result.preset);

  check("the recipe leg's record is read", recipePreset !== null);
  check("the control leg's record is read", controlPreset !== null);
  if (recipePreset && controlPreset) {
    check(
      "recipe: the record names fast, applied, the recipe's 4 steps and cfg 1.0",
      recipePreset.name === "fast" && recipePreset.applied === true &&
        recipePreset.steps === 4 && recipePreset.cfg === 1,
      show({ name: recipePreset.name, applied: recipePreset.applied, steps: recipePreset.steps, cfg: recipePreset.cfg })
    );
    check(
      "recipe: both Lightning adapters are on the record, in the order the recipe lists them",
      recipePreset.loras.length === 2 &&
        /high_noise/.test(recipePreset.loras[0].name) && /low_noise/.test(recipePreset.loras[1].name),
      show(recipePreset.loras.map((l) => l.name))
    );
    check(
      "recipe: the rows are the three the panel prints",
      show(lib.presetRows(recipePreset).map((r) => r.text)) ===
        show(["4 steps from the recipe", "cfg 1.0 from the recipe", "2 recipe adapters attached"]),
      show(lib.presetRows(recipePreset).map((r) => r.text))
    );
    check("recipe: the label is the word, capitalised", lib.presetLabel(recipePreset) === "Fast", lib.presetLabel(recipePreset));

    // The control is the never-overrule rule, and it is the case a null alone cannot express: steps and cfg are
    // null BECAUSE the request had its own, which only the note says.
    check(
      "control: the record keeps the request's own steps and cfg (both null) and still attaches the pair",
      controlPreset.steps === null && controlPreset.cfg === null && controlPreset.loras.length === 2,
      show({ steps: controlPreset.steps, cfg: controlPreset.cfg, loras: controlPreset.loras.length })
    );
    check(
      "control: the two kept values are read back from the expansion's own notes",
      controlPreset.keptSteps === 12 && controlPreset.keptCfg === 3.5,
      show({ keptSteps: controlPreset.keptSteps, keptCfg: controlPreset.keptCfg })
    );
    check(
      "control: the rows say the user's values stood, not the recipe's",
      show(lib.presetRows(controlPreset).map((r) => r.text)) ===
        show(["your 12 steps kept", "your cfg 3.5 kept", "2 recipe adapters attached"]),
      show(lib.presetRows(controlPreset).map((r) => r.text))
    );
    // The user's own adapter is applied by the profile but is NOT a recipe adapter: `features.loras_applied` is
    // where the merged set is, and the record's `loras` is the recipe's pair alone. Reading the record as the
    // whole stack would tell the user their adapter was the recipe's.
    const appliedOnControl = (controlJob.result.features?.loras_applied ?? []).map((l) => l.name);
    check(
      "control: the merged set is the recipe's pair then the user's adapter at 0.7 (features, not the record)",
      appliedOnControl.length === 3 &&
        appliedOnControl[0] === controlPreset.loras[0].name &&
        appliedOnControl[1] === controlPreset.loras[1].name &&
        appliedOnControl[2] === "cakeify_16_epochs",
      show(appliedOnControl)
    );
    check(
      "control: the panel's adapter row counts the recipe's two, not the three the run applied",
      lib.presetRows(controlPreset).find((r) => r.key === "adapters")?.text === "2 recipe adapters attached",
      show(lib.presetRows(controlPreset))
    );
    check(
      "the title carries every adapter with its strength (the count alone cannot be checked against the drawer)",
      /@ 1$/.test(lib.presetAdapterTitle(recipePreset).split("\n")[0] ?? ""),
      lib.presetAdapterTitle(recipePreset)
    );
  }

  // Quality is the family's empty recipe: a run that carried no word (or the word "quality") has no record at all,
  // and one that carried a preset nothing honoured records `applied: false`. Neither may print a row of zeros.
  check("a run with no preset record draws nothing", lib.parsePresetOutcome(undefined) === null && lib.parsePresetOutcome(null) === null);
  const notApplied = lib.parsePresetOutcome({ name: "quality", applied: false, steps: null, cfg: null, loras: [], notes: [] });
  check(
    "an unapplied record says the recipe contributed nothing",
    notApplied !== null && lib.presetRows(notApplied).length === 1 && /contributed nothing/.test(lib.presetRows(notApplied)[0].text),
    show(notApplied && lib.presetRows(notApplied))
  );
  check(
    "a nameless record is not a record",
    lib.parsePresetOutcome({ applied: true, steps: 4 }) === null && lib.parsePresetOutcome("fast") === null
  );

  // The two sentences the "kept" rows are parsed out of are `expand_preset`'s, so they are pinned where they live.
  const presetsPy = readSrc(path.join(root, "backend", "app", "engine", "studio_presets.py"));
  check(
    "expand_preset still writes the 'kept (request had its own)' sentences the rows are read from",
    /steps \{job\.get\('steps'\)\} kept \(request had its own\)/.test(presetsPy) &&
      /cfg \{job\.get\('cfg'\)\} kept \(request had its own\)/.test(presetsPy)
  );
  check(
    "the recipe table still lists the pair high-noise first (the attach order the record is judged on)",
    /wan2\.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022\.safetensors[\s\S]{0,400}?wan2\.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022\.safetensors/.test(presetsPy)
  );

  // The wiring, end to end: the terminal event the browser receives -> the store's outcome -> the shot's field.
  const store = lib.useZethusStore.getState();
  store.recordJobOutcome({ job_id: "probe-z247", event: "job_completed", result: recipeJob.result });
  const outcomePreset = lib.useZethusStore.getState().jobOutcome?.preset ?? null;
  check(
    "the store lifts result.preset onto the job outcome",
    outcomePreset !== null && outcomePreset.steps === 4 && outcomePreset.loras.length === 2,
    show(outcomePreset)
  );
  const stageSrc = readSrc(path.join(frontend, "src", "components", "stage", "Stage.tsx"));
  check(
    "the shot's receipt draws it from the shot, and opens for a shot whose only detail is the preset",
    /preset=\{activeItem\.preset \?\? null\}/.test(stageSrc) &&
      /data-shot-preset=\{preset\.name\}/.test(stageSrc) &&
      /preset !== null \|\| stepNote !== null/.test(stageSrc)
  );
  const appSrc = readSrc(path.join(frontend, "src", "App.tsx"));
  check(
    "the shot keeps it set outright, so a later run without a preset cannot inherit the recipe row",
    /preset: jobOutcome\.preset \?\? undefined/.test(appSrc)
  );
  const deckSrc = readSrc(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"));
  check(
    "the Mode row's promise now names a surface the app actually has (the shot's receipt)",
    /the receipt names what it applied/.test(deckSrc)
  );
}

// -----------------------------------------------------------------------------------------------------------
// K. The step history is one sample per step, or it is not a per-step figure (Z-247)
//
// Found while reading the session's receipts: `timing.step_times_s` on the legacy worker path carries a duration
// for EVERY `step_progress` event, the text-encode and VAE-decode chunks included, so the 4-step recipe job
// reports 14 samples. `convergedStepSeconds` over that array returns 3.34 s - the last VAE-decode chunk - while
// the four denoise entries are 11.47 / 6.77 / 6.33 / 5.53 s. The panel printed the first as "s/step".
// -----------------------------------------------------------------------------------------------------------
console.log("\n== a step history that is not one sample per step ==");
if (haveZ247) {
  const recipeJob = JSON.parse(fs.readFileSync(z247RecipePath, "utf8"));
  const mixed = lib.readShotTiming(recipeJob);
  check("the recipe job's timing is still read (it has phases)", mixed !== null);
  if (mixed !== null) {
    check(
      "the declared step count is the job's own 4, and the history is 14 samples",
      mixed.stepCount === 4 && mixed.stepSamples === 14,
      show({ stepCount: mixed.stepCount, stepSamples: mixed.stepSamples })
    );
    check(
      "no per-step figure is claimed from a history that is not one sample per step",
      mixed.stepSeconds === null && mixed.stepSource === null,
      show({ stepSeconds: mixed.stepSeconds, stepSource: mixed.stepSource })
    );
    check("no step row is drawn", lib.stepReadout(mixed) === null, show(lib.stepReadout(mixed)));
    const note = lib.stepHistoryNote(mixed);
    check(
      "the receipt says why instead of leaving a silent gap",
      note !== null && /14 step samples for a 4-step run/.test(note),
      String(note)
    );
    // What the old read printed, and what the four denoise samples actually say: the guard is worth its line.
    const samples = recipeJob.timing.step_times_s.filter((v) => typeof v === "number");
    const oldFigure = lib.convergedStepSeconds(samples);
    const denoise = recipeJob.timing.step_times_s.slice(7, 11);
    const trueFigure = lib.convergedStepSeconds([denoise[0], ...denoise.slice(1)]);
    check(
      "the figure the old read printed was a VAE-decode chunk, ~47% under the denoise steps",
      Math.abs(oldFigure - 3.34) < 0.01 && trueFigure > 6 && oldFigure < trueFigure * 0.55,
      `old ${oldFigure} vs denoise ${show(denoise)} -> ${trueFigure}`
    );
  }
  // The control leg is the same shape (18 samples for 12 steps), so the guard is not a one-receipt coincidence.
  const controlMixed = lib.readShotTiming(JSON.parse(fs.readFileSync(z247ControlPath, "utf8")));
  check(
    "the control leg (18 samples, 12 steps) is refused the same way",
    controlMixed !== null && controlMixed.stepSamples === 18 && controlMixed.stepSeconds === null,
    show(controlMixed && { samples: controlMixed.stepSamples, stepSeconds: controlMixed.stepSeconds })
  );
}
// The two histories that ARE one sample per step must keep their figure: the guard may not cost the H3 path.
if (timing !== null) {
  check(
    "the Phase 2 exit receipt (11 samples, 11 steps) still reads a converged step",
    timing.stepSamples === 11 && timing.stepSeconds !== null && timing.stepSource === "converged",
    show({ samples: timing.stepSamples, stepSeconds: timing.stepSeconds })
  );
  check("and it draws no explanation", lib.stepHistoryNote(timing) === null, String(lib.stepHistoryNote(timing)));
}
const ltxReceiptPath = path.join(receiptDir, "20261031-115407_z241_release_r1_pass.json");
if (fs.existsSync(ltxReceiptPath)) {
  const ltxTiming = lib.readShotTiming(JSON.parse(fs.readFileSync(ltxReceiptPath, "utf8")));
  check(
    "an ltx25 receipt (11 samples for 11 steps, the rest null) still reads a converged step",
    ltxTiming !== null && ltxTiming.stepSamples === 11 && ltxTiming.stepSeconds !== null,
    show(ltxTiming && { samples: ltxTiming.stepSamples, stepSeconds: ltxTiming.stepSeconds })
  );
}
// The live path: only diffusion steps may enter the history. The encode chunks carry their own status, and a
// packet that names none is a diffusion step (worker.py:494 sends no status).
{
  const live = lib.useZethusStore.getState();
  live.ingestPacket({ event: "step_progress", job_id: "probe-live", status: "loading", step: 1, total_steps: 7, step_time_s: 0.59 });
  live.ingestPacket({ event: "step_progress", job_id: "probe-live", status: "denoising", step: 1, total_steps: 4, step_time_s: 11.47 });
  live.ingestPacket({ event: "step_progress", job_id: "probe-live", status: "decoding_vae", step: 1, total_steps: 3, step_time_s: 3.34 });
  const liveTimes = lib.useZethusStore.getState().stepTimes;
  check(
    "the live history keeps the diffusion step and drops the encode and decode chunks",
    liveTimes.length === 1 && liveTimes[0] === 11.47,
    show(liveTimes)
  );
}

// --------------------------------------------------------------------------------------------- L. geometry (Z-272)
// The gateway rounds a requested size up to the core's family grid before the pre-stage runs. The Studio's size
// table is on the 32 grid, so some of its presets are served at a size the panel never names. This section reads
// the multiples out of `engine_bridge.py` and the presets out of the Studio's own table, and derives which ones
// move - it does not restate a ticket's count.
{
  const snapMatch = /CORE_SIZE_SNAP\s*=\s*\{([\s\S]*?)\}/.exec(bridgeSrc);
  const multiples = {};
  if (snapMatch) {
    for (const m of snapMatch[1].matchAll(/"([a-z0-9_]+)"\s*:\s*(\d+)/g)) multiples[m[1]] = Number(m[2]);
  }
  check(
    "CORE_SIZE_SNAP names both core families' grids (LTX 64, H3 32)",
    multiples.ltx25_distilled === 64 &&
      multiples.ltx25_uncensored === 64 &&
      multiples.h3_fl2va === 32 &&
      multiples.h3_fasth3_omni === 32,
    show(multiples)
  );
  // The law itself, pinned as source: each side rounded up, and `snapped` set only on a difference.
  check(
    "core_geometry rounds each side UP to the multiple",
    /served_w\s*=\s*\(\(width \+ multiple - 1\) \/\/ multiple\) \* multiple/.test(bridgeSrc) &&
      /served_h\s*=\s*\(\(height \+ multiple - 1\) \/\/ multiple\) \* multiple/.test(bridgeSrc),
    "the round-up formula moved in engine_bridge.py"
  );
  check(
    "and marks snapped only when the served pair differs from the requested one",
    /if \(served_w, served_h\) != \(width, height\):/.test(bridgeSrc),
    "the snapped condition moved in engine_bridge.py"
  );
  // The Studio's own size table - the chips the user picks, not a second copy of the core's rule.
  const canvasSrc = readSrc(path.join(frontend, "src", "types", "canvas.ts"));
  const presets = [...canvasSrc.matchAll(/\{\s*label:\s*'([^']+)',\s*width:\s*(\d+),\s*height:\s*(\d+)/g)].map((m) => ({
    label: m[1],
    width: Number(m[2]),
    height: Number(m[3]),
  }));
  check("the Studio's size table was found and has five presets", presets.length === 5, show(presets));
  const serve = (size, multiple) => ({
    width: Math.ceil(size.width / multiple) * multiple,
    height: Math.ceil(size.height / multiple) * multiple,
  });
  const moved = (multiple) =>
    presets.filter((p) => {
      const s = serve(p, multiple);
      return s.width !== p.width || s.height !== p.height;
    });
  const ltxMoved = moved(64);
  const h3Moved = moved(32);
  check(
    "three of the five presets move on an LTX family (16:9, 9:16, 2.39:1)",
    ltxMoved.length === 3 &&
      ltxMoved.map((p) => p.label).join(",") === "16:9,9:16,2.39:1",
    show(ltxMoved.map((p) => p.label))
  );
  check(
    "and the 16:9 preset is served as 832x512, not the 832x480 the chip reads",
    (() => {
      const s = serve(presets.find((p) => p.label === "16:9"), 64);
      return s.width === 832 && s.height === 512;
    })(),
    show(serve(presets.find((p) => p.label === "16:9"), 64))
  );
  check(
    "no H3 preset moves - that family's grid is the table's own",
    h3Moved.length === 0,
    show(h3Moved.map((p) => p.label))
  );

  // The reader. A real snapped record says both sizes and the grid; a non-snapped one says nothing at all.
  const snappedRecord = { requested: "832x480", served: "832x512", multiple: 64, snapped: true };
  const parsed = lib.parseCoreGeometry(snappedRecord);
  check(
    "a snapped record is read with both sizes and the grid",
    parsed !== null &&
      parsed.requested === "832x480" &&
      parsed.served === "832x512" &&
      parsed.multiple === 64 &&
      parsed.snapped === true,
    show(parsed)
  );
  check(
    "and its note names what was asked, what was served and the rule",
    lib.geometryNote(parsed) ===
      "Asked for 832 × 480, served 832 × 512: the 64 px core grid rounds each side up.",
    String(lib.geometryNote(parsed))
  );
  const onGrid = lib.parseCoreGeometry({ requested: "640x640", served: "640x640", multiple: 64, snapped: false });
  check(
    "an on-grid record draws no line - there is nothing to report",
    onGrid !== null && onGrid.snapped === false && lib.geometryNote(onGrid) === null,
    String(onGrid && lib.geometryNote(onGrid))
  );
  check(
    "a record claiming a snap while naming one size twice draws no line either",
    (() => {
      const liar = lib.parseCoreGeometry({ requested: "832x512", served: "832x512", multiple: 64, snapped: true });
      return liar !== null && liar.snapped === false && lib.geometryNote(liar) === null;
    })(),
    "the flag was trusted without the difference"
  );
  // A worker-route job carries `geometry: null` on purpose and a pre-Z-272 job carries nothing: neither is a snap,
  // and neither is "unchanged" - the receipt stays silent rather than echoing the request back as a measurement.
  check(
    "no record and a null record both read as nothing (never as unchanged)",
    lib.parseCoreGeometry(null) === null &&
      lib.parseCoreGeometry(undefined) === null &&
      lib.parseCoreGeometry({}) === null &&
      lib.parseCoreGeometry({ served: "" }) === null,
    "an empty record produced a geometry"
  );
  check("a record with no grid still reads, without inventing one", (() => {
    const g = lib.parseCoreGeometry({ requested: "832x480", served: "832x512", snapped: true });
    return g !== null && g.multiple === null && /core grid rounds each side up/.test(lib.geometryNote(g));
  })());
  // The wire: the dispatch stamps it on the result and the store reads it from there.
  check(
    "the dispatch stamps the record on the result",
    /result\["geometry"\] = job\.get\("_geometry"\)/.test(bridgeSrc),
    "stamp_geometry_record moved in engine_bridge.py"
  );
  check(
    "the store reads it the way it reads every result-borne field",
    /parseCoreGeometry\(raw\.geometry \?\? result\.geometry\)/.test(readSrc(path.join(frontend, "src", "store", "useZethusStore.ts"))),
    "the store stopped reading result.geometry"
  );
  check(
    "the receipt renders it and the shot keeps it",
    /data-shot-geometry=\{geometry\.served\}/.test(stageSrc) && /geometry=\{activeItem\.geometry \?\? null\}/.test(stageSrc),
    "the receipt line or its wiring moved in Stage.tsx"
  );
}

console.log(`\n${failures === 0 ? "PASS" : "FAIL"}  probe_attention_telemetry_ui: ${failures} failure${failures === 1 ? "" : "s"}`);process.exit(failures === 0 ? 0 : 1);
