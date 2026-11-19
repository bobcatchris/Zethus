// CPU-only probe for the three-panel studio shell (BOARD Z-040):
//   frontend/src/lib/shellLayout.ts      where the sidebar and the inspector go at a window width
//   frontend/src/store/useShellStore.ts  what the user chose, the open drawer, the width; what is kept in the browser
//   frontend/src/lib/precision.ts        the BF16 / FP8 / INT8 / W4A8 / NVFP4-HQ badges of a checkpoint's model line
//   frontend/src/lib/stageView.ts        zoom and pan of a still on the stage
//   frontend/src/lib/projectList.ts      the rows of the sidebar's project list
// Nothing here draws: the panels, the drawers, the sheet and the zoom controls need a browser and are checked in
// the real UI (outputs/receipts/ui/z040_*.png).
//
//   node tools/ops/probe_shell.mjs
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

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

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);
const same = (a, b) => show(a) === show(b);
const near = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    map,
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => void map.set(key, String(value)),
    removeItem: (key) => void map.delete(key),
  };
}

// one bundle file per process, so probes running side by side (the mutation runner) never share one
const out = path.join(tempDir, `shellProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

// A fresh copy of the modules, with the browser's globals as the scenario sets them (a window of a given width, a storage).
async function load({ storage = makeStorage(), innerWidth } = {}) {
  globalThis.localStorage = storage;
  if (innerWidth === undefined) delete globalThis.window;
  else globalThis.window = { innerWidth };
  await esbuild.build({
    stdin: {
      contents: [
        'export * from "@/lib/shellLayout";',
        'export * from "@/lib/stageView";',
        'export * from "@/lib/precision";',
        'export * from "@/lib/projectList";',
        'export { relativeAge } from "@/lib/sessions";',
        'export { toContent } from "@/lib/maskView";',
        'export { useShellStore } from "@/store/useShellStore";',
      ].join("\n"),
      resolveDir: path.join(frontend, "src"),
      loader: "ts",
    },
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": path.join(frontend, "src") },
    // packages are looked up in the real frontend even when the sources are a copy (the mutation runner)
    nodePaths: [path.join(root, "frontend", "node_modules")],
    outfile: out,
    logLevel: "silent",
  });
  const loaded = await import(pathToFileURL(out).href + `?t=${Date.now()}${Math.random()}`);
  await sleep(250);
  return loaded;
}

const base = await load();
const {
  SIDEBAR_WIDTH, INSPECTOR_WIDTH, SIDEBAR_DOCK_MIN, INSPECTOR_DOCK_MIN, PHONE_MAX, FALLBACK_WIDTH,
  canDock, shellMode, toggleKind, nextDrawer, drawerAfterResize,
  STAGE_MAX_ZOOM, STAGE_ZOOM_STEP, STAGE_DOUBLE_CLICK_ZOOM,
  restView, isZoomed, actualScale, zoomPercent, stepZoom, zoomBy, zoomToActual, toggleZoom, dragView, pinchStage, keepView,
  PRECISIONS, precisionOf, precisionBadges, PRECISION_MEANING, PRECISION_NOTE,
  shotCount, thumbOf, projectRows, relativeAge, toContent,
} = base;

// -- 1. the numbers -------------------------------------------------------------------------------------------
console.log("\n# the numbers");
check("sidebar 240 px, inspector 340 px", SIDEBAR_WIDTH === 240 && INSPECTOR_WIDTH === 340);
check("the sidebar docks from 1200 px, the inspector from 900 px, a phone is 640 px or less", SIDEBAR_DOCK_MIN === 1200 && INSPECTOR_DOCK_MIN === 900 && PHONE_MAX === 640);
check("an unmeasurable window counts as 1440 px", FALLBACK_WIDTH === 1440);
check("the stage zooms 12x deep, 1.25x a step, 2.5x on a double click", STAGE_MAX_ZOOM === 12 && STAGE_ZOOM_STEP === 1.25 && STAGE_DOUBLE_CLICK_ZOOM === 2.5);

// -- 2. can a panel dock ----------------------------------------------------------------------------------------
console.log("\n# canDock");
check("sidebar: 1199 no, 1200 yes", canDock("sidebar", 1199) === false && canDock("sidebar", 1200) === true);
check("inspector: 899 no, 900 yes", canDock("inspector", 899) === false && canDock("inspector", 900) === true);
check("the sidebar does not dock where the inspector does (1000)", canDock("sidebar", 1000) === false && canDock("inspector", 1000) === true);
check("wide windows dock both", canDock("sidebar", 2560) === true && canDock("inspector", 2560) === true);
check("a phone docks neither", canDock("sidebar", 390) === false && canDock("inspector", 390) === false);
check("a width that is not a number counts as 1440 (both dock)", [NaN, 0, -5, Infinity, undefined].every((w) => canDock("sidebar", w) === true && canDock("inspector", w) === true));

// -- 3. the mode ----------------------------------------------------------------------------------------------------
console.log("\n# shellMode");
const mode = (width, sidebarOpen = true, inspectorOpen = true, drawer = null) => shellMode({ width, sidebarOpen, inspectorOpen, drawer });
check("1440, both open: both docked", same(mode(1440), { sidebar: "docked", inspector: "docked", phone: false, sheet: false }), show(mode(1440)));
check("1440, sidebar collapsed: hidden and docked", mode(1440, false).sidebar === "hidden" && mode(1440, false).inspector === "docked");
check("1440, inspector collapsed: docked and hidden", mode(1440, true, false).sidebar === "docked" && mode(1440, true, false).inspector === "hidden");
check("1440, both collapsed: both hidden", mode(1440, false, false).sidebar === "hidden" && mode(1440, false, false).inspector === "hidden");
check("1200: the sidebar still docks; 1199: it does not, whatever was chosen", mode(1200).sidebar === "docked" && mode(1199).sidebar === "hidden");
check("900: the inspector still docks; 899: it does not, whatever was chosen", mode(900).inspector === "docked" && mode(899).inspector === "hidden");
check("1100: sidebar hidden (a drawer on demand), inspector docked", mode(1100).sidebar === "hidden" && mode(1100).inspector === "docked");
check("1100, sidebar drawer open: it is a drawer", mode(1100, true, true, "sidebar").sidebar === "drawer");
check("a drawer set for a panel that can dock is ignored (1440, drawer sidebar)", mode(1440, true, true, "sidebar").sidebar === "docked" && mode(1440, false, true, "sidebar").sidebar === "hidden");
check("800, inspector drawer open: a drawer, not a sheet", mode(800, true, true, "inspector").inspector === "drawer" && mode(800, true, true, "inspector").sheet === false);
check("800, nothing open: both hidden", mode(800).sidebar === "hidden" && mode(800).inspector === "hidden");
check("a drawer is the one it names: the inspector drawer leaves the sidebar hidden", mode(800, true, true, "inspector").sidebar === "hidden" && mode(800, true, true, "sidebar").inspector === "hidden");
check("640 is a phone, 641 is not", mode(640).phone === true && mode(641).phone === false);
check("640, inspector drawer: a bottom sheet", mode(640, true, true, "inspector").sheet === true);
check("641, inspector drawer: not a sheet", mode(641, true, true, "inspector").sheet === false);
check("a phone with the sidebar drawer open: no sheet", mode(390, true, true, "sidebar").sheet === false && mode(390, true, true, "sidebar").sidebar === "drawer");
check("390, nothing open: both hidden", mode(390).sidebar === "hidden" && mode(390).inspector === "hidden");
check("an unmeasurable width reads as 1440", same(mode(NaN), mode(1440)) && same(mode(0), mode(1440)) && same(mode(-10), mode(1440)));
// every combination, against a plain restatement of the table
{
  const oracle = (width, sidebarOpen, inspectorOpen, drawer) => {
    const w = Number.isFinite(width) && width > 0 ? width : 1440;
    const part = (docks, open, name) => (docks ? (open ? "docked" : "hidden") : drawer === name ? "drawer" : "hidden");
    const sidebar = part(w >= 1200, sidebarOpen, "sidebar");
    const inspector = part(w >= 900, inspectorOpen, "inspector");
    const phone = w <= 640;
    return { sidebar, inspector, phone, sheet: phone && inspector === "drawer" };
  };
  let bad = null;
  let count = 0;
  for (const w of [2560, 1920, 1440, 1201, 1200, 1199, 1000, 901, 900, 899, 800, 700, 641, 640, 639, 390, 320, 0, NaN])
    for (const s of [true, false])
      for (const i of [true, false])
        for (const d of [null, "sidebar", "inspector"]) {
          count += 1;
          if (!same(mode(w, s, i, d), oracle(w, s, i, d)) && bad === null) bad = [w, s, i, d, mode(w, s, i, d), oracle(w, s, i, d)];
        }
  check(`all ${count} combinations of width, choices and drawer match the table`, bad === null, show(bad));
}

// -- 4. the toggle and the drawers ---------------------------------------------------------------------------------
console.log("\n# toggle, drawer, resize");
check("the sidebar's toggle docks at 1200 and opens a drawer at 1199", toggleKind("sidebar", 1200) === "dock" && toggleKind("sidebar", 1199) === "drawer");
check("the inspector's toggle docks at 900 and opens a drawer at 899", toggleKind("inspector", 900) === "dock" && toggleKind("inspector", 899) === "drawer");
check("a toggle opens a drawer, closes it, and swaps it for the other panel's",
  nextDrawer(null, "sidebar") === "sidebar" && nextDrawer("sidebar", "sidebar") === null && nextDrawer("sidebar", "inspector") === "inspector" &&
  nextDrawer("inspector", "sidebar") === "sidebar" && nextDrawer(null, "inspector") === "inspector" && nextDrawer("inspector", "inspector") === null);
check("no drawer stays no drawer", drawerAfterResize(null, 500) === null && drawerAfterResize(null, 1500) === null);
check("a sidebar drawer is dropped once the window can dock the sidebar", drawerAfterResize("sidebar", 1200) === null && drawerAfterResize("sidebar", 1199) === "sidebar");
check("an inspector drawer is dropped once the window can dock the inspector", drawerAfterResize("inspector", 900) === null && drawerAfterResize("inspector", 899) === "inspector");
check("a sidebar drawer survives a window the inspector would dock in (900)", drawerAfterResize("sidebar", 900) === "sidebar");

// -- 5. the store ---------------------------------------------------------------------------------------------------------
console.log("\n# the shell store");
{
  const storage = makeStorage();
  const { useShellStore } = await load({ storage });
  const st = () => useShellStore.getState();
  const view = () => ({ s: st().sidebarOpen, i: st().inspectorOpen, d: st().drawer, w: st().width, g: st().galleryOpen });
  check("starts with both panels open, no drawer, 1440 px (no window), the gallery shut", same(view(), { s: true, i: true, d: null, w: 1440, g: false }), show(view()));

  st().toggle("sidebar");
  check("1440: the sidebar toggle collapses it and leaves the drawer alone", st().sidebarOpen === false && st().drawer === null && st().inspectorOpen === true);
  st().toggle("sidebar");
  check("…and expands it again", st().sidebarOpen === true);
  st().toggle("inspector");
  check("1440: the inspector toggle collapses it", st().inspectorOpen === false && st().sidebarOpen === true && st().drawer === null);
  st().toggle("inspector");
  check("…and expands it again", st().inspectorOpen === true);

  st().setWidth(1000);
  check("setWidth records the width", st().width === 1000);
  st().toggle("sidebar");
  check("1000: the sidebar toggle opens a drawer and does not touch the choice", st().drawer === "sidebar" && st().sidebarOpen === true);
  st().toggle("sidebar");
  check("…and closes it", st().drawer === null && st().sidebarOpen === true);
  st().toggle("sidebar");
  st().toggle("inspector");
  check("1000: the inspector still docks, so its toggle changes its choice and leaves the sidebar's drawer open", st().inspectorOpen === false && st().drawer === "sidebar");
  st().toggle("inspector");
  check("…and back", st().inspectorOpen === true && st().drawer === "sidebar");

  st().closeDrawer();
  check("closeDrawer closes it", st().drawer === null);
  let notified = 0;
  const unsubscribe = useShellStore.subscribe(() => void (notified += 1));
  st().closeDrawer();
  check("closeDrawer with none open changes nothing (no notification)", notified === 0);
  st().setWidth(1000);
  check("the same width again changes nothing (no notification)", notified === 0);
  for (const bad of [NaN, 0, -3, Infinity, undefined]) st().setWidth(bad);
  check("a width that is not a positive number is ignored", st().width === 1000 && notified === 0, show(view()));
  unsubscribe();

  st().open("sidebar");
  check("1000: open(sidebar) opens its drawer", st().drawer === "sidebar");
  st().close("sidebar");
  check("1000: close(sidebar) closes it", st().drawer === null);
  st().open("sidebar");
  st().close("inspector");
  check("1000: close(inspector) docks it away and leaves the sidebar's drawer", st().inspectorOpen === false && st().drawer === "sidebar");
  st().open("inspector");
  check("1000: open(inspector) docks it again and leaves the sidebar's drawer", st().inspectorOpen === true && st().drawer === "sidebar");
  st().close("sidebar");

  st().setWidth(800);
  st().open("sidebar");
  st().open("inspector");
  check("800: open(inspector) replaces the sidebar's drawer", st().drawer === "inspector");
  st().close("sidebar");
  check("800: close(sidebar) while the inspector's drawer is open leaves it", st().drawer === "inspector");
  st().toggle("sidebar");
  check("800: toggling the sidebar swaps the drawer", st().drawer === "sidebar");
  st().toggle("inspector");
  check("800: toggling the inspector swaps it back", st().drawer === "inspector");
  st().close("inspector");
  check("800: close(inspector) closes it", st().drawer === null);

  st().open("inspector");
  st().setWidth(1000);
  check("widening to 1000 drops the inspector's drawer (it docks now)", st().drawer === null && st().width === 1000);
  st().open("sidebar");
  st().setWidth(1100);
  check("widening to 1100 keeps the sidebar's drawer (it still cannot dock)", st().drawer === "sidebar");
  st().setWidth(1300);
  check("widening to 1300 drops it", st().drawer === null);

  st().setWidth(1440);
  st().close("sidebar");
  check("1440: close(sidebar) collapses the docked sidebar", st().sidebarOpen === false && st().drawer === null);
  st().open("sidebar");
  check("1440: open(sidebar) expands it", st().sidebarOpen === true);
  st().close("inspector");
  check("1440: close(inspector) collapses the docked inspector", st().inspectorOpen === false);
  st().open("inspector");
  check("1440: open(inspector) expands it", st().inspectorOpen === true && st().drawer === null);

  st().setGalleryOpen(true);
  check("the All Media window opens and shuts", st().galleryOpen === true && (st().setGalleryOpen(false), st().galleryOpen === false));

  // what reaches the browser's storage: the two choices and nothing else
  st().setWidth(800);
  st().open("inspector");
  st().setGalleryOpen(true);
  st().close("sidebar");
  await sleep(450);
  const kept = JSON.parse(storage.map.get("zethus-shell") ?? "null");
  check("only the two choices are kept, in version 1", same(kept, { state: { sidebarOpen: true, inspectorOpen: true }, version: 1 }), show(kept));
  st().setWidth(1440);
  st().toggle("sidebar");
  st().toggle("inspector");
  await sleep(300);
  const kept2 = JSON.parse(storage.map.get("zethus-shell") ?? "null");
  check("a choice made on a wide window is kept, and reaches the storage within 300 ms (a reload right after a click keeps it)", same(kept2?.state, { sidebarOpen: false, inspectorOpen: false }), show(kept2));
}

console.log("\n# reading the store back");
{
  const read = async (stored, innerWidth) => {
    const { useShellStore } = await load({ storage: makeStorage(stored === undefined ? {} : { "zethus-shell": typeof stored === "string" ? stored : JSON.stringify(stored) }), innerWidth });
    const s = useShellStore.getState();
    return { s: s.sidebarOpen, i: s.inspectorOpen, d: s.drawer, w: s.width, g: s.galleryOpen };
  };
  check("nothing stored: both open", same(await read(undefined), { s: true, i: true, d: null, w: 1440, g: false }));
  check("both collapsed last time: both collapsed", same(await read({ state: { sidebarOpen: false, inspectorOpen: false }, version: 1 }), { s: false, i: false, d: null, w: 1440, g: false }));
  check("only the sidebar collapsed", (await read({ state: { sidebarOpen: false, inspectorOpen: true }, version: 1 })).s === false && (await read({ state: { sidebarOpen: false, inspectorOpen: true }, version: 1 })).i === true);
  check("only the inspector collapsed", (await read({ state: { sidebarOpen: true, inspectorOpen: false }, version: 1 })).s === true && (await read({ state: { sidebarOpen: true, inspectorOpen: false }, version: 1 })).i === false);
  const odd = await read({ state: { sidebarOpen: "no", inspectorOpen: null }, version: 1 });
  check("a stored value that is not true or false is ignored (the default stays)", odd.s === true && odd.i === true, show(odd));
  const odd2 = await read({ state: { sidebarOpen: 0, inspectorOpen: "yes" }, version: 1 });
  check("…zero and a string as well", odd2.s === true && odd2.i === true, show(odd2));
  const extra = await read({ state: { sidebarOpen: false, inspectorOpen: true, drawer: "sidebar", width: 300, galleryOpen: true }, version: 1 });
  check("a stored drawer, width or gallery is not read back", extra.d === null && extra.w === 1440 && extra.g === false && extra.s === false, show(extra));
  const broken = await read("{ not json");
  check("stored text that is not JSON leaves the defaults", broken.s === true && broken.i === true, show(broken));
  check("the width starts at the window's", (await read(undefined, 1000)).w === 1000 && (await read(undefined, 390)).w === 390);
  check("a window that reports no width starts at 1440", (await read(undefined, 0)).w === 1440);
}

// -- 6. the precision badges ------------------------------------------------------------------------------------------
console.log("\n# precision badges");
const model = (id, family, quant, over = {}) => ({
  model_id: id, file: `${id}.safetensors`, relative_path: `${family}/${id}.safetensors`, family, quant, size_gb: 10,
  kind: "video", runnable: true, role: "checkpoint", ...over,
});
const wan = model("wan_bf16", "wan_2_2", "bf16");
const eros = model("h3_eros", "minimax_h3", "NVFP4-HQ");
const fl2va = model("h3_fl2va", "minimax_h3", "int8_convrot");
const qwen = model("qwen_int8", "qwen_2_1", "int8_convrot", { kind: "image" });
const qwenTurbo = model("qwen_turbo", "qwen_2_1", "int8_convrot", { kind: "image" });
const gguf = model("ltx_q6", "ltx_video", "Q6_K", { relative_path: "ltx_video/ltx_q6.gguf" });
const ltxBf16 = model("ltx_bf16", "ltx_video", "bf16", { relative_path: "ltx_video/ltx_bf16.safetensors" });
const catalogue = [wan, eros, fl2va, qwen, qwenTurbo, gguf, ltxBf16];
const states = (r) => r.badges.map((b) => `${b.precision}:${b.state}${b.model ? "=" + b.model.model_id : ""}`);

check("the five badges, in order", same([...PRECISIONS], ["BF16", "FP8", "INT8", "W4A8", "NVFP4-HQ"]));
check("bf16 in any case is BF16", precisionOf("bf16") === "BF16" && precisionOf("BF16") === "BF16" && precisionOf("  bf16  ") === "BF16");
check("fp8 and its variants are FP8", precisionOf("fp8") === "FP8" && precisionOf("FP8mixed") === "FP8" && precisionOf("fp8_e4m3") === "FP8");
check("int8 and int8_convrot are INT8", precisionOf("int8") === "INT8" && precisionOf("int8_convrot") === "INT8" && precisionOf("INT8_ConvRot") === "INT8");
check("NVFP4-HQ and nvfp4 are NVFP4-HQ", precisionOf("NVFP4-HQ") === "NVFP4-HQ" && precisionOf("nvfp4") === "NVFP4-HQ");
check("W4A8 in any case is W4A8, and is not read as BF16 or INT8", precisionOf("W4A8") === "W4A8" && precisionOf("w4a8") === "W4A8" && precisionOf("w4a8_mixed") === "W4A8" && precisionOf("  W4A8 ") === "W4A8");
check("a GGUF quant, an unknown format, nothing: no badge", precisionOf("Q6_K") === null && precisionOf("Q8_0") === null && precisionOf("fp16") === null && precisionOf("bf16x") === null && precisionOf("int4") === null && precisionOf("") === null && precisionOf(null) === null && precisionOf(undefined) === null);

const onEros = precisionBadges(catalogue, eros);
check("Eros picked: NVFP4-HQ is active, INT8 switches to the FL2VA checkpoint, BF16 and FP8 are absent",
  same(states(onEros), ["BF16:absent", "FP8:absent", "INT8:available=h3_fl2va", "W4A8:absent", "NVFP4-HQ:active=h3_eros"]), show(states(onEros)));
const onFl2va = precisionBadges(catalogue, fl2va);
check("FL2VA picked: INT8 is active, NVFP4-HQ switches to Eros",
  same(states(onFl2va), ["BF16:absent", "FP8:absent", "INT8:active=h3_fl2va", "W4A8:absent", "NVFP4-HQ:available=h3_eros"]), show(states(onFl2va)));
check("Wan 2.2 alone: BF16 active, the others absent", same(states(precisionBadges(catalogue, wan)), ["BF16:active=wan_bf16", "FP8:absent", "INT8:absent", "W4A8:absent", "NVFP4-HQ:absent"]));
const onQwen = precisionBadges(catalogue, qwen);
check("an image checkpoint is not offered the video checkpoints' precisions (the H3 INT8 is not its sibling)",
  same(states(onQwen), ["BF16:absent", "FP8:absent", "INT8:active=qwen_int8", "W4A8:absent", "NVFP4-HQ:absent"]), show(states(onQwen)));
check("the active badge is the picked checkpoint itself, not a twin of the same precision", onQwen.badges[2].model === qwen && precisionBadges(catalogue, qwenTurbo).badges[2].model === qwenTurbo);
const onGguf = precisionBadges(catalogue, gguf);
check("a GGUF checkpoint: no active badge, its own format is named, BF16 of the family is offered",
  same(states(onGguf), ["BF16:available=ltx_bf16", "FP8:absent", "INT8:absent", "W4A8:absent", "NVFP4-HQ:absent"]) && onGguf.other === "Q6_K", show([states(onGguf), onGguf.other]));
check("a checkpoint in one of the five precisions has no `other`", onEros.other === null && onFl2va.other === null && precisionBadges(catalogue, wan).other === null);
const none = precisionBadges(catalogue, null);
check("nothing picked: every badge absent, no other", same(states(none), ["BF16:absent", "FP8:absent", "INT8:absent", "W4A8:absent", "NVFP4-HQ:absent"]) && none.other === null);
const raw = model("h3_raw", "minimax_h3", "bf16", { role: "raw" });
const notRunnable = model("h3_stub", "minimax_h3", "bf16", { runnable: false });
check("a raw file or a checkpoint with no pipeline is not offered", same(states(precisionBadges([eros, raw, notRunnable], eros)), ["BF16:absent", "FP8:absent", "INT8:absent", "W4A8:absent", "NVFP4-HQ:active=h3_eros"]));
const intA = model("h3_int8_a", "minimax_h3", "int8_convrot");
const intB = model("h3_int8_b", "minimax_h3", "int8");
check("two checkpoints of one precision: the first in the catalogue is the one offered", precisionBadges([eros, intA, intB], eros).badges[2].model === intA && precisionBadges([eros, intB, intA], eros).badges[2].model === intB);
const famVideo = model("fam_video", "wan_2_2", "bf16");
const famImage = model("fam_image", "wan_2_2", "int8_convrot", { kind: "image" });
check("a checkpoint of the same family but another kind is not a sibling",
  same(states(precisionBadges([famVideo, famImage], famVideo)), ["BF16:active=fam_video", "FP8:absent", "INT8:absent", "W4A8:absent", "NVFP4-HQ:absent"]) &&
  same(states(precisionBadges([famVideo, famImage], famImage)), ["BF16:absent", "FP8:absent", "INT8:active=fam_image", "W4A8:absent", "NVFP4-HQ:absent"]));
check("a catalogue that lacks the picked checkpoint still shows it active", same(states(precisionBadges([wan], eros)), ["BF16:absent", "FP8:absent", "INT8:absent", "W4A8:absent", "NVFP4-HQ:active=h3_eros"]));
check("a checkpoint with no kind is a video checkpoint; one of the other family is not a sibling",
  same(states(precisionBadges([model("a", "wan_2_1", "bf16", { kind: null }), model("b", "wan_2_1", "int8", { kind: null }), wan], model("a", "wan_2_1", "bf16", { kind: null }))), ["BF16:active=a", "FP8:absent", "INT8:available=b", "W4A8:absent", "NVFP4-HQ:absent"]));

// The catalogue as the gateway publishes it now (owner msg-54, 2026-11-09): the three W4A8 exports carry the quant tag W4A8 (they used to read bf16, so the page lit BF16 on
// a 4-bit model) and every checkpoint names its engine family. A badge only switches inside one model line: the FastH3 and Ref2VA files are other models than FL2VA although
// all of them sit under the display family "MiniMax H3", and Eros is FL2VA's NVFP4-HQ checkpoint.
{
  const h3 = (id, engine, quant) => model(id, "minimax_h3", quant, { engine_family: engine });
  const eros4 = h3("10Eros_Max_H3_FL2VA-NVFP4-HQ", "h3_eros", "NVFP4-HQ");
  const omni8 = h3("FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot", "h3_fasth3_omni", "int8_convrot");
  const omni4 = h3("FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed", "h3_fasth3_omni_w4a8", "W4A8");
  const fl8 = h3("MiniMax-H3-FL2VA_int8_convrot", "h3_fl2va", "int8_convrot");
  const ref8 = h3("minimax_h3_ref2va_pruned_int8_convrot", "h3_ref2va", "int8_convrot");
  const fl4 = h3("minimax_h3_fl2va_pruned_w4a8_mixed", "h3_fl2va_w4a8", "W4A8");
  const ref4 = h3("minimax_h3_ref2va_pruned_w4a8_mixed", "h3_ref2va_w4a8", "W4A8");
  const real = [eros4, omni8, omni4, fl8, ref8, fl4, ref4];            // the gateway's own order: FastH3 files sort before FL2VA's
  const onFl4 = precisionBadges(real, fl4);
  check("FL2VA W4A8 picked: W4A8 is lit (not BF16), INT8 and NVFP4-HQ switch to FL2VA's own 8-bit file and to Eros",
    same(states(onFl4), ["BF16:absent", "FP8:absent", "INT8:available=MiniMax-H3-FL2VA_int8_convrot", "W4A8:active=minimax_h3_fl2va_pruned_w4a8_mixed", "NVFP4-HQ:available=10Eros_Max_H3_FL2VA-NVFP4-HQ"]), show(states(onFl4)));
  const onOmni4 = precisionBadges(real, omni4);
  check("FastH3 W4A8 picked: INT8 is FastH3's own 8-bit file, and nothing of FL2VA is offered",
    same(states(onOmni4), ["BF16:absent", "FP8:absent", "INT8:available=FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot", "W4A8:active=FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed", "NVFP4-HQ:absent"]), show(states(onOmni4)));
  const onRef4 = precisionBadges(real, ref4);
  check("Ref2VA W4A8 picked: INT8 is Ref2VA's own 8-bit file",
    same(states(onRef4), ["BF16:absent", "FP8:absent", "INT8:available=minimax_h3_ref2va_pruned_int8_convrot", "W4A8:active=minimax_h3_ref2va_pruned_w4a8_mixed", "NVFP4-HQ:absent"]), show(states(onRef4)));
  const onEros4 = precisionBadges(real, eros4);
  check("Eros picked: W4A8 switches to FL2VA's own W4A8 file, not to FastH3's or Ref2VA's, which sort earlier or later in the list",
    same(states(onEros4), ["BF16:absent", "FP8:absent", "INT8:available=MiniMax-H3-FL2VA_int8_convrot", "W4A8:available=minimax_h3_fl2va_pruned_w4a8_mixed", "NVFP4-HQ:active=10Eros_Max_H3_FL2VA-NVFP4-HQ"]), show(states(onEros4)));
  const onFl8 = precisionBadges(real, fl8);
  check("FL2VA 8-bit picked: W4A8 switches to FL2VA's W4A8 file (the FastH3 one is first in the list and is not its sibling)",
    onFl8.badges[3].model === fl4 && onFl8.badges[4].model === eros4, show(states(onFl8)));
  check("a W4A8 checkpoint lights W4A8 only: no BF16 lit, no `other`", onFl4.badges[0].state === "absent" && onFl4.other === null && onOmni4.other === null && onRef4.other === null);
  // two LTX models share the display family but are different models: the uncensored GGUF is not offered the distilled model's INT8
  const ltxDistilled = model("ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "ltx_video", "int8_convrot", { engine_family: "ltx25_distilled", relative_path: "ltx_video/ltx_2_5/a.safetensors" });
  const ltxUncensored = model("ltx25_uncensored_v1.1-Q6_K", "ltx_video", "Q6_K", { engine_family: "ltx25_uncensored", relative_path: "ltx_video/ltx_2_5/b.gguf" });
  const onUnc = precisionBadges([ltxDistilled, ltxUncensored], ltxUncensored);
  check("LTX uncensored (Q6_K) is not offered the distilled model's INT8: another model, not another precision of this one",
    same(states(onUnc), ["BF16:absent", "FP8:absent", "INT8:absent", "W4A8:absent", "NVFP4-HQ:absent"]) && onUnc.other === "Q6_K", show(states(onUnc)));
  check("every badge has a plain-words meaning, and the note says the row is about the weights", PRECISIONS.every((p) => typeof PRECISION_MEANING[p] === "string" && PRECISION_MEANING[p].length > 10)
    && /weights/.test(PRECISION_NOTE) && /not the attention cache/.test(PRECISION_NOTE));
}

// -- 7. zoom and pan ----------------------------------------------------------------------------------------------------
console.log("\n# stage zoom and pan");
{
  const vp = { width: 1000, height: 600 };
  const box = { width: 800, height: 450 };
  const rest = restView(vp, box);
  check("the rest view is the fitted picture, centred", same(rest, { scale: 1, x: 100, y: 75 }), show(rest));
  check("a picture as big as the frame sits at the corner", same(restView({ width: 800, height: 450 }, box), { scale: 1, x: 0, y: 0 }));
  check("fitted is not zoomed; a hair above is still fitted; a step above is zoomed", isZoomed(rest) === false && isZoomed({ ...rest, scale: 1.0005 }) === false && isZoomed({ ...rest, scale: 1.001 }) === false && isZoomed({ ...rest, scale: 1.0011 }) === true && isZoomed({ ...rest, scale: 2 }) === true);

  check("one to one needs the picture's own width", actualScale(box, { width: 1600, height: 900 }) === 2 && actualScale(box, null) === null);
  check("…and a width to compare with", actualScale({ width: 0, height: 0 }, { width: 1600, height: 900 }) === null && actualScale(box, { width: 0, height: 0 }) === null && actualScale(box, { width: NaN, height: 1 }) === null && actualScale({ width: NaN, height: 1 }, { width: 100, height: 1 }) === null);
  check("a picture smaller than its box has an actual scale below 1", near(actualScale(box, { width: 400, height: 225 }), 0.5));
  const nat = { width: 1600, height: 900 };
  check("the percentage is of the picture's own pixels: fitted 50%, scale 2 is 100%, 4 is 200%", zoomPercent(rest, box, nat) === 50 && zoomPercent({ ...rest, scale: 2 }, box, nat) === 100 && zoomPercent({ ...rest, scale: 4 }, box, nat) === 200);
  check("the percentage rounds to the nearest whole number", zoomPercent({ ...rest, scale: 1.25 }, box, nat) === 63 && zoomPercent({ ...rest, scale: 1.2 }, box, nat) === 60 && zoomPercent({ ...rest, scale: 1.224 }, box, nat) === 61 && zoomPercent({ ...rest, scale: 1.236 }, box, nat) === 62);
  check("no percentage without the picture's size", zoomPercent(rest, box, null) === null);

  const in1 = stepZoom(rest, 1, vp, box);
  check("a step in is 1.25x about the middle", same(in1, { scale: 1.25, x: 0, y: 18.75 }), show(in1));
  check("a step out from fitted stays fitted", same(stepZoom(rest, -1, vp, box), rest));
  const in2 = stepZoom(in1, 1, vp, box);
  check("two steps in are 1.5625x", near(in2.scale, 1.5625));
  check("…both about the middle of the frame", near(in2.x, -125) && near(in2.y, -51.5625), show(in2));
  check("a step out undoes a step in", near(stepZoom(in1, -1, vp, box).scale, 1) && near(stepZoom(in2, -1, vp, box).scale, 1.25));
  let deep = rest;
  for (let n = 0; n < 30; n += 1) deep = stepZoom(deep, 1, vp, box);
  check("steps in stop at 12x", deep.scale === 12, show(deep));
  let back = deep;
  for (let n = 0; n < 40; n += 1) back = stepZoom(back, -1, vp, box);
  check("steps out stop at fitted", back.scale === 1 && same(back, rest), show(back));

  const z = zoomBy(rest, 2, { x: 200, y: 150 }, vp, box);
  check("zooming at a point keeps the picture point under it", same(z, { scale: 2, x: 0, y: 0 }) && same(toContent(z, 200, 150), toContent(rest, 200, 150)), show(z));
  check("zoom by 1 changes nothing", same(zoomBy(rest, 1, { x: 10, y: 10 }, vp, box), rest));
  check("a factor that is not positive is ignored", same(zoomBy(rest, 0, { x: 10, y: 10 }, vp, box), rest) && same(zoomBy(rest, -2, { x: 10, y: 10 }, vp, box), rest) && same(zoomBy(rest, NaN, { x: 10, y: 10 }, vp, box), rest));
  check("zoom stops at 12x", zoomBy(rest, 100, { x: 500, y: 300 }, vp, box).scale === 12);
  check("zoom out stops at fitted", same(zoomBy(z, 0.01, { x: 500, y: 300 }, vp, box), rest));

  const oneToOne = zoomToActual(rest, vp, box, nat);
  check("one to one for a picture twice its box is scale 2", same(oneToOne, { scale: 2, x: -300, y: -150 }), show(oneToOne));
  check("a picture smaller than its box stays fitted at one to one", same(zoomToActual(rest, vp, box, { width: 400, height: 225 }), rest));
  check("without the picture's size one to one is fitted", same(zoomToActual({ scale: 3, x: 0, y: 0 }, vp, box, null), rest));

  const dbl = (view, natural, anchor = { x: 200, y: 150 }) => toggleZoom(view, anchor, vp, box, natural);
  check("a double click on a fitted picture twice its box goes to one to one, at the cursor", same(dbl(rest, nat), { scale: 2, x: 0, y: 0 }), show(dbl(rest, nat)));
  check("…on one that is just its box's size goes in 2.5x", same(dbl(rest, { width: 800, height: 450 }), { scale: 2.5, x: -50, y: -37.5 }), show(dbl(rest, { width: 800, height: 450 })));
  check("…at exactly 1.2x one to one is hardly a step, so 2.5x", dbl(rest, { width: 960, height: 540 }).scale === 2.5);
  check("…just past 1.2x it is one to one", near(dbl(rest, { width: 970, height: 546 }).scale, 970 / 800));
  check("…with no size known it is 2.5x", dbl(rest, null).scale === 2.5);
  check("…from a hair above fitted it still lands on 2.5x, not 2.5x of that hair", near(dbl({ ...rest, scale: 1.0005 }, null).scale, 2.5) && near(dbl({ ...rest, scale: 1.0005 }, nat).scale, 2));
  check("a double click on a zoomed picture goes back to fit", same(dbl({ scale: 2, x: -300, y: -150 }, nat), rest) && same(dbl({ scale: 1.5, x: 0, y: 0 }, null), rest));

  const zoomed = { scale: 2, x: -300, y: -150 };
  check("dragging a fitted picture moves nothing", same(dragView(rest, 50, 50, vp, box), rest) && same(dragView({ ...rest, scale: 1.0005 }, 50, 50, vp, box), { ...rest, scale: 1.0005 }));
  check("dragging a zoomed picture moves it by the drag", same(dragView(zoomed, 100, 50, vp, box), { scale: 2, x: -200, y: -100 }));
  check("a zoomed picture can be dragged 48 px past the edge, no more", same(dragView(zoomed, 5000, 5000, vp, box), { scale: 2, x: 48, y: 48 }) && same(dragView(zoomed, -5000, -5000, vp, box), { scale: 2, x: -648, y: -348 }));

  const pinch = (x, y, distance) => ({ x, y, distance });
  check("a pinch outwards zooms about its midpoint", same(pinchStage(rest, pinch(500, 300, 100), pinch(500, 300, 200), vp, box), { scale: 2, x: -300, y: -150 }));
  check("a pinch can go no deeper than 12x", pinchStage(rest, pinch(500, 300, 1), pinch(500, 300, 100000), vp, box).scale === 12);
  check("a pinch inwards stops at fitted", same(pinchStage(zoomed, pinch(500, 300, 100), pinch(500, 300, 1), vp, box), rest));
  check("two fingers sliding together pan", same(pinchStage(zoomed, pinch(500, 300, 100), pinch(530, 320, 100), vp, box), { scale: 2, x: -270, y: -130 }));
  check("fingers with no distance between them pan too", same(pinchStage(zoomed, pinch(0, 0, 0), pinch(30, 20, 0), vp, box), { scale: 2, x: -270, y: -130 }));

  check("a fitted picture is re-centred when the frame changes", same(keepView({ scale: 1, x: 999, y: -999 }, vp, box), rest) && same(keepView({ scale: 1.0005, x: 5, y: 5 }, vp, box), rest));
  check("a zoomed one is kept where it can be seen", same(keepView({ scale: 2, x: 500, y: 500 }, vp, box), { scale: 2, x: 48, y: 48 }) && same(keepView(zoomed, vp, box), zoomed));
  check("a zoomed one stays zoomed in a smaller frame", same(keepView({ scale: 2, x: -300, y: -150 }, { width: 500, height: 300 }, box), { scale: 2, x: -300, y: -150 }) && same(keepView({ scale: 2, x: 0, y: 0 }, { width: 500, height: 300 }, box), { scale: 2, x: 0, y: 0 }));
}

// -- 8. the project list ----------------------------------------------------------------------------------------------------
console.log("\n# the project list");
{
  const shot = (id, over = {}) => ({ id, type: "image", url: `/outputs/${id}.png`, thumbnailUrl: "", prompt: `prompt ${id}`, seed: 1, aspectRatio: "16:9", status: "completed", ...over });
  check("1 shot, 0 shots, 3 shots", shotCount(1) === "1 shot" && shotCount(0) === "0 shots" && shotCount(3) === "3 shots");
  check("no shots: no picture", thumbOf([]) === null);
  check("the newest shot's thumbnail", thumbOf([shot("a", { thumbnailUrl: "/t/a.png" }), shot("b", { thumbnailUrl: "/t/b.png" })]) === "/t/b.png");
  check("a still with no thumbnail shows itself", thumbOf([shot("a")]) === "/outputs/a.png");
  check("a clip with no thumbnail has no picture: the one before is used", thumbOf([shot("a", { thumbnailUrl: "/t/a.png" }), shot("b", { type: "video", url: "/outputs/b.mp4" })]) === "/t/a.png");
  check("a failed shot has no picture: the one before is used", thumbOf([shot("a", { thumbnailUrl: "/t/a.png" }), shot("b", { thumbnailUrl: "/t/b.png", status: "error" })]) === "/t/a.png");
  check("only failed shots: no picture", thumbOf([shot("a", { status: "error" }), shot("b", { status: "error", thumbnailUrl: "/t/b.png" })]) === null);
  check("only clips with no thumbnail: no picture", thumbOf([shot("a", { type: "video", url: "/a.mp4" })]) === null);
  check("a shot that is rendering counts (its poster)", thumbOf([shot("a", { status: "generating", thumbnailUrl: "/t/a.png" })]) === "/t/a.png");

  const now = 10_000_000;
  const live = { sessionId: "live", sessionName: "", sessionCreatedAt: 1, items: [], activeItemId: null };
  const empty = projectRows(live, [], now);
  check("an empty stage is one row: the session on the stage, titled New project", empty.length === 1 && empty[0].id === "live" && empty[0].live === true && empty[0].title === "New project" && empty[0].shots === 0, show(empty));
  check("…with a detail that invites a prompt, no picture, not rendering", empty[0].detail === "Empty - start with a prompt" && empty[0].thumb === null && empty[0].rendering === false);
  const liveFull = { ...live, items: [shot("a", { prompt: "a fox in snow", thumbnailUrl: "/t/a.png" }), shot("b", { status: "generating", prompt: "second" })] };
  const rows = projectRows(liveFull, [{ id: "s1", name: "Harbour", createdAt: 1, updatedAt: now - 5 * 60_000, items: [shot("c")], activeItemId: "c" }, { id: "s2", name: "", createdAt: 1, updatedAt: now - 3 * 3600_000, items: [shot("d", { prompt: "old sailor" }), shot("e", { status: "generating" })], activeItemId: "e" }], now);
  check("the session on the stage comes first, the saved ones after in the order given", same(rows.map((r) => r.id), ["live", "s1", "s2"]) && same(rows.map((r) => r.live), [true, false, false]));
  check("the live row is titled by its first prompt and counts its shots", rows[0].title === "a fox in snow" && rows[0].detail === "On the stage - 2 shots" && rows[0].shots === 2, show(rows[0]));
  check("the live row shows the newest shot's picture and says it is rendering", rows[0].thumb === "/outputs/b.png" && rows[0].rendering === true);
  check("a saved row is titled by its name", rows[1].title === "Harbour");
  check("a saved row's detail is its shots and its age", rows[1].detail === `1 shot - ${relativeAge(now - 5 * 60_000, now)}` && rows[1].detail === "1 shot - 5 min ago", rows[1].detail);
  check("an unnamed saved row is titled by its first prompt; its age is in hours", rows[2].title === "old sailor" && rows[2].detail === "2 shots - 3 h ago", show(rows[2]));
  check("a saved row is not live and says whether a shot in it is rendering", rows[1].live === false && rows[1].rendering === false && rows[2].rendering === true);
  check("a saved row's picture is its newest shot's", rows[1].thumb === "/outputs/c.png" && rows[2].thumb === "/outputs/e.png" && rows[1].shots === 1 && rows[2].shots === 2);
  check("one shot on the stage reads as 1 shot", projectRows({ ...live, items: [shot("a")] }, [], now)[0].detail === "On the stage - 1 shot");
}

console.log(`\n${passes} passed, ${failures} failed`);
process.exit(failures === 0 ? 0 : 1);
