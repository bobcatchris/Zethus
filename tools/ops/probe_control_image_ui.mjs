// CPU-only probe for the conditioning rack's control slot (Z-173):
//   frontend/src/lib/conditioning.ts          isStillImage, clampSampleCount/sampleCountFor, rackPayload, GUIDE_MODES
//   frontend/src/components/inspector/ConditioningRack.tsx  takesGuide/takesEnd gating, image vs video drops, "V" on drop
//   frontend/src/lib/gateway.ts               guide_frames/guide_mode as POST /api/v1/generate carries them
//   backend/app/main.py                       CONDITIONING_* sets and MAX_GUIDE_FRAMES the rack mirrors
//   frontend/src/lib/samplingChoice.ts        (Z-184) steps/cfg "no opinion" on the wire, and the readouts the panel prints
//                                             from the live `family_catalog()` (a Python child; ZETHUS_PROBE_PYTHON picks it)
//
//   node tools/ops/probe_control_image_ui.mjs
//
// No browser and no GPU: sampleVideoFrames itself needs a <video> element, so what is executed here is the
// decision (the MIME test), the counts, the payload and the wire body; the component's drop handlers are pinned
// to the lib's own functions by reading the component source, the same way probe_h3_rack pins the rack's CSS.
// Exit code 0 = every check passed.
import { execFileSync } from "node:child_process";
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

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    map,
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => void map.set(key, String(value)),
    removeItem: (key) => void map.delete(key),
  };
}

const out = path.join(tempDir, `controlImageProbe.${process.pid}.bundle.mjs`);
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
      'export * from "@/lib/conditioning";',
      'export { useRackStore, swapEnds, clearEndOf } from "@/store/useRackStore";',
      'export { useModelStore } from "@/store/useModelStore";',
      'export { useSettingsStore } from "@/store/useSettingsStore";',
      'export { dispatchGenerate } from "@/lib/gateway";',
      'export { parseFamilyDefaults, stepsReadout, cfgReadout, recipeReadout } from "@/lib/samplingChoice";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: { "import.meta.env.DEV": "false", "import.meta.env.VITE_ZETHUS_MOCK": '""' },
  outfile: out,
  logLevel: "silent",
});

async function load({ storage = makeStorage(), boot = 1 } = {}) {
  globalThis.localStorage = storage;
  globalThis.window = { localStorage: storage };
  const sent = [];
  globalThis.fetch = async (url, init = {}) => {
    sent.push({ url: String(url), body: init.body ? JSON.parse(String(init.body)) : null });
    return { ok: true, status: 200, json: async () => ({ job_id: "zethus_job_control", status: "queued" }) };
  };
  const loaded = await import(pathToFileURL(out).href + `?boot=${boot}&t=${Date.now()}`);
  return { ...loaded, storage, sent };
}

const lib = await load({ boot: 1 });
const {
  GUIDE_MODES, MAX_GUIDE_FRAMES, clampSampleCount, isStillImage, rackPayload, rackSummary, sampleCountFor,
  guideModesFor, controlLetterFor, isRawGuideFamily,
} = lib;

const rackSrc = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx"), "utf8");
const gatewaySrc = fs.readFileSync(path.join(frontend, "src", "lib", "gateway.ts"), "utf8");
const mainPy = fs.readFileSync(path.join(root, "backend", "app", "main.py"), "utf8");

function quotedSet(source, pattern) {
  const match = pattern.exec(source);
  if (!match) return null;
  return [...match[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]).sort();
}

// -- 1. still or clip: the MIME decision (Z-170) ------------------------------------------------------------
console.log("\n# still image vs video drop");
check("a png is a still", isStillImage({ type: "image/png" }) === true);
check("a jpeg is a still", isStillImage({ type: "image/jpeg" }) === true);
check("a webp is a still", isStillImage({ type: "image/webp" }) === true);
check("any image/* is a still, not only the three the picker offers", isStillImage({ type: "image/gif" }) === true && isStillImage({ type: "image/avif" }) === true);
check("the test is case-insensitive (a browser may publish IMAGE/PNG)", isStillImage({ type: "IMAGE/PNG" }) === true);
check("an mp4 is not a still (it goes down the sampling path)", isStillImage({ type: "video/mp4" }) === false);
check("a webm clip is not a still", isStillImage({ type: "video/webm" }) === false);
check("a file with no type is not a still, so nothing invents a still from undecodable bytes", isStillImage({ type: "" }) === false);
check("a missing file is not a still", isStillImage(null) === false && isStillImage(undefined) === false && isStillImage({}) === false);

// -- 2. how many stills a clip becomes ------------------------------------------------------------------------
console.log("\n# sampling counts");
const gatewayCap = /MAX_GUIDE_FRAMES\s*=\s*(\d+)/.exec(mainPy);
check("the gateway's own cap was found in backend/app/main.py", gatewayCap !== null);
check("MAX_GUIDE_FRAMES is the gateway's cap, not a second number",
  gatewayCap !== null && MAX_GUIDE_FRAMES === Number(gatewayCap[1]), `lib=${MAX_GUIDE_FRAMES} gateway=${gatewayCap?.[1]}`);
check("clampSampleCount keeps an ordinary count", clampSampleCount(24) === 24 && clampSampleCount(1) === 1);
check("clampSampleCount never asks for zero stills", clampSampleCount(0) === 1 && clampSampleCount(-4) === 1);
check("clampSampleCount caps at the gateway's cap", clampSampleCount(10000) === MAX_GUIDE_FRAMES);
check("clampSampleCount rounds to a whole still", clampSampleCount(12.6) === 13 && clampSampleCount(12.4) === 12);
check("a non-finite count falls back to 24 rather than poisoning the request",
  clampSampleCount(Number.NaN) === 24 && clampSampleCount(Infinity) === 24);
check("sampleCountFor is one still per frame of the clip", sampleCountFor(1, 24) === 24 && sampleCountFor(2, 16) === 32);
check("a 5 s clip at 24 fps is capped, not 120 stills", sampleCountFor(5, 24) === MAX_GUIDE_FRAMES, String(sampleCountFor(5, 24)));
check("an unknown length or rate falls back to the 24-still default rather than sampling nothing",
  sampleCountFor(0, 24) === 24 && sampleCountFor(5, 0) === 24 && sampleCountFor(Number.NaN, Number.NaN) === 24);

// -- 3. guide modes and the payload ----------------------------------------------------------------------------
console.log("\n# guideMode and rackPayload");
check("the rack offers No control / Control image (V) / masked (VG), in that order",
  same(GUIDE_MODES.map((m) => m.id), ["", "V", "VG"]), show(GUIDE_MODES.map((m) => m.id)));
check('the "V" wire value is the Control image mode',
  GUIDE_MODES.find((m) => m.id === "V")?.label === "Control image");
// M458 Z-643: the uncensored LTX pair offers No video process ("") and Raw format ("VG") and never "V"
check("the uncensored LTX pair is the raw family, both of them and no others",
  isRawGuideFamily("ltx25_uncensored") && isRawGuideFamily("ltx23_uncensored") && !isRawGuideFamily("ltx25_distilled")
  && !isRawGuideFamily("h3_fasth3_omni") && !isRawGuideFamily(null));
check("the raw family's chips are No video process and Raw format, never V",
  same(guideModesFor("ltx25_uncensored").map((m) => m.id), ["", "VG"])
  && guideModesFor("ltx25_uncensored").find((m) => m.id === "VG")?.label === "Raw format"
  && guideModesFor("ltx25_uncensored").find((m) => m.id === "")?.label === "No video process",
  show(guideModesFor("ltx25_uncensored").map((m) => m.id)));
check("every other family keeps the three modes", same(guideModesFor("wan22").map((m) => m.id), ["", "V", "VG"])
  && same(guideModesFor("h3_fasth3_omni").map((m) => m.id), ["", "V", "VG"]));
check("a clip on the raw family is written under VG, a clip elsewhere under V",
  controlLetterFor("ltx25_uncensored") === "VG" && controlLetterFor("ltx23_uncensored") === "VG" && controlLetterFor("h3_fasth3_omni") === "V" && controlLetterFor(null) === "V");
// Z-676 (owner word 23:01): the masked H3 families default to the masked route VG; FastH3 Omni keeps V (VG is a 422 there)
check("Z-676: a clip on the masked H3 families (h3_eros, h3_fl2va) is written under VG, not the control image V",
  controlLetterFor("h3_eros") === "VG" && controlLetterFor("h3_fl2va") === "VG", `eros=${controlLetterFor("h3_eros")} fl2va=${controlLetterFor("h3_fl2va")}`);
check("Z-676: FastH3 Omni, wan22, sulphur and the LTX distilled pair keep the control image V (VG would be refused)",
  ["h3_fasth3_omni", "wan22", "sulphur", "ltx25_distilled", "ltx23_distilled"].every((f) => controlLetterFor(f) === "V"));
check("Z-676: the lib's masked set is the gateway's CONDITIONING_GUIDE_MASKED",
  same([...lib.MASKED_GUIDE_FAMILIES].sort(), quotedSet(mainPy, /CONDITIONING_GUIDE_MASKED\s*=\s*\{([^}]*)\}/)),
  show([...lib.MASKED_GUIDE_FAMILIES].sort()));
check("the summary names the raw family's mode, not the masked-denoising label",
  rackSummary(null, ["data:a"], "VG", null, "ltx25_uncensored") === "1 control frame (Raw format)", rackSummary(null, ["data:a"], "VG", null, "ltx25_uncensored"));
check("an empty rack sends nothing", rackPayload(null, [], "") === null && rackPayload(null, [], "V") === null);
check("a last frame alone carries no mode and no frames",
  same(rackPayload("data:end", [], "V"), { imageEndUrl: "data:end", guideFrames: null, guideMode: "" }),
  show(rackPayload("data:end", [], "V")));
check("control frames keep the chosen mode",
  same(rackPayload(null, ["data:a"], "V"), { imageEndUrl: null, guideFrames: ["data:a"], guideMode: "V" }));
check("a mode without a clip is dropped here, because the engine refuses it",
  rackPayload("data:end", [], "VG")?.guideMode === "");
check("empty strings are not frames", same(rackPayload(null, ["", "data:a", ""], "V")?.guideFrames, ["data:a"]));
check("the payload caps at the gateway's cap",
  (rackPayload(null, Array.from({ length: 80 }, (_, i) => `data:${i}`), "V")?.guideFrames ?? []).length === MAX_GUIDE_FRAMES);
check("the summary names a single control image under its mode",
  rackSummary(null, ["data:a"], "V") === "1 control frame (Control image)", rackSummary(null, ["data:a"], "V"));

// -- 4. permission gating: takesGuide / takesEnd -----------------------------------------------------------------
console.log("\n# permission gating (takesGuide / takesEnd)");
const rackEnd = quotedSet(rackSrc, /const END_FAMILIES = new Set\(\[([^\]]*)\]\)/);
// The rack spells the guide list as an alias of the end list (one set, two names), so the mirror holds by construction.
const rackGuide = /const GUIDE_FAMILIES = END_FAMILIES;/.test(rackSrc) ? rackEnd : quotedSet(rackSrc, /const GUIDE_FAMILIES = new Set\(\[([^\]]*)\]\)/);
const rackMasked = quotedSet(rackSrc, /const MASKED_FAMILIES = new Set\(\[([^\]]*)\]\)/);
const gwEnd = quotedSet(mainPy, /CONDITIONING_IMAGE_END\s*=\s*\{([^}]*)\}/);
const gwGuide = quotedSet(mainPy, /CONDITIONING_GUIDE\s*=\s*\{([^}]*)\}/);
const gwMasked = quotedSet(mainPy, /CONDITIONING_GUIDE_MASKED\s*=\s*\{([^}]*)\}/);
check("the rack's last-frame list mirrors the gateway's CONDITIONING_IMAGE_END", rackEnd !== null && same(rackEnd, gwEnd), `rack=${show(rackEnd)} gateway=${show(gwEnd)}`);
check("the rack's guide list mirrors the gateway's CONDITIONING_GUIDE", rackGuide !== null && same(rackGuide, gwGuide), `rack=${show(rackGuide)} gateway=${show(gwGuide)}`);
check("the rack's masked list mirrors the gateway's CONDITIONING_GUIDE_MASKED", rackMasked !== null && same(rackMasked, gwMasked), `rack=${show(rackMasked)} gateway=${show(gwMasked)}`);
check("the rack derives takesEnd from the family, and no family means no permission",
  /const takesEnd = family !== null && END_FAMILIES\.has\(family\)/.test(rackSrc));
check("the rack derives takesGuide the same way, then closes it on the route (Z-273)",
  /const familyTakesGuide = family !== null && GUIDE_FAMILIES\.has\(family\)/.test(rackSrc) &&
  /const takesGuide = familyTakesGuide && !guidesRefused/.test(rackSrc));
check("masked denoising (VG) is gated on its own smaller set", /const takesMasked = family !== null && MASKED_FAMILIES\.has\(family\)/.test(rackSrc));

// The gating rule itself, evaluated on the mirrored sets: these are the answers the component computes.
const END_SET = new Set(rackEnd ?? []);
const GUIDE_SET = new Set(rackGuide ?? []);
const MASKED_SET = new Set(rackMasked ?? []);
const takesEnd = (family) => family !== null && END_SET.has(family);
const takesGuide = (family) => family !== null && GUIDE_SET.has(family);
const takesMasked = (family) => family !== null && MASKED_SET.has(family);
check("no checkpoint selected takes neither end nor guide", takesEnd(null) === false && takesGuide(null) === false);
check("Wan 2.2 takes a last frame and a guide", takesEnd("wan22") === true && takesGuide("wan22") === true);
check("an H3 FL2VA checkpoint takes both, and the masked mode", takesEnd("h3_fl2va") === true && takesGuide("h3_fl2va") === true && takesMasked("h3_fl2va") === true);
check("a non-H3 guide family does not get the masked mode", takesGuide("wan22") === true && takesMasked("wan22") === false);
check("FastH3 Omni (reference-to-video) takes the control slot and no end frame (M458 Z-641)",
  takesEnd("h3_fasth3_omni") === false && takesGuide("h3_fasth3_omni") === true && takesMasked("h3_fasth3_omni") === false);
check("the uncensored LTX pair takes the control slot and the last frame (M458 Z-643, retired by Z-673: the worker takes an end frame)",
  ["ltx25_uncensored", "ltx23_uncensored"].every((f) => takesEnd(f) === true && takesGuide(f) === true));
check("an image family takes neither slot", takesEnd("qwen21_turbo") === false && takesGuide("qwen21_turbo") === false);
check("the guide list is the gateway's CONDITIONING_GUIDE, not END_FAMILIES (Z-641, Z-643)",
  rackSrc.includes("const GUIDE_FAMILIES = new Set([") && !rackSrc.includes("const GUIDE_FAMILIES = END_FAMILIES;"));

// -- 5. the component's drops obey the same permission as its buttons ------------------------------------------------
console.log("\n# drops obey the buttons");
// Z-665 F1: the first frame has its own gate (takesStart), because the uncensored pair takes a start picture and no
// last one. Was one shared takesFrames for both slots, which kept the first frame shut for that pair.
check("the last-frame picker is disabled without takesFrames (family AND route, Z-275)",
  (rackSrc.match(/disabled=\{!takesFrames\}/g) ?? []).length === 1);
check("the first-frame picker is disabled without takesStart (Z-665 F1)",
  (rackSrc.match(/disabled=\{!takesStart\}/g) ?? []).length === 1);
check("the control picker is disabled without takesGuide (or while sampling)", /disabled=\{!takesGuide \|\| sampling\}/.test(rackSrc));
check("a frame drop is refused without its own slot's gate, even though the button is the narrower gesture",
  /const slotOpen = slot === "start" \? takesStart : takesFrames;/.test(rackSrc) &&
  /if \(!file \|\| !slotOpen \|\| !isStillImage\(file\)\) return;/.test(rackSrc));
check("a frame drop takes pictures only (a clip there has no meaning)",
  /if \(!file \|\| !slotOpen \|\| !isStillImage\(file\)\) return;\s*\n\s*readPicture/.test(rackSrc));
check("both end slots accept a dropped picture", (rackSrc.match(/onDrop=\{dropOn\(/g) ?? []).length === 2);
check("the control drop goes through the same readClip as the picker", /onDrop=\{dropControl\}/.test(rackSrc) && /void readClip\(e\.target\.files\?\.\[0\]\)/.test(rackSrc));
check("readClip refuses a drop on a family that takes no guide (the button's rule is the drop's rule)",
  /if \(!file \|\| !takesGuide\) return;/.test(rackSrc));
check("the end pickers offer pictures only", (rackSrc.match(/accept="image\/png,image\/jpeg,image\/webp"/g) ?? []).length === 2);
check("the control picker offers clips and pictures",
  /accept="video\/mp4,video\/webm,video\/quicktime,image\/png,image\/jpeg,image\/webp"/.test(rackSrc));
check("the mode chips gate VG on the family's own set (masked on H3, raw on the uncensored LTX pair) and the rest on takesGuide",
  /const vgAllowed = isRawGuideFamily\(family\) \? takesGuide : takesMasked;/.test(rackSrc)
  && /mode\.id === "VG" \? !vgAllowed : !takesGuide/.test(rackSrc));
check("the chips come from the family's own list (the uncensored LTX pair never offers V)",
  /guideModesFor\(family\)\.map/.test(rackSrc));
check("no mode but No control can be picked before a clip exists",
  /disabled=\{disabled \|\| \(mode\.id !== "" && guideFrames\.length === 0\)\}/.test(rackSrc));

// -- 6. guideMode = "V" activation --------------------------------------------------------------------------------------
console.log('\n# guideMode = "V" activation');
check("the still branch is the lib's own MIME test, not an inline string", /if \(isStillImage\(file\)\) \{/.test(rackSrc));
check("a dropped photo is written as one frame under the family's control letter (V, or VG on the raw LTX pair)",
  /setGuide\(\[dataUrl\], file\.name\);\s*\n\s*setGuideMode\(controlLetterFor\(family\)\);/.test(rackSrc));
check("the still branch returns before any sampling happens",
  /if \(isStillImage\(file\)\) \{[\s\S]*?return;\s*\n\s*\}[\s\S]*?sampleVideoFrames/.test(rackSrc));
check("a sampled clip also lands under the family's control letter",
  /setGuide\(sampled, file\.name\);\s*\n\s*setGuideMode\(controlLetterFor\(family\)\);/.test(rackSrc));
check("an undecodable clip (no sampled stills) activates nothing",
  /if \(sampled\.length > 0\) \{\s*\n\s*setGuide\(sampled/.test(rackSrc));
check("sampling is announced and always cleared", /setSampling\(true\)/.test(rackSrc) && /finally \{\s*\n\s*setSampling\(false\)/.test(rackSrc));
check("clearing the control slot clears the mode with it",
  /setGuide\(\[\], ""\);\s*\n\s*setGuideMode\(""\);/.test(rackSrc));
check("one still is marked IMG and counted as one image, not one sampled frame",
  /guideFrames\.length === 1 && <span className="rack-chip">IMG<\/span>/.test(rackSrc)
  && /guideFrames\.length === 1\s*\n\s*\? `\$\{guideName \|\| "Control image"\} · 1 image`/.test(rackSrc));

// The store half of the activation, executed: what readClip writes is setGuide + setGuideMode("V").
const rack = lib.useRackStore;
rack.getState().clear();
check("a fresh rack holds no guide and no mode", rack.getState().guideFrames.length === 0 && rack.getState().guideMode === "");
rack.getState().setGuide(["data:image/png;base64,AAAA"], "photo.png");
rack.getState().setGuideMode("V");
check('a photo drop\'s writes read back as one frame under "V"',
  rack.getState().guideFrames.length === 1 && rack.getState().guideMode === "V" && rack.getState().guideName === "photo.png");
check("the payload of that state is the single still under V",
  same(rackPayload(rack.getState().endUrl, rack.getState().guideFrames, rack.getState().guideMode)?.guideFrames, ["data:image/png;base64,AAAA"]));
rack.getState().setGuide([], "");
rack.getState().setGuideMode("");
check("clearing returns the rack to no control", rack.getState().guideFrames.length === 0 && rack.getState().guideMode === "");

// -- 7. the wire: what dispatchGenerate sends ----------------------------------------------------------------------------
console.log("\n# the wire (gateway.ts)");
check("the gateway filters the guide to gateway-fetchable stills (data:image/ only)",
  /\(call\.guideFrames \?\? \[\]\)\.filter\(\(frame\) => frame\.startsWith\("data:image\/"\)\)/.test(gatewaySrc));
check('frames on the wire force a mode: "VG" survives, anything else travels as "V" (raw families: "" or "VG", never "V")',
  /body\.guide_mode = call\.guideRaw\s*\?\s*\(call\.guideMode === "VG" \? "VG" : ""\)\s*:\s*\(call\.guideMode === "VG" \? "VG" : "V"\);/.test(gatewaySrc));

const session = await load({ boot: 2 });
session.useModelStore.setState({ selectedModelId: "wan22-test" });
session.useSettingsStore.setState({ negativePrompt: "" });
const send = async (call) => {
  session.sent.length = 0;
  await session.dispatchGenerate({ prompt: "a boat crossing a pond", seed: 7, ...call });
  return session.sent[0]?.body ?? {};
};
let body = await send({ guideFrames: ["data:image/jpeg;base64,AAAA"], guideMode: "V" });
check('one control image travels as guide_frames with guide_mode "V"',
  same(body.guide_frames, ["data:image/jpeg;base64,AAAA"]) && body.guide_mode === "V", show({ guide_frames: body.guide_frames, guide_mode: body.guide_mode }));
body = await send({ guideFrames: ["data:image/jpeg;base64,AAAA", "data:image/jpeg;base64,BBBB"], guideMode: "" });
check('a held clip under No control sends nothing (Z-824: the clip does not leave the browser)',
  !("guide_frames" in body) && !("guide_mode" in body), show(Object.keys(body)));
body = await send({ guideFrames: ["data:image/jpeg;base64,AAAA"], guideMode: "VG" });
check('the masked mode "VG" is preserved, not flattened to "V"', body.guide_mode === "VG", show(body.guide_mode));
body = await send({ guideFrames: [], guideMode: "V" });
check("no frames means neither guide key travels", !("guide_frames" in body) && !("guide_mode" in body), show(Object.keys(body)));
body = await send({ guideFrames: ["blob:http://localhost/clip", "data:image/png;base64,CCCC"], guideMode: "V" });
check("a blob: frame never travels (only data: stills do)", same(body.guide_frames, ["data:image/png;base64,CCCC"]), show(body.guide_frames));
body = await send({ imageEndUrl: "data:image/png;base64,DDDD", guideFrames: ["data:image/jpeg;base64,AAAA"], guideMode: "V" });
check("the last frame and the control image travel side by side",
  body.image_end_b64 === "data:image/png;base64,DDDD" && body.guide_mode === "V", show({ end: body.image_end_b64, mode: body.guide_mode }));
// M458 Z-643: the uncensored LTX pair takes "" or "VG" only; a raw-family clip never travels under "V" (a 422 at the gateway)
body = await send({ guideFrames: ["data:image/png;base64,EEEE"], guideMode: "VG", guideRaw: true });
check('a raw-family clip under "VG" travels as "VG" (Raw Format)', body.guide_mode === "VG" && body.guide_frames?.length === 1, show(body.guide_mode));
body = await send({ guideFrames: ["data:image/png;base64,EEEE"], guideMode: "", guideRaw: true });
check('a raw-family clip with "No video process" sends nothing (Z-824: no chosen mode, no clip on the wire)',
  !("guide_frames" in body) && !("guide_mode" in body), show(Object.keys(body)));
body = await send({ guideFrames: ["data:image/png;base64,EEEE"], guideMode: "V", guideRaw: true });
check('a stale "V" on a raw family is not sent (it would be a 422)', body.guide_mode !== "V", show(body.guide_mode));

// -- 8. Z-184: "no opinion" on the wire (the Studio half of probe_nullable_contract.py) ---------------------------------
// The gateway and both routes read steps/cfg 0 as "the family's own recipe" and never a negative or a fraction as a
// count; the Studio is the only caller that can break that by what it puts in the body.
console.log("\n# no opinion (Z-184)");
const sampling = async (state, call = {}) => {
  session.useSettingsStore.setState(state);
  const sent = await send(call);
  return { steps: sent.steps, cfg: sent.cfg };
};
let wire = await sampling({ steps: null, cfgScale: null });
check("a Studio with no choice sends steps 0 and cfg 0: the family's recipe on both routes, not the old 8 / 1",
  wire.steps === 0 && wire.cfg === 0, show(wire));
wire = await sampling({ steps: 12, cfgScale: 3.5 });
check("the user's own steps and guidance travel unchanged", wire.steps === 12 && wire.cfg === 3.5, show(wire));
wire = await sampling({ steps: 12, cfgScale: 3.5 }, { cfg: 1 });
check("a route-pinned guide (call.cfg, the core's 1.0) wins over the user's scale; their steps still travel",
  wire.steps === 12 && wire.cfg === 1, show(wire));
wire = await sampling({ steps: 0, cfgScale: 0 });
check("a stored 0 is still no opinion, not a count", wire.steps === 0 && wire.cfg === 0, show(wire));
wire = await sampling({ steps: -4, cfgScale: -1 });
check("a non-positive choice is no opinion; a negative never reaches the wire (the gateway would accept it)",
  wire.steps === 0 && wire.cfg === 0, show(wire));
wire = await sampling({ steps: 7.6, cfgScale: 2.25 });
check("a fractional step count is rounded to a whole step; guidance keeps its decimals",
  wire.steps === 8 && wire.cfg === 2.25, show(wire));
wire = await sampling({ steps: Number.NaN, cfgScale: Number.POSITIVE_INFINITY });
check("a non-finite choice is no opinion", wire.steps === 0 && wire.cfg === 0, show(wire));
session.useSettingsStore.setState({ steps: null, cfgScale: null });

// -- 9. Z-184: the REAL catalogue through the Studio's own parser and readouts -------------------------------------------
// Not a fixture: the rows come from `engine_bridge.family_catalog()` run in a Python child (torch-free, the same call
// the gateway serves), so a catalogue field the Studio does not parse, or parses differently, fails here.
// `probe_nullable_contract.py` proves that what the catalogue publishes is what each route runs; this proves the
// panel prints what the catalogue publishes.
console.log("\n# the live catalogue through the Studio (Z-184 display half)");
let rows = [];
try {
  const code = "import sys, json; sys.path.insert(0, sys.argv[1]); " +
    "from app.engine import engine_bridge as e; print(json.dumps(e.family_catalog()))";
  const raw = execFileSync(process.env.ZETHUS_PROBE_PYTHON || "python", ["-c", code, path.join(root, "backend")], {
    encoding: "utf8", timeout: 180000, windowsHide: true, env: { ...process.env, TEMP: tempDir, TMP: tempDir },
  });
  rows = JSON.parse(raw.trim().split(/\r?\n/).pop());
} catch (error) {
  check("the live catalogue can be read from the engine (family_catalog in a Python child)", false, String(error).slice(0, 200));
}
if (rows.length > 0) {
  check("the live catalogue answers with every family it serves", rows.length >= 10, `${rows.length} families`);
  const expectedRecipe = (p) => [p.solver, p.shift !== null ? `shift ${p.shift.toFixed(1)}` : null].filter(Boolean).join(", ") || null;
  const wrong = { parse: [], steps: [], cfg: [], recipe: [], core: [] };
  for (const row of rows) {
    const d = row.defaults ?? {};
    const p = lib.parseFamilyDefaults(row);
    if (!p || p.steps !== d.steps || p.cfg !== (d.cfg ?? null) || p.solver !== (d.solver ?? null)
        || p.shift !== (d.shift ?? null) || p.attention !== (d.attention ?? null)) {
      wrong.parse.push(`${row.family}: ${show(p)} vs ${show(d)}`);
      continue;
    }
    const s = lib.stepsReadout(null, p.steps);
    if (!s.auto || s.text !== `${d.steps} auto` || s.value !== d.steps) wrong.steps.push(`${row.family}: ${show(s)}`);
    const c = lib.cfgReadout(null, null, p.cfg);
    if (!c.auto || c.text !== `${d.cfg.toFixed(1)} auto` || c.value !== d.cfg) wrong.cfg.push(`${row.family}: ${show(c)}`);
    const r = lib.recipeReadout(p, false);
    if (r.text !== expectedRecipe(p)) wrong.recipe.push(`${row.family}: ${show(r.text)} vs ${show(expectedRecipe(p))}`);
    const withheld = lib.recipeReadout(p, true);
    const pinned = lib.cfgReadout(2, 1, p.cfg);
    if (withheld.text !== null || pinned.text !== "1.0" || pinned.auto) wrong.core.push(`${row.family}: ${show(withheld)} ${show(pinned)}`);
  }
  check("the Studio's parser keeps steps, cfg, solver, shift and attention of every family exactly as published",
    wrong.parse.length === 0, wrong.parse.join(" | "));
  check("with no choice, every family's step readout is its published count, 'N auto'", wrong.steps.length === 0, wrong.steps.join(" | "));
  check("with no choice, every family's guidance readout is its published cfg, 'X.X auto'", wrong.cfg.length === 0, wrong.cfg.join(" | "));
  check("the sampler/shift line is each family's published solver and shift on the legacy route", wrong.recipe.length === 0, wrong.recipe.join(" | "));
  check("on a native/hybrid route the sampler line is withheld and the core's pinned guide wins over every family number",
    wrong.core.length === 0, wrong.core.join(" | "));
  const own = lib.stepsReadout(12, 16);
  const ownCfg = lib.cfgReadout(2, null, 3.5);
  check("a number the user picked is printed as theirs, never as 'auto', whatever the family publishes",
    !own.auto && own.text === "12" && !ownCfg.auto && ownCfg.text === "2.0", show({ own, ownCfg }));
}

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
