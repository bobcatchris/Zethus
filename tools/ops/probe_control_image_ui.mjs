// CPU-only probe for the conditioning rack's control slot (Z-173):
//   frontend/src/lib/conditioning.ts          isStillImage, clampSampleCount/sampleCountFor, rackPayload, GUIDE_MODES
//   frontend/src/components/inspector/ConditioningRack.tsx  takesGuide/takesEnd gating, image vs video drops, "V" on drop
//   frontend/src/lib/gateway.ts               guide_frames/guide_mode as POST /api/v1/generate carries them
//   backend/app/main.py                       CONDITIONING_* sets and MAX_GUIDE_FRAMES the rack mirrors
//
//   node tools/ops/probe_control_image_ui.mjs
//
// No browser and no GPU: sampleVideoFrames itself needs a <video> element, so what is executed here is the
// decision (the MIME test), the counts, the payload and the wire body; the component's drop handlers are pinned
// to the lib's own functions by reading the component source, the same way probe_h3_rack pins the rack's CSS.
// Exit code 0 = every check passed.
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
check("the rack derives takesGuide the same way", /const takesGuide = family !== null && GUIDE_FAMILIES\.has\(family\)/.test(rackSrc));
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
check("FastH3 Omni (reference-to-video) takes neither slot", takesEnd("h3_fasth3_omni") === false && takesGuide("h3_fasth3_omni") === false);
check("an image family takes neither slot", takesEnd("qwen21_turbo") === false && takesGuide("qwen21_turbo") === false);

// -- 5. the component's drops obey the same permission as its buttons ------------------------------------------------
console.log("\n# drops obey the buttons");
check("the first/last pickers are disabled without takesEnd", (rackSrc.match(/disabled=\{!takesEnd\}/g) ?? []).length >= 2);
check("the control picker is disabled without takesGuide (or while sampling)", /disabled=\{!takesGuide \|\| sampling\}/.test(rackSrc));
check("a first/last drop is refused without takesEnd, even though the button is the narrower gesture",
  /if \(!file \|\| !takesEnd \|\| !isStillImage\(file\)\) return;/.test(rackSrc));
check("a first/last drop takes pictures only (a clip there has no meaning)",
  /if \(!file \|\| !takesEnd \|\| !isStillImage\(file\)\) return;\s*\n\s*readPicture/.test(rackSrc));
check("both end slots accept a dropped picture", (rackSrc.match(/onDrop=\{dropOn\(/g) ?? []).length === 2);
check("the control drop goes through the same readClip as the picker", /onDrop=\{dropControl\}/.test(rackSrc) && /void readClip\(e\.target\.files\?\.\[0\]\)/.test(rackSrc));
check("readClip refuses a drop on a family that takes no guide (the button's rule is the drop's rule)",
  /if \(!file \|\| !takesGuide\) return;/.test(rackSrc));
check("the end pickers offer pictures only", (rackSrc.match(/accept="image\/png,image\/jpeg,image\/webp"/g) ?? []).length === 2);
check("the control picker offers clips and pictures",
  /accept="video\/mp4,video\/webm,video\/quicktime,image\/png,image\/jpeg,image\/webp"/.test(rackSrc));
check("the mode chips gate VG on takesMasked and V on takesGuide",
  /mode\.id === "VG" \? !takesMasked : !takesGuide/.test(rackSrc));
check("no mode but No control can be picked before a clip exists",
  /disabled=\{disabled \|\| \(mode\.id !== "" && guideFrames\.length === 0\)\}/.test(rackSrc));

// -- 6. guideMode = "V" activation --------------------------------------------------------------------------------------
console.log('\n# guideMode = "V" activation');
check("the still branch is the lib's own MIME test, not an inline string", /if \(isStillImage\(file\)\) \{/.test(rackSrc));
check("a dropped photo is written as one frame under the Control image mode",
  /setGuide\(\[dataUrl\], file\.name\);\s*\n\s*setGuideMode\("V"\);/.test(rackSrc));
check("the still branch returns before any sampling happens",
  /if \(isStillImage\(file\)\) \{[\s\S]*?return;\s*\n\s*\}[\s\S]*?sampleVideoFrames/.test(rackSrc));
check("a sampled clip also lands under the Control image mode",
  /setGuide\(sampled, file\.name\);\s*\n\s*setGuideMode\("V"\);/.test(rackSrc));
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
check('frames on the wire force a mode: "VG" survives, anything else travels as "V"',
  /body\.guide_mode = call\.guideMode === "VG" \? "VG" : "V";/.test(gatewaySrc));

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
check('frames with no mode chosen still travel under "V" (a mode without a clip is the only thing refused)',
  body.guide_mode === "V" && (body.guide_frames ?? []).length === 2, show(body.guide_mode));
body = await send({ guideFrames: ["data:image/jpeg;base64,AAAA"], guideMode: "VG" });
check('the masked mode "VG" is preserved, not flattened to "V"', body.guide_mode === "VG", show(body.guide_mode));
body = await send({ guideFrames: [], guideMode: "V" });
check("no frames means neither guide key travels", !("guide_frames" in body) && !("guide_mode" in body), show(Object.keys(body)));
body = await send({ guideFrames: ["blob:http://localhost/clip", "data:image/png;base64,CCCC"], guideMode: "V" });
check("a blob: frame never travels (only data: stills do)", same(body.guide_frames, ["data:image/png;base64,CCCC"]), show(body.guide_frames));
body = await send({ imageEndUrl: "data:image/png;base64,DDDD", guideFrames: ["data:image/jpeg;base64,AAAA"], guideMode: "V" });
check("the last frame and the control image travel side by side",
  body.image_end_b64 === "data:image/png;base64,DDDD" && body.guide_mode === "V", show({ end: body.image_end_b64, mode: body.guide_mode }));

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
