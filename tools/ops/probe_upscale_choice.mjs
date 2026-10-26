// CPU-only probe for the Stage's 2x / 4x upscale choice (BOARD Z-023):
//   frontend/src/lib/upscaleChoice.ts   the sizes the menu promises (the engine's own limit rule), which
//                                        choices are offered, which one the main button runs, and the label
//                                        an enlargement carries
//   frontend/src/store/useSettingsStore.ts  the remembered factor, and what a stored value this build does
//                                        not offer turns into
//   frontend/src/lib/gateway.ts         the request an upscale puts on the wire: the factor chosen for a still,
//                                        always 2x for a clip
// The split button, its menu and the Stage need a browser; those are checked in the real UI
// (screenshots under outputs/receipts/ui/z023_*.png).
//
//   node tools/ops/probe_upscale_choice.mjs            the checks
//   node tools/ops/probe_upscale_choice.mjs --table    the size table as JSON, for probe_upscale_plumbing.py,
//                                                      which holds it against the engine's fit_scale

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });

async function load(entry, name, define = {}) {
  const out = path.join(tempDir, `${name}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [path.join(root, "frontend", "src", ...entry)],
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": path.join(root, "frontend", "src") },     // the app's own "@/..." imports
    define,
    outfile: out,
    logLevel: "silent",
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}${Math.random()}`);
}

const choice = await load(["lib", "upscaleChoice.ts"], "upscaleChoiceLib");
const { roundHalfEven, upscaledSize, upscaleOptions, pickOption, formatFactor, formatSize, upscaleLabel, longestEdge, isStillScale } = choice;

const EDGE = 8192;                                           // FAST_UPSCALE_EDGE.image, mosr.MAX_OUTPUT_EDGE

if (process.argv.includes("--table")) {
  // a fixed spread of shapes (no randomness: the table is the same on every run)
  const shapes = [[1024, 1024], [1376, 768], [768, 1376], [1280, 720], [2048, 1152], [2048, 2048], [3000, 2000], [4000, 3000],
    [4096, 4096], [5000, 3000], [6000, 4000], [8000, 8000], [8191, 4000], [8192, 4608], [9000, 100], [100, 9000], [1, 1], [3, 7], [7, 3],
    [1001, 7], [999, 1001], [4097, 2049], [4096, 2049], [2731, 1537]];
  let seed = 12345;
  const next = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff);
  for (let i = 0; i < 400; i++) shapes.push([1 + (next() % 9000), 1 + (next() % 9000)]);
  const rows = [];
  for (const [w, h] of shapes) {
    for (const scale of [1.25, 1.5, 2, 2.5, 3, 4]) {
      const made = upscaledSize(w, h, scale, EDGE);
      rows.push([w, h, scale, made ? made.width : null, made ? made.height : null]);
    }
  }
  console.log(JSON.stringify(rows));
  process.exit(0);
}

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const show = (value) => JSON.stringify(value);

// -- roundHalfEven: Python's round(), which is what the engine sizes with ---------------------------------
check("roundHalfEven: halves go to the even neighbour", [0.5, 1.5, 2.5, 3.5, 4.5, 5.5].map(roundHalfEven).join() === "0,2,2,4,4,6",
  [0.5, 1.5, 2.5, 3.5].map(roundHalfEven).join());
check("roundHalfEven: anything else rounds to the nearest", [2.4999, 2.5001, 7.2, 7.8, 10, 0.2].map(roundHalfEven).join() === "2,3,7,8,10,0");

// -- upscaledSize: the engine's fit_scale -----------------------------------------------------------------
const size = (w, h, s) => { const m = upscaledSize(w, h, s, EDGE); return m && [m.width, m.height]; };
check("a 1376x768 still: 2x is 2752x1536, 4x is 5504x3072", same(size(1376, 768, 2), [2752, 1536]) && same(size(1376, 768, 4), [5504, 3072]),
  show([size(1376, 768, 2), size(1376, 768, 4)]));
check("2048x1152 at 4x is exactly the limit and is not cut", same(size(2048, 1152, 4), [8192, 4608]) && upscaledSize(2048, 1152, 4, EDGE).factor === 4);
check("3000x2000: 2x is whole, 4x is cut to 8192 on the long edge (2.73x)", same(size(3000, 2000, 2), [6000, 4000]) && same(size(3000, 2000, 4), [8192, 5461]),
  show([size(3000, 2000, 2), size(3000, 2000, 4)]));
check("a portrait is cut on its height: 2000x3000 at 4x", same(size(2000, 3000, 4), [5461, 8192]), show(size(2000, 3000, 4)));
check("a picture at the limit cannot grow (8192x4608, 8192x100, 9000x100)", size(8192, 4608, 2) === null && size(8192, 100, 4) === null && size(9000, 100, 2) === null);
check("one pixel under the limit still grows, by a hair (8191x4000 at 4x: 8192x4000)", same(size(8191, 4000, 4), [8192, 4000]), show(size(8191, 4000, 4)));
check("nothing for an empty or negative size", size(0, 100, 2) === null && size(100, 0, 2) === null && size(-5, 100, 2) === null);
check("a tiny picture is never made smaller than 1 px (1x1 at 2x)", same(size(1, 1, 2), [2, 2]), show(size(1, 1, 2)));
check("sizes round the way Python does: 5x3 at 2.5x is 12x8, not 13x8", same(size(5, 3, 2.5), [12, 8]), show(size(5, 3, 2.5)));      // 12.5 -> 12 (even), 7.5 -> 8 (even)

// -- upscaleOptions ---------------------------------------------------------------------------------------
const known = upscaleOptions({ width: 1376, height: 768 }, EDGE);
check("a still of known size offers 2x (Natural skin) and 4x (Maximum resolution), each with its size",
  same(known.map((o) => [o.scale, o.label, o.hint, o.width, o.height, o.limited]),
    [[2, "2x", "Natural skin", 2752, 1536, false], [4, "4x", "Maximum resolution", 5504, 3072, false]]), show(known));
const unknown = upscaleOptions(null, EDGE);
check("a still of unknown size (an import not read yet) offers both, with no size to promise",
  unknown.length === 2 && unknown.every((o) => o.width === undefined && o.height === undefined && !o.limited) && same(unknown.map((o) => o.label), ["2x", "4x"]) && formatSize(unknown[0]) === "",
  show(unknown));
const cut = upscaleOptions({ width: 3000, height: 2000 }, EDGE);
check("3000x2000: 2x is whole, the second row is what the limit leaves, called by its real factor",
  same(cut.map((o) => [o.scale, o.label, o.hint, o.width, o.height, o.limited]),
    [[2, "2x", "Natural skin", 6000, 4000, false], [4, "2.73x", "Largest size", 8192, 5461, true]]), show(cut));
const both = upscaleOptions({ width: 5000, height: 3000 }, EDGE);
check("5000x3000: both factors land on the same 8192x4915, so one row is listed (not two)",
  both.length === 1 && both[0].scale === 2 && both[0].label === "1.64x" && both[0].hint === "Largest size" && both[0].width === 8192 && both[0].height === 4915 && both[0].limited,
  show(both));
check("a still at the limit has no choices", upscaleOptions({ width: 8192, height: 4608 }, EDGE).length === 0 && upscaleOptions({ width: 100, height: 9000 }, EDGE).length === 0);
check("the sizes in the rows are the engine's size for that factor, for every row of every shape",
  [[1024, 1024], [1376, 768], [3000, 2000], [5000, 3000], [4096, 4096], [6000, 4000], [999, 1001]].every(([w, h]) =>
    upscaleOptions({ width: w, height: h }, EDGE).every((o) => { const m = upscaledSize(w, h, o.scale, EDGE); return m && m.width === o.width && m.height === o.height; })));
check("a lower limit is honoured (a 1024 px edge: 800x600 at 2x is cut to 1024x768)", same(upscaleOptions({ width: 800, height: 600 }, 1024).map((o) => [o.label, o.width, o.height]),
  [["1.28x", 1024, 768]]), show(upscaleOptions({ width: 800, height: 600 }, 1024)));

// -- pickOption -------------------------------------------------------------------------------------------
check("the main button runs the factor asked for: 4 gives the 4x row, 2 the 2x row",
  pickOption(known, 4).scale === 4 && pickOption(known, 2).scale === 2);
check("a factor the limit folded into the smaller row runs that row (4 asked, 2x row left)", pickOption(both, 4) === both[0] && pickOption(both, 2) === both[0]);
check("with 2x whole and 4x cut, 4 asked runs the cut row, 2 asked runs the whole one", pickOption(cut, 4) === cut[1] && pickOption(cut, 2) === cut[0]);
check("nothing to run when nothing is offered", pickOption([], 4) === null && pickOption([], 2) === null);
check("a factor below every row runs the smallest row", pickOption([known[1]], 2) === known[1]);

// -- labels and formats -----------------------------------------------------------------------------------
check("formatFactor: whole numbers stay whole, others have at most two decimals",
  [2, 4, 2.7306, 1.6384, 2.5, 1.0001, 3.999].map(formatFactor).join() === "2x,4x,2.73x,1.64x,2.5x,1x,4x");
check("formatSize writes width x height, and nothing when it is unknown", formatSize({ width: 5504, height: 3072 }) === "5504\u00d73072" && formatSize({}) === "");
check("isStillScale accepts 2 and 4 only", isStillScale(2) && isStillScale(4) && !isStillScale(3) && !isStillScale("4") && !isStillScale(undefined) && !isStillScale(null) && !isStillScale(NaN)
  && !isStillScale(1) && !isStillScale(8) && !isStillScale(0) && !isStillScale(2.5));
check("longestEdge: the longer side, undefined when unknown", longestEdge({ width: 1376, height: 768 }) === 1376 && longestEdge({ width: 600, height: 900 }) === 900
  && longestEdge({}) === undefined && longestEdge(undefined) === undefined && longestEdge({ width: 0, height: 0 }) === undefined);
const labels = [
  ["asked, nothing else known", upscaleLabel(2, undefined, undefined), "Upscaled 2x"],
  ["asked 4, result as asked (1376 -> 5504)", upscaleLabel(4, 1376, 5504), "Upscaled 4x"],
  ["asked 4, cut by the limit (3000 -> 8192)", upscaleLabel(4, 3000, 8192), "Upscaled 2.73x"],
  ["asked 2, result as asked", upscaleLabel(2, 1376, 2752), "Upscaled 2x"],
  ["a result a pixel off the factor still reads as asked (1001 -> 2002 at 2x, 1375 -> 2751)", upscaleLabel(2, 1375, 2751), "Upscaled 2x"],
  ["no factor known, sizes known", upscaleLabel(undefined, 1000, 2500), "Upscaled 2.5x"],
  ["nothing known", upscaleLabel(undefined, undefined, undefined), "Upscaled"],
  ["a result as large as its source says no growth, so no factor", upscaleLabel(undefined, 2048, 2048), "Upscaled"],
  ["a clip, 2x, no sizes", upscaleLabel(2, undefined, undefined), "Upscaled 2x"],
  ["source size unknown (an import), result known: the asked factor", upscaleLabel(4, undefined, 4096), "Upscaled 4x"],
];
for (const [name, got, want] of labels) check(`upscaleLabel: ${name}`, got === want, `${got} != ${want}`);

// -- the remembered factor --------------------------------------------------------------------------------
async function storeWith(stored) {
  const written = [];
  // the page's storage: the store reaches it as window.localStorage
  const storage = {
    getItem: () => (stored === undefined ? null : JSON.stringify({ state: stored, version: 0 })),
    setItem: (_key, value) => written.push(value),
    removeItem: () => undefined,
  };
  Object.defineProperty(globalThis, "window", { configurable: true, writable: true, value: { localStorage: storage } });
  try {
    const mod = await load(["store", "useSettingsStore.ts"], "upscaleChoiceSettings");
    return { state: () => mod.useSettingsStore.getState(), written, persisted: () => typeof mod.useSettingsStore.persist === "object" };
  } finally {
    delete globalThis.window;
  }
}
let s = await storeWith(undefined);
check("a fresh studio runs the network's full factor (4x) until a choice is made, and the store is persisted", s.state().upscaleScale === 4 && s.persisted());
s = await storeWith({ steps: 12, upscaleScale: 2 });
check("a stored 2x comes back as 2x, and the other settings with it", s.state().upscaleScale === 2 && s.state().steps === 12);
s = await storeWith({ steps: 12, upscaleScale: 3 });
check("a stored factor this build does not offer (3) falls back to 4x, the rest is kept", s.state().upscaleScale === 4 && s.state().steps === 12);
s = await storeWith({ steps: 9 });
check("settings stored before the choice existed get 4x", s.state().upscaleScale === 4 && s.state().steps === 9);
s = await storeWith({ upscaleScale: "2" });
check("a stored string is not a factor", s.state().upscaleScale === 4);
s.state().setUpscaleScale(2);
check("picking 2x sets it and writes it to storage", s.state().upscaleScale === 2 && s.written.some((w) => JSON.parse(w).state.upscaleScale === 2),
  s.written.join(" | ").slice(0, 200));

// -- the request: what the choice puts on the wire --------------------------------------------------------
Object.defineProperty(globalThis, "window", { configurable: true, writable: true, value: { localStorage: { getItem: () => null, setItem: () => undefined, removeItem: () => undefined } } });
let gateway;
try {
  gateway = await load(["lib", "gateway.ts"], "upscaleChoiceGateway", { "import.meta.env": '{"DEV":false}' });
} finally {
  delete globalThis.window;
}
const posted = [];
globalThis.fetch = async (url, init) => {
  posted.push({ url, body: JSON.parse(init.body) });
  return { ok: true, json: async () => ({ job_id: "probe_job" }) };
};
async function sent(call) {
  posted.length = 0;
  const accepted = await gateway.dispatchUpscale(call);
  return { accepted, ...(posted[0] ?? {}) };
}
let req = await sent({ sourceUrl: "/outputs/videos/a.png", kind: "image", scale: 2 });
check("a still asked for 2x posts scale 2 to /api/v1/upscale, by path", req.accepted && req.url === "/api/v1/upscale" && req.body.mode === "fast4x" && req.body.scale === 2
  && req.body.image_path === "/outputs/videos/a.png" && req.body.input_url === undefined, show(req));
req = await sent({ sourceUrl: "/outputs/videos/a.png", kind: "image", scale: 4 });
check("a still asked for 4x posts scale 4", req.body.scale === 4, show(req));
req = await sent({ sourceUrl: "/outputs/videos/a.png", kind: "image" });
check("a still with no choice posts the network's full factor (4)", req.body.scale === gateway.FAST_UPSCALE_SCALE.image && req.body.scale === 4, show(req));
req = await sent({ sourceUrl: "data:image/png;base64,AAAA", kind: "image", scale: 2 });
check("an imported still travels as the picture itself, with its factor", req.body.scale === 2 && req.body.image_b64 === "data:image/png;base64,AAAA" && req.body.image_path === undefined, show(req));
req = await sent({ sourceUrl: "/outputs/videos/clip.mp4", kind: "video", scale: 4 });
check("a clip is always 2x, whatever factor came with the call, and is named rather than sent",
  req.body.scale === 2 && req.body.input_url === "/outputs/videos/clip.mp4" && req.body.image_path === undefined && req.body.image_b64 === undefined, show(req));
req = await sent({ sourceUrl: "/outputs/videos/clip.mp4", kind: "video" });
check("a clip with no factor is 2x", req.body.scale === gateway.FAST_UPSCALE_SCALE.video && req.body.scale === 2, show(req));
check("the size limits the Stage reads match the table this probe checks (8192 px stills)", gateway.FAST_UPSCALE_EDGE.image === EDGE && gateway.FAST_UPSCALE_EDGE.video === 4096);

console.log(failures === 0 ? "ALL PASS" : `${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
