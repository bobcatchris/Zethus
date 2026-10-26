// CPU-only probe for the inpaint mask editor's pure helpers:
//   frontend/src/lib/maskOps.ts   the mask as a list of operations (strokes, invert, clear), undo history,
//                                 brush geometry, the SVG path the screen and the exported mask both draw
//   frontend/src/lib/maskView.ts  zoom and pan of the picture in the viewport
// The rasterised mask and the SVG layer need a browser; those are checked in the real UI (see BOARD Z-012).
//
//   node tools/ops/probe_mask_ops.mjs
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });

async function load(name) {
  const out = path.join(tempDir, `${name}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [path.join(root, "frontend", "src", "lib", `${name}.ts`)],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

const ops = await load("maskOps");
const view = await load("maskView");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const near = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;

const stroke = (erase = false, points = [[1, 1], [5, 5]], size = 20, hardness = 100) =>
  ({ kind: "stroke", erase, size, hardness, points });

// --- brush geometry -----------------------------------------------------------------------------
check("hard brush: path is as wide as the brush, no blur",
  near(ops.brushWidth(48, 100), 48) && ops.brushFeather(48, 100) === 0,
  `${ops.brushWidth(48, 100)} / ${ops.brushFeather(48, 100)}`);
check("softest brush: path is half as wide, blur sigma = 0.31 x the 24 px rim",
  near(ops.brushWidth(48, 0), 24) && near(ops.brushFeather(48, 0), 24 * ops.FEATHER_RATIO),
  `${ops.brushWidth(48, 0)} / ${ops.brushFeather(48, 0)}`);
check("hardness is clamped to 0..100 and NaN reads as 0",
  near(ops.brushWidth(48, 400), 48) && near(ops.brushWidth(48, -5), 24) && near(ops.brushWidth(48, NaN), 24));
check("softer means wider blur and a narrower path, monotonic over hardness",
  [100, 75, 50, 25, 0].every((h, i, a) => i === 0 || (ops.brushFeather(40, h) > ops.brushFeather(40, a[i - 1])
    && ops.brushWidth(40, h) < ops.brushWidth(40, a[i - 1]))));
// the path's 50 % point sits at the middle of the brush's ramp: radius r0 + rim/2
const r0 = (40 / 2) * 0.5, rim = (40 / 2) * 0.5;
check("brush path edge = middle of the soft rim", near(ops.brushWidth(40, 50) / 2, r0 + rim / 2));

// --- path data ------------------------------------------------------------------------------------
check("no points: empty path", ops.strokePathData([]) === "");
check("one point: a zero-length stroke (a dot with round caps)", ops.strokePathData([[10, 20]]) === "M10 20h0.01",
  ops.strokePathData([[10, 20]]));
check("two points: a line", ops.strokePathData([[10, 20], [30, 40]]) === "M10 20L30 40");
check("three points: one curve through the middle point's midpoint, then a line to the end",
  ops.strokePathData([[0, 0], [10, 0], [20, 0]]) === "M0 0Q10 0 15 0L20 0", ops.strokePathData([[0, 0], [10, 0], [20, 0]]));
check("four points: curves through each interior point",
  ops.strokePathData([[0, 0], [10, 0], [20, 0], [30, 0]]) === "M0 0Q10 0 15 0Q20 0 25 0L30 0");
check("coordinates are rounded to 2 decimals", ops.strokePathData([[1.23456, 2.98765], [3, 4]]) === "M1.23 2.99L3 4");
check("a scale maps the points to another grid (the exported mask's) without touching the stroke",
  ops.strokePathData([[10, 20], [30, 40]], 0.5) === "M5 10L15 20");
const pts = [[3, 3], [9, 12], [20, 8], [31, 40], [50, 50]];
check("the same stroke at half size is the same path, halved", (() => {
  const full = ops.strokePathData(pts).match(/-?\d+(\.\d+)?/g).map(Number);
  const half = ops.strokePathData(pts, 0.5).match(/-?\d+(\.\d+)?/g).map(Number);
  return full.length === half.length && full.every((v, i) => Math.abs(v * 0.5 - half[i]) <= 0.01);
})());

// --- operations -----------------------------------------------------------------------------------
check("liveOps: no Clear keeps everything", ops.liveOps([stroke(), { kind: "invert" }]).length === 2);
check("liveOps: a Clear throws away everything before it",
  ops.liveOps([stroke(), { kind: "clear" }, stroke(true)]).length === 1 && ops.liveOps([stroke(), { kind: "clear" }, stroke(true)])[0].erase === true);
check("liveOps: the last Clear wins", ops.liveOps([stroke(), { kind: "clear" }, stroke(), { kind: "clear" }]).length === 0);
check("mayHavePaint: nothing, an eraser alone and a cleared mask are empty",
  !ops.mayHavePaint([]) && !ops.mayHavePaint([stroke(true)]) && !ops.mayHavePaint([stroke(), { kind: "clear" }]));
check("mayHavePaint: a brush stroke is paint", ops.mayHavePaint([stroke()]));
check("mayHavePaint: invert of nothing is everything, twice is nothing again",
  ops.mayHavePaint([{ kind: "invert" }]) && !ops.mayHavePaint([{ kind: "invert" }, { kind: "invert" }]));
check("mayHavePaint: paint after a Clear counts, paint before it does not",
  ops.mayHavePaint([stroke(), { kind: "clear" }, { kind: "invert" }]) && !ops.mayHavePaint([stroke(), { kind: "clear" }, stroke(true)]));

// --- history ----------------------------------------------------------------------------------------
let h = ops.EMPTY_HISTORY;
check("history: undo and redo on an empty history change nothing", ops.undoOp(h) === h && ops.redoOp(h) === h);
const a = stroke(false), b = stroke(true), c = { kind: "invert" };
h = ops.commitOp(ops.commitOp(ops.commitOp(h, a), b), c);
check("history: commits append in order", h.ops.length === 3 && h.ops[0] === a && h.ops[2] === c && h.redo.length === 0);
h = ops.undoOp(ops.undoOp(h));
check("history: two undos leave the first operation and park two for redo",
  h.ops.length === 1 && h.ops[0] === a && h.redo.length === 2 && h.redo[1] === b, JSON.stringify(h.redo.map((o) => o.kind)));
h = ops.redoOp(h);
check("history: redo brings back the most recently undone (the second operation)", h.ops.length === 2 && h.ops[1] === b && h.redo.length === 1);
h = ops.commitOp(h, stroke(false, [[9, 9]]));
check("history: a new operation ends redo", h.redo.length === 0 && h.ops.length === 3);
const before = ops.commitOp(ops.EMPTY_HISTORY, a);
ops.undoOp(before); ops.commitOp(before, b);
check("history: operations are immutable (the earlier history is untouched)", before.ops.length === 1 && before.redo.length === 0);

// --- points -----------------------------------------------------------------------------------------
const line = [];
check("pushPoint: the first point is always kept", ops.pushPoint(line, [0, 0], 1) === true && line.length === 1);
check("pushPoint: a point closer than the gap is dropped", ops.pushPoint(line, [0.5, 0.5], 1) === false && line.length === 1);
check("pushPoint: a point at the gap is kept", ops.pushPoint(line, [1, 0], 1) === true && line.length === 2);
check("pushPoint: the gap is measured from the last kept point, so a slow drag still advances",
  (() => { const l = [[0, 0]]; let kept = 0; for (let i = 1; i <= 20; i++) kept += ops.pushPoint(l, [i * 0.2, 0], 1) ? 1 : 0; return kept === 4 && l.length === 5; })());

// --- export size and emptiness ------------------------------------------------------------------------
check("maskSize: a picture inside the cap keeps its size", JSON.stringify(ops.maskSize(1024, 768, 1536)) === JSON.stringify({ width: 1024, height: 768 }));
check("maskSize: a larger picture is scaled so the long edge is the cap",
  JSON.stringify(ops.maskSize(4096, 2048, 1536)) === JSON.stringify({ width: 1536, height: 768 }));
check("maskSize: never below 1 px", ops.maskSize(5000, 1, 1536).height === 1 && ops.maskSize(0, 0, 1536).width >= 1);
const empty = new Uint8ClampedArray(4 * 16 * 16).map((_, i) => (i % 4 === 3 ? 255 : 0));
check("rasterIsEmpty: an all-black mask is empty", ops.rasterIsEmpty(empty));
const one = empty.slice(); one[4 * 37] = 255;
check("rasterIsEmpty: one white pixel is not", !ops.rasterIsEmpty(one));
const faint = empty.slice(); faint[4 * 10] = 16;
const brighter = empty.slice(); brighter[4 * 10] = 17;
check("rasterIsEmpty: grey up to the threshold is noise, above it is paint", ops.rasterIsEmpty(faint) && !ops.rasterIsEmpty(brighter));

// --- view ---------------------------------------------------------------------------------------------
const vp = { width: 1000, height: 600 };
const big = { width: 2000, height: 1000 };
const small = { width: 100, height: 100 };
check("fitScale: the whole picture fits inside the viewport minus its margin", near(view.fitScale(vp, big), (1000 - 48) / 2000),
  String(view.fitScale(vp, big)));
check("fitScale: a small picture is enlarged, but no more than 2x", view.fitScale(vp, small) === 2);
check("fitScale: an empty picture falls back to 1", view.fitScale(vp, { width: 0, height: 0 }) === 1);
const lim = view.zoomLimits(0.5);
check("zoomLimits: from fitted to 16x deeper, with a floor of 8 screen px per picture px",
  lim.min === 0.5 && lim.max === 8 && view.zoomLimits(2).max === 32);
const fitted = view.fitView(vp, big);
check("fitView: the fitted picture is centred", near(fitted.x, (1000 - 2000 * fitted.scale) / 2) && near(fitted.y, (600 - 1000 * fitted.scale) / 2));
check("clampView: a picture smaller than the viewport cannot be moved off centre",
  (() => { const v = view.clampView({ scale: 1, x: 400, y: -90 }, vp, small); return near(v.x, 450) && near(v.y, 250); })());
check("clampView: a zoomed picture can be dragged a little past its edges, no further", (() => {
  const right = view.clampView({ scale: 2, x: 9999, y: 0 }, vp, big);       // 4000 px wide in a 1000 px viewport
  const left = view.clampView({ scale: 2, x: -9999, y: 0 }, vp, big);
  return near(right.x, 48) && near(left.x, 1000 - 4000 - 48);
})());

// zooming keeps the point under the cursor where it was
const start = view.clampView({ scale: 1, x: -400, y: -200 }, vp, big);
const anchor = { x: 520, y: 310 };
const pictureBefore = view.toContent(start, anchor.x, anchor.y);
const zoomed = view.zoomAt(start, 1.6, anchor, view.zoomLimits(fitted.scale), vp, big);
const pictureAfter = view.toContent(zoomed, anchor.x, anchor.y);
check("zoomAt: the picture point under the cursor stays under it",
  near(zoomed.scale, 1.6) && near(pictureBefore[0], pictureAfter[0], 1e-6) && near(pictureBefore[1], pictureAfter[1], 1e-6),
  `${pictureBefore} -> ${pictureAfter}`);
const limits2 = view.zoomLimits(fitted.scale);
check("zoomAt: held between fitted and the deepest zoom",
  near(view.zoomAt(start, 1e6, anchor, limits2, vp, big).scale, limits2.max)
    && near(view.zoomAt(start, 1e-6, anchor, limits2, vp, big).scale, limits2.min));
check("zoomAt: a nonsense factor changes nothing", near(view.zoomAt(start, NaN, anchor, limits2, vp, big).scale, start.scale)
  && near(view.zoomAt(start, -3, anchor, limits2, vp, big).scale, start.scale));
const toActual = view.zoomTo(fitted, 1, limits2, vp, big);
check("zoomTo: an absolute scale around the middle of the viewport",
  near(toActual.scale, 1) && near(view.toContent(toActual, 500, 300)[0], view.toContent(fitted, 500, 300)[0], 1e-6));
check("panBy: moves the picture by the drag, clamped", (() => {
  const v = view.panBy({ scale: 2, x: 0, y: 0 }, 30, 20, vp, big);
  const far = view.panBy({ scale: 2, x: 0, y: 0 }, 5000, 5000, vp, big);
  return near(v.x, 30) && near(v.y, 20) && near(far.x, 48) && near(far.y, 48);
})());
const some = { scale: 1.7, x: -123, y: 45 };
const p = view.toContent(some, 400, 250);
check("toContent: inverse of the view transform", near(p[0] * some.scale + some.x, 400) && near(p[1] * some.scale + some.y, 250));

// --- two fingers ---------------------------------------------------------------------------------------
const pinchA = view.pinchOf({ x: 100, y: 100 }, { x: 300, y: 100 });
check("pinchOf: the midpoint and the distance between two fingers",
  near(pinchA.x, 200) && near(pinchA.y, 100) && near(pinchA.distance, 200), JSON.stringify(pinchA));
check("pinchOf: the distance is straight-line, not per axis", near(view.pinchOf({ x: 0, y: 0 }, { x: 30, y: 40 }).distance, 50));
const grip = view.clampView({ scale: 1, x: -400, y: -200 }, vp, big);
const pinchLimits = view.zoomLimits(fitted.scale);
// fingers spread from 200 px to 320 px apart, midpoint fixed: zoom 1.6x around it, the picture point under it stays put
const spread = view.pinchView(grip, pinchA, { x: 200, y: 100, distance: 320 }, pinchLimits, vp, big);
const under0 = view.toContent(grip, pinchA.x, pinchA.y);
const under1 = view.toContent(spread, 200, 100);
check("pinchView: spreading the fingers zooms by the ratio of the distances, around the midpoint",
  near(spread.scale, 1.6) && near(under0[0], under1[0], 1e-6) && near(under0[1], under1[1], 1e-6), `${spread.scale} ${under0} -> ${under1}`);
// fingers keep their distance and slide 60 px right, 25 px down: the picture moves with them
const slid = view.pinchView(grip, pinchA, { x: 260, y: 125, distance: 200 }, pinchLimits, vp, big);
check("pinchView: sliding both fingers together pans without zooming",
  near(slid.scale, 1) && near(slid.x, grip.x + 60) && near(slid.y, grip.y + 25), JSON.stringify(slid));
// both at once (no clamping involved): the point under the old midpoint ends under the new one
const both = view.pinchView(grip, pinchA, { x: 260, y: 125, distance: 140 }, pinchLimits, vp, big);
const bothFrom = view.toContent(grip, pinchA.x, pinchA.y);
const bothTo = view.toContent(both, 260, 125);
check("pinchView: pinching while sliding keeps the point that was under the fingers under them",
  near(both.scale, 0.7) && near(bothFrom[0], bothTo[0], 1e-6) && near(bothFrom[1], bothTo[1], 1e-6),
  `${both.scale} ${bothFrom} -> ${bothTo}`);
check("pinchView: held between fitted and the deepest zoom",
  near(view.pinchView(grip, pinchA, { x: 200, y: 100, distance: 2e6 }, pinchLimits, vp, big).scale, pinchLimits.max)
    && near(view.pinchView(grip, pinchA, { x: 200, y: 100, distance: 1e-3 }, pinchLimits, vp, big).scale, pinchLimits.min));
check("pinchView: two fingers on one spot cannot zoom (no distance to compare), they still pan",
  (() => {
    const v = view.pinchView(grip, { x: 200, y: 100, distance: 0 }, { x: 230, y: 110, distance: 40 }, pinchLimits, vp, big);
    return near(v.scale, 1) && near(v.x, grip.x + 30) && near(v.y, grip.y + 10);
  })());
check("pinchView: the picture stays where it can be seen", (() => {
  const v = view.pinchView(grip, pinchA, { x: 5200, y: 4100, distance: 200 }, pinchLimits, vp, big);
  return near(v.x, 48) && near(v.y, 48);
})());

// --- wheel ---------------------------------------------------------------------------------------------
check("wheelFactor: no movement, no zoom", view.wheelFactor(0, 0, false) === 1);
check("wheelFactor: scrolling up zooms in, down zooms out", view.wheelFactor(-100, 0, false) > 1 && view.wheelFactor(100, 0, false) < 1);
check("wheelFactor: a notch of a mouse wheel is a modest step",
  view.wheelFactor(-100, 0, false) > 1.1 && view.wheelFactor(-100, 0, false) < 1.3, String(view.wheelFactor(-100, 0, false)));
check("wheelFactor: a pinch (ctrl) and line-mode wheels zoom further per unit",
  view.wheelFactor(-10, 0, true) > view.wheelFactor(-10, 0, false) && view.wheelFactor(-3, 1, false) > view.wheelFactor(-3, 0, false));
check("wheelFactor: one event never more than doubles or halves", view.wheelFactor(-1e5, 0, false) === 2 && view.wheelFactor(1e5, 0, false) === 0.5);

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
