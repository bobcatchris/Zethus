// CPU-only probe for the H3 conditioning rack (Z-133): the exact `size_snap` shapes, the exact 17 + 5k frame
// presets, the first/last-frame slots, and the 360 px width budget.
//
//   node tools/ops/probe_h3_rack.mjs
//
// What it checks, and why each check is a measurement rather than a restatement:
//
//   1. The three shapes. Every side must be a multiple of 16 (`size_snap` in `native/manifests/h3_fl2va.json`),
//      and the three the rack offers are 832x480, 1280x720 and 480x832 - read off the exported table, not off
//      the component's markup.
//   2. The four lengths. 22, 47, 72 and 122 frames, each satisfying `17 + 5k`; 45 is not on the lattice and the
//      probe proves the rack cannot offer it: it is absent from the presets, `snapH3Frames(45)` does not return
//      45, and no `clipOptions` row for an H3 grid produces 45 for any 1..10 s request.
//   3. The rack's own state machine: the two ends swap and clear independently, and the shape/length choices
//      are the presets' own spellings.
//   4. The 360 px budget, against `frontend/src/index.css`: the grid must be `repeat(2, minmax(0, 1fr))`, the
//      pick must be `min-width: 0`, and the arithmetic must close at 360 with no fixed slot width anywhere.
//
// No browser and no GPU: the layout is checked as the stylesheet's own numbers plus the grid the component
// uses. Exit code 0 = every check passed.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const out = path.join(root, "Temp", `h3RackProbe.${process.pid}.bundle.mjs`);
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
      'export * from "@/lib/clipLength";',
      'export * from "@/lib/conditioning";',
      'export * from "@/store/useRackStore";',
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

console.log("== H3 shape presets: size_snap = 16 ==");
const shapes = lib.H3_SIZE_PRESETS;
check("the rack offers exactly three shapes", shapes.length === 3, show(shapes.map((s) => s.id)));
check(
  "the shapes are 832x480, 1280x720 and 480x832",
  show(shapes.map((s) => s.id).sort()) === show(["1280x720", "480x832", "832x480"]),
  show(shapes.map((s) => s.id))
);
check(
  `every side is a multiple of ${lib.H3_SIZE_SNAP}`,
  shapes.every((s) => s.width % lib.H3_SIZE_SNAP === 0 && s.height % lib.H3_SIZE_SNAP === 0),
  show(shapes.map((s) => `${s.width}x${s.height}`))
);
check(
  "every preset passes the rack's own isH3Shape guard",
  shapes.every((s) => lib.isH3Shape(s.width, s.height))
);
check(
  "the aspects are 16:9, 16:9 and 9:16",
  show(shapes.filter((s) => s.aspect === "16:9").length) === "2" &&
    shapes.find((s) => s.id === "480x832")?.aspect === "9:16",
  show(shapes.map((s) => `${s.id}=${s.aspect}`))
);
// 1280x720 is exactly 16:9. 832x480 is not: it is the family's own 0.4 MP landscape shape, which rounds to
// 832 wide on the 16 px grid (an exact 16:9 at 480 tall would be 853). It is the shape the timings are
// measured at and the shape the composer's own "16:9" already resolves to, so it is offered as-is - the probe
// asserts how far off it is rather than pretending it is exact.
check("1280x720 is 16:9 to the pixel", Math.abs(1280 / 720 - 16 / 9) < 1e-9);
check(
  "832x480 is the 0.4 MP landscape shape, within 3% of 16:9",
  Math.abs(832 / 480 - 16 / 9) / (16 / 9) < 0.03,
  String(832 / 480)
);
const landscape = shapes.find((s) => s.id === "832x480");
const portrait = shapes.find((s) => s.id === "480x832");
check(
  "480x832 is 832x480 transposed (the portrait twin, not a second shape)",
  landscape !== undefined &&
    portrait !== undefined &&
    portrait.width === landscape.height &&
    portrait.height === landscape.width,
  `${landscape?.id} / ${portrait?.id}`
);
check(
  "480x832 is within 3% of 9:16",
  Math.abs(480 / 832 - 9 / 16) / (9 / 16) < 0.03,
  String(480 / 832)
);

check("snapTo16(833) is 832", lib.snapTo16(833) === 832, String(lib.snapTo16(833)));
check("snapTo16(840) is 848 (half a snap rounds up)", lib.snapTo16(840) === 848, String(lib.snapTo16(840)));
check("snapTo16(0) is one snap, never 0", lib.snapTo16(0) === lib.H3_SIZE_SNAP, String(lib.snapTo16(0)));
check(
  "a snapped shape is always a legal H3 shape",
  [833, 1001, 1279, 481].every((w) => {
    const snapped = lib.snapShape(w, w + 7);
    return lib.isH3Shape(snapped.width, snapped.height);
  })
);
check("an off-grid shape is refused (833x480)", lib.isH3Shape(833, 480) === false);
check("a preset is found by id", lib.sizePresetById("1280x720")?.width === 1280);
check("an unknown id finds nothing", lib.sizePresetById("640x384") === null);
check("a preset is found by its pixels", lib.sizePresetFor(480, 832)?.id === "480x832");
check("a non-preset shape finds nothing", lib.sizePresetFor(640, 640) === null);
check("shapeId spells the wire's shape", lib.shapeId(832, 480) === "832x480", lib.shapeId(832, 480));

console.log("\n== H3 frame presets: 17 + 5k, never 45 ==");
const frames = lib.H3_FRAME_PRESETS;
check("the rack offers exactly four lengths", frames.length === 4, show(frames.map((f) => f.frames)));
check(
  "the lengths are 22, 47, 72 and 122 frames",
  show(frames.map((f) => f.frames)) === show([22, 47, 72, 122]),
  show(frames.map((f) => f.frames))
);
check(
  "each length satisfies 17 + 5k",
  frames.every((f) => lib.isH3Frames(f.frames) && (f.frames - 17) % 5 === 0),
  show(frames.map((f) => `${f.frames}-17=${f.frames - 17}`))
);
check(
  "45 is off the lattice (45 - 17 = 28 is not a multiple of 5)",
  lib.isH3Frames(45) === false && (45 - 17) % 5 !== 0
);
check(
  "45 is not one of the presets, and the off-lattice list names it",
  !frames.some((f) => f.frames === 45) && lib.H3_OFF_LATTICE_FRAMES.includes(45)
);
check("snapH3Frames(45) never returns 45", lib.snapH3Frames(45) !== 45, String(lib.snapH3Frames(45)));
check("snapH3Frames(45) is 47 (the nearest lattice point)", lib.snapH3Frames(45) === 47, String(lib.snapH3Frames(45)));
check("snapH3Frames(1) is the minimum, 17", lib.snapH3Frames(1) === 17, String(lib.snapH3Frames(1)));
check("snapH3Frames(200) is 202", lib.snapH3Frames(200) === 202, String(lib.snapH3Frames(200)));
check(
  "every snapped count is on the lattice",
  Array.from({ length: 400 }, (_, i) => i).every((n) => lib.isH3Frames(lib.snapH3Frames(n)))
);
check(
  "the durations are the counts at 24 fps, to a tenth",
  frames.every((f) => Math.abs(f.frames / lib.H3_FPS - f.seconds) <= 0.05),
  show(frames.map((f) => `${f.frames}f=${f.frames / lib.H3_FPS}s vs ${f.seconds}`))
);
check(
  "22f reads 0.9 s, 47f 2.0 s, 72f 3.0 s, 122f 5.1 s",
  show(frames.map((f) => f.seconds)) === show([0.9, 2, 3, 5.1]),
  show(frames.map((f) => f.seconds))
);
check("h3Seconds(122) is 5.1", lib.h3Seconds(122) === 5.1, String(lib.h3Seconds(122)));
check("a preset is found by its count", lib.framePresetFor(47)?.seconds === 2);
check("a count off the lattice finds no preset", lib.framePresetFor(45) === null);
check("the chip label carries the count and the duration", lib.framePresetLabel(frames[0]) === "22f · 0.9 s", lib.framePresetLabel(frames[0]));

console.log("\n== the length chips never ask for 45 ==");
// The family's own grid, as the gateway lists it for MiniMax H3 (24 fps, 17 + 5k, shortest 22).
const h3Clip = { fps: 24, frame_step: 5, frame_offset: 17, min_frames: 22 };
const rows = lib.clipOptions(h3Clip);
check("the length chips list no 45-frame row", !rows.some((r) => r.frames === 45), show(rows.map((r) => r.frames)));
check(
  "the chips do list 22, 47, 72 and 122",
  [22, 47, 72, 122].every((n) => rows.some((r) => r.frames === n)),
  show(rows.map((r) => r.frames))
);
check(
  "every chip row is on the lattice",
  rows.every((r) => lib.isH3Frames(r.frames)),
  show(rows.map((r) => r.frames))
);
const badSeconds = [];
for (let s = 1; s <= 10; s += 1) {
  const n = lib.clipChoice(h3Clip, s).frames;
  if (!lib.isH3Frames(n) || n === 45) badSeconds.push(`${s}s -> ${n}`);
}
check("1..10 s on the H3 grid never lands on 45 or off the lattice", badSeconds.length === 0, badSeconds.join(", "));
check("5 s is 122 frames on the H3 grid", lib.clipChoice(h3Clip, 5).frames === 122, String(lib.clipChoice(h3Clip, 5).frames));

console.log("\n== the rack's two ends (Z-133 swap / clear) ==");
const rack = lib.useRackStore;
rack.getState().clear();
check("a fresh rack is empty", rack.getState().startUrl === null && rack.getState().endUrl === null);
check("a fresh rack pins no shape and no length", rack.getState().shape === null && rack.getState().frames === null);
check("swapping two empty slots stays empty", show(lib.swapEnds({ startUrl: null, endUrl: null })) === show({ startUrl: null, endUrl: null }));

rack.getState().setStart("data:image/png;base64,AAAA");
rack.getState().setEnd("data:image/png;base64,BBBB");
check("both slots hold what was dropped", rack.getState().startUrl?.endsWith("AAAA") === true && rack.getState().endUrl?.endsWith("BBBB") === true);
rack.getState().swap();
check(
  "swap exchanges the two ends",
  rack.getState().startUrl?.endsWith("BBBB") === true && rack.getState().endUrl?.endsWith("AAAA") === true,
  `${rack.getState().startUrl} / ${rack.getState().endUrl}`
);
rack.getState().swap();
check("swapping twice restores the first order", rack.getState().startUrl?.endsWith("AAAA") === true);
rack.getState().clearEnd("start");
check("clearing the first end leaves the last one alone", rack.getState().startUrl === null && rack.getState().endUrl !== null);
rack.getState().clearEnd("end");
check("clearing the last end empties it", rack.getState().endUrl === null);

rack.getState().setEnd("data:image/png;base64,CCCC");
rack.getState().swap();
check(
  "swapping one filled slot moves it to the other side",
  rack.getState().startUrl?.endsWith("CCCC") === true && rack.getState().endUrl === null
);

rack.getState().setShape("1280x720");
rack.getState().setFrames(122);
check("the shape choice is the preset's own id", rack.getState().shape === "1280x720");
check("the length choice is a lattice count", rack.getState().frames === 122 && lib.isH3Frames(122));
rack.getState().clear();
check(
  "clear empties the slots and both H3 choices",
  rack.getState().startUrl === null &&
    rack.getState().endUrl === null &&
    rack.getState().shape === null &&
    rack.getState().frames === null
);

console.log("\n== the 360 px budget ==");
const content = lib.rackContentWidth();
const column = lib.rackColumnWidth();
check("the budget is measured at 360 px", lib.RACK_NARROW_VIEWPORT_PX === 360);
check(
  "the rack's content width is 360 minus the deck's padding and border",
  content === 360 - 32 - 1,
  String(content)
);
check(
  "two 1fr columns plus the gap fill that width exactly, so nothing overflows",
  Math.abs(column * 2 + lib.RACK_GAP_PX - content) < 1e-9,
  `${column} x2 + ${lib.RACK_GAP_PX} vs ${content}`
);
check("one column is at least 140 px at 360, so a slot stays legible", column >= 140, String(column));

const css = fs.readFileSync(path.join(frontend, "src", "index.css"), "utf8");
function rule(selector) {
  const at = css.indexOf(`\n  ${selector} {`);
  if (at < 0) return "";
  const end = css.indexOf("\n  }", at);
  return css.slice(at, end);
}
const rackRule = rule(".rack");
check("the stylesheet makes .rack a grid", /display:\s*grid/.test(rackRule), rackRule.trim().split("\n")[0]);
check(
  "its columns are repeat(2, minmax(0, 1fr)): the tracks shrink to the container",
  /grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/.test(rackRule),
  rackRule.replace(/\s+/g, " ")
);
check("the grid itself has min-width: 0", /min-width:\s*0/.test(rackRule));
check(
  "the control clip spans both columns",
  /grid-column:\s*1\s*\/\s*-1/.test(rule(".rack-slot.wide")),
  rule(".rack-slot.wide").replace(/\s+/g, " ")
);
check("a slot may shrink (min-width: 0)", /min-width:\s*0/.test(rule(".rack-slot")));
const pickRule = rule(".rack-pick");
check("the pick may shrink (min-width: 0)", /min-width:\s*0/.test(pickRule));
check("the pick clips instead of spilling", /overflow:\s*hidden/.test(pickRule));
check("the label truncates with an ellipsis", /text-overflow:\s*ellipsis/.test(rule(".rack-pick span")));
check(
  "no fixed slot width is left behind to push the row out",
  !/\.rack-slot \.rack-pick\s*\{[^}]*min-width:\s*1[0-9][0-9]px/.test(css)
);
check(
  "the receipt is a fixed panel narrower than the viewport (360 - 32)",
  /width:\s*min\(320px,\s*calc\(100vw - 32px\)\)/.test(rule(".receipt")),
  rule(".receipt").replace(/\s+/g, " ")
);
check("the chip rows wrap rather than overflow", /flex-wrap:\s*wrap/.test(rule(".chips")));

console.log("\n== the rack's family list is the engine's, not a hand-kept copy ==");
// The rack decides which checkpoints get the shape/length chips from `H3_FAMILIES`. That list must be exactly
// the families the engine itself grids: every FAMILY_SPECS entry declaring `size_snap: 16` and
// `frame_formula: (17, 5)`. Compared both ways, so a new H3 family cannot silently ship without its chips and
// the rack cannot offer a lattice to a family that would round it.
const bridgeSrc = fs.readFileSync(path.join(root, "backend", "app", "engine", "engine_bridge.py"), "utf8");
function familyBlocks(text) {
  const blocks = {};
  const re = /"(h3_[a-z0-9_]+)"\s*:\s*\{/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    let i = re.lastIndex - 1;
    let depth = 0;
    let end = -1;
    for (; i < text.length; i += 1) {
      if (text[i] === "{") depth += 1;
      else if (text[i] === "}") {
        depth -= 1;
        if (depth === 0) {
          end = i;
          break;
        }
      }
    }
    if (end > 0) blocks[m[1]] = text.slice(m.index, end + 1);
  }
  return blocks;
}
const blocks = familyBlocks(bridgeSrc);
const gridded = Object.entries(blocks)
  .filter(([, body]) => /"size_snap":\s*16\b/.test(body) && /"frame_formula":\s*\(17,\s*5\)/.test(body))
  .map(([family]) => family)
  .sort();
check("the engine's H3 grids were found in engine_bridge.py", gridded.length >= 2, show(gridded));
check(
  "every family the engine grids on 16 / 17+5 is in the rack's H3_FAMILIES",
  gridded.every((family) => lib.isH3Family(family)),
  `engine=${show(gridded)} rack=${show([...lib.H3_FAMILIES])}`
);
check(
  "the rack pins no family the engine does not grid",
  lib.H3_FAMILIES.every((family) => gridded.includes(family)),
  `rack=${show([...lib.H3_FAMILIES])} engine=${show(gridded)}`
);
check(
  "the two lists are the same set",
  show([...lib.H3_FAMILIES].sort()) === show(gridded),
  `rack=${show([...lib.H3_FAMILIES].sort())} engine=${show(gridded)}`
);
check(
  "the 8-step FastH3 student is one of them (dual-model directive 19:30)",
  lib.isH3Family("h3_fasth3_omni"),
  show([...lib.H3_FAMILIES])
);
check(
  "a non-H3 video family is not",
  !lib.isH3Family("wan22") && !lib.isH3Family("ltx25_distilled") && !lib.isH3Family(null)
);
// FastH3 Omni is reference-to-video: it is in none of the gateway's conditioning sets, so the rack must keep
// both frame slots disabled for it while still offering the grid chips (the two rules are independent).
const mainPy = fs.readFileSync(path.join(root, "backend", "app", "main.py"), "utf8");
const endSet = /CONDITIONING_IMAGE_END\s*=\s*\{([^}]*)\}/.exec(mainPy);
const endFamilies = endSet ? [...endSet[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]) : [];
check("the gateway's last-frame set was found", endFamilies.length > 0, show(endFamilies));
check(
  "FastH3 Omni takes no last frame, so the rack must not offer one",
  !endFamilies.includes("h3_fasth3_omni")
);
const rackSource = fs.readFileSync(
  path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx"),
  "utf8"
);
const endMirror = /const END_FAMILIES = new Set\(\[([^\]]*)\]\)/.exec(rackSource);
const rackEndFamilies = endMirror ? [...endMirror[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]) : [];
check(
  "the rack's last-frame list mirrors the gateway's",
  show(rackEndFamilies.sort()) === show([...endFamilies].sort()),
  `rack=${show(rackEndFamilies)} gateway=${show(endFamilies)}`
);
check(
  "an H3 model without a last frame is refused in the checkpoint's own words",
  /reference-to-video: it takes no last frame/.test(rackSource)
);

console.log("\n== the component offers only the lattice ==");
const rackSrc = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx"), "utf8");
check("the rack renders its lengths from H3_FRAME_PRESETS", /H3_FRAME_PRESETS\.map/.test(rackSrc));
check("the rack renders its shapes from H3_SIZE_PRESETS", /H3_SIZE_PRESETS\.map/.test(rackSrc));
check("no hardcoded 45-frame chip in the rack", !/["'`]45f["'`]/.test(rackSrc) && !/frames:\s*45\b/.test(rackSrc));
check("the rack has a first-frame slot (image_start)", /setStart/.test(rackSrc) && /First frame/.test(rackSrc));
check("the rack has a last-frame slot (image_end)", /setEnd/.test(rackSrc) && /Last frame/.test(rackSrc));
check("both slots accept a dropped picture", (rackSrc.match(/onDrop=\{dropOn\(/g) ?? []).length === 2);
check("the rack offers a swap control", /onClick=\{swap\}/.test(rackSrc));
check("each end clears on its own", /clearEnd\("start"\)/.test(rackSrc) && /clearEnd\("end"\)/.test(rackSrc));

console.log(`\n${failures === 0 ? "PASS" : "FAIL"}  probe_h3_rack: ${failures} failure${failures === 1 ? "" : "s"}`);
process.exit(failures === 0 ? 0 : 1);
