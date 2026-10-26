// CPU-only probe for the Composer's aspect / resolution math
// (frontend/src/lib/imageShape.ts). Bundles the module with the esbuild that
// ships with Vite, then asserts exact sizes, grid snapping and the Auto aspect.
//
//   node tools/ops/probe_image_shape.mjs
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, "imageShape.bundle.mjs");
await esbuild.build({
  entryPoints: [path.join(root, "frontend", "src", "lib", "imageShape.ts")],
  bundle: true,
  format: "esm",
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let failures = 0;
function check(name, actual, expected) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  const ok = a === e;
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   got ${a}  expected ${e}`}`);
}

const shape = (label, tier) => {
  const { width, height } = m.imageShape(m.ratioOfLabel(label), tier);
  return `${width}x${height}`;
};

// --- ratio parsing -----------------------------------------------------
check("ratio 16:9", +m.ratioOfLabel("16:9").toFixed(4), 1.7778);
check("ratio 2.39:1", m.ratioOfLabel("2.39:1"), 2.39);
check("ratio 'auto' is not a ratio", m.ratioOfLabel("auto"), null);
check("ratio '0:5' is not a ratio", m.ratioOfLabel("0:5"), null);
check("ratio 'abc' is not a ratio", m.ratioOfLabel("abc"), null);

// --- tier sizes (pixel budget reshaped by the aspect, snapped to 32) ----
check("1:1 auto", shape("1:1", "auto"), "1024x1024");
check("1:1 1k", shape("1:1", "1k"), "1024x1024");
check("1:1 1.5k", shape("1:1", "1.5k"), "1536x1536");
check("1:1 2k", shape("1:1", "2k"), "2048x2048");
check("16:9 1k", shape("16:9", "1k"), "1376x768");
check("9:16 1k", shape("9:16", "1k"), "768x1376");
check("16:9 2k", shape("16:9", "2k"), "2720x1536");
check("4:3 1k", shape("4:3", "1k"), "1184x896");
check("3:2 1k", shape("3:2", "1k"), "1248x832");
check("2:3 1k", shape("2:3", "1k"), "832x1248");
check("2.39:1 1k", shape("2.39:1", "1k"), "1568x672");
check("3:4 1.5k", shape("3:4", "1.5k"), "1344x1760");

// --- every chip x tier: 32 grid, bounds, pixel budget within 12% ---------
let grid = true;
let bounds = true;
let budget = true;
for (const aspect of m.IMAGE_ASPECTS) {
  for (const tier of m.RESOLUTION_TIERS) {
    const { width, height } = m.imageShape(m.ratioOfLabel(aspect.label), tier.id);
    if (width % 32 !== 0 || height % 32 !== 0) grid = false;
    if (width < 256 || height < 256 || width > 4096 || height > 4096) bounds = false;
    if (Math.abs((width * height) / (tier.edge * tier.edge) - 1) > 0.12) budget = false;
  }
}
check("all chip x tier sizes sit on the 32 grid", grid, true);
check("all chip x tier sizes stay within 256..4096", bounds, true);
check("all chip x tier sizes hold the pixel budget (+-12%)", budget, true);
check("every chip label parses as a ratio", m.IMAGE_ASPECTS.every((a) => m.ratioOfLabel(a.label) !== null), true);

// --- video shapes outside the preset table ------------------------------
const v = (label) => {
  const { width, height } = m.videoShape(m.ratioOfLabel(label));
  return `${width}x${height}`;
};
check("video 16:9 matches the preset", v("16:9"), "832x480");
check("video 1:1 matches the preset", v("1:1"), "640x640");
check("video 3:2 (a still's shape)", v("3:2"), "768x512");

// --- Auto aspect from the prompt -----------------------------------------
const auto = (p) => m.autoAspectFromPrompt(p);
check("auto: plain prompt is square", auto("a red apple on a table"), "1:1");
check("auto: logo", auto("a minimalist logo of a fox"), "1:1");
check("auto: panorama", auto("panoramic view of the alps at dawn"), "2.39:1");
check("auto: skyline", auto("city skyline at dusk"), "16:9");
check("auto: landscape painting", auto("landscape painting of a quiet valley"), "16:9");
check("auto: portrait", auto("portrait of an old fisherman"), "3:4");
check("auto: phone wallpaper", auto("phone wallpaper of neon rain"), "9:16");
check("auto: explicit 16:9", auto("a cat on a sofa, 16:9"), "16:9");
check("auto: explicit 3:2", auto("a cat on a sofa, 3:2"), "3:2");
check("auto: explicit 2.39:1", auto("poster in 2.39:1 anamorphic"), "2.39:1");
check("auto: explicit ratio beats the words", auto("a logo, 9:16"), "9:16");
check("auto: a clock time is not a ratio", auto("meet at 10:30 for coffee"), "1:1");
check("auto: unknown ratio falls back to the words", auto("portrait photo, 5:4"), "3:4");
check("auto: first matching rule wins (logo before banner)", auto("square logo banner"), "1:1");

// --- resolveImageShape -----------------------------------------------------
check("resolve: auto + skyline + 2K", m.resolveImageShape("auto", "2k", "city skyline"),
  { aspectLabel: "16:9", width: 2720, height: 1536 });
check("resolve: explicit chip ignores the prompt", m.resolveImageShape("3:4", "1.5k", "city skyline"),
  { aspectLabel: "3:4", width: 1344, height: 1760 });
check("resolve: unknown label falls back to square", m.resolveImageShape("bogus", "1k", "x"),
  { aspectLabel: "1:1", width: 1024, height: 1024 });

// --- scaleShape (upscale keeps proportions under the limit) -----------------
check("scale: 832x480 doubles", m.scaleShape({ width: 832, height: 480 }, 2, 2048), { width: 1664, height: 960 });
check("scale: 1376x768 is capped, proportions kept", m.scaleShape({ width: 1376, height: 768 }, 2, 2048),
  { width: 2048, height: 1152 });
check("scale: already at the limit stays", m.scaleShape({ width: 2048, height: 2048 }, 2, 2048),
  { width: 2048, height: 2048 });

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
