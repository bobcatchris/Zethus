// CPU-only probe for the stage's "develop" helpers:
//   frontend/src/lib/crc32.ts    must equal the gateway's job hash (binascii.crc32) bit for bit,
//                                or the stale-frame guard in LatentHero would drop live frames
//   frontend/src/lib/develop.ts  the sharpening curve (blur, saturation, zoom)
//
//   node tools/ops/probe_develop.mjs
import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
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

const { crc32 } = await load("crc32");
const dev = await load("develop");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const near = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;

// --- crc32: standard vectors -------------------------------------------------
check("crc32('') = 0", crc32("") === 0, `got ${crc32("")}`);
check("crc32('a') = 0xE8B7BE43", crc32("a") === 0xe8b7be43, `got ${crc32("a").toString(16)}`);
check("crc32('123456789') = 0xCBF43926", crc32("123456789") === 0xcbf43926, `got ${crc32("123456789").toString(16)}`);

// --- crc32 against the gateway's own function, on real-looking and awkward ids ----
const ids = ["stub_068681d9", "zethus_mock_job", "20261025-223025_ltx25", "job-0", "é-ñ-ß-日本語", "x".repeat(300)];
const python = process.env.ZETHUS_PYTHON || "G:\\1ai\\Wan2GP\\wan2gp-env\\Scripts\\python.exe";
let expected = null;
try {
  const code = [
    "import sys, json",
    `sys.path.insert(0, ${JSON.stringify(path.join(root, "backend"))})`,
    "from app.engine.preview import job_id_hash",
    "ids = json.loads(sys.stdin.read())",
    "print(json.dumps([job_id_hash(i) for i in ids]))",
  ].join("\n");
  expected = JSON.parse(
    execFileSync(python, ["-c", code], { input: JSON.stringify(ids), encoding: "utf8", env: { ...process.env, PYTHONIOENCODING: "utf-8" } })
  );
} catch (error) {
  console.log(`SKIP  gateway comparison (python not runnable: ${String(error.message).split("\n")[0]})`);
}
if (expected) {
  ids.forEach((id, index) => {
    const got = crc32(id);
    check(`crc32 == gateway job_id_hash for ${JSON.stringify(id.slice(0, 24))}`, got === expected[index], `got ${got} expected ${expected[index]}`);
  });
}

// --- the develop curve ---------------------------------------------------------
const side = 324;
check("blur at step 0 = 3.5% of the shorter side", near(dev.developBlur(0, side), side * 0.035), `got ${dev.developBlur(0, side)}`);
check("blur at the last step = 0", dev.developBlur(1, side) === 0);
check("blur never negative past the end", dev.developBlur(1.5, side) === 0);
check("blur clamps below zero progress", near(dev.developBlur(-3, side), dev.developBlur(0, side)));
check("blur of a zero-size box = 0", dev.developBlur(0, 0) === 0);
check("blur ignores NaN progress (treated as 0)", near(dev.developBlur(Number.NaN, side), dev.developBlur(0, side)));
let monotonic = true;
let previous = Infinity;
for (let p = 0; p <= 1.0001; p += 0.05) {
  const b = dev.developBlur(p, side);
  if (b > previous + 1e-12) monotonic = false;
  previous = b;
}
check("blur never grows as the render progresses", monotonic);
const halfWay = dev.developBlur(0.5, side) / dev.developBlur(0, side);
check("still soft halfway (about a third of the blur left)", halfWay > 0.3 && halfWay < 0.36, `ratio ${halfWay.toFixed(3)}`);
check("blur scales with the box", near(dev.developBlur(0.2, 648) / dev.developBlur(0.2, 324), 2));

check("saturation starts washed (0.6)", near(dev.developSaturation(0), 0.6));
check("saturation ends full (1)", near(dev.developSaturation(1), 1));
check("saturation is monotonic", dev.developSaturation(0.3) < dev.developSaturation(0.7));

check("no zoom when nothing is blurred", dev.developScale(0, side) === 1);
check("no zoom for a zero-size box", dev.developScale(10, 0) === 1);
const zoom = dev.developScale(dev.developBlur(0, side), side);
check("zoom pushes the blur fringe out of the box (2.4 radii over the side)", near(zoom, 1 + (side * 0.035 * 2.4) / side), `got ${zoom}`);

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
