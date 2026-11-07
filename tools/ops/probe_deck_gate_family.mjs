// CPU-only probe for the Studio gates the deck asks with the checkpoint's engine family (Z-665 pin gap):
//   frontend/src/lib/routeLimits.ts                   routeRefusesImages / routeRefusesCameraMove take the family
//   frontend/src/components/inspector/InspectorDeck.tsx  the selected checkpoint's and the run's own gates pass it
//
//   node tools/ops/probe_deck_gate_family.mjs
//
// A named family on a core route is not refused: the backend routes a frame to the worker with the reason named
// (Z-411, routing.py `_refused_input`), so a gate that loses its family strips the owner's still from the rack
// for a family that takes it. The deck's two image gates were the unpinned ones: a mutant that dropped the family
// from either survived every judge on main (QA, msg-515). This probe pins the call sites and the predicate.

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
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

// one bundle file per process, so probes running side by side (the mutation runner) never share one
const out = path.join(tempDir, `deckGateProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

await esbuild.build({
  stdin: {
    contents: ['export * from "@/lib/routeLimits";'].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: {
    "import.meta.env.DEV": "false",
    "import.meta.env.VITE_ZETHUS_MOCK": '""',
  },
  outfile: out,
  logLevel: "silent",
});

const { routeRefusesImages } = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

// -- 1. the predicate: a named family is not refused on a core route, an unnamed one is ---------------------------
console.log("\n# the image gate answers for the family it is given");
check("a core route with no family named is refused (the conservative side)", routeRefusesImages({ mode: "native" }) === true);
check("...and so is an explicit null family", routeRefusesImages({ mode: "hybrid" }, null) === true);
check("a named family on a native route is not refused (the worker takes the frame)", routeRefusesImages({ mode: "native" }, "ltx25_uncensored") === false);
check("a named H3 family on a hybrid route is not refused", routeRefusesImages({ mode: "hybrid" }, "h3_fl2va") === false);
check("a legacy route refuses nothing, named or not", routeRefusesImages({ mode: "legacy" }) === false && routeRefusesImages({ mode: "legacy" }, "x") === false);
check("a route the gateway did not publish makes no claim", routeRefusesImages(null, "ltx25_uncensored") === false);

// -- 2. the deck asks with the family, on both the selected checkpoint and the run -----------------------------------
console.log("\n# the deck asks the image gate with the family");
const deckSrc = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");
check(
  "the selected checkpoint's image gate is asked with its engine family",
  /const imagesRefused = routeRefusesImages\(selectedModel\?\.route \?\? null, selectedModel\?\.engine_family \?\? null\);/.test(deckSrc),
);
check(
  "the run's own image gate is asked with the family of the checkpoint the run lands on",
  /const runImagesRefused = routeRefusesImages\(runModel\?\.route \?\? null, runModel\?\.engine_family \?\? null\);/.test(deckSrc),
);
const imageCalls = deckSrc.match(/routeRefusesImages\(/g) ?? [];
check("the deck makes exactly the two image gate calls (no ungated third)", imageCalls.length === 2, `${imageCalls.length} call(s)`);

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
