// CPU-only probe for the Studio mirror of DENOISE_NEEDS_INPUT_IMAGE (M458 Z-644, Argon msg-475).
//
//   node tools/ops/probe_denoise_mirror_ui.mjs
//
// The gateway refuses (422) a denoise below 1.0 with no input picture on the families in DENOISE_NEEDS_INPUT_IMAGE
// (backend/app/main.py, check_denoise). The Studio names that refusal before a run is sent, in its own words.
//
//   frontend/src/lib/denoiseInput.ts                       the set, the refusal (continuation.ts shape)
//   frontend/src/components/inspector/InspectorDeck.tsx    the notice beside the slider; both run paths refuse before an item
//
// Exit code 0 = every check passed.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const readSrc = (p) => fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");

const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");
const out = path.join(root, "Temp", `denoiseMirrorProbe.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});
await esbuild.build({
  stdin: { contents: 'export * from "@/lib/denoiseInput";', resolveDir: path.join(frontend, "src"), loader: "ts" },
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

console.log("\n# the set (mirrors the gateway's DENOISE_NEEDS_INPUT_IMAGE)");
const gatewaySrc = readSrc(path.join(root, "backend", "app", "main.py"));
const gatewayLine = gatewaySrc.match(/^DENOISE_NEEDS_INPUT_IMAGE = frozenset\(\{([^}]*)\}\)/m);
const gatewaySet = gatewayLine ? [...gatewayLine[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]).sort() : null;
check("the gateway's set is found in backend/app/main.py", gatewaySet !== null);
check("the Studio's set equals the gateway's set",
  gatewaySet !== null && JSON.stringify([...lib.DENOISE_NEEDS_INPUT_FAMILIES].sort()) === JSON.stringify(gatewaySet),
  `studio ${JSON.stringify(lib.DENOISE_NEEDS_INPUT_FAMILIES)} gateway ${JSON.stringify(gatewaySet)}`);
check("LTX uncensored is in the set, LTX distilled and H3 are not",
  lib.denoiseNeedsInput("ltx25_uncensored") && lib.denoiseNeedsInput("ltx23_uncensored") &&
  !lib.denoiseNeedsInput("ltx25_distilled") && !lib.denoiseNeedsInput("h3_fl2va"));
check("no family and an absent family are not in the set", !lib.denoiseNeedsInput(null) && !lib.denoiseNeedsInput(undefined));

console.log("\n# the refusal (the gateway's rule, term for term)");
check("a partial denoise with no picture is refused on an LTX uncensored family",
  lib.denoiseRefusal(0.5, "ltx25_uncensored", false) !== null);
check("the refusal names the denoise the way the gateway prints it (0.75, not 0.75000)",
  lib.denoiseRefusal(0.75, "ltx23_uncensored", false)?.startsWith("Denoising 0.75 ") === true,
  lib.denoiseRefusal(0.75, "ltx23_uncensored", false));
check("a float slider value prints cleanly (0.15000000000000002 reads 0.15)",
  lib.denoiseRefusal(0.15000000000000002, "ltx25_uncensored", false)?.startsWith("Denoising 0.15 ") === true);
check("the refusal is the Studio's words, not the gateway's 422 text",
  !/text-to-video has no first frame/.test(String(lib.denoiseRefusal(0.5, "ltx25_uncensored", false))) &&
  /attach a first frame/.test(String(lib.denoiseRefusal(0.5, "ltx25_uncensored", false))));
check("a denoise of 1.0 is never refused", lib.denoiseRefusal(1, "ltx25_uncensored", false) === null);
check("a denoise above 1.0 is never refused", lib.denoiseRefusal(1.2, "ltx25_uncensored", false) === null);
check("a partial denoise WITH a picture is allowed (the picture is what it acts on)",
  lib.denoiseRefusal(0.5, "ltx25_uncensored", true) === null);
check("a family outside the set is never refused, even with no picture",
  lib.denoiseRefusal(0.5, "h3_fl2va", false) === null && lib.denoiseRefusal(0.5, "ltx25_distilled", false) === null);
check("no family is never refused", lib.denoiseRefusal(0.5, null, false) === null);

console.log("\n# the deck (InspectorDeck.tsx): the notice, and both run paths refuse before an item");
const deck = readSrc(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"));
const genStart = deck.indexOf("const handleGenerate = ");
const animStart = deck.indexOf("const handleAnimate = ");
const runStart = deck.indexOf("const runPrimary = ");
const genBody = deck.slice(genStart, animStart);
const animBody = deck.slice(animStart, runStart);
check("the notice is computed from the denoise the run sends, the family and the picture",
  /const denoiseNotice = denoiseRefusal\(denoiseInEffect, family, !imagesRefused && Boolean\(rackStart \|\| conditioning\?\.url\)\)/.test(deck));
check("the notice is shown as an alert beside the slider",
  /\{denoiseNotice !== null && \(\s*<p className="deck-note" role="alert">/.test(deck));
const refuseGen = genBody.indexOf("denoiseRefusal(denoiseInEffect, family, Boolean(startImage))");
check("generate refuses the partial denoise before the video item exists",
  // handleGenerate declares the still's item first and the video's last: the refusal sits in the video branch
  refuseGen > 0 && refuseGen < genBody.lastIndexOf("const item: StudioItem") && refuseGen > genBody.indexOf("if (imageMode)"),
  `at ${refuseGen}`);
const refuseAnim = animBody.indexOf("denoiseRefusal(runDenoise, runModel?.engine_family ?? null, !runImagesRefused)");
check("animate refuses the denoise it sends before the item exists, on the core's forced 1.0 or the drawer's value",
  // Z-665 (msg-512): nothing is pinned, so the animate run's denoise is the drawer's; the indexOf is checked against >= 0 too,
  // because -1 (the text missing) is below any index and used to make this pin pass on a deleted line.
  refuseAnim > 0 && animBody.indexOf("const runDenoise = denoisingStrength;") >= 0 &&
  animBody.indexOf("const runDenoise = denoisingStrength;") < refuseAnim &&
  refuseAnim < animBody.indexOf("addItem(item);"), `at ${refuseAnim}`);
check("the deck imports the one helper", /from "@\/lib\/denoiseInput"/.test(deck));

console.log(`\n${failures === 0 ? "probe_denoise_mirror_ui: all passed" : `probe_denoise_mirror_ui: ${failures} failure(s)`}`);
process.exit(failures === 0 ? 0 : 1);
