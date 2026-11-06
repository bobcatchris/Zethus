// CPU-only probe for the Continue Video surface (Z-646 Studio half, msg-472 placement: beside the conditioning rack).
//
//   node tools/ops/probe_continue_surface_ui.mjs
//
//   frontend/src/lib/continuation.ts                       the upload source, the fields, the refusals
//   frontend/src/store/useContinuationStore.ts             the choice the panel writes and the runs read
//   frontend/src/components/inspector/ContinuePanel.tsx    the surface: source chooser, truncate, refusal line
//   frontend/src/components/inspector/InspectorDeck.tsx    the panel's render site; both run paths refuse before an item
//                                                          exists and send the continuation fields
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
const out = path.join(root, "Temp", `continueSurfaceProbe.${process.pid}.bundle.mjs`);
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
    contents: 'export * from "@/lib/continuation"; export { useContinuationStore } from "@/store/useContinuationStore";',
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

console.log("\n# the store (the choice the panel writes and the runs read)");
const store = lib.useContinuationStore;
store.getState().reset();
check("the default is no continuation", store.getState().source === "none" && store.getState().truncate === 0);
store.getState().setUpload("data:video/mp4;base64,AAAA", "clip.mp4");
check("an upload sets the upload source and keeps its name", store.getState().source === "upload" && store.getState().uploadName === "clip.mp4");
store.getState().setVideoPath("/outputs/videos/a.mp4");
check("a path sets the path source", store.getState().source === "path" && store.getState().videoPath === "/outputs/videos/a.mp4");
store.getState().setTruncate(-12.7);
check("the truncate is a whole number (-12.7 becomes -12)", store.getState().truncate === -12);
store.getState().setTruncate(Number.NaN);
check("a non-number truncate becomes 0", store.getState().truncate === 0);
store.getState().setSource("last");
check("'last' is a source by itself", store.getState().source === "last");
store.getState().reset();
check("reset returns to none and forgets the upload", store.getState().source === "none" && store.getState().uploadData === null && store.getState().uploadName === null);

console.log("\n# the upload source on the wire");
const upload = { source: "upload", uploadData: "data:video/mp4;base64,AAAA", truncate: 0 };
check("an upload travels as continue_video_b64 and nothing else",
  show(lib.continuationFields(upload)) === show({ continue_video_b64: "data:video/mp4;base64,AAAA" }), show(lib.continuationFields(upload)));
check("an upload with a truncate carries the truncate too",
  lib.continuationFields({ ...upload, truncate: 24 }).continue_truncate === 24);
check("an upload with no data is refused in the Studio's words",
  lib.continuationRefusal({ source: "upload", uploadData: "" }, "h3_fl2va", false) === "upload the video to continue");
check("an upload with no data sends no field", Object.keys(lib.continuationFields({ source: "upload", uploadData: "" })).length === 0);
check("an upload is refused on a non-wired family like the other sources",
  lib.continuationRefusal(upload, "qwen21_turbo", false) !== null);
check("an upload beside an H3 first frame is refused (the engine drops it)",
  lib.continuationRefusal(upload, "h3_fl2va", true)?.includes("first frame") === true);
check("an upload on LTX beside a first frame is allowed",
  lib.continuationRefusal(upload, "ltx25_distilled", true) === null);

console.log("\n# one source per request (the gateway refuses two)");
const sources = ["upload", "path", "last"].map((s) => lib.continuationFields({ source: s, uploadData: "x", videoPath: "/outputs/a.mp4" }));
check("each source sends exactly one source key",
  sources.every((f) => Object.keys(f).filter((k) => k === "continue_video_b64" || k === "continue_video_path" || k === "continue_last_video").length === 1));

console.log("\n# the deck (InspectorDeck.tsx): refusals before an item, the fields on the dispatch, the panel's place");
const deckSrc = readSrc(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"));
const panelSrc = readSrc(path.join(frontend, "src", "components", "inspector", "ContinuePanel.tsx"));
const genStart = deckSrc.indexOf("const handleGenerate = ");
const animStart = deckSrc.indexOf("const handleAnimate = ");
const runStart = deckSrc.indexOf("const runPrimary = ");
const genBody = deckSrc.slice(genStart, animStart);
const animBody = deckSrc.slice(animStart, runStart);
const refuseGen = genBody.indexOf("continuationRefusal(continueChoice");
const addGen = genBody.lastIndexOf("addItem(item);");
check("generate refuses the continuation before the video item exists",
  refuseGen > 0 && refuseGen < genBody.indexOf("const item: StudioItem", refuseGen) && refuseGen < addGen,
  `refuse ${refuseGen}, add ${addGen}`);
check("generate sends the continuation fields on its video dispatch",
  /continuation:\s*continuationFields\(continueChoice\)/.test(genBody));
const refuseAnim = animBody.indexOf("continuationRefusal(runContinue");
check("animate refuses the continuation before the item exists",
  refuseAnim > 0 && refuseAnim < animBody.indexOf("addItem(item);"), `refuse ${refuseAnim}`);
check("animate sends the continuation fields on its dispatch",
  /continuation:\s*continuationFields\(runContinue\)/.test(animBody));
check("animate's refusal names the still as the first frame (H3 refuses it there)",
  /continuationRefusal\(runContinue,\s*runModel\?\.engine_family \?\? null,\s*!runImagesRefused\)/.test(animBody));
const renderAt = deckSrc.indexOf("<ContinuePanel");
const rackAt = deckSrc.indexOf("<ConditioningRack");
check("the panel renders beside the conditioning rack, on the video side only",
  renderAt > rackAt && rackAt > 0 && /!imageMode && \(\s*<ContinuePanel/.test(deckSrc.slice(renderAt - 80, renderAt + 20)),
  `rack ${rackAt}, panel ${renderAt}`);
check("the panel's refusal line is an alert and the chooser is a radio group",
  /role="alert"/.test(panelSrc) && /role="radiogroup"/.test(panelSrc) && /aria-label="Continuation source"/.test(panelSrc));
check("the panel reads the reel's clip URL as a path source",
  /clip\.url/.test(panelSrc) && /useReelStore/.test(panelSrc));

console.log(`\n${failures === 0 ? "probe_continue_surface_ui: all passed" : `probe_continue_surface_ui: ${failures} failure(s)`}`);
process.exit(failures === 0 ? 0 : 1);
