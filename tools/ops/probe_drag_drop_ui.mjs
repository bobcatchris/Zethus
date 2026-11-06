// CPU-only probe for Z-651 (M458 mission item 9): drag sources on the gallery and the stage thumbnails, and drop readers
// on the three control inputs (the rack's picture slots, the rack's control clip slot, the Control Image panel).
//
//   node tools/ops/probe_drag_drop_ui.mjs
//
//   frontend/src/lib/itemDrag.ts                           the payload, its refusals, the fetch to a File
//   frontend/src/components/gallery/OutputGallery.tsx      drag source: the gallery tile
//   frontend/src/components/stage/Timeline.tsx             drag source: the stage thumbnail (completed items only)
//   frontend/src/components/inspector/ConditioningRack.tsx drop readers: dropOn (start and end), dropControl
//   frontend/src/components/prompt/ControlImagePanel.tsx   drop reader: the Control Image panel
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
const out = path.join(root, "Temp", `dragDropProbe.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});
await esbuild.build({
  stdin: { contents: 'export * from "@/lib/itemDrag";', resolveDir: path.join(frontend, "src"), loader: "ts" },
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

// a DataTransfer stand-in: the browser's own shape (types, getData, setData)
function fakeTransfer() {
  const store = new Map();
  return {
    types: [],
    effectAllowed: "none",
    setData(type, value) {
      store.set(type, String(value));
      this.types = [...store.keys()];
    },
    getData(type) {
      return store.get(type) ?? "";
    },
  };
}

console.log("\n# the payload round-trip");
const dt = fakeTransfer();
lib.setItemDrag(dt, { url: "/outputs/images/a.png", type: "image", name: "a.png" });
check("a drag carries the Studio's custom type", lib.dragCarriesItem(dt));
check("the payload reads back as written", JSON.stringify(lib.readItemDrag(dt)) === JSON.stringify({ url: "/outputs/images/a.png", type: "image", name: "a.png" }));
check("the drag sets no text/plain (a drop on the prompt box must not paste the URL)", !dt.types.includes("text/plain"));
check("the drag is a copy", dt.effectAllowed === "copy");
check("an OS file drag is not an item drag", !lib.dragCarriesItem({ types: ["Files"], getData: () => "" }) && lib.readItemDrag({ types: ["Files"], getData: () => "" }) === null);
check("no transfer at all is not an item drag", !lib.dragCarriesItem(null) && lib.readItemDrag(undefined) === null);

console.log("\n# refusals (a crafted drag cannot fetch elsewhere or name a kind it does not know)");
const crafted = (payload) => {
  const t = fakeTransfer();
  t.setData(lib.ITEM_DRAG_TYPE, typeof payload === "string" ? payload : JSON.stringify(payload));
  return lib.readItemDrag(t);
};
check("a javascript: URL is refused", crafted({ url: "javascript:alert(1)", type: "image", name: "x" }) === null);
check("a protocol-relative URL is refused", crafted({ url: "//evil.example/a.png", type: "image", name: "x" }) === null);
check("a data: URL is refused", crafted({ url: "data:image/png;base64,AAAA", type: "image", name: "x" }) === null);
check("an https URL is accepted", crafted({ url: "https://host.example/a.png", type: "image", name: "x" })?.url === "https://host.example/a.png");
check("an unknown kind is refused", crafted({ url: "/outputs/a.png", type: "audio", name: "x" }) === null);
check("a missing name is refused", crafted({ url: "/outputs/a.png", type: "image", name: "  " }) === null);
check("broken JSON is refused", crafted("{not json") === null);
check("a JSON scalar is refused", crafted("42") === null);

console.log("\n# the file a reader gets");
check("a png URL is typed image/png when the server names no type", lib.mimeForItem("image", "/outputs/x.png") === "image/png");
check("a jpg URL is typed image/jpeg", lib.mimeForItem("image", "/outputs/x.JPG?v=2") === "image/jpeg");
check("a video URL is typed video/mp4", lib.mimeForItem("video", "/outputs/x.mp4") === "video/mp4");
const realFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  if (url === "/outputs/missing.png") return new Response("no", { status: 404 });
  return new Response(new Blob([new Uint8Array([137, 80, 78, 71])], { type: "" }), { status: 200 });
};
const made = await lib.fileFromItemDrag({ url: "/outputs/ok.png", type: "image", name: "ok.png" });
check("a served item becomes a File with its name and the URL's type", made instanceof File && made.name === "ok.png" && made.type === "image/png", made && `${made.name} ${made.type}`);
check("a missing item becomes no File", (await lib.fileFromItemDrag({ url: "/outputs/missing.png", type: "image", name: "m.png" })) === null);
globalThis.fetch = async () => {
  throw new Error("network down");
};
check("a failed fetch becomes no File, not a throw", (await lib.fileFromItemDrag({ url: "/outputs/x.png", type: "image", name: "x.png" })) === null);
globalThis.fetch = realFetch;

console.log("\n# the sources and the readers (the source files)");
const gallery = readSrc(path.join(frontend, "src", "components", "gallery", "OutputGallery.tsx"));
const timeline = readSrc(path.join(frontend, "src", "components", "stage", "Timeline.tsx"));
const rack = readSrc(path.join(frontend, "src", "components", "inspector", "ConditioningRack.tsx"));
const panel = readSrc(path.join(frontend, "src", "components", "prompt", "ControlImagePanel.tsx"));

check("the gallery tile is draggable and writes the item payload on drag start",
  /draggable\s*\n?\s*onDragStart=\{\(e\) => setItemDrag\(e\.dataTransfer, \{ url: entry\.url/.test(gallery));
check("the stage thumbnail is draggable only when completed and writes its URL",
  /draggable=\{item\.status === "completed" && Boolean\(item\.url\)\}/.test(timeline) && /setItemDrag\(e\.dataTransfer, \{ url: item\.url/.test(timeline));
check("the rack's picture slots (dropOn, start and end) read an item drop before the OS file",
  /const dropOn[\s\S]*?readItemDrag\(event\.dataTransfer\)[\s\S]*?const file = event\.dataTransfer\.files/.test(rack));
check("the rack's picture slot keeps the still-picture rule on the item path too",
  /fileFromItemDrag\(dropped\)\.then\(\(file\) => \{\s*if \(!file \|\| !takesFrames \|\| !isStillImage\(file\)\) return;/.test(rack));
check("the rack's control clip slot (dropControl) reads an item drop through readClip",
  /const dropControl[\s\S]*?readItemDrag\(event\.dataTransfer\)[\s\S]*?void readClip\(file\)/.test(rack));
check("the Control Image panel reads an item drop through acceptFile (its picture checks apply)",
  /readItemDrag\(e\.dataTransfer\)[\s\S]*?fileFromItemDrag\(dropped\)\.then\(\(file\) => acceptFile\(file\)\)/.test(panel));
check("the readers import the one helper (no second copy of the payload rules)",
  /from "@\/lib\/itemDrag"/.test(rack) && /from "@\/lib\/itemDrag"/.test(panel) && /from "@\/lib\/itemDrag"/.test(gallery) && /from "@\/lib\/itemDrag"/.test(timeline));

console.log(`\n${failures === 0 ? "probe_drag_drop_ui: all passed" : `probe_drag_drop_ui: ${failures} failure(s)`}`);
process.exit(failures === 0 ? 0 : 1);
