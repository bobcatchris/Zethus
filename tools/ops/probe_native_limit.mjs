// CPU-only probe for the Length row's native-limit hint (M1-038):
//   frontend/src/lib/nativeLimit.ts                the request, the reader of the gateway's answer and the sentence
//   frontend/src/components/inspector/InspectorDeck.tsx   where the hint is asked for and shown
//   backend/app/main.py                            `/api/v1/limits` and its `native` block, which the hint reads
//
//   node tools/ops/probe_native_limit.mjs
//
// The hint says what the engine takes of the selected model on this card, at the size the run will have, with the LoRAs and the last picture the
// run names. It is a hint and nothing else: it never moves a chip, never clamps the box and never refuses a run, so the probe also pins that the
// deck and the box do not read it.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND
  ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND)
  : path.join(root, "frontend");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `nativeLimit.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

await esbuild.build({
  stdin: {
    contents: 'export * from "@/lib/nativeLimit";',
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: { "import.meta.env.DEV": "false" },
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
const { nativeLimitPath, parseNativeLimit, describeNativeLimit, readNativeLimit } = m;

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const readSrc = (rel) => fs.readFileSync(path.join(root, rel), "utf8").replace(/\r\n/g, "\n");

const ask = { modelId: "h3_eros", width: 832, height: 480, loras: 0, lastFrame: false };

console.log("# the request");
{
  const url = new URL(nativeLimitPath(ask), "http://x");
  check("it asks /api/v1/limits", url.pathname === "/api/v1/limits");
  check("with the model, the size, no LoRA and no last picture",
    url.searchParams.get("model_id") === "h3_eros" && url.searchParams.get("width") === "832" && url.searchParams.get("height") === "480" &&
    url.searchParams.get("adapters") === "0" && url.searchParams.get("last_frame") === "0");
  const withBoth = new URL(nativeLimitPath({ ...ask, loras: 2, lastFrame: true }), "http://x");
  check("a LoRA stack travels as its count and a last picture as 1", withBoth.searchParams.get("adapters") === "2" && withBoth.searchParams.get("last_frame") === "1");
  const odd = new URL(nativeLimitPath({ ...ask, modelId: "a b&c", loras: -3 }), "http://x");
  check("the model id is escaped and a negative count is 0", odd.searchParams.get("model_id") === "a b&c" && odd.searchParams.get("adapters") === "0");
}

console.log("\n# the answer's native block");
const good = { family: "h3_eros", max_frames: 226, max_seconds: 9.42, limited_by: "card", next_refusal: "x", cap_mb: 13458 };
check("a native block is read", parseNativeLimit({ native: good })?.max_frames === 226 && parseNativeLimit({ native: good })?.limited_by === "card");
check("no native block (null) is no answer", parseNativeLimit({ native: null }) === null && parseNativeLimit({}) === null);
check("a body that is not an object is no answer", parseNativeLimit(null) === null && parseNativeLimit("x") === null && parseNativeLimit(7) === null);
check("a block with no limited_by is not read", parseNativeLimit({ native: { max_frames: 5, max_seconds: 1 } }) === null);
check("numbers that are not finite numbers are null, not guesses",
  parseNativeLimit({ native: { limited_by: "card", max_frames: "226", max_seconds: Infinity } })?.max_frames === null &&
  parseNativeLimit({ native: { limited_by: "card", max_frames: "226", max_seconds: Infinity } })?.max_seconds === null);

console.log("\n# the sentence");
{
  const text = describeNativeLimit(parseNativeLimit({ native: good }), ask);
  check("memory: the length, the frames and the size", typeof text === "string" && text.includes("9.4 s") && text.includes("226 frames") && text.includes("832 × 480"), String(text));
  check("memory: it names the card's memory and says a longer clip still runs, on the older route",
    text.includes("card's memory") && text.includes("A longer clip still runs, on the older, slower route."), String(text));
  const ceiling = describeNativeLimit(parseNativeLimit({ native: { ...good, limited_by: "ceiling", max_frames: 175, max_seconds: 7.29 } }), ask);
  check("ceiling: it says the length is the longest checked so far", ceiling.includes("7.3 s") && ceiling.includes("175 frames") && ceiling.includes("longest clip checked so far"), String(ceiling));
  const lora = describeNativeLimit(parseNativeLimit({ native: good }), { ...ask, loras: 1 });
  check("a LoRA is named in the size part", lora.includes("832 × 480 with a LoRA"), lora);
  const loras = describeNativeLimit(parseNativeLimit({ native: good }), { ...ask, loras: 3, lastFrame: true });
  check("three LoRAs and a last picture are named", loras.includes("with 3 LoRAs and a last picture"), loras);
  const adapters = describeNativeLimit(parseNativeLimit({ native: { limited_by: "adapters", max_frames: null, max_seconds: null, next_refusal: "the engine does not take a LoRA on this family, so a job with one runs on the old route" } }), { ...ask, loras: 1 });
  check("a LoRA the route does not take says so with the gateway's own reason", adapters.includes("older, slower route") && adapters.includes("does not take a LoRA on this family"), adapters);
  check("no limit set: no sentence (a number beside a size reads as a ceiling)",
    describeNativeLimit(parseNativeLimit({ native: { limited_by: "none", max_frames: null, max_seconds: null } }), ask) === null);
  const none = describeNativeLimit(parseNativeLimit({ native: { limited_by: "card", max_frames: null, max_seconds: null } }), ask);
  check("a card that takes no length says the clip runs on the older route", none.includes("takes no clip") && none.includes("older, slower route"), none);
  check("no answer, no sentence", describeNativeLimit(null, ask) === null);
}

console.log("\n# the read never throws");
{
  const real = globalThis.fetch;
  try {
    globalThis.fetch = async () => ({ ok: true, json: async () => ({ native: good }) });
    check("a good answer is read", (await readNativeLimit(ask))?.max_frames === 226);
    globalThis.fetch = async () => ({ ok: false, status: 500, json: async () => ({}) });
    check("a server error is no answer", (await readNativeLimit(ask)) === null);
    globalThis.fetch = async () => ({ ok: true, json: async () => { throw new Error("not json"); } });
    check("a body that is not json is no answer", (await readNativeLimit(ask)) === null);
    globalThis.fetch = async () => { throw new Error("connection refused"); };
    check("an unreachable gateway is no answer", (await readNativeLimit(ask)) === null);
  } finally {
    globalThis.fetch = real;
  }
}

console.log("\n# the deck shows it and nothing reads it back");
{
  const deck = readSrc(path.join("frontend", "src", "components", "inspector", "InspectorDeck.tsx"));
  const box = readSrc(path.join("frontend", "src", "components", "inspector", "LengthBox.tsx"));
  const clip = readSrc(path.join("frontend", "src", "lib", "clipLength.ts"));
  check("the deck asks for the answer and shows the sentence under the length note",
    /readNativeLimit\(limitAsk\)/.test(deck) && /data-native-limit="true"/.test(deck) && /describeNativeLimit\(nativeLimit\.limit, limitAsk\)/.test(deck));
  check("the deck asks about the size the run has: the H3 shape, else the video preset",
    /h3Run \? rackShape\?\.width \?\? null : videoPreset\?\.width \?\? null/.test(deck) && /h3Run \? rackShape\?\.height \?\? null : videoPreset\?\.height \?\? null/.test(deck));
  check("the deck sends the LoRA count and whether a last picture is set",
    /loras: loraStack\.length, lastFrame: Boolean\(rackEnd\)/.test(deck));
  check("an answer for another model or size is not shown (the key names all of it)",
    /nativeLimit\.key === limitKey/.test(deck));
  check("the box and the chips do not read the hint", !/nativeLimit/.test(box) && !/nativeLimit/.test(clip));
  const main = readSrc(path.join("backend", "app", "main.py"));
  check("the gateway answers with a native block", /answer\["native"\] = _native_limit\(/.test(main));
}

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
