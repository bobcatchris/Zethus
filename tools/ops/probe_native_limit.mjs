// CPU-only probe for the Length row's native-limit hint (M1-038):
//   frontend/src/lib/nativeLimit.ts                the request, the reader of the gateway's answer and the sentence
//   frontend/src/components/inspector/InspectorDeck.tsx   where the hint is asked for and shown
//   backend/app/main.py                            `/api/v1/limits` and its `native` block, which the hint reads
//
//   node tools/ops/probe_native_limit.mjs
//
// The hint says what the engine takes of the selected model on this card, at the size the run will have, with the LoRAs and the last picture the
// run names. It is a hint: it never removes a chip, never clamps the box below the family's rating and never refuses a run, so the probe pins that the
// box and the chips do not read the hint's own reader or sentence. One number of the answer does reach the row, and only upward: where the engine takes
// a longer clip than the family is rated for, the deck passes `nativeLimitSeconds` (max_frames over the grid's rate) to the chips and the box
// (owner msg-54, "Length says 5s for h3 models even with w4a8"; the contract of that number is pinned below and in probe_h3_rack.mjs).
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
const { nativeLimitPath, parseNativeLimit, describeNativeLimit, readNativeLimit, nativeLimitSeconds, lengthMovesToWorker } = m;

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
  const eros = describeNativeLimit(parseNativeLimit({ native: { ...good, limited_by: "ceiling", max_frames: 277, max_seconds: 11.54 } }), ask);
  check("a length past ten seconds keeps its decimal, as its chip names it (11.5 s, not 12 s), and a whole length has no .0",
    eros.includes("up to 11.5 s (277 frames)") && !eros.includes("12 s")
      && describeNativeLimit(parseNativeLimit({ native: { ...good, limited_by: "ceiling", max_frames: 192, max_seconds: 8.0 } }), ask).includes("up to 8 s (192 frames)"), String(eros));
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

console.log("\n# the live reading (owner msg-55: a run is judged by the memory the card has free, not by an assumed cap)");
{
  const live = { ...good, limited_by: "card", max_frames: 294, max_seconds: 12.25, cap_mb: 14336, cap_source: "live", judged_seconds: 11.54 };
  const parsed = parseNativeLimit({ native: live });
  check("the live fields are read: the memory given, where it came from and the tested range",
    parsed?.cap_mb === 14336 && parsed?.cap_source === "live" && parsed?.judged_seconds === 11.54, JSON.stringify(parsed));
  const bad = parseNativeLimit({ native: { ...live, cap_mb: "14336", cap_source: 3, judged_seconds: Infinity } });
  check("a figure that is not a number, or a source that is not a word, is null, not a guess", bad?.cap_mb === null && bad?.cap_source === null && bad?.judged_seconds === null, JSON.stringify(bad));
  const text = describeNativeLimit(parsed, ask);
  check("live: the sentence names the memory the card has free for the engine right now, and does not call it a rule",
    text.includes("the card has 14.0 GB free for the engine right now, and the next length needs more") && !text.includes("card's memory"), String(text));
  check("live: a length past what the receipts reach is named an estimate, with the range that was tested",
    text.includes("Lengths over 11.5 s are estimated from measured peaks and not yet tested."), String(text));
  const within = describeNativeLimit(parseNativeLimit({ native: { ...live, max_frames: 277, max_seconds: 11.54 } }), ask);
  check("live: a length inside the tested range carries no estimate note", within.includes("free for the engine right now") && !within.includes("estimated"), String(within));
  const rule = describeNativeLimit(parseNativeLimit({ native: { ...live, cap_source: "rule" } }), ask);
  check("rule: a fixed cap keeps the sentence it always had, with no estimate note", rule.includes("the card's memory stops the next length") && !rule.includes("estimated"), String(rule));
  const nothing = describeNativeLimit(parseNativeLimit({ native: { ...live, cap_mb: 0 } }), ask);
  check("a live card with nothing for the engine does not print '0.0 GB free'", !nothing.includes("0.0 GB"), String(nothing));
  const ceiling = describeNativeLimit(parseNativeLimit({ native: { ...live, limited_by: "ceiling" } }), ask);
  check("a limit set by the receipts, not the card, never says the card's free memory and carries no estimate note",
    ceiling.includes("longest clip checked so far") && !ceiling.includes("free for the engine") && !ceiling.includes("estimated"), String(ceiling));
  const older = describeNativeLimit(parseNativeLimit({ native: { limited_by: "card", max_frames: 226, max_seconds: 9.42 } }), ask);
  check("an answer from a gateway that sends none of the new fields reads exactly as before", older.includes("the card's memory stops the next length") && !older.includes("estimated"), String(older));
}

console.log("\n# the longest clip in seconds (the one number that reaches the Length row)");
{
  const at = (limited_by, max_frames) => parseNativeLimit({ native: { limited_by, max_frames, max_seconds: max_frames === null ? null : Math.round((max_frames / 24) * 100) / 100 } });
  check("a ceiling or a card limit gives the count over the rate, not the rounded seconds", Math.abs(nativeLimitSeconds(at("ceiling", 277), 24) - 277 / 24) < 1e-12 && Math.abs(nativeLimitSeconds(at("card", 226), 24) - 226 / 24) < 1e-12);
  check("a route that sets no limit gives nothing (max_frames is only where the search stopped)", nativeLimitSeconds(at("none", 2000), 24) === null);
  check("a route that takes no clip with these inputs gives nothing", nativeLimitSeconds(at("adapters", null), 24) === null);
  check("no answer, no frames, a rate that is not a rate: nothing", nativeLimitSeconds(null, 24) === null && nativeLimitSeconds(at("ceiling", null), 24) === null
    && nativeLimitSeconds(at("ceiling", 0), 24) === null && nativeLimitSeconds(at("ceiling", 226), 0) === null && nativeLimitSeconds(at("ceiling", 226), Number.NaN) === null);
}

console.log("\n# the one line about length that stays on the page (owner msg-60): this clip runs on the older route");
{
  const lim = (limited_by, max_frames) => parseNativeLimit({ native: { limited_by, max_frames, max_seconds: max_frames === null ? null : Math.round((max_frames / 24) * 100) / 100 } });
  check("a clip inside what the engine takes does not move", lengthMovesToWorker(lim("card", 226), 200) === false && lengthMovesToWorker(lim("ceiling", 277), 277) === false);
  check("a clip past it does", lengthMovesToWorker(lim("card", 226), 227) === true && lengthMovesToWorker(lim("ceiling", 277), 400) === true);
  check("a LoRA or a last picture the route does not take moves any clip", lengthMovesToWorker(lim("adapters", null), 50) === true && lengthMovesToWorker(lim("adapters", null), null) === true);
  check("a card that takes no clip at this size moves it", lengthMovesToWorker(lim("card", null), 50) === true);
  check("a route that sets no limit, no answer yet and no length say nothing",
    lengthMovesToWorker(lim("none", 2000), 5000) === false && lengthMovesToWorker(null, 100) === false && lengthMovesToWorker(lim("card", 226), null) === false);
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
  check("the box and the chips do not read the hint: no reader, no sentence, no import of the module",
    !/readNativeLimit|describeNativeLimit|from "@\/lib\/nativeLimit"/.test(box) && !/readNativeLimit|describeNativeLimit|from "@\/lib\/nativeLimit"/.test(clip));
  check("the one number that reaches the row is the engine's own count over the grid's rate, only for the answer of this model and size",
    /nativeLimit\.key === limitKey \? nativeLimitSeconds\(nativeLimit\.limit, clip\.fps\)/.test(deck) && /clipOptions\(clip, family, limitSeconds\)/.test(deck));
  check("the one line that stays on the page is drawn from the same answer, and only for a length past the engine's own",
    /const lengthPastEngine = !imageMode && lengthMovesToWorker\(nativeLimit\?\.key === limitKey \? nativeLimit\.limit : null, snappedFrames\)/.test(deck) &&
    /\{!imageMode && lengthPastEngine && \(\s*<p className="deck-hint" role="status" data-native-limit-over>/.test(deck));
  const main = readSrc(path.join("backend", "app", "main.py"));
  check("the gateway answers with a native block", /answer\["native"\] = _native_limit\(/.test(main));
}

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
