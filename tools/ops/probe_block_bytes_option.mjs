// CPU-only probe for Z-278's user half: the optional byte-reduction switch and the request field it sets.
//
//   node tools/ops/probe_block_bytes_option.mjs
//
// The owner ruled the quality-for-speed trade in scope only as an **opt-in** (msg-109), so the property that
// matters is not "the switch works" - it is that **a Studio with the switch off sends exactly the request it sent
// before the switch existed**. That is what this probe measures: it builds the payload twice, once with the field
// absent from the store entirely and once with it present and false, and compares the serialized bytes. Anything
// other than "identical" means every job on every machine changed shape to carry an option nobody asked for.
//
// The field is checked on both sides of the wire: the store's default and merge, the body's field, and the panel
// that must NOT render a control for it (source-level - a checkbox needs a browser). The control shipped at
// 28b3c1e and was withdrawn by Argon msg-121 section 7 once no engine reader was found; the wire contract stays,
// so re-offering the control is a revert of one JSX block and this probe's panel section.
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
const out = path.join(tempDir, `blockBytes.${process.pid}.bundle.mjs`);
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
      'export { useSettingsStore } from "@/store/useSettingsStore";',
      'export { useModelStore } from "@/store/useModelStore";',
      'export { dispatchGenerate } from "@/lib/gateway";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: { "import.meta.env.DEV": "false", "import.meta.env.VITE_ZETHUS_MOCK": '""' },
  outfile: out,
  logLevel: "silent",
});

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

const sent = [];
globalThis.fetch = async (url, init = {}) => {
  sent.push({ url: String(url), body: init.body ? JSON.parse(String(init.body)) : null });
  return { ok: true, status: 200, json: async () => ({ job_id: "zethus_job_blockbytes", status: "queued" }) };
};

// zustand v5's persist leaves `store.persist` undefined when it cannot build a storage, and its default storage
// is `createJSONStorage(() => window.localStorage)` - `window`, not the bare global, so a `localStorage` shim alone
// is not enough and node has neither. Without this the rehydration check below cannot reach the merge it tests (it
// threw `Cannot read properties of undefined (reading 'getOptions')`, then `... ('rehydrate')`: the check had never
// run). A memory storage behind `window.localStorage` is enough - the middleware, the stored JSON and the store's
// own `merge` are the real ones, which is the point.
const stored = new Map();
const memoryStorage = {
  getItem: (key) => (stored.has(key) ? stored.get(key) : null),
  setItem: (key, value) => void stored.set(key, String(value)),
  removeItem: (key) => void stored.delete(key),
  clear: () => void stored.clear(),
  key: (i) => [...stored.keys()][i] ?? null,
  get length() {
    return stored.size;
  },
};
globalThis.localStorage = memoryStorage;
globalThis.window = { localStorage: memoryStorage };

const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
const { useSettingsStore, useModelStore, dispatchGenerate } = m;

const send = async (call) => {
  sent.length = 0;
  await dispatchGenerate({ prompt: "a lighthouse on a cliff at dusk", seed: 7, ...call });
  return sent[0]?.body ?? null;
};

console.log("# the switch is off until someone turns it on");
check("the store's default is false", useSettingsStore.getState().blockByteReduction === false, show(useSettingsStore.getState().blockByteReduction));
check("a fresh install carries no other default", useSettingsStore.getState().blockByteReduction !== true);

console.log("\n# the default payload is byte-identical");
// The comparison that matters: the same call, once with the field deleted from the store (what this Studio sent
// before the option existed) and once with it present and false (what it sends now).
const withField = await send({});
useSettingsStore.setState({ blockByteReduction: undefined });
const withoutField = await send({});
useSettingsStore.setState({ blockByteReduction: false });
check("both payloads exist", withField !== null && withoutField !== null);
check(
  "the serialized bytes are identical",
  JSON.stringify(withField) === JSON.stringify(withoutField),
  `${JSON.stringify(withField).length} vs ${JSON.stringify(withoutField).length} bytes`
);
check("the field is absent, not off-by-value", !("byte_reduction" in withField), show(Object.keys(withField).filter((k) => k.includes("byte"))));
check("nothing else in the body moved", Object.keys(withField).length === Object.keys(withoutField).length);

console.log("\n# the wire contract is intact for the day the control returns");
useSettingsStore.setState({ blockByteReduction: true });
const on = await send({});
check("the field carries the brief's w4, not a boolean", on.byte_reduction === "w4", show(on.byte_reduction));
check("it is one of the brief's two values", on.byte_reduction === "w4" || on.byte_reduction === "off");
check(
  "the rest of the body is unchanged by the switch",
  Object.keys(on).filter((k) => k !== "byte_reduction").sort().join(",") ===
    Object.keys(withField).sort().join(","),
  show({ on: Object.keys(on).length, off: Object.keys(withField).length })
);
useSettingsStore.setState({ blockByteReduction: false });

console.log("\n# the panel does NOT offer it (Argon msg-121 section 7: hidden until an engine reader exists)");
// The switch shipped at 28b3c1e and was withdrawn an hour later: `grep -rn byte_reduction backend/ native/` finds
// no reader, so the control promised a trade nothing performed. These checks pin the withdrawal, not the control.
const panel = fs.readFileSync(path.join(frontend, "src", "components", "shell", "HardwareSettings.tsx"), "utf8");
check("the panel renders no switch for it", !/Reduce the bytes of the streamed blocks/.test(panel));
check("no control writes the store key", !/setBlockByteReduction/.test(panel));
check("the panel no longer quotes an unmeasured speed for it", !/1\.9 s a job/.test(panel));

console.log("\n# a stored value from the withdrawn control reads as off");
// Behavioural, through the store's own rehydration: a Studio that was open while the switch existed may have
// written `true` to storage, and this build offers no way to see or undo it. So the probe writes exactly that
// record and lets the real middleware read it back - the merge under test is the store's, not a copy of it.
// (The earlier draft called `useSettingsStore.persist.getOptions().merge` directly and threw: without a storage
// the middleware never attaches its API, so the check had never run. Found by running it.)
stored.set(
  "zethus-settings",
  JSON.stringify({ state: { blockByteReduction: true, steps: 20 }, version: 2 })
);
await useSettingsStore.persist.rehydrate();
const rehydrated = useSettingsStore.getState();
check("a stored true reads as off, not as a trade to send", rehydrated.blockByteReduction === false, show(rehydrated.blockByteReduction));
check("the key still exists to be read", "blockByteReduction" in rehydrated);
// and the merge is not simply wiping what it reads: a stored value this build does offer survives
check("a stored value the build does offer survives the merge", rehydrated.steps === 20, show(rehydrated.steps));
useSettingsStore.setState({ blockByteReduction: false, steps: null });

console.log("\n# a stored sampling value above the gateway's ceiling reads as no choice (Z-324)");
// The gateway refuses steps or guidance above 100 with a list-shaped 422, and no control in this Studio can
// produce one (sliders: 30 steps, 12 guidance; a family's recipe travels as 0). A stored value can, so the clamp
// lives in `merge`. These checks are the red case: remove the clamp and they fail, which is why this section
// needs no mutant copy of the module - the store under test is the real one, rehydrated from a real record.
stored.set("zethus-settings", JSON.stringify({ state: { steps: 250, cfgScale: 250 }, version: 2 }));
await useSettingsStore.persist.rehydrate();
const overCeiling = useSettingsStore.getState();
check("a stored 250 steps reads as the family's recipe", overCeiling.steps === null, show(overCeiling.steps));
check("a stored 250 guidance reads as the family's recipe", overCeiling.cfgScale === null, show(overCeiling.cfgScale));

stored.set("zethus-settings", JSON.stringify({ state: { steps: 100, cfgScale: 100 }, version: 2 }));
await useSettingsStore.persist.rehydrate();
const atCeiling = useSettingsStore.getState();
check(
  "the ceiling itself still travels (100 is refused, 101 is not)",
  atCeiling.steps === 100 && atCeiling.cfgScale === 100,
  show([atCeiling.steps, atCeiling.cfgScale])
);

stored.set("zethus-settings", JSON.stringify({ state: { steps: 30, cfgScale: 7.5 }, version: 2 }));
await useSettingsStore.persist.rehydrate();
const withinCeiling = useSettingsStore.getState();
check(
  "the sliders' own range survives untouched",
  withinCeiling.steps === 30 && withinCeiling.cfgScale === 7.5,
  show([withinCeiling.steps, withinCeiling.cfgScale])
);
useSettingsStore.setState({ steps: null, cfgScale: null });

console.log("\n# the gateway omits rather than sending false");
const gateway = fs.readFileSync(path.join(frontend, "src", "lib", "gateway.ts"), "utf8");
check(
  "the field is spread conditionally",
  /\.\.\.\(settings\.blockByteReduction \? \{ byte_reduction: "w4" \} : \{\}\)/.test(gateway)
);

console.log("\n# the wire name is the engine half's, not the Studio's");
// Z-278 shipped as `block_byte_reduction: true` while the brief, written the same minute, fixed
// `byte_reduction` / `off | w4` / default `off` - a switch the engine could never have read. The brief is the
// source of truth for the key and the values, so pin the Studio's side against the document itself.
const briefPath = path.join(root, "docs", "Z278_BYTE_REDUCTION_BRIEF.md");
const brief = fs.existsSync(briefPath) ? fs.readFileSync(briefPath, "utf8").replace(/\r\n/g, "\n") : "";
check("the engine half's brief was found", brief.length > 0, briefPath);
const briefField = /`(\w+)`:\s*`off`\s*\|\s*`w4`/.exec(brief);
check(
  "the brief still fixes a key and the two values the Studio sends",
  briefField !== null && briefField[1] === "byte_reduction",
  briefField ? briefField[1] : "no field sentence in the brief"
);
check(
  "the Studio sends that key and that on-value, and no second spelling of either",
  /byte_reduction: "w4"/.test(gateway) && !/block_byte_reduction/.test(gateway),
  "gateway.ts"
);

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
