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
// The switch is checked on both sides of the wire: the store's default and setter, the body's field, and the panel
// that renders it (source-level - a checkbox needs a browser).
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
check("the field is absent, not false", !("block_byte_reduction" in withField), show(Object.keys(withField).filter((k) => k.includes("byte"))));
check("nothing else in the body moved", Object.keys(withField).length === Object.keys(withoutField).length);

console.log("\n# switched on, it travels as one boolean");
useSettingsStore.setState({ blockByteReduction: true });
const on = await send({});
check("the field is present and true", on.block_byte_reduction === true, show(on.block_byte_reduction));
check("it is a boolean, not a string or a number", typeof on.block_byte_reduction === "boolean");
check(
  "the rest of the body is unchanged by the switch",
  Object.keys(on).filter((k) => k !== "block_byte_reduction").sort().join(",") ===
    Object.keys(withField).sort().join(","),
  show({ on: Object.keys(on).length, off: Object.keys(withField).length })
);
useSettingsStore.setState({ blockByteReduction: false });

console.log("\n# the panel offers it, off by default, with the trade named");
const panel = fs.readFileSync(path.join(frontend, "src", "components", "shell", "HardwareSettings.tsx"), "utf8");
check("the panel renders a switch", /aria-label="Reduce the bytes of the streamed blocks"/.test(panel) && /type="checkbox"/.test(panel));
check("it is bound to the store, not to local state", /checked=\{blockByteReduction\}/.test(panel) && /setBlockByteReduction\(e\.target\.checked\)/.test(panel));
check("it says it is optional and off by default", /Optional, off by default/.test(panel));
check("it names the trade (quality for about 1.9 s a job)", /quality/.test(panel) && /1\.9 s a job/.test(panel));

console.log("\n# the gateway omits rather than sending false");
const gateway = fs.readFileSync(path.join(frontend, "src", "lib", "gateway.ts"), "utf8");
check(
  "the field is spread conditionally",
  /\.\.\.\(settings\.blockByteReduction \? \{ block_byte_reduction: true \} : \{\}\)/.test(gateway)
);

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
