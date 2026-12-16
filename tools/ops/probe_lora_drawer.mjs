// CPU-only probe for the LoRA stack (BOARD Z-031):
//   frontend/src/lib/lora.ts            the stack's rules: the three-adapter limit, the weight range and step,
//                                       which catalogue entries are stackable, and the request body
//   frontend/src/store/useLoraStore.ts  the stack as it is kept (zethus-lora), and what survives a reload
//   frontend/src/lib/gateway.ts         that the stack reaches POST /api/v1/generate as `loras`
//
//   node tools/ops/probe_lora_drawer.mjs
//
// What the engine does with the weights is not checked here: the gateway does not accept a `loras` field yet (see
// MAILBOX.md), so this probe stops at the request body - which is exactly where the studio's responsibility ends.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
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
const same = (a, b) => show(a) === show(b);

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    map,
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => void map.set(key, String(value)),
    removeItem: (key) => void map.delete(key),
  };
}

const out = path.join(tempDir, `loraProbe.${process.pid}.bundle.mjs`);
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
      'export * from "@/lib/lora";',
      'export { useLoraStore } from "@/store/useLoraStore";',
      'export { useModelStore } from "@/store/useModelStore";',
      'export { useSettingsStore } from "@/store/useSettingsStore";',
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

async function load({ storage = makeStorage(), boot = 1 } = {}) {
  globalThis.localStorage = storage;
  globalThis.window = { localStorage: storage };
  const sent = [];
  globalThis.fetch = async (url, init = {}) => {
    sent.push({ url: String(url), body: init.body ? JSON.parse(String(init.body)) : null });
    return { ok: true, status: 200, json: async () => ({ job_id: "zethus_job_lora", status: "queued" }) };
  };
  const loaded = await import(pathToFileURL(out).href + `?boot=${boot}&t=${Date.now()}`);
  return { ...loaded, storage, sent };
}

const first = await load({ boot: 1 });
const {
  LORA_WEIGHT_MAX, LORA_WEIGHT_MIN, LORA_WEIGHT_STEP, MAX_LORAS,
  addLora, clampLoraWeight, describeLoraStack, formatLoraWeight, isLoraModel, loraById, loraCatalogue,
  loraPayload, loraStackSummary, readLoraStack, removeLora, setLoraWeight,
} = first;

const model = (id, role) => ({ model_id: id, file: `${id}.safetensors`, family: "wan_2_2", quant: "bf16", size_gb: 1, relative_path: `wan_2_2/${id}.safetensors`, role });

// -- 1. the numbers -----------------------------------------------------------------------------------------------
console.log("\n# the numbers");
check("the range is -1 … 2 in steps of 0.05", LORA_WEIGHT_MIN === -1 && LORA_WEIGHT_MAX === 2 && LORA_WEIGHT_STEP === 0.05);
check("three adapters at once", MAX_LORAS === 3);

// -- 2. clamping --------------------------------------------------------------------------------------------------
console.log("\n# clamping");
check("inside the range it is kept", clampLoraWeight(0.35) === 0.35 && clampLoraWeight(-0.8) === -0.8);
check("below -1 it stops at -1", clampLoraWeight(-5) === -1);
check("above 2 it stops at 2", clampLoraWeight(9) === 2);
check("it snaps to the step", clampLoraWeight(0.37) === 0.35 && clampLoraWeight(1.999) === 2, String(clampLoraWeight(0.37)));
check("a non-number falls back rather than clearing the row",
  clampLoraWeight(Number.NaN) === 1 && clampLoraWeight(Number.NaN, 0.5) === 0.5 && clampLoraWeight(Infinity) === 2);
check("no float noise survives", !String(clampLoraWeight(0.15)).includes("0000000"), String(clampLoraWeight(0.15)));
check("the readout is two decimals, signed only when negative",
  formatLoraWeight(1) === "1.00" && formatLoraWeight(-0.35) === "-0.35" && formatLoraWeight(0) === "0.00",
  [formatLoraWeight(1), formatLoraWeight(-0.35), formatLoraWeight(0)].join(" | "));

// -- 3. which catalogue entries are stackable ----------------------------------------------------------------------
console.log("\n# the catalogue");
const catalogue = [
  model("zz-style", "lora"),
  model("aa-detail", "lora"),
  model("qwen-image-2.1-turbo-int8-convrot", "checkpoint"),
  model("ltx-2.5-22b_video_vae_bf16", "raw"),
];
check("only role lora is offered", loraCatalogue(catalogue).map((m) => m.model_id).join(",") === "aa-detail,zz-style",
  show(loraCatalogue(catalogue).map((m) => m.model_id)));
check("a checkpoint is not a LoRA", isLoraModel(catalogue[2]) === false && isLoraModel(catalogue[0]) === true);
check("a gateway with no LoRAs offers none", loraCatalogue(catalogue.slice(2)).length === 0);
check("no catalogue at all is an empty list", loraCatalogue([]).length === 0);

// -- 4. the stack -------------------------------------------------------------------------------------------------
console.log("\n# the stack");
let stack = addLora([], "aa-detail");
check("a new adapter joins at weight 1", same(stack, [{ id: "aa-detail", weight: 1 }]), show(stack));
check("the same adapter twice is refused", addLora(stack, "aa-detail").length === 1);
check("an empty id is refused", addLora(stack, "   ").length === 1);
check("a custom weight is clamped on the way in", addLora(stack, "zz-style", 9)[1].weight === 2);
stack = addLora(addLora(stack, "zz-style", 0.35), "cc-grain", 1.5);
check("three adapters stack", stack.length === 3, show(stack.map((e) => e.id)));
check("a fourth is refused", addLora(stack, "dd-more").length === 3);
check("one can be taken off",
  removeLora(stack, "zz-style").map((e) => e.id).join(",") === "aa-detail,cc-grain");
check("taking off an id that is not there changes nothing", removeLora(stack, "nope").length === 3);
check("a weight can be changed (on the returned stack - the original is never mutated)",
  setLoraWeight(stack, "zz-style", 1.4)[1].weight === 1.4 && loraById(stack, "zz-style")?.weight === 0.35);
check("...and is clamped when it is out of range", setLoraWeight(stack, "zz-style", 7)[1].weight === 2);
check("...and an unknown id changes nothing",
  same(setLoraWeight(stack, "nope", 1.5), stack));
check("one entry can be read back", loraById(stack, "cc-grain")?.weight === 1.5 && loraById(stack, "nope") === null);
check("the stack is never mutated in place", (() => {
  const before = show(stack);
  addLora(stack, "dd-more");
  removeLora(stack, "aa-detail");
  setLoraWeight(stack, "aa-detail", 0);
  return show(stack) === before;
})());

// -- 5. the summary the drawer shows ---------------------------------------------------------------------------------
console.log("\n# the summary");
const two = [{ id: "a", weight: 1 }, { id: "b", weight: 1.1 }];
check("the mean ignores muted adapters",
  loraStackSummary([...two, { id: "c", weight: 0 }]).meanWeight === 1.05, show(loraStackSummary([...two, { id: "c", weight: 0 }])));
check("the summary reads as asked", describeLoraStack(two) === "2 LoRAs · 1.05 avg", describeLoraStack(two));
check("an empty stack says so", describeLoraStack([]) === "No LoRAs");
check("all muted is said plainly",
  describeLoraStack([{ id: "a", weight: 0 }]) === "1 LoRA · all muted", describeLoraStack([{ id: "a", weight: 0 }]));

// -- 6. the payload ---------------------------------------------------------------------------------------------------
console.log("\n# the payload");
check("the payload is the stack, in order",
  same(loraPayload(stack), [{ id: "aa-detail", weight: 1 }, { id: "zz-style", weight: 0.35 }, { id: "cc-grain", weight: 1.5 }]),
  show(loraPayload(stack)));
check("the payload clamps what it carries", loraPayload([{ id: "x", weight: 99 }])[0].weight === 2);
check("an empty stack is an empty payload", loraPayload([]).length === 0);

// -- 7. what storage keeps -------------------------------------------------------------------------------------------
console.log("\n# storage");
check("junk is dropped", readLoraStack([{ id: "" }, null, 3, { id: "ok", weight: 1 }]).length === 1);
check("duplicates keep the first", readLoraStack([{ id: "a", weight: 1 }, { id: "a", weight: 2 }]).length === 1);
check("the stored list is cut to three",
  readLoraStack([{ id: "a" }, { id: "b" }, { id: "c" }, { id: "d" }]).length === MAX_LORAS);
check("stored weights are clamped again",
  readLoraStack([{ id: "a", weight: 40 }, { id: "b", weight: -40 }]).map((e) => e.weight).join(",") === "2,-1");
check("a stored stack that is not a list is empty", readLoraStack("nope").length === 0 && readLoraStack(null).length === 0);

// -- 8. the store ------------------------------------------------------------------------------------------------------
console.log("\n# the store");
const store = first.useLoraStore;
store.getState().clear();
check("a fresh studio stacks nothing", store.getState().stack.length === 0);
check("adding through the store works", store.getState().add("aa-detail") === true && store.getState().stack.length === 1);
check("...and a duplicate is refused, and says so", store.getState().add("aa-detail") === false);
store.getState().add("zz-style");
store.getState().setWeight("zz-style", 0.42);
check("a weight set through the store is snapped", store.getState().stack[1].weight === 0.4, String(store.getState().stack[1].weight));
check("the stack is written under zethus-lora",
  JSON.parse(first.storage.map.get("zethus-lora") ?? "{}")?.state?.stack?.length === 2,
  first.storage.map.get("zethus-lora"));
const second = await load({ storage: first.storage, boot: 2 });
check("a reload rehydrates the stack, weights included",
  second.useLoraStore.getState().stack.length === 2
  && second.useLoraStore.getState().stack[1].id === "zz-style"
  && second.useLoraStore.getState().stack[1].weight === 0.4,
  show(second.useLoraStore.getState().stack));
const stale = makeStorage({
  "zethus-lora": JSON.stringify({ state: { stack: [{ id: "a", weight: 99 }, { id: "a", weight: 1 }, { id: "" }] }, version: 1 }),
});
const third = await load({ storage: stale, boot: 3 });
check("a stored stack with junk and a bad weight reopens clean",
  same(third.useLoraStore.getState().stack, [{ id: "a", weight: 2 }]), show(third.useLoraStore.getState().stack));

// -- 9. the request body -------------------------------------------------------------------------------------------------
console.log("\n# the wire");
const session = await load({ boot: 4 });
session.useModelStore.setState({ selectedModelId: "qwen-image-2.1-turbo-int8-convrot" });
session.useSettingsStore.setState({ negativePrompt: "blurry" });
const send = async (call) => {
  session.sent.length = 0;
  await session.dispatchGenerate({ prompt: "a lighthouse on a cliff at dusk", seed: 7, ...call });
  return session.sent[0]?.body ?? {};
};
let body = await send({ loras: [{ id: "aa-detail", weight: 0.35 }, { id: "zz-style", weight: -0.5 }] });
check("the stack travels as `loras`", same(body.loras, [{ id: "aa-detail", weight: 0.35 }, { id: "zz-style", weight: -0.5 }]), show(body.loras));
check("...next to the prompt, unchanged", body.prompt === "a lighthouse on a cliff at dusk");
check("...with the negative prompt untouched", body.negative_prompt === "blurry");
body = await send({ loras: [] });
check("an empty stack leaves the field out", !("loras" in body), show(body.loras));
body = await send({});
check("a call that says nothing leaves it out too", !("loras" in body));
body = await send({ loras: [{ id: "aa-detail", weight: 2 }] });
check("one adapter is still an array", Array.isArray(body.loras) && body.loras.length === 1, show(body.loras));

// -- 8. Z-172: the family filter, the search, and the range the wire actually accepts ----------------------------
console.log("\n# family filter and search (Z-172)");
const {
  LORA_FOLDERS, filterLoras, loraFit, loraFolder, routeRefusesLoras,
  coreVerdict, coreVerdictPending, stackDoorState,
} = first;

// A LoRA's family fact is the store's own folder: the gateway publishes every adapter with engine_family null
// (engine_bridge.py:696-698), so relative_path is all there is to go on.
const loraIn = (id, folder) => ({
  model_id: id, file: `${id}.safetensors`, family: "loras", quant: "bf16", size_gb: 1,
  relative_path: `loras/${folder}/${id}.safetensors`, role: "lora", engine_family: null,
});
const mixed = [
  loraIn("krea2_general_edit_v2", "krea2"),
  loraIn("wan2.2_i2v_A14b_high_noise", "wan_i2v"),
  loraIn("minimax_h3_detail", "minimax_h3"),
  loraIn("mystery_adapter", "some_new_folder"),
  { ...loraIn("loose_adapter", "loras"), relative_path: "loras/loose_adapter.safetensors" },
];

check("the folder is the store's own path segment", loraFolder(mixed[0]) === "krea2" && loraFolder(mixed[1]) === "wan_i2v");
check("an adapter sitting directly in loras/ has no folder", loraFolder(mixed[4]) === null);
check("a checkpoint has no folder", loraFolder(catalogue[2]) === null);

// The table has to name the six folders the store actually holds, and every family it names has to be a family
// the engine really has - otherwise the filter would quietly hide adapters under a typo'd key.
const bridgeSrc = fs.readFileSync(path.join(root, "backend", "app", "engine", "engine_bridge.py"), "utf8");
const tableFolders = Object.keys(LORA_FOLDERS).sort();
check(
  "the table covers exactly the folders the store holds",
  same(tableFolders, ["krea2", "ltx2", "minimax_h3", "qwen21", "wan", "wan_i2v"]),
  show(tableFolders)
);
const namedFamilies = [...new Set(Object.values(LORA_FOLDERS).flat())].sort();
const missing = namedFamilies.filter((family) => !new RegExp(`"${family}"\\s*:`).test(bridgeSrc));
check("every family the table names is a real engine family", missing.length === 0, show(missing));

check("an adapter from the model's own folder is 'family'", loraFit(mixed[0], "krea_noct") === "family");
check("an adapter from another family's folder is 'other'", loraFit(mixed[0], "wan22") === "other");
check("a folder the table does not list is 'unknown', never 'other'", loraFit(mixed[3], "wan22") === "unknown");
check("an adapter with no folder is 'unknown'", loraFit(mixed[4], "wan22") === "unknown");
check("no selected family means nothing is filtered", loraFit(mixed[0], null) === "unknown");

check("scope all offers every adapter, A-Z", filterLoras(mixed, { scope: "all" }).length === 5);
check(
  "scope family hides another family's adapters but keeps the unknown ones",
  same(filterLoras(mixed, { family: "wan22", scope: "family" }).map((m) => m.model_id),
    ["loose_adapter", "mystery_adapter", "wan2.2_i2v_A14b_high_noise"]),
  show(filterLoras(mixed, { family: "wan22", scope: "family" }).map((m) => m.model_id))
);
check(
  "the H3 adapters are found by the H3 families",
  filterLoras(mixed, { family: "h3_fl2va", scope: "family" }).some((m) => m.model_id === "minimax_h3_detail")
);
check("search matches the id", same(filterLoras(mixed, { query: "krea" }).map((m) => m.model_id), ["krea2_general_edit_v2"]));
check("search matches the folder as well as the id", filterLoras(mixed, { query: "minimax" }).length === 1);
check("search is case-insensitive", filterLoras(mixed, { query: "MYSTERY" }).length === 1);
check(
  "every term has to match (AND, not OR)",
  filterLoras(mixed, { query: "wan noise" }).length === 1 && filterLoras(mixed, { query: "wan krea" }).length === 0,
  show(filterLoras(mixed, { query: "wan noise" }).map((m) => m.model_id))
);
check("a blank query filters nothing", filterLoras(mixed, { query: "   " }).length === 5);
check(
  "the scope and the search compose",
  filterLoras(mixed, { family: "wan22", scope: "family", query: "wan" }).length === 1
);
check(
  "a family no folder is made for is not filtered to nothing (sulphur has no folder in the store)",
  filterLoras(mixed, { family: "sulphur", scope: "family" }).length === 5,
  show(filterLoras(mixed, { family: "sulphur", scope: "family" }).map((m) => m.model_id))
);

// The ticket asked for -2 … 2. The gateway refuses anything below -1 (engine_bridge.py LORA_STRENGTH_RANGE), so
// the slider's floor is the wire's floor: a control that offers a value the request rejects is the class of bug
// Z-152, Z-156, Z-158 and Z-163 were. Pinned against the backend's own constant rather than restated here.
const range = /LORA_STRENGTH_RANGE\s*=\s*\(([^)]*)\)/.exec(bridgeSrc);
const wireRange = range ? range[1].split(",").map((v) => Number(v.trim())) : null;
check(
  "the slider's range is the gateway's own LORA_STRENGTH_RANGE",
  wireRange !== null && wireRange[0] === LORA_WEIGHT_MIN && wireRange[1] === LORA_WEIGHT_MAX,
  `wire=${show(wireRange)} ui=[${LORA_WEIGHT_MIN}, ${LORA_WEIGHT_MAX}]`
);

// A stack on a route whose family takes no adapters is a job the core refuses outright. The claim is pinned to
// the core's own refusals, not to the ticket. The dit2d families apply adapters (stage D), so the invariant is
// the family-keyed predicate below, not a line count: generic routes still refuse (the lines exist), and no
// refusal line names a dit2d family.
const coreSrc = fs.readFileSync(path.join(root, "native", "core", "src", "ipc_engine.cpp"), "utf8");
const refusals = coreSrc.split("\n").filter((line) => /LoRAs\) are not defined by this route/.test(line));
check("the core still refuses a LoRA list on the routes that take none", refusals.length >= 2, `${refusals.length} refusal(s)`);
check("no refusal line names a dit2d family (they apply adapters)",
  !refusals.some((line) => /dit2d|krea|qwen21/.test(line)), refusals.join(" | "));
check("a native route is refused", routeRefusesLoras({ mode: "native" }) === true);
check("a hybrid route is refused", routeRefusesLoras({ mode: "hybrid" }) === true);
check("a legacy route takes adapters", routeRefusesLoras({ mode: "legacy" }) === false);
check("a route the gateway did not publish makes no claim", routeRefusesLoras(null) === false && routeRefusesLoras(undefined) === false);

const drawerSrc = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "LoraDrawer.tsx"), "utf8");

// -- Z-269: how much of the store the core has answered, and the drawer's own ask -------------------------------
console.log("\n# the core's coverage (Z-269)");
const { doorCoverage } = first;
const withVerdict = (id, family, fit, reason = "") => ({
  ...loraIn(id, "krea2"), core_verdicts: { [family]: { fit, reason } },
});
const covered = [
  withVerdict("a-one", "krea_noct", true),
  withVerdict("b-two", "krea_noct", false, "rank 256 is above this family's 64"),
  loraIn("c-three", "krea2"),
  { ...loraIn("d-four", "krea2"), core_verdicts: { krea_noct: { fit: "yes" } } },   // malformed: not a boolean
];
const cov = doorCoverage(covered, "krea_noct");
check("coverage counts the answers the core gave, not the rows", cov.answered === 2 && cov.total === 4 && cov.missing === 2, show(cov));
check("a malformed verdict is no answer, the rule coreVerdict applies", doorCoverage([covered[3]], "krea_noct").answered === 0);
check("no selected family answers nothing", doorCoverage(covered, null).answered === 0 && doorCoverage(covered, null).total === 4);
check("a fully answered store has nothing missing", doorCoverage(covered.slice(0, 2), "krea_noct").missing === 0);
check("an empty catalogue is 0 of 0", show(doorCoverage([], "krea_noct")) === show({ answered: 0, total: 0, missing: 0, pending: 0 }));

console.log("\n# pending is not the same silence as absent (Z-297)");
// The catalogue serves a row it has not finished inspecting as `pending == true` with no `fit`. Absent means no
// core will ever ask. A panel that reads both as "unasked" tells the user the opposite thing in each case.
const pendingRow = { ...loraIn("p-one", "krea2"), core_verdicts: { krea_noct: { pending: true } } };
const arrivedRow = { ...loraIn("a-one", "krea2"), core_verdicts: { krea_noct: { fit: true, pending: true } } };
const absentRow = loraIn("n-one", "krea2");
check("a pending row is recognised as pending", coreVerdictPending(pendingRow, "krea_noct") === true);
check("...and still has no verdict, so every refusal path is unchanged", coreVerdict(pendingRow, "krea_noct") === null);
check("a real verdict wins over a stale pending flag", coreVerdictPending(arrivedRow, "krea_noct") === false && coreVerdict(arrivedRow, "krea_noct") !== null);
check("an absent block is not pending (nobody will ask)", coreVerdictPending(absentRow, "krea_noct") === false);
check("a family the core has no row for is not pending", coreVerdictPending(pendingRow, "wan22") === false);
check("a checkpoint is not an adapter", coreVerdictPending(catalogue[2], "krea_noct") === false);

const stackOf = (id) => [{ id, weight: 1 }];
check(
  "a stack of one pending adapter reports the pending state, not unasked",
  stackDoorState(stackOf("p-one"), [pendingRow], "krea_noct").state === "pending"
);
check(
  "...and names the member",
  show(stackDoorState(stackOf("p-one"), [pendingRow], "krea_noct").pending) === show(["p-one"])
);
check(
  "a refusal still wins over a pending member",
  stackDoorState([{ id: "p-one", weight: 1 }, { id: "r-one", weight: 1 }], [pendingRow, withVerdict("r-one", "krea_noct", false, "rank too high")], "krea_noct").state === "refused"
);
check(
  "a truly unasked member still reads unasked, even beside a pending one",
  stackDoorState([{ id: "p-one", weight: 1 }, { id: "n-one", weight: 1 }], [pendingRow, absentRow], "krea_noct").state === "unasked"
);
check(
  "coverage counts the in-flight adapters apart from the answered",
  (() => { const c = doorCoverage([pendingRow, arrivedRow, absentRow], "krea_noct"); return c.answered === 1 && c.pending === 1 && c.missing === 2; })(),
  show(doorCoverage([pendingRow, arrivedRow, absentRow], "krea_noct"))
);
check("the drawer says the core is still inspecting, in its own branch", /data-lora-door-pending/.test(drawerSrc) && /still inspecting/.test(drawerSrc));
check("the coverage line names the in-flight count", /still being inspected/.test(drawerSrc));

// The drawer's ask is bounded and its cap has to cover a fresh gateway: the backend inspects
// `_CORE_VERDICT_BUDGET` (adapter, family) pairs per catalogue read, so a read answers budget/families adapters.
const mainPy = fs.readFileSync(path.join(root, "backend", "app", "main.py"), "utf8");
const budget = Number((/_CORE_VERDICT_BUDGET\s*=\s*(\d+)/.exec(mainPy) ?? [])[1]);
check("the backend still publishes its per-read budget", Number.isFinite(budget) && budget > 0, String(budget));
const drawerCap = Number((/const ASK_READS_MAX = (\d+);/.exec(drawerSrc) ?? [])[1]);
check("the drawer's ask is bounded", Number.isFinite(drawerCap) && drawerCap > 0, String(drawerCap));
check(
  "the cap can cover a fresh gateway with two live families",
  Number.isFinite(drawerCap) && drawerCap * Math.max(1, Math.floor(budget / 2)) >= 88,
  `cap ${drawerCap} x ${Math.floor(budget / 2)} = ${drawerCap * Math.floor(budget / 2)}`
);
check("the ask reads the catalogue through the store's own fetchModels", /await fetchModels\(\)/.test(drawerSrc));
check("it stops when the core stops answering rather than spinning", /stalled >= 2/.test(drawerSrc));
check("it re-reads the count from the store, not from a stale closure", /doorCoverage\(useModelStore\.getState\(\)\.models/.test(drawerSrc));
check("the drawer prints how many of how many the core answered", /The core has answered \{coverage\.answered\} of \{coverage\.total\} adapters/.test(drawerSrc));
check("with no core connected the drawer says so instead of offering a dead ask",
  /coreConnected === false/.test(drawerSrc) && /data-lora-no-core/.test(drawerSrc) && /nothing to ask/.test(drawerSrc));
check("the ask is hidden exactly when the gateway says no core is connected",
  /coverage\.missing > 0 && coreConnected !== false/.test(drawerSrc));
check("the action is offered only while a family is selected, something is missing, and a core can answer",
  /\{family !== null && coverage\.missing > 0 && coreConnected !== false && \(/.test(drawerSrc));
check("the drawer has a search field", /aria-label="Search LoRAs"/.test(drawerSrc));
check("the drawer has a scope toggle", /aria-label="LoRA scope"/.test(drawerSrc) && /aria-label="All LoRAs"/.test(drawerSrc));
check("each stacked adapter shows the folder it came from", /data-lora-folder=\{folder\}/.test(drawerSrc));
check("the drawer's rules come from lib/lora.ts, not from inline copies", /filterLoras\(models, \{ family, query, scope \}\)/.test(drawerSrc));
check("the drawer warns before the run when the route refuses adapters", /data-lora-refused/.test(drawerSrc) && /routeRefusesLoras\(selected\?\.route/.test(drawerSrc));
check("the warning offers to clear the stack", /Clear the stack/.test(drawerSrc) && /onClick=\{\(\) => clear\(\)\}/.test(drawerSrc));

// -- the request follows the model: a cross-family adapter is left out of the submission -------------
// Regression (2026-12-15): the persisted stack is model-agnostic, so switching Qwen21 -> Krea kept a
// Qwen adapter in the stack; it was submitted verbatim and the core rejected the whole job, which
// read from the chair as "LoRAs don't work with Krea". The stack itself is kept (switching back
// restores it); only the request body is filtered.
console.log("\n# the stack follows the model");
{
  const s = await load({ boot: 77 });
  const qwenLora = { model_id: "chatrlabs-omni-lora-v0.1-bf16", file: "chatrlabs-omni-lora-v0.1-bf16.safetensors", family: "loras", quant: "bf16", size_gb: 1, relative_path: "loras/qwen21/chatrlabs-omni-lora-v0.1-bf16.safetensors", role: "lora" };
  const kreaLora = { model_id: "krea2_general_edit_v2", file: "krea2_general_edit_v2.safetensors", family: "loras", quant: "bf16", size_gb: 1, relative_path: "loras/krea2/krea2_general_edit_v2.safetensors", role: "lora" };
  const qwenModel = { model_id: "qwen-image-2.1-turbo-int8-convrot", file: "qwen-image-2.1-turbo-int8-convrot.safetensors", family: "qwen", quant: "int8_convrot", size_gb: 1, relative_path: "qwen_2_1/qwen-image-2.1-turbo-int8-convrot.safetensors", role: "checkpoint", engine_family: "qwen21_turbo" };
  const kreaModel = { model_id: "Krea2Raw_quanto_bf16_int8", file: "Krea2Raw_quanto_bf16_int8.safetensors", family: "krea", quant: "int8", size_gb: 1, relative_path: "krea/Krea2Raw_quanto_bf16_int8.safetensors", role: "checkpoint", engine_family: "krea2_raw" };
  s.useModelStore.setState({ models: [qwenModel, kreaModel, qwenLora, kreaLora], selectedModelId: qwenModel.model_id });
  s.useLoraStore.getState().add("chatrlabs-omni-lora-v0.1-bf16");
  s.useLoraStore.getState().add("krea2_general_edit_v2");
  check("setup: both adapters stacked on the qwen pick",
    s.useLoraStore.getState().stack.length === 2, show(s.useLoraStore.getState().stack));
  await s.dispatchGenerate({ prompt: "x", loras: s.loraPayload(s.useLoraStore.getState().stack) });
  const qwenBody = s.sent.at(-1)?.body?.loras ?? [];
  check("on qwen21_turbo the body carries only the qwen adapter",
    same(qwenBody.map((l) => l.id), ["chatrlabs-omni-lora-v0.1-bf16"]), show(qwenBody));
  s.useModelStore.setState({ selectedModelId: kreaModel.model_id });
  check("the stack survives the switch intact (nothing is destroyed)",
    same(s.useLoraStore.getState().stack.map((e) => e.id), ["chatrlabs-omni-lora-v0.1-bf16", "krea2_general_edit_v2"]),
    show(s.useLoraStore.getState().stack));
  await s.dispatchGenerate({ prompt: "x", loras: s.loraPayload(s.useLoraStore.getState().stack) });
  const kreaBody = s.sent.at(-1)?.body?.loras ?? [];
  check("on krea2_raw the body carries only the krea adapter",
    same(kreaBody.map((l) => l.id), ["krea2_general_edit_v2"]), show(kreaBody));
  check("the pure helper agrees",
    same(s.pruneStackForFamily([{ id: "chatrlabs-omni-lora-v0.1-bf16", weight: 1 }], [qwenLora], "krea2_raw"), []));
}

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
