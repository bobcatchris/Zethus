// Handoff Section 5, the Studio side of Prompt+'s reasoning allowance. The choice is one of three (the family's
// own, none, or a brief pass of 64 tokens), and it has to be presence-aware all the way to the wire: "default" puts
// no field on a request, so a job that chooses it is the request it always was, while an explicit 0 survives every
// hop. A falsy `||` anywhere turns the 0 back into "default", which is the bug this probe exists to catch.
//
// Read from the modules the Studio actually runs, bundled with esbuild, with a fetch that keeps what it is given:
//
//   1. the choice and the number it stands for      -> `lib/promptPlusThinking.ts`
//   2. what a generate call puts on the wire        -> `lib/gateway.ts`'s `dispatchGenerate`
//   3. what the standalone rewrite call puts        -> `lib/gateway.ts`'s `dispatchEnhancePrompt`, and what it
//                                                       reads back from a core that says what it did
//   4. the composer store: default, setter, persisted, and what its merge makes of a stored copy
//
//   node tools/ops/probe_prompt_plus_thinking.mjs
//
// CPU only: no gateway, no socket, no GPU, no browser.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");

/** The nearest ancestor of `start` (itself included) that holds `rel`, or null at the drive root. */
function findUp(start, rel) {
  let dir = path.resolve(start);
  for (;;) {
    const candidate = path.join(dir, rel);
    if (fs.existsSync(candidate)) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) return null;
    dir = parent;
  }
}

const esbuildDir = findUp(root, path.join("frontend", "node_modules", "esbuild"));
const depsRoot = esbuildDir === null ? root : path.resolve(esbuildDir, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const SRC = path.join(root, "frontend", "src");
const tempDir = path.join(root, "Temp", "probe_prompt_plus_thinking");
fs.mkdirSync(tempDir, { recursive: true });
globalThis.__ZETHUS_ENV = {};

const ENTRY = path.join(tempDir, "thinking.entry.ts");
const slash = (p) => JSON.stringify(p.replace(/\\/g, "/"));
fs.writeFileSync(
  ENTRY,
  [
    `export * from ${slash(path.join(SRC, "lib", "promptPlusThinking.ts"))};`,
    `export { dispatchEnhancePrompt, dispatchGenerate } from ${slash(path.join(SRC, "lib", "gateway.ts"))};`,
    `export { useComposerStore } from ${slash(path.join(SRC, "store", "useComposerStore.ts"))};`,
  ].join("\n")
);

const out = path.join(tempDir, "thinking.bundle.mjs");
await esbuild.build({
  entryPoints: [ENTRY],
  bundle: true,
  format: "esm",
  outfile: out,
  logLevel: "silent",
  alias: { "@": SRC },
  define: { "import.meta.env": "globalThis.__ZETHUS_ENV" },
  nodePaths: [path.join(depsRoot, "frontend", "node_modules")],
});
const M = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

// --- the checks ----------------------------------------------------------------------------------------
let checks = 0;
const failures = [];
function check(name, ok, detail = "") {
  checks += 1;
  if (!ok) failures.push(`${name}${detail ? ` - ${detail}` : ""}`);
  console.log(`  ${ok ? "PASS" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
}

/** What the next calls send: every request's body, in order, answered by `answer` (a function of the body). */
const sent = [];
let answer = async () => ({ job_id: "job_thinking_probe" });
globalThis.fetch = async (url, init) => {
  const body = JSON.parse(init.body);
  sent.push({ url: String(url), body });
  return { ok: true, status: 200, json: async () => answer(body) };
};
const has = (body, key) => Object.prototype.hasOwnProperty.call(body, key);

console.log("1. the choice and the number it stands for");
check("three choices, in the order the control shows them", JSON.stringify(M.PROMPT_PLUS_THINKING) === '["default","none","brief"]');
check("brief is 64 tokens", M.BRIEF_THINKING_TOKENS === 64, `${M.BRIEF_THINKING_TOKENS}`);
check("the family's own puts no number up", M.promptPlusThinkingTokens("default") === undefined);
check("none puts 0 up, and it is a 0", Object.is(M.promptPlusThinkingTokens("none"), 0));
check("brief puts 64 up", M.promptPlusThinkingTokens("brief") === 64);
check("each choice is known to the guard", M.isPromptPlusThinking("default") && M.isPromptPlusThinking("none") && M.isPromptPlusThinking("brief"));
check("a word this build does not ship is not a choice", !M.isPromptPlusThinking("thorough"));
check("nothing, an empty string and a number are not choices", !M.isPromptPlusThinking(undefined) && !M.isPromptPlusThinking(null)
  && !M.isPromptPlusThinking("") && !M.isPromptPlusThinking(64) && !M.isPromptPlusThinking(0));

console.log("\n2. what a generate call puts on the wire");
const base = { prompt: "a lighthouse in a gale" };
async function sentFor(call) {
  sent.length = 0;
  const ok = await M.dispatchGenerate(call);
  return { ok, body: sent[0]?.body ?? {} };
}
let r = await sentFor({ ...base, promptEnhancer: true });
check("Prompt+ on, no choice made: the switch travels and no allowance field does",
  r.ok && r.body.prompt_enhancer === "T" && !has(r.body, "prompt_enhancer_thinking"), JSON.stringify(Object.keys(r.body).filter((k) => k.includes("enhancer"))));
r = await sentFor({ ...base, promptEnhancer: true, promptEnhancerThinking: 0 });
check("Prompt+ on, none chosen: the wire carries 0, not an absent field",
  r.ok && r.body.prompt_enhancer === "T" && has(r.body, "prompt_enhancer_thinking") && Object.is(r.body.prompt_enhancer_thinking, 0),
  `${r.body.prompt_enhancer_thinking} / present ${has(r.body, "prompt_enhancer_thinking")}`);
r = await sentFor({ ...base, promptEnhancer: true, promptEnhancerThinking: 64 });
check("Prompt+ on, brief chosen: the wire carries 64", r.ok && r.body.prompt_enhancer_thinking === 64, `${r.body.prompt_enhancer_thinking}`);
r = await sentFor({ ...base, promptEnhancer: true, promptEnhancerThinking: undefined });
check("Prompt+ on, the choice left out: still no allowance field", r.ok && !has(r.body, "prompt_enhancer_thinking"));
r = await sentFor({ ...base, promptEnhancer: false, promptEnhancerThinking: 64 });
check("Prompt+ off: neither the switch nor the allowance travels (a rewrite that does not run takes no allowance)",
  r.ok && !has(r.body, "prompt_enhancer") && !has(r.body, "prompt_enhancer_thinking"));

console.log("\n3. the standalone rewrite call, and what it reads back");
// (prompt, mode, imageUrl, seed, durationSeconds, thinkingTokens)
r = await M.dispatchEnhancePrompt("a lighthouse", "text", undefined, 0, undefined, undefined);
check("a seed of 0 is sent as 0 (the Studio side of the seed rule), and no allowance field when none is chosen",
  sent.at(-1).url.endsWith("/api/v1/prompt/enhance") && Object.is(sent.at(-1).body.seed, 0) && !has(sent.at(-1).body, "thinking_tokens"),
  `seed ${sent.at(-1).body.seed}`);
r = await M.dispatchEnhancePrompt("a lighthouse", "text", undefined, undefined, undefined, 0);
check("none chosen: the rewrite call carries thinking_tokens 0", has(sent.at(-1).body, "thinking_tokens") && Object.is(sent.at(-1).body.thinking_tokens, 0));
r = await M.dispatchEnhancePrompt("a lighthouse", "text", undefined, undefined, undefined, 64);
check("brief chosen: the rewrite call carries 64", sent.at(-1).body.thinking_tokens === 64);
check("a seed left out is 42, as before", sent.at(-1).body.seed === 42);
answer = async () => ({
  enhanced_prompt: "a lighthouse",
  rewritten: false,
  thinking_tokens: 0,
  answer_tokens: 0,
  thinking_end: "none",
  seconds: 0.3,
});
r = await M.dispatchEnhancePrompt("a lighthouse", "text");
check("a core that says it rewrote nothing is read as exactly that: rewritten false, and 0 counts read as 0",
  r.ok && r.rewritten === false && Object.is(r.thinkingTokens, 0) && Object.is(r.answerTokens, 0) && r.thinkingEnd === "none",
  `rewritten ${r.rewritten} thinking ${r.thinkingTokens} answer ${r.answerTokens} end ${r.thinkingEnd}`);
answer = async () => ({ enhanced_prompt: "a lighthouse in a gale, seen from the cliff path", seconds: 1.2 });
r = await M.dispatchEnhancePrompt("a lighthouse", "text");
check("a core built before it said says nothing: the four fields are absent, not false and not 0",
  r.ok && r.rewritten === undefined && r.thinkingTokens === undefined && r.answerTokens === undefined && r.thinkingEnd === undefined,
  `rewritten ${r.rewritten} thinking ${r.thinkingTokens}`);
answer = async () => ({});

console.log("\n4. the composer store");
const store = M.useComposerStore;
check("a fresh store asks for the family's own", store.getState().promptPlusThinking === "default");
store.getState().setPromptPlusThinking("brief");
check("the setter takes brief, and it is 64 on the wire's terms",
  store.getState().promptPlusThinking === "brief" && M.promptPlusThinkingTokens(store.getState().promptPlusThinking) === 64);
store.getState().setPromptPlusThinking("none");
check("the setter takes none, and it is 0", store.getState().promptPlusThinking === "none"
  && Object.is(M.promptPlusThinkingTokens(store.getState().promptPlusThinking), 0));
const partial = store.persist.getOptions().partialize(store.getState());
check("the choice is persisted with the other composer settings", partial.promptPlusThinking === "none");
store.getState().setPromptPlusThinking("default");
// What hydration runs on what storage gives back (`merge(persistedState, currentState)`). Called directly: the store
// reads `window.localStorage`, which this process does not have, and it is the merge that decides what a stored copy means.
const merge = store.persist.getOptions().merge;
const fromStorage = (stored) => merge(stored, store.getState());
check("a stored choice of none comes back as none (a 0 does not become the default on the way out of storage)",
  fromStorage({ promptPlusThinking: "none" }).promptPlusThinking === "none");
check("a stored choice this build does not ship is the family's own",
  fromStorage({ promptPlusThinking: "thorough" }).promptPlusThinking === "default");
check("a stored copy from before the control existed is the family's own", fromStorage({ promptPlus: true }).promptPlusThinking === "default");
check("the toggle beside it is not disturbed by the merge", fromStorage({ promptPlus: true }).promptPlus === true);
check("a stored nothing is not a choice either",
  fromStorage({ promptPlusThinking: null }).promptPlusThinking === "default"
  && fromStorage({ promptPlusThinking: 0 }).promptPlusThinking === "default");

console.log("\n5. where the choice is used, read from the source");
const deck = fs.readFileSync(path.join(SRC, "components", "inspector", "InspectorDeck.tsx"), "utf8");
const gateway = fs.readFileSync(path.join(SRC, "lib", "gateway.ts"), "utf8");
check("the control is a select named for what it chooses, with the three choices",
  deck.includes('aria-label="Prompt+ thinking"') && deck.includes('<option value="default">') && deck.includes('<option value="none">')
  && deck.includes('<option value="brief">'));
const sites = deck.split("...promptPlusOptions").length - 1;
check("every generate dispatch spreads the same Prompt+ options", sites === 3, `${sites} sites`);
check("no falsy reading of the allowance is left in the deck or the gateway",
  !/promptPlusThinkingTokens\s*\|\|/.test(deck) && !/promptEnhancerThinking\s*\|\|/.test(gateway) && !/promptEnhancerThinking\s*\|\|/.test(deck));
check("the deck reads the thinking choice through the store's own selector", deck.includes("useComposerStore((s) => s.promptPlusThinking)"));

console.log(
  failures.length
    ? `\n${failures.length} of ${checks} checks FAILED:\n  - ${failures.join("\n  - ")}`
    : `\nAll ${checks} checks passed.`
);
process.exit(failures.length ? 1 : 0);
