// CPU-only probe for a refused submit's words (Z-324):
//   frontend/src/lib/gateway.ts  `refusalSentence(body)` - the gateway's own sentence out of a
//                                response body, for BOTH shapes FastAPI uses: a string `detail` for a
//                                refusal written by hand, and a LIST of {loc, msg, type} for one its
//                                schema validation refused.
//
//   node tools/ops/probe_refusal_text.mjs
//
// Why the list matters: reading only the string meant a schema refusal wrote nothing to the shot and
// the Studio said nothing at all - the submit was refused in silence, which is worse than a generic
// sentence. The other direction matters as much: a body with nothing to say must stay silent rather
// than show `[object Object]`, so the null cases are checked as hard as the sentences.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
// A worktree checkout has no node_modules, so the dependency is resolved from the tree that does -
// the shared checkout, found through git's common dir. Same class as Z-331/Z-327's root problem.
function dependencyDir() {
  const local = path.join(root, "frontend");
  if (fs.existsSync(path.join(local, "node_modules", "esbuild"))) return local;
  try {
    const { execFileSync } = require("node:child_process");
    const common = execFileSync("git", ["rev-parse", "--git-common-dir"], { cwd: path.join(root, "tools", "ops"), encoding: "utf8" }).trim();
    let dir = path.resolve(path.join(root, "tools", "ops"), common);
    for (let i = 0; i < 6; i += 1) {
      if (fs.existsSync(path.join(dir, "frontend", "node_modules", "esbuild"))) return path.join(dir, "frontend");
      dir = path.dirname(dir);
    }
  } catch { /* fall through to the local tree */ }
  return local;
}
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = createRequire(path.join(dependencyDir(), "package.json"))("esbuild");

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

function loadGateway() {
  const source = path.join(frontend, "src", "lib", "gateway.ts");
  const out = path.join(tempDir, `z324_gateway_${process.pid}.mjs`);
  const code = esbuild.buildSync({
    entryPoints: [source],
    bundle: true,
    format: "esm",
    platform: "node",
    write: false,
    target: "node20",
    // the project's "@/" alias points at src/, and the bundle must resolve it or the module's own
    // imports fail before refusalSentence is reached
    alias: { "@": path.join(frontend, "src") },
    // third-party packages come from the tree that has node_modules (a worktree has none)
    nodePaths: [path.join(dependencyDir(), "node_modules")],
    // Vite's import.meta.env does not exist under node; the probe wants the non-mock path
    define: { "import.meta.env.DEV": "false", "import.meta.env.VITE_ZETHUS_MOCK": "'0'" },
  });
  fs.writeFileSync(out, code.outputFiles[0].text, "utf8");
  return import(pathToFileURL(out).href);
}

const { refusalSentence } = await loadGateway();

// --- the shape a hand-written refusal has -------------------------------------------------
check("a string detail is the sentence, trimmed",
  refusalSentence({ detail: "  attention must be one of ['auto', 'vsa']  " }) === "attention must be one of ['auto', 'vsa']",
  show(refusalSentence({ detail: "  x  " })));

// --- the shape FastAPI's own schema validation returns ------------------------------------
check("a list detail of {loc, msg, type} becomes a sentence",
  refusalSentence({ detail: [{ loc: ["body", "steps"], msg: "Input should be a valid integer", type: "int_parsing" }] })
    === "Input should be a valid integer",
  show(refusalSentence({ detail: [{ msg: "x" }] })));
check("several list entries are joined, bounded to three",
  refusalSentence({ detail: [
    { msg: "frames must be at most 721" }, { msg: "steps must be at least 1" },
    { msg: "seed must be an integer" }, { msg: "never shown" }] })
    === "frames must be at most 721; steps must be at least 1; seed must be an integer",
  show(refusalSentence({ detail: [{ msg: "a" }, { msg: "b" }, { msg: "c" }, { msg: "d" }] })));
check("a list entry with no msg is skipped rather than shown empty",
  refusalSentence({ detail: [{ loc: ["body"] }, { msg: "real cause" }] }) === "real cause",
  show(refusalSentence({ detail: [{ loc: ["body"] }, { msg: "real cause" }] })));

// --- the silence cases, checked as hard as the sentences ----------------------------------
check("an empty list is silence", refusalSentence({ detail: [] }) === null);
check("a string of spaces is silence", refusalSentence({ detail: "   " }) === null);
check("no detail at all is silence", refusalSentence({}) === null);
check("a null body is silence", refusalSentence(null) === null);
check("a numeric detail is silence (never `[object Object]`)", refusalSentence({ detail: 42 }) === null);
check("a list of non-objects is silence", refusalSentence({ detail: ["a", "b"] }) === null);

console.log(`\n${passes} PASS / ${failures} FAIL`);
process.exit(failures === 0 ? 0 : 1);
