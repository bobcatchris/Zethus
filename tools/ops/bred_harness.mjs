// Shared harness for the B-RED pinning probes (ZCode-2 spec, Temp/zc2/bred_test_specs.md).
// A probe writes a small page entry that mounts the REAL component (esbuild bundles it from frontend/src with the
// frontend's own tsconfig alias), runs it in headless Chrome under a virtual clock (--virtual-time-budget, so no
// real waiting), and reads the results back out of the dumped DOM (a JSON script tag).
//
// Mutants: each probe seeds its bad cases by rewriting one anchor string in a real source file while bundling
// (an esbuild load plugin; the file on disk is not touched). A mutant is caught when the run reports the check it
// names as failing. A mutant whose anchor is missing fails loudly, so a stale mutant cannot pass silently.
//
// No GPU, no vite server, one esbuild and one Chrome run per page. Scratch lives under S:\Zethus\Temp\bred (never C:).
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");
const workRoot = path.join(root, "Temp", "bred");
const chromePath =
  process.env.ZETHUS_CHROME ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";

/** The Nth occurrence of `from` in `src` replaced by `to`. N = 1 is String.replace's own first match; a missing N throws. */
function replaceOccurrence(src, from, to, n) {
  if (n === 1) return src.replace(from, to);
  let at = -1;
  for (let i = 0; i < n; i += 1) {
    at = src.indexOf(from, at + 1);
    if (at < 0) throw new Error(`mutant occurrence ${n} not found: ${from.slice(0, 60)}`);
  }
  return src.slice(0, at) + to + src.slice(at + from.length);
}

/** An esbuild plugin that rewrites one anchor string in one source file while bundling. */
export function mutantPlugin(fileEnd, from, to, occurrence = 1) {
  return {
    name: `mutant:${fileEnd}`,
    setup(build) {
      build.onLoad({ filter: /\.(tsx?|jsx?)$/ }, async (args) => {
        const norm = args.path.replace(/\\/g, "/");
        if (!norm.endsWith(fileEnd)) return undefined;
        const src = await fs.promises.readFile(args.path, "utf8");
        if (!src.includes(from)) throw new Error(`mutant anchor not found in ${fileEnd}: ${from.slice(0, 60)}`);
        const loader = args.path.endsWith(".tsx") ? "tsx" : args.path.endsWith(".ts") ? "ts" : args.path.endsWith(".jsx") ? "jsx" : "js";
        return { contents: replaceOccurrence(src, from, to, occurrence), loader };
      });
    },
  };
}

/** Bundle one page entry (JS text that mounts the real components) into an IIFE next to its html. */
export async function bundlePage(name, entryText, plugins = []) {
  const dir = path.join(workRoot, name);
  fs.mkdirSync(dir, { recursive: true });
  const entryPath = path.join(dir, "entry.js");
  fs.writeFileSync(entryPath, entryText, "utf8");
  const bundlePath = path.join(dir, "bundle.js");
  await esbuild.build({
    entryPoints: [entryPath],
    bundle: true,
    format: "iife",
    outfile: bundlePath,
    tsconfig: path.join(frontend, "tsconfig.app.json"),
    nodePaths: [path.join(frontend, "node_modules")],
    jsx: "automatic",
    loader: { ".js": "jsx" },
    // The studio reads Vite's import.meta.env (DEV, mock flag); the harness supplies the same shape Vite would in dev.
    define: {
      "process.env.NODE_ENV": '"development"',
      "import.meta.env": '{"DEV":true,"PROD":false,"MODE":"development","BASE_URL":"/","SSR":false}',
    },
    logLevel: "silent",
    plugins,
  });
  const htmlPath = path.join(dir, "index.html");
  fs.writeFileSync(
    htmlPath,
    '<!doctype html><html><head><meta charset="utf-8"></head><body><div id="root"></div><script src="bundle.js"></script></body></html>',
    "utf8",
  );
  return htmlPath;
}

/** Run one page in headless Chrome under a virtual clock and return its result list. */
export function runPageInChrome(htmlPath) {
  const profile = path.join(workRoot, "chrome-profile");
  fs.mkdirSync(profile, { recursive: true });
  const url = "file:///" + htmlPath.replace(/\\/g, "/");
  let out;
  try {
    out = execFileSync(
      chromePath,
      [
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-first-run",
        "--disable-extensions",
        `--user-data-dir=${profile}`,
        "--virtual-time-budget=20000",
        "--dump-dom",
        url,
      ],
      { encoding: "utf8", timeout: 90000, stdio: ["ignore", "pipe", "ignore"], maxBuffer: 64 * 1024 * 1024 },
    );
  } catch (err) {
    out = err.stdout ?? "";
  }
  const match = out.match(/<script type="application\/json" id="bred-result">([\s\S]*?)<\/script>/);
  if (!match) throw new Error("the page wrote no result (the entry crashed before it reported)");
  return JSON.parse(match[1]);
}

/**
 * Run the good page, then each mutant page. Prints one line per check and per mutant.
 * `mutants` items: { label, fileEnd, from, to, expect } where expect is the check name the mutant must trip.
 * Returns the exit code (0 = good run all green, every mutant caught).
 */
export async function runBred({ name, entry, mutants = [] }) {
  let failures = 0;
  let passes = 0;
  const say = (ok, text) => {
    if (ok) passes += 1;
    else failures += 1;
    console.log(`${ok ? "PASS" : "FAIL"}  ${text}`);
  };

  const goodHtml = await bundlePage(`${name}-good`, entry);
  const good = runPageInChrome(goodHtml);
  for (const r of good) say(r.ok, `${r.name}${r.ok ? "" : `   ${r.detail}`}`);

  for (const m of mutants) {
    const html = await bundlePage(`${name}-mutant-${m.key}`, entry, [mutantPlugin(m.fileEnd, m.from, m.to, m.occurrence ?? 1)]);
    const res = runPageInChrome(html);
    const tripped = res.filter((r) => !r.ok).map((r) => r.name);
    const caught = tripped.includes(m.expect);
    say(caught, `mutant "${m.label}" is caught by "${m.expect}"${caught ? "" : ` (tripped: ${tripped.join(", ") || "none"})`}`);
  }

  console.log(`\n${passes} passed, ${failures} failed`);
  return failures === 0 ? 0 : 1;
}
