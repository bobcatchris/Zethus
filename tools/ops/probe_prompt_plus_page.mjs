// G7 page probe - Prompt+ through the Studio's own button, on the real page against the real stack (Z-387).
//
// `docs/PROOF_PLAN_20261103.md` G7, verbatim pass criteria:
//   - the first call after a start completes without a 504, with its stage text visible;
//   - inside 90 s given the Triton cache is warm (900 s is the ceiling, not the target);
//   - a warm call finishes in 20 s or less, load and unload included;
//   - a call made while a clip renders either waits for the clip or is refused with a named message, and never
//     spills shared memory or kills the clip;
//   - the receipt carries the token count and rate.
//
// **What this probe can and cannot see.** It drives the page and reads what the page shows; it does not read the
// card. The spill and the clip's survival are read from the receipt the *runner* writes (the `vram` events and the
// job's verdict), and this probe only records the job ids it saw so that receipt can be joined to this one. That
// split is deliberate: a page probe that claimed spill 0.0 from inside the browser would be asserting something it
// never measured, which is the failure mode this project keeps paying for.
//
// **Every anchor is pinned by --self-test.** The page has no `data-testid` anywhere, so the selectors are the
// strings the components render (`data-enhance-wait`, the button labels from `enhanceActionLabel`, the wait lines
// from `enhanceWaitText`). A probe whose anchor silently stops matching reports "not found" and looks like a
// product defect - Z-375's CRLF trap in a different costume. `--self-test` bundles the two frontend modules and
// fails if any string this probe matches has moved.
//
//   node tools/ops/probe_prompt_plus_page.mjs --self-test          # CPU only, no page, no card
//
//   # against the stack Cursor starts in W2 (or any launch with a debugging port):
//   node tools/ops/probe_prompt_plus_page.mjs --port 9333 --expect http://127.0.0.1:31100/ \
//        --shot outputs/receipts/ui/g7_prompt_plus.png --receipt outputs/receipts/
//
// Flags: --port 9333, --expect <url prefix>, --wait 180 (s to find the page), --ceiling 900 (s a first call may
// take before this probe calls it dead), --first-budget 90, --warm-budget 20, --with-clip (also do the
// call-beside-a-render case), --prompt "<text>", --shot <png>, --receipt <dir>.
//
// No GPU work of its own: it clicks the page's controls. The stack behind the page is whatever the lease holder
// started, so this runs only inside a window that names it.
//
// Exit codes: 0 every check passed, 1 a check failed, 2 not applicable to this tree (a named SKIP, never a pass).

import { mkdirSync, writeFileSync, readFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : join(root, "frontend");

const argv = process.argv.slice(2);
const args = Object.fromEntries(
  argv.reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1] && !all[i + 1].startsWith("--") ? all[i + 1] : ""]] : acc), []),
);
const SELF_TEST = "self-test" in args;
const PORT = Number(args.port ?? 9333);
const EXPECT = args.expect ?? "http://127.0.0.1:31100/";
const WAIT_S = Number(args.wait ?? 180);
const CEILING_S = Number(args.ceiling ?? 900);
const FIRST_BUDGET_S = Number(args["first-budget"] ?? 90);
const WARM_BUDGET_S = Number(args["warm-budget"] ?? 20);
const WITH_CLIP = "with-clip" in args;
const PROMPT = args.prompt || "a woman standing on a coastline at dusk, wind in her hair, 35mm";
const SHOT = args.shot ?? "";
const RECEIPT_DIR = args.receipt ?? "";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
function check(name, ok, detail = "") {
  results.push({ name, ok: Boolean(ok), detail });
  console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${ok || !detail ? "" : `  <- ${detail}`}`);
}
const note = (line) => console.log(`  ..   ${line}`);

function stamp(d = new Date()) {
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

// ---------------------------------------------------------------------------------------------------------------
// --self-test: the anchors, against the modules the page renders from. CPU only.
// ---------------------------------------------------------------------------------------------------------------
// A worktree carries no node_modules of its own, so esbuild is looked for above the frontend being probed and then
// in the main checkout the worktree was cut from. Guessing one path is how a probe dies on somebody else's tree.
function findNodeModules(start) {
  const tried = [];
  let dir = start;
  for (let i = 0; i < 8; i++) {
    const nm = join(dir, "node_modules");
    tried.push(nm);
    if (existsSync(join(nm, "esbuild"))) return { nm, tried };
    const up = dirname(dir);
    if (up === dir) break;
    dir = up;
  }
  try {
    const top = execFileSync("git", ["-C", root, "worktree", "list", "--porcelain"], { encoding: "utf8" })
      .split("\n")
      .find((l) => l.startsWith("worktree "))
      ?.slice("worktree ".length)
      .trim();
    if (top) {
      const nm = join(top, "frontend", "node_modules");
      tried.push(nm);
      if (existsSync(join(nm, "esbuild"))) return { nm, tried };
    }
  } catch {}
  const env = process.env.ZETHUS_PROBE_NODE_MODULES;
  if (env) {
    tried.push(env);
    if (existsSync(join(env, "esbuild"))) return { nm: env, tried };
  }
  throw new Error(`esbuild not found; looked in ${tried.join(", ")} - set ZETHUS_PROBE_NODE_MODULES to a frontend/node_modules`);
}

async function selfTest() {
  // A tree without the Z-387 client has no wait line to read, so this probe has nothing to pin there. Say that by
  // name and stop: exit 2, never 0, so a vacuous run cannot be read as a pass.
  const clientPath = join(frontend, "src", "lib", "enhanceProgress.ts");
  if (!existsSync(clientPath)) {
    console.log(`\n  [SKIP] G7's subject is not in this tree: ${clientPath} does not exist, so the page carries no`);
    console.log("         wait line and no stage text. Run this against the tree that has the Z-387 client");
    console.log("         (swarm/ui/z387-enhance-progress, or main once it lands).");
    console.log("\nSKIPPED (named) - 0 checks run, nothing claimed");
    process.exit(2);
  }
  const { nm } = findNodeModules(frontend);
  const require = createRequire(join(nm, "..", "package.json"));
  const esbuild = require("esbuild");
  const out = join(root, "Temp", `g7Anchors.${process.pid}.bundle.mjs`);
  mkdirSync(join(root, "Temp"), { recursive: true });
  process.on("exit", () => {
    try { require("node:fs").unlinkSync(out); } catch {}
  });
  await esbuild.build({
    stdin: {
      contents: ['export * from "@/lib/enhanceProgress";', 'export * from "@/lib/enhancedPrompt";'].join("\n"),
      resolveDir: join(frontend, "src"),
      loader: "ts",
    },
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": join(frontend, "src") },
    nodePaths: [nm],
    outfile: out,
    logLevel: "silent",
  });
  const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

  console.log("\n# the wait lines the probe matches while a rewrite is open");
  check("0 s reads as the send line", m.enhanceWaitText(0, true) === "Sending the rewrite to the engine...", m.enhanceWaitText(0, true));
  check("5 s under a minute reads in seconds", m.enhanceWaitText(5000, false) === "Waiting on the language model - 5 s.", m.enhanceWaitText(5000, false));
  check("25 s on a first attempt carries the first-use note", m.enhanceWaitText(25000, true).startsWith("Still waiting at 25 s.") && m.enhanceWaitText(25000, true).includes(m.FIRST_USE_NOTE), m.enhanceWaitText(25000, true));
  check("61 s reads as a clock, not as seconds", m.enhanceWaitText(61000, false).includes("Still waiting at 1:01."), m.enhanceWaitText(61000, false));
  // The module's docstring claims "every branch says how long the click has been open". The 0 to 3 s send line
  // does not - it reads "Sending the rewrite to the engine..." - so the claim is one branch too broad. The
  // property the owner actually needs is asserted here (never blank, and a number from 3 s on); the docstring
  // overstatement is disclosed in the letter rather than fixed here, because the client is mid-landing.
  const branches = [0, 1000, 4000, 25000, 61000, 200000].map((ms) => ({ ms, text: m.enhanceWaitText(ms, true) }));
  check("no branch of the wait line is blank", branches.every((b) => b.text.trim().length > 0), JSON.stringify(branches));
  check(
    "every branch past the first three seconds names the elapsed time",
    branches.filter((b) => b.ms >= 3000).every((b) => /\d/.test(b.text)),
    JSON.stringify(branches.filter((b) => b.ms >= 3000 && !/\d/.test(b.text))),
  );

  console.log("\n# the button labels the probe clicks");
  check("idle, text only", m.enhanceActionLabel({ busy: false, mode: "text", stale: false }) === "Generate (Text only)");
  check("busy reads Rewriting...", m.enhanceActionLabel({ busy: true, mode: "text", stale: false }) === "Rewriting...");
  check("a stale draft offers a re-run", m.enhanceActionLabel({ busy: false, mode: "text", stale: true }) === "Re-run generate (text only)");
  check("the first-use warning shows once, then never", m.firstUseWarning(true) === m.FIRST_USE_NOTE && m.firstUseWarning(false) === null);

  console.log("\n# the cost line the probe reads off the shot (G7's token count and rate)");
  const cost = m.rewriteCostNote(3.24, 140);
  check("a cost note names the words and the seconds", /^140 words - rewritten in 3\.2 s$/.test(cost), cost);
  check("a rewrite with no timing still names its words", m.rewriteCostNote(null, 1) === "1 word", m.rewriteCostNote(null, 1));

  console.log("\n# the markup the selectors hang on (a selector that stops matching must red here, not in W2)");
  const deckPath = join(frontend, "src", "components", "inspector", "InspectorDeck.tsx");
  const deck = readFileSync(deckPath, "utf8").replace(/\r\n/g, "\n");
  check("the wait line carries data-enhance-wait", /role="status"\s+data-enhance-wait/.test(deck) || /data-enhance-wait/.test(deck));
  check("the wait line is a live status region", /role="status"/.test(deck));
  check("the enhance action renders enhanceActionLabel", deck.includes("enhanceActionLabel("));
  check("the prompt field is #deck-prompt", deck.includes('id="deck-prompt"'));
  check("the advanced drawer opens from a titled button", /Advanced prompt options/.test(deck));

  const bad = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - bad}/${results.length} anchors pinned`);
  console.log(bad ? "FAILED" : "ALL PASS");
  process.exit(bad ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------------------------
// the page, over the debugging port (the mechanism probe_desktop_window.mjs already uses)
// ---------------------------------------------------------------------------------------------------------------
async function listPages() {
  try {
    const res = await fetch(`http://127.0.0.1:${PORT}/json/list`);
    return (await res.json()).filter((t) => t.type === "page");
  } catch {
    return [];
  }
}

function connect(wsUrl) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    let next = 0;
    const pending = new Map();
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && pending.has(msg.id)) {
        const { ok, fail } = pending.get(msg.id);
        pending.delete(msg.id);
        msg.error ? fail(new Error(`${msg.error.message}`)) : ok(msg.result);
      }
    };
    ws.onerror = () => reject(new Error("debugging socket failed"));
    ws.onopen = () =>
      resolve({
        send: (method, params = {}) =>
          new Promise((ok, fail) => {
            const id = ++next;
            pending.set(id, { ok, fail });
            ws.send(JSON.stringify({ id, method, params }));
          }),
        close: () => ws.close(),
      });
  });
}

async function evaluate(page, expression) {
  const out = await page.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (out.exceptionDetails) throw new Error(out.exceptionDetails.exception?.description ?? out.exceptionDetails.text);
  return out.result.value;
}

const q = (s) => JSON.stringify(s);

async function live() {
  console.log(`page debugging port ${PORT}, expecting ${EXPECT}`);
  const started = Date.now();
  let target;
  let lastSeen = "(no page)";
  while ((Date.now() - started) / 1000 < WAIT_S) {
    const pages = await listPages();
    lastSeen = pages.map((p) => p.url).join(" | ") || "(no page)";
    target = pages.find((p) => p.url.startsWith(EXPECT));
    if (target) break;
    await sleep(1000);
  }
  check(`the page is open at ${EXPECT}`, target, `last seen: ${lastSeen}`);
  if (!target) finish(1);

  const page = await connect(target.webSocketDebuggerUrl);
  await page.send("Runtime.enable");

  for (let i = 0; i < 60; i++) {
    if (await evaluate(page, "!!document.getElementById('deck-prompt')")) break;
    await sleep(500);
  }
  check("the deck's prompt field is mounted", await evaluate(page, "!!document.getElementById('deck-prompt')"));

  // Record every enhance response the page makes: status (504 is the defect), the job header, the body's tokens.
  await evaluate(
    page,
    `(() => {
       if (window.__wbG7) return true;
       window.__wbG7 = { calls: [] };
       const orig = window.fetch;
       window.fetch = async (...a) => {
         const url = typeof a[0] === "string" ? a[0] : (a[0] && a[0].url) || "";
         const t0 = performance.now();
         const res = await orig(...a);
         if (url.includes("/prompt/enhance")) {
           let body = null;
           try { body = await res.clone().text(); } catch {}
           window.__wbG7.calls.push({
             status: res.status,
             job: res.headers.get("X-Zethus-Job-Id") || res.headers.get("x-zethus-job-id") || null,
             ms: Math.round(performance.now() - t0),
             body: (body || "").slice(0, 4000),
           });
         }
         return res;
       };
       return true;
     })()`,
  );

  // put a prompt in the field the way a person would: the native setter, then an input event React hears
  await evaluate(
    page,
    `(() => {
       const el = document.getElementById('deck-prompt');
       const set = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
       set.call(el, ${q(PROMPT)});
       el.dispatchEvent(new Event('input', { bubbles: true }));
       return el.value.length;
     })()`,
  );
  check("the prompt field took the text", (await evaluate(page, "document.getElementById('deck-prompt').value.length")) > 10);

  const clickByText = `(label) => {
    const b = [...document.querySelectorAll('button')].find((x) => (x.textContent || '').trim() === label);
    if (!b) return false;
    if (b.disabled) return 'disabled';
    b.click();
    return true;
  }`;
  const clickByTitle = `(frag) => {
    const b = [...document.querySelectorAll('button')].find((x) => (x.getAttribute('title') || '').includes(frag));
    if (!b) return false;
    if (b.disabled) return 'disabled';
    b.click();
    return true;
  }`;

  const advanced = await evaluate(page, `(${clickByTitle})("Advanced prompt options")`);
  check("the Advanced drawer opens (where the rewrite button lives)", advanced === true, String(advanced));
  await sleep(400);

  // one rewrite, watched from the click to the moment the wait line clears
  async function oneRewrite(tag) {
    const t0 = Date.now();
    const clicked = await evaluate(page, `(${clickByText})("Generate (Text only)")`);
    if (clicked !== true) {
      check(`${tag}: the rewrite button is clickable`, false, `click returned ${JSON.stringify(clicked)}`);
      return null;
    }
    const seen = new Set();
    let firstText = null;
    let clearedAfter = null;
    while ((Date.now() - t0) / 1000 < CEILING_S) {
      const state = await evaluate(
        page,
        `(() => {
           const w = document.querySelector('[data-enhance-wait]');
           const busy = [...document.querySelectorAll('button')].some((x) => (x.textContent || '').trim() === 'Rewriting...');
           return { wait: w ? (w.textContent || '').trim() : null, busy };
         })()`,
      );
      if (state.wait) {
        if (!firstText) firstText = state.wait;
        seen.add(state.wait.replace(/\d+/g, "#"));
      }
      if (!state.busy && (Date.now() - t0) > 500) {
        clearedAfter = (Date.now() - t0) / 1000;
        break;
      }
      await sleep(200);
    }
    const elapsed = clearedAfter ?? (Date.now() - t0) / 1000;
    const calls = await evaluate(page, "window.__wbG7.calls.slice()");
    const call = calls[calls.length - 1] ?? null;
    return { tag, elapsed, firstText, distinct: [...seen], call };
  }

  console.log("\n# the first rewrite after this start (G7: no 504, stage text visible, inside the first budget)");
  const first = await oneRewrite("first");
  if (first) {
    check("first: the call answered", first.call !== null, "no /prompt/enhance response was recorded");
    check("first: not a 504", first.call && first.call.status !== 504, `status ${first.call?.status}`);
    check("first: the page showed a stage/wait line while it ran", Boolean(first.firstText), JSON.stringify(first.distinct));
    note(`first: ${first.elapsed.toFixed(1)} s, status ${first.call?.status}, job ${first.call?.job ?? "(no header)"}`);
    note(`first: wait lines seen ${JSON.stringify(first.distinct)}`);
    check(`first: inside ${FIRST_BUDGET_S} s`, first.elapsed <= FIRST_BUDGET_S, `${first.elapsed.toFixed(1)} s`);
    if (first.call?.job) note(`first: join this receipt to the job ${first.call.job} in the runner's receipt for spill and verdict`);
  }

  console.log("\n# the warm rewrite (G7: 20 s or less, load and unload included)");
  const warm = await oneRewrite("warm");
  if (warm) {
    check("warm: not a 504", warm.call && warm.call.status !== 504, `status ${warm.call?.status}`);
    note(`warm: ${warm.elapsed.toFixed(1)} s`);
    check(`warm: inside ${WARM_BUDGET_S} s`, warm.elapsed <= WARM_BUDGET_S, `${warm.elapsed.toFixed(1)} s`);
  }

  console.log("\n# the receipt the plan asks for: token count and rate, off the page");
  const cost = await evaluate(
    page,
    `(() => {
       const t = document.body.innerText || '';
       const m = t.match(/(\\d+)\\s+words?\\s*-\\s*rewritten in\\s+([\\d.]+)\\s*s/);
       return m ? { words: Number(m[1]), seconds: Number(m[2]) } : null;
     })()`,
  );
  check("the shot names the rewrite's cost", cost !== null, "no '<n> words - rewritten in <s> s' line on the page");
  if (cost) note(`cost line: ${cost.words} words in ${cost.seconds} s (${(cost.words / cost.seconds).toFixed(1)} words/s)`);

  if (WITH_CLIP) {
    console.log("\n# a rewrite clicked while a clip renders (G7: waits or refuses by name, never kills the clip)");
    const startedClip = await evaluate(
      page,
      `(() => {
         const b = [...document.querySelectorAll('button')].find((x) => /^(Generate|Render)\\b/.test((x.textContent || '').trim()));
         if (!b) return 'no render button';
         if (b.disabled) return 'disabled';
         b.click();
         return true;
       })()`,
    );
    check("the clip started", startedClip === true, String(startedClip));
    let rendering = false;
    for (let i = 0; i < 120; i++) {
      rendering = await evaluate(page, "!!document.querySelector('[aria-label=\"Stop the render\"]')");
      if (rendering) break;
      await sleep(500);
    }
    check("the page says a clip is rendering", rendering, "no Stop-the-render control appeared");
    if (rendering) {
      const beside = await oneRewrite("beside-a-clip");
      const stillRendering = await evaluate(page, "!!document.querySelector('[aria-label=\"Stop the render\"]')");
      if (beside) {
        note(`beside: ${beside.elapsed.toFixed(1)} s, status ${beside.call?.status}`);
        check("beside: the clip was not killed by the rewrite", stillRendering, "the render control vanished while the rewrite ran");
        check(
          "beside: it waited for the clip or refused by name (not a bare 504, not a silent hang)",
          beside.call && (beside.call.status === 200 || (beside.call.status >= 400 && beside.call.status < 500) || /last stage|busy|running/i.test(beside.call.body || "")),
          `status ${beside.call?.status}, body ${(beside.call?.body || "").slice(0, 200)}`,
        );
      }
    }
  }

  if (SHOT) {
    const shot = await page.send("Page.captureScreenshot", { format: "png" });
    mkdirSync(dirname(SHOT), { recursive: true });
    writeFileSync(SHOT, Buffer.from(shot.data, "base64"));
    note(`screenshot: ${SHOT}`);
  }

  const calls = await evaluate(page, "window.__wbG7.calls.slice()");
  if (RECEIPT_DIR) {
    const file = join(RECEIPT_DIR, `${stamp()}_g7_prompt_plus_page.json`);
    mkdirSync(RECEIPT_DIR, { recursive: true });
    writeFileSync(
      file,
      JSON.stringify(
        {
          gate: "G7",
          probe: "tools/ops/probe_prompt_plus_page.mjs",
          at: new Date().toISOString(),
          page: await evaluate(page, "location.href"),
          prompt: PROMPT,
          with_clip: WITH_CLIP,
          calls,
          checks: results,
        },
        null,
        2,
      ),
    );
    note(`receipt: ${file}`);
  }

  page.close();
  finish(results.filter((r) => !r.ok).length ? 1 : 0);
}

function finish(code) {
  const bad = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - bad}/${results.length} checks passed`);
  console.log(bad ? "FAILED" : "ALL PASS");
  process.exit(bad ? 1 : code);
}

if (SELF_TEST) {
  await selfTest();
} else {
  await live();
}
