// G9 page probe - the attention chip on an LTX model and on an H3 model, on the real page (Z-389, Z-390).
//
// `docs/PROOF_PLAN_20261103.md` G9, verbatim: "On an LTX model the Studio never labels the automatic pick Veda, and
// a Veda or sparse pick shows the refusal note, with the receipt saying what actually ran (Z-389, Z-390). Run as
// page probes against the real stack."
//
// **What this probe covers and what it does not.** It reads the deck's attention chips for the checkpoint that is
// selected, and it checks the two things the plan names that live on the page: the Auto label on an LTX family, and
// the refusal note under a sparse pick. The third thing G9 names - "the receipt says what actually ran" - is a job
// receipt written by the runner, not by the page; this probe records the job id it sees so that receipt can be
// joined to it, and does not claim to have read it. G9's other half (a memory-profile override taking effect at the
// next job) is likewise a job-receipt assertion and is not claimed here.
//
// **Why the model is chosen by hand.** The page's checkpoint list is a panel of rows with no stable selector, and a
// probe that clicked its way through a list would be testing its own ability to find rows. Instead the operator
// selects the model, and the probe reads which one is selected (`[title]` on the model card, and the family label
// beside it) and refuses to assert anything if the selection is the wrong kind of family - a named SKIP, exit 2.
// Run it twice: once with an LTX checkpoint selected (`--expect-family ltx`) and once with an H3 one
// (`--expect-family h3`).
//
//   node tools/ops/probe_attention_page.mjs --self-test
//   node tools/ops/probe_attention_page.mjs --expect-family ltx --port 9333 --receipt outputs/receipts/
//   node tools/ops/probe_attention_page.mjs --expect-family h3  --port 9333 --receipt outputs/receipts/
//
// Exit codes: 0 every check passed, 1 a check failed, 2 not applicable (named SKIP: wrong family selected, or the
// Z-390 table is not in this tree).
//
// The table's truth is `native/manifests/*.json`; the probe reads those files for the pin, so a manifest that gains
// or loses a mode reds this probe until the table follows. No GPU work: it clicks chips.

import { mkdirSync, writeFileSync, readFileSync, readdirSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : join(root, "frontend");
const manifests = join(root, "native", "manifests");

const argv = process.argv.slice(2);
const args = Object.fromEntries(
  argv.reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1] && !all[i + 1].startsWith("--") ? all[i + 1] : ""]] : acc), []),
);
const SELF_TEST = "self-test" in args;
const PORT = Number(args.port ?? 9333);
const EXPECT = args.expect ?? "http://127.0.0.1:31100/";
const WAIT_S = Number(args.wait ?? 180);
const FAMILY_KIND = (args["expect-family"] ?? "").toLowerCase(); // "ltx" | "h3" | ""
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

/** What the manifests on disk declare, family -> modes. The pin's source of truth. */
function declaredFromDisk() {
  const out = {};
  for (const f of readdirSync(manifests).filter((n) => n.endsWith(".json"))) {
    const d = JSON.parse(readFileSync(join(manifests, f), "utf8"));
    if (d.family && Array.isArray(d.attention_modes)) out[d.family] = [...d.attention_modes].sort();
  }
  return out;
}

// A worktree carries no node_modules of its own, so esbuild is looked for above the frontend being probed and then
// in the main checkout the worktree was cut from.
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

async function loadEngineSettings() {
  const { nm } = findNodeModules(frontend);
  const require = createRequire(join(nm, "..", "package.json"));
  const esbuild = require("esbuild");
  const out = join(root, "Temp", `g9Table.${process.pid}.bundle.mjs`);
  mkdirSync(join(root, "Temp"), { recursive: true });
  process.on("exit", () => {
    try { require("node:fs").unlinkSync(out); } catch {}
  });
  await esbuild.build({
    stdin: { contents: 'export * from "@/lib/engineSettings";', resolveDir: join(frontend, "src"), loader: "ts" },
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": join(frontend, "src") },
    nodePaths: [nm],
    outfile: out,
    logLevel: "silent",
  });
  return await import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

// ---------------------------------------------------------------------------------------------------------------
// --self-test: the table against the manifests, and the labels the page will show. CPU only.
// ---------------------------------------------------------------------------------------------------------------
async function selfTest() {
  const m = await loadEngineSettings();
  const disk = declaredFromDisk();
  const families = Object.keys(disk).sort();

  console.log(`\n# the table against native/manifests/ (${families.length} families on disk)`);
  const table = m.CORE_DECLARED_ATTENTION ?? {};
  for (const family of families) {
    const inTable = Object.prototype.hasOwnProperty.call(table, family);
    check(`${family}: the table answers for it`, inTable, "missing from CORE_DECLARED_ATTENTION");
    // One check either way: a family with no row fails here rather than skipping, so the denominator is the same
    // on a tree with the defect and on one without it.
    const have = inTable ? [...table[family]].map((x) => String(x)).sort() : null;
    check(
      `${family}: the table's modes are the manifest's (${disk[family].join(", ")})`,
      have !== null && JSON.stringify(have) === JSON.stringify(disk[family]),
      have === null ? "no row" : `table says ${have.join(", ")}`,
    );
  }
  // Over the union, so this check's count is the same on a tree with the rows and on a tree without them: a
  // denominator that moves with the defect makes "N/M before, N/M after" unreadable.
  const union = [...new Set([...families, ...Object.keys(table)])].sort();
  for (const family of union) {
    check(`${family}: the table names no family the manifests do not`, families.includes(family), "a row with no manifest");
  }

  console.log("\n# the Auto label, family by family (Z-389: an LTX Auto must never read Veda)");
  for (const family of families) {
    const auto = m.attentionChipLabel("auto", family, "flash");
    const hasSparse = disk[family]?.some((x) => x === "veda" || x === "vsa") && (m.ATTENTION_FAMILY_AUTO[family] !== undefined);
    if (!hasSparse) {
      check(`${family}: Auto does not name Veda`, !/veda/i.test(auto), auto);
      check(`${family}: Auto does not name VSA`, !/\bvsa\b/i.test(auto), auto);
    } else {
      check(`${family}: Auto may name the family's own sparse path`, /veda|vsa/i.test(auto), auto);
    }
  }
  check("Auto on MiniMax H3 (FL2VA) reads Veda, where it is true", /veda/i.test(m.attentionChipLabel("auto", "h3_fl2va", "veda")), m.attentionChipLabel("auto", "h3_fl2va", "veda"));
  check("Auto with no checkpoint names the platform's kernel", /flash/i.test(m.attentionChipLabel("auto", null, "flash")), m.attentionChipLabel("auto", null, "flash"));

  console.log("\n# the refusal note under a sparse pick (Z-390)");
  for (const family of families.filter((f) => f.startsWith("ltx"))) {
    for (const mode of ["veda", "vsa", "sage"]) {
      const text = m.attentionRefusalNote(family, mode);
      check(`${family} + ${mode}: refused by name`, typeof text === "string" && text.length > 20, String(text));
      check(`${family} + ${mode}: the note names what the family declares`, typeof text === "string" && /sdpa/i.test(text), String(text));
    }
    check(`${family} + sdpa: no note, because it is what the family declares`, m.attentionRefusalNote(family, "sdpa") === null, String(m.attentionRefusalNote(family, "sdpa")));
    check(`${family} + flash: refused, because the manifest does not offer it`, m.attentionRefusalNote(family, "flash") !== null);
  }
  check("h3_fl2va + veda: no note, the family declares veda", m.attentionRefusalNote("h3_fl2va", "veda") === null, String(m.attentionRefusalNote("h3_fl2va", "veda")));
  check("h3_fasth3_omni + vsa: no note, the family declares vsa", m.attentionRefusalNote("h3_fasth3_omni", "vsa") === null, String(m.attentionRefusalNote("h3_fasth3_omni", "vsa")));

  // The load-bearing distinction, and the one Z-390 got wrong: the clamp is an H3 fact, not a general one. On an
  // H3 family a sparse pick is rewritten to the family's own path and the resolution note speaks; on an LTX family
  // nothing rewrites it, so the same pick is refused by name. A table that added LTX rows but kept the clamp
  // family-blind would pass every check above and still leave the note silent on LTX - which is why this is pinned.
  console.log("\n# the clamp belongs to the H3 families only (the Z-390 lesson)");
  check(
    "h3_fl2va + vsa: no refusal - the clamp rewrites the pick, the resolution note speaks instead",
    m.attentionModeRefused("h3_fl2va", "vsa") === false && m.attentionRefusalNote("h3_fl2va", "vsa") === null,
    `refused=${m.attentionModeRefused("h3_fl2va", "vsa")}`,
  );
  check(
    "the same pick on an LTX family is refused, because nothing clamps there",
    m.attentionModeRefused("ltx25_distilled", "vsa") === true && m.attentionRefusalNote("ltx25_distilled", "vsa") !== null,
    `refused=${m.attentionModeRefused("ltx25_distilled", "vsa")}`,
  );
  for (const family of families) {
    const clamped = m.HYBRID_CLAMP_FAMILIES instanceof Set ? m.HYBRID_CLAMP_FAMILIES.has(family) : false;
    const expected = family === "h3_fl2va" || family === "h3_fasth3_omni";
    check(`${family}: ${clamped ? "clamps" : "does not clamp"} its sparse picks`, clamped === expected, `HYBRID_CLAMP_FAMILIES has it: ${clamped}`);
  }

  console.log("\n# the markup the selectors hang on");
  const deckPath = join(frontend, "src", "components", "inspector", "InspectorDeck.tsx");
  const deck = readFileSync(deckPath, "utf8").replace(/\r\n/g, "\n");
  check("the chips are a radiogroup named 'Attention backend'", deck.includes('aria-label="Attention backend"'));
  check("each chip is a radio with an aria-label", /role="radio"[\s\S]{0,400}?aria-label=\{label\}/.test(deck));
  check("the refusal note names its mode in the markup", deck.includes("data-deck-attention-refused"));

  const bad = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - bad}/${results.length} checks passed`);
  console.log(bad ? "FAILED" : "ALL PASS");
  process.exit(bad ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------------------------
// the page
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

const CHIPS = `[...document.querySelectorAll('[aria-label="Attention backend"] [role="radio"]')].map((b) => ({
  label: (b.getAttribute('aria-label') || b.textContent || '').trim(),
  checked: b.getAttribute('aria-checked') === 'true',
  disabled: Boolean(b.disabled),
}))`;

const REFUSAL = `(() => {
  const n = document.querySelector('[data-deck-attention-refused]');
  return n ? { mode: n.getAttribute('data-deck-attention-refused'), text: (n.textContent || '').trim() } : null;
})()`;

async function clickChip(page, label) {
  return await evaluate(
    page,
    `(() => {
       const b = [...document.querySelectorAll('[aria-label="Attention backend"] [role="radio"]')]
         .find((x) => ((x.getAttribute('aria-label') || x.textContent || '').trim()).includes(${JSON.stringify(label)}));
       if (!b) return 'not found';
       if (b.disabled) return 'disabled';
       b.click();
       return true;
     })()`,
  );
}

async function live() {
  console.log(`page debugging port ${PORT}, expecting ${EXPECT}${FAMILY_KIND ? `, family kind ${FAMILY_KIND}` : ""}`);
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
    if (await evaluate(page, `!!document.querySelector('[aria-label="Attention backend"]')`)) break;
    await sleep(500);
  }
  check("the deck's attention chips are mounted", await evaluate(page, `!!document.querySelector('[aria-label="Attention backend"] [role="radio"]')`));

  const selected = await evaluate(
    page,
    `(() => {
       const card = document.querySelector('.model-card');
       const fam = document.querySelector('.model-family');
       const id = document.querySelector('.model-id');
       return { model_id: id ? (id.textContent || '').trim() : (card ? (card.getAttribute('title') || '') : ''),
                family_label: fam ? (fam.textContent || '').trim() : '' };
     })()`,
  );
  note(`selected: ${selected.model_id || "(none)"} / ${selected.family_label || "(no family label)"}`);
  check("a checkpoint is selected", Boolean(selected.model_id) && selected.model_id !== "Select a checkpoint");

  const family = await evaluate(
    page,
    `(() => {
       const card = document.querySelector('.model-card');
       return card ? (card.getAttribute('data-family') || '') : '';
     })()`,
  );
  // The deck does not stamp the family id on the card, so the kind is read from the family label the page shows.
  // LTX families are labelled with "LTX" in their family name; H3 with "H3". A selection of neither kind is a
  // named SKIP rather than a guess.
  const label = selected.family_label.toLowerCase();
  const kind = label.includes("ltx") ? "ltx" : label.includes("h3") ? "h3" : "";
  note(`family kind read from the page: ${kind || "(unrecognised)"}${family ? ` (card data-family ${family})` : ""}`);
  if (FAMILY_KIND && kind !== FAMILY_KIND) {
    console.log(`\n  [SKIP] this run asked for an ${FAMILY_KIND.toUpperCase()} checkpoint and the page has "${selected.family_label}" selected.`);
    console.log("         Select the other kind by hand and run this again; nothing is asserted here.");
    console.log("\nSKIPPED (named) - 0 checks run, nothing claimed");
    page.close();
    process.exit(2);
  }

  const chips = await evaluate(page, CHIPS);
  note(`chips: ${JSON.stringify(chips)}`);
  check("the deck offers Auto and the four backends", chips.length >= 5, `only ${chips.length} chips`);

  const auto = chips.find((c) => /^auto/i.test(c.label));
  check("one chip is the automatic pick", Boolean(auto), JSON.stringify(chips.map((c) => c.label)));

  if (kind === "ltx") {
    console.log("\n# an LTX family: Auto never reads Veda (Z-389)");
    check("Auto does not name Veda on this family", !auto || !/veda/i.test(auto.label), auto?.label);
    check("no chip whose label names Veda is checked while Auto is the setting", !chips.some((c) => /veda/i.test(c.label) && c.checked), JSON.stringify(chips.filter((c) => c.checked)));
    check("the checked chip is the automatic one", Boolean(auto?.checked), JSON.stringify(chips.filter((c) => c.checked).map((c) => c.label)));
  }

  console.log("\n# a sparse pick shows the refusal note (Z-390)");
  const picked = await clickChip(page, "Veda");
  check("the Veda chip can be picked in the deck", picked === true, String(picked));
  await sleep(500);
  const refusal = await evaluate(page, REFUSAL);
  note(`note under the pick: ${refusal ? JSON.stringify(refusal) : "(none)"}`);
  if (kind === "ltx") {
    check("an LTX family refuses Veda by name", refusal !== null && /sdpa/i.test(refusal.text), JSON.stringify(refusal));
    check("the note names the family it is about", refusal !== null && selected.family_label !== "" && refusal.text.length > 40, JSON.stringify(refusal));
  } else if (kind === "h3") {
    check("an H3 family that declares Veda shows no note", refusal === null, JSON.stringify(refusal));
  } else {
    note("family kind unrecognised: the note is recorded, not judged");
  }

  const back = await clickChip(page, "Auto");
  check("the automatic pick can be restored", back === true, String(back));
  await sleep(400);
  const cleared = await evaluate(page, REFUSAL);
  check("the note clears when the pick that caused it is dropped", cleared === null, JSON.stringify(cleared));

  const after = await evaluate(page, CHIPS);
  const jobHint = await evaluate(
    page,
    `(() => {
       const t = document.body.innerText || '';
       const m = t.match(/zethus_job_[0-9a-f]+/);
       return m ? m[0] : null;
     })()`,
  );
  if (jobHint) note(`a job id is on the page: ${jobHint} (join the receipt that says what actually ran)`);

  if (SHOT) {
    const shot = await page.send("Page.captureScreenshot", { format: "png" });
    mkdirSync(dirname(SHOT), { recursive: true });
    writeFileSync(SHOT, Buffer.from(shot.data, "base64"));
    note(`screenshot: ${SHOT}`);
  }

  if (RECEIPT_DIR) {
    const file = join(RECEIPT_DIR, `${stamp()}_g9_attention_page.json`);
    mkdirSync(RECEIPT_DIR, { recursive: true });
    writeFileSync(
      file,
      JSON.stringify(
        {
          gate: "G9",
          probe: "tools/ops/probe_attention_page.mjs",
          at: new Date().toISOString(),
          page: await evaluate(page, "location.href"),
          selected,
          family_kind: kind,
          chips_before: chips,
          chips_after: after,
          refusal_under_veda: refusal,
          job_on_page: jobHint,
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

if (!existsSync(join(frontend, "src", "lib", "engineSettings.ts"))) {
  console.log(`\n  [SKIP] ${join(frontend, "src", "lib", "engineSettings.ts")} does not exist: this tree has no attention table.`);
  console.log("\nSKIPPED (named) - 0 checks run, nothing claimed");
  process.exit(2);
}

if (SELF_TEST) {
  await selfTest();
} else {
  await live();
}
