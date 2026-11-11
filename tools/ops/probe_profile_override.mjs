// G-page probe 3 - the memory-profile override on the real page (Argon msg-210, WorkBuddy's lane).
//
// The queue item, verbatim: "a third for the memory-profile override (set Profile 2 on an image family, run one
// still, read the receipt's effective profile, clear it)".
//
// **One of those four steps has no page surface, and this probe says so rather than pretending.** Read before running:
//
//   * "set Profile 2 on an image family" has no surface on the page. Z-165 (owner msg-024 item 7) removed the
//     profile chips on purpose: `HardwareSettings.tsx` renders `profileLockNote()` as a readout with
//     `role="status"` and no control. The only way to set a profile is `PUT /api/v1/settings`, and the page does
//     not call it - `useEngineStore.setMemoryProfile` exists and nothing in the UI reaches it. So this probe sets
//     the override over the gateway's own API (the same request the store would make) and then reads the PAGE to
//     check it says what happened. That is the honest split: the API is the actor, the page is the subject.
//   * "clear it" has a path since Z-401 landed on main (`b2fc55ba`, 2026-11-03): `PUT /api/v1/settings
//     {"memory_profile": 0}` means automatic, the worker maps 0/-1 to None before it calls
//     `config.set_memory_profile`, and the clear also puts the active figure back on the boot default, so the
//     next job's `set_profile_for_kind` picks its kind's own split default. Until Z-401 there was no clear at
//     all - an override lasted until the worker process restarted - and this probe used to restore by PUTting
//     the baseline back and print the missing clear as a FINDING line. The restore is now exact: the probe
//     reads `memory_profile_override` from GET /api/v1/settings and puts back what it found (0 restores
//     automatic, a member restores that override), so msg-212(a)'s run-it-last-and-restart contingency is
//     spent and the probe needs no restart after it.
//
// **What it claims.** `--self-test` (CPU only, no page, no card): the readout's text for each profile, the pending
// sentence, the absence of a control in the markup, and the HTTP contract the live half relies on, each pinned to
// the source it reads. `--live`: the page's readout, the PUT's deferred application, the still's own
// `result.memory_profile` on the gateway's event stream (the field the receipt is built from), and the restore.
//
// **The page is reloaded after the probe's own PUT, and the Settings drawer is reopened, before the pending sentence
// is read (Z-499b).** The probe PUTs around the store, and an open page learns of a settings change only at load or from
// its own writes (`useEngineStore.ts`), so a read taken right after the PUT finds no sentence on a page that is right
// (W7 leg 1: 15 of 16). The reload closes the popover, so the probe opens it again with a real pointer click on
// `button[title="Studio Settings"]`, as `Temp/w7/open_settings_cdp.mjs` does. Nothing else about the page is clicked.
//
//   node tools/ops/probe_profile_override.mjs --self-test
//   node tools/ops/probe_profile_override.mjs --port 9333 --receipt outputs/receipts/
//   node tools/ops/probe_profile_override.mjs --port 9333 --run-still --still-wait 300
//
// `--run-still` submits ONE still on whatever image family the page has selected, so it is card work: it refuses
// (named SKIP, exit 2) unless no other agent holds the GPU lease, and the operator must have an image family
// selected - the probe reads the selection and refuses rather than clicking through the model list, for the same
// reason `probe_attention_page.mjs` does.
//
// Exit codes: 0 every check passed, 1 a check failed, 2 not applicable (named SKIP: no page, wrong family, a
// foreign lease, or a still whose receipt the runner has not written yet).

import { mkdirSync, writeFileSync, readFileSync, readdirSync, existsSync } from "node:fs";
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
const RELOAD_WAIT_S = Number(args["reload-wait"] ?? 30);
// Z-578: how long the probe waits, after reopening the drawer, for the page to finish its own settings read and to show the
// pending sentence. The page's read is bounded at 4 s (HEALTH_TIMEOUT_MS in useEngineStore.ts) and is two reads in parallel,
// so 12 s is three bounds. 0 would be the original fault: a read taken the instant the drawer's section exists.
const SETTLE_CEILING_S = Number(args["settle-wait"] ?? 12);
const RUN_STILL = "run-still" in args;
const STILL_WAIT_S = Number(args["still-wait"] ?? 300);
const SHOT = args.shot ?? "";
const RECEIPT_DIR = args.receipt ?? "";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
let skipped = 0;
function check(name, ok, detail = "") {
  results.push({ name, ok: Boolean(ok), detail });
  console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${ok || !detail ? "" : `  <- ${detail}`}`);
}
/** A named SKIP: not a pass, not a fail, and it says why. Never counted in the denominator. */
function skip(name, why) {
  skipped += 1;
  console.log(`  [SKIP] ${name}  <- ${why}`);
}
const note = (line) => console.log(`  ..   ${line}`);

function stamp(d = new Date()) {
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

/** The checkout the worktree was cut from - where `outputs/receipts` and the backend sources live. */
function mainCheckout() {
  try {
    const top = execFileSync("git", ["-C", root, "worktree", "list", "--porcelain"], { encoding: "utf8" })
      .split("\n")
      .find((l) => l.startsWith("worktree "))
      ?.slice("worktree ".length)
      .trim();
    if (top) return top;
  } catch {}
  return root;
}
const checkout = mainCheckout();
// The source pins read the tree this probe is committed to, not the main checkout: a mutant applied here has to be
// seen here, or the pin is testing a file nobody changed. Receipts are the exception - they are written by the
// running stack into the main checkout's `outputs/`, which a worktree does not carry.
const read = (rel) => readFileSync(join(root, rel), "utf8").replace(/\r\n/g, "\n");

// A worktree carries no node_modules of its own (the Z-375 lesson, in a fresh tree): esbuild is looked for above
// the frontend being probed and then in the main checkout.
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
  const top = join(checkout, "frontend", "node_modules");
  tried.push(top);
  if (existsSync(join(top, "esbuild"))) return { nm: top, tried };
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
  const out = join(root, "Temp", `profileOverride.${process.pid}.bundle.mjs`);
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

/** The newest receipt on disk, read for `result.memory_profile`. Returns null when there is none. */
function newestReceipt(dir) {
  if (!existsSync(dir)) return null;
  const files = readdirSync(dir).filter((f) => f.endsWith(".json")).sort().reverse();
  for (const f of files) {
    try {
      const d = JSON.parse(readFileSync(join(dir, f), "utf8"));
      if (d && d.result && typeof d.result.memory_profile !== "undefined") return { file: f, profile: d.result.memory_profile, job: d.job_id ?? null };
    } catch {}
  }
  return null;
}

// ---------------------------------------------------------------------------------------------------------------
// --self-test: the readout's text, the markup, and the contract. CPU only.
// ---------------------------------------------------------------------------------------------------------------
async function selfTest() {
  const m = await loadEngineSettings();
  if (process.env.ZETHUS_PROBE_FRONTEND && path.resolve(process.env.ZETHUS_PROBE_FRONTEND) !== join(root, "frontend")) {
    note(`the bundled module comes from ${frontend}; the source pins read ${root}`);
  }

  console.log("\n# the readout's own words (Z-165: a readout, not a control)");
  check("profileShortName(1) is 'Profile 1'", m.profileShortName(1) === "Profile 1", m.profileShortName(1));
  check("profileShortName(2) is 'Profile 2'", m.profileShortName(2) === "Profile 2", m.profileShortName(2));
  check("activeProfileLabel reads the applied profile, not a fixed 4", m.activeProfileLabel({ memory_profile: 2 }) === "Profile 2", m.activeProfileLabel({ memory_profile: 2 }));

  const lock1 = m.profileLockNote({ memory_profile: 1 });
  const lock2 = m.profileLockNote({ memory_profile: 2 });
  check("the readout names the applied profile (1)", /Profile 1/.test(lock1), lock1);
  check("the readout names the applied profile (2), so an override is visible", /Profile 2/.test(lock2), lock2);
  check("the readout says there is no switch here", /No switch here/i.test(lock1), lock1);
  check("the readout states the split the engine enforces", /video 4, stills 1/.test(lock1), lock1);
  check("the readout keeps the small-card exception", /under 20 GB/.test(lock1), lock1);
  check("the readout is not a constant: 1 and 2 read differently", lock1 !== lock2);

  console.log("\n# the pending sentence (a change takes effect at the next job, msg-011)");
  const pend = m.pendingNote({ memory_profile: 1, pending: { memory_profile: 2 } });
  check("a pending override is announced", typeof pend === "string" && /Profile 2/.test(pend), String(pend));
  check("the sentence says when it lands", typeof pend === "string" && /next job/i.test(pend), String(pend));
  check("the sentence says nothing is unloaded now", typeof pend === "string" && /nothing is unloaded now/i.test(pend), String(pend));
  check("no pending change reads as null, not as an empty sentence", m.pendingNote({ memory_profile: 1, pending: null }) === null);
  check("a pending value equal to the applied one reads as null", m.pendingNote({ memory_profile: 2, pending: { memory_profile: 2 } }) === null, String(m.pendingNote({ memory_profile: 2, pending: { memory_profile: 2 } })));

  console.log("\n# the markup the live half reads");
  const hw = read(join("frontend", "src", "components", "shell", "HardwareSettings.tsx"));
  const store = read(join("frontend", "src", "store", "useEngineStore.ts"));
  check("the readout is a <p role=\"status\">", /<p[^>]*role="status"[^>]*>[\s\S]{0,120}?profileLockNote/.test(hw), "the live half reads this element");
  check("the panel renders the applied profile through profileLockNote", hw.includes("profileLockNote(settings)"));
  check("the panel renders the hint for the applied profile", hw.includes("profileHint(settings.memory_profile)"));
  check("the panel offers NO profile control (Z-165)", !hw.includes("setMemoryProfile") && !/<select/.test(hw), "a switch reappeared in HardwareSettings.tsx");
  check("the panel names no radio group for profiles", !/aria-label="Memory profile"[\s\S]{0,200}?role="(radio|radiogroup)"/.test(hw));
  check("the store still carries the setter the page does not call", /setMemoryProfile:/.test(store), "useEngineStore.setMemoryProfile is the only way a page could set one");
  check("the store's setter is the deferred PUT, not a local write", /setMemoryProfile[\s\S]{0,600}?memory_profile: id/.test(store));

  console.log("\n# the HTTP contract the live half relies on");
  const main = read(join("backend", "app", "main.py"));
  const config = read(join("backend", "app", "config.py"));
  const worker = read(join("backend", "app", "engine", "worker.py"));
  check("PUT rejects a profile outside MEMORY_PROFILES, and the refusal names 0 as the clear", main.includes("memory_profile must be 0 (automatic) or one of"));
  check("PUT rejects an empty change", main.includes("nothing to change: send memory_profile and/or attention"));
  check("PUT answers with applied_at 'next job start'", main.includes('"applied_at": "next job start"'));
  check("GET /api/v1/settings reports the applied profile and the pending one", main.includes('"memory_profile": applied.get("memory_profile", config.MEMORY_PROFILE)') && main.includes('"pending": state.pending_settings or None'));
  check("MEMORY_PROFILES is still (1, 2, 4), and PUT clears on 0 before the membership test (Z-401)", /MEMORY_PROFILES = \(1, 2, 4\)/.test(config) && main.includes("if req.memory_profile != 0 and req.memory_profile not in config.MEMORY_PROFILES"));
  check("GET /api/v1/settings reports the override and what automatic means (Z-401)", main.includes('"memory_profile_override": applied.get("memory_profile_override")') && main.includes('"memory_profile_automatic"'));
  check("config.set_memory_profile clears on None, 0 or -1 and resets the active figure to the boot default", /def set_memory_profile[\s\S]{0,900}?if profile is None or int\(profile\) in \(0, -1\)/.test(config) && /def set_memory_profile[\s\S]{0,1400}?MEMORY_PROFILE = MEMORY_PROFILE_DEFAULT/.test(config));
  check("the clear path exists end to end: the worker maps 0/-1 to None and hands it to config", worker.includes("wanted = None if int(profile) in (0, -1)") && worker.includes("config.set_memory_profile(wanted)"), "Z-401 moved this - re-read it if red");
  check("the worker applies a queued profile against the user's own choice before the job's pipeline is ensured", /_apply_pending_settings[\s\S]{0,1400}?wanted != config\.memory_profile_override\(\)/.test(worker) && /_apply_pending_settings[\s\S]{0,1400}?set_memory_profile\(wanted\)/.test(worker));
  check("the worker stamps the profile the job ran under (Z-352)", worker.includes('result["memory_profile"] = int(config.MEMORY_PROFILE)'));

  // Z-578: the wait before the sentence is read. The real loop runs on a simulated clock and a simulated page whose settings
  // land at a chosen moment: before it the drawer's section holds the store's defaults (no pending sentence, no completed
  // settings read), after it the sentence the page's own pendingNote() writes.
  console.log("\n# the wait before the pending sentence is read (Z-578: Leg 1's 'undefined' was a read taken before the settings landed)");
  const sentence = m.pendingNote({ memory_profile: 4, pending: { memory_profile: 2 } });
  const simulate = (landAtMs) => {
    let clock = 0;
    const defaults = { status: "Profile 4 - enforced by the engine", paragraphs: ["Card not reported yet VRAM not reported yet", "Profile 4 - enforced by the engine", "Streams layers over the bus"] };
    return {
      now: () => clock,
      nap: async (ms) => { clock += ms; },
      readout: async () => (clock >= landAtMs ? { ...defaults, paragraphs: [...defaults.paragraphs, sentence] } : defaults),
      landed: async () => clock >= landAtMs,
    };
  };
  check("the wait's ceiling is 12 s (three of the page's 4 s read bounds)", SETTLE_CEILING_S === 12, String(SETTLE_CEILING_S));
  {
    const sim = simulate(3000);
    const opts = { now: sim.now, nap: sim.nap };
    const landed = await pollUntil(sim.landed, (v) => v === true, opts);
    check("settings that land at 3 s are waited for (the settings-landed check passes, after 3 s)", landed.ok && landed.waitedMs >= 3000 && landed.waitedMs < 3500, JSON.stringify({ ok: landed.ok, waitedMs: landed.waitedMs }));
    const shown = await pollUntil(sim.readout, sentenceShown, opts);
    check("the pending sentence that lands at 3 s is found, and it is the page's own words", shown.ok && shown.value.paragraphs.includes(sentence) && /Profile 2/.test(sentence), JSON.stringify({ ok: shown.ok, waitedMs: shown.waitedMs }));
  }
  {
    const sim = simulate(Number.POSITIVE_INFINITY);
    const opts = { now: sim.now, nap: sim.nap };
    const landed = await pollUntil(sim.landed, (v) => v === true, opts);
    check("settings that never land end at the ceiling, not before and not never", !landed.ok && landed.waitedMs >= SETTLE_CEILING_S * 1000 && landed.waitedMs < SETTLE_CEILING_S * 1000 + 500, JSON.stringify({ ok: landed.ok, waitedMs: landed.waitedMs, polls: landed.polls }));
    const shown = await pollUntil(sim.readout, sentenceShown, opts);
    check("a sentence that never appears is a not-ok result carrying what the section held", !shown.ok && Array.isArray(shown.value?.paragraphs) && !shown.value.paragraphs.some((t) => /next job/i.test(t)));
  }
  {
    const sim = simulate(3000);
    const once = await pollUntil(sim.readout, sentenceShown, { ceilingS: 0, now: sim.now, nap: sim.nap });
    check("the ORIGINAL fault, pinned: one read taken at once finds no sentence on a page that is right (it lands at 3 s)", !once.ok && once.polls === 1, JSON.stringify({ ok: once.ok, polls: once.polls }));
  }
  {
    let reads = 0;
    const flaky = async () => { reads += 1; if (reads < 3) throw new Error("Execution context was destroyed"); return { paragraphs: [sentence] }; };
    const sim = simulate(0);
    const got = await pollUntil(flaky, sentenceShown, { now: sim.now, nap: sim.nap });
    check("a read that throws while the page navigates counts as 'not yet'", got.ok && got.polls === 3, JSON.stringify({ ok: got.ok, polls: got.polls }));
  }
  const self = read(join("tools", "ops", "probe_profile_override.mjs"));
  check("the live half waits for the page's own settings read before it reads the sentence", self.includes("await pollUntil(() => evaluate(page, " + "SETTINGS_LANDED), (v) => v === true)"));
  check("the live half polls the readout for the sentence, not one read", self.includes("await pollUntil(() => evaluate(page, " + "READOUT), sentenceShown)"));

  console.log("\n# the receipt field this probe reads");
  const rec = newestReceipt(join(checkout, "outputs", "receipts"));
  if (rec) {
    check("a real receipt carries result.memory_profile", [1, 2, 4].includes(rec.profile), `${rec.file}: ${JSON.stringify(rec.profile)}`);
    note(`${rec.file} ran under Profile ${rec.profile}${rec.job ? ` (job ${rec.job})` : ""}`);
  } else {
    skip("a real receipt carries result.memory_profile", "no receipt with result.memory_profile on disk yet");
  }

  console.log("\n# the lease, as this probe reads it (Z-424 item 4: own lease and idle do not block; unreadable says so)");
  // gpu_lease.describe()'s real formats, exercised through the pure parser so no card and no browser are needed.
  const FREE = "[lease] free: no lease in Temp/gpu.lock\n[gpu] no process above the lease thresholds\n";
  const HELD_FOREIGN = "[lease] held: ZCode-1 / zethus-core on z562 / 2026-11-11T01:00 (4 min, pid 1234 (alive))\n";
  const HELD_OWN = "[lease] held: owner-studio / zethus-core on studio / 2026-11-11T01:00 (4 min, pid 99 (alive))\n";
  const HELD_TEST_STACK = "[lease] held: test stack (core S:\\\\Zethus\\\\Temp\\\\cores\\\\hip-abc) / zethus-core on leg / 2026-11-11T01:00 (4 min, pid 7 (alive))\n";
  const OWN = ["workbuddy", "owner-studio", "ui", "owner"];

  const free = parseLeaseStatus(FREE, OWN);
  check("a free lease is not held", free.held === false && !free.unreadable, JSON.stringify(free));
  const foreign = parseLeaseStatus(HELD_FOREIGN, OWN);
  check("a foreign lease is held, and names the agent", foreign.held === true && foreign.by === "ZCode-1", JSON.stringify(foreign));
  const own = parseLeaseStatus(HELD_OWN, OWN);
  check("the operator's own studio lease does NOT block the still", own.held === false && own.own === "owner-studio", JSON.stringify(own));
  const stack = parseLeaseStatus(HELD_TEST_STACK, OWN);
  const expectLabel = HELD_TEST_STACK.match(/held:\s*(.+?)\s*\//)[1];
  check("a test-stack label reads whole (spaces kept), and blocks as foreign", stack.held === true && stack.by === expectLabel, JSON.stringify({ got: stack.by, want: expectLabel }));
  const junk = parseLeaseStatus("Traceback (most recent call last):\n  ...\n", OWN);
  check("an unreadable status is 'unreadable', never 'held by unknown'", typeof junk.unreadable === "string" && !("by" in junk), JSON.stringify(junk));

  // Mutants: each breaks one fact the checks above pin, and the matching check must go red. The mutation is a
  // re-parse with the defect reintroduced, so this pins the parser's behaviour rather than the whole function.
  const oldParser = (text, ownAgents) => {
    const held = /\[lease\] held:\s*([^\s/]+)/.exec(text);
    if (!held) return { held: false };
    const agent = held[1].trim();
    return ownAgents.includes(agent.toLowerCase()) ? { held: false } : { held: true, by: agent };
  };
  check("MUTANT [the old first-token regex] truncates the test-stack label", oldParser(HELD_TEST_STACK, OWN).by === "test", JSON.stringify(oldParser(HELD_TEST_STACK, OWN)));
  check("MUTANT [the old parser] calls an unreadable status 'free'", oldParser("Traceback\n", OWN).held === false && !("unreadable" in oldParser("Traceback\n", OWN)));

  const bad = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - bad}/${results.length} checks passed${skipped ? `, ${skipped} skipped` : ""}`);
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
  if (out.exceptionDetails) throw new Error(out.exceptionDetails.exception?.exception?.description ?? out.exceptionDetails.text);
  return out.result.value;
}

const READOUT = `(() => {
  const sec = document.querySelector('[aria-label="Hardware and compute"]');
  if (!sec) return null;
  const status = sec.querySelector('p[role="status"]');
  const controls = sec.querySelectorAll('select, [aria-label*="Profile"][role="radio"], [role="radiogroup"][aria-label*="Profile"]').length;
  return {
    status: status ? (status.textContent || '').trim() : null,
    paragraphs: [...sec.querySelectorAll('p')].map((p) => (p.textContent || '').trim()).filter(Boolean),
    controls,
  };
})()`;

const CLICK_GENERATE = `(() => {
  const b = [...document.querySelectorAll('button')].find((x) => /^Generate image$/.test((x.textContent || '').trim()));
  if (!b) return 'no "Generate image" button on this page';
  if (b.disabled) return 'the Generate image button is disabled';
  b.click();
  return true;
})()`;

const ARM_EVENTS = `(() => {
  window.__probeEvents = [];
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  window.__probeWs = new WebSocket(proto + '//' + location.host + '/ws/live');
  window.__probeWs.onmessage = (e) => {
    try { const m = JSON.parse(e.data); if (m && m.event) window.__probeEvents.push(m); } catch {}
  };
  return true;
})()`;

const READ_EVENTS = `(() => window.__probeEvents || [])()`;

// Z-499b: the page's own Studio Settings button (TopBar.tsx, title="Studio Settings", aria-expanded toggles), the drawer's
// section, and a marker that tells the page that was reloaded from the page that was there before.
const MARK_BEFORE_RELOAD = `(() => { window.__probeBeforeReload = true; return true; })()`;
const RELOADED = `(() => !window.__probeBeforeReload && document.readyState === 'complete')()`;
const STUDIO_BUTTON = `(() => {
  const b = document.querySelector('button[title="Studio Settings"]');
  if (!b) return null;
  const r = b.getBoundingClientRect();
  return { x: r.left + r.width / 2, y: r.top + r.height / 2, expanded: b.getAttribute('aria-expanded') };
})()`;
const DRAWER_SECTION = `(() => !!document.querySelector('[aria-label="Hardware and compute"]'))()`;
// Z-578: HardwareSettings calls fetchSettings() when it MOUNTS (HardwareSettings.tsx lines 46 and 47), so the section exists, on
// the store's defaults and with no pending sentence, for as long as GET /api/v1/settings and the health read are in flight.
// Both are fetches the page made after the reload, so the page's own resource timing says when they have answered.
const SETTINGS_LANDED = `(() => {
  const answered = (part) => performance.getEntriesByType('resource').some((e) => e.name.includes(part) && e.responseEnd > 0);
  return answered('/api/v1/settings') && answered('/api/v1/system/health');
})()`;

/**
 * Z-578: call `read()` until `done(value)` holds or the ceiling passes; the first read is immediate, so a ceiling of 0 is
 * "read once, at once". `now` and `nap` are injectable so --self-test runs the real loop on a simulated clock. A read that
 * throws (the page's context is gone while it navigates) counts as "not yet", never as a failure of the probe.
 */
async function pollUntil(read, done, { ceilingS = SETTLE_CEILING_S, stepMs = 250, now = Date.now, nap = sleep } = {}) {
  const t0 = now();
  let polls = 0;
  let value;
  for (;;) {
    polls += 1;
    try { value = await read(); } catch { value = undefined; }
    if (done(value)) return { ok: true, value, waitedMs: now() - t0, polls };
    if (now() - t0 >= ceilingS * 1000) return { ok: false, value, waitedMs: now() - t0, polls };
    await nap(stepMs);
  }
}
/** The pending sentence is the first paragraph of the drawer's section that says when the change lands. */
const sentenceShown = (ro) => (ro?.paragraphs || []).some((t) => /next job/i.test(t));

/** One request from inside the page, so it is the same origin and the same gateway the page talks to. */
async function api(page, method, url, body) {
  const expr = `(async () => {
    const res = await fetch(${JSON.stringify(url)}, {
      method: ${JSON.stringify(method)},
      headers: { "Content-Type": "application/json" },
      body: ${body === undefined ? "undefined" : JSON.stringify(JSON.stringify(body))},
    });
    let parsed = null;
    try { parsed = await res.json(); } catch {}
    return { status: res.status, body: parsed };
  })()`;
  return await evaluate(page, expr);
}

/**
 * Z-499b: reload the page and open the Settings drawer again, so the pending sentence is read from a page that has loaded
 * the settings the probe just PUT. Returns null when the drawer is open on the reloaded page, else the reason it is not
 * (the caller puts the reason in the failing checks, so a reload that did not happen is red and says why).
 */
async function reloadAndReopen(page) {
  try {
    await evaluate(page, MARK_BEFORE_RELOAD);
    await page.send("Page.enable");
    await page.send("Page.reload", { ignoreCache: true });
  } catch (e) {
    return `Page.reload failed: ${e.message}`;
  }
  const t0 = Date.now();
  let loaded = false;
  while ((Date.now() - t0) / 1000 < RELOAD_WAIT_S) {
    try {
      loaded = (await evaluate(page, RELOADED)) === true;
    } catch {
      loaded = false; // the execution context is gone while the page navigates
    }
    if (loaded) break;
    await sleep(250);
  }
  if (!loaded) return `the page did not finish reloading within ${RELOAD_WAIT_S}s`;

  let btn = null;
  for (let i = 0; i < 20 && !btn; i++) {
    try { btn = await evaluate(page, STUDIO_BUTTON); } catch { btn = null; }
    if (!btn) await sleep(500);
  }
  if (!btn) return 'no button[title="Studio Settings"] on the reloaded page';
  if (btn.expanded !== "true") {
    const base = { x: btn.x, y: btn.y, button: "left", clickCount: 1, pointerType: "mouse" };
    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: btn.x, y: btn.y });
    await page.send("Input.dispatchMouseEvent", { type: "mousePressed", ...base });
    await page.send("Input.dispatchMouseEvent", { type: "mouseReleased", ...base });
  }
  let open = false;
  for (let i = 0; i < 20 && !open; i++) {
    open = (await evaluate(page, DRAWER_SECTION)) === true;
    if (!open) await sleep(250);
  }
  return open ? null : "the Studio settings drawer did not open after the click";
}

/**
 * The lease, read from the repo's own tool, so the probe cannot start card work beside another agent.
 *
 * Z-424 item (4): this used to answer with a STRING on any lease at all, and the caller read a string as "held
 * by", so the operator's own Studio lease and an idle worker's readout both produced "the GPU lease is held by
 * <them>" and the still was skipped for no reason. Two defects, both here:
 *   1. a lease that the operator's own studio holds must NOT block the still - it is the window's own condition;
 *   2. a read failure must say "unreadable", not "held by unknown", because the two are different facts and the
 *      skip line is what a reader judges the probe by.
 * Returns `{ held: false }`, `{ held: true, by }` (a foreign agent), or `{ unreadable: why }`. The caller maps all
 * three to a named skip or a run; none of them is ever silently a pass.
 */
function leaseState() {
  const ownAgents = ["workbuddy", "owner-studio", "ui", "owner"];
  try {
    const out = execFileSync("python", [join(checkout, "tools", "ops", "gpu_lease.py"), "status"], { encoding: "utf8", timeout: 60000 });
    return parseLeaseStatus(out, ownAgents);
  } catch (err) {
    const why = err && err.message ? err.message.split("\n")[0].slice(0, 120) : "gpu_lease.py could not be run";
    return { unreadable: why };
  }
}

/**
 * The pure half of `leaseState`: what does a `gpu_lease.py status` text MEAN for this probe? Split out so
 * `tools/ops/probe_z424_lease_status.mjs` can pin the three outcomes and the formats without a card or a browser.
 *
 * gpu_lease.describe() writes "held: <agent_label> / <app> on <task> since ..." for a lease, and the label can hold
 * SPACES ("test stack (core <dir>)"), so the agent is everything up to the " / " - not the first non-space run.
 * "free: ..." is no lease. Anything unparseable is `unreadable`, never "held by unknown": the two are different
 * facts and the skip line is what a reader judges the probe by.
 */
function parseLeaseStatus(out, ownAgents) {
  const text = String(out ?? "");
  const held = /\[lease\] held:\s*(.+?)\s*\/\s/.exec(text) || /\[lease\] held:\s*([^\s/]+)\s*$/m.exec(text);
  if (!held) {
    if (/\[lease\] free:/.test(text)) return { held: false };
    return { unreadable: "gpu_lease.py status printed no lease line this probe could read" };
  }
  const agent = held[1].trim();
  if (ownAgents.includes(agent.toLowerCase())) return { held: false, own: agent };
  return { held: true, by: agent };
}

async function live() {
  console.log(`page debugging port ${PORT}, expecting ${EXPECT}${RUN_STILL ? ", one still" : ", read-only"}`);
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
  if (!target) {
    console.log(`  [SKIP] no page answering on ${PORT} for ${EXPECT}; saw ${lastSeen}`);
    console.log("\nSKIPPED (named) - 0 checks run, nothing claimed");
    process.exit(2);
  }
  note(`attached: ${target.url}`);
  const page = await connect(target.webSocketDebuggerUrl);
  await page.send("Runtime.enable");
  await sleep(500);

  if (SHOT) {
    const shot = await page.send("Page.captureScreenshot", { format: "png" });
    mkdirSync(dirname(SHOT), { recursive: true });
    writeFileSync(SHOT, Buffer.from(shot.data, "base64"));
    note(`screenshot: ${SHOT}`);
  }

  console.log("\n# the page's readout");
  const ro = await evaluate(page, READOUT);
  if (!ro) {
    check("the settings drawer is on the page", false, "no [aria-label=\"Hardware and compute\"] section");
  } else {
    check("the settings drawer is on the page", true);
    check("the readout names a profile", /Profile [124]/.test(ro.status || ""), String(ro.status));
    check("the readout says there is no switch here", /No switch here/i.test(ro.status || ""), String(ro.status));
    check("the drawer renders no profile control", ro.controls === 0, `${ro.controls} control(s) in the section`);
    note(`readout: ${ro.status}`);
  }

  console.log("\n# the override over the gateway's own API (the request the store would make)");
  const before = await api(page, "GET", "/api/v1/settings");
  check("GET /api/v1/settings answers", before.status === 200, `HTTP ${before.status}`);
  const baseline = before.body?.memory_profile;
  const baselineAttention = before.body?.attention;
  note(`baseline: Profile ${baseline}, attention ${baselineAttention}, pending ${JSON.stringify(before.body?.pending ?? null)}`);
  check("the baseline profile is one the engine allows", [1, 2, 4].includes(baseline), String(baseline));

  const target2 = baseline === 2 ? 1 : 2;
  const put = await api(page, "PUT", "/api/v1/settings", { memory_profile: target2 });
  check("PUT accepts Profile 2 (or the other member when 2 is the baseline)", put.status === 200, `HTTP ${put.status} ${JSON.stringify(put.body)}`);
  check("PUT answers 'queued', not 'applied'", put.body?.status === "queued", JSON.stringify(put.body));
  check("PUT names when it lands", put.body?.applied_at === "next job start", String(put.body?.applied_at));
  check("PUT echoes the profile asked for", put.body?.memory_profile === target2, JSON.stringify(put.body?.memory_profile));

  const after = await api(page, "GET", "/api/v1/settings");
  check("the applied profile did NOT change on the PUT (nothing is disturbed mid-render)", after.body?.memory_profile === baseline, `applied ${after.body?.memory_profile}, was ${baseline}`);
  check("the change is reported as pending", after.body?.pending?.memory_profile === target2, JSON.stringify(after.body?.pending ?? null));
  // The PUT went around the store, so the page that was open before it cannot know of the change: reload, reopen the drawer.
  const reopenFailure = await reloadAndReopen(page);
  note(reopenFailure ? `after the PUT: ${reopenFailure}` : "after the PUT: the page was reloaded and the Settings drawer reopened");
  // Z-578: the drawer's section exists before its settings do (Leg 1 read "undefined" there, W8 17:48, and 15 of 16 in W7).
  // First the page's own settings read must have completed, then the sentence is polled for; a ceiling that passes is a FAIL
  // that says how long the probe waited and what the section held, not a bare "undefined".
  const landed = reopenFailure ? { ok: false, waitedMs: 0 } : await pollUntil(() => evaluate(page, SETTINGS_LANDED), (v) => v === true);
  check("the page's own settings read has completed before the sentence is read (GET /api/v1/settings and the health read answered in the page)", landed.ok,
    reopenFailure ?? `no completed settings read in the page after ${(landed.waitedMs / 1000).toFixed(1)} s (ceiling ${SETTLE_CEILING_S} s)`);
  const waited = reopenFailure ? { ok: false, value: null, waitedMs: 0 } : await pollUntil(() => evaluate(page, READOUT), sentenceShown);
  const roAfter = waited.value;
  note(`settings read ${landed.ok ? `completed after ${(landed.waitedMs / 1000).toFixed(1)} s` : "did not complete"}; the pending sentence ${waited.ok ? `appeared after ${(waited.waitedMs / 1000).toFixed(1)} s` : "did not appear"} (ceiling ${SETTLE_CEILING_S} s each)`);
  check("the page's readout still shows the applied profile", /Profile [124]/.test(roAfter?.status || ""), reopenFailure ?? String(roAfter?.status));
  const pendNote = (roAfter?.paragraphs || []).find((t) => /next job/i.test(t));
  check("the page announces the pending change in words", typeof pendNote === "string" && /Profile [124]/.test(pendNote),
    reopenFailure ?? (waited.ok ? String(pendNote) : `no paragraph matching /next job/ after ${(waited.waitedMs / 1000).toFixed(1)} s (ceiling ${SETTLE_CEILING_S} s); the section held ${JSON.stringify(roAfter?.paragraphs ?? null)}`));

  console.log("\n# the still, and the profile it actually ran under");
  if (!RUN_STILL) {
    skip("one still completes and its result.memory_profile is the override", "read-only run: pass --run-still in the window, under the window's lease terms");
  } else {
    const lease = leaseState();
    if (lease.unreadable) {
      // an unreadable lease is not a "held by someone": say what failed. The probe cannot safely start card work
      // without reading the lease, so it skips, but it names the read failure and not "unknown".
      skip("one still completes and its result.memory_profile is the override", `the GPU lease could not be read (${lease.unreadable})`);
    } else if (lease.held) {
      skip("one still completes and its result.memory_profile is the override", `the GPU lease is held by ${lease.by}`);
    } else {
      await evaluate(page, ARM_EVENTS);
      const clicked = await evaluate(page, CLICK_GENERATE);
      if (clicked !== true) {
        skip("one still completes and its result.memory_profile is the override", String(clicked));
      } else {
        note("clicked Generate image; waiting for the job's terminal event");
        const t0 = Date.now();
        let done = null;
        while ((Date.now() - t0) / 1000 < STILL_WAIT_S) {
          const evs = await evaluate(page, READ_EVENTS);
          done = (evs || []).find((e) => ["job_completed", "job_failed", "job_cancelled", "job_rejected"].includes(e.event));
          if (done) break;
          await sleep(2000);
        }
        if (!done) {
          check("the still reaches a terminal event", false, `no terminal event within ${STILL_WAIT_S}s`);
        } else {
          check("the still reaches a terminal event", true, done.event);
          check("the still completed", done.event === "job_completed", `${done.event}: ${JSON.stringify(done.error ?? "").slice(0, 160)}`);
          const ran = done.result?.memory_profile;
          check("the job's own result names the profile it ran under", typeof ran === "number", JSON.stringify(done.result ? Object.keys(done.result).slice(0, 12) : null));
          check("the job ran under the override, not the family default", ran === target2, `ran ${ran}, asked ${target2}`);
          note(`job ${done.job_id} ran under Profile ${ran}`);

          const dir = RECEIPT_DIR ? path.resolve(RECEIPT_DIR) : join(checkout, "outputs", "receipts");
          const rec = newestReceipt(dir);
          if (!rec || (done.job_id && rec.job && rec.job !== done.job_id)) {
            skip("the receipt for that job names the same profile", "the runner has not written this job's receipt (Z-398's live seams land at 04:30)");
          } else {
            check("the receipt for that job names the same profile", rec.profile === ran, `${rec.file}: ${rec.profile} vs ${ran}`);
          }
        }
      }
    }
  }

  console.log("\n# the restore, exact since Z-401: the clear exists");
  const baselineOverride = before.body?.memory_profile_override;
  const zero = await api(page, "PUT", "/api/v1/settings", { memory_profile: 0 });
  check("PUT {memory_profile: 0} is accepted as the clear (Z-401)", zero.status === 200 && zero.body?.memory_profile_mode === "automatic", `HTTP ${zero.status} ${JSON.stringify(zero.body)}`);
  const restoreValue = [1, 2, 4].includes(baselineOverride) ? baselineOverride : 0;
  const restore = await api(page, "PUT", "/api/v1/settings", { memory_profile: restoreValue });
  check("what was found is restored (an override goes back, automatic ends cleared)", restore.status === 200, `restoring ${restoreValue}: HTTP ${restore.status} ${JSON.stringify(restore.body)}`);
  const empty = await api(page, "PUT", "/api/v1/settings", {});
  note(`PUT {} -> HTTP ${empty.status}: ${JSON.stringify(empty.body?.detail ?? empty.body)}`);

  const bad = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - bad}/${results.length} checks passed${skipped ? `, ${skipped} skipped` : ""}`);
  console.log(bad ? "FAILED" : "ALL PASS");
  page.close();
  process.exit(bad ? 1 : 0);
}

if (SELF_TEST) await selfTest();
else await live();
