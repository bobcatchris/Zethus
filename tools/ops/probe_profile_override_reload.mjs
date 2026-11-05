// Z-499b: the mock-page test for the reload step of tools/ops/probe_profile_override.mjs (CPU only, no card, no browser).
//
// The override probe PUTs a memory profile around the store and then reads the page for the pending-change sentence. An
// open page only learns of a settings change at load or from its own writes (frontend/src/store/useEngineStore.ts), so a
// read right after the PUT finds no sentence on a page that is right (W7 leg 1: 15 of 16, the one FAIL being the sentence).
// The probe now reloads the page and opens the Settings drawer again before it reads. This file proves that without a
// browser: it starts a mock Chrome DevTools endpoint (HTTP /json/list and a WebSocket at /devtools/page/1) in front of a mock
// gateway and a mock page, runs the real probe against it as a child process (`--live`), and checks the verdict.
//
// The mock page keeps the one property that matters: it knows of a pending change only from the moment it loads. It also
// keeps the two timings a real reload has: the old document answers for a moment after Page.reload is acknowledged, then
// the page is dark while it navigates, then the new document loads with the Settings popover closed.
//
//   node tools/ops/probe_profile_override_reload.mjs
//
// What it pins (each case is one run of the probe, in parallel; exit 0 when every case reads as stated, else 1):
//   R1  a page that learns of the change only at load: the probe reads 17 of 17, ALL PASS, and it clicked the button once
//   R2  a page that learns at once (the control): 17 of 17 as well, the reload costs nothing
//   R3  MUTANT PAGE that never shows the sentence: the probe is RED on "the page announces the pending change in words"
//   R4  MUTANT PAGE whose Settings button does not open the drawer: RED, and the reason names the drawer
//   R5  MUTANT PAGE that acknowledges Page.reload and never reloads: RED, and the reason names the reload
//   R6  MUTANT PROBE with no reload (the W7 bug): RED, 16 of 17, on the sentence, against the page of R1
//   R7  MUTANT PROBE that reloads and never reopens the drawer: RED against the page of R1
//   R8  MUTANT PROBE that does not wait for the reload to finish: RED against the page of R1 (it reads the old document)
//   R9  a page that reopens its drawer at load: 17 of 17 with NO click (the aria-expanded guard); MUTANT PROBE that clicks anyway: RED
//   R10 a page whose Settings button appears 1.5 s after the document is complete: 17 of 17 (the wait for the button); MUTANT PROBE that
//       looks for the button once: RED
//   R11 a run that omits --reload-wait: 17 of 17 (the 30 s default); MUTANT PROBE whose default is 0: RED
//   R12m (Z-578) MUTANT PROBE with no wait for the page's settings read and one readout read at once: RED on the sentence, the original fault

import http from "node:http";
import crypto from "node:crypto";
import path from "node:path";
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync, rmSync } from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const PROBE = path.join(root, "tools", "ops", "probe_profile_override.mjs");
const SCRATCH = path.join(root, "Temp", "probe_profile_override_reload");
const PAGE_URL = "http://127.0.0.1:31100/";
const BUTTON = { x: 946, y: 21.6 };
// Z-578: how long a document's own GET /api/v1/settings and health read take to answer in the mock. Until they have answered
// the drawer shows its defaults and no pending sentence, as the real page does while HardwareSettings fetches on mount.
const SETTLE_MS = 2000;

// ----------------------------------------------------------------------------------------------------------------
// the mock gateway and page
// ----------------------------------------------------------------------------------------------------------------
class World {
  /** mode: stale (learns at load) | live (learns at once) | never (never shows the sentence) | no-reopen | ignore-reload |
   *  reopens (the new document opens its own drawer) | late-button (the button is there 1.5 s after the load) */
  constructor(mode) {
    this.mode = mode;
    this.settings = { applied: 4, override: null, pending: null };
    this.doc = { phase: "alive", marker: false, drawerOpen: true, knownPending: null, settled: true }; // phase: alive | dark
    this.clicks = 0;
    this.reloads = 0;
    this.log = [];
  }

  loadDocument() {
    const doc = { phase: "alive", marker: false, drawerOpen: this.mode === "reopens", knownPending: this.settings.pending, settled: false };
    this.doc = doc;
    setTimeout(() => { doc.settled = true; }, SETTLE_MS); // Z-578: the document's own settings and health reads answer after this
    this.buttonAt = Date.now() + (this.mode === "late-button" ? 1500 : 0);
  }

  reload() {
    this.reloads += 1;
    if (this.mode === "ignore-reload") return;
    setTimeout(() => { this.doc.phase = "dark"; }, 150); // the old document answers for a moment
    setTimeout(() => this.loadDocument(), 450); // dark, then a new document with the popover closed
  }

  gateway(method, url, body) {
    const s = this.settings;
    if (url !== "/api/v1/settings") return { status: 404, body: { detail: "not found" } };
    if (method === "GET") {
      return { status: 200, body: { memory_profile: s.applied, memory_profile_override: s.override, attention: "sdpa", pending: s.pending } };
    }
    if (body?.memory_profile === undefined && body?.attention === undefined) {
      return { status: 422, body: { detail: "nothing to change: send memory_profile and/or attention" } };
    }
    const n = body.memory_profile;
    if (n === 0) {
      s.override = null;
      s.pending = { memory_profile: 0 };
      return { status: 200, body: { status: "queued", memory_profile: 0, memory_profile_mode: "automatic", applied_at: "next job start" } };
    }
    if (![1, 2, 4].includes(n)) return { status: 422, body: { detail: "memory_profile must be 0 (automatic) or one of 1, 2, 4" } };
    s.pending = { memory_profile: n };
    return { status: 200, body: { status: "queued", memory_profile: n, memory_profile_mode: "chosen", applied_at: "next job start" } };
  }

  /** What the drawer's paragraphs say, as the page knows it. */
  paragraphs() {
    const note = `Profile ${this.settings.applied} - enforced by the engine: video 4, stills 1 (stills 4 on a card under 20 GB). No switch here.`;
    const out = ["AMD Radeon RX 7900 XTX24.0 GB", note];
    const known = !this.doc.settled ? null : this.mode === "live" ? this.settings.pending : this.doc.knownPending;
    const n = known?.memory_profile;
    if (this.mode !== "never" && [1, 2, 4].includes(n) && n !== this.settings.applied) {
      out.push(`Profile ${n} takes effect at the next job (nothing is unloaded now)`);
    }
    return out;
  }

  /** Returns the CDP result for Runtime.evaluate, or throws a string (an exception in the page). */
  evaluate(expr) {
    const d = this.doc;
    if (d.phase === "dark") throw "Cannot find context with specified id";
    // Z-578: SETTINGS_LANDED reads the page's own resource timing; the mock answers with the document's settled state.
    if (expr.includes("performance.getEntriesByType")) return d.settled;
    if (expr.includes("window.__probeBeforeReload = true")) { d.marker = true; return true; }
    if (expr.includes("!window.__probeBeforeReload")) return !d.marker;
    if (expr.includes('button[title="Studio Settings"]')) {
      if (Date.now() < (this.buttonAt ?? 0)) return null;   // late-button: the shell has not mounted its top bar yet
      return { x: BUTTON.x, y: BUTTON.y, expanded: d.drawerOpen ? "true" : "false" };
    }
    if (expr.includes("!!document.querySelector('[aria-label=\"Hardware and compute\"]')")) return d.drawerOpen;
    if (expr.includes("p[role=\"status\"]")) {
      if (!d.drawerOpen) return null;
      const paragraphs = this.paragraphs();
      return { status: paragraphs[1], paragraphs, controls: 0 };
    }
    if (expr.includes("fetch(")) {
      const url = JSON.parse(/fetch\((".*?"),/.exec(expr)[1]);
      const method = JSON.parse(/method: (".*?"),/.exec(expr)[1]);
      const bodyText = /body: (undefined|".*"),\n/.exec(expr)[1];
      const body = bodyText === "undefined" ? undefined : JSON.parse(JSON.parse(bodyText));
      return this.gateway(method, url, body);
    }
    throw `the mock page does not know this expression: ${expr.slice(0, 80)}`;
  }

  /** One CDP command. Returns the result object, or throws {message}. */
  command(method, params) {
    this.log.push(method);
    switch (method) {
      case "Runtime.enable":
      case "Page.enable":
        return {};
      case "Page.reload":
        this.reload();
        return {};
      case "Input.dispatchMouseEvent":
        if (params.type === "mousePressed" && this.doc.phase === "alive" && Math.abs(params.x - BUTTON.x) < 14 && Math.abs(params.y - BUTTON.y) < 14) {
          this.clicks += 1;
          if (this.mode !== "no-reopen") this.doc.drawerOpen = !this.doc.drawerOpen;
        }
        return {};
      case "Runtime.evaluate": {
        let value;
        try {
          value = this.evaluate(params.expression);
        } catch (e) {
          return { exceptionDetails: { text: String(e) } };
        }
        if (value === null) return { result: { type: "object", subtype: "null", value: null } };
        return { result: { type: typeof value === "object" ? "object" : typeof value, value } };
      }
      default:
        throw { message: `the mock page does not implement ${method}` };
    }
  }
}

// ----------------------------------------------------------------------------------------------------------------
// the DevTools endpoint: HTTP /json/list and a minimal WebSocket server (RFC 6455, text frames only)
// ----------------------------------------------------------------------------------------------------------------
function frame(text) {
  const payload = Buffer.from(text, "utf8");
  const n = payload.length;
  const head = n < 126 ? Buffer.from([0x81, n]) : n < 65536 ? Buffer.from([0x81, 126, n >> 8, n & 255]) : (() => { const h = Buffer.alloc(10); h[0] = 0x81; h[1] = 127; h.writeBigUInt64BE(BigInt(n), 2); return h; })();
  return Buffer.concat([head, payload]);
}

function serve(world) {
  const server = http.createServer((req, res) => {
    if (req.url === "/json/list") {
      const port = server.address().port;
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify([{ type: "page", url: PAGE_URL, webSocketDebuggerUrl: `ws://127.0.0.1:${port}/devtools/page/1` }]));
    } else {
      res.statusCode = 404;
      res.end();
    }
  });
  server.on("upgrade", (req, socket) => {
    const accept = crypto.createHash("sha1").update(req.headers["sec-websocket-key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest("base64");
    socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
    let buf = Buffer.alloc(0);
    socket.on("error", () => {});
    socket.on("data", (chunk) => {
      buf = Buffer.concat([buf, chunk]);
      for (;;) {
        if (buf.length < 2) return;
        const opcode = buf[0] & 15;
        let len = buf[1] & 127;
        let off = 2;
        if (len === 126) { if (buf.length < 4) return; len = buf.readUInt16BE(2); off = 4; }
        else if (len === 127) { if (buf.length < 10) return; len = Number(buf.readBigUInt64BE(2)); off = 10; }
        if (buf.length < off + 4 + len) return;
        const mask = buf.subarray(off, off + 4);
        const data = Buffer.from(buf.subarray(off + 4, off + 4 + len));
        for (let i = 0; i < data.length; i++) data[i] ^= mask[i % 4];
        buf = buf.subarray(off + 4 + len);
        if (opcode === 8) { socket.end(); return; }
        if (opcode !== 1) continue;
        const msg = JSON.parse(data.toString("utf8"));
        let reply;
        try {
          reply = { id: msg.id, result: world.command(msg.method, msg.params ?? {}) };
        } catch (e) {
          reply = { id: msg.id, error: { message: e.message ?? String(e) } };
        }
        socket.write(frame(JSON.stringify(reply)));
      }
    });
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

// ----------------------------------------------------------------------------------------------------------------
// the cases
// ----------------------------------------------------------------------------------------------------------------
function mutantProbe(name, edits) {
  let text = readFileSync(PROBE, "utf8").replace(/\r\n/g, "\n");
  for (const [from, to] of edits) {
    const hits = text.split(from).length - 1;
    if (hits !== 1) throw new Error(`mutant ${name}: the text to change matches ${hits} times (${from.slice(0, 60)})`);
    text = text.replace(from, () => to);
  }
  mkdirSync(SCRATCH, { recursive: true });
  const file = path.join(SCRATCH, `${name}.mjs`);
  writeFileSync(file, text, "utf8");
  return file;
}

async function runProbe(probeFile, mode, reloadWait = "6") {
  const world = new World(mode);
  const server = await serve(world);
  const port = server.address().port;
  const out = await new Promise((resolve) => {
    const flags = reloadWait === null ? [] : ["--reload-wait", reloadWait];
    const child = spawn(process.execPath, [probeFile, "--live", "--port", String(port), "--expect", PAGE_URL, "--wait", "5", ...flags], { cwd: root });
    let text = "";
    child.stdout.on("data", (b) => (text += b));
    child.stderr.on("data", (b) => (text += b));
    child.on("close", (code) => resolve({ code, text }));
  });
  server.close();
  return { ...out, world };
}

const sentenceFail = /\[FAIL\] the page announces the pending change in words/;
const GOOD = (r) => r.code === 0 && /17\/17 checks passed/.test(r.text) && /ALL PASS/.test(r.text);

async function main() {
  const broken = {
    noReload: mutantProbe("no_reload", [["const reopenFailure = await reloadAndReopen(page);", "const reopenFailure = null;"]]),
    noReopen: mutantProbe("no_reopen", [['if (btn.expanded !== "true") {', "if (false) {"]]),
    noWait: mutantProbe("no_wait", [["loaded = (await evaluate(page, RELOADED)) === true;", "loaded = true;"]]),
    noGuard: mutantProbe("no_guard", [['if (btn.expanded !== "true") {', "if (true) {"]]),
    buttonOnce: mutantProbe("button_once", [["for (let i = 0; i < 20 && !btn; i++) {", "for (let i = 0; i < 1 && !btn; i++) {"]]),
    zeroDefault: mutantProbe("zero_default", [['args["reload-wait"] ?? 30', 'args["reload-wait"] ?? 0']]),
    // Z-578: the original fault - no wait for the page's settings read, and one read of the readout taken at once
    noSettle: mutantProbe("no_settle", [
      ["const landed = reopenFailure ? { ok: false, waitedMs: 0 } : await pollUntil(() => evaluate(page, SETTINGS_LANDED), (v) => v === true);", "const landed = { ok: true, waitedMs: 0 };"],
      ["const waited = reopenFailure ? { ok: false, value: null, waitedMs: 0 } : await pollUntil(() => evaluate(page, READOUT), sentenceShown);", "const waited = reopenFailure ? { ok: false, value: null, waitedMs: 0 } : await pollUntil(() => evaluate(page, READOUT), sentenceShown, { ceilingS: 0 });"],
    ]),
  };
  const cases = [
    { id: "R1", what: "a page that learns of the change at load: 17 of 17, one click", probe: PROBE, mode: "stale", ok: (r) => GOOD(r) && r.world.reloads === 1 && r.world.clicks === 1 },
    { id: "R2", what: "a page that learns at once (the control): 17 of 17", probe: PROBE, mode: "live", ok: GOOD },
    { id: "R3", what: "mutant page, never shows the sentence: RED on the sentence", probe: PROBE, mode: "never", ok: (r) => r.code === 1 && sentenceFail.test(r.text) },
    { id: "R4", what: "mutant page, the button does not open the drawer: RED, the reason names the drawer", probe: PROBE, mode: "no-reopen", ok: (r) => r.code === 1 && /\[FAIL\] the page announces the pending change in words\s+<- the Studio settings drawer did not open after the click/.test(r.text) },
    { id: "R5", what: "mutant page, Page.reload is acknowledged and nothing reloads: RED, the reason names the reload", probe: PROBE, mode: "ignore-reload", ok: (r) => r.code === 1 && /\[FAIL\] the page announces the pending change in words\s+<- the page did not finish reloading/.test(r.text) },
    { id: "R6", what: "mutant probe, no reload (the W7 bug): RED 16 of 17 on the sentence", probe: broken.noReload, mode: "stale", ok: (r) => r.code === 1 && /16\/17 checks passed/.test(r.text) && sentenceFail.test(r.text) },
    { id: "R7", what: "mutant probe, reload without reopening the drawer: RED", probe: broken.noReopen, mode: "stale", ok: (r) => r.code === 1 && sentenceFail.test(r.text) },
    { id: "R9", what: "a page that reopens its own drawer at load: 17 of 17, no click (the aria-expanded guard)", probe: PROBE, mode: "reopens", ok: (r) => GOOD(r) && r.world.clicks === 0 },
    { id: "R9m", what: "mutant probe, clicks the button without the guard: RED on a page whose drawer is already open", probe: broken.noGuard, mode: "reopens", ok: (r) => r.code === 1 && r.world.clicks === 1 && sentenceFail.test(r.text) },
    { id: "R10", what: "a page whose button appears 1.5 s after the load: 17 of 17 (the probe waits for the button)", probe: PROBE, mode: "late-button", ok: (r) => GOOD(r) && r.world.clicks === 1 },
    { id: "R10m", what: "mutant probe, looks for the button once: RED, the reason names the missing button", probe: broken.buttonOnce, mode: "late-button", ok: (r) => r.code === 1 && /no button\[title="Studio Settings"\] on the reloaded page/.test(r.text) && sentenceFail.test(r.text) },
    { id: "R11", what: "a run without --reload-wait: 17 of 17 (the default of 30 s is long enough)", probe: PROBE, mode: "stale", reloadWait: null, ok: GOOD },
    { id: "R11m", what: "mutant probe, the default wait is 0: RED, the reason names the reload", probe: broken.zeroDefault, mode: "stale", reloadWait: null, ok: (r) => r.code === 1 && /did not finish reloading within 0s/.test(r.text) && sentenceFail.test(r.text) },
    { id: "R8", what: "mutant probe, does not wait for the reload to finish: RED", probe: broken.noWait, mode: "stale", ok: (r) => r.code === 1 && sentenceFail.test(r.text) },
    { id: "R12m", what: "mutant probe, no wait for the page's settings read and one readout read at once (the Z-578 fault): RED on the sentence", probe: broken.noSettle, mode: "stale", ok: (r) => r.code === 1 && sentenceFail.test(r.text) && /no paragraph matching \/next job\/ after 0\.0 s/.test(r.text) },
  ];
  const ran = await Promise.all(cases.map(async (c) => ({ c, r: await runProbe(c.probe, c.mode, c.reloadWait === undefined ? "6" : c.reloadWait) })));
  let bad = 0;
  for (const { c, r } of ran) {
    const pass = Boolean(c.ok(r));
    if (!pass) bad += 1;
    const tally = /(\d+\/\d+ checks passed[^\n]*)/.exec(r.text)?.[1] ?? "no tally";
    console.log(`  [${pass ? "PASS" : "FAIL"}] ${c.id}. ${c.what}  (probe exit ${r.code}; ${tally}; reloads ${r.world.reloads}, clicks ${r.world.clicks})`);
    if (!pass) console.log(r.text.split("\n").map((l) => `        | ${l}`).join("\n"));
  }
  try { rmSync(SCRATCH, { recursive: true, force: true }); } catch {}
  console.log(`\nprobe_profile_override_reload: ${cases.length - bad} passed, ${bad} failed - ${bad ? "RED" : "GREEN"}`);
  process.exit(bad ? 1 : 0);
}

await main();
