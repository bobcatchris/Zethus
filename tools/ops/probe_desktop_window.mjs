// Z-015: look into the running desktop window (the exe in desktop\) and check what it really shows.
//
// The window is a WebView2 page. Started with a debugging port it can be inspected like a browser tab:
//
//   $env:WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS = "--remote-debugging-port=9333"
//   & "desktop\Zethus Studio.exe"
//   node tools/ops/probe_desktop_window.mjs --port 9333 --expect http://127.0.0.1:31100/ --shot outputs/receipts/ui/z015_window.png
//
// It waits (up to --wait seconds) for the window to move on from its start page to the expected address, then
// checks that the studio is alive in it: the page title, the app root, the models list and the health over the
// page's own address, the live socket, and that the page has no way to reach a native command.
// No GPU work. Exit code 0 = all checks passed.
//
// --splash progress|failed [--includes "text"]   look at the window's own start page instead: it must show
//                                                the progress line, or a failure (with --includes: the line
//                                                or the detail must contain that text)

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1] ?? ""]] : acc), []),
);
const PORT = Number(args.port ?? 9333);
const SPLASH = args.splash ?? "";
const EXPECT = args.expect ?? (SPLASH ? "http://tauri.localhost/" : "http://127.0.0.1:31100/");
const WAIT_S = Number(args.wait ?? 180);
const SHOT = args.shot ?? "";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
function check(name, ok, detail = "") {
  results.push({ name, ok: Boolean(ok), detail });
  console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${ok || !detail ? "" : `  <- ${detail}`}`);
}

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

console.log(`window debugging port ${PORT}, expecting ${EXPECT}`);
const started = Date.now();
let target;
let lastSeen = "(no window)";
while ((Date.now() - started) / 1000 < WAIT_S) {
  const pages = await listPages();
  lastSeen = pages.map((p) => p.url).join(" | ") || "(no window)";
  target = pages.find((p) => p.url.startsWith(EXPECT));
  if (target) break;
  await sleep(1000);
}
check(`the window opens ${EXPECT}`, target, `last seen: ${lastSeen}`);
if (!target) process.exit(1);
console.log(`  (reached after ${((Date.now() - started) / 1000).toFixed(1)} s)`);

const page = await connect(target.webSocketDebuggerUrl);
await page.send("Runtime.enable");

if (SPLASH) {
  // the start page: wait until the exe has pushed a line (or a failure) into it
  const wantFailed = SPLASH === "failed";
  let seen = {};
  for (let i = 0; i < 60; i++) {
    seen = await evaluate(
      page,
      `({ status: document.getElementById('status')?.textContent ?? '', detail: document.getElementById('detail')?.textContent ?? '',
          failed: document.body.classList.contains('failed'), detailShown: !document.getElementById('detail')?.hidden })`,
    );
    if (wantFailed ? seen.failed : seen.status && seen.status !== "Starting") break;
    await sleep(500);
  }
  console.log(`  status: ${JSON.stringify(seen.status)}`);
  if (seen.detail) console.log(`  detail: ${JSON.stringify(seen.detail.slice(0, 400))}`);
  check(wantFailed ? "the start page shows a failure" : "the start page shows progress", wantFailed ? seen.failed : seen.status && !seen.failed, JSON.stringify(seen));
  if (wantFailed) check("the failure's detail is visible", seen.detailShown && seen.detail.length > 0, JSON.stringify(seen));
  if (args.includes) check(`the text mentions "${args.includes}"`, `${seen.status}\n${seen.detail}`.includes(args.includes), JSON.stringify(seen));
  if (SHOT) {
    const shot = await page.send("Page.captureScreenshot", { format: "png" });
    mkdirSync(dirname(SHOT), { recursive: true });
    writeFileSync(SHOT, Buffer.from(shot.data, "base64"));
    console.log(`  screenshot: ${SHOT}`);
  }
  page.close();
  const bad = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - bad}/${results.length} checks passed`);
  console.log(bad ? "FAILED" : "ALL PASS");
  process.exit(bad ? 1 : 0);
}

// let the studio mount and the first telemetry arrive
for (let i = 0; i < 40; i++) {
  if (await evaluate(page, "document.getElementById('root')?.childElementCount > 0")) break;
  await sleep(500);
}

check("the page title is the studio's", (await evaluate(page, "document.title")) === "Zethus Studio");
check("the studio app is mounted", await evaluate(page, "document.getElementById('root')?.childElementCount > 0"));
check("the header mark is there", await evaluate(page, "document.body.innerText.includes('ZETHUS')"));
check("the composer is there", await evaluate(page, "!!document.querySelector('textarea')"));
const origin = await evaluate(page, "location.origin");
const models = await evaluate(page, "fetch('/api/v1/models').then(r => r.json()).then(j => ({ n: (j.models || []).length, dir: !!j.ckpts_dir })).catch(e => ({ error: String(e) }))");
check("the models list answers over the page's own address", models && models.n > 0 && models.dir, JSON.stringify(models));

const health = await evaluate(page, "fetch('/api/v1/system/health').then(r => r.json()).catch(e => ({ error: String(e) }))");
check("the engine reports its state", health && (health.status === "ok" || health.status === "degraded"), JSON.stringify(health));
check("the shared-memory limit is still 0", health && health.limits && health.limits.vram_shared_limit_mb === 0, JSON.stringify(health?.limits));

const socket = await evaluate(
  page,
  `new Promise((resolve) => {
     const ws = new WebSocket(location.origin.replace(/^http/, 'ws') + '/ws/live');
     const timer = setTimeout(() => { resolve({ opened: false, first: null }); ws.close(); }, 6000);
     ws.onmessage = (ev) => { clearTimeout(timer); resolve({ opened: true, first: typeof ev.data === 'string' ? ev.data.slice(0, 60) : 'binary' }); ws.close(); };
     ws.onerror = () => { clearTimeout(timer); resolve({ opened: false, first: null }); };
   })`,
);
check("the live socket opens and sends telemetry", socket && socket.opened, JSON.stringify(socket));

// The studio is an ordinary web page to the window: no capability is granted to it, so even if the page asks
// the app's bridge for a native command (here: look at a folder), the app refuses.
const ipc = await evaluate(
  page,
  `(async () => {
     const bridge = window.__TAURI_INTERNALS__;
     if (!bridge || typeof bridge.invoke !== 'function') return { bridge: false, allowed: false };
     try { await bridge.invoke('plugin:fs|exists', { path: 'C:\\\\' }); return { bridge: true, allowed: true }; }
     catch (e) { return { bridge: true, allowed: false, why: String(e).slice(0, 90) }; }
   })()`,
);
check(`the studio page cannot reach a native command (${JSON.stringify(ipc)})`, ipc && ipc.allowed === false, JSON.stringify(ipc));

if (SHOT) {
  const shot = await page.send("Page.captureScreenshot", { format: "png" });
  mkdirSync(dirname(SHOT), { recursive: true });
  writeFileSync(SHOT, Buffer.from(shot.data, "base64"));
  console.log(`  screenshot: ${SHOT}`);
}
console.log(`  page origin: ${origin}`);
page.close();

const failed = results.filter((r) => !r.ok).length;
console.log(`\n${results.length - failed}/${results.length} checks passed`);
console.log(failed ? "FAILED" : "ALL PASS");
process.exit(failed ? 1 : 0);
