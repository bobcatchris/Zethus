// CPU-only probe for the phone companion's LAN access gate (frontend/lan.ts, `npm run dev:lan`).
//
//   node tools/ops/probe_lan_gate.mjs
//
// Part 1 checks the pure helpers (loopback test, cookie parsing, key handling, address filtering).
// Part 2 starts a real HTTP server behind the gate on 0.0.0.0 and talks to it twice: over 127.0.0.1 (this
// machine: no key needed) and over one of this machine's own LAN addresses, which the server sees as a
// non-loopback peer, exactly as it would see a phone. It checks the 401, the ?key= redirect and cookie, the
// cookie-carrying request, and that a socket upgrade (the live socket) is refused without the key and
// accepted with it. Part 2b puts the phone-links endpoint (/__phone/links, which hands this machine's page the
// links with the key in them, for the QR code in the top bar) behind the same gate and asks it the same two
// ways, plus the hostile ones: another site's page, a foreign Origin, a signed-in phone, a POST. Part 3 drives
// the vite plugin's hooks with a stand-in server, including what it prints (the links, and the QR code of the
// first one when the terminal can show it).
// What it cannot show: a packet from another device crossing the Windows firewall.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { EventEmitter } from "node:events";
import { networkInterfaces } from "node:os";
import http from "node:http";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
// ZETHUS_PROBE_FRONTEND=<dir> reads lan.ts (and src/lib/qr.ts, phoneLinks.ts beside it) from a copy of the frontend
// instead: a mutation test edits the copy, because vite restarts the dev server whenever the real lan.ts changes.
const frontendDir = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
const out = path.join(tempDir, process.env.ZETHUS_PROBE_FRONTEND ? "lan.copy.bundle.mjs" : "lan.bundle.mjs");
await esbuild.build({
  entryPoints: [path.join(frontendDir, "lan.ts")],
  bundle: true,
  format: "esm",
  platform: "node",
  outfile: out,
  logLevel: "silent",
  external: ["vite"],
});
const lan = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
function skip(name, why) {
  console.log(`SKIP  ${name}   ${why}`);
}

// --- part 1: helpers ----------------------------------------------------------------------------------
check("isLoopback: 127.x, ::1 and the mapped form are this machine",
  ["127.0.0.1", "127.8.9.10", "::1", "::ffff:127.0.0.1"].every(lan.isLoopback));
check("isLoopback: a LAN address, a mapped LAN address, nothing, are not",
  !["10.0.0.15", "192.168.1.5", "::ffff:10.0.0.15", "fe80::1", "", undefined].some(lan.isLoopback));
const peer = (remoteAddress, headers = {}) => ({ socket: { remoteAddress }, headers });
check("isLocalRequest: a loopback peer is local", lan.isLocalRequest(peer("127.0.0.1")));
check("isLocalRequest: a loopback peer that names a forwarded origin is not (a tunnel on this machine)",
  !lan.isLocalRequest(peer("127.0.0.1", { "x-forwarded-for": "203.0.113.7" }))
    && !lan.isLocalRequest(peer("::1", { forwarded: "for=203.0.113.7" })));

check("readCookie: finds one of several, whatever the spacing",
  lan.readCookie("a=1; zethus_lan=abc123;b=2", "zethus_lan") === "abc123"
    && lan.readCookie("zethus_lan=x", "zethus_lan") === "x"
    && lan.readCookie("  zethus_lan = y ", "zethus_lan") === "y");
check("readCookie: absent, empty, similarly named, or malformed gives null",
  lan.readCookie(undefined, "zethus_lan") === null
    && lan.readCookie("", "zethus_lan") === null
    && lan.readCookie("not_zethus_lan=1; zethus_lan_2=2", "zethus_lan") === null
    && lan.readCookie("zethus_lan=%E0%A4%A", "zethus_lan") === null);
check("sameSecret: equal secrets match; different, shorter, longer, empty and missing do not",
  lan.sameSecret("s3cret-value", "s3cret-value")
    && !lan.sameSecret("s3cret-valuf", "s3cret-value")
    && !lan.sameSecret("s3cret", "s3cret-value")
    && !lan.sameSecret("s3cret-value-and-more", "s3cret-value")
    && !lan.sameSecret("", "s3cret-value")
    && !lan.sameSecret(null, "s3cret-value")
    && !lan.sameSecret(undefined, "s3cret-value"));

check("isPrivateIPv4: the private ranges and the tailnet range, nothing else",
  ["10.0.0.15", "172.16.0.1", "172.31.255.255", "192.168.1.1", "100.64.0.1", "100.127.255.255"].every(lan.isPrivateIPv4)
    && !["172.15.0.1", "172.32.0.1", "100.63.0.1", "100.128.0.1", "8.8.8.8", "169.254.1.1", "192.169.0.1"].some(lan.isPrivateIPv4));
check("isVirtualAdapter: switches, VMs and WSL are skipped, a real adapter and a tailnet are kept",
  ["vEthernet (WSL (Hyper-V firewall))", "vEthernet (Default Switch)", "VMware Network Adapter VMnet8", "docker0", "Loopback Pseudo-Interface 1"].every(lan.isVirtualAdapter)
    && !["Ethernet", "Wi-Fi", "Tailscale", "Ethernet 2"].some(lan.isVirtualAdapter));
const found = lan.lanAddresses();
check("lanAddresses: every address is a private IPv4 on a real adapter",
  found.every((a) => lan.isPrivateIPv4(a.address) && !lan.isVirtualAdapter(a.name)), JSON.stringify(found));
check("ownHostNames: this machine's name, plain and .local", lan.ownHostNames().length === 2 && lan.ownHostNames()[1].endsWith(".local"));

check("phoneLinks: one link per adapter, in order, each ending in the key; none when there is no adapter",
  JSON.stringify(lan.phoneLinks("K3Y-abcdefgh", 31101, [{ name: "Wi-Fi", address: "192.168.1.20" }, { name: "Tailscale", address: "100.64.0.2" }]))
    === JSON.stringify([{ name: "Wi-Fi", url: "http://192.168.1.20:31101/?key=K3Y-abcdefgh" }, { name: "Tailscale", url: "http://100.64.0.2:31101/?key=K3Y-abcdefgh" }])
    && lan.phoneLinks("K3Y-abcdefgh", 31101, []).length === 0);
const asks = (headers) => ({ headers, socket: { remoteAddress: "127.0.0.1" } });
check("isSameOriginRequest: the studio's own page (marked same-origin, typed in the address bar, or an Origin that is the Host) is",
  lan.isSameOriginRequest(asks({ "sec-fetch-site": "same-origin" }))
    && lan.isSameOriginRequest(asks({ "sec-fetch-site": "none" }))
    && lan.isSameOriginRequest(asks({}))
    && lan.isSameOriginRequest(asks({ origin: "http://127.0.0.1:31101", host: "127.0.0.1:31101" })));
check("isSameOriginRequest: another site (cross-site), another port on this machine (same-site), a foreign, null or malformed Origin are not",
  !lan.isSameOriginRequest(asks({ "sec-fetch-site": "cross-site" }))
    && !lan.isSameOriginRequest(asks({ "sec-fetch-site": "same-site" }))
    && !lan.isSameOriginRequest(asks({ origin: "http://localhost:5173", host: "127.0.0.1:31101" }))
    && !lan.isSameOriginRequest(asks({ origin: "null", host: "127.0.0.1:31101" }))
    && !lan.isSameOriginRequest(asks({ origin: "not a url", host: "127.0.0.1:31101" }))
    && !lan.isSameOriginRequest(asks({ "sec-fetch-site": "same-origin", origin: "http://evil.example", host: "127.0.0.1:31101" })));

const OWN_NAMES = ["studio-pc", "studio-pc.local"];
check("isAllowedHost: IP addresses (with or without a port, IPv6 in brackets), localhost and its subdomains, and this machine's names in any case",
  ["127.0.0.1", "127.0.0.1:31101", "192.168.1.20:31101", "100.64.0.2", "[::1]:31101", "[::1]", "[fe80::1]:31101", "localhost", "localhost:31101", "LOCALHOST:31101",
    "studio.localhost:31101", "studio-pc", "studio-pc:31101", "Studio-PC.local:31101"].every((h) => lan.isAllowedHost(h, OWN_NAMES)));
check("isAllowedHost: any other name is not, whatever it starts or ends with: a rebinding page, a look-alike, a missing or malformed Host",
  ["evil.example", "evil.example:31101", "127.0.0.1.evil.example", "localhost.evil.example", "evil.example.localhost.evil.example", "xlocalhost",
    "studio-pc.evil.example", "studio-pc.example:31101", "", undefined, "127.0.0.1:", "a b", "evil.example@127.0.0.1", "127.0.0.1/evil", "[::1", "[]:31101",
    "http://localhost"].every((h) => !lan.isAllowedHost(h, OWN_NAMES)));
check("isAllowedHost: the machine's own names default to this machine's (name and name.local)",
  lan.ownHostNames().every((n) => lan.isAllowedHost(`${n}:31101`)) && !lan.isAllowedHost("not-this-machine-at-all.example:31101"));

check("canDrawQr: a terminal gets the code; so does FORCE_COLOR (1, true, 2, 3 or empty) even into a pipe",
  lan.canDrawQr({}, true) && lan.canDrawQr({ TERM: "xterm-256color", NO_COLOR: "" }, true)
    && ["1", "true", "2", "3", ""].every((v) => lan.canDrawQr({ FORCE_COLOR: v }, false)));
check("canDrawQr: a pipe, NO_COLOR, NODE_DISABLE_COLORS and TERM=dumb do not",
  !lan.canDrawQr({}, false) && !lan.canDrawQr({ NO_COLOR: "1" }, true) && !lan.canDrawQr({ NODE_DISABLE_COLORS: "1" }, true)
    && !lan.canDrawQr({ TERM: "dumb" }, true));
check("canDrawQr: FORCE_COLOR decides when it is set, as in Node itself: 0, false or anything else is off, 1 beats NO_COLOR and TERM=dumb",
  ["0", "false", "no", "off"].every((v) => !lan.canDrawQr({ FORCE_COLOR: v }, true))
    && lan.canDrawQr({ FORCE_COLOR: "1", NO_COLOR: "1" }, false) && lan.canDrawQr({ FORCE_COLOR: "1", TERM: "dumb", NODE_DISABLE_COLORS: "1" }, false));
const sgr = /\u001b\[[0-9;]*m/g;
const qrLines = lan.terminalQr("http://192.168.1.20:31101/?key=K3Y-abcdefgh");
check("terminalQr: a link makes black-on-bright-white block lines of one width, two modules a line, a 2-module margin (a 33-module code: 37 wide, 19 lines)",
  qrLines.length === 19 && qrLines.every((l) => l.startsWith("\u001b[30;107m") && l.endsWith("\u001b[0m") && [...l.replace(sgr, "")].length === 37), `${qrLines.length} lines`);
check("terminalQr: a link too long for a code makes none (the links still print, the code is left out)",
  lan.terminalQr("http://192.168.1.20:31101/?key=" + "x".repeat(300)).length === 0);

const keyDir = path.join(tempDir, "lan_probe");
fs.rmSync(keyDir, { recursive: true, force: true });
const keyFile = path.join(keyDir, "lan-key.txt");
const k1 = lan.lanAccessKey(keyFile, {});
check("lanAccessKey: a first run makes a URL-safe key of real length and saves it",
  /^[A-Za-z0-9_-]{24}$/.test(k1) && fs.readFileSync(keyFile, "utf8").trim() === k1, k1);
check("lanAccessKey: the next run reads the same key back (the phone's saved link survives a restart)",
  lan.lanAccessKey(keyFile, {}) === k1);
check("lanAccessKey: ZETHUS_LAN_KEY wins, and is not written over the saved one",
  lan.lanAccessKey(keyFile, { ZETHUS_LAN_KEY: "my-own-key-1" }) === "my-own-key-1" && fs.readFileSync(keyFile, "utf8").trim() === k1);
check("lanAccessKey: a key that would break a URL is refused loudly",
  (() => { try { lan.lanAccessKey(keyFile, { ZETHUS_LAN_KEY: "a b&c=d?e" }); return false; } catch (e) { return /ZETHUS_LAN_KEY/.test(String(e)); } })());
fs.writeFileSync(keyFile, "short\n");
const k2 = lan.lanAccessKey(keyFile, {});
check("lanAccessKey: a damaged saved key is replaced, not trusted", k2 !== "short" && /^[A-Za-z0-9_-]{24}$/.test(k2));
fs.rmSync(keyDir, { recursive: true, force: true });

// --- part 2: a real server behind the gate --------------------------------------------------------------
const KEY = "probe-key-0123456789";
const server = http.createServer((req, res) => {
  lan.gateMiddleware(KEY)(req, res, () => {
    res.statusCode = 200;
    res.setHeader("Content-Type", "text/plain");
    res.end(`studio ${req.method} ${req.url}`);
  });
});
lan.guardUpgrades(server, KEY);
server.on("upgrade", (req, socket) => {
  socket.write("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n");
  socket.end();
});
await new Promise((resolve) => server.listen(0, "0.0.0.0", resolve));
const port = server.address().port;

function request(host, { method = "GET", url = "/", headers = {}, onPort = port } = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request({ host, port: onPort, method, path: url, headers }, (res) => {
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (c) => (body += c));
      res.on("end", () => resolve({ status: res.statusCode, headers: res.headers, body }));
    });
    req.on("error", reject);
    req.end();
  });
}
function upgrade(host, headers = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request({ host, port, path: "/ws/live", headers: { Connection: "Upgrade", Upgrade: "websocket", ...headers } });
    req.on("upgrade", (res, socket) => { socket.destroy(); resolve(res.statusCode); });
    req.on("response", (res) => { res.resume(); resolve(res.statusCode); });
    req.on("error", (e) => (e.code === "ECONNRESET" ? resolve(0) : reject(e)));
    req.end();
  });
}

// this machine: no key, no cookie
const here = await request("127.0.0.1");
check("this machine: a page opens without any key", here.status === 200 && here.body === "studio GET /", `${here.status} ${here.body}`);
check("this machine: the live socket upgrades without any key", (await upgrade("127.0.0.1")) === 101);
const spoof = await request("127.0.0.1", { headers: { "X-Forwarded-For": "203.0.113.7" } });
check("this machine: a request that names a forwarded origin is treated as a stranger", spoof.status === 401, String(spoof.status));

// a phone: any non-loopback address of this machine looks like one to the server
const mine = Object.values(networkInterfaces()).flat().filter((e) => e && e.family === "IPv4" && !e.internal).map((e) => e.address);
const phone = (found[0]?.address) ?? mine[0];
if (!phone) {
  skip("phone checks", "this machine has no non-loopback IPv4 address to connect through");
} else {
  console.log(`      (phone checks run over ${phone}:${port}, seen by the server as a non-loopback peer)`);
  const bare = await request(phone);
  check("phone: a page without a key is refused with a plain explanation",
    bare.status === 401 && /private to the machine/.test(bare.body) && /no-store/.test(bare.headers["cache-control"] ?? ""), `${bare.status} ${bare.body}`);
  check("phone: the refusal sets no cookie", !bare.headers["set-cookie"]);
  const wrong = await request(phone, { url: "/?key=probe-key-0123456780" });
  check("phone: a wrong key is refused and sets no cookie", wrong.status === 401 && !wrong.headers["set-cookie"], String(wrong.status));
  const hello = await request(phone, { url: `/?a=1&key=${KEY}&b=2` });
  const cookieLine = [].concat(hello.headers["set-cookie"] ?? [])[0] ?? "";
  check("phone: the right key redirects to the same address without it", hello.status === 302 && hello.headers.location === "/?a=1&b=2", `${hello.status} ${hello.headers.location}`);
  check("phone: ... and sets the cookie (HttpOnly, SameSite=Lax, 30 days, whole site)",
    cookieLine.startsWith(`zethus_lan=${KEY};`) && /HttpOnly/.test(cookieLine) && /SameSite=Lax/.test(cookieLine)
      && /Max-Age=2592000/.test(cookieLine) && /Path=\//.test(cookieLine), cookieLine);
  const cookie = `zethus_lan=${KEY}`;
  const after = await request(phone, { url: "/", headers: { Cookie: cookie } });
  check("phone: with the cookie a page opens", after.status === 200 && after.body === "studio GET /", `${after.status} ${after.body}`);
  const api = await request(phone, { method: "POST", url: "/api/v1/generate", headers: { Cookie: cookie } });
  check("phone: with the cookie a POST reaches the app", api.status === 200 && api.body === "studio POST /api/v1/generate", `${api.status} ${api.body}`);
  const post = await request(phone, { method: "POST", url: `/api/v1/generate?key=${KEY}` });
  check("phone: only a page load can sign in; a POST carrying the key is refused", post.status === 401 && !post.headers["set-cookie"], String(post.status));
  const badCookie = await request(phone, { url: "/", headers: { Cookie: "zethus_lan=probe-key-0123456780" } });
  check("phone: a cookie holding the wrong key is refused", badCookie.status === 401, String(badCookie.status));
  check("phone: the live socket is refused without the cookie", (await upgrade(phone)) === 401);
  check("phone: ... and refused with a wrong one", (await upgrade(phone, { Cookie: "zethus_lan=nope-nope-nope-0" })) === 401);
  check("phone: ... and accepted with the right one", (await upgrade(phone, { Cookie: cookie })) === 101);
}
await new Promise((resolve) => server.close(resolve));

// --- part 2b: the phone-links endpoint behind the gate, over real sockets -----------------------------------
{
  const STUDIO_PORT = 31101;
  const adapters = () => [{ name: "Wi-Fi", address: "192.168.1.20" }, { name: "Tailscale", address: "100.64.0.2" }];
  const expected = [
    { name: "Wi-Fi", url: `http://192.168.1.20:${STUDIO_PORT}/?key=${KEY}` },
    { name: "Tailscale", url: `http://100.64.0.2:${STUDIO_PORT}/?key=${KEY}` },
  ];
  const linkServer = http.createServer((req, res) => {
    lan.gateMiddleware(KEY)(req, res, () => {
      lan.phoneLinksMiddleware(KEY, STUDIO_PORT, adapters)(req, res, () => {
        res.statusCode = 200;
        res.setHeader("Content-Type", "text/plain");
        res.end(`studio ${req.method} ${req.url}`);
      });
    });
  });
  await new Promise((resolve) => linkServer.listen(0, "0.0.0.0", resolve));
  const onPort = linkServer.address().port;
  const ask = (host, options = {}) => request(host, { ...options, onPort });
  const LINKS = "/__phone/links";
  const own = `127.0.0.1:${onPort}`;
  const noKey = (r) => !r.body.includes(KEY) && !JSON.stringify(r.headers).includes(KEY);

  const here2 = await ask("127.0.0.1", { url: LINKS });
  check("links: this machine's page gets the links, each ending in the key, as JSON that is never cached",
    here2.status === 200 && /^application\/json/.test(here2.headers["content-type"] ?? "") && /no-store/.test(here2.headers["cache-control"] ?? "")
      && JSON.stringify(JSON.parse(here2.body)) === JSON.stringify({ links: expected }), `${here2.status} ${here2.body}`);
  const sameOrigin = await ask("127.0.0.1", { url: `${LINKS}?again=1`, headers: { "Sec-Fetch-Site": "same-origin", Origin: `http://${own}` } });
  check("links: ... also with a query string, marked same-origin, naming its own origin", sameOrigin.status === 200 && JSON.parse(sameOrigin.body).links.length === 2, `${sameOrigin.status}`);
  const typed = await ask("127.0.0.1", { url: LINKS, headers: { "Sec-Fetch-Site": "none" } });
  check("links: ... and when typed into the address bar (Sec-Fetch-Site: none)", typed.status === 200, `${typed.status}`);

  for (const [label, headers] of [
    ["a page of another site", { "Sec-Fetch-Site": "cross-site", Origin: "http://evil.example" }],
    ["a page on another port of this machine", { "Sec-Fetch-Site": "same-site", Origin: "http://127.0.0.1:5173" }],
    ["a foreign Origin from a client that sends no fetch metadata", { Origin: "http://evil.example" }],
    ["a request that names a forwarded origin (a tunnel on this machine)", { "X-Forwarded-For": "203.0.113.7" }],
  ]) {
    const r = await ask("127.0.0.1", { url: LINKS, headers });
    check(`links: ${label} is refused and learns no key`, (r.status === 403 || r.status === 401) && noKey(r), `${r.status} ${r.body}`);
  }
  // a page of another site whose name was made to point at this machine (DNS rebinding) is "same origin" to the browser and
  // comes from a loopback address: only its Host gives it away
  for (const [label, host] of [
    ["a page that reached this machine under a name of its own (DNS rebinding)", `evil.example:${onPort}`],
    ["a look-alike of an IP address", `127.0.0.1.evil.example:${onPort}`],
    ["a look-alike of localhost", `localhost.evil.example:${onPort}`],
  ]) {
    const r = await ask("127.0.0.1", { url: LINKS, headers: { Host: host, "Sec-Fetch-Site": "same-origin" } });
    check(`links: ${label} is refused (403) and learns no key`, r.status === 403 && noKey(r), `${r.status} ${r.body}`);
  }
  for (const host of [`localhost:${onPort}`, `LOCALHOST:${onPort}`, `[::1]:${onPort}`, `127.0.0.1:${onPort}`, `${lan.ownHostNames()[0]}:${onPort}`, `${lan.ownHostNames()[1]}:${onPort}`]) {
    const r = await ask("127.0.0.1", { url: LINKS, headers: { Host: host, "Sec-Fetch-Site": "same-origin" } });
    check(`links: the page opened as ${host.replace(String(onPort), "<port>")} gets the links`, r.status === 200 && JSON.parse(r.body).links.length === 2, `${r.status} ${r.body}`);
  }
  const posted = await ask("127.0.0.1", { method: "POST", url: LINKS });
  check("links: only GET is answered (a POST gets 405 and Allow: GET)", posted.status === 405 && posted.headers.allow === "GET" && noKey(posted), `${posted.status}`);
  const other = await ask("127.0.0.1", { url: `${LINKS}x` });
  const deeper = await ask("127.0.0.1", { url: `${LINKS}/more` });
  check("links: only that exact path is answered; a longer one is the app's", other.body === `studio GET ${LINKS}x` && deeper.body === `studio GET ${LINKS}/more`, `${other.body} | ${deeper.body}`);
  const page2 = await ask("127.0.0.1", { url: "/" });
  check("links: every other request passes through to the app", page2.status === 200 && page2.body === "studio GET /", page2.body);

  if (!phone) {
    skip("links: the phone checks", "this machine has no non-loopback IPv4 address to connect through");
  } else {
    const cookie = `zethus_lan=${KEY}`;
    const stranger = await ask(phone, { url: LINKS });
    check("links: a stranger is stopped by the gate (401) and learns no key", stranger.status === 401 && noKey(stranger), `${stranger.status}`);
    const signedIn = await ask(phone, { url: LINKS, headers: { Cookie: cookie } });
    check("links: a phone that signed in with the key is refused too (403): the links are for this machine's screen", signedIn.status === 403 && noKey(signedIn), `${signedIn.status} ${signedIn.body}`);
    const signingIn = await ask(phone, { url: `${LINKS}?key=${KEY}` });
    check("links: a phone opening that path with the key is signed in and sent on, with no links in the answer", signingIn.status === 302 && signingIn.body === "", `${signingIn.status} ${signingIn.body}`);
  }
  await new Promise((resolve) => linkServer.close(resolve));
}

// --- part 3: the vite plugin's hooks, with a stand-in dev server ------------------------------------------
{
  const used = [];
  const infos = [];
  const printed = [];
  const httpServer = new EventEmitter();
  const fake = {
    middlewares: { use: (fn) => used.push(fn) },
    httpServer,
    printUrls: () => printed.push("vite's own urls"),
    config: { logger: { info: (line) => infos.push(line) } },
  };
  const plugin = lan.lanAccess({ key: "plugin-key-12345", port: 31101 });
  check("plugin: serves only (never part of a production build)", plugin.apply === "serve" && plugin.name === "zethus-lan-access");
  plugin.configureServer(fake);
  check("plugin: registers two middlewares, the gate and the phone links", used.length === 2 && used.every((fn) => typeof fn === "function"));
  const asked = (middleware, req) => {
    const res = { statusCode: 200, headers: {}, body: "", setHeader(k, v) { this.headers[k.toLowerCase()] = v; }, end(b = "") { this.body += b; } };
    let passed = false;
    middleware(req, res, () => { passed = true; });
    return { res, passed };
  };
  const linksReq = (remoteAddress, host = "127.0.0.1:31101") => ({ method: "GET", url: "/__phone/links", headers: { host }, socket: { remoteAddress } });
  const gated = asked(used[0], linksReq("10.0.0.99"));
  check("plugin: the first one is the gate: a stranger asking for the links gets the 401 and goes no further", gated.res.statusCode === 401 && !gated.passed, `${gated.res.statusCode}`);
  const answered = asked(used[1], linksReq("127.0.0.1"));
  check("plugin: the second answers this machine with the plugin's own key and port",
    answered.res.statusCode === 200 && !answered.passed
      && JSON.stringify(JSON.parse(answered.res.body).links) === JSON.stringify(lan.phoneLinks("plugin-key-12345", 31101, found)), answered.res.body);
  const rebinding = asked(used[1], linksReq("127.0.0.1", "evil.example:31101"));
  check("plugin: ... and refuses a page that reached this machine under another name (DNS rebinding), with no key in the answer",
    rebinding.res.statusCode === 403 && !rebinding.passed && !rebinding.res.body.includes("plugin-key-12345"), `${rebinding.res.statusCode} ${rebinding.res.body}`);
  let reached = false;
  httpServer.on("upgrade", () => { reached = true; });
  let written = "";
  let destroyed = false;
  const stranger = { socket: { remoteAddress: "10.0.0.99" }, headers: {} };
  httpServer.emit("upgrade", stranger, { write: (s) => { written += s; }, destroy: () => { destroyed = true; } }, Buffer.alloc(0));
  check("plugin: an upgrade from a stranger never reaches the dev server's own listeners",
    !reached && destroyed && written.startsWith("HTTP/1.1 401"), `${reached} ${destroyed} ${written}`);
  httpServer.emit("upgrade", { socket: { remoteAddress: "127.0.0.1" }, headers: {} }, { write() {}, destroy() {} }, Buffer.alloc(0));
  check("plugin: an upgrade from this machine does", reached);
  httpServer.emit("other-event", 1);
  fake.printUrls();
  const text = infos.join("\n");
  check("plugin: the server's own URLs print first, then the phone links with the key",
    printed.length === 1 && /Phone companion/.test(text)
      && (found.length === 0 ? /No private network address/.test(text) : found.every((a) => text.includes(`http://${a.address}:31101/?key=plugin-key-12345`))),
    text);

  // what the terminal shows, with the code forced on, forced off, and left to the terminal
  const printWith = (options) => {
    const lines = [];
    const dev = { middlewares: { use() {} }, httpServer: null, printUrls: () => {}, config: { logger: { info: (line) => lines.push(line) } } };
    lan.lanAccess({ key: "plugin-key-12345", port: 31101, ...options }).configureServer(dev);
    dev.printUrls();
    return lines.join("\n");
  };
  const withQr = printWith({ qr: true });
  const withoutQr = printWith({ qr: false });
  const byTerminal = printWith({});
  if (found.length === 0) {
    skip("plugin: the QR block", "this machine has no private network address, so there is no link to encode");
    check("plugin: with no address there is no code either way", !/Scan this/.test(withQr) && /No private network address/.test(withQr));
  } else {
    const first = `http://${found[0].address}:31101/?key=plugin-key-12345`;
    const code = lan.terminalQr(first);
    const at = (needle, from = 0) => withQr.indexOf(needle, from);
    check("plugin: code on: the links, then 'Scan this', then the FIRST link's code (indented), then the notes",
      code.length > 0 && at("Scan this with the phone's camera") > at(first) && code.every((l) => withQr.includes(`\n  ${l}\n`))
        && at(code[0]) > at("Scan this with the phone's camera") && at("top bar has the same code") > at(code[code.length - 1])
        && at("This PC needs no key") > at("top bar has the same code") && at("Windows Firewall") > at("This PC needs no key"), withQr);
    check("plugin: the code line names the adapter when there are several, not when there is one",
      found.length > 1 ? withQr.includes(`camera (${found[0].name}):`) : withQr.includes("camera:"), withQr);
    check("plugin: code off: no code, no colour codes, no mention of it; the links and the notes still print",
      !/Scan this/.test(withoutQr) && !/top bar has the same code/.test(withoutQr) && !withoutQr.includes("\u001b[")
        && found.every((a) => withoutQr.includes(`http://${a.address}:31101/?key=plugin-key-12345`))
        && /This PC needs no key/.test(withoutQr) && /Windows Firewall/.test(withoutQr), withoutQr);
    check("plugin: left to itself it asks the terminal (canDrawQr) whether to draw it", /Scan this/.test(byTerminal) === lan.canDrawQr(), `${lan.canDrawQr()}`);
  }
}

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
