// CPU-only probe for the phone companion's LAN access gate (frontend/lan.ts, `npm run dev:lan`).
//
//   node tools/ops/probe_lan_gate.mjs
//
// Part 1 checks the pure helpers (loopback test, cookie parsing, key handling, address filtering).
// Part 2 starts a real HTTP server behind the gate on 0.0.0.0 and talks to it twice: over 127.0.0.1 (this
// machine: no key needed) and over one of this machine's own LAN addresses, which the server sees as a
// non-loopback peer, exactly as it would see a phone. It checks the 401, the ?key= redirect and cookie, the
// cookie-carrying request, and that a socket upgrade (the live socket) is refused without the key and
// accepted with it. Part 3 drives the vite plugin's hooks with a stand-in server.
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
const out = path.join(tempDir, "lan.bundle.mjs");
await esbuild.build({
  entryPoints: [path.join(root, "frontend", "lan.ts")],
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

function request(host, { method = "GET", url = "/", headers = {} } = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request({ host, port, method, path: url, headers }, (res) => {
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
  check("plugin: registers the gate as a middleware", used.length === 1 && typeof used[0] === "function");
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
}

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
