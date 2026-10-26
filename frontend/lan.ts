// Phone companion access: the opt-in LAN mode of the dev server (`npm run dev:lan`).
//
// `npm run dev` listens on this machine only and is untouched by this file. LAN mode listens on every
// network interface so a phone on the same Wi-Fi can open the studio. Because the studio can start GPU
// work, anything that is not this machine has to present an access key first:
//
//   - a link that ends in `?key=<key>` sets a cookie once and redirects to the clean address;
//   - every later request (the page, the REST calls, the live socket) carries the cookie;
//   - requests from this machine pass without a key, so the desktop browser behaves exactly as before.
//
// The key is read from ZETHUS_LAN_KEY, else from a small file under Temp/ (created on the first run, so the
// phone's saved link survives a restart of the dev server). Nothing here runs outside LAN mode.
//
// Getting the link onto the phone: the terminal prints the links with a QR code of the first one, and the
// studio's top bar (on this machine only) reads the same links from /__phone/links to show the code too.
import { randomBytes, timingSafeEqual } from "node:crypto";
import type { EventEmitter } from "node:events";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { hostname, networkInterfaces } from "node:os";
import path from "node:path";
import type { Duplex } from "node:stream";
import type { Plugin } from "vite";
import { PHONE_LINKS_PATH, type PhoneLink } from "./src/lib/phoneLinks";
import { encodeQr, qrTerminalLines } from "./src/lib/qr";

/** The cookie that carries the access key after a phone has opened the link once. */
export const LAN_COOKIE = "zethus_lan";

/** How long a phone stays signed in after it opened the link: 30 days. */
const COOKIE_MAX_AGE_S = 60 * 60 * 24 * 30;

/** A key that survives a URL and a cookie untouched. */
const KEY_SHAPE = /^[A-Za-z0-9_.~-]{8,}$/;

type Requestish = Pick<IncomingMessage, "headers" | "socket">;

/** 127.0.0.0/8 and ::1, with or without the IPv4-mapped prefix a dual-stack socket reports. */
export function isLoopback(address: string | undefined): boolean {
  if (!address) return false;
  const plain = address.startsWith("::ffff:") ? address.slice(7) : address;
  return plain === "::1" || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(plain);
}

/**
 * A request that comes from this very machine. One that something else forwarded (a tunnel or a reverse
 * proxy on this machine reports a loopback peer) names its origin in a forwarding header and is not local.
 */
export function isLocalRequest(req: Requestish): boolean {
  if (req.headers["x-forwarded-for"] || req.headers["forwarded"]) return false;
  return isLoopback(req.socket.remoteAddress);
}

/** One cookie of a Cookie header, or null. */
export function readCookie(header: string | undefined, name: string): string | null {
  if (!header) return null;
  for (const part of header.split(";")) {
    const eq = part.indexOf("=");
    if (eq < 0 || part.slice(0, eq).trim() !== name) continue;
    try {
      return decodeURIComponent(part.slice(eq + 1).trim());
    } catch {
      return null;
    }
  }
  return null;
}

/** Constant-time comparison of a presented key with the real one. */
export function sameSecret(given: string | null | undefined, secret: string): boolean {
  if (!given) return false;
  const a = Buffer.from(given);
  const b = Buffer.from(secret);
  return a.length === b.length && timingSafeEqual(a, b);
}

/** This machine, or a device that presented the key. */
export function isAuthorized(req: Requestish, key: string): boolean {
  return isLocalRequest(req) || sameSecret(readCookie(req.headers.cookie, LAN_COOKIE), key);
}

/**
 * HTTP gate: authorised requests pass; a GET carrying `?key=` sets the cookie and redirects to the same
 * address without it; anything else gets a plain 401.
 */
export function gateMiddleware(key: string) {
  return (req: IncomingMessage, res: ServerResponse, next: () => void): void => {
    if (isAuthorized(req, key)) {
      next();
      return;
    }
    const url = new URL(req.url ?? "/", "http://studio.invalid");
    if (req.method === "GET" && sameSecret(url.searchParams.get("key"), key)) {
      url.searchParams.delete("key");
      res.statusCode = 302;
      res.setHeader(
        "Set-Cookie",
        `${LAN_COOKIE}=${encodeURIComponent(key)}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${COOKIE_MAX_AGE_S}`
      );
      res.setHeader("Location", url.pathname + url.search);
      res.setHeader("Cache-Control", "no-store");
      res.end();
      return;
    }
    res.statusCode = 401;
    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");
    res.end(
      "This studio is private to the machine it runs on and the phones it was shared with.\n" +
        "Open the full link printed in the dev server's terminal (it ends in ?key=...)."
    );
  };
}

/**
 * Socket gate: an upgrade (the live socket, hot reload) without the key is refused before any listener,
 * the dev server's own and the gateway proxy's, sees it.
 */
export function guardUpgrades(server: EventEmitter, key: string): void {
  const emit = server.emit.bind(server);
  server.emit = function (event: string | symbol, ...args: unknown[]): boolean {
    if (event === "upgrade") {
      const [req, socket] = args as [IncomingMessage, Duplex];
      if (!isAuthorized(req, key)) {
        socket.write("HTTP/1.1 401 Unauthorized\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        socket.destroy();
        return false;
      }
    }
    return emit(event, ...args);
  } as EventEmitter["emit"];
}

/** The key from ZETHUS_LAN_KEY, else the one saved in `file`, else a fresh one that is saved there. */
export function lanAccessKey(file: string, env: NodeJS.ProcessEnv = process.env): string {
  const fromEnv = env.ZETHUS_LAN_KEY?.trim();
  if (fromEnv) {
    if (!KEY_SHAPE.test(fromEnv)) {
      throw new Error("ZETHUS_LAN_KEY must be at least 8 characters of A-Z a-z 0-9 - _ . ~");
    }
    return fromEnv;
  }
  try {
    const saved = readFileSync(file, "utf8").trim();
    if (KEY_SHAPE.test(saved)) return saved;
  } catch {
    /* first run */
  }
  const fresh = randomBytes(18).toString("base64url");
  try {
    mkdirSync(path.dirname(file), { recursive: true });
    writeFileSync(file, `${fresh}\n`);
  } catch {
    /* unwritable: the key lasts for this run */
  }
  return fresh;
}

export interface LanAddress {
  /** The adapter the address belongs to. */
  name: string;
  address: string;
}

/** Adapters that only exist inside this machine (virtual switches, containers); a phone cannot reach them. */
const VIRTUAL_ADAPTER = /vethernet|vmware|virtualbox|vbox|hyper-v|wsl|docker|loopback|bluetooth|veth|virbr|utun/i;

export function isVirtualAdapter(name: string): boolean {
  return VIRTUAL_ADAPTER.test(name);
}

/** 10/8, 172.16/12, 192.168/16, and 100.64/10 (the range a tailnet uses). */
export function isPrivateIPv4(address: string): boolean {
  const [a, b] = address.split(".").map(Number);
  return a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127);
}

/** The addresses a phone can plausibly reach this machine on: the local network first, a tailnet after it. */
export function lanAddresses(): LanAddress[] {
  const found: LanAddress[] = [];
  for (const [name, entries] of Object.entries(networkInterfaces())) {
    if (isVirtualAdapter(name)) continue;
    for (const entry of entries ?? []) {
      if (entry.family === "IPv4" && !entry.internal && isPrivateIPv4(entry.address)) {
        found.push({ name, address: entry.address });
      }
    }
  }
  const tailnet = (a: LanAddress) => (a.address.startsWith("100.") ? 1 : 0);
  return found.sort((a, b) => tailnet(a) - tailnet(b));
}

/** The Host values the dev server accepts besides IP addresses: this machine's own name. */
export function ownHostNames(): string[] {
  const name = hostname();
  return name ? [name, `${name}.local`] : [];
}

/** The links a phone opens: one per reachable adapter, each ending in the access key. */
export function phoneLinks(key: string, port: number, addresses: LanAddress[] = lanAddresses()): PhoneLink[] {
  return addresses.map(({ name, address }) => ({ name, url: `http://${address}:${port}/?key=${key}` }));
}

/**
 * A request the studio's own page made. A browser marks a fetch that comes from another site (`Sec-Fetch-Site`)
 * and names the origin of a cross-origin one, so a page on another local port cannot read what is answered here.
 */
export function isSameOriginRequest(req: Requestish): boolean {
  const site = req.headers["sec-fetch-site"];
  if (site !== undefined && site !== "same-origin" && site !== "none") return false;
  const origin = req.headers.origin;
  if (origin !== undefined) {
    try {
      return new URL(origin).host === req.headers.host;
    } catch {
      return false;
    }
  }
  return true;
}

/**
 * Whether a Host header names this machine the way the dev server itself accepts it: an IP address (with or
 * without a port, IPv6 in brackets), `localhost` and its subdomains, or one of `names`. The dev server's own
 * check runs after this plugin's middlewares, so the phone links ask for it themselves. A page of another site
 * that was made to resolve to this machine (DNS rebinding) carries its own name in Host and is refused.
 */
export function isAllowedHost(host: string | undefined, names: string[] = ownHostNames()): boolean {
  const match = /^(\[[0-9A-Fa-f:.]+\]|[^\s:[\]\/@?#]+)(?::\d{1,5})?$/.exec(host ?? "");
  if (!match) return false;
  const name = match[1].toLowerCase();
  if (name.startsWith("[") || /^\d{1,3}(?:\.\d{1,3}){3}$/.test(name)) return true;
  if (name === "localhost" || name.endsWith(".localhost")) return true;
  return names.some((own) => own.toLowerCase() === name);
}

/**
 * Answers the phone links (with the key in them) as JSON on `PHONE_LINKS_PATH`, to the page this machine's
 * own browser opened and to nobody else: a phone that signed in with the key is refused too, and so is a page
 * of another site that reached this machine under a name of its own (`names` are this machine's own names).
 */
export function phoneLinksMiddleware(
  key: string,
  port: number,
  addresses: () => LanAddress[] = lanAddresses,
  names: () => string[] = ownHostNames
) {
  return (req: IncomingMessage, res: ServerResponse, next: () => void): void => {
    let pathname: string;
    try {
      pathname = new URL(req.url ?? "/", "http://studio.invalid").pathname;
    } catch {
      next();
      return;
    }
    if (pathname !== PHONE_LINKS_PATH) {
      next();
      return;
    }
    res.setHeader("Cache-Control", "no-store");
    if (req.method !== "GET") {
      res.statusCode = 405;
      res.setHeader("Allow", "GET");
      res.end();
      return;
    }
    if (!isLocalRequest(req) || !isSameOriginRequest(req) || !isAllowedHost(req.headers.host, names())) {
      res.statusCode = 403;
      res.setHeader("Content-Type", "text/plain; charset=utf-8");
      res.end("The phone links are shown on the machine the studio runs on.\n");
      return;
    }
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.end(JSON.stringify({ links: phoneLinks(key, port, addresses()) }));
  };
}

/**
 * Whether the terminal can show a QR code as black and white blocks. That needs colour: the dark modules are
 * black on a bright white ground, so the code reads the same in every theme (without colour its polarity would
 * follow the terminal's theme). Same order as Node's own colour detection: FORCE_COLOR decides when it is set
 * ("", 1, true, 2 and 3 force colour on; anything else, 0 and false included, forces it off); otherwise
 * NO_COLOR, NODE_DISABLE_COLORS (when not empty) or TERM=dumb switch it off, and a terminal switches it on.
 * Without colour only the links are printed.
 */
export function canDrawQr(env: NodeJS.ProcessEnv = process.env, isTTY: boolean = process.stdout.isTTY === true): boolean {
  if (env.FORCE_COLOR !== undefined) return ["", "1", "true", "2", "3"].includes(env.FORCE_COLOR);
  if (env.NO_COLOR || env.NODE_DISABLE_COLORS) return false;
  if (env.TERM === "dumb") return false;
  return isTTY;
}

/** The QR code of `url` as lines for a terminal; none when the link is too long for one. */
export function terminalQr(url: string): string[] {
  try {
    return qrTerminalLines(encodeQr(url));
  } catch {
    return [];
  }
}

/**
 * The vite plugin: gate every request and socket, answer the phone links to this machine, and print the phone
 * links (and a QR code of the first) under the server's own URLs. `qr` overrides whether the code is printed.
 */
export function lanAccess(options: { key: string; port: number; qr?: boolean }): Plugin {
  return {
    name: "zethus-lan-access",
    apply: "serve",
    configureServer(server) {
      // registered directly (not returned), so they run before vite's own middlewares and the proxy
      server.middlewares.use(gateMiddleware(options.key));
      server.middlewares.use(phoneLinksMiddleware(options.key, options.port));
      if (server.httpServer) guardUpgrades(server.httpServer, options.key);

      const printUrls = server.printUrls.bind(server);
      server.printUrls = () => {
        printUrls();
        const log = (line: string) => server.config.logger.info(line);
        const links = phoneLinks(options.key, options.port);
        log("");
        log("  Phone companion (LAN mode)");
        if (links.length === 0) {
          log("  No private network address found. Connect this PC to the phone's Wi-Fi or LAN.");
        }
        for (const { name, url } of links) {
          log(`  ->  ${url}   (${name})`);
        }
        const code = links.length > 0 && (options.qr ?? canDrawQr()) ? terminalQr(links[0].url) : [];
        if (code.length > 0) {
          log("");
          log(`  Scan this with the phone's camera${links.length > 1 ? ` (${links[0].name})` : ""}:`);
          log("");
          for (const line of code) log(`  ${line}`);
          log("");
          log("  The studio's top bar has the same code behind its phone button.");
        }
        log("  This PC needs no key. A phone opens its link once and the browser remembers it.");
        log("  If the phone cannot connect, allow Node.js on private networks in Windows Firewall.");
        log("");
      };
    },
  };
}
