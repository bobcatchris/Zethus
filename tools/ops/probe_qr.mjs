// CPU-only probe for the phone link's QR code (BOARD Z-024):
//   frontend/src/lib/qr.ts          the encoder, and its two renderers (terminal blocks, SVG path)
//   frontend/src/lib/phoneLinks.ts  the links the dev server answers to the page, and how the page reads them
// The structure checks run here; whether a real decoder reads the codes is tools/ops/probe_qr_decode.py
// (it calls `--emit` below). The dev server's endpoint and its terminal output are in probe_lan_gate.mjs, the
// top-bar button in the real UI (screenshots under outputs/receipts/ui/z024_*.png).
//
//   node tools/ops/probe_qr.mjs           the checks
//   node tools/ops/probe_qr.mjs --emit    a corpus of codes as JSON for probe_qr_decode.py

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });

// ZETHUS_PROBE_FRONTEND=<dir> reads src/lib/qr.ts and phoneLinks.ts from a copy of the frontend instead (a mutation
// test edits the copy, so the dev server that watches the real files never sees a half-broken one).
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
const bundleTag = process.env.ZETHUS_PROBE_FRONTEND ? ".copy" : "";

async function load(entry, name) {
  const out = path.join(tempDir, `${name}${bundleTag}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [path.join(frontend, "src", ...entry)],
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": path.join(frontend, "src") },
    outfile: out,
    logLevel: "silent",
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}${Math.random()}`);
}

const qr = await load(["lib", "qr.ts"], "qrLib");
const links = await load(["lib", "phoneLinks.ts"], "phoneLinksLib");
const { encodeQr, qrCapacity, qrCodewords, qrDataCodewords, qrVersionFor, qrPenalty, qrFinderLookalikes, qrTerminalLines, qrSvgPath, formatBits, versionBits, QR_MAX_BYTES } = qr;

// a fixed pseudo-random source: the corpus is the same on every run
let seed = 20261026;
const next = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff);
const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.~:/?=&";
function text(length) {
  let s = "";
  for (let i = 0; i < length; i++) s += ALPHABET[next() % ALPHABET.length];
  return s;
}
const rows = (code) => code.modules.map((row) => row.map((m) => (m ? "1" : "0")).join(""));

if (process.argv.includes("--emit")) {
  const cases = [];
  const add = (label, value, options = {}, shown = false) => {
    const code = encodeQr(value, options);
    const entry = { label, text: value, version: code.version, mask: code.mask, forced: Object.keys(options).length > 0, options, rows: rows(code) };
    // probe_qr_decode.py holds the codes and these scores (this text under each of the eight masks) against a reference encoder's
    entry.penalties = Array.from({ length: 8 }, (_, m) => qrPenalty(encodeQr(value, { ...options, mask: m }).modules));
    // what the terminal and the page would actually draw, for the decoder to read as a phone would see it
    if (shown) Object.assign(entry, { terminal: qrTerminalLines(code), svg: qrSvgPath(code) });
    cases.push(entry);
  };
  // the real thing: a phone link, the shape the dev server prints
  add("phone link", `http://192.168.178.23:31101/?key=${text(24)}`, {}, true);
  add("phone link, tailnet", `http://100.106.38.75:31101/?key=${text(24)}`, {}, true);
  add("phone link, own long key", `http://10.0.0.15:31101/?key=${text(64)}`, {}, true);
  add("phone link, shortest", "http://10.0.0.1:1/?key=abcdefgh", {}, true);
  // every version, from a text that just fits it, and one that just misses the version below
  for (let v = 1; v <= 10; v++) {
    add(`v${v} full`, text(qrCapacity(v)));
    if (v > 1) add(`v${v} first byte`, text(qrCapacity(v - 1) + 1));
  }
  // every version drawn for a short text (alignment patterns, version information, block structure)
  for (let v = 1; v <= 10; v++) add(`v${v} forced`, `Zethus v${v}`, { minVersion: v });
  // every mask on a few shapes
  for (const [v, length] of [[1, 10], [4, 50], [7, 110], [10, 200]]) {
    for (let mask = 0; mask < 8; mask++) add(`v${v} mask ${mask}`, text(length), { mask });
  }
  // text that is not ASCII travels as UTF-8
  add("utf-8", "Zethus \u00c4\u00d6\u00dc \u00e9 \u2713 \u20ac \ud83d\ude00");
  add("one character", "x");
  add("digits only", "1234567890123456789012345678901234567890");
  console.log(JSON.stringify(cases));
  process.exit(0);
}

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// -- the tables ---------------------------------------------------------------------------------------------
// raw data modules of a version, from the spec's own formula, which is independent of the block table
function rawModules(v) {
  let result = (16 * v + 128) * v + 64;
  if (v >= 2) {
    const align = Math.floor(v / 7) + 2;
    result -= (25 * align - 10) * align - 55;
    if (v >= 7) result -= 36;
  }
  return result;
}
check("every version's codewords (data + error correction blocks) are what its modules hold",
  Array.from({ length: 10 }, (_, i) => i + 1).every((v) => qrCodewords(v) === Math.floor(rawModules(v) / 8)),
  Array.from({ length: 10 }, (_, i) => `${i + 1}:${qrCodewords(i + 1)}/${Math.floor(rawModules(i + 1) / 8)}`).join(" "));
check("capacities of level M in byte mode, versions 1 to 10: 14 26 42 62 84 106 122 152 180 213",
  same(Array.from({ length: 10 }, (_, i) => qrCapacity(i + 1)), [14, 26, 42, 62, 84, 106, 122, 152, 180, 213]),
  Array.from({ length: 10 }, (_, i) => qrCapacity(i + 1)).join(" "));
check("QR_MAX_BYTES is the capacity of version 10", QR_MAX_BYTES === 213);
check("qrVersionFor: the smallest version that holds the bytes, and null beyond version 10",
  qrVersionFor(0) === 1 && qrVersionFor(14) === 1 && qrVersionFor(15) === 2 && qrVersionFor(26) === 2 && qrVersionFor(27) === 3
    && qrVersionFor(213) === 10 && qrVersionFor(214) === null && qrVersionFor(14, 3) === 3);
// the standard's format information table for level M, masks 0 to 7
const FORMAT_M = ["101010000010010", "101000100100101", "101111001111100", "101101101001011", "100010111111001", "100000011001110", "100111110010111", "100101010100000"];
check("formatBits (level M): the 8 values of the standard's table",
  FORMAT_M.every((bits, mask) => formatBits(mask).toString(2).padStart(15, "0") === bits), FORMAT_M.map((_, m) => formatBits(m).toString(2).padStart(15, "0")).join(" "));
// the standard's version information table
check("versionBits: the values of the standard's table for versions 7 to 10",
  [[7, "000111110010010100"], [8, "001000010110111100"], [9, "001001101010011001"], [10, "001010010011010011"]]
    .every(([v, bits]) => versionBits(v).toString(2).padStart(18, "0") === bits));

// -- the data codewords, the standard's rules worked out by hand ---------------------------------------------
// mode 0100, the count (8 bits; 16 from version 10), the bytes, a 4-bit terminator, zeros to a whole byte, then EC 11 EC 11 ...
check("data codewords of one byte in version 1: 0100 00000001 01000001 0000 = 40 14 10, then pad bytes EC 11 alternating up to 16 codewords",
  same(qrDataCodewords("A", 1), [0x40, 0x14, 0x10, 0xec, 0x11, 0xec, 0x11, 0xec, 0x11, 0xec, 0x11, 0xec, 0x11, 0xec, 0x11, 0xec]),
  qrDataCodewords("A", 1).map((w) => w.toString(16)).join(" "));
check("14 bytes fill version 1 to the last bit: the terminator is the last nibble and no pad byte follows",
  same(qrDataCodewords("a".repeat(14), 1), [0x40, 0xe6, ...Array(13).fill(0x16), 0x10]));
check("13 bytes leave one codeword, and it is the first pad byte (EC)",
  same(qrDataCodewords("a".repeat(13), 1), [0x40, 0xd6, ...Array(12).fill(0x16), 0x10, 0xec]));
check("version 10 counts in 16 bits: one byte is 40 00 14 10, then 212 pad bytes alternating EC 11 (216 codewords)",
  (() => {
    const words = qrDataCodewords("A", 10);
    return words.length === 216 && same(words.slice(0, 4), [0x40, 0x00, 0x14, 0x10]) && words.slice(4).every((w, i) => w === (i % 2 === 0 ? 0xec : 0x11));
  })());
check("version 10 with 213 bytes is full to the last bit: 40 0D 56, then 212 of 16, and the terminator in the last nibble",
  same(qrDataCodewords("a".repeat(213), 10), [0x40, 0x0d, 0x56, ...Array(212).fill(0x16), 0x10]));
check("a character of two UTF-8 bytes (\u00e9 = C3 A9) is counted as two: 0100 00000010 C3 A9 0000 = 40 2C 3A 90",
  same(qrDataCodewords("\u00e9", 1).slice(0, 4), [0x40, 0x2c, 0x3a, 0x90]));
check("qrDataCodewords refuses a version that is not 1 to 10 and a text that does not fit it",
  [[ "a", 0 ], [ "a", 11 ], [ "a", 1.5 ], [ "a".repeat(15), 1 ], [ "a".repeat(214), 10 ]].every(([t, v]) => { try { qrDataCodewords(t, v); return false; } catch (e) { return e instanceof RangeError; } }));

// -- encodeQr -----------------------------------------------------------------------------------------------
const link = "http://192.168.178.23:31101/?key=abcdefghijklmnopqrstuvwx";
const code = encodeQr(link);
check("a phone link (58 bytes) is a version 4 code, 33 modules a side, with a square matrix of booleans",
  code.version === 4 && code.size === 33 && code.modules.length === 33 && code.modules.every((r) => r.length === 33 && r.every((m) => typeof m === "boolean")), `${code.version} ${code.size}`);
check("the same text gives the same code", same(rows(encodeQr(link)), rows(code)) && encodeQr(link).mask === code.mask);
check("another text gives another code", !same(rows(encodeQr(link + "x")), rows(code)));
const finderAt = (c, x, y) => { // 7x7: dark ring, light ring, dark 3x3
  for (let dy = 0; dy < 7; dy++) for (let dx = 0; dx < 7; dx++) {
    const ring = Math.max(Math.abs(dx - 3), Math.abs(dy - 3));
    if (c.modules[y + dy][x + dx] !== (ring !== 2)) return false;
  }
  return true;
};
check("the three finder patterns sit in three corners and not the fourth", finderAt(code, 0, 0) && finderAt(code, code.size - 7, 0) && finderAt(code, 0, code.size - 7)
  && !finderAt(code, code.size - 7, code.size - 7));
check("a light separator runs round each finder pattern (8th row and column)",
  Array.from({ length: 8 }, (_, i) => !code.modules[7][i] && !code.modules[i][7] && !code.modules[7][code.size - 1 - i] && !code.modules[i][code.size - 8] && !code.modules[code.size - 8][i] && !code.modules[code.size - 1 - i][7]).every(Boolean));
check("the timing patterns alternate between the finders (row 6 and column 6, dark on even)",
  Array.from({ length: code.size - 16 }, (_, i) => i + 8).every((i) => code.modules[6][i] === (i % 2 === 0) && code.modules[i][6] === (i % 2 === 0)));
check("the module beside the bottom-left finder is always dark", code.modules[code.size - 8][8] === true);
check("a version 4 code has its alignment pattern at (26,26) and none under the finders",
  (() => { for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) if (code.modules[26 + dy][26 + dx] !== (Math.max(Math.abs(dx), Math.abs(dy)) !== 1)) return false; return true; })());
const format = (c) => { // the 15 format bits as the first copy holds them (bit 14 first, as the spec's table reads)
  const read = [[8, 0], [8, 1], [8, 2], [8, 3], [8, 4], [8, 5], [8, 7], [8, 8], [7, 8], [5, 8], [4, 8], [3, 8], [2, 8], [1, 8], [0, 8]]; // [x, y] for bits 0..14
  return read.reduce((acc, [x, y], i) => acc | ((c.modules[y][x] ? 1 : 0) << i), 0);
};
check("the format information in the symbol is the table's value for the mask used, and the second copy agrees",
  format(code) === formatBits(code.mask)
    && (() => { let second = 0; for (let i = 0; i < 8; i++) second |= (code.modules[8][code.size - 1 - i] ? 1 : 0) << i; for (let i = 8; i < 15; i++) second |= (code.modules[code.size - 15 + i][8] ? 1 : 0) << i; return second === formatBits(code.mask); })(),
  `${format(code).toString(2)} vs ${formatBits(code.mask).toString(2)}`);
const v7 = encodeQr("x", { minVersion: 7 });
check("version 7 and up carry the version information in both corners",
  v7.version === 7 && (() => { let a = 0, b = 0; for (let i = 0; i < 18; i++) { const p = v7.size - 11 + (i % 3), q = Math.floor(i / 3); a |= (v7.modules[q][p] ? 1 : 0) << i; b |= (v7.modules[p][q] ? 1 : 0) << i; } return a === versionBits(7) && b === versionBits(7); })());
check("the chosen mask is the one with the lowest penalty among the eight",
  (() => {
    const penalties = Array.from({ length: 8 }, (_, mask) => qrPenalty(encodeQr(link, { mask }).modules));
    return penalties[code.mask] === Math.min(...penalties) && penalties.indexOf(Math.min(...penalties)) === code.mask;
  })());
check("a forced mask is used, and an invalid one is refused",
  encodeQr(link, { mask: 5 }).mask === 5 && [8, -1, 2.5].every((mask) => { try { encodeQr(link, { mask }); return false; } catch (e) { return e instanceof RangeError; } }));
check("a forced version is used when it holds the text, and 11 is refused", encodeQr("x", { minVersion: 9 }).version === 9 && (() => { try { encodeQr("x", { minVersion: 11 }); return false; } catch (e) { return e instanceof RangeError; } })());
check("213 bytes fit (version 10) and 214 are refused with the limit in the message",
  encodeQr("a".repeat(213)).version === 10 && (() => { try { encodeQr("a".repeat(214)); return false; } catch (e) { return e instanceof RangeError && /213/.test(e.message); } })());
check("bytes, not characters, are counted: 71 three-byte characters (213 bytes) fit, 72 do not",
  encodeQr("\u20ac".repeat(71)).version === 10 && (() => { try { encodeQr("\u20ac".repeat(72)); return false; } catch (e) { return e instanceof RangeError; } })());
check("an emoji is four bytes: 53 of them (212) fit", encodeQr("\ud83d\ude00".repeat(53)).version === 10);
check("the empty text is a valid version 1 code", encodeQr("").version === 1);
// the four penalty rules again, written the other way round (text and regular expressions instead of loops over modules)
function refPenalty(grid) {
  const n = grid.length;
  const lines = grid.map((row) => row.map((m) => (m ? "1" : "0")).join(""));
  for (let x = 0; x < n; x++) lines.push(grid.map((row) => (row[x] ? "1" : "0")).join(""));
  let score = 0;
  for (const line of lines) {
    for (const m of line.matchAll(/0{5,}|1{5,}/g)) score += 3 + (m[0].length - 5);                // rule 1: runs of five or more
    // rule 3: the light outside is as long as the side; each size of the look-alike (parts of k modules) with 4k light on
    // one side and k on the other, a pattern counted once for each side that has the 4k; zero-width matches, so they may overlap
    const padded = "0".repeat(n) + line + "0".repeat(n);
    for (let k = 1; 7 * k <= n; k++) {
      const core = `1{${k}}0{${k}}1{${3 * k}}0{${k}}1{${k}}`;
      const before = new RegExp(`(?<=0{${4 * k}})(?<!1)(?=${core}(?!1)0{${k}})`, "g");              // 4k light before it, k after
      const after = new RegExp(`(?<=0{${k}})(?<!1)(?=${core}(?!1)0{${4 * k}})`, "g");               // k light before it, 4k after
      score += 40 * ([...padded.matchAll(before)].length + [...padded.matchAll(after)].length);
    }
  }
  for (let y = 0; y + 1 < n; y++) for (let x = 0; x + 1 < n; x++) {                                // rule 2: 2x2 blocks of one colour
    const block = `${+grid[y][x]}${+grid[y][x + 1]}${+grid[y + 1][x]}${+grid[y + 1][x + 1]}`;
    if (block === "0000" || block === "1111") score += 3;
  }
  const dark = grid.flat().filter(Boolean).length;                                                 // rule 4: the smallest k with (45-5k)% <= dark <= (55+5k)%
  let k = 0;
  while (!(100 * dark >= (45 - 5 * k) * n * n && 100 * dark <= (55 + 5 * k) * n * n)) k++;
  score += 10 * k;
  return score;
}
const allLight = () => Array.from({ length: 21 }, () => new Array(21).fill(false));
check("qrPenalty: an all-light grid is punished for runs (798), blocks (1200) and balance (90), and a checkerboard not at all",
  qrPenalty(allLight()) === refPenalty(allLight()) && qrPenalty(allLight()) === 798 + 1200 + 90
    && qrPenalty(Array.from({ length: 21 }, (_, y) => Array.from({ length: 21 }, (_, x) => (x + y) % 2 === 0))) === 0);
// rule 3 on single lines, worked out by hand: [line, look-alikes]; the outside of the line is light
const L = (s) => [...s].map((c) => c === "1");
const LOOKALIKES = [
  ["1011101" + "0".repeat(14), 2, "a finder on the left edge: the quiet zone is light before it and 4+ light follow"],
  ["0".repeat(14) + "1011101", 2, "the same on the right edge"],
  ["1" + "0000" + "1011101" + "0000" + "1", 2, "4 light on both sides counts twice"],
  ["1" + "0000" + "1011101" + "01" + "0000", 1, "4 light on one side and 1 on the other counts once"],
  ["1" + "000" + "1011101" + "000" + "1", 0, "3 light on both sides is not enough"],
  ["1" + "1011101" + "0".repeat(14), 0, "a dark module touching it makes the first part 2 wide: not 1:1:3:1:1"],
  ["1" + "0".repeat(8) + "11" + "00" + "111111" + "00" + "11" + "0".repeat(8) + "1", 2, "the pattern with every part 2 modules wide needs 8 light, and has them on both sides"],
  ["1" + "0".repeat(7) + "11" + "00" + "111111" + "00" + "11" + "0".repeat(8) + "1", 1, "... with 7 on one side it counts once"],
  ["1" + "0".repeat(7) + "11" + "00" + "111111" + "00" + "11" + "0".repeat(7) + "1", 0, "... and with 7 on both sides not at all"],
  ["1" + "0".repeat(8) + "11" + "00" + "111111" + "00" + "11" + "0" + "1", 0, "... 8 light before but only 1 after (the parts are 2 wide) is not one"],
  ["1" + "0" + "11" + "00" + "111111" + "00" + "11" + "0".repeat(8) + "1", 0, "... nor is 8 after and only 1 before"],
  ["1" + "0".repeat(12) + "111" + "000" + "111111111" + "000" + "111" + "0".repeat(12) + "1", 2, "every part 3 wide (12 light each side)"],
  ["", 0, "an empty line"],
  ["1111111", 0, "no light at all"],
  ["0".repeat(21), 0, "no dark at all"],
];
for (const [line, want, why] of LOOKALIKES) {
  check(`qrFinderLookalikes: ${why} (${want})`, qrFinderLookalikes(L(line)) === want, `got ${qrFinderLookalikes(L(line))} for ${line}`);
}
check("qrPenalty: a look-alike costs 40 each, in a row and in a column, either way round, and equals the reference",
  (() => {
    const blank = () => Array.from({ length: 21 }, (_, y) => Array.from({ length: 21 }, (_, x) => (x + y) % 2 === 0)); // penalty 0
    const A = [1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0].map(Boolean);
    const B = [...A].reverse();
    const planted = (pattern, byRow) => { const g = blank(); pattern.forEach((m, i) => { if (byRow) g[10][4 + i] = m; else g[4 + i][10] = m; }); return g; };
    // each planted grid: the rule-3 hit is 40; whatever else the planting disturbs is counted by the reference as well
    return [A, B].every((p) => [true, false].every((byRow) => { const g = planted(p, byRow); return qrPenalty(g) === refPenalty(g) && qrPenalty(g) >= 40; }));
  })());
check("qrPenalty equals the reference on 400 random grids of 21 to 57 modules, and on 8 masks of each corpus code",
  (() => {
    for (let i = 0; i < 400; i++) {
      const n = 21 + 4 * (next() % 10);
      const density = 20 + (next() % 60);
      const g = Array.from({ length: n }, () => Array.from({ length: n }, () => next() % 100 < density));
      if (qrPenalty(g) !== refPenalty(g)) return false;
    }
    for (const value of [link, "x", "a".repeat(100), "b".repeat(200)]) for (let mask = 0; mask < 8; mask++) {
      const g = encodeQr(value, { mask }).modules;
      if (qrPenalty(g) !== refPenalty(g)) return false;
    }
    return true;
  })());

// -- qrTerminalLines ----------------------------------------------------------------------------------------
const term = qrTerminalLines(code, 2);
const total = code.size + 4;
check("terminal: two modules to a line, every line the same width, in black on white that is reset at the end",
  term.length === Math.ceil(total / 2) && term.every((l) => l.startsWith("\u001b[30;107m") && l.endsWith("\u001b[0m"))
    && new Set(term.map((l) => [...l.slice("\u001b[30;107m".length, -"\u001b[0m".length)].length)).size === 1
    && [...term[0].slice("\u001b[30;107m".length, -"\u001b[0m".length)].length === total, `${term.length} lines for ${total} modules`);
{
  // read the blocks back into modules and compare with the matrix plus its margin
  const grid = [];
  for (const line of term) {
    const body = line.slice("\u001b[30;107m".length, -"\u001b[0m".length);
    const top = [], bottom = [];
    for (const ch of body) {
      top.push(ch === "\u2588" || ch === "\u2580");
      bottom.push(ch === "\u2588" || ch === "\u2584");
    }
    grid.push(top, bottom);
  }
  const expected = (x, y) => { const cx = x - 2, cy = y - 2; return cx >= 0 && cy >= 0 && cx < code.size && cy < code.size && code.modules[cy][cx]; };
  let wrong = 0;
  for (let y = 0; y < grid.length; y++) for (let x = 0; x < total; x++) if (grid[y][x] !== expected(x, y)) wrong++;
  check("terminal: read back, the blocks are the matrix with a light margin of 2 modules (nothing dark outside, nothing changed inside)", wrong === 0, `${wrong} modules differ`);
}
check("terminal: the margin is a parameter (0 gives the bare symbol, 4 the spec's quiet zone)",
  qrTerminalLines(code, 0).length === Math.ceil(code.size / 2) && qrTerminalLines(code, 4).length === Math.ceil((code.size + 8) / 2)
    && [...qrTerminalLines(code, 4)[0].slice(9, -4)].length === code.size + 8);
check("terminal: only space, the three half and full blocks, and the colour codes appear",
  term.every((l) => /^\u001b\[30;107m[ \u2580\u2584\u2588]+\u001b\[0m$/.test(l)));

// -- qrSvgPath ----------------------------------------------------------------------------------------------
const svg = qrSvgPath(code, 4);
check("svg: the box is the symbol plus 4 modules on each side", svg.viewBox === code.size + 8);
check("svg: without a margin given it is the spec's 4 (what the page draws), and the margin is a parameter",
  qrSvgPath(code).viewBox === code.size + 8 && qrSvgPath(code).path === svg.path && qrSvgPath(code, 0).viewBox === code.size && qrSvgPath(code, 2).viewBox === code.size + 4);
{
  const painted = Array.from({ length: svg.viewBox }, () => new Array(svg.viewBox).fill(false));
  let count = 0;
  for (const m of svg.path.matchAll(/M(\d+) (\d+)h(\d+)v1h-(\d+)z/g)) {
    const [x, y, w, back] = [Number(m[1]), Number(m[2]), Number(m[3]), Number(m[4])];
    if (w !== back) { count = -1e9; break; }
    for (let i = 0; i < w; i++) painted[y][x + i] = true;
    count += m[0].length;
  }
  let wrong = 0;
  for (let y = 0; y < svg.viewBox; y++) for (let x = 0; x < svg.viewBox; x++) {
    const cx = x - 4, cy = y - 4;
    const want = cx >= 0 && cy >= 0 && cx < code.size && cy < code.size && code.modules[cy][cx];
    if (painted[y][x] !== want) wrong++;
  }
  check("svg: read back, the path paints exactly the dark modules, nothing in the margin", wrong === 0 && count === svg.path.length, `${wrong} differ; ${count} of ${svg.path.length} chars read`);
  check("svg: a run of dark modules is one rectangle, so the path is shorter than one per module",
    (svg.path.match(/M/g) ?? []).length < code.modules.flat().filter(Boolean).length);
}

// -- phoneLinks ---------------------------------------------------------------------------------------------
check("PHONE_LINKS_PATH is the path the dev server answers on", links.PHONE_LINKS_PATH === "/__phone/links");
const good = { links: [{ name: "Ethernet", url: "http://192.168.1.20:31101/?key=abcdefgh" }, { name: "Tailscale", url: "http://100.64.0.5:31101/?key=abcdefgh" }] };
check("parsePhoneLinks: a server answer gives its links in order", same(links.parsePhoneLinks(good), good.links));
check("parsePhoneLinks: an empty list is a server with no address (not 'no phone mode')", same(links.parsePhoneLinks({ links: [] }), []));
check("parsePhoneLinks: anything that is not such an answer gives null (a page, a missing list, a link that is not http)",
  [null, undefined, "<html>", 3, [], {}, { links: "x" }, { links: 3 }, { links: true }, { links: {} }, { links: { 0: { name: "a", url: "http://a/" }, length: 1 } },
    { links: [null] }, { links: [{ name: "a" }] }, { links: [{ url: "http://a/" }] },
    { links: [{ name: "a", url: "javascript:alert(1)" }] }, { links: [{ name: "a", url: "https://192.168.1.2:1/" }] }, { links: [{ name: 3, url: "http://a/" }] },
    { links: [good.links[0], { name: "b", url: "ftp://x/" }] }].every((v) => links.parsePhoneLinks(v) === null));
check("linkHost: the address and port without the key, and the input back when it is not a link",
  links.linkHost("http://192.168.1.20:31101/?key=abcdefgh") === "192.168.1.20:31101" && links.linkHost("http://10.0.0.1/") === "10.0.0.1" && links.linkHost("nonsense") === "nonsense");

console.log(failures === 0 ? "ALL PASS" : `${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
