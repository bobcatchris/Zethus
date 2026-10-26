// QR code encoder: text in, a square of dark and light modules out (ISO/IEC 18004).
//
// Only what the phone link needs: byte mode (UTF-8), error correction level M, versions 1 to 10 (up to 213
// bytes), and the mask pattern with the lowest penalty. No browser or node dependency, so the dev server
// prints the code in the terminal (frontend/lan.ts) and the studio draws it in the top bar
// (components/shell/PhoneAccess.tsx) from this one module. tools/ops/probe_qr.mjs and probe_qr_decode.py
// check it against the standard's tables, independent decoders and a reference encoder.

export interface QrCode {
  /** 1 to 10; the side is 17 + 4 * version modules. */
  version: number;
  /** Side in modules. */
  size: number;
  /** The mask pattern applied to the data, 0 to 7. */
  mask: number;
  /** Row-major, `modules[y][x]`; true is a dark module. */
  modules: boolean[][];
}

export interface QrOptions {
  /** Use this mask pattern (0 to 7) instead of the one with the lowest penalty. For tests. */
  mask?: number;
  /** Use at least this version (1 to 10) even if the text would fit a smaller one. For tests. */
  minVersion?: number;
}

const MIN_VERSION = 1;
const MAX_VERSION = 10;

/**
 * Error correction level M, versions 1 to 10: the error correction codewords of each block, and the blocks as
 * [count, data codewords per block] groups. ISO/IEC 18004 table 9; the totals are held against the module
 * count of each version in probe_qr.mjs.
 */
const BLOCKS_M: ReadonlyArray<{ ec: number; groups: ReadonlyArray<readonly [number, number]> }> = [
  { ec: 10, groups: [[1, 16]] }, //  1
  { ec: 16, groups: [[1, 28]] }, //  2
  { ec: 26, groups: [[1, 44]] }, //  3
  { ec: 18, groups: [[2, 32]] }, //  4
  { ec: 24, groups: [[2, 43]] }, //  5
  { ec: 16, groups: [[4, 27]] }, //  6
  { ec: 18, groups: [[4, 31]] }, //  7
  { ec: 22, groups: [[2, 38], [2, 39]] }, //  8
  { ec: 22, groups: [[3, 36], [2, 37]] }, //  9
  { ec: 26, groups: [[4, 43], [1, 44]] }, // 10
];

/** Data and error correction codewords of a version together. */
export function qrCodewords(version: number): number {
  const { ec, groups } = BLOCKS_M[version - 1];
  return groups.reduce((sum, [blocks, size]) => sum + blocks * (size + ec), 0);
}

function dataCodewords(version: number): number {
  return BLOCKS_M[version - 1].groups.reduce((sum, [blocks, size]) => sum + blocks * size, 0);
}

/** Bytes of text a version holds: its data bits less the 4-bit mode and the character count (8 bits, 16 from version 10). */
export function qrCapacity(version: number): number {
  const countBits = version < 10 ? 8 : 16;
  return Math.floor((dataCodewords(version) * 8 - 4 - countBits) / 8);
}

export const QR_MAX_BYTES = qrCapacity(MAX_VERSION);

function utf8Bytes(text: string): number[] {
  const bytes: number[] = [];
  for (const char of text) {
    const code = char.codePointAt(0) as number;
    if (code < 0x80) bytes.push(code);
    else if (code < 0x800) bytes.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f));
    else if (code < 0x10000) bytes.push(0xe0 | (code >> 12), 0x80 | ((code >> 6) & 0x3f), 0x80 | (code & 0x3f));
    else bytes.push(0xf0 | (code >> 18), 0x80 | ((code >> 12) & 0x3f), 0x80 | ((code >> 6) & 0x3f), 0x80 | (code & 0x3f));
  }
  return bytes;
}

function appendBits(bits: number[], value: number, length: number): void {
  for (let i = length - 1; i >= 0; i--) bits.push((value >>> i) & 1);
}

/** The data codewords: mode, count, bytes, terminator, then the alternating pad bytes up to the version's size. */
function dataStream(bytes: number[], version: number): number[] {
  const capacityBits = dataCodewords(version) * 8;
  const bits: number[] = [];
  appendBits(bits, 0b0100, 4); // byte mode
  appendBits(bits, bytes.length, version < 10 ? 8 : 16);
  for (const byte of bytes) appendBits(bits, byte, 8);
  appendBits(bits, 0, Math.min(4, capacityBits - bits.length)); // terminator
  appendBits(bits, 0, (8 - (bits.length % 8)) % 8); // to a whole byte
  const words: number[] = [];
  for (let i = 0; i < bits.length; i += 8) {
    let word = 0;
    for (let j = 0; j < 8; j++) word = (word << 1) | bits[i + j];
    words.push(word);
  }
  for (let pad = 0xec; words.length < capacityBits / 8; pad ^= 0xec ^ 0x11) words.push(pad);
  return words;
}

/** The data codewords `text` makes in `version`, before error correction. For tests, which hold them against the standard's rules worked out by hand. */
export function qrDataCodewords(text: string, version: number): number[] {
  const bytes = utf8Bytes(text);
  if (!Number.isInteger(version) || version < MIN_VERSION || version > MAX_VERSION || bytes.length > qrCapacity(version)) {
    throw new RangeError(`${bytes.length} bytes do not fit QR version ${version}`);
  }
  return dataStream(bytes, version);
}

// -- Reed-Solomon over GF(256), polynomial 0x11D -------------------------------------------------------------

function gfMultiply(x: number, y: number): number {
  let z = 0;
  for (let i = 7; i >= 0; i--) {
    z = (z << 1) ^ ((z >>> 7) * 0x11d);
    z ^= ((y >>> i) & 1) * x;
  }
  return z;
}

/** Coefficients (highest power first, the leading 1 left out) of the product of (x - 2^i) for i below `degree`. */
function rsDivisor(degree: number): number[] {
  const result: number[] = new Array<number>(degree).fill(0);
  result[degree - 1] = 1;
  let root = 1;
  for (let i = 0; i < degree; i++) {
    for (let j = 0; j < degree; j++) {
      result[j] = gfMultiply(result[j], root);
      if (j + 1 < degree) result[j] ^= result[j + 1];
    }
    root = gfMultiply(root, 0x02);
  }
  return result;
}

function rsRemainder(data: number[], divisor: number[]): number[] {
  const result: number[] = divisor.map(() => 0);
  for (const byte of data) {
    const factor = byte ^ (result.shift() as number);
    result.push(0);
    divisor.forEach((coefficient, i) => {
      result[i] ^= gfMultiply(coefficient, factor);
    });
  }
  return result;
}

/** The codewords as they go into the symbol: data of every block side by side, then the error correction of every block. */
function withErrorCorrection(data: number[], version: number): number[] {
  const { ec, groups } = BLOCKS_M[version - 1];
  const divisor = rsDivisor(ec);
  const blocks: { data: number[]; ecc: number[] }[] = [];
  let offset = 0;
  for (const [count, size] of groups) {
    for (let i = 0; i < count; i++) {
      const chunk = data.slice(offset, offset + size);
      offset += size;
      blocks.push({ data: chunk, ecc: rsRemainder(chunk, divisor) });
    }
  }
  const out: number[] = [];
  const longest = Math.max(...blocks.map((block) => block.data.length));
  for (let i = 0; i < longest; i++) for (const block of blocks) if (i < block.data.length) out.push(block.data[i]);
  for (let i = 0; i < ec; i++) for (const block of blocks) out.push(block.ecc[i]);
  return out;
}

// -- the symbol ---------------------------------------------------------------------------------------------

interface Grid {
  size: number;
  modules: boolean[][];
  /** Finder, timing, alignment, format and version modules: not data, never masked. */
  fixed: boolean[][];
}

function emptyGrid(size: number): Grid {
  const square = () => Array.from({ length: size }, () => new Array<boolean>(size).fill(false));
  return { size, modules: square(), fixed: square() };
}

function setFixed(grid: Grid, x: number, y: number, dark: boolean): void {
  grid.modules[y][x] = dark;
  grid.fixed[y][x] = true;
}

/** Where the alignment patterns' centres sit along one axis. */
function alignmentPositions(version: number): number[] {
  if (version === 1) return [];
  const count = Math.floor(version / 7) + 2;
  const step = version === 32 ? 26 : Math.ceil((version * 4 + 4) / (count * 2 - 2)) * 2;
  const result = [6];
  for (let i = 0, pos = 17 + 4 * version - 7; i < count - 1; i++, pos -= step) result.splice(1, 0, pos);
  return result;
}

function drawFinder(grid: Grid, cx: number, cy: number): void {
  for (let dy = -4; dy <= 4; dy++) {
    for (let dx = -4; dx <= 4; dx++) {
      const x = cx + dx;
      const y = cy + dy;
      if (x < 0 || y < 0 || x >= grid.size || y >= grid.size) continue;
      const dist = Math.max(Math.abs(dx), Math.abs(dy));
      setFixed(grid, x, y, dist !== 2 && dist !== 4); // the ring at 4 is the light separator
    }
  }
}

function drawAlignment(grid: Grid, cx: number, cy: number): void {
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) setFixed(grid, cx + dx, cy + dy, Math.max(Math.abs(dx), Math.abs(dy)) !== 1);
  }
}

function bit(value: number, index: number): boolean {
  return ((value >>> index) & 1) !== 0;
}

/** The 15 format bits (level M, `mask`): BCH(15,5) with the spec's xor mask. */
export function formatBits(mask: number): number {
  const data = (0b00 << 3) | mask; // level M is 00
  let rem = data;
  for (let i = 0; i < 10; i++) rem = (rem << 1) ^ ((rem >>> 9) * 0x537);
  return ((data << 10) | rem) ^ 0x5412;
}

function drawFormat(grid: Grid, mask: number): void {
  const bits = formatBits(mask);
  const { size } = grid;
  for (let i = 0; i <= 5; i++) setFixed(grid, 8, i, bit(bits, i));
  setFixed(grid, 8, 7, bit(bits, 6));
  setFixed(grid, 8, 8, bit(bits, 7));
  setFixed(grid, 7, 8, bit(bits, 8));
  for (let i = 9; i < 15; i++) setFixed(grid, 14 - i, 8, bit(bits, i));
  for (let i = 0; i < 8; i++) setFixed(grid, size - 1 - i, 8, bit(bits, i));
  for (let i = 8; i < 15; i++) setFixed(grid, 8, size - 15 + i, bit(bits, i));
  setFixed(grid, 8, size - 8, true); // the one module that is always dark
}

/** The 18 version bits (version 7 and up): BCH(18,6). */
export function versionBits(version: number): number {
  let rem = version;
  for (let i = 0; i < 12; i++) rem = (rem << 1) ^ ((rem >>> 11) * 0x1f25);
  return (version << 12) | rem;
}

function drawVersion(grid: Grid, version: number): void {
  if (version < 7) return;
  const bits = versionBits(version);
  for (let i = 0; i < 18; i++) {
    const a = grid.size - 11 + (i % 3);
    const b = Math.floor(i / 3);
    setFixed(grid, a, b, bit(bits, i));
    setFixed(grid, b, a, bit(bits, i));
  }
}

function drawFunctionPatterns(grid: Grid, version: number): void {
  const { size } = grid;
  for (let i = 0; i < size; i++) {
    setFixed(grid, 6, i, i % 2 === 0);
    setFixed(grid, i, 6, i % 2 === 0);
  }
  drawFinder(grid, 3, 3);
  drawFinder(grid, size - 4, 3);
  drawFinder(grid, 3, size - 4);
  const positions = alignmentPositions(version);
  const last = positions.length - 1;
  for (let i = 0; i <= last; i++) {
    for (let j = 0; j <= last; j++) {
      if ((i === 0 && j === 0) || (i === 0 && j === last) || (i === last && j === 0)) continue; // under a finder
      drawAlignment(grid, positions[i], positions[j]);
    }
  }
  drawFormat(grid, 0); // the place is kept; the real bits come with the chosen mask
  drawVersion(grid, version);
}

/** The codeword bits in the order the symbol is read: two-module columns, bottom to top and back, from the right edge. */
function drawCodewords(grid: Grid, words: number[]): void {
  const { size } = grid;
  const total = words.length * 8;
  let index = 0;
  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5; // the vertical timing pattern is not part of a column pair
    for (let vert = 0; vert < size; vert++) {
      for (let j = 0; j < 2; j++) {
        const x = right - j;
        const upward = ((right + 1) & 2) === 0;
        const y = upward ? size - 1 - vert : vert;
        if (!grid.fixed[y][x] && index < total) {
          grid.modules[y][x] = bit(words[index >>> 3], 7 - (index & 7));
          index++;
        } // remainder bits (0 to 7) stay light
      }
    }
  }
}

const MASKS: ReadonlyArray<(row: number, col: number) => boolean> = [
  (r, c) => (r + c) % 2 === 0,
  (r) => r % 2 === 0,
  (_r, c) => c % 3 === 0,
  (r, c) => (r + c) % 3 === 0,
  (r, c) => (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0,
  (r, c) => ((r * c) % 2) + ((r * c) % 3) === 0,
  (r, c) => (((r * c) % 2) + ((r * c) % 3)) % 2 === 0,
  (r, c) => (((r + c) % 2) + ((r * c) % 3)) % 2 === 0,
];

function applyMask(grid: Grid, mask: number): void {
  for (let y = 0; y < grid.size; y++) {
    for (let x = 0; x < grid.size; x++) {
      if (!grid.fixed[y][x] && MASKS[mask](y, x)) grid.modules[y][x] = !grid.modules[y][x];
    }
  }
}

/**
 * Finder look-alikes in one row or column: dark, light, dark, light, dark in the ratio 1:1:3:1:1 (the parts n modules
 * wide each, n = 1 is the pattern itself) with light for 4n modules or more on one side and n or more on the other.
 * A look-alike with 4n light on both sides counts twice. Outside the symbol is light (the quiet zone), so the
 * finder patterns on the edges count too. Each costs 40. Exported for tests; tools/ops/probe_qr_decode.py holds the
 * resulting penalty scores against a reference encoder's.
 */
export function qrFinderLookalikes(line: boolean[]): number {
  const size = line.length;
  // the runs, light first (the first is empty when the line starts dark); the line ends on a light run (empty when it ends dark)
  const runs: number[] = [];
  let colour = false;
  let length = 0;
  for (const module of line) {
    if (module === colour) length++;
    else {
      runs.push(length);
      colour = module;
      length = 1;
    }
  }
  runs.push(length);
  if (colour) runs.push(0);
  runs[0] += size;
  runs[runs.length - 1] += size;
  let found = 0;
  for (let i = 6; i < runs.length; i += 2) {
    // runs[i - 6] light, then dark, light, dark, light, dark (runs[i - 5] .. runs[i - 1]), then runs[i] light
    const n = runs[i - 5];
    if (n > 0 && runs[i - 4] === n && runs[i - 3] === 3 * n && runs[i - 2] === n && runs[i - 1] === n) {
      if (runs[i] >= 4 * n && runs[i - 6] >= n) found++;
      if (runs[i - 6] >= 4 * n && runs[i] >= n) found++;
    }
  }
  return found;
}

/** The spec's four penalty rules: runs of one colour, 2x2 blocks, finder look-alikes, and the balance of dark and light. */
export function qrPenalty(modules: boolean[][]): number {
  const size = modules.length;
  let score = 0;
  const lines: boolean[][] = modules.map((row) => row.slice());
  for (let x = 0; x < size; x++) lines.push(modules.map((row) => row[x]));
  for (const line of lines) {
    let run = 1;
    for (let i = 1; i <= size; i++) {
      if (i < size && line[i] === line[i - 1]) run++;
      else {
        if (run >= 5) score += 3 + (run - 5);
        run = 1;
      }
    }
    score += qrFinderLookalikes(line) * 40;
  }
  let dark = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (modules[y][x]) dark++;
      if (y + 1 < size && x + 1 < size) {
        const colour = modules[y][x];
        if (modules[y][x + 1] === colour && modules[y + 1][x] === colour && modules[y + 1][x + 1] === colour) score += 3;
      }
    }
  }
  // the smallest k with (45 - 5k)% <= the dark share <= (55 + 5k)% costs 10 * k; in whole numbers that is
  // k = ceil(|20 dark - 10 total| / total) - 1, and since the side is odd the share is never exactly 50%, so k is 0 or more
  const total = size * size;
  score += (Math.floor((Math.abs(dark * 20 - total * 10) + total - 1) / total) - 1) * 10;
  return score;
}

/** The smallest version of level M that holds `bytes` bytes, not below `from`; null when even version 10 is too small. */
export function qrVersionFor(bytes: number, from = MIN_VERSION): number | null {
  for (let version = Math.max(MIN_VERSION, from); version <= MAX_VERSION; version++) {
    if (qrCapacity(version) >= bytes) return version;
  }
  return null;
}

/**
 * Encode `text` as a QR code: byte mode, error correction level M, the smallest version that holds it.
 * Throws a RangeError for more than `QR_MAX_BYTES` bytes of UTF-8.
 */
export function encodeQr(text: string, options: QrOptions = {}): QrCode {
  const bytes = utf8Bytes(text);
  const version = qrVersionFor(bytes.length, options.minVersion ?? MIN_VERSION);
  if (version === null) {
    throw new RangeError(`Too long for a QR code: ${bytes.length} bytes, the most is ${QR_MAX_BYTES}`);
  }
  const size = 17 + 4 * version;
  const base = emptyGrid(size);
  drawFunctionPatterns(base, version);
  drawCodewords(base, withErrorCorrection(dataStream(bytes, version), version));

  const trial = (mask: number): Grid => {
    const grid: Grid = { size, modules: base.modules.map((row) => row.slice()), fixed: base.fixed };
    applyMask(grid, mask);
    drawFormat(grid, mask);
    return grid;
  };
  if (options.mask !== undefined && !(Number.isInteger(options.mask) && options.mask >= 0 && options.mask < 8)) {
    throw new RangeError(`A QR mask is 0 to 7, not ${options.mask}`);
  }
  let best = options.mask ?? 0;
  if (options.mask === undefined) {
    let lowest = Infinity;
    for (let mask = 0; mask < 8; mask++) {
      const score = qrPenalty(trial(mask).modules);
      if (score < lowest) {
        lowest = score;
        best = mask;
      }
    }
  }
  return { version, size, mask: best, modules: trial(best).modules };
}

// -- drawing ------------------------------------------------------------------------------------------------

const BLACK_ON_WHITE = "\u001b[30;107m";
const RESET = "\u001b[0m";

/**
 * The code for a terminal, two modules to a character: black blocks on a white ground whatever the theme, with a
 * light margin of `quiet` modules around it. Each line is a self-contained run of colour codes and block
 * characters (space, upper half, lower half, full block).
 */
export function qrTerminalLines(code: QrCode, quiet = 2): string[] {
  const total = code.size + 2 * quiet;
  const dark = (x: number, y: number): boolean => {
    const cx = x - quiet;
    const cy = y - quiet;
    return cx >= 0 && cy >= 0 && cx < code.size && cy < code.size && code.modules[cy][cx];
  };
  const lines: string[] = [];
  for (let y = 0; y < total; y += 2) {
    let line = "";
    for (let x = 0; x < total; x++) {
      const top = dark(x, y);
      const bottom = dark(x, y + 1);
      line += top && bottom ? "\u2588" : top ? "\u2580" : bottom ? "\u2584" : " ";
    }
    lines.push(BLACK_ON_WHITE + line + RESET);
  }
  return lines;
}

/**
 * The code as one SVG path (a run of dark modules is one rectangle), in a box of `viewBox` units that includes
 * a light margin of `quiet` modules; the page paints the white ground.
 */
export function qrSvgPath(code: QrCode, quiet = 4): { path: string; viewBox: number } {
  let path = "";
  for (let y = 0; y < code.size; y++) {
    let x = 0;
    while (x < code.size) {
      if (!code.modules[y][x]) {
        x++;
        continue;
      }
      let end = x;
      while (end < code.size && code.modules[y][end]) end++;
      path += `M${x + quiet} ${y + quiet}h${end - x}v1h-${end - x}z`;
      x = end;
    }
  }
  return { path, viewBox: code.size + 2 * quiet };
}
