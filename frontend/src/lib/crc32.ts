/**
 * CRC-32 (zlib polynomial) of a string's UTF-8 bytes. The gateway stamps every latent frame
 * with `binascii.crc32(job_id) & 0xFFFFFFFF` in its 8-byte header; this is the same value, so
 * the stage can tell a frame of the running job from one parked by an earlier job.
 */
const TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

export function crc32(text: string): number {
  let c = 0xffffffff;
  for (const byte of new TextEncoder().encode(text)) {
    c = TABLE[(c ^ byte) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}
