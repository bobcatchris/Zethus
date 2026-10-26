// The phone links of the dev server's LAN mode (`npm run dev:lan`, frontend/lan.ts): where a phone opens the
// studio, one link per network adapter, each carrying this PC's access key. The dev server answers the list
// to this machine only; the studio's top bar reads it to show a QR code. Pure: shared by the node side
// (lan.ts) and the page, with no browser or node dependency.

/** The path the dev server answers the links on (LAN mode only; a plain `npm run dev` has no such path). */
export const PHONE_LINKS_PATH = "/__phone/links";

export interface PhoneLink {
  /** The network adapter the address belongs to ("Ethernet", "Wi-Fi", "Tailscale"). */
  name: string;
  /** What the phone opens: `http://<address>:<port>/?key=<key>`. */
  url: string;
}

/** The links of a server answer, or null when it is not one (no `links` array, a link that is not an http address). */
export function parsePhoneLinks(value: unknown): PhoneLink[] | null {
  if (typeof value !== "object" || value === null) return null;
  const list = (value as { links?: unknown }).links;
  if (!Array.isArray(list)) return null;
  const links: PhoneLink[] = [];
  for (const entry of list) {
    if (typeof entry !== "object" || entry === null) return null;
    const { name, url } = entry as { name?: unknown; url?: unknown };
    if (typeof name !== "string" || typeof url !== "string" || !/^http:\/\/[^\s/]+\/\S*$/.test(url)) return null;
    links.push({ name, url });
  }
  return links;
}

/** `192.168.1.20:31101` out of a phone link: what the page shows, without the key. */
export function linkHost(url: string): string {
  const match = /^https?:\/\/([^/\s?#]+)/.exec(url);
  return match ? match[1] : url;
}
