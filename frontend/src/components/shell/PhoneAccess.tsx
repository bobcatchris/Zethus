// The top bar's phone button: the link that opens the studio on a phone, as a QR code to scan.
//
// The dev server's LAN mode (`npm run dev:lan`, frontend/lan.ts) lists the links at /__phone/links, to this
// machine's own browser only. Anywhere else (a plain `npm run dev`, a build, a phone) that path does not answer
// with the list and there is no button, so the top bar stays as it was.
import { useEffect, useMemo, useRef, useState } from "react";
import { Check, Copy, Smartphone } from "lucide-react";
import { linkHost, parsePhoneLinks, PHONE_LINKS_PATH, type PhoneLink } from "@/lib/phoneLinks";
import { encodeQr, qrSvgPath } from "@/lib/qr";
import { cn } from "@/lib/utils";

/** The links this server offers; null when it offers none (not in LAN mode, or not the machine it runs on). */
async function loadLinks(): Promise<PhoneLink[] | null> {
  try {
    const res = await fetch(PHONE_LINKS_PATH, { cache: "no-store", headers: { Accept: "application/json" } });
    if (!res.ok || !(res.headers.get("content-type") ?? "").includes("json")) return null;
    return parsePhoneLinks(await res.json());
  } catch {
    return null;
  }
}

/**
 * Puts `text` on the clipboard. The clipboard API needs a secure context and the browser's leave; a webview that
 * refuses it may still allow the older select-and-copy route, which works from a click.
 */
async function writeClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    /* no clipboard API here, or not allowed: try the older route */
  }
  const field = document.createElement("textarea");
  field.value = text;
  field.setAttribute("readonly", "");
  field.setAttribute("aria-hidden", "true");
  field.style.cssText = "position:fixed;top:0;left:0;opacity:0;pointer-events:none";
  document.body.appendChild(field);
  try {
    field.select();
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    field.remove();
  }
}

/** Longest side of the code on the page in px. The module size is a whole number of pixels so the edges stay sharp. */
const CODE_PX = 176;

export function PhoneAccess() {
  const [links, setLinks] = useState<PhoneLink[] | null>(null);
  const [open, setOpen] = useState(false);
  const [picked, setPicked] = useState(0);
  const [copy, setCopy] = useState<"idle" | "done" | "refused">("idle");
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    let alive = true;
    void loadLinks().then((found) => {
      if (alive) setLinks(found);
    });
    return () => {
      alive = false;
    };
  }, []);

  // The network can change while the studio is open (a Wi-Fi reconnect hands out a new address): ask again on opening.
  useEffect(() => {
    if (!open) return;
    let alive = true;
    void loadLinks().then((found) => {
      if (alive && found) setLinks(found);
    });
    return () => {
      alive = false;
    };
  }, [open]);

  // Close on an outside press or Escape, like the settings popover.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      buttonRef.current?.focus();
    };
    window.addEventListener("pointerdown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  useEffect(() => {
    if (copy === "idle") return;
    const timer = window.setTimeout(() => setCopy("idle"), copy === "done" ? 1600 : 6000);
    return () => window.clearTimeout(timer);
  }, [copy]);

  const index = links && links.length > 0 ? Math.min(picked, links.length - 1) : 0;
  const link = links?.[index];
  const url = link?.url;
  const code = useMemo(() => {
    if (!url) return null;
    try {
      const { path, viewBox } = qrSvgPath(encodeQr(url));
      return { path, viewBox, px: viewBox * Math.max(2, Math.floor(CODE_PX / viewBox)) };
    } catch {
      return null; // a link too long for a code: the address stays on screen
    }
  }, [url]);

  if (links === null) return null;

  const copyLink = async () => {
    if (!link) return;
    setCopy((await writeClipboard(link.url)) ? "done" : "refused");
  };

  // Hidden on a window under 660 px: a third button beside the hardware pill would push it over the wordmark, and
  // the code is for this PC's own screen, which is wider than that.
  return (
    <div ref={rootRef} className="relative max-[660px]:hidden">
      <button
        ref={buttonRef}
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label="Open on your phone"
        title="Open on your phone"
        className={cn(
          "flex size-8 cursor-pointer items-center justify-center rounded-full transition-colors [@media(pointer:coarse)]:size-10",
          open
            ? "bg-[var(--surface-2)] text-[var(--text)]"
            : "text-[var(--text-2)] hover:bg-[var(--surface)] hover:text-[var(--text)]"
        )}
      >
        <Smartphone className="size-4" />
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Open on your phone"
          className="popover right-0 top-full mt-2 w-72 max-w-[calc(100vw-1.5rem)] p-4"
        >
          <div className="flex items-center justify-between border-b border-[color:var(--border-2)] pb-3">
            <span className="text-xs font-semibold text-[var(--text)]">Open on your phone</span>
          </div>

          {link ? (
            <>
              {code && (
                <div className="mx-auto mt-3 w-fit overflow-hidden rounded-xl border border-[color:var(--border-2)] bg-white">
                  <svg
                    role="img"
                    aria-label="QR code that opens the studio on a phone"
                    width={code.px}
                    height={code.px}
                    viewBox={`0 0 ${code.viewBox} ${code.viewBox}`}
                    shapeRendering="crispEdges"
                    className="block"
                  >
                    <path d={code.path} fill="#000" />
                  </svg>
                </div>
              )}
              <p className="mt-3 text-center text-xs leading-snug text-[var(--text-2)]">
                Scan it with the phone&apos;s camera. The phone has to be on the same network as this PC.
              </p>
              <div className="mt-3 flex items-center gap-2">
                <code
                  title={linkHost(link.url)}
                  className="min-w-0 flex-1 truncate rounded-lg bg-[var(--surface)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--text)]"
                >
                  {linkHost(link.url)}
                </code>
                <button
                  type="button"
                  onClick={() => void copyLink()}
                  title="Copy the link"
                  aria-label="Copy the link"
                  className="flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-lg text-[var(--text-2)] transition-colors hover:bg-[var(--surface-2)] hover:text-[var(--text)]"
                >
                  {copy === "done" ? <Check className="size-3.5 text-[hsl(var(--accent))]" /> : <Copy className="size-3.5" />}
                </button>
              </div>
              {copy === "refused" && (
                <p role="status" className="mt-2 text-[11px] leading-snug text-[var(--text-2)]">
                  This browser did not allow copying. The full link is printed in the terminal that runs the dev server.
                </p>
              )}
              {links.length > 1 && (
                <div role="group" aria-label="Network" className="mt-3 flex flex-wrap gap-1.5">
                  {links.map((entry, i) => (
                    <button
                      key={entry.url}
                      type="button"
                      aria-pressed={i === index}
                      onClick={() => setPicked(i)}
                      className={cn(
                        "cursor-pointer rounded-full border px-2.5 py-1 text-[11px] transition-colors",
                        i === index
                          ? "border-[color:var(--border-2)] bg-[var(--surface-2)] text-[var(--text)]"
                          : "border-[color:var(--border)] text-[var(--text-3)] hover:bg-[var(--surface)] hover:text-[var(--text)]"
                      )}
                    >
                      {entry.name}
                    </button>
                  ))}
                </div>
              )}
            </>
          ) : (
            <p className="mt-3 text-xs leading-snug text-[var(--text-2)]">
              No private network address found. Connect this PC to the phone&apos;s Wi-Fi or LAN, then open this again.
            </p>
          )}

          <p className="mt-3 text-[10px] leading-snug text-[var(--text-3)]">
            The link carries this PC&apos;s access key. Share it only with phones you trust.
          </p>
        </div>
      )}
    </div>
  );
}
