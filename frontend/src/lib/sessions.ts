/**
 * Sessions: the studio keeps one session on the stage and any number of saved ones behind it. Pure helpers
 * (no store, no DOM) so the rules can be probed on their own (tools/ops/probe_sessions.mjs): what a session
 * is called, what of it survives a reload, how stored data is read back, and how old a session is.
 */
import type { StudioItem } from "@/store/useStudioStore";

export interface Session {
  id: string;
  /** What the user called it; empty means the title is worked out from the shots. */
  name: string;
  /** Milliseconds since the epoch. */
  createdAt: number;
  updatedAt: number;
  items: StudioItem[];
  activeItemId: string | null;
}

/** The live session as the studio store holds it. */
export interface LiveSession {
  sessionId: string;
  sessionName: string;
  sessionCreatedAt: number;
  items: StudioItem[];
  activeItemId: string | null;
}

/** Saved sessions kept besides the live one; the oldest drop first. */
export const MAX_SAVED_SESSIONS = 60;
/** The most characters one stored copy may take (a browser holds about 5 million per site). */
export const MAX_STORED_CHARS = 3_000_000;
/** Longest title worked out from a prompt, ellipsis included. */
export const TITLE_MAX = 38;
/** Longest name a user can give a session. */
export const NAME_MAX = 60;

export const INTERRUPTED_NOTE =
  "The page was closed while this was rendering. If it finished, the file is in All Media.";
export const NEVER_STARTED_NOTE = "This shot was never started.";

/** Fresh session id ("session_" + random suffix). */
export function newSessionId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return `session_${crypto.randomUUID().slice(0, 8)}`;
  }
  return `session_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

/** A picture or clip the gateway serves: it is still there after the page is gone. blob: and data: addresses are not. */
export function isDurableUrl(url: unknown): url is string {
  return typeof url === "string" && (/^https?:\/\//i.test(url) || (url.startsWith("/") && !url.startsWith("//")));
}

/** What the sidebar calls a session: the user's name, else the first prompt, else a plain word. */
export function sessionTitle(session: Pick<Session, "name" | "items">): string {
  const named = session.name.trim();
  if (named.length > 0) return named;
  if (session.items.length === 0) return "New project";
  const prompt = session.items
    .map((item) => item.prompt.replace(/\s+/g, " ").trim())
    .find((text) => text.length > 0);
  if (prompt === undefined) return "Untitled shot";
  return prompt.length > TITLE_MAX ? `${prompt.slice(0, TITLE_MAX - 1).trimEnd()}…` : prompt;
}

/** A name as the user typed it: whitespace folded, trimmed, cut to `NAME_MAX`. */
export function cleanName(name: string): string {
  return name.replace(/\s+/g, " ").trim().slice(0, NAME_MAX).trimEnd();
}

/** The live session as a `Session`, stamped with `now`. */
export function liveSession(live: LiveSession, now: number): Session {
  return {
    id: live.sessionId,
    name: live.sessionName,
    createdAt: live.sessionCreatedAt,
    updatedAt: now,
    items: live.items,
    activeItemId: live.activeItemId,
  };
}

/** `saved` with `session` put first (an older copy of it replaced), capped to `MAX_SAVED_SESSIONS`. */
export function saveSession(saved: Session[], session: Session): Session[] {
  return [session, ...saved.filter((s) => s.id !== session.id)].slice(0, MAX_SAVED_SESSIONS);
}

/** Whether any of these shots is rendering right now. */
export function isRendering(items: StudioItem[]): boolean {
  return items.some((item) => item.status === "generating");
}

/**
 * One shot as it is kept for the next page load, or null when it cannot come back. A finished shot needs a
 * file the gateway serves (an imported photo lives in a blob: address and dies with the page). A shot that
 * was still rendering returns as its previous picture when it has one (a Regenerate cut short), else as
 * failed with the reason — and it keeps its `jobId`, so the next page load can ask the gateway whether that
 * job is in fact still running (`lib/reattach.ts`). A repaint's mask and base picture are data addresses and
 * are not kept.
 */
export function itemForStorage(item: StudioItem): StudioItem | null {
  const kept: StudioItem = { ...item };
  delete kept.inpaint;
  // a shot stopped on purpose comes back stopped: it is not a failure, and the picture it had before
  // (a Regenerate cut short) comes back with it
  if (item.status === "cancelled") {
    kept.status = "cancelled";
    kept.url = isDurableUrl(item.url) ? item.url : "";
    kept.thumbnailUrl = isDurableUrl(item.thumbnailUrl) ? item.thumbnailUrl : "";
    delete kept.step;
    delete kept.totalSteps;
    delete kept.failure;
    delete kept.jobId;
    return kept;
  }
  const finished = item.status === "completed" || ((item.status === "generating" || item.status === "idle") && isDurableUrl(item.url));
  if (finished) {
    if (!isDurableUrl(item.url)) return null;
    kept.status = "completed";
    kept.thumbnailUrl = isDurableUrl(item.thumbnailUrl) ? item.thumbnailUrl : item.url;
    delete kept.step;
    delete kept.totalSteps;
    delete kept.failure;
    delete kept.jobId;
    return kept;
  }
  kept.status = "error";
  kept.url = isDurableUrl(item.url) ? item.url : "";
  kept.thumbnailUrl = isDurableUrl(item.thumbnailUrl) ? item.thumbnailUrl : "";
  delete kept.step;
  delete kept.totalSteps;
  // the job id stays: it is the only handle the next page load has on a render that may still be running
  if (item.status !== "error") kept.failure = item.status === "idle" ? NEVER_STARTED_NOTE : INTERRUPTED_NOTE;
  return kept;
}

/** A session as it is kept for the next page load; null when no shot of it can come back. */
export function sessionForStorage(session: Session): Session | null {
  const items = session.items.map(itemForStorage).filter((item): item is StudioItem => item !== null);
  if (items.length === 0) return null;
  const activeItemId =
    session.activeItemId === null
      ? null
      : items.some((item) => item.id === session.activeItemId)
        ? session.activeItemId
        : items[items.length - 1].id;
  return { ...session, items, activeItemId };
}

export interface StoredStudio {
  live: Session | null;
  sessions: Session[];
}

/** Drop the oldest saved sessions until the stored copy fits `maxChars` (the live session is never dropped). */
export function fitBudget(stored: StoredStudio, maxChars: number = MAX_STORED_CHARS): StoredStudio {
  let sessions = stored.sessions;
  while (sessions.length > 0 && JSON.stringify({ live: stored.live, sessions }).length > maxChars) {
    sessions = sessions.slice(0, -1);
  }
  return { live: stored.live, sessions };
}

/** What the studio writes: the live session and the saved ones, each cut down to what can come back. */
export function toStored(live: LiveSession, saved: Session[], now: number): StoredStudio {
  const kept = saved
    .map(sessionForStorage)
    .filter((session): session is Session => session !== null);
  return fitBudget({ live: sessionForStorage(liveSession(live, now)), sessions: kept });
}

const ITEM_TYPES = new Set(["image", "video"]);
const ITEM_STATES = new Set(["idle", "generating", "completed", "error", "cancelled"]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The fields a shot cannot do without; anything else stored with it is taken as it is. */
export function isStoredItem(value: unknown): value is StudioItem {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    value.id.length > 0 &&
    typeof value.type === "string" &&
    ITEM_TYPES.has(value.type) &&
    typeof value.url === "string" &&
    typeof value.thumbnailUrl === "string" &&
    typeof value.prompt === "string" &&
    typeof value.seed === "number" &&
    Number.isFinite(value.seed) &&
    typeof value.aspectRatio === "string" &&
    typeof value.status === "string" &&
    ITEM_STATES.has(value.status)
  );
}

/** One stored session, or null when it is not one. A shot that is not readable is left out; so is a rendering
 *  state (nothing can still be rendering after a page load: `itemForStorage` already turned those). */
export function readSession(value: unknown): Session | null {
  if (!isRecord(value) || typeof value.id !== "string" || value.id.length === 0) return null;
  if (!Array.isArray(value.items)) return null;
  const seen = new Set<string>();
  const items: StudioItem[] = [];
  for (const raw of value.items) {
    if (!isStoredItem(raw) || seen.has(raw.id)) continue;
    seen.add(raw.id);
    items.push(raw.status === "generating" || raw.status === "idle" ? { ...raw, status: "error", failure: raw.failure ?? INTERRUPTED_NOTE } : raw);
  }
  if (items.length === 0) return null;
  const createdAt = typeof value.createdAt === "number" && Number.isFinite(value.createdAt) ? value.createdAt : 0;
  const updatedAt = typeof value.updatedAt === "number" && Number.isFinite(value.updatedAt) ? value.updatedAt : createdAt;
  const active = typeof value.activeItemId === "string" && seen.has(value.activeItemId) ? value.activeItemId : null;
  return {
    id: value.id,
    name: typeof value.name === "string" ? cleanName(value.name) : "",
    createdAt,
    updatedAt,
    items,
    activeItemId: active,
  };
}

/** What storage holds, as far as it can be read: anything malformed is dropped, never thrown on. */
export function readStored(value: unknown): StoredStudio {
  if (!isRecord(value)) return { live: null, sessions: [] };
  const live = readSession(value.live);
  const seen = new Set<string>(live ? [live.id] : []);
  const sessions: Session[] = [];
  if (Array.isArray(value.sessions)) {
    for (const raw of value.sessions) {
      const session = readSession(raw);
      if (session === null || seen.has(session.id)) continue;
      seen.add(session.id);
      sessions.push(session);
    }
  }
  sessions.sort((a, b) => b.updatedAt - a.updatedAt);
  return { live, sessions: sessions.slice(0, MAX_SAVED_SESSIONS) };
}

/** "just now", "5 min ago", "3 h ago", "yesterday", "4 d ago", then the date. */
export function relativeAge(then: number, now: number): string {
  const seconds = Math.max(0, (now - then) / 1000);
  if (seconds < 45) return "just now";
  // each unit rounds from the seconds themselves, not from the unit below it (23.4 h must not become a day)
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(seconds / 3600);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.round(seconds / 86400);
  if (days < 7) return days === 1 ? "yesterday" : `${days} d ago`;
  return new Date(then).toLocaleDateString("en-US", { month: "short", day: "numeric" });
}
