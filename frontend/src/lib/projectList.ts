/**
 * What the sidebar's project list shows: the session on the stage first, then the saved ones as the store keeps
 * them (newest first). Pure, so the rules can be probed on their own (tools/ops/probe_shell.mjs).
 */
import { isRendering, relativeAge, sessionTitle, type LiveSession, type Session } from "@/lib/sessions";
import type { StudioItem } from "@/store/useStudioStore";

export interface ProjectRow {
  id: string;
  title: string;
  /** "On the stage - 3 shots", "3 shots - 5 min ago". */
  detail: string;
  /** A picture to show beside the title, or null. */
  thumb: string | null;
  /** The session on the stage. */
  live: boolean;
  /** Something in it is rendering right now (it cannot be deleted meanwhile). */
  rendering: boolean;
  shots: number;
}

/** "1 shot", "3 shots". */
export function shotCount(count: number): string {
  return count === 1 ? "1 shot" : `${count} shots`;
}

/** The picture of the newest shot that has one: its thumbnail, or the still itself. A failed shot has none. */
export function thumbOf(items: readonly StudioItem[]): string | null {
  for (let i = items.length - 1; i >= 0; i -= 1) {
    const item = items[i];
    if (item.status === "error") continue;
    const src = item.thumbnailUrl || (item.type === "image" ? item.url : "");
    if (src) return src;
  }
  return null;
}

/** The rows of the project list. */
export function projectRows(live: LiveSession, saved: readonly Session[], now: number): ProjectRow[] {
  const shots = live.items.length;
  const rows: ProjectRow[] = [
    {
      id: live.sessionId,
      title: sessionTitle({ name: live.sessionName, items: live.items }),
      detail: shots === 0 ? "Empty - start with a prompt" : `On the stage - ${shotCount(shots)}`,
      thumb: thumbOf(live.items),
      live: true,
      rendering: isRendering(live.items),
      shots,
    },
  ];
  for (const session of saved) {
    rows.push({
      id: session.id,
      title: sessionTitle(session),
      detail: `${shotCount(session.items.length)} - ${relativeAge(session.updatedAt, now)}`,
      thumb: thumbOf(session.items),
      live: false,
      rendering: isRendering(session.items),
      shots: session.items.length,
    });
  }
  return rows;
}
