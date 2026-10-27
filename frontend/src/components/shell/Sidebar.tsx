// Left sidebar: the brand and its collapse button, the "New project" button, the project list (the session on
// the stage first, then the saved ones: open, rename, delete), the All Media link and the hardware card.
// Docked in a 240 px column on a window of 1200 px or more (a toggle button and Ctrl+B fold it); on a narrower
// window it is a drawer over the stage that opens from the top bar's button.
import { useEffect, useMemo, useRef, useState } from "react";
import { Aperture, Check, Clapperboard, Images, PanelLeftClose, Pencil, Plus, Trash2 } from "lucide-react";
import { HardwareDock } from "@/components/hud/HardwareDock";
import { projectRows, type ProjectRow } from "@/lib/projectList";
import { NAME_MAX } from "@/lib/sessions";
import type { PanelState } from "@/lib/shellLayout";
import { useShellStore } from "@/store/useShellStore";
import { useStudioStore } from "@/store/useStudioStore";
import { cn } from "@/lib/utils";

/** How often the ages in the list ("5 min ago") are worked out again, in ms. */
const AGE_TICK_MS = 30_000;
/** How long the delete button waits for its second click, in ms. */
const CONFIRM_MS = 3500;

function useNow(everyMs: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), everyMs);
    return () => window.clearInterval(timer);
  }, [everyMs]);
  return now;
}

function ProjectItem({
  row,
  onOpen,
  onRename,
  onDelete,
}: {
  row: ProjectRow;
  onOpen: () => void;
  onRename: (name: string) => void;
  onDelete: () => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [confirming, setConfirming] = useState(false);
  const fieldRef = useRef<HTMLInputElement>(null);
  const mainRef = useRef<HTMLButtonElement>(null);
  // an edit ends once, whichever of Enter, Escape or a blur (which the field's removal may raise too) comes first
  const settled = useRef(false);
  const refocus = useRef(false);

  // the delete button asks twice; it forgets the first click after a moment
  useEffect(() => {
    if (!confirming) return;
    const timer = window.setTimeout(() => setConfirming(false), CONFIRM_MS);
    return () => window.clearTimeout(timer);
  }, [confirming]);

  useEffect(() => {
    if (editing) {
      fieldRef.current?.select();
    } else if (refocus.current) {
      // the keyboard user who finished the edit lands back on the row, not on the page
      refocus.current = false;
      mainRef.current?.focus();
    }
  }, [editing]);

  const finish = (save: boolean, keepFocus: boolean) => {
    if (settled.current) return;
    settled.current = true;
    refocus.current = keepFocus;
    setEditing(false);
    if (save) onRename(draft);
  };

  // an empty session on the stage has nothing to name or remove
  const hasTools = !row.live || row.shots > 0;

  return (
    <li className={cn("project", row.live && "on", confirming && "confirming")}>
      {editing ? (
        <input
          ref={fieldRef}
          value={draft}
          maxLength={NAME_MAX}
          aria-label="Project name"
          placeholder="Name this project"
          className="project-name"
          onChange={(e) => setDraft(e.target.value)}
          onBlur={() => finish(true, false)}
          onKeyDown={(e) => {
            if (e.key === "Enter") finish(true, true);
            if (e.key === "Escape") {
              // Escape closes the field, not a drawer the row may sit in
              e.preventDefault();
              finish(false, true);
            }
          }}
        />
      ) : (
        <button
          ref={mainRef}
          type="button"
          className="project-main"
          onClick={onOpen}
          aria-current={row.live ? "true" : undefined}
          title={row.live ? "The project on the stage" : `Open ${row.title}`}
        >
          <span className="project-thumb" aria-hidden="true">
            {row.thumb ? <img src={row.thumb} alt="" draggable={false} /> : <Clapperboard className="size-4" />}
          </span>
          <span className="project-text">
            <span className="project-title">{row.title}</span>
            <span className="project-detail">{row.detail}</span>
          </span>
          {row.rendering && <span className="project-busy" title="Rendering" aria-label="Rendering" />}
        </button>
      )}

      {hasTools && !editing && (
        <span className="project-tools">
          <button
            type="button"
            className="icon-btn sm"
            title="Rename"
            aria-label={`Rename ${row.title}`}
            onClick={() => {
              settled.current = false;
              setDraft(row.title === "New project" ? "" : row.title);
              setEditing(true);
            }}
          >
            <Pencil className="size-3.5" />
          </button>
          <button
            type="button"
            className={cn("icon-btn sm", confirming && "danger")}
            disabled={row.rendering}
            title={
              row.rendering
                ? "A shot is rendering: wait for it to finish"
                : confirming
                  ? "Click again to delete this project"
                  : "Delete this project (the files in All Media stay)"
            }
            aria-label={confirming ? `Confirm: delete ${row.title}` : `Delete ${row.title}`}
            onClick={() => {
              if (confirming) {
                setConfirming(false);
                onDelete();
              } else {
                setConfirming(true);
              }
            }}
          >
            {confirming ? <Check className="size-3.5" /> : <Trash2 className="size-3.5" />}
          </button>
        </span>
      )}
    </li>
  );
}

export function Sidebar({ state, dockable }: { state: PanelState; dockable: boolean }) {
  const sessionId = useStudioStore((s) => s.sessionId);
  const sessionName = useStudioStore((s) => s.sessionName);
  const sessionCreatedAt = useStudioStore((s) => s.sessionCreatedAt);
  const items = useStudioStore((s) => s.items);
  const activeItemId = useStudioStore((s) => s.activeItemId);
  const sessions = useStudioStore((s) => s.sessions);
  const newSession = useStudioStore((s) => s.newSession);
  const openSession = useStudioStore((s) => s.openSession);
  const renameSession = useStudioStore((s) => s.renameSession);
  const deleteSession = useStudioStore((s) => s.deleteSession);
  const close = useShellStore((s) => s.close);
  const closeDrawer = useShellStore((s) => s.closeDrawer);
  const setGalleryOpen = useShellStore((s) => s.setGalleryOpen);

  const now = useNow(AGE_TICK_MS);
  const rows = useMemo(
    () => projectRows({ sessionId, sessionName, sessionCreatedAt, items, activeItemId }, sessions, now),
    [sessionId, sessionName, sessionCreatedAt, items, activeItemId, sessions, now]
  );

  return (
    <aside
      className="sidebar"
      data-state={state}
      data-dockable={dockable}
      aria-label="Projects"
      inert={state === "hidden"}
    >
      <div className="side-inner">
        <div className="side-head">
          <span className="brand-mark" aria-hidden="true">
            <Aperture className="size-3.5" />
          </span>
          <span className="brand-name">
            ZETHUS<span className="brand-sub"> Studio</span>
          </span>
          <button
            type="button"
            className="icon-btn sm"
            onClick={() => close("sidebar")}
            title="Collapse the sidebar (Ctrl+B)"
            aria-label="Collapse the sidebar"
          >
            <PanelLeftClose className="size-4" />
          </button>
        </div>

        {/* the drawer closes first: a new project may open the inspector drawer in its place */}
        <button
          type="button"
          className="new-project"
          onClick={() => {
            closeDrawer();
            newSession();
          }}
          title="New project - save the shots on the stage and start a clean canvas"
        >
          <Plus className="size-4" aria-hidden="true" />
          New project
        </button>

        <div className="side-label">Projects</div>
        <ul className="project-list" aria-label="Projects">
          {rows.map((row) => (
            <ProjectItem
              key={row.id}
              row={row}
              onOpen={() => {
                closeDrawer();
                if (!row.live) openSession(row.id);
              }}
              onRename={(name) => renameSession(row.id, name)}
              onDelete={() => deleteSession(row.id)}
            />
          ))}
        </ul>
        {rows.length === 1 && rows[0].shots === 0 && (
          <p className="side-note">Projects you start appear here. The shots of each are saved in this browser.</p>
        )}

        <button
          type="button"
          className="side-link"
          onClick={() => {
            closeDrawer();
            setGalleryOpen(true);
          }}
        >
          <Images className="size-4" aria-hidden="true" />
          All media
        </button>

        <div className="side-foot">
          <HardwareDock />
        </div>
      </div>
    </aside>
  );
}
