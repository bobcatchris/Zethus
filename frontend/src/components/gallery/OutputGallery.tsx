// Output Gallery modal — previously generated videos and stills.
//
// Lists every media file the gateway finds in the outputs directory
// (GET /api/v1/outputs), previews them inline (video tiles seek via HTTP
// Range on GET /api/v1/outputs/file/{name}), and offers the folder shortcut
// (POST /api/v1/outputs/open) plus per-file download.
import { useCallback, useEffect, useRef, useState } from "react";
import {
  CircleAlert,
  Download,
  Film,
  FolderOpen,
  Image as ImageIcon,
  Images,
  RefreshCw,
  X,
} from "lucide-react";
import { boundedFetch, CATALOGUE_TIMEOUT_MS, timeoutSentence } from "@/lib/boundedFetch";
import { setItemDrag } from "@/lib/itemDrag";
import { cn } from "@/lib/utils";

export interface OutputEntry {
  name: string;
  type: "video" | "image";
  size_mb: number;
  modified_at: string;
  url: string;
}

interface OutputsResponse {
  outputs: OutputEntry[];
  dir: string;
}

type FilterId = "all" | "video" | "image";

const FILTERS: { id: FilterId; label: string }[] = [
  { id: "all", label: "All" },
  { id: "video", label: "Videos" },
  { id: "image", label: "Images" },
];

function formatDate(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
}

function OutputTile({
  entry,
  selected,
  onSelect,
}: {
  entry: OutputEntry;
  selected: boolean;
  onSelect: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onSelect}
      // Z-651: a gallery tile is a drag source; a control input reads it as a file would
      draggable
      onDragStart={(e) => setItemDrag(e.dataTransfer, { url: entry.url, type: entry.type === "video" ? "video" : "image", name: entry.name })}
      title={entry.name}
      className={cn(
        "group relative aspect-video cursor-pointer overflow-hidden rounded-lg border bg-[var(--canvas-matte)] transition-colors",
        selected ? "border-telemetry-cyan" : "border-border hover:border-primary/50"
      )}
    >
      {entry.type === "video" ? (
        <video
          src={entry.url}
          preload="metadata"
          muted
          playsInline
          className="h-full w-full object-cover"
        />
      ) : (
        <img
          src={entry.url}
          alt={entry.name}
          loading="lazy"
          draggable={false}
          className="h-full w-full object-cover"
        />
      )}
      <span className="absolute left-1.5 top-1.5 flex items-center gap-1 rounded bg-black/60 px-1.5 py-0.5 font-mono text-[9px] text-white/80 backdrop-blur-sm">
        {entry.type === "video" ? (
          <Film className="h-2.5 w-2.5" />
        ) : (
          <ImageIcon className="h-2.5 w-2.5" />
        )}
        {entry.size_mb >= 1 ? `${entry.size_mb.toFixed(1)} MB` : `${Math.round(entry.size_mb * 1024)} KB`}
      </span>
    </button>
  );
}

interface OutputGalleryProps {
  open: boolean;
  onClose: () => void;
}

export function OutputGallery({ open, onClose }: OutputGalleryProps) {
  const [entries, setEntries] = useState<OutputEntry[]>([]);
  const [dir, setDir] = useState<string | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<FilterId>("all");
  const [selected, setSelected] = useState<OutputEntry | null>(null);

  const load = useCallback(async () => {
    // Bounded (Z-300): this is a directory listing of the outputs store - the catalogue's own size class - and the
    // gallery is already in its loading state when the answer is due. Unbounded, a gateway that accepts and never
    // answers left the grid empty with no sentence and a RETRY that never rendered.
    setStatus("loading");
    setError(null);
    const read = await boundedFetch("/api/v1/outputs", {}, CATALOGUE_TIMEOUT_MS);
    if (read.kind === "timeout") {
      setStatus("error");
      setError(timeoutSentence("The outputs list", read.afterMs));
      return;
    }
    if (read.kind === "unreachable") {
      setStatus("error");
      setError(`Gateway unreachable — ${read.reason}`);
      return;
    }
    try {
      if (!read.res.ok) throw new Error(`the gateway answered ${read.res.status}`);
      const data = (await read.res.json()) as OutputsResponse;
      setEntries(Array.isArray(data.outputs) ? data.outputs : []);
      setDir(typeof data.dir === "string" ? data.dir : null);
      setStatus("ready");
    } catch (err) {
      setStatus("error");
      setError(err instanceof Error ? err.message : "failed to reach the gateway");
    }
  }, []);

  // Fetch each time the gallery opens so finished renders appear immediately.
  useEffect(() => {
    if (open) void load();
  }, [open, load]);

  // A modal window: it takes the keyboard while open (Escape closes it) and hands focus back to whatever
  // opened it. `onClose` is read through a ref so a parent that passes a new function every render does not
  // restart this.
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    panelRef.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      e.preventDefault();
      closeRef.current();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      if (opener !== null && opener.isConnected) opener.focus({ preventScroll: true });
    };
  }, [open]);

  if (!open) return null;

  const filtered =
    filter === "all" ? entries : entries.filter((e) => e.type === filter);

  const handleOpenFolder = async () => {
    try {
      await fetch("/api/v1/outputs/open", { method: "POST" });
    } catch (err) {
      console.info("[zethus] open-folder deferred — gateway unreachable:", err);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-6">
      {/* Scrim */}
      <div onClick={onClose} className="absolute inset-0 bg-black/50 backdrop-blur-[2px]" />

      {/* Panel */}
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label="All media"
        tabIndex={-1}
        className="relative flex h-[76vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-border bg-card/95 shadow-2xl outline-none backdrop-blur-xl"
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
          <div className="flex items-center gap-2">
            <Images className="h-4 w-4 text-primary" />
            <span className="text-sm font-semibold text-foreground">All media</span>
            <span className="rounded border border-border bg-secondary px-1.5 py-0.5 font-mono text-[9px] text-muted-foreground">
              {filtered.length}/{entries.length}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void handleOpenFolder()}
              title={dir ? `Open ${dir}` : "Open the outputs directory"}
              className="flex cursor-pointer items-center gap-1.5 rounded-md border border-border bg-secondary/60 px-2 py-1 text-[10px] font-semibold text-muted-foreground transition-colors hover:text-foreground"
            >
              <FolderOpen className="h-3 w-3" />
              OPEN FOLDER
            </button>
            <button
              type="button"
              onClick={() => void load()}
              title="Rescan outputs directory"
              className="cursor-pointer rounded-md p-1.5 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
            >
              <RefreshCw className={cn("h-3.5 w-3.5", status === "loading" && "animate-spin")} />
            </button>
            <button
              type="button"
              onClick={onClose}
              title="Close gallery"
              className="cursor-pointer rounded-md p-1.5 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Filter pills */}
        <div className="flex items-center gap-1.5 border-b border-border px-4 py-2.5">
          {FILTERS.map((f) => (
            <button
              key={f.id}
              type="button"
              onClick={() => setFilter(f.id)}
              className={cn(
                "cursor-pointer rounded-full border px-2.5 py-1 text-[10px] font-semibold transition-colors",
                filter === f.id
                  ? "border-primary/50 bg-primary/15 text-primary"
                  : "border-border bg-secondary/40 text-muted-foreground hover:text-foreground"
              )}
            >
              {f.label}
            </button>
          ))}
          {dir && (
            <span className="ml-auto hidden truncate font-mono text-[9px] text-muted-foreground/60 lg:block">
              {dir}
            </span>
          )}
        </div>

        {/* Body: detail pane + grid */}
        <div className="flex min-h-0 flex-1">
          <div className="min-h-0 flex-1 overflow-y-auto p-4">
            {status === "error" ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 text-center">
                <CircleAlert className="h-6 w-6 text-telemetry-amber" />
                <p className="text-xs text-muted-foreground">{error}</p>
                <button
                  type="button"
                  onClick={() => void load()}
                  className="cursor-pointer rounded border border-border bg-secondary px-2 py-1 text-[10px] font-semibold text-muted-foreground transition-colors hover:text-foreground"
                >
                  RETRY
                </button>
              </div>
            ) : status === "loading" && entries.length === 0 ? (
              <div className="flex h-full items-center justify-center gap-2">
                <RefreshCw className="h-4 w-4 animate-spin text-muted-foreground" />
                <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                  Scanning outputs
                </span>
              </div>
            ) : filtered.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 text-center">
                <Images className="h-6 w-6 text-muted-foreground/40" />
                <p className="text-xs text-muted-foreground">
                  {entries.length === 0
                    ? "No outputs yet — finished renders land here automatically."
                    : "No outputs match this filter."}
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                {filtered.map((entry) => (
                  <OutputTile
                    key={entry.name}
                    entry={entry}
                    selected={selected?.name === entry.name}
                    onSelect={() =>
                      setSelected((prev) => (prev?.name === entry.name ? null : entry))
                    }
                  />
                ))}
              </div>
            )}
          </div>

          {/* Detail pane */}
          {selected && (
            <div className="flex w-72 min-w-0 flex-col border-l border-border">
              <div className="flex min-h-0 flex-1 items-center justify-center bg-[var(--canvas-matte)] p-2">
                {selected.type === "video" ? (
                  <video
                    key={selected.name}
                    src={selected.url}
                    controls
                    autoPlay
                    loop
                    muted
                    playsInline
                    className="max-h-full max-w-full"
                  />
                ) : (
                  <img
                    key={selected.name}
                    src={selected.url}
                    alt={selected.name}
                    className="max-h-full max-w-full object-contain"
                  />
                )}
              </div>
              <div className="space-y-1.5 border-t border-border p-3">
                <p className="break-all font-mono text-[11px] text-foreground">
                  {selected.name}
                </p>
                <div className="flex items-center justify-between font-mono text-[9px] text-muted-foreground">
                  <span>{formatDate(selected.modified_at)}</span>
                  <span>
                    {selected.type === "video" ? "VIDEO" : "IMAGE"} ·{" "}
                    {selected.size_mb >= 1
                      ? `${selected.size_mb.toFixed(1)} MB`
                      : `${Math.round(selected.size_mb * 1024)} KB`}
                  </span>
                </div>
                <a
                  href={selected.url}
                  download={selected.name}
                  className="flex items-center justify-center gap-1.5 rounded-md border border-border bg-secondary/60 px-2 py-1.5 text-[10px] font-semibold text-muted-foreground transition-colors hover:text-foreground"
                >
                  <Download className="h-3 w-3" />
                  DOWNLOAD
                </a>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
