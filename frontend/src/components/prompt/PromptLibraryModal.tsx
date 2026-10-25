// Prompt Library modal — bookmarked prompt manager.
// Opened from PromptLab's BookmarkPlus button: search, category filter,
// save the current prompt, and load/append saved entries back into the lab.
import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  BookmarkPlus,
  Download,
  Library,
  Plus,
  Search,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { usePromptStore } from "@/store/usePromptStore";

export const PROMPT_CATEGORIES = [
  "Cinematic",
  "Character",
  "Landscape",
  "Sci-Fi",
] as const;

const FILTERS = ["All", ...PROMPT_CATEGORIES] as const;

function formatDate(createdAt: number): string {
  return new Date(createdAt).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

export interface PromptLibraryModalProps {
  open: boolean;
  onClose: () => void;
  currentPrompt: string;
  currentNegativePrompt: string;
  currentAspectId?: string;
  /** Overwrite the active prompt (and negative/aspect when present). */
  onLoad: (prompt: string, negative?: string, aspectId?: string) => void;
  /** Append the saved prompt to the active prompt text. */
  onAppend: (prompt: string) => void;
}

export function PromptLibraryModal({
  open,
  onClose,
  currentPrompt,
  currentNegativePrompt,
  currentAspectId,
  onLoad,
  onAppend,
}: PromptLibraryModalProps) {
  const prompts = usePromptStore((s) => s.prompts);
  const savePrompt = usePromptStore((s) => s.savePrompt);
  const deletePrompt = usePromptStore((s) => s.deletePrompt);
  const importPrompts = usePromptStore((s) => s.importPrompts);
  const exportPrompts = usePromptStore((s) => s.exportPrompts);

  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>("All");
  const [title, setTitle] = useState("");
  const [newTags, setNewTags] = useState<string[]>([]);
  const [status, setStatus] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const statusTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const flash = (message: string) => {
    setStatus(message);
    if (statusTimer.current) clearTimeout(statusTimer.current);
    statusTimer.current = setTimeout(() => setStatus(null), 2600);
  };

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  useEffect(
    () => () => {
      if (statusTimer.current) clearTimeout(statusTimer.current);
    },
    [],
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return prompts.filter((p) => {
      if (filter !== "All" && !p.tags.includes(filter)) return false;
      if (!q) return true;
      return (
        p.title.toLowerCase().includes(q) || p.prompt.toLowerCase().includes(q)
      );
    });
  }, [prompts, search, filter]);

  const canSave = open && title.trim() !== "" && currentPrompt.trim() !== "";

  const handleSave = () => {
    if (!canSave) return;
    savePrompt(title, currentPrompt, currentNegativePrompt, newTags, currentAspectId);
    setTitle("");
    setNewTags([]);
    flash("Saved to library");
  };

  const handleImportFile = async (file: File | null | undefined) => {
    if (!file) return;
    const text = await file.text();
    const result = importPrompts(text);
    if (result.error) flash(`Import failed: ${result.error}`);
    else flash(`Imported ${result.imported} prompt(s), skipped ${result.skipped}`);
  };

  const handleExport = () => {
    const blob = new Blob([exportPrompts()], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `zethus-prompts-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    flash(`Exported ${prompts.length} prompt(s)`);
  };

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Prompt Library"
    >
      {/* Scrim */}
      <div
        onClick={onClose}
        className="absolute inset-0 bg-black/50 backdrop-blur-[2px]"
      />

      <div className="relative w-full max-w-lg max-h-[82vh] flex flex-col rounded-lg border border-border bg-card shadow-2xl">
        {/* Header */}
        <div className="flex h-12 shrink-0 items-center justify-between gap-2 border-b border-border px-4">
          <div className="flex items-center gap-2 min-w-0">
            <Library className="w-4 h-4 text-primary shrink-0" />
            <span className="text-xs font-semibold uppercase tracking-wider text-foreground truncate">
              Prompt Library
            </span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-secondary text-muted-foreground border border-border/50">
              {prompts.length}
            </span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={handleExport}
              disabled={prompts.length === 0}
              className="p-1.5 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors disabled:opacity-40 disabled:pointer-events-none"
              title="Export library as JSON"
            >
              <Download className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="p-1.5 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
              title="Import prompts from JSON"
            >
              <Upload className="w-3.5 h-3.5" />
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/json,.json"
              className="hidden"
              onChange={(e) => {
                void handleImportFile(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
              title="Close (Esc)"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Save Current */}
        <div className="shrink-0 border-b border-border p-3 space-y-2">
          <div className="flex items-center gap-2">
            <BookmarkPlus className="w-3.5 h-3.5 text-primary shrink-0" />
            <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
              Save Current Prompt
            </span>
          </div>
          <div className="flex gap-2">
            <input
              autoFocus
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") handleSave();
              }}
              placeholder="Name this prompt…"
              aria-label="Prompt title"
              className="flex-1 min-w-0 rounded-md border border-input bg-secondary px-2.5 py-1.5 text-xs text-foreground placeholder:text-muted-foreground/60 focus:outline-none focus:ring-1 focus:ring-ring focus:border-primary transition-colors"
            />
            <button
              type="button"
              onClick={handleSave}
              disabled={!canSave}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-primary/50 bg-primary/10 text-primary text-xs font-medium transition-colors hover:bg-primary/20 disabled:opacity-40 disabled:pointer-events-none"
            >
              <Plus className="w-3.5 h-3.5" />
              Save
            </button>
          </div>
          <div className="flex flex-wrap gap-1">
            {PROMPT_CATEGORIES.map((category) => {
              const active = newTags.includes(category);
              return (
                <button
                  key={category}
                  type="button"
                  aria-pressed={active}
                  onClick={() =>
                    setNewTags((prev) =>
                      active ? prev.filter((t) => t !== category) : [...prev, category],
                    )
                  }
                  className={`px-2 py-0.5 rounded-full border text-[10px] font-mono transition-colors ${
                    active
                      ? "border-primary/60 bg-primary/10 text-primary"
                      : "border-border bg-secondary/40 text-muted-foreground hover:border-primary/40 hover:text-foreground"
                  }`}
                >
                  {category}
                </button>
              );
            })}
          </div>
        </div>

        {/* Search + category filters */}
        <div className="shrink-0 px-3 pt-3 space-y-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-muted-foreground pointer-events-none" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search title or prompt text…"
              aria-label="Search prompts"
              className="w-full rounded-md border border-input bg-secondary pl-8 pr-2.5 py-1.5 text-xs text-foreground placeholder:text-muted-foreground/60 focus:outline-none focus:ring-1 focus:ring-ring focus:border-primary transition-colors"
            />
          </div>
          <div className="flex flex-wrap gap-1">
            {FILTERS.map((f) => {
              const active = filter === f;
              return (
                <button
                  key={f}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setFilter(f)}
                  className={`px-2 py-0.5 rounded-full border text-[10px] font-mono transition-colors ${
                    active
                      ? "border-primary/60 bg-primary/10 text-primary"
                      : "border-border bg-secondary/40 text-muted-foreground hover:border-primary/40 hover:text-foreground"
                  }`}
                >
                  {f}
                </button>
              );
            })}
          </div>
        </div>

        {/* Saved cards */}
        <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-2">
          {filtered.length === 0 ? (
            <div className="pt-10 text-center">
              <Library className="w-8 h-8 mx-auto text-muted-foreground/40 mb-2" />
              <p className="text-xs text-foreground font-medium">
                {prompts.length === 0 ? "Library is empty" : "No matches"}
              </p>
              <p className="text-[10px] text-muted-foreground mt-1 font-mono">
                {prompts.length === 0
                  ? "Save the current prompt to bookmark it"
                  : "Adjust the search or category filter"}
              </p>
            </div>
          ) : (
            filtered.map((p) => (
              <div
                key={p.id}
                className="rounded-md border border-border bg-secondary/40 p-2.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="text-xs font-semibold text-foreground truncate">
                        {p.title}
                      </span>
                      {p.aspectRatio && (
                        <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-secondary text-muted-foreground border border-border/50">
                          {p.aspectRatio}
                        </span>
                      )}
                    </div>
                    <p className="text-[10px] text-muted-foreground mt-0.5 line-clamp-2 leading-relaxed">
                      {p.prompt}
                    </p>
                    <div className="flex items-center gap-1.5 mt-1.5 flex-wrap">
                      {p.tags.map((tag) => (
                        <span
                          key={tag}
                          className="text-[9px] font-mono px-1.5 py-0.5 rounded-full border border-border/60 bg-secondary/60 text-muted-foreground"
                        >
                          {tag}
                        </span>
                      ))}
                      <span className="text-[9px] font-mono text-muted-foreground/70 ml-auto">
                        {formatDate(p.createdAt)}
                      </span>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => deletePrompt(p.id)}
                    className="p-1 rounded text-muted-foreground hover:text-destructive hover:bg-secondary transition-colors shrink-0"
                    title="Delete prompt"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                <div className="flex gap-1.5 mt-2">
                  <button
                    type="button"
                    onClick={() => {
                      onLoad(p.prompt, p.negativePrompt, p.aspectRatio);
                      onClose();
                    }}
                    className="flex-1 py-1 rounded border border-primary/50 bg-primary/10 text-primary text-[11px] font-medium transition-colors hover:bg-primary/20"
                  >
                    Load
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onAppend(p.prompt);
                      onClose();
                    }}
                    className="flex-1 py-1 rounded border border-border bg-secondary/60 text-muted-foreground text-[11px] font-medium transition-colors hover:text-foreground hover:bg-secondary"
                  >
                    Append
                  </button>
                </div>
              </div>
            ))
          )}
        </div>

        {/* Status line */}
        <div className="shrink-0 border-t border-border px-3 py-2 h-8 flex items-center">
          <span className="text-[10px] font-mono text-muted-foreground truncate">
            {status ?? `${filtered.length} of ${prompts.length} shown`}
          </span>
        </div>
      </div>
    </div>
  );
}
