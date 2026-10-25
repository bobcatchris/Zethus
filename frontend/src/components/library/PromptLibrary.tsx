import { useMemo } from "react";
import { BookOpen, Save, Search, X } from "lucide-react";
import { usePromptLibraryStore, LIBRARY_TAGS, selectFilteredPrompts } from "@/store/usePromptLibraryStore";
import { useCanvasStore } from "@/store/useCanvasStore";
import { PromptCard } from "@/components/library/PromptCard";
import { cn } from "@/lib/utils";

/**
 * Prompt Library modal — text search across titles and prompt bodies, tag
 * filter pills (All / Cinematic / Portrait / Landscape / Sci-Fi / Anime),
 * bookmarks, and one-click "Apply to Selection" that writes the prompt into
 * the selected canvas node.
 */

interface PromptLibraryProps {
  open: boolean;
  onClose: () => void;
}

export function PromptLibrary({ open, onClose }: PromptLibraryProps) {
  const savedPrompts = usePromptLibraryStore((s) => s.savedPrompts);
  const searchQuery = usePromptLibraryStore((s) => s.searchQuery);
  const activeTag = usePromptLibraryStore((s) => s.activeTag);
  const setSearchQuery = usePromptLibraryStore((s) => s.setSearchQuery);
  const setActiveTag = usePromptLibraryStore((s) => s.setActiveTag);
  const savePrompt = usePromptLibraryStore((s) => s.savePrompt);
  const deletePrompt = usePromptLibraryStore((s) => s.deletePrompt);
  const toggleBookmark = usePromptLibraryStore((s) => s.toggleBookmark);
  const loadPrompt = usePromptLibraryStore((s) => s.loadPrompt);

  const selectedNodeId = useCanvasStore((s) => s.selectedNodeId);
  const selectedNode = useCanvasStore((s) =>
    s.nodes.find((n) => n.id === s.selectedNodeId)
  );
  const updateNode = useCanvasStore((s) => s.updateNode);

  const filtered = useMemo(
    () => selectFilteredPrompts({ savedPrompts, searchQuery, activeTag }),
    [savedPrompts, searchQuery, activeTag]
  );

  if (!open) return null;

  const handleApply = (id: string) => {
    if (!selectedNodeId) return;
    const p = loadPrompt(id);
    if (!p) return;
    updateNode(selectedNodeId, {
      prompt: p.prompt,
      negativePrompt: p.negativePrompt,
      aspectRatio: p.aspectRatio,
      cameraMotion: p.cameraMotion,
    });
  };

  /** Persist the selected node's prompt as a new library entry. */
  const handleSaveFromSelection = () => {
    if (!selectedNode) return;
    savePrompt(
      selectedNode.title || "Untitled",
      selectedNode.prompt,
      selectedNode.negativePrompt,
      selectedNode.aspectRatio,
      [],
      selectedNode.cameraMotion
    );
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-6">
      {/* Scrim */}
      <div
        onClick={onClose}
        className="absolute inset-0 bg-black/50 backdrop-blur-[2px]"
      />

      {/* Panel */}
      <div className="relative flex h-[72vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-border bg-card/95 shadow-2xl backdrop-blur-xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-primary" />
            <span className="text-sm font-semibold text-foreground">
              Prompt Library
            </span>
            <span className="rounded border border-border bg-secondary px-1.5 py-0.5 font-mono text-[9px] text-muted-foreground">
              {filtered.length}/{savedPrompts.length}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={handleSaveFromSelection}
              disabled={!selectedNode}
              title={
                selectedNode
                  ? "Save the selected node's prompt to the library"
                  : "Select a canvas node first"
              }
              className={cn(
                "flex items-center gap-1.5 rounded-md border px-2 py-1 text-[10px] font-semibold transition-colors",
                selectedNode
                  ? "cursor-pointer border-border bg-secondary/60 text-muted-foreground hover:text-foreground"
                  : "cursor-not-allowed border-border bg-secondary/30 text-muted-foreground/40"
              )}
            >
              <Save className="h-3 w-3" />
              SAVE SELECTION
            </button>
            <button
              onClick={onClose}
              title="Close library"
              className="cursor-pointer rounded-md p-1.5 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Search + tag filters */}
        <div className="space-y-2.5 border-b border-border px-4 py-3">
          <div className="flex items-center gap-2 rounded-lg border border-border bg-secondary/40 px-2.5 py-1.5 focus-within:border-primary/50">
            <Search className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search titles and prompt descriptions..."
              className="w-full bg-transparent text-xs text-foreground outline-none placeholder:text-muted-foreground/60"
            />
            {searchQuery && (
              <button
                onClick={() => setSearchQuery("")}
                title="Clear search"
                className="cursor-pointer text-muted-foreground hover:text-foreground"
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {["All", ...LIBRARY_TAGS].map((tag) => (
              <button
                key={tag}
                onClick={() => setActiveTag(tag)}
                className={cn(
                  "cursor-pointer rounded-full border px-2.5 py-1 text-[10px] font-semibold transition-colors",
                  activeTag === tag
                    ? "border-primary/50 bg-primary/15 text-primary"
                    : "border-border bg-secondary/40 text-muted-foreground hover:text-foreground"
                )}
              >
                {tag}
              </button>
            ))}
          </div>
        </div>

        {/* Cards */}
        <div className="flex-1 overflow-y-auto p-4">
          {filtered.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center gap-2 text-center">
              <Search className="h-6 w-6 text-muted-foreground/40" />
              <p className="text-xs text-muted-foreground">
                No prompts match this search or tag.
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {filtered.map((p) => (
                <PromptCard
                  key={p.id}
                  prompt={p}
                  canApply={!!selectedNodeId}
                  isApplied={
                    !!selectedNode &&
                    selectedNode.prompt === p.prompt &&
                    p.prompt.length > 0
                  }
                  onApply={(prompt) => handleApply(prompt.id)}
                  onToggleBookmark={toggleBookmark}
                  onDelete={deletePrompt}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
