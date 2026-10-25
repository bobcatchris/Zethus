// Prompt Lab — ZETHUS_DESIGN_SYSTEM.md §III (Session 3)
// Primary & negative prompt inputs with `(word:1.3)` token-weight chips and a
// 2x2 aspect-ratio selector matrix (16:9, 9:16, 1:1, 4:3). The header's
// bookmark button opens the Prompt Library (saved/searchable prompts).
import React, { useMemo, useState } from "react";
import { Ban, BookmarkPlus, Sparkles } from "lucide-react";
import { CollapsibleSection } from "@/components/common/CollapsibleSection";
import {
  TokenChip,
  parseWeightedPrompt,
  serializePrompt,
  clampTokenWeight,
} from "./TokenChip";
import { PromptLibraryModal } from "./PromptLibraryModal";

export interface AspectRatioOption {
  id: string;
  label: string;
  width: number;
  height: number;
  /** Miniature preview rectangle dimensions in px (max side 28). */
  shape: { w: number; h: number };
}

export const ASPECT_RATIOS: AspectRatioOption[] = [
  { id: "16:9", label: "Landscape", width: 1280, height: 720, shape: { w: 28, h: 16 } },
  { id: "9:16", label: "Portrait", width: 720, height: 1280, shape: { w: 16, h: 28 } },
  { id: "1:1", label: "Square", width: 1024, height: 1024, shape: { w: 22, h: 22 } },
  { id: "4:3", label: "Classic", width: 1024, height: 768, shape: { w: 26, h: 20 } },
];

export interface PromptLabProps {
  prompt?: string;
  negativePrompt?: string;
  /** Controlled aspect selection (e.g. "16:9"); omitted falls back to internal state. */
  aspectId?: string;
  onPromptChange?: (prompt: string) => void;
  onNegativePromptChange?: (negativePrompt: string) => void;
  onAspectChange?: (aspect: AspectRatioOption) => void;
  defaultOpen?: boolean;
}

/** Rough CLIP token estimate (~1.3 tokens per word) for the budget readout. */
function estimateTokens(text: string): number {
  const words = text.trim().split(/\s+/).filter(Boolean);
  return Math.ceil(words.length * 1.3);
}

export function PromptLab({
  prompt: promptProp,
  negativePrompt: negativePromptProp,
  aspectId: aspectIdProp,
  onPromptChange,
  onNegativePromptChange,
  onAspectChange,
  defaultOpen = true,
}: PromptLabProps) {
  const [internalPrompt, setInternalPrompt] = useState("");
  const [internalNegative, setInternalNegative] = useState("");
  const [internalAspectId, setInternalAspectId] = useState("16:9");
  const [libraryOpen, setLibraryOpen] = useState(false);

  const prompt = promptProp !== undefined ? promptProp : internalPrompt;
  const negativePrompt =
    negativePromptProp !== undefined ? negativePromptProp : internalNegative;
  const activeAspect =
    ASPECT_RATIOS.find((r) => r.id === (aspectIdProp ?? internalAspectId)) ??
    ASPECT_RATIOS[0];
  const width = activeAspect.width;
  const height = activeAspect.height;

  const parts = useMemo(() => parseWeightedPrompt(prompt), [prompt]);

  const setPrompt = (next: string) => {
    setInternalPrompt(next);
    onPromptChange?.(next);
  };

  const setNegative = (next: string) => {
    setInternalNegative(next);
    onNegativePromptChange?.(next);
  };

  /** Adjust the weighted token at `partIndex` (index within the flat parts array). */
  const handleChipWeight = (partIndex: number, weight: number) => {
    const next = parts.map((part, i) =>
      i === partIndex && part.kind === "token" ? { ...part, weight } : part,
    );
    setPrompt(serializePrompt(next));
  };

  const selectAspect = (aspect: AspectRatioOption) => {
    setInternalAspectId(aspect.id);
    onAspectChange?.(aspect);
  };

  /** Prompt Library: overwrite the lab with a saved entry. */
  const handleLibraryLoad = (
    savedPrompt: string,
    negative?: string,
    savedAspectId?: string,
  ) => {
    setPrompt(savedPrompt);
    if (negative !== undefined) setNegative(negative);
    if (savedAspectId) {
      const ratio = ASPECT_RATIOS.find((r) => r.id === savedAspectId);
      if (ratio) selectAspect(ratio);
    }
  };

  /** Prompt Library: append a saved entry to the current prompt text. */
  const handleLibraryAppend = (savedPrompt: string) => {
    const base = prompt.trim().replace(/[,;\s]+$/, "");
    setPrompt(base ? `${base}, ${savedPrompt}` : savedPrompt);
  };

  return (
    <CollapsibleSection
      id="prompt-lab"
      title="Prompt Lab"
      icon={<Sparkles className="w-3.5 h-3.5" />}
      defaultOpen={defaultOpen}
      badge={`${width}×${height}`}
    >
      <div className="space-y-3">
        {/* Primary Prompt */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
              Prompt
            </span>
            <div className="flex items-center gap-1.5">
              <span className="text-[10px] font-mono text-muted-foreground">
                ≈{estimateTokens(prompt)} tok
              </span>
              <button
                type="button"
                onClick={() => setLibraryOpen(true)}
                className="flex items-center gap-1 px-1.5 py-0.5 rounded text-muted-foreground hover:text-primary hover:bg-secondary transition-colors"
                title="Prompt Library — save, search and load prompts"
              >
                <BookmarkPlus className="w-3.5 h-3.5" />
                <span className="text-[10px] font-semibold uppercase tracking-wider">
                  Library
                </span>
              </button>
            </div>
          </div>
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Describe the shot… e.g. a lone astronaut walking through (neon rain:1.3), cinematic lighting"
            rows={4}
            className="w-full min-h-[88px] resize-y rounded-md border border-input bg-secondary px-2.5 py-2 text-xs text-foreground placeholder:text-muted-foreground/60 focus:outline-none focus:ring-1 focus:ring-ring focus:border-primary transition-colors"
          />
        </div>

        {/* Interactive token weight chips parsed from the prompt */}
        <div>
          <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
            Token Weights
          </span>
          <div className="flex flex-wrap items-center gap-1.5 mt-1.5 min-h-[26px]">
            {parts.length === 0 || parts.every((p) => p.kind === "text") ? (
              <span className="text-[10px] text-muted-foreground/70 font-mono">
                {prompt.trim()
                  ? "No weighted tokens — write (word:1.3) to create an adjustable chip"
                  : "Weighted tokens appear here as interactive chips"}
              </span>
            ) : (
              parts.map((part, i) =>
                part.kind === "text" ? (
                  <span
                    key={i}
                    className="text-[11px] text-muted-foreground/80 whitespace-pre-wrap"
                  >
                    {part.value}
                  </span>
                ) : (
                  <TokenChip
                    key={i}
                    word={part.word}
                    weight={part.weight}
                    onWeightChange={(w) => handleChipWeight(i, w)}
                    onReset={() => handleChipWeight(i, clampTokenWeight(1))}
                  />
                ),
              )
            )}
          </div>
        </div>

        {/* Negative Prompt */}
        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <Ban className="w-3 h-3 text-muted-foreground" />
            <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
              Negative Prompt
            </span>
          </div>
          <textarea
            value={negativePrompt}
            onChange={(e) => setNegative(e.target.value)}
            placeholder="blurry, watermark, low resolution, distorted hands…"
            rows={2}
            className="w-full min-h-[52px] resize-y rounded-md border border-input bg-secondary px-2.5 py-2 text-xs text-foreground placeholder:text-muted-foreground/60 focus:outline-none focus:ring-1 focus:ring-ring focus:border-primary transition-colors"
          />
        </div>

        {/* Aspect Ratio Matrix */}
        <div>
          <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
            Aspect Ratio
          </span>
          <div className="grid grid-cols-4 gap-1.5 mt-1.5">
            {ASPECT_RATIOS.map((aspect) => {
              const selected = aspect.id === activeAspect.id;
              return (
                <button
                  key={aspect.id}
                  type="button"
                  onClick={() => selectAspect(aspect)}
                  aria-pressed={selected}
                  className={`flex flex-col items-center gap-1 py-2 rounded-md border transition-colors ${
                    selected
                      ? "border-primary bg-primary/10 text-primary"
                      : "border-border bg-secondary/40 text-muted-foreground hover:border-primary/50 hover:text-foreground"
                  }`}
                >
                  <span
                    className={`rounded-[2px] border-[1.5px] border-current transition-opacity ${
                      selected ? "opacity-100" : "opacity-60"
                    }`}
                    style={{ width: aspect.shape.w, height: aspect.shape.h }}
                  />
                  <span className="text-[11px] font-semibold leading-none">
                    {aspect.id}
                  </span>
                  <span className="text-[9px] font-mono leading-none opacity-70">
                    {aspect.width}×{aspect.height}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      <PromptLibraryModal
        open={libraryOpen}
        onClose={() => setLibraryOpen(false)}
        currentPrompt={prompt}
        currentNegativePrompt={negativePrompt}
        currentAspectId={activeAspect.id}
        onLoad={handleLibraryLoad}
        onAppend={handleLibraryAppend}
      />
    </CollapsibleSection>
  );
}
