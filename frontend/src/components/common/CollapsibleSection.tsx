// Universal hide/collapse container — ZETHUS_DESIGN_SYSTEM.md §II.1
// Every preview panel, parameter deck, and control/reference image section wraps
// in this container: 36px folded header bar, 24x24 thumbnail pip, dual
// Chevron/Eye controls, and a pure CSS grid-rows 0fr -> 1fr spring animation.
import React, { useState } from "react";
import { ChevronDown, ChevronRight, Eye, EyeOff } from "lucide-react";

export interface CollapsibleSectionProps {
  id: string;
  title: string;
  icon?: React.ReactNode;
  badge?: string;
  thumbnailUrl?: string;
  isCollapsible?: boolean;
  defaultOpen?: boolean;
  // Initial state of the Eye/EyeOff mute toggle. Muting excludes the section's
  // conditioning from generation without unloading its content.
  defaultVisible?: boolean;
  onVisibilityChange?: (visible: boolean) => void;
  children: React.ReactNode;
  actions?: React.ReactNode;
}

export function CollapsibleSection({
  id,
  title,
  icon,
  badge,
  thumbnailUrl,
  isCollapsible = true,
  defaultOpen = true,
  defaultVisible = true,
  onVisibilityChange,
  children,
  actions,
}: CollapsibleSectionProps) {
  const [isOpen, setIsOpen] = useState(defaultOpen);
  const [isVisible, setIsVisible] = useState(defaultVisible);

  const toggleOpen = () => {
    if (!isCollapsible) return;
    setIsOpen((prev) => !prev);
  };

  const toggleVisibility = (e: React.MouseEvent) => {
    e.stopPropagation();
    const next = !isVisible;
    setIsVisible(next);
    onVisibilityChange?.(next);
  };

  const handleHeaderKeyDown = (e: React.KeyboardEvent) => {
    if (!isCollapsible) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggleOpen();
    }
  };

  return (
    <div
      data-section-id={id}
      className="rounded-lg border border-border bg-card/80 backdrop-blur-sm transition-all overflow-hidden mb-3"
    >
      {/* 36px Compact Header Bar */}
      <div
        role="button"
        tabIndex={isCollapsible ? 0 : -1}
        aria-expanded={isCollapsible ? isOpen : undefined}
        aria-controls={`${id}-body`}
        onClick={toggleOpen}
        onKeyDown={handleHeaderKeyDown}
        className={`flex h-9 items-center justify-between px-3 select-none ${
          isCollapsible ? "cursor-pointer hover:bg-secondary/50" : ""
        } transition-colors ${isOpen ? "border-b border-border/60" : ""}`}
      >
        <div className="flex items-center gap-2.5 min-w-0">
          {isCollapsible && (
            <span className="text-muted-foreground hover:text-foreground transition-transform flex-shrink-0">
              {isOpen ? (
                <ChevronDown className="w-4 h-4" />
              ) : (
                <ChevronRight className="w-4 h-4" />
              )}
            </span>
          )}
          {icon && <span className="text-primary flex-shrink-0">{icon}</span>}
          <span
            className={`text-xs font-semibold uppercase tracking-wider truncate transition-opacity ${
              isVisible ? "text-foreground" : "text-muted-foreground/60 line-through"
            }`}
          >
            {title}
          </span>

          {/* Miniature 24x24 Thumbnail Pip: only while folded, when content is loaded */}
          {!isOpen && thumbnailUrl && (
            <img
              src={thumbnailUrl}
              alt=""
              className={`w-6 h-6 rounded object-cover border border-border/80 shadow-xs flex-shrink-0 ${
                isVisible ? "" : "grayscale opacity-50"
              }`}
            />
          )}

          {badge && (
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-secondary text-muted-foreground border border-border/50 whitespace-nowrap">
              {badge}
            </span>
          )}
        </div>

        <div
          className="flex items-center gap-1.5 flex-shrink-0"
          onClick={(e) => e.stopPropagation()}
        >
          {actions}
          <button
            type="button"
            onClick={toggleVisibility}
            aria-pressed={!isVisible}
            className="p-1 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
            title={isVisible ? "Mute / Hide Preview" : "Unmute / Show Preview"}
          >
            {isVisible ? (
              <Eye className="w-3.5 h-3.5" />
            ) : (
              <EyeOff className="w-3.5 h-3.5 text-destructive" />
            )}
          </button>
        </div>
      </div>

      {/* Accordion Body: pure CSS grid spring (grid-template-rows 0fr -> 1fr),
          no JS layout reflows. Muting collapses the body as well so the muted
          section folds out of the way. */}
      <div
        id={`${id}-body`}
        className={`grid transition-[grid-template-rows] ${
          isOpen && isVisible ? "grid-rows-[1fr]" : "grid-rows-[0fr]"
        }`}
        style={{
          transitionDuration: "250ms",
          transitionTimingFunction: "cubic-bezier(0.16, 1, 0.3, 1)",
        }}
      >
        <div className="overflow-hidden">
          <div className="p-3">{children}</div>
        </div>
      </div>
    </div>
  );
}
