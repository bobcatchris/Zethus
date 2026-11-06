import { Fragment, useEffect, useRef } from "react";
import { Film, Image as ImageIcon, X } from "lucide-react";
import { useStudioStore, type StudioItem } from "@/store/useStudioStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import { CAMERA_MOTION_LABELS } from "@/types/canvas";
import { longestEdge, upscaleLabel } from "@/lib/upscaleChoice";
import { cn } from "@/lib/utils";
import { setItemDrag } from "@/lib/itemDrag";

/**
 * Session Timeline: the filmstrip rail docked along the bottom edge of the
 * Stage, under a hairline. Each shot is a 50px rounded thumbnail card joined
 * to its neighbors by hairline connectors; the shown shot carries an ink
 * ring. Clicking a thumbnail loads that shot full-size into the Stage (the
 * rail smooth-scrolls to keep the shown thumb revealed). Starting a new
 * session is not done here: "+ New" lives in the sidebar and the top bar.
 * A running shot dims behind its live progress edge and percentage.
 */
export function Timeline({ className }: { className?: string }) {
  const items = useStudioStore((s) => s.items);
  const activeItemId = useStudioStore((s) => s.activeItemId);
  const selectItem = useStudioStore((s) => s.selectItem);

  return (
    <div
      role="listbox"
      aria-label="Session timeline"
      aria-orientation="horizontal"
      className={cn("timeline", items.length === 0 && "empty-rail", className)}
    >
      {items.length === 0 ? (
        <span className="rail-hint">The shots of this project line up here.</span>
      ) : (
        <div className="track">
          {/* Session order is append order: oldest left, newest right. */}
          {items.map((item, index) => (
            <Fragment key={item.id}>
              {index > 0 && <span className="joint link" aria-hidden />}
              <TimelineFrame
                item={item}
                active={item.id === activeItemId}
                onSelect={() => selectItem(item.id)}
              />
            </Fragment>
          ))}
        </div>
      )}
    </div>
  );
}

function TimelineFrame({
  item,
  active,
  onSelect,
}: {
  item: StudioItem;
  active: boolean;
  onSelect: () => void;
}) {
  const removeItem = useStudioStore((s) => s.removeItem);
  // 0 when the Studio holds no step count of its own (Z-184): the frame's own total wins, and with neither the
  // rail shows no progress rather than a denominator no run promised
  const totalSteps = useSettingsStore((s) => s.steps) ?? 0;
  const buttonRef = useRef<HTMLButtonElement>(null);

  // Keep the shown thumb revealed inside the rail with a smooth glide.
  useEffect(() => {
    if (!active) return;
    buttonRef.current?.scrollIntoView({
      behavior: "smooth",
      inline: "nearest",
      block: "nearest",
    });
  }, [active]);

  // An enlargement names its factor, and the one that was made when the size limit cut it short.
  const source = useStudioStore((s) =>
    item.action === "upscale" ? s.items.find((i) => i.id === item.parentId) : undefined
  );
  const generating = item.status === "generating";
  const motionLabel =
    item.action === "upscale"
      ? upscaleLabel(
          item.scale,
          longestEdge(source),
          item.status === "completed" ? longestEdge(item) : undefined
        )
      : item.action === "inpaint"
        ? "Repainted"
        : item.cameraMotion
          ? CAMERA_MOTION_LABELS[item.cameraMotion as keyof typeof CAMERA_MOTION_LABELS]
          : null;
  const progressPct =
    generating && (item.totalSteps ?? totalSteps) > 0
      ? Math.min(100, ((item.step ?? 0) / (item.totalSteps ?? totalSteps)) * 100)
      : 0;
  const thumbSrc = item.thumbnailUrl || item.url;

  return (
    <div className={cn("frame", active && "sel", item.status === "error" && "error")}>
      <div className="frame-box">
        <button
          ref={buttonRef}
          type="button"
          role="option"
          aria-selected={active}
          onClick={onSelect}
          // Z-651: a finished stage thumbnail is a drag source; a control input reads it as a file would
          draggable={item.status === "completed" && Boolean(item.url)}
          onDragStart={(e) => {
            if (item.status !== "completed" || !item.url) return;
            setItemDrag(e.dataTransfer, { url: item.url, type: item.type === "video" ? "video" : "image", name: item.id });
          }}
          title={`${item.prompt || item.type} - ${item.status === "completed" ? "ready" : item.status}${motionLabel ? ` - ${motionLabel}` : ""}`}
          className="frame-img"
        >
          {/* Thumbnail media: stills show their image, videos show the first frame */}
          {thumbSrc ? (
            item.type === "video" ? (
              <video
                src={item.url || thumbSrc}
                muted
                playsInline
                preload="metadata"
                className="pointer-events-none"
              />
            ) : (
              <img
                src={thumbSrc}
                alt={item.prompt || item.type}
                draggable={false}
                className="pointer-events-none"
              />
            )
          ) : (
            <span className="relative flex items-center justify-center">
              {item.type === "video" ? (
                <Film className="size-4" />
              ) : (
                <ImageIcon className="size-4" />
              )}
            </span>
          )}

          {/* Running veil + progress edge + percentage */}
          {generating && (
            <>
              <span className="frame-veil" />
              <span className="frame-edge">
                <i style={{ width: `${progressPct}%` }} />
              </span>
              <span className="frame-pct">{Math.round(progressPct)}%</span>
            </>
          )}
        </button>

        {/* Remove — appears on hover, never steals the select click */}
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            removeItem(item.id);
          }}
          title="Remove from session"
          aria-label={`Remove ${item.prompt || item.type}`}
          className="frame-rm"
        >
          <X className="size-3" />
        </button>
      </div>
      <span className="frame-label">
        {item.type === "video" ? "Clip" : "Still"}
        {motionLabel ? ` - ${motionLabel}` : ""}
      </span>
    </div>
  );
}
