import { clampOutpaintValue, type OutpaintMargins, type OutpaintPreview } from "@/lib/conditioning";
import { cn } from "@/lib/utils";
import { useRackStore } from "@/store/useRackStore";

interface SpatialOutpaintPanelProps {
  sourceSize: [number, number] | null;
  preview: OutpaintPreview | null;
}

export function SpatialOutpaintPanel({ sourceSize, preview }: SpatialOutpaintPanelProps) {
  const outpaintEnabled = useRackStore((s) => s.outpaintEnabled);
  const outpaintFitAspect = useRackStore((s) => s.outpaintFitAspect);
  const outpaintMargins = useRackStore((s) => s.outpaintMargins);
  const setOutpaintEnabled = useRackStore((s) => s.setOutpaintEnabled);
  const setOutpaintFitAspect = useRackStore((s) => s.setOutpaintFitAspect);
  const setOutpaintMargins = useRackStore((s) => s.setOutpaintMargins);

  const updateMargin = (index: 0 | 1 | 2 | 3, rawValue: string) => {
    const parsed = rawValue === "" ? 0 : Number(rawValue);
    const next: OutpaintMargins = [...outpaintMargins] as OutpaintMargins;
    next[index] = clampOutpaintValue(parsed);
    setOutpaintMargins(next);
  };

  return (
    <div className="outpaint-panel" data-outpaint-panel>
      <div className="outpaint-head">
        <span className="outpaint-title">Spatial outpainting</span>
        <span className="spacer" />
        <button
          type="button"
          role="switch"
          aria-checked={outpaintEnabled}
          data-outpaint-toggle
          onClick={() => setOutpaintEnabled(!outpaintEnabled)}
          className={cn("tool sm", outpaintEnabled && "on")}
          title="Expand canvas outward around the reference image/clip instead of resizing to fit"
        >
          {outpaintEnabled ? "Enabled" : "Disabled"}
        </button>
      </div>

      {outpaintEnabled && (
        <>
          <div className="chips" role="radiogroup" aria-label="Outpaint mode">
            <button
              type="button"
              role="radio"
              aria-checked={outpaintFitAspect}
              onClick={() => setOutpaintFitAspect(true)}
              className={cn("tool sm", outpaintFitAspect && "on")}
              title="Expand canvas outward to match the selected aspect ratio"
            >
              Fit to Aspect
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={!outpaintFitAspect}
              onClick={() => setOutpaintFitAspect(false)}
              className={cn("tool sm", !outpaintFitAspect && "on")}
              title="Expand each side by exact percentages (0-200%)"
            >
              Manual (%)
            </button>
            <button
              type="button"
              className="tool sm"
              onClick={() => setOutpaintMargins([0, 0, 0, 0])}
              title="Reset outpaint margins to 0"
            >
              Reset
            </button>
            <button
              type="button"
              className="tool sm"
              onClick={() => {
                setOutpaintFitAspect(false);
                setOutpaintMargins([0, 0, 25, 25]);
              }}
              title="Expand left and right sides by 25%"
            >
              +25% Sides
            </button>
            <button
              type="button"
              className="tool sm"
              onClick={() => {
                setOutpaintFitAspect(false);
                setOutpaintMargins([25, 25, 25, 25]);
              }}
              title="Expand all four edges by 25%"
            >
              +25% All
            </button>
          </div>

          <div className="outpaint-grid">
            <label className="outpaint-cell">
              <span>Top</span>
              <input
                type="number"
                min={0}
                max={200}
                step={5}
                value={outpaintMargins[0]}
                onChange={(e) => updateMargin(0, e.target.value)}
                aria-label="Outpaint top (%)"
                className="outpaint-input"
              />
            </label>
            <label className="outpaint-cell">
              <span>Bottom</span>
              <input
                type="number"
                min={0}
                max={200}
                step={5}
                value={outpaintMargins[1]}
                onChange={(e) => updateMargin(1, e.target.value)}
                aria-label="Outpaint bottom (%)"
                className="outpaint-input"
              />
            </label>
            <label className="outpaint-cell">
              <span>Left</span>
              <input
                type="number"
                min={0}
                max={200}
                step={5}
                value={outpaintMargins[2]}
                onChange={(e) => updateMargin(2, e.target.value)}
                aria-label="Outpaint left (%)"
                className="outpaint-input"
              />
            </label>
            <label className="outpaint-cell">
              <span>Right</span>
              <input
                type="number"
                min={0}
                max={200}
                step={5}
                value={outpaintMargins[3]}
                onChange={(e) => updateMargin(3, e.target.value)}
                aria-label="Outpaint right (%)"
                className="outpaint-input"
              />
            </label>
          </div>
        </>
      )}

      {preview && sourceSize && (
        <p className="outpaint-readout" data-outpaint-readout>
          {preview.applied
            ? `${sourceSize[0]}×${sourceSize[1]} → ${preview.outputWidth}×${preview.outputHeight} (inner ${preview.innerWidth}×${preview.innerHeight} @ ${preview.left}, ${preview.top})`
            : `${sourceSize[0]}×${sourceSize[1]} · ${preview.reason ?? "No expansion"} (${preview.outputWidth}×${preview.outputHeight})`}
        </p>
      )}
    </div>
  );
}
