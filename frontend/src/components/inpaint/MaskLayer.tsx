// The inpaint mask on screen: the operation list drawn as SVG vector paths over the picture.
//
// The layer is a black field with white strokes (white = repaint). In "difference" view the whole svg is
// blended onto the picture with `mix-blend-mode: difference`: black leaves the picture alone, white inverts
// it, so the painted area is readable over any content and the strokes need no colour of their own. "Tint"
// view turns the same white into translucent cyan instead (a picture that is mid-grey where you paint gives
// a difference blend nothing to show). Everything is vector in picture pixels, so it stays crisp at any
// zoom; an eraser stroke is black, and Invert is a white rect in the `difference` blend inside an isolated
// group, which swaps black and white exactly as the exported mask does (`lib/maskRaster.ts`).
import { memo, useId, useMemo } from "react";
import { brushFeather, brushWidth, liveOps, strokePathData, type MaskOp, type StrokeOp } from "@/lib/maskOps";

export type MaskDisplay = "difference" | "tint";

/** A blur below this many picture px is not worth a filter. */
const MIN_BLUR = 0.05;

/** Studio cyan as the 0..1 channels of the tint filter. */
const TINT_RGB = [0.133, 0.827, 0.933] as const;

function blurKey(blur: number): string {
  return blur.toFixed(2).replace(".", "_");
}

/** One stroke as a path: white paints, black erases, width and softness from the brush it was made with. */
function StrokePath({ d, op, filterId }: { d: string; op: StrokeOp; filterId: string | undefined }) {
  return (
    <path
      d={d}
      fill="none"
      stroke={op.erase ? "#000" : "#fff"}
      strokeWidth={brushWidth(op.size, op.hardness)}
      strokeLinecap="round"
      strokeLinejoin="round"
      filter={filterId ? `url(#${filterId})` : undefined}
    />
  );
}

/** A finished operation. It never changes after it is committed, so it is drawn once. */
const OpNode = memo(function OpNode({ op, filterId }: { op: MaskOp; filterId: string | undefined }) {
  if (op.kind === "invert") {
    return <rect width="100%" height="100%" fill="#fff" style={{ mixBlendMode: "difference" }} />;
  }
  if (op.kind !== "stroke" || op.points.length === 0) return null;
  return <StrokePath d={strokePathData(op.points)} op={op} filterId={filterId} />;
});

interface MaskLayerProps {
  ops: readonly MaskOp[];
  /** The stroke being drawn. It grows in place, so `liveVersion` is what tells the layer to redraw it. */
  live: StrokeOp | null;
  liveVersion: number;
  /** The picture's size in px: the layer's coordinate system. */
  width: number;
  height: number;
  display: MaskDisplay;
}

export const MaskLayer = memo(function MaskLayer({ ops, live, liveVersion, width, height, display }: MaskLayerProps) {
  const uid = useId().replace(/:/g, "");
  const visible = useMemo(() => liveOps(ops), [ops]);
  // the live stroke's points array is appended to in place: the version is what says it has grown
  const livePath = useMemo(() => (live ? strokePathData(live.points) : ""), [live, liveVersion]);

  // one blur filter per distinct soft rim, shared by every stroke that uses it
  const blurs = useMemo(() => {
    const found = new Set<number>();
    for (const op of visible) {
      if (op.kind === "stroke") found.add(Number(brushFeather(op.size, op.hardness).toFixed(2)));
    }
    if (live) found.add(Number(brushFeather(live.size, live.hardness).toFixed(2)));
    return [...found].filter((blur) => blur >= MIN_BLUR);
  }, [visible, live]);

  const filterFor = (op: StrokeOp): string | undefined => {
    const blur = Number(brushFeather(op.size, op.hardness).toFixed(2));
    return blur >= MIN_BLUR ? `${uid}-b${blurKey(blur)}` : undefined;
  };

  const tint = display === "tint";
  return (
    <svg
      className="mask-svg"
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      aria-hidden="true"
      data-display={display}
      style={{ mixBlendMode: tint ? "normal" : "difference", opacity: tint ? 0.55 : 0.75 }}
    >
      <defs>
        {blurs.map((blur) => (
          <filter
            key={blur}
            id={`${uid}-b${blurKey(blur)}`}
            filterUnits="userSpaceOnUse"
            x={0}
            y={0}
            width={width}
            height={height}
          >
            <feGaussianBlur stdDeviation={blur} />
          </filter>
        ))}
        <filter
          id={`${uid}-tint`}
          filterUnits="userSpaceOnUse"
          x={0}
          y={0}
          width={width}
          height={height}
          colorInterpolationFilters="sRGB"
        >
          {/* the white of the mask becomes the alpha of a cyan fill */}
          <feColorMatrix
            type="matrix"
            values={`0 0 0 0 ${TINT_RGB[0]}  0 0 0 0 ${TINT_RGB[1]}  0 0 0 0 ${TINT_RGB[2]}  1 0 0 0 0`}
          />
        </filter>
      </defs>
      <g filter={tint ? `url(#${uid}-tint)` : undefined}>
        <g style={{ isolation: "isolate" }}>
          <rect width="100%" height="100%" fill="#000" />
          {visible.map((op, i) => (
            <OpNode key={i} op={op} filterId={op.kind === "stroke" ? filterFor(op) : undefined} />
          ))}
          {live && live.points.length > 0 && <StrokePath d={livePath} op={live} filterId={filterFor(live)} />}
        </g>
      </g>
    </svg>
  );
});
