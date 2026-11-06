// Z-646 Continue Video surface (M458): the Animate deck's continue choice. Held in a store so the deck's panel and the
// run's dispatch read the same value; a source is one of none, an upload, a path (a reel clip's URL counts) or the last
// output. Not persisted: a continuation belongs to the run being prepared.
import { create } from "zustand";
import type { ContinuationChoice, ContinuationSource } from "@/lib/continuation";

interface ContinuationState extends ContinuationChoice {
  /** The uploaded file's name, shown beside the chooser. */
  uploadName: string | null;
  setSource: (source: ContinuationSource) => void;
  setUpload: (dataUrl: string, name: string) => void;
  setVideoPath: (path: string | null) => void;
  setTruncate: (truncate: number) => void;
  reset: () => void;
}

const EMPTY = { source: "none" as ContinuationSource, uploadData: null, uploadName: null, videoPath: null, truncate: 0 };

export const useContinuationStore = create<ContinuationState>()((set) => ({
  ...EMPTY,
  setSource: (source) => set({ source }),
  setUpload: (uploadData, uploadName) => set({ source: "upload", uploadData, uploadName }),
  setVideoPath: (videoPath) => set({ source: "path", videoPath }),
  setTruncate: (truncate) => set({ truncate: Number.isFinite(truncate) ? Math.trunc(truncate) : 0 }),
  reset: () => set({ ...EMPTY }),
}));
