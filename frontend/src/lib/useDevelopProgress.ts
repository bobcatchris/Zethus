import { useState } from "react";
import {
  advanceDevelop,
  DEVELOP_IDLE,
  type DevelopSample,
  type DevelopState,
} from "./develop";

/**
 * How far the running render has developed, 0..1: the denoising steps of the job named by `jobKey`
 * (null when nothing renders), held at its high-water mark across loading, second passes and decoding.
 * The state moves while rendering, so the frame that carries a new step already shows it.
 */
export function useDevelopProgress(jobKey: string | null, sample: DevelopSample | null): number {
  const [state, setState] = useState<DevelopState>(DEVELOP_IDLE);
  const next = advanceDevelop(state, jobKey, sample);
  if (next !== state) setState(next);
  return next.progress;
}
