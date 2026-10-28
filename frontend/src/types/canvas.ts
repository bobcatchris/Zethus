// Stage & Timeline Data Contract for Project Zethus
// Reference: S:\Zethus\ZETHUS_DESIGN_SYSTEM.md

export type MediaType = 'image' | 'video';
export type ShotStatus = 'idle' | 'generating' | 'completed' | 'error';
/**
 * The Director's camera palette (Z-028): the moves a still can be animated with. The ids travel on the wire
 * (`camera_motion` in POST /api/v1/generate) and are persisted with the composer's other choices, so they are
 * stable strings, not labels.
 */
export type CameraMotion =
  | 'static'
  | 'pan_left'
  | 'pan_right'
  | 'tilt_up'
  | 'tilt_down'
  | 'zoom_in'
  | 'zoom_out'
  | 'roll_cw'
  | 'roll_ccw'
  | 'orbit_left'
  | 'orbit_right';

export type AspectRatioPreset = '16:9' | '9:16' | '1:1' | '4:3' | '2.39:1';

export interface AspectRatioConfig {
  label: AspectRatioPreset;
  width: number;
  height: number;
  description: string;
}

export const ASPECT_RATIO_PRESETS: AspectRatioConfig[] = [
  { label: '16:9', width: 832, height: 480, description: 'Landscape Cinema' },
  { label: '9:16', width: 480, height: 832, description: 'Portrait Mobile' },
  { label: '1:1', width: 640, height: 640, description: 'Square Focus' },
  { label: '4:3', width: 768, height: 576, description: 'Classic Film' },
  { label: '2.39:1', width: 832, height: 352, description: 'Anamorphic Scope' },
];

/** Compact badge label for a camera motion, e.g. zoom_in -> "Push In". */
export const CAMERA_MOTION_LABELS: Record<CameraMotion, string> = {
  static: 'Static',
  pan_left: 'Pan Left',
  pan_right: 'Pan Right',
  tilt_up: 'Tilt Up',
  tilt_down: 'Tilt Down',
  zoom_in: 'Push In',
  zoom_out: 'Pull Out',
  roll_cw: 'Roll CW',
  roll_ccw: 'Roll CCW',
  orbit_left: 'Orbit Left',
  orbit_right: 'Orbit Right',
};

/** The palette in the order the chips show it. */
export const CAMERA_MOTIONS: CameraMotion[] = [
  'static',
  'pan_left',
  'pan_right',
  'tilt_up',
  'tilt_down',
  'zoom_in',
  'zoom_out',
  'roll_cw',
  'roll_ccw',
  'orbit_left',
  'orbit_right',
];

/**
 * A session shot: one image or video item in the version timeline. Shots are
 * ordered by `createdAt`; `activeShotId` in the session store decides which
 * one the hero Stage shows full-size. `sourceShotId` records lineage (the
 * still a video was animated from, the shot an upscale derives from).
 */
export interface Shot {
  id: string;
  type: MediaType;
  title: string;
  status: ShotStatus;
  progressPct: number;
  currentStep: number;
  totalSteps: number;
  stepTimeS: number;
  mediaUrl?: string;
  previewUrl?: string; // Live 10 fps latent stream poster / start frame
  audioUrl?: string;
  prompt: string;
  negativePrompt?: string;
  seed: number;
  aspectRatio: AspectRatioPreset;
  resolution: { width: number; height: number };
  modelId: string;
  cameraMotion?: CameraMotion;
  sourceShotId?: string; // Reference image parent
  /** Inpaint mask painted in the mask editor: white = repaint, black = keep, grey where the brush was soft. */
  inpaintMaskUrl?: string;
  createdAt: number;
}

export interface SavedPrompt {
  id: string;
  title: string;
  prompt: string;
  negativePrompt?: string;
  tags: string[];
  isBookmarked: boolean;
  aspectRatio: AspectRatioPreset;
  cameraMotion?: CameraMotion;
  createdAt: number;
}
