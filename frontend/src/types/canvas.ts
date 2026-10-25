// Spatial Canvas Data Contract for Project Zethus
// Reference: S:\Zethus\ZETHUS_DESIGN_SYSTEM.md

export type MediaType = 'image' | 'video';
export type NodeStatus = 'idle' | 'generating' | 'completed' | 'error';
export type CameraMotion =
  | 'static'
  | 'pan_left'
  | 'pan_right'
  | 'tilt_up'
  | 'tilt_down'
  | 'zoom_in'
  | 'zoom_out'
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

export interface CanvasNode {
  id: string;
  type: MediaType;
  x: number;
  y: number;
  width: number;
  height: number;
  title: string;
  status: NodeStatus;
  progressPct: number;
  currentStep: number;
  totalSteps: number;
  stepTimeS: number;
  mediaUrl?: string;
  previewUrl?: string; // Live 10 fps latent stream
  audioUrl?: string;
  prompt: string;
  negativePrompt?: string;
  seed: number;
  aspectRatio: AspectRatioPreset;
  resolution: { width: number; height: number };
  modelId: string;
  cameraMotion?: CameraMotion;
  sourceNodeId?: string; // Reference image parent
  /** Binary inpaint mask (white = repaint region) painted in the Mask Brush Editor. */
  inpaintMaskUrl?: string;
  createdAt: number;
}

export interface CanvasEdge {
  id: string;
  sourceNodeId: string;
  targetNodeId: string;
  cameraMotion: CameraMotion;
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
