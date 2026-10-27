/**
 * Where the studio puts its two side panels at a given window width. Pure, so the rules can be probed on their
 * own (tools/ops/probe_shell.mjs).
 *
 *   sidebar    projects, All Media, hardware     docked from 1200 px, a drawer over the stage below that
 *   inspector  prompt, model, format, generate   docked from 900 px, a drawer below that, a bottom sheet on a phone
 *
 * A docked panel follows what the user last chose (open or collapsed). A drawer is never remembered: it opens
 * on demand and is closed again by picking something, the scrim, Escape or a resize that makes room for it.
 */

export const SIDEBAR_WIDTH = 240;
export const INSPECTOR_WIDTH = 340;
/** Narrowest window the sidebar still docks in; below it the sidebar collapses and opens as a drawer. */
export const SIDEBAR_DOCK_MIN = 1200;
/** Narrowest window the inspector still docks in; below it the inspector becomes a drawer. */
export const INSPECTOR_DOCK_MIN = 900;
/** Widest window that counts as a phone: the inspector is a bottom sheet there. */
export const PHONE_MAX = 640;
/** Width assumed when the window cannot be measured (server render, a tool without a window). */
export const FALLBACK_WIDTH = 1440;

export type Panel = "sidebar" | "inspector";
/** `docked` takes a column of the grid, `drawer` floats over the stage, `hidden` is not on screen. */
export type PanelState = "docked" | "drawer" | "hidden";

export interface ShellInput {
  /** Window width in CSS pixels. */
  width: number;
  /** The user's choice for the docked sidebar. */
  sidebarOpen: boolean;
  /** The user's choice for the docked inspector. */
  inspectorOpen: boolean;
  /** The panel currently open as a drawer, if any. */
  drawer: Panel | null;
}

export interface ShellMode {
  sidebar: PanelState;
  inspector: PanelState;
  /** The window is a phone's width. */
  phone: boolean;
  /** The inspector is open as a bottom sheet (a drawer on a phone). */
  sheet: boolean;
}

function widthOf(width: number): number {
  return Number.isFinite(width) && width > 0 ? width : FALLBACK_WIDTH;
}

/** Can this panel take a column of the grid at this window width? */
export function canDock(panel: Panel, width: number): boolean {
  const w = widthOf(width);
  return w >= (panel === "sidebar" ? SIDEBAR_DOCK_MIN : INSPECTOR_DOCK_MIN);
}

/** How the two panels are shown for a window width, the user's choices and the open drawer. */
export function shellMode(input: ShellInput): ShellMode {
  const w = widthOf(input.width);
  const phone = w <= PHONE_MAX;
  const sidebar: PanelState = canDock("sidebar", w)
    ? input.sidebarOpen
      ? "docked"
      : "hidden"
    : input.drawer === "sidebar"
      ? "drawer"
      : "hidden";
  const inspector: PanelState = canDock("inspector", w)
    ? input.inspectorOpen
      ? "docked"
      : "hidden"
    : input.drawer === "inspector"
      ? "drawer"
      : "hidden";
  return { sidebar, inspector, phone, sheet: phone && inspector === "drawer" };
}

/** What the toggle of a panel does at this width: change the remembered choice, or open and close the drawer. */
export function toggleKind(panel: Panel, width: number): "dock" | "drawer" {
  return canDock(panel, width) ? "dock" : "drawer";
}

/** The drawer after the toggle of `panel` is pressed: it opens, closes if it was open, and replaces the other one. */
export function nextDrawer(current: Panel | null, panel: Panel): Panel | null {
  return current === panel ? null : panel;
}

/**
 * The drawer to keep after the window changed size: a drawer for a panel that now has room to dock is dropped
 * (it would be both a column and a drawer otherwise).
 */
export function drawerAfterResize(drawer: Panel | null, width: number): Panel | null {
  if (drawer === null) return null;
  return canDock(drawer, width) ? null : drawer;
}
