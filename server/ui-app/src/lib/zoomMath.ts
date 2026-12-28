export interface Point2D {
  x: number;
  y: number;
}

export interface RectSize {
  width: number;
  height: number;
}

export const MIN_ZOOM = 1;
export const MAX_ZOOM = 6;
export const DOUBLE_TAP_ZOOM = 2.5;

export function clampZoom(zoom: number, min = MIN_ZOOM, max = MAX_ZOOM): number {
  if (!Number.isFinite(zoom)) return min;
  return Math.max(min, Math.min(max, Number(zoom.toFixed(4))));
}

/**
 * Computes the rendered box size of an object-contain image inside a viewport.
 * Falls back to viewport dimensions when natural dimensions are unknown.
 */
export function computeFittedRect(
  viewport: RectSize,
  natural?: RectSize | null
): RectSize {
  if (viewport.width <= 0 || viewport.height <= 0) {
    return { width: 0, height: 0 };
  }
  if (!natural || natural.width <= 0 || natural.height <= 0) {
    return { width: viewport.width, height: viewport.height };
  }
  const vpRatio = viewport.width / viewport.height;
  const imgRatio = natural.width / natural.height;
  if (imgRatio > vpRatio) {
    return {
      width: viewport.width,
      height: viewport.width / imgRatio,
    };
  }
  return {
    width: viewport.height * imgRatio,
    height: viewport.height,
  };
}

/**
 * Clamps pan offsets so the zoomed media stays within the viewport without
 * revealing empty void past its rendered edges.
 */
export function clampPan(
  pan: Point2D,
  zoom: number,
  viewport: RectSize,
  content?: RectSize | null
): Point2D {
  if (zoom <= 1.001 || viewport.width <= 0 || viewport.height <= 0) {
    return { x: 0, y: 0 };
  }
  const base = content && content.width > 0 && content.height > 0 ? content : viewport;
  const maxX = Math.max(0, (base.width * zoom - viewport.width) / 2);
  const maxY = Math.max(0, (base.height * zoom - viewport.height) / 2);
  return {
    x: Math.max(-maxX, Math.min(maxX, pan.x)),
    y: Math.max(-maxY, Math.min(maxY, pan.y)),
  };
}

export interface FocalZoomParams {
  currentZoom: number;
  targetZoom: number;
  pan: Point2D;
  /** Pointer offset relative to the viewport center (clientX - centerX, clientY - centerY). */
  pointerOffset: Point2D;
  viewport: RectSize;
  content?: RectSize | null;
  minZoom?: number;
  maxZoom?: number;
}

/**
 * Zooms while keeping the pixel under `pointerOffset` stationary on screen,
 * then clamps pan cleanly against the viewport bounds.
 */
export function computeFocalZoom({
  currentZoom,
  targetZoom,
  pan,
  pointerOffset,
  viewport,
  content,
  minZoom = MIN_ZOOM,
  maxZoom = MAX_ZOOM,
}: FocalZoomParams): { zoom: number; pan: Point2D } {
  const safeCurrent = Math.max(0.01, currentZoom);
  const nextZoom = clampZoom(targetZoom, minZoom, maxZoom);
  if (nextZoom <= 1.001) {
    return { zoom: 1, pan: { x: 0, y: 0 } };
  }
  const ratio = nextZoom / safeCurrent;
  const rawPan: Point2D = {
    x: pointerOffset.x - (pointerOffset.x - pan.x) * ratio,
    y: pointerOffset.y - (pointerOffset.y - pan.y) * ratio,
  };
  return {
    zoom: nextZoom,
    pan: clampPan(rawPan, nextZoom, viewport, content),
  };
}

/**
 * Toggle helper for double-click / double-tap:
 * - At default zoom (<= 1.05x), zooms in to `doubleTapZoom` anchored at the tap point.
 * - When already zoomed (> 1.05x), smoothly resets back to 1x centered fit.
 */
export function computeDoubleTapZoom(params: {
  currentZoom: number;
  pan: Point2D;
  pointerOffset: Point2D;
  viewport: RectSize;
  content?: RectSize | null;
  doubleTapZoom?: number;
}): { zoom: number; pan: Point2D } {
  if (params.currentZoom > 1.05) {
    return { zoom: 1, pan: { x: 0, y: 0 } };
  }
  return computeFocalZoom({
    currentZoom: params.currentZoom,
    targetZoom: params.doubleTapZoom ?? DOUBLE_TAP_ZOOM,
    pan: params.pan,
    pointerOffset: params.pointerOffset,
    viewport: params.viewport,
    content: params.content,
  });
}

/**
 * Computes next zoom scale from a wheel event's deltaY.
 * Handles both notched mouse wheels and smooth trackpad gestures.
 */
export function computeWheelNextZoom(
  currentZoom: number,
  deltaY: number,
  ctrlKey = false,
  minZoom = MIN_ZOOM,
  maxZoom = MAX_ZOOM
): number {
  if (!Number.isFinite(deltaY) || deltaY === 0) return currentZoom;
  // Trackpad pinch sets ctrlKey=true with fine deltas; mouse wheel typically uses larger discrete ticks
  const factor =
    ctrlKey || Math.abs(deltaY) < 40
      ? Math.exp(-deltaY * 0.0065)
      : deltaY < 0
        ? 1.22
        : 1 / 1.22;
  const candidate = currentZoom * factor;
  // Snap cleanly to 1x when scrolling back down near fit scale
  if (candidate < 1.04 && deltaY > 0) return 1;
  return clampZoom(candidate, minZoom, maxZoom);
}
