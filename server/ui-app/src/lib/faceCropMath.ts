export interface FaceBox {
  /** Left coordinate in image pixels (derived from 478 MediaPipe face landmarks) */
  x: number;
  /** Top coordinate in image pixels */
  y: number;
  width: number;
  height: number;
  landmarkCount: number;
}

export interface CropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FaceCropOptions {
  /** Safe padding multiplier in percent (e.g. 30 = tight close-up, 55 = standard portrait, 90 = loose half-body). */
  marginPct: number;
  /** Optional locked width/height ratio (e.g. 1 for 1:1, 0.75 for 3:4). Pass null for free aspect. */
  aspectRatio: number | null;
}

export function clampCropRect(rect: CropRect, imgW: number, imgH: number, minSize = 32): CropRect {
  const safeMinW = Math.min(minSize, imgW);
  const safeMinH = Math.min(minSize, imgH);
  const w = Math.max(safeMinW, Math.min(imgW, Math.round(rect.width)));
  const h = Math.max(safeMinH, Math.min(imgH, Math.round(rect.height)));
  const x = Math.max(0, Math.min(imgW - w, Math.round(rect.x)));
  const y = Math.max(0, Math.min(imgH - h, Math.round(rect.y)));
  return { x, y, width: w, height: h };
}

/**
 * Computes a portrait-safe crop rectangle around a MediaPipe 478-point face bounding box.
 * Because MediaPipe FaceLandmarker landmarks cover eyebrows-to-chin (excluding hair crown,
 * ears, and neck/shoulders), this applies asymmetric padding with extra headroom on top.
 */
export function computeSafeFaceCropRect(
  face: FaceBox,
  imgW: number,
  imgH: number,
  options: FaceCropOptions
): CropRect {
  const safeImgW = Math.max(1, Math.round(imgW));
  const safeImgH = Math.max(1, Math.round(imgH));
  const marginScale = Math.max(0.05, Math.min(2.0, options.marginPct / 100));

  // Asymmetric portrait headroom: top gets extra space for forehead/hair, sides cover ears/strands, bottom covers chin/neck.
  const padTop = face.height * marginScale * 1.18;
  const padBottom = face.height * marginScale * 0.72;
  const padSide = Math.max(face.width, face.height * 0.8) * marginScale * 0.92;

  let x1 = face.x - padSide;
  let y1 = face.y - padTop;
  let x2 = face.x + face.width + padSide;
  let y2 = face.y + face.height + padBottom;

  let targetW = x2 - x1;
  let targetH = y2 - y1;
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;

  if (options.aspectRatio && Number.isFinite(options.aspectRatio) && options.aspectRatio > 0) {
    const ar = options.aspectRatio;
    const currentAr = targetW / Math.max(1, targetH);
    if (currentAr < ar) {
      targetW = targetH * ar;
    } else if (currentAr > ar) {
      targetH = targetW / ar;
    }

    // If requested aspect box exceeds image bounds, fit inside image preserving exact aspect ratio
    if (targetW > safeImgW || targetH > safeImgH) {
      const fitScale = Math.min(safeImgW / targetW, safeImgH / targetH);
      targetW *= fitScale;
      targetH *= fitScale;
    }

    x1 = cx - targetW / 2;
    y1 = cy - targetH / 2;
    // Shift inside image bounds without distorting aspect ratio
    if (x1 < 0) x1 = 0;
    if (y1 < 0) y1 = 0;
    if (x1 + targetW > safeImgW) x1 = Math.max(0, safeImgW - targetW);
    if (y1 + targetH > safeImgH) y1 = Math.max(0, safeImgH - targetH);

    return clampCropRect({ x: x1, y: y1, width: targetW, height: targetH }, safeImgW, safeImgH);
  }

  // Free aspect: clamp each edge independently so faces near image border keep maximum valid area
  const clampedX1 = Math.max(0, x1);
  const clampedY1 = Math.max(0, y1);
  const clampedX2 = Math.min(safeImgW, x2);
  const clampedY2 = Math.min(safeImgH, y2);

  return clampCropRect(
    {
      x: clampedX1,
      y: clampedY1,
      width: clampedX2 - clampedX1,
      height: clampedY2 - clampedY1,
    },
    safeImgW,
    safeImgH
  );
}
