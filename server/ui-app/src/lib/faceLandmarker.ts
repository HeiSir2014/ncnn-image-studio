import type { FaceLandmarker } from "@mediapipe/tasks-vision";
import { resolveMediaUrl } from "../api/client";
import type { FaceBox } from "./faceCropMath";

let landmarkerPromise: Promise<FaceLandmarker> | null = null;

function hasWebGL2Support(): boolean {
  if (typeof document === "undefined") return false;
  try {
    const c = document.createElement("canvas");
    return Boolean(c.getContext("webgl2"));
  } catch {
    return false;
  }
}

async function createFaceLandmarker(): Promise<FaceLandmarker> {
  if (!hasWebGL2Support()) {
    throw new Error("当前浏览器未启用 WebGL2，无法运行 MediaPipe 人脸检测（已切换为手动框选裁切）");
  }
  const { FaceLandmarker: FaceLandmarkerClass, FilesetResolver } = await import("@mediapipe/tasks-vision");
  const wasmRoot = resolveMediaUrl("/ui-v2/mediapipe");
  const modelAssetPath = resolveMediaUrl("/ui-v2/mediapipe/face_landmarker.task");
  const vision = await FilesetResolver.forVisionTasks(wasmRoot);

  const baseCommon = {
    runningMode: "IMAGE" as const,
    numFaces: 6,
    minFaceDetectionConfidence: 0.45,
    minFacePresenceConfidence: 0.45,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false,
  };

  try {
    return await FaceLandmarkerClass.createFromOptions(vision, {
      ...baseCommon,
      baseOptions: { modelAssetPath, delegate: "GPU" },
    });
  } catch {
    return await FaceLandmarkerClass.createFromOptions(vision, {
      ...baseCommon,
      baseOptions: { modelAssetPath, delegate: "CPU" },
    });
  }
}

export async function getFaceLandmarker(): Promise<FaceLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = createFaceLandmarker().catch((err) => {
      landmarkerPromise = null;
      throw err;
    });
  }
  return landmarkerPromise;
}

/**
 * Runs MediaPipe FaceLandmarker v2 (478 landmarks) on a Canvas element in-browser
 * and returns pixel-space face bounding boxes sorted largest-first.
 * Uses ImageData input so detection runs purely via WASM SIMD without requiring WebGL activeTexture.
 */
export async function detectFacesOnCanvas(canvas: HTMLCanvasElement): Promise<FaceBox[]> {
  const landmarker = await getFaceLandmarker();
  const w = canvas.width;
  const h = canvas.height;
  const result = landmarker.detect(canvas);
  const boxes: FaceBox[] = [];

  for (const landmarks of result.faceLandmarks ?? []) {
    if (!landmarks || landmarks.length === 0) continue;
    let minX = 1;
    let minY = 1;
    let maxX = 0;
    let maxY = 0;
    for (const pt of landmarks) {
      if (pt.x < minX) minX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y > maxY) maxY = pt.y;
    }
    const bx = Math.max(0, minX * w);
    const by = Math.max(0, minY * h);
    const bw = Math.max(1, (maxX - minX) * w);
    const bh = Math.max(1, (maxY - minY) * h);
    boxes.push({
      x: bx,
      y: by,
      width: bw,
      height: bh,
      landmarkCount: landmarks.length,
    });
  }

  // Primary largest face first
  boxes.sort((a, b) => b.width * b.height - a.width * a.height);
  return boxes;
}
