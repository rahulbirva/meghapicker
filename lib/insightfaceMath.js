/**
 * Pure isomorphic preprocessing, SCRFD post-processing, 5-point similarity
 * face alignment, and ArcFace embedding normalization utilities.
 * Shared by the browser faceEngine and Node verification tests.
 */

export const FACE_EMBEDDING_DIM = 512;
export const SCRFD_INPUT_SIZE = 640;
export const ARCFACE_INPUT_SIZE = 112;

/**
 * Canonical 5-point ArcFace reference landmarks on a 112x112 aligned chip
 * (left eye, right eye, nose tip, left mouth corner, right mouth corner).
 */
export const ARCFACE_DST = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

const SCRFD_STRIDES = [8, 16, 32];
const SCRFD_NUM_ANCHORS = 2;

/**
 * Convert an RGBA pixel buffer into an RGB NCHW Float32Array tensor matching
 * OpenCV cv2.dnn.blobFromImage(..., swapRB=True).
 *
 * @param {Uint8ClampedArray | Uint8Array} rgba
 * @param {number} width
 * @param {number} height
 * @param {number} [mean=127.5]
 * @param {number} [std=128.0]
 * @returns {Float32Array}
 */
export function rgbaToNchwFloat32(rgba, width, height, mean = 127.5, std = 128.0) {
  const hw = width * height;
  const out = new Float32Array(3 * hw);
  const invStd = 1 / std;
  const gOffset = hw;
  const bOffset = 2 * hw;

  for (let p = 0; p < hw; p++) {
    const base = p * 4;
    out[p] = (rgba[base] - mean) * invStd;
    out[gOffset + p] = (rgba[base + 1] - mean) * invStd;
    out[bOffset + p] = (rgba[base + 2] - mean) * invStd;
  }

  return out;
}

function boxIoU(a, b) {
  const x1 = a.x1 > b.x1 ? a.x1 : b.x1;
  const y1 = a.y1 > b.y1 ? a.y1 : b.y1;
  const x2 = a.x2 < b.x2 ? a.x2 : b.x2;
  const y2 = a.y2 < b.y2 ? a.y2 : b.y2;

  const interW = x2 - x1;
  const interH = y2 - y1;
  if (interW <= 0 || interH <= 0) {
    return 0;
  }

  const inter = interW * interH;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Decode SCRFD-500M / SCRFD-2.5G ONNX output tensors (strides 8, 16, 32 with
 * 2 anchors per grid cell) and apply greedy class-agnostic NMS.
 *
 * @param {Record<string, { dims: readonly number[], data: ArrayLike<number> }>} outputs
 * @param {readonly string[]} outputNames
 * @param {{
 *   inputSize?: number,
 *   scale?: number,
 *   minConfidence?: number,
 *   iouThreshold?: number,
 *   maxResults?: number,
 * }} [options]
 * @returns {Array<{
 *   box: { x: number, y: number, width: number, height: number },
 *   score: number,
 *   landmarks: Array<[number, number]>,
 * }>}
 */
export function decodeScrfdOutputs(
  outputs,
  outputNames,
  {
    inputSize = SCRFD_INPUT_SIZE,
    scale = 1,
    minConfidence = 0.45,
    iouThreshold = 0.4,
    maxResults = 50,
  } = {}
) {
  if (!outputs || !Array.isArray(outputNames) || outputNames.length === 0 || scale <= 0) {
    return [];
  }

  const invScale = 1 / scale;
  const tensors = outputNames
    .map((name) => outputs[name])
    .filter((t) => t && Array.isArray(t.dims) && t.dims.length >= 2);

  const candidates = [];

  for (let sIdx = 0; sIdx < SCRFD_STRIDES.length; sIdx++) {
    const stride = SCRFD_STRIDES[sIdx];
    const grid = inputSize / stride;
    const expectedRows = grid * grid * SCRFD_NUM_ANCHORS;

    let scoreTensor = null;
    let bboxTensor = null;
    let kpsTensor = null;

    for (let tIdx = 0; tIdx < tensors.length; tIdx++) {
      const t = tensors[tIdx];
      const rows = t.dims[t.dims.length - 2];
      const cols = t.dims[t.dims.length - 1];
      if (rows !== expectedRows) continue;

      if (cols === 1 && !scoreTensor) {
        scoreTensor = t;
      } else if (cols === 4 && !bboxTensor) {
        bboxTensor = t;
      } else if (cols === 10 && !kpsTensor) {
        kpsTensor = t;
      }
    }

    if (!scoreTensor || !bboxTensor) {
      continue;
    }

    const scoreData = scoreTensor.data;
    const bboxData = bboxTensor.data;
    const kpsData = kpsTensor ? kpsTensor.data : null;

    for (let y = 0; y < grid; y++) {
      const cy = y * stride;
      for (let x = 0; x < grid; x++) {
        const cx = x * stride;
        const baseCell = (y * grid + x) * SCRFD_NUM_ANCHORS;

        for (let a = 0; a < SCRFD_NUM_ANCHORS; a++) {
          const idx = baseCell + a;
          const score = scoreData[idx];
          if (score < minConfidence) continue;

          const bBase = idx * 4;
          const x1 = (cx - bboxData[bBase] * stride) * invScale;
          const y1 = (cy - bboxData[bBase + 1] * stride) * invScale;
          const x2 = (cx + bboxData[bBase + 2] * stride) * invScale;
          const y2 = (cy + bboxData[bBase + 3] * stride) * invScale;

          if (x2 <= x1 || y2 <= y1) continue;

          let landmarks = null;
          if (kpsData) {
            const kBase = idx * 10;
            landmarks = [
              [(cx + kpsData[kBase] * stride) * invScale, (cy + kpsData[kBase + 1] * stride) * invScale],
              [(cx + kpsData[kBase + 2] * stride) * invScale, (cy + kpsData[kBase + 3] * stride) * invScale],
              [(cx + kpsData[kBase + 4] * stride) * invScale, (cy + kpsData[kBase + 5] * stride) * invScale],
              [(cx + kpsData[kBase + 6] * stride) * invScale, (cy + kpsData[kBase + 7] * stride) * invScale],
              [(cx + kpsData[kBase + 8] * stride) * invScale, (cy + kpsData[kBase + 9] * stride) * invScale],
            ];
          }

          candidates.push({ x1, y1, x2, y2, score, landmarks });
        }
      }
    }
  }

  if (candidates.length === 0) {
    return [];
  }

  candidates.sort((a, b) => b.score - a.score);

  const kept = [];
  for (let i = 0; i < candidates.length; i++) {
    const cand = candidates[i];
    let suppressed = false;
    for (let j = 0; j < kept.length; j++) {
      if (boxIoU(cand, kept[j]) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(cand);
      if (kept.length >= maxResults) {
        break;
      }
    }
  }

  return kept.map((c) => ({
    box: {
      x: c.x1,
      y: c.y1,
      width: c.x2 - c.x1,
      height: c.y2 - c.y1,
    },
    score: c.score,
    landmarks: c.landmarks,
  }));
}

/**
 * Closed-form 2D similarity transform (rotation + uniform scale + translation,
 * no reflection or shear) mapping srcPoints -> dstPoints in least-squares sense.
 *
 * Forward mapping:
 *   x' = a * x - b * y + tx
 *   y' = b * x + a * y + ty
 *
 * Canvas 2D equivalent: ctx.setTransform(a, b, -b, a, tx, ty)
 *
 * @param {Array<[number, number]>} srcPoints
 * @param {Array<[number, number]>} [dstPoints=ARCFACE_DST]
 * @returns {{ a: number, b: number, tx: number, ty: number } | null}
 */
export function estimateSimilarityTransform2D(srcPoints, dstPoints = ARCFACE_DST) {
  if (
    !Array.isArray(srcPoints) ||
    !Array.isArray(dstPoints) ||
    srcPoints.length < 2 ||
    srcPoints.length !== dstPoints.length
  ) {
    return null;
  }

  const n = srcPoints.length;
  let meanSx = 0;
  let meanSy = 0;
  let meanDx = 0;
  let meanDy = 0;

  for (let i = 0; i < n; i++) {
    meanSx += srcPoints[i][0];
    meanSy += srcPoints[i][1];
    meanDx += dstPoints[i][0];
    meanDy += dstPoints[i][1];
  }
  meanSx /= n;
  meanSy /= n;
  meanDx /= n;
  meanDy /= n;

  let denom = 0;
  let numA = 0;
  let numB = 0;

  for (let i = 0; i < n; i++) {
    const sx = srcPoints[i][0] - meanSx;
    const sy = srcPoints[i][1] - meanSy;
    const dx = dstPoints[i][0] - meanDx;
    const dy = dstPoints[i][1] - meanDy;

    denom += sx * sx + sy * sy;
    numA += sx * dx + sy * dy;
    numB += sx * dy - sy * dx;
  }

  if (!Number.isFinite(denom) || denom < 1e-8) {
    return null;
  }

  const a = numA / denom;
  const b = numB / denom;
  const det = a * a + b * b;
  if (!Number.isFinite(det) || det < 1e-10) {
    return null;
  }

  const tx = meanDx - (a * meanSx - b * meanSy);
  const ty = meanDy - (b * meanSx + a * meanSy);

  if (!Number.isFinite(tx) || !Number.isFinite(ty)) {
    return null;
  }

  return { a, b, tx, ty };
}

/**
 * Bilinearly warp an RGBA source buffer into an outSize x outSize RGBA aligned
 * face chip using a forward similarity transform { a, b, tx, ty }.
 * Out-of-bounds pixels default to black (0, 0, 0, 255), matching cv2.warpAffine.
 *
 * @param {Uint8ClampedArray | Uint8Array} srcRgba
 * @param {number} srcW
 * @param {number} srcH
 * @param {{ a: number, b: number, tx: number, ty: number }} transform
 * @param {number} [outSize=ARCFACE_INPUT_SIZE]
 * @returns {Uint8ClampedArray}
 */
export function warpFaceBilinearRgba(
  srcRgba,
  srcW,
  srcH,
  transform,
  outSize = ARCFACE_INPUT_SIZE
) {
  const out = new Uint8ClampedArray(outSize * outSize * 4);
  const { a, b, tx, ty } = transform;
  const det = a * a + b * b;
  if (det < 1e-10) {
    return out;
  }
  const invDet = 1 / det;

  for (let oy = 0; oy < outSize; oy++) {
    const dy = oy - ty;
    for (let ox = 0; ox < outSize; ox++) {
      const dx = ox - tx;
      const sx = (a * dx + b * dy) * invDet;
      const sy = (-b * dx + a * dy) * invDet;

      const dstBase = (oy * outSize + ox) * 4;
      out[dstBase + 3] = 255;

      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = x0 + 1;
      const y1 = y0 + 1;

      if (x1 < 0 || y1 < 0 || x0 >= srcW || y0 >= srcH) {
        continue;
      }

      const fx = sx - x0;
      const fy = sy - y0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const in00 = x0 >= 0 && x0 < srcW && y0 >= 0 && y0 < srcH;
      const in10 = x1 >= 0 && x1 < srcW && y0 >= 0 && y0 < srcH;
      const in01 = x0 >= 0 && x0 < srcW && y1 >= 0 && y1 < srcH;
      const in11 = x1 >= 0 && x1 < srcW && y1 >= 0 && y1 < srcH;

      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;

      for (let c = 0; c < 3; c++) {
        const val =
          (in00 ? srcRgba[i00 + c] * w00 : 0) +
          (in10 ? srcRgba[i10 + c] * w10 : 0) +
          (in01 ? srcRgba[i01 + c] * w01 : 0) +
          (in11 ? srcRgba[i11 + c] * w11 : 0);
        out[dstBase + c] = Math.round(val);
      }
    }
  }

  return out;
}

/**
 * Verify that a descriptor has expected length, finite values, and positive L2 norm.
 *
 * @param {ArrayLike<number>} vec
 * @param {number} [expectedDim=FACE_EMBEDDING_DIM]
 * @returns {boolean}
 */
export function isFiniteNonZeroVector(vec, expectedDim = FACE_EMBEDDING_DIM) {
  if (!vec || vec.length !== expectedDim) {
    return false;
  }
  let normSq = 0;
  for (let i = 0; i < expectedDim; i++) {
    const val = vec[i];
    if (!Number.isFinite(val)) {
      return false;
    }
    normSq += val * val;
  }
  return normSq > 0;
}

/**
 * Return an L2-normalized Float32Array embedding, or null if non-finite or zero-norm.
 *
 * @param {ArrayLike<number>} vec
 * @param {number} [expectedDim=FACE_EMBEDDING_DIM]
 * @returns {Float32Array | null}
 */
export function l2Normalize(vec, expectedDim = FACE_EMBEDDING_DIM) {
  if (!vec || vec.length !== expectedDim) {
    return null;
  }
  let normSq = 0;
  for (let i = 0; i < expectedDim; i++) {
    const val = vec[i];
    if (!Number.isFinite(val)) {
      return null;
    }
    normSq += val * val;
  }
  if (normSq <= 0) {
    return null;
  }

  const invNorm = 1 / Math.sqrt(normSq);
  const out = new Float32Array(expectedDim);
  for (let i = 0; i < expectedDim; i++) {
    out[i] = vec[i] * invNorm;
  }
  return out;
}
