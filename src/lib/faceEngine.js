import * as ort from 'onnxruntime-web/wasm';
import {
  ARCFACE_DST,
  ARCFACE_INPUT_SIZE,
  FACE_EMBEDDING_DIM,
  SCRFD_INPUT_SIZE,
  decodeScrfdOutputs,
  estimateSimilarityTransform2D,
  isFiniteNonZeroVector,
  l2Normalize,
  rgbaToNchwFloat32,
} from '../../lib/insightfaceMath.js';

export { FACE_EMBEDDING_DIM };

export const ORT_WASM_CDN =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
export const DETECTOR_MODEL_URL =
  'https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s/det_500m.onnx';
export const RECOGNIZER_MODEL_URL =
  'https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s/w600k_mbf.onnx';

const MODEL_CACHE_NAME = 'insightface-buffalo-s-v1';

let engineState = null;
let loadPromise = null;
let inferenceQueue = Promise.resolve();
let detCanvas = null;
let chipCanvas = null;

function configureOrtEnv() {
  ort.env.wasm.wasmPaths = ORT_WASM_CDN;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.simd = true;
}

function runSerialized(task) {
  const next = inferenceQueue.then(task, task);
  inferenceQueue = next.catch(() => {});
  return next;
}

async function fetchModelBytes(url) {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        return new Uint8Array(await cached.arrayBuffer());
      }

      const res = await fetch(url, { mode: 'cors' });
      if (!res.ok) {
        throw new Error(`Model download failed (${res.status}): ${url}`);
      }
      try {
        await cache.put(url, res.clone());
      } catch {
        // Ignore quota / private-browsing cache write failures
      }
      return new Uint8Array(await res.arrayBuffer());
    } catch (err) {
      if (err?.message?.startsWith('Model download failed')) {
        throw err;
      }
    }
  }

  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) {
    throw new Error(`Model download failed (${res.status}): ${url}`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

function disposeOutputs(outputs) {
  if (!outputs || typeof outputs !== 'object') return;
  for (const key of Object.keys(outputs)) {
    try {
      outputs[key]?.dispose?.();
    } catch {
      // Ignore disposal errors
    }
  }
}

function resetEngineSessions() {
  const prev = engineState;
  engineState = null;
  loadPromise = null;
  if (prev) {
    try {
      prev.detSession?.release?.();
    } catch {
      // Ignore session release errors
    }
    try {
      prev.recSession?.release?.();
    } catch {
      // Ignore session release errors
    }
  }
}

function getReusableCanvas(existing, size) {
  let canvas = existing;
  if (!canvas) {
    canvas = document.createElement('canvas');
  }
  if (canvas.width !== size) canvas.width = size;
  if (canvas.height !== size) canvas.height = size;
  return canvas;
}

function getInputDimensions(input) {
  if (!input) return { width: 0, height: 0 };
  const width = input.videoWidth || input.naturalWidth || input.width || 0;
  const height = input.videoHeight || input.naturalHeight || input.height || 0;
  return { width, height };
}

/**
 * Load InsightFace SCRFD-500M face detector and ArcFace w600k_mbf (512-D)
 * recognition ONNX sessions once per browser session, caching model weights locally.
 *
 * @param {(stage: string) => void} [onStage]
 * @returns {Promise<{ detSession: ort.InferenceSession, recSession: ort.InferenceSession }>}
 */
export async function loadFaceEngine(onStage) {
  if (engineState) {
    onStage?.('READY');
    return engineState;
  }

  if (!loadPromise) {
    loadPromise = (async () => {
      configureOrtEnv();

      onStage?.('LOADING DETECTOR');
      const detBytes = await fetchModelBytes(DETECTOR_MODEL_URL);

      onStage?.('LOADING ARCFACE');
      const recBytes = await fetchModelBytes(RECOGNIZER_MODEL_URL);

      onStage?.('WARMING UP AI');
      const sessionOptions = {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      };

      const detSession = await ort.InferenceSession.create(detBytes, sessionOptions);
      const recSession = await ort.InferenceSession.create(recBytes, sessionOptions);

      // Run tiny zero-tensor warmup so WASM SIMD kernels compile before first scan
      try {
        await runSerialized(async () => {
          const dummyRec = new ort.Tensor(
            'float32',
            new Float32Array(3 * ARCFACE_INPUT_SIZE * ARCFACE_INPUT_SIZE),
            [1, 3, ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE]
          );
          let warmupOut = null;
          try {
            warmupOut = await recSession.run({ [recSession.inputNames[0]]: dummyRec });
          } finally {
            dummyRec.dispose?.();
            disposeOutputs(warmupOut);
          }
        });
      } catch {
        // Warmup failure is non-fatal
      }

      engineState = { detSession, recSession };
      onStage?.('READY');
      return engineState;
    })().catch((err) => {
      loadPromise = null;
      throw err;
    });
  } else {
    onStage?.('LOADING ARCFACE');
  }

  return loadPromise;
}

/**
 * Verify that a descriptor has length FACE_EMBEDDING_DIM (512), contains only
 * finite numbers, and has positive squared L2 norm.
 *
 * @param {ArrayLike<number>} vec
 * @returns {boolean}
 */
export function isFiniteNonZeroDescriptor(vec) {
  return isFiniteNonZeroVector(vec, FACE_EMBEDDING_DIM);
}

/**
 * Detect faces with InsightFace SCRFD-500M, align each face to 112x112 via
 * 5-point similarity transform, and compute L2-normalized 512-D ArcFace embeddings.
 *
 * @param {HTMLCanvasElement | HTMLVideoElement | HTMLImageElement} input
 * @param {{ minConfidence?: number, maxResults?: number }} [options]
 */
export async function detectFacesWithDescriptors(
  input,
  { minConfidence = 0.45, maxResults = 50 } = {}
) {
  const { width: srcW, height: srcH } = getInputDimensions(input);
  if (srcW <= 0 || srcH <= 0) {
    return [];
  }

  async function runOnce() {
    const { detSession, recSession } = await loadFaceEngine();

    return runSerialized(async () => {
      // 1. Top-left aspect-preserving resize onto 640x640 black canvas (exact SCRFD protocol)
      detCanvas = getReusableCanvas(detCanvas, SCRFD_INPUT_SIZE);
      const detCtx = detCanvas.getContext('2d', { willReadFrequently: true });
      if (!detCtx) {
        throw new Error('Could not acquire 2D canvas context for face detection');
      }

      const detScale = Math.min(SCRFD_INPUT_SIZE / srcW, SCRFD_INPUT_SIZE / srcH);
      const drawW = Math.max(1, Math.round(srcW * detScale));
      const drawH = Math.max(1, Math.round(srcH * detScale));

      detCtx.fillStyle = '#000000';
      detCtx.fillRect(0, 0, SCRFD_INPUT_SIZE, SCRFD_INPUT_SIZE);
      detCtx.imageSmoothingEnabled = true;
      detCtx.imageSmoothingQuality = 'high';
      detCtx.drawImage(input, 0, 0, srcW, srcH, 0, 0, drawW, drawH);

      const detRgba = detCtx.getImageData(0, 0, SCRFD_INPUT_SIZE, SCRFD_INPUT_SIZE).data;
      const detFloat = rgbaToNchwFloat32(
        detRgba,
        SCRFD_INPUT_SIZE,
        SCRFD_INPUT_SIZE,
        127.5,
        128.0
      );
      const detTensor = new ort.Tensor('float32', detFloat, [
        1,
        3,
        SCRFD_INPUT_SIZE,
        SCRFD_INPUT_SIZE,
      ]);

      let detOutputs = null;
      let faces = [];
      try {
        detOutputs = await detSession.run({
          [detSession.inputNames[0]]: detTensor,
        });

        faces = decodeScrfdOutputs(detOutputs, detSession.outputNames, {
          inputSize: SCRFD_INPUT_SIZE,
          scale: detScale,
          minConfidence,
          iouThreshold: 0.4,
          maxResults,
        });
      } finally {
        detTensor.dispose?.();
        disposeOutputs(detOutputs);
      }

      if (faces.length === 0) {
        return [];
      }

      // 2. Align each detected face onto 112x112 chip and extract 512-D ArcFace descriptor
      chipCanvas = getReusableCanvas(chipCanvas, ARCFACE_INPUT_SIZE);
      const chipCtx = chipCanvas.getContext('2d', { willReadFrequently: true });
      if (!chipCtx) {
        throw new Error('Could not acquire 2D canvas context for face alignment');
      }

      const recInputName = recSession.inputNames[0];
      const recOutputName = recSession.outputNames[0];
      const results = [];

      for (let i = 0; i < faces.length; i++) {
        const face = faces[i];
        const transform = face.landmarks
          ? estimateSimilarityTransform2D(face.landmarks, ARCFACE_DST)
          : null;

        chipCtx.setTransform(1, 0, 0, 1, 0, 0);
        chipCtx.fillStyle = '#000000';
        chipCtx.fillRect(0, 0, ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE);
        chipCtx.imageSmoothingEnabled = true;
        chipCtx.imageSmoothingQuality = 'high';

        if (transform) {
          chipCtx.setTransform(
            transform.a,
            transform.b,
            -transform.b,
            transform.a,
            transform.tx,
            transform.ty
          );
          chipCtx.drawImage(input, 0, 0);
          chipCtx.setTransform(1, 0, 0, 1, 0, 0);
        } else {
          const bx = Math.max(0, face.box.x);
          const by = Math.max(0, face.box.y);
          const bw = Math.min(srcW - bx, face.box.width);
          const bh = Math.min(srcH - by, face.box.height);
          if (bw <= 1 || bh <= 1) continue;
          chipCtx.drawImage(
            input,
            bx,
            by,
            bw,
            bh,
            0,
            0,
            ARCFACE_INPUT_SIZE,
            ARCFACE_INPUT_SIZE
          );
        }

        const chipRgba = chipCtx.getImageData(
          0,
          0,
          ARCFACE_INPUT_SIZE,
          ARCFACE_INPUT_SIZE
        ).data;
        const chipFloat = rgbaToNchwFloat32(
          chipRgba,
          ARCFACE_INPUT_SIZE,
          ARCFACE_INPUT_SIZE,
          127.5,
          127.5
        );
        const recTensor = new ort.Tensor('float32', chipFloat, [
          1,
          3,
          ARCFACE_INPUT_SIZE,
          ARCFACE_INPUT_SIZE,
        ]);

        let recOutputs = null;
        try {
          recOutputs = await recSession.run({ [recInputName]: recTensor });
          const rawEmbedding = recOutputs[recOutputName]?.data;
          const descriptor = l2Normalize(rawEmbedding, FACE_EMBEDDING_DIM);

          if (descriptor) {
            results.push({
              detection: {
                box: face.box,
                score: face.score,
              },
              landmarks: face.landmarks,
              descriptor,
            });
          }
        } finally {
          recTensor.dispose?.();
          disposeOutputs(recOutputs);
        }
      }

      return results;
    });
  }

  try {
    return await runOnce();
  } catch (err) {
    // Recover automatically if a mobile browser reclaimed WASM session memory
    console.warn('[faceEngine] Inference error, resetting ONNX sessions and retrying:', err);
    resetEngineSessions();
    return runOnce();
  }
}

/**
 * L2-normalize each 512-D ArcFace descriptor, average them elementwise, and
 * re-normalize to unit length to reduce live camera blur and frame noise.
 *
 * @param {Array<ArrayLike<number>>} vectors
 * @returns {number[]}
 */
export function averageNormalizedEmbeddings(vectors) {
  if (!Array.isArray(vectors) || vectors.length === 0) {
    return [];
  }

  const sum = new Float64Array(FACE_EMBEDDING_DIM);
  let validCount = 0;

  for (let v = 0; v < vectors.length; v++) {
    const normalized = l2Normalize(vectors[v], FACE_EMBEDDING_DIM);
    if (!normalized) continue;
    for (let i = 0; i < FACE_EMBEDDING_DIM; i++) {
      sum[i] += normalized[i];
    }
    validCount += 1;
  }

  if (validCount === 0) {
    return [];
  }

  let meanNormSq = 0;
  for (let i = 0; i < FACE_EMBEDDING_DIM; i++) {
    meanNormSq += sum[i] * sum[i];
  }
  if (!Number.isFinite(meanNormSq) || meanNormSq <= 0) {
    return [];
  }

  const invMeanNorm = 1 / Math.sqrt(meanNormSq);
  const out = new Array(FACE_EMBEDDING_DIM);
  for (let i = 0; i < FACE_EMBEDDING_DIM; i++) {
    out[i] = sum[i] * invMeanNorm;
  }
  return out;
}
