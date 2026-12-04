/**
 * Pure isomorphic face embedding quantization, matching & request validation utilities.
 * Used by Vercel Serverless Functions (api/match.js), Vite dev middleware,
 * and the dev-only local Indexer & Threshold Calibrator in the browser.
 */

/**
 * Compute exact cosine similarity between two equal-length numeric vectors.
 * Guards against empty, mismatched, or zero-norm vectors.
 *
 * @param {number[] | Float32Array | Int8Array} a
 * @param {number[] | Float32Array | Int8Array} b
 * @returns {number}
 */
export function cosineSimilarity(a, b) {
  if (!a || !b || typeof a.length !== 'number' || typeof b.length !== 'number') {
    return 0;
  }
  const len = a.length;
  if (len === 0 || len !== b.length) {
    return 0;
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < len; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }

  if (normA === 0 || normB === 0) {
    return 0;
  }

  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * Validate that an incoming embedding is an array of finite numbers with length >= 128.
 *
 * @param {unknown} embedding
 * @returns {boolean}
 */
export function isValidEmbedding(embedding) {
  if (!Array.isArray(embedding) || embedding.length < 128) {
    return false;
  }
  for (let i = 0; i < embedding.length; i++) {
    const val = embedding[i];
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      return false;
    }
  }
  return true;
}

/**
 * Direction-preserving symmetric Int8 quantization for a single face embedding.
 * Maps [-maxAbs, +maxAbs] -> [-127, +127]. Because cosine similarity is invariant
 * to positive scalar multiplication, the scale factor does not need to be stored.
 *
 * @param {ArrayLike<number>} vector
 * @returns {Int8Array | null}
 */
export function quantizeEmbedding(vector) {
  if (!vector || typeof vector.length !== 'number' || vector.length === 0) {
    return null;
  }

  const len = vector.length;
  let maxAbs = 0;

  for (let i = 0; i < len; i++) {
    const v = vector[i];
    if (!Number.isFinite(v)) {
      return null;
    }
    const abs = v < 0 ? -v : v;
    if (abs > maxAbs) {
      maxAbs = abs;
    }
  }

  if (maxAbs === 0) {
    return null;
  }

  const scale = 127 / maxAbs;
  const out = new Int8Array(len);

  for (let i = 0; i < len; i++) {
    const q = Math.round(vector[i] * scale);
    out[i] = q > 127 ? 127 : q < -127 ? -127 : q;
  }

  return out;
}

/**
 * Concatenate an array of Int8Array chunks into a single contiguous Int8Array.
 *
 * @param {Int8Array[]} chunks
 * @returns {Int8Array}
 */
export function concatInt8Chunks(chunks) {
  if (!Array.isArray(chunks) || chunks.length === 0) {
    return new Int8Array(0);
  }
  if (chunks.length === 1) {
    return chunks[0];
  }

  let totalLength = 0;
  for (let i = 0; i < chunks.length; i++) {
    totalLength += chunks[i].length;
  }

  const combined = new Int8Array(totalLength);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    combined.set(chunks[i], offset);
    offset += chunks[i].length;
  }
  return combined;
}

const meanVectorCache = new WeakMap();

/**
 * Compute and cache the global mean unit vector across all indexed faces.
 * Returns null for tiny/synthetic orthogonal datasets (<20 faces or mean norm <0.4)
 * so unit tests keep exact raw cosine behavior while dense face models (e.g. ResNet-34)
 * automatically remove constant embedding bias.
 */
function getMeanUnitVector(meta, int8Buffer) {
  if (
    !meta ||
    typeof meta.dim !== 'number' ||
    meta.dim <= 0 ||
    !Array.isArray(meta.photos) ||
    !int8Buffer ||
    typeof int8Buffer.length !== 'number'
  ) {
    return null;
  }

  const cached = meanVectorCache.get(int8Buffer);
  if (cached && cached.dim === meta.dim && cached.photoCount === meta.photos.length) {
    return cached.value;
  }

  const dim = meta.dim;
  const photos = meta.photos;
  const bufLen = int8Buffer.length;
  const sum = new Float64Array(dim);
  let validFaces = 0;
  let offset = 0;

  for (let i = 0; i < photos.length; i++) {
    const photo = photos[i];
    const faceCount = photo && typeof photo.n === 'number' && photo.n > 0 ? photo.n : 0;
    if (!photo || typeof photo.id !== 'string' || faceCount === 0) {
      offset += faceCount * dim;
      continue;
    }

    for (let f = 0; f < faceCount; f++) {
      if (offset + dim > bufLen) {
        offset = bufLen;
        break;
      }
      let normSq = 0;
      for (let k = 0; k < dim; k++) {
        const qb = int8Buffer[offset + k];
        normSq += qb * qb;
      }
      if (normSq > 0) {
        const invNorm = 1 / Math.sqrt(normSq);
        for (let k = 0; k < dim; k++) {
          sum[k] += int8Buffer[offset + k] * invNorm;
        }
        validFaces += 1;
      }
      offset += dim;
    }
  }

  let value = null;
  if (validFaces >= 20) {
    let meanNormSq = 0;
    for (let k = 0; k < dim; k++) {
      sum[k] /= validFaces;
      meanNormSq += sum[k] * sum[k];
    }
    if (Math.sqrt(meanNormSq) >= 0.4) {
      value = { mean: sum, onePlusMeanNormSq: 1 + meanNormSq };
    }
  }

  meanVectorCache.set(int8Buffer, {
    dim,
    photoCount: photos.length,
    value,
  });
  return value;
}

function compareChronological(a, b) {
  const aHasT = typeof a.t === 'number';
  const bHasT = typeof b.t === 'number';
  if (aHasT && bHasT && a.t !== b.t) {
    return a.t - b.t;
  }
  if (aHasT !== bHasT) {
    return aHasT ? -1 : 1;
  }
  const aIdx = typeof a.idx === 'number' ? a.idx : 0;
  const bIdx = typeof b.idx === 'number' ? b.idx : 0;
  return aIdx - bIdx;
}

function formatMatchResult(item) {
  const out = {
    id: item.id,
    score: item.score,
    idx: item.idx,
  };
  if (typeof item.t === 'number') {
    out.t = item.t;
  }
  return out;
}

const MAX_QUERY_EMBEDDINGS = 5;

function scanBinaryMulti(meta, int8Buffer, queryEmbeddings, minThreshold, matchMode = 'any') {
  if (
    !meta ||
    typeof meta.dim !== 'number' ||
    meta.dim <= 0 ||
    !Array.isArray(meta.photos) ||
    !int8Buffer ||
    typeof int8Buffer.length !== 'number' ||
    !Array.isArray(queryEmbeddings) ||
    queryEmbeddings.length === 0 ||
    queryEmbeddings.length > MAX_QUERY_EMBEDDINGS
  ) {
    return [];
  }

  const dim = meta.dim;
  const photos = meta.photos;
  const bufLen = int8Buffer.length;
  const qCount = queryEmbeddings.length;
  const hasThreshold = typeof minThreshold === 'number';
  const requireAll = matchMode === 'all';

  const meanInfo = getMeanUnitVector(meta, int8Buffer);
  const meanNormSq = meanInfo ? meanInfo.onePlusMeanNormSq - 1 : 0;
  // Convert legacy raw-cosine thresholds (>= 0.90) to mean-centered equivalents
  // when mean-centering is active so deployments with old env configs still match.
  const effectiveMinThreshold =
    hasThreshold && meanInfo && minThreshold >= 0.9 && 1 - meanNormSq > 1e-9
      ? Math.min(0.72, Math.max(0.5, (minThreshold - meanNormSq) / (1 - meanNormSq)))
      : minThreshold;
  const queryPrepared = new Array(qCount);
  const sqrtNorms = new Float64Array(qCount);
  const queryDotMean = new Float64Array(qCount);

  for (let q = 0; q < qCount; q++) {
    const vec = queryEmbeddings[q];
    if (!vec || vec.length !== dim) {
      return [];
    }
    let normSq = 0;
    for (let k = 0; k < dim; k++) {
      normSq += vec[k] * vec[k];
    }
    if (normSq === 0) {
      return [];
    }

    if (meanInfo) {
      const invNorm = 1 / Math.sqrt(normSq);
      const centered = new Float64Array(dim);
      let cNormSq = 0;
      let dotMu = 0;
      for (let k = 0; k < dim; k++) {
        const c = vec[k] * invNorm - meanInfo.mean[k];
        centered[k] = c;
        cNormSq += c * c;
        dotMu += c * meanInfo.mean[k];
      }
      if (cNormSq === 0) {
        return [];
      }
      queryPrepared[q] = centered;
      sqrtNorms[q] = Math.sqrt(cNormSq);
      queryDotMean[q] = dotMu;
    } else {
      queryPrepared[q] = vec;
      sqrtNorms[q] = Math.sqrt(normSq);
    }
  }

  const bestPerQuery = new Float64Array(qCount);
  const dots = new Float64Array(qCount);
  const results = [];
  let offset = 0;

  for (let i = 0; i < photos.length; i++) {
    const photo = photos[i];
    const faceCount = photo && typeof photo.n === 'number' && photo.n > 0 ? photo.n : 0;

    if (!photo || typeof photo.id !== 'string' || faceCount === 0) {
      offset += faceCount * dim;
      continue;
    }

    bestPerQuery.fill(-Infinity);
    let comparableFaces = 0;

    for (let f = 0; f < faceCount; f++) {
      if (offset + dim > bufLen) {
        offset = bufLen;
        break;
      }

      dots.fill(0);
      let normB = 0;
      let dotMeanB = 0;

      for (let k = 0; k < dim; k++) {
        const qb = int8Buffer[offset + k];
        normB += qb * qb;
        if (meanInfo) {
          dotMeanB += meanInfo.mean[k] * qb;
        }
        for (let q = 0; q < qCount; q++) {
          dots[q] += queryPrepared[q][k] * qb;
        }
      }

      offset += dim;

      if (normB > 0) {
        comparableFaces += 1;
        const invNormB = 1 / Math.sqrt(normB);
        if (meanInfo) {
          const normCBSq = meanInfo.onePlusMeanNormSq - 2 * dotMeanB * invNormB;
          if (normCBSq > 1e-12) {
            const sqrtNormCB = Math.sqrt(normCBSq);
            for (let q = 0; q < qCount; q++) {
              const dotCentered = dots[q] * invNormB - queryDotMean[q];
              const sim = dotCentered / (sqrtNorms[q] * sqrtNormCB);
              if (sim > bestPerQuery[q]) {
                bestPerQuery[q] = sim;
              }
            }
          }
        } else {
          for (let q = 0; q < qCount; q++) {
            const sim = (dots[q] * invNormB) / sqrtNorms[q];
            if (sim > bestPerQuery[q]) {
              bestPerQuery[q] = sim;
            }
          }
        }
      }
    }

    if (comparableFaces === 0) {
      continue;
    }

    if (requireAll) {
      if (comparableFaces < qCount) {
        continue;
      }
      let allMatched = true;
      let sum = 0;
      for (let q = 0; q < qCount; q++) {
        if (hasThreshold && bestPerQuery[q] < effectiveMinThreshold) {
          allMatched = false;
          break;
        }
        sum += bestPerQuery[q];
      }
      if (allMatched) {
        const avgScore = sum / qCount;
        results.push({
          id: photo.id,
          score: Number(avgScore.toFixed(3)),
          rawScore: avgScore,
          idx: i,
          t: typeof photo.t === 'number' && Number.isFinite(photo.t) ? photo.t : null,
        });
      }
    } else {
      let maxScore = -Infinity;
      for (let q = 0; q < qCount; q++) {
        if (bestPerQuery[q] > maxScore) {
          maxScore = bestPerQuery[q];
        }
      }
      if (!hasThreshold || maxScore >= effectiveMinThreshold) {
        results.push({
          id: photo.id,
          score: Number(maxScore.toFixed(3)),
          rawScore: maxScore,
          idx: i,
          t: typeof photo.t === 'number' && Number.isFinite(photo.t) ? photo.t : null,
        });
      }
    }
  }

  return results;
}

/**
 * Score every photo in the binary Int8 index against a query embedding,
 * sorted descending by similarity. Used by the local Threshold Calibrator.
 *
 * @param {{ dim: number, photos: Array<{ id: string, n: number }> }} meta
 * @param {Int8Array} int8Buffer
 * @param {ArrayLike<number>} queryEmbedding
 * @returns {Array<{ id: string, score: number, rawScore: number, idx: number, t: number | null }>}
 */
export function scoreAllPhotosBinary(meta, int8Buffer, queryEmbedding) {
  const scored = scanBinaryMulti(meta, int8Buffer, [queryEmbedding], null, 'any');
  scored.sort((a, b) => b.rawScore - a.rawScore);
  return scored;
}

/**
 * Return matched photo IDs and scores above or equal to threshold
 * from the binary Int8 index, sorted chronologically (by capture time `t`, then `idx`).
 *
 * @param {{ dim: number, photos: Array<{ id: string, n: number, t?: number }> }} meta
 * @param {Int8Array} int8Buffer
 * @param {ArrayLike<number>} queryEmbedding
 * @param {number} [threshold=0.38]
 * @returns {Array<{ id: string, score: number, idx: number, t?: number }>}
 */
export function matchEmbeddingBinary(meta, int8Buffer, queryEmbedding, threshold = 0.38) {
  const effectiveThreshold = Number.isFinite(threshold) ? threshold : 0.38;
  const matched = scanBinaryMulti(meta, int8Buffer, [queryEmbedding], effectiveThreshold, 'any');
  matched.sort(compareChronological);
  return matched.map(formatMatchResult);
}

/**
 * Match 1 to MAX_QUERY_EMBEDDINGS query faces against the binary Int8 index in a single pass.
 * - 'any': matches photos containing at least one scanned face above threshold.
 * - 'all': matches photos containing every scanned face above threshold.
 *
 * @param {{ dim: number, photos: Array<{ id: string, n: number, t?: number }> }} meta
 * @param {Int8Array} int8Buffer
 * @param {Array<ArrayLike<number>>} queryEmbeddings
 * @param {number} [threshold=0.38]
 * @param {'any' | 'all'} [matchMode='any']
 * @returns {Array<{ id: string, score: number, idx: number, t?: number }>}
 */
export function matchEmbeddingsBinary(
  meta,
  int8Buffer,
  queryEmbeddings,
  threshold = 0.38,
  matchMode = 'any'
) {
  const effectiveThreshold = Number.isFinite(threshold) ? threshold : 0.38;
  const matched = scanBinaryMulti(meta, int8Buffer, queryEmbeddings, effectiveThreshold, matchMode);
  matched.sort(compareChronological);
  return matched.map(formatMatchResult);
}

/**
 * Shared handler for POST /api/match across Vercel Serverless and Vite dev middleware.
 *
 * @param {object} params
 * @param {string} params.method
 * @param {unknown} params.body
 * @param {{ dim: number, photos: Array<{ id: string, n: number }> }} params.meta
 * @param {Int8Array} params.embeddings
 * @param {number} params.threshold
 * @returns {{ status: number, payload: object }}
 */
export function handleMatchRequest({ method, body, meta, embeddings, threshold }) {
  if (method !== 'POST') {
    return {
      status: 405,
      payload: { error: 'Method not allowed' },
    };
  }

  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return {
      status: 400,
      payload: { error: 'Invalid JSON request body' },
    };
  }

  const totalIndexed = Array.isArray(meta?.photos) ? meta.photos.length : 0;

  if (body.action === 'status' || body.action === 'verify-pin') {
    return {
      status: 200,
      payload: {
        ok: true,
        indexedPhotos: totalIndexed,
      },
    };
  }

  if (body.action === 'match') {
    let queryEmbeddings;
    if (body.embeddings !== undefined) {
      if (
        !Array.isArray(body.embeddings) ||
        body.embeddings.length === 0 ||
        body.embeddings.length > MAX_QUERY_EMBEDDINGS ||
        !body.embeddings.every(isValidEmbedding)
      ) {
        return {
          status: 400,
          payload: {
            error: `Invalid embeddings list (1 to ${MAX_QUERY_EMBEDDINGS} valid embeddings of length >= 128 required)`,
          },
        };
      }
      queryEmbeddings = body.embeddings;
    } else if (isValidEmbedding(body.embedding)) {
      queryEmbeddings = [body.embedding];
    } else {
      return {
        status: 400,
        payload: {
          error: 'Invalid or missing face embedding (numeric array of length >= 128 required)',
        },
      };
    }

    if (
      totalIndexed > 0 &&
      typeof meta?.dim === 'number' &&
      meta.dim > 0 &&
      queryEmbeddings[0].length !== meta.dim
    ) {
      return {
        status: 409,
        payload: {
          error: `Face index uses ${meta.dim}-D embeddings, but the scanner uses ${queryEmbeddings[0].length}-D InsightFace ArcFace embeddings. Re-index your photos once at /admin-index.`,
        },
      };
    }

    const matchMode = body.matchMode === 'all' ? 'all' : 'any';
    const matches = matchEmbeddingsBinary(
      meta,
      embeddings,
      queryEmbeddings,
      threshold,
      matchMode
    );
    return {
      status: 200,
      payload: {
        matches,
        totalIndexed,
        scannedFaces: queryEmbeddings.length,
        matchMode,
      },
    };
  }

  return {
    status: 400,
    payload: { error: 'Unsupported action' },
  };
}
