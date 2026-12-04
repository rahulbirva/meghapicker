import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  RefreshCw,
  ScanFace,
  SwitchCamera,
  Upload,
} from 'lucide-react';
import { cosineSimilarity } from '../../lib/matcher.js';
import {
  FACE_EMBEDDING_DIM,
  averageNormalizedEmbeddings,
  detectFacesWithDescriptors,
  loadFaceEngine,
} from '../lib/faceEngine.js';

const SCAN_FRAMES = 3;
const FRAME_DELAY_MS = 140;
const MAX_SCAN_FACES = 5;
const MIN_SCAN_CONFIDENCE = 0.6;
const MIN_UPLOAD_CONFIDENCE = 0.45;
const MIN_SCAN_FACE_PX = 64;
const MIN_SCAN_FACE_RATIO = 0.12;
const SAME_TRACK_COSINE = 0.94;
const MAX_TRACK_CENTER_SHIFT = 0.22;
const MAX_UPLOAD_EDGE_PX = 1200;

const SCAN_STEP_LABELS = {
  1: 'Detecting face...',
  2: 'Extracting facial embeddings...',
  3: 'Matching gallery...',
};

async function drawImageFileToCanvas(file, canvas) {
  let width = 0;
  let height = 0;
  let source = null;
  let bitmap = null;
  let tempUrl = '';

  try {
    if (typeof createImageBitmap === 'function') {
      bitmap = await createImageBitmap(file);
      width = bitmap.width;
      height = bitmap.height;
      source = bitmap;
    } else {
      tempUrl = URL.createObjectURL(file);
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Could not decode uploaded image'));
        el.src = tempUrl;
      });
      width = img.naturalWidth || img.width;
      height = img.naturalHeight || img.height;
      source = img;
    }

    if (!width || !height) {
      throw new Error('Uploaded image has empty dimensions');
    }

    const scale = Math.min(1, MAX_UPLOAD_EDGE_PX / Math.max(width, height));
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));

    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not acquire 2D canvas context');
    }
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  } finally {
    if (bitmap && typeof bitmap.close === 'function') {
      bitmap.close();
    }
    if (tempUrl) {
      URL.revokeObjectURL(tempUrl);
    }
  }
}

export default function FaceScanner({ indexedPhotos, onMatchComplete }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const uploadInputRef = useRef(null);
  const uploadedFileRef = useRef(null);
  const previewUrlRef = useRef('');

  const [modelsReady, setModelsReady] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [scanError, setScanError] = useState('');
  const [scanning, setScanning] = useState(false);
  const [scanStep, setScanStep] = useState(0);
  const [cameraAttempt, setCameraAttempt] = useState(0);
  const [facingMode, setFacingMode] = useState('user');
  const [matchMode, setMatchMode] = useState('any');
  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState('');
  const [isDraggingOver, setIsDraggingOver] = useState(false);

  const stopCameraTracks = useCallback(() => {
    const activeStream = streamRef.current;
    if (activeStream) {
      activeStream.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors during cleanup
        }
      });
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraReady(false);
  }, []);

  const clearUploadedPhoto = useCallback(() => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = '';
    }
    uploadedFileRef.current = null;
    setUploadedPreviewUrl('');
    setScanError('');
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = '';
      }
    };
  }, []);

  // Load & warm up ResNet-34 face recognition models once on mount
  useEffect(() => {
    let active = true;

    async function initEngine() {
      try {
        await loadFaceEngine();
        if (!active) return;
        setModelsReady(true);
      } catch (err) {
        if (!active) return;
        console.error('[FaceScanner] Model initialization failed:', err);
        setScanError(
          'Could not load face recognition models. Check your internet connection and reload.'
        );
      }
    }

    initEngine();

    return () => {
      active = false;
    };
  }, []);

  // Request camera stream only when in live camera mode
  useEffect(() => {
    if (uploadedPreviewUrl) {
      stopCameraTracks();
      return undefined;
    }

    let active = true;

    async function startCamera() {
      setCameraError('');
      setCameraReady(false);

      if (
        typeof navigator === 'undefined' ||
        !navigator.mediaDevices ||
        typeof navigator.mediaDevices.getUserMedia !== 'function'
      ) {
        setCameraError(
          'Camera is unavailable here. Upload a photo instead or open over HTTPS.'
        );
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: facingMode },
            width: { ideal: 720 },
            height: { ideal: 720 },
          },
          audio: false,
        });

        if (!active) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;
        const videoEl = videoRef.current;
        if (videoEl) {
          videoEl.srcObject = stream;
          videoEl.play().catch(() => {});
          if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
            setCameraReady(true);
          }
        }
      } catch (err) {
        if (!active) return;
        const name = err?.name || '';
        if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
          setCameraError('Camera permission denied. Allow access or upload a photo.');
        } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
          setCameraError('No camera detected. Upload a photo to scan.');
        } else if (name === 'NotReadableError' || name === 'TrackStartError') {
          setCameraError('Camera is busy in another app. Retry or upload a photo.');
        } else {
          setCameraError('Unable to access camera. You can upload a photo directly.');
        }
      }
    }

    startCamera();

    return () => {
      active = false;
      stopCameraTracks();
    };
  }, [cameraAttempt, facingMode, uploadedPreviewUrl, stopCameraTracks]);

  const handleVideoReady = () => {
    const videoEl = videoRef.current;
    if (videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      setCameraReady(true);
    }
  };

  async function submitEmbeddingsMatch(embeddings, usedMatchMode) {
    setScanStep(3);
    const response = await fetch('/api/match', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'match',
        embeddings,
        matchMode: usedMatchMode,
      }),
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      setScanError(data.error || 'Matching request failed. Please try again.');
      setScanning(false);
      setScanStep(0);
      return;
    }

    stopCameraTracks();
    onMatchComplete(
      Array.isArray(data.matches) ? data.matches : [],
      typeof data.totalIndexed === 'number' ? data.totalIndexed : indexedPhotos,
      {
        scannedFaces:
          typeof data.scannedFaces === 'number' ? data.scannedFaces : embeddings.length,
        matchMode: data.matchMode === 'all' ? 'all' : usedMatchMode,
      }
    );
  }

  async function scanUploadedFile(file) {
    if (!file || !modelsReady || scanning) {
      return;
    }

    setScanning(true);
    setScanStep(1);
    setScanError('');

    try {
      let canvas = canvasRef.current;
      if (!canvas) {
        canvas = document.createElement('canvas');
        canvasRef.current = canvas;
      }

      await drawImageFileToCanvas(file, canvas);

      const rawFaces = await detectFacesWithDescriptors(canvas, {
        minConfidence: MIN_UPLOAD_CONFIDENCE,
        maxResults: MAX_SCAN_FACES,
      });

      setScanStep(2);

      const validFaces = (Array.isArray(rawFaces) ? rawFaces : [])
        .filter((det) => det?.detection?.box && det?.descriptor?.length === FACE_EMBEDDING_DIM)
        .sort(
          (a, b) =>
            b.detection.box.width * b.detection.box.height -
            a.detection.box.width * a.detection.box.height
        );

      const embeddings = validFaces
        .slice(0, MAX_SCAN_FACES)
        .map((det) => averageNormalizedEmbeddings([det.descriptor]))
        .filter((vec) => vec.length === FACE_EMBEDDING_DIM);

      if (embeddings.length === 0) {
        setScanError(
          'No clear face detected in this photo. Try a front-facing selfie or clearer lighting.'
        );
        setScanning(false);
        setScanStep(0);
        return;
      }

      await submitEmbeddingsMatch(embeddings, matchMode);
    } catch (err) {
      console.error('[FaceScanner] Uploaded photo scan failed:', err);
      setScanError('Could not scan this photo. Please try a clearer image.');
      setScanning(false);
      setScanStep(0);
    }
  }

  async function handleLiveCameraScan() {
    if (!modelsReady || !cameraReady || scanning) {
      return;
    }

    const videoEl = videoRef.current;
    if (!videoEl || videoEl.readyState < 2 || videoEl.videoWidth === 0) {
      setScanError('Camera feed is not ready yet. Wait a moment and try again.');
      return;
    }

    setScanning(true);
    setScanStep(1);
    setScanError('');

    try {
      let canvas = canvasRef.current;
      if (!canvas) {
        canvas = document.createElement('canvas');
        canvasRef.current = canvas;
      }

      canvas.width = videoEl.videoWidth;
      canvas.height = videoEl.videoHeight;

      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) {
        throw new Error('Could not acquire 2D canvas context');
      }

      // Capture multiple frames, track foreground faces by position + similarity, and average per person
      const minFacePx = Math.max(
        MIN_SCAN_FACE_PX,
        Math.round(Math.min(canvas.width, canvas.height) * MIN_SCAN_FACE_RATIO)
      );
      const tracks = [];
      for (let frameIdx = 0; frameIdx < SCAN_FRAMES; frameIdx++) {
        // Draw unmirrored frame for accurate facial landmark geometry
        ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);

        const rawFaces = await detectFacesWithDescriptors(canvas, {
          minConfidence: MIN_SCAN_CONFIDENCE,
          maxResults: MAX_SCAN_FACES,
        });

        const foregroundFaces = (Array.isArray(rawFaces) ? rawFaces : [])
          .filter((det) => {
            const box = det?.detection?.box;
            return (
              box &&
              box.width >= minFacePx &&
              box.height >= minFacePx &&
              det?.descriptor?.length === FACE_EMBEDDING_DIM
            );
          })
          .sort(
            (a, b) =>
              b.detection.box.width * b.detection.box.height -
              a.detection.box.width * a.detection.box.height
          );

        const usedTracks = new Set();
        for (let fIdx = 0; fIdx < foregroundFaces.length; fIdx++) {
          const det = foregroundFaces[fIdx];
          const box = det.detection.box;
          const cx = box.x + box.width / 2;
          const cy = box.y + box.height / 2;
          const area = box.width * box.height;
          const descriptor = det.descriptor;

          let bestTrackIdx = -1;
          let bestSim = -Infinity;
          for (let tIdx = 0; tIdx < tracks.length; tIdx++) {
            if (usedTracks.has(tIdx)) continue;
            const track = tracks[tIdx];
            const centerShift = Math.hypot(
              (cx - track.cx) / canvas.width,
              (cy - track.cy) / canvas.height
            );
            if (centerShift > MAX_TRACK_CENTER_SHIFT) continue;

            const sim = cosineSimilarity(track.vectors[0], descriptor);
            if (sim >= SAME_TRACK_COSINE && sim > bestSim) {
              bestSim = sim;
              bestTrackIdx = tIdx;
            }
          }

          if (bestTrackIdx !== -1) {
            const track = tracks[bestTrackIdx];
            track.vectors.push(descriptor);
            track.cx = cx;
            track.cy = cy;
            if (area > track.maxArea) track.maxArea = area;
            usedTracks.add(bestTrackIdx);
          } else if (tracks.length < MAX_SCAN_FACES) {
            tracks.push({ vectors: [descriptor], cx, cy, maxArea: area });
            usedTracks.add(tracks.length - 1);
          }
        }

        if (frameIdx < SCAN_FRAMES - 1) {
          await new Promise((resolve) => setTimeout(resolve, FRAME_DELAY_MS));
        }
      }

      setScanStep(2);

      // Keep only stable tracks seen across >=2 frames (or fall back to the single largest face)
      const stableTracks = tracks.filter((t) => t.vectors.length >= 2);
      const selectedTracks =
        stableTracks.length > 0
          ? stableTracks
          : tracks.length > 0
            ? [[...tracks].sort((a, b) => b.maxArea - a.maxArea)[0]]
            : [];

      const embeddings = selectedTracks
        .map((track) => averageNormalizedEmbeddings(track.vectors))
        .filter((vec) => vec.length === FACE_EMBEDDING_DIM);

      if (embeddings.length === 0) {
        setScanError('No face detected. Face the light and center your face(s) in the frame.');
        setScanning(false);
        setScanStep(0);
        return;
      }

      await submitEmbeddingsMatch(embeddings, matchMode);
    } catch (err) {
      console.error('[FaceScanner] Scan failed:', err);
      setScanError('Scan failed. Keep still in clear lighting and try again.');
      setScanning(false);
      setScanStep(0);
    }
  }

  function handleIncomingFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setScanError('Please upload an image file (JPG, PNG, WebP, or HEIC).');
      return;
    }

    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
    }

    const nextUrl = URL.createObjectURL(file);
    previewUrlRef.current = nextUrl;
    uploadedFileRef.current = file;
    setUploadedPreviewUrl(nextUrl);
    setScanError('');

    if (modelsReady) {
      scanUploadedFile(file);
    }
  }

  function handleFileInputChange(e) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) {
      handleIncomingFile(file);
    }
  }

  function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    if (!isDraggingOver) setIsDraggingOver(true);
  }

  function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    if (e.currentTarget === e.target || !e.currentTarget.contains(e.relatedTarget)) {
      setIsDraggingOver(false);
    }
  }

  function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      handleIncomingFile(file);
    }
  }

  function handlePrimaryAction() {
    if (uploadedFileRef.current) {
      scanUploadedFile(uploadedFileRef.current);
    } else {
      handleLiveCameraScan();
    }
  }

  const isUploadMode = Boolean(uploadedPreviewUrl);
  const isReadyToScan = isUploadMode
    ? modelsReady && !scanning
    : modelsReady && cameraReady && !cameraError && !scanning;
  const activeStepLabel = SCAN_STEP_LABELS[scanStep] || SCAN_STEP_LABELS[1];

  return (
    <div className="relative min-h-dvh w-full overflow-x-hidden bg-[#09090B] text-zinc-100 flex flex-col">
      {/* Subtle dot-grid texture + quiet ambient top glow */}
      <div className="pointer-events-none fixed inset-0 bg-dot-grid" aria-hidden="true" />
      <div
        className="pointer-events-none fixed -top-44 left-1/2 -translate-x-1/2 w-[680px] h-[380px] rounded-full blur-[120px] opacity-15"
        style={{
          background:
            'radial-gradient(circle at 45% 45%, #6366F1 0%, #A855F7 50%, #22D3EE 90%, transparent 100%)',
        }}
        aria-hidden="true"
      />

      <main className="relative z-10 w-full max-w-md mx-auto px-4 py-8 sm:py-12 flex-1 flex flex-col items-center justify-center">
        {/* Minimal Header */}
        <header className="text-center mb-6">
          <h1 className="text-2xl sm:text-4xl font-bold tracking-tight bg-gradient-to-b from-white to-zinc-400 bg-clip-text text-transparent">
            Megha &amp; Shailendra
          </h1>
          <p className="mt-2 text-sm text-zinc-400">
            Take a selfie or upload a photo to find your photos.
          </p>
        </header>

        {/* Minimal Dark Glass Scanner Card */}
        <section
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`w-full rounded-2xl bg-white/[0.03] backdrop-blur-xl border p-3 sm:p-4 transition-colors ${
            isDraggingOver ? 'border-indigo-400/60 bg-indigo-500/[0.05]' : 'border-white/10'
          }`}
          aria-label="Face scanner and selfie upload"
        >
          {/* Preview Frame */}
          <div className="relative aspect-[3/4] sm:aspect-[4/3] w-full overflow-hidden rounded-xl bg-black border border-white/10">
            {isUploadMode ? (
              <img
                src={uploadedPreviewUrl}
                alt="Uploaded selfie preview"
                className="h-full w-full object-contain bg-black"
              />
            ) : (
              <>
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  onLoadedData={handleVideoReady}
                  onCanPlay={handleVideoReady}
                  className={`h-full w-full object-cover ${
                    facingMode === 'user' ? '-scale-x-100' : ''
                  }`}
                />

                {!cameraError && !cameraReady && (
                  <div className="absolute inset-0 skeleton-shimmer flex items-center justify-center">
                    <Camera className="w-6 h-6 text-zinc-500" />
                  </div>
                )}

                {cameraError && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center px-6 text-center bg-[#09090B]/95">
                    <AlertTriangle className="h-6 w-6 text-zinc-400 mb-2.5" />
                    <p className="text-xs text-zinc-300 max-w-xs leading-relaxed">
                      {cameraError}
                    </p>
                    <button
                      type="button"
                      onClick={() => setCameraAttempt((n) => n + 1)}
                      className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.1] border border-white/10 px-3 py-1.5 text-xs font-medium text-zinc-200 transition cursor-pointer"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      <span>Retry Camera</span>
                    </button>
                  </div>
                )}
              </>
            )}

            {/* Discreet top-right Flip / Use Camera pill */}
            {!scanning && (
              <button
                type="button"
                onClick={
                  isUploadMode
                    ? clearUploadedPhoto
                    : () => setFacingMode((prev) => (prev === 'user' ? 'environment' : 'user'))
                }
                aria-label={isUploadMode ? 'Switch back to live camera' : 'Flip camera'}
                className="absolute top-2.5 right-2.5 z-20 inline-flex items-center gap-1.5 rounded-full bg-black/55 hover:bg-black/75 backdrop-blur-md border border-white/15 px-2.5 py-1 text-[11px] font-medium text-zinc-200 transition cursor-pointer"
              >
                {isUploadMode ? (
                  <>
                    <Camera className="w-3.5 h-3.5" />
                    <span>Use Camera</span>
                  </>
                ) : (
                  <>
                    <SwitchCamera className="w-3.5 h-3.5" />
                    <span>Flip</span>
                  </>
                )}
              </button>
            )}

            {/* Drag-and-drop indicator */}
            {isDraggingOver && (
              <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center bg-black/70 backdrop-blur-xs">
                <p className="font-mono text-xs text-zinc-200">Drop photo to scan</p>
              </div>
            )}

            {/* Clean Laser Scan Overlay */}
            {scanning && (
              <div className="pointer-events-none absolute inset-0 z-10">
                <span className="absolute top-3 left-3 w-5 h-5 border-t-2 border-l-2 border-cyan-400/80 rounded-tl-md" />
                <span className="absolute top-3 right-3 w-5 h-5 border-t-2 border-r-2 border-cyan-400/80 rounded-tr-md" />
                <span className="absolute bottom-3 left-3 w-5 h-5 border-b-2 border-l-2 border-cyan-400/80 rounded-bl-md" />
                <span className="absolute bottom-3 right-3 w-5 h-5 border-b-2 border-r-2 border-cyan-400/80 rounded-br-md" />

                <div className="animate-laser-scan absolute inset-x-3 h-0.5 bg-gradient-to-r from-transparent via-cyan-300 to-transparent shadow-[0_0_14px_2px_rgba(34,211,238,0.75)]" />
              </div>
            )}
          </div>

          {/* Concise Monospace Status Line */}
          {(scanning || !modelsReady) && (
            <div className="mt-3 text-center" role="status" aria-live="polite">
              <p className="font-mono text-xs text-zinc-400">
                {scanning ? activeStepLabel : 'Loading AI model...'}
              </p>
            </div>
          )}

          {/* Error Banner */}
          {scanError && (
            <div
              role="alert"
              className="mt-3 flex items-start gap-2 rounded-xl bg-rose-500/10 border border-rose-400/25 px-3 py-2 text-xs text-rose-200"
            >
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              <span>{scanError}</span>
            </div>
          )}

          {/* Clean Primary + Secondary Actions */}
          <div className="mt-3 flex flex-col sm:flex-row gap-2">
            <button
              type="button"
              onClick={handlePrimaryAction}
              disabled={!isReadyToScan}
              className="flex-1 inline-flex items-center justify-center gap-2 rounded-xl bg-white hover:bg-zinc-200 text-zinc-950 px-4 py-3 text-sm font-semibold transition disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
            >
              <ScanFace className="w-4 h-4" />
              <span>{isUploadMode ? 'Scan Photo' : 'Find My Photos'}</span>
            </button>

            <input
              ref={uploadInputRef}
              type="file"
              accept="image/*"
              onChange={handleFileInputChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => uploadInputRef.current?.click()}
              disabled={!modelsReady || scanning}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 px-4 py-3 text-sm font-medium text-zinc-200 transition disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
            >
              <Upload className="w-4 h-4" />
              <span>Upload Photo</span>
            </button>
          </div>

          {/* Quiet Inline Multi-Face Mode Switch */}
          <div className="mt-3 flex items-center justify-center gap-1.5 text-xs">
            <span className="text-zinc-500 mr-1">Match:</span>
            <button
              type="button"
              onClick={() => setMatchMode('any')}
              disabled={scanning}
              className={`rounded-full px-2.5 py-1 transition cursor-pointer ${
                matchMode === 'any'
                  ? 'bg-white/10 text-zinc-100 font-medium'
                  : 'text-zinc-500 hover:text-zinc-300'
              }`}
            >
              Anyone
            </button>
            <button
              type="button"
              onClick={() => setMatchMode('all')}
              disabled={scanning}
              className={`rounded-full px-2.5 py-1 transition cursor-pointer ${
                matchMode === 'all'
                  ? 'bg-white/10 text-zinc-100 font-medium'
                  : 'text-zinc-500 hover:text-zinc-300'
              }`}
            >
              Together
            </button>
          </div>
        </section>

        <footer className="mt-5 text-center">
          <p className="font-mono text-[11px] text-zinc-500">
            On-device matching &bull; Photos are never saved
          </p>
        </footer>
      </main>
    </div>
  );
}
