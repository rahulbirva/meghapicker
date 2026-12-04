import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  Check,
  RefreshCw,
  ScanFace,
  Sparkles,
  SwitchCamera,
  Upload,
  Users,
  X,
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

const SCAN_STEPS = [
  { id: 1, label: 'Detecting face...' },
  { id: 2, label: 'Extracting facial embeddings...' },
  { id: 3, label: 'Matching gallery...' },
];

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

  const [modelStage, setModelStage] = useState('LOADING MODELS');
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
        await loadFaceEngine((stage) => {
          if (active) setModelStage(stage);
        });
        if (!active) return;

        setModelsReady(true);
        setModelStage('MODELS READY');
      } catch (err) {
        if (!active) return;
        console.error('[FaceScanner] Model initialization failed:', err);
        setModelStage('MODEL ERROR');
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
          'Live camera is unavailable here. Upload a selfie instead or open over HTTPS.'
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
          setCameraError(
            'Camera permission was denied. Allow access and tap Retry Camera, or upload a photo below.'
          );
        } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
          setCameraError('No camera detected on this device. Upload a photo to scan.');
        } else if (name === 'NotReadableError' || name === 'TrackStartError') {
          setCameraError(
            'Camera is busy in another app. Close it and tap Retry Camera, or upload a photo.'
          );
        } else {
          setCameraError(
            'Unable to access camera. Check permissions or upload a photo directly.'
          );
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

  const activeStepObj = SCAN_STEPS.find((s) => s.id === scanStep) || SCAN_STEPS[0];

  const statusPillText = scanning
    ? activeStepObj.label
    : !modelsReady
      ? modelStage
      : isUploadMode
        ? 'PHOTO LOADED • READY TO SCAN'
        : cameraError
          ? 'CAMERA UNAVAILABLE'
          : !cameraReady
            ? 'STARTING CAMERA'
            : 'ON-DEVICE VISION READY';

  const pillDotClass = scanning
    ? 'bg-cyan-400 animate-ping'
    : !modelsReady || (!isUploadMode && !cameraReady && !cameraError)
      ? 'bg-indigo-400 animate-pulse'
      : cameraError && !isUploadMode
        ? 'bg-amber-400'
        : 'bg-emerald-400';

  return (
    <div className="relative min-h-dvh w-full overflow-x-hidden bg-[#09090B] text-zinc-100 flex flex-col justify-between">
      {/* Dot-grid background texture + hero ambient radial glow */}
      <div className="pointer-events-none fixed inset-0 bg-dot-grid opacity-80" aria-hidden="true" />
      <div
        className="pointer-events-none fixed -top-40 left-1/2 -translate-x-1/2 w-[860px] h-[520px] rounded-full blur-[130px] opacity-35"
        style={{
          background:
            'radial-gradient(circle at 35% 40%, #6366F1 0%, #A855F7 42%, #22D3EE 80%, transparent 100%)',
        }}
        aria-hidden="true"
      />

      <main className="relative z-10 w-full max-w-xl mx-auto px-4 pt-6 pb-8 sm:px-6 sm:pt-10 sm:pb-12 flex-1 flex flex-col items-center justify-center">
        {/* Top Glowing Status Pill */}
        <div className="mb-5 inline-flex items-center gap-2.5 rounded-full bg-white/[0.04] backdrop-blur-xl border border-white/10 px-3.5 py-1.5 shadow-[0_0_24px_-6px_rgba(99,102,241,0.45)]">
          <span className="relative flex h-2 w-2" aria-hidden="true">
            <span className="absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75 animate-ping" />
            <span className="relative inline-flex rounded-full h-2 w-2 bg-cyan-400" />
          </span>
          <span className="font-mono text-[11px] font-medium tracking-wider uppercase text-zinc-200">
            AI Face Recognition &bull; On-Device
          </span>
        </div>

        {/* Hero Headline */}
        <header className="text-center mb-6 sm:mb-7 max-w-lg">
          <h1 className="text-3xl sm:text-5xl font-bold tracking-tight bg-gradient-to-b from-white via-zinc-100 to-zinc-400 bg-clip-text text-transparent">
            Megha &amp; Shailendra
          </h1>
          <p className="mt-2.5 text-sm sm:text-base text-zinc-400 leading-relaxed">
            Take a quick selfie or drop a photo to surface every moment of you from the wedding archive.
          </p>
          {typeof indexedPhotos === 'number' && indexedPhotos > 0 && (
            <p className="mt-2.5 inline-flex items-center gap-1.5 font-mono text-[11px] text-zinc-400">
              <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
              <span>{indexedPhotos.toLocaleString()} indexed photos</span>
              <span className="text-zinc-600">&bull;</span>
              <span>Up to 5 faces per scan</span>
            </p>
          )}
        </header>

        {/* Centered Spotlight Glass Card */}
        <section
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`spotlight-card w-full rounded-3xl bg-white/[0.03] backdrop-blur-xl border border-white/10 p-3.5 sm:p-5 shadow-[0_24px_80px_-20px_rgba(0,0,0,0.85)] transition-all duration-300 ${
            isDraggingOver
              ? 'spotlight-card-active bg-indigo-500/[0.06] scale-[1.01]'
              : 'hover:bg-white/[0.04]'
          }`}
          aria-label="Face scanner and selfie upload"
        >
          {/* Card Top Bar: Mode status + Camera flip / Upload switch */}
          <div className="mb-3 flex items-center justify-between gap-2">
            <div className="inline-flex items-center gap-2 rounded-full bg-black/40 border border-white/10 px-3 py-1">
              <span className={`w-1.5 h-1.5 rounded-full ${pillDotClass}`} />
              <span className="font-mono text-[10px] sm:text-[11px] tracking-wide uppercase text-zinc-300 truncate max-w-[200px] sm:max-w-none">
                {statusPillText}
              </span>
            </div>

            {isUploadMode ? (
              <button
                type="button"
                onClick={clearUploadedPhoto}
                disabled={scanning}
                className="inline-flex items-center gap-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 px-3 py-1 text-[11px] font-medium text-zinc-200 transition disabled:opacity-40 cursor-pointer"
              >
                <Camera className="w-3.5 h-3.5 text-cyan-400" />
                <span>Use Camera</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => {
                  setFacingMode((prev) => (prev === 'user' ? 'environment' : 'user'));
                }}
                disabled={scanning}
                className="inline-flex items-center gap-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 px-3 py-1 text-[11px] font-medium text-zinc-200 transition disabled:opacity-40 cursor-pointer"
                aria-label="Switch front or back camera"
              >
                <SwitchCamera className="w-3.5 h-3.5 text-indigo-400" />
                <span>Flip</span>
              </button>
            )}
          </div>

          {/* Preview Frame (Camera Feed or Uploaded Selfie Preview) */}
          <div className="relative aspect-[3/4] sm:aspect-[4/3] w-full overflow-hidden rounded-2xl bg-[#050507] border border-white/10">
            {isUploadMode ? (
              <img
                src={uploadedPreviewUrl}
                alt="Uploaded selfie preview"
                className="h-full w-full object-contain bg-black/60"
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
                  <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#09090B]/90 backdrop-blur-sm">
                    <div className="h-12 w-12 rounded-2xl skeleton-shimmer border border-white/10 flex items-center justify-center">
                      <Camera className="w-5 h-5 text-indigo-400" />
                    </div>
                    <p className="font-mono text-xs text-zinc-400">
                      Initializing camera optics...
                    </p>
                  </div>
                )}

                {cameraError && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center px-6 text-center bg-[#09090B]/95 backdrop-blur-md">
                    <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-white/[0.04] border border-white/10 text-amber-400">
                      <AlertTriangle className="h-6 w-6" />
                    </div>
                    <p className="text-sm font-semibold text-zinc-100">Camera unavailable</p>
                    <p className="mt-1.5 text-xs text-zinc-400 max-w-xs leading-relaxed">
                      {cameraError}
                    </p>
                    <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                      <button
                        type="button"
                        onClick={() => setCameraAttempt((n) => n + 1)}
                        className="inline-flex items-center gap-2 rounded-xl bg-white/[0.06] hover:bg-white/[0.1] border border-white/10 px-3.5 py-2 text-xs font-medium text-zinc-100 transition cursor-pointer"
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                        <span>Retry Camera</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => uploadInputRef.current?.click()}
                        className="inline-flex items-center gap-2 rounded-xl bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-400/30 px-3.5 py-2 text-xs font-medium text-indigo-200 transition cursor-pointer"
                      >
                        <Upload className="w-3.5 h-3.5" />
                        <span>Upload Photo</span>
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}

            {/* Drag-and-drop overlay */}
            {isDraggingOver && (
              <div className="pointer-events-none absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-indigo-950/70 backdrop-blur-sm border-2 border-dashed border-cyan-400/80 rounded-2xl">
                <Upload className="w-8 h-8 text-cyan-300 animate-bounce" />
                <p className="font-mono text-xs uppercase tracking-wider text-cyan-200">
                  Drop selfie to scan
                </p>
              </div>
            )}

            {/* Glowing Corner Brackets + Horizontal Laser Scan-Line while scanning */}
            {scanning && (
              <div className="pointer-events-none absolute inset-0 z-10 bg-indigo-950/20">
                {/* Glowing Corner Brackets */}
                <span className="absolute top-3 left-3 w-7 h-7 border-t-2 border-l-2 border-cyan-400 rounded-tl-lg shadow-[0_0_12px_rgba(34,211,238,0.85)]" />
                <span className="absolute top-3 right-3 w-7 h-7 border-t-2 border-r-2 border-cyan-400 rounded-tr-lg shadow-[0_0_12px_rgba(34,211,238,0.85)]" />
                <span className="absolute bottom-3 left-3 w-7 h-7 border-b-2 border-l-2 border-cyan-400 rounded-bl-lg shadow-[0_0_12px_rgba(34,211,238,0.85)]" />
                <span className="absolute bottom-3 right-3 w-7 h-7 border-b-2 border-r-2 border-cyan-400 rounded-br-lg shadow-[0_0_12px_rgba(34,211,238,0.85)]" />

                {/* Sweeping Glowing Horizontal Laser */}
                <div className="animate-laser-scan absolute inset-x-3 h-0.5 bg-gradient-to-r from-transparent via-cyan-300 to-transparent shadow-[0_0_18px_4px_rgba(34,211,238,0.85)]">
                  <div className="h-8 -mt-4 w-full bg-gradient-to-b from-cyan-400/20 via-indigo-500/10 to-transparent blur-sm" />
                </div>
              </div>
            )}

            {/* Subtle alignment guide when idle */}
            {!scanning && (isUploadMode || (cameraReady && !cameraError)) && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <div className="w-[62%] max-w-[230px] aspect-[3/4] rounded-[2rem] border border-white/15 shadow-[inset_0_0_32px_rgba(99,102,241,0.12)]" />
              </div>
            )}

            {/* Remove uploaded preview badge */}
            {isUploadMode && !scanning && (
              <button
                type="button"
                onClick={clearUploadedPhoto}
                className="absolute top-3 right-3 z-20 inline-flex items-center justify-center h-8 w-8 rounded-full bg-black/60 hover:bg-black/80 backdrop-blur-md border border-white/15 text-zinc-200 transition cursor-pointer"
                aria-label="Clear uploaded photo"
              >
                <X className="w-4 h-4" />
              </button>
            )}
          </div>

          {/* Stepped Monospace Status Indicator during AI Processing */}
          {scanning ? (
            <div
              className="mt-3.5 rounded-2xl bg-black/50 border border-white/10 px-3.5 py-3 space-y-2"
              role="status"
              aria-live="polite"
            >
              {SCAN_STEPS.map((step) => {
                const isDone = scanStep > step.id;
                const isActive = scanStep === step.id;
                return (
                  <div
                    key={step.id}
                    className={`flex items-center justify-between font-mono text-xs transition-colors ${
                      isActive
                        ? 'text-cyan-300'
                        : isDone
                          ? 'text-emerald-400'
                          : 'text-zinc-600'
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      {isDone ? (
                        <Check className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                      ) : isActive ? (
                        <span className="relative flex h-2 w-2 mx-0.5 shrink-0">
                          <span className="absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75 animate-ping" />
                          <span className="relative inline-flex rounded-full h-2 w-2 bg-cyan-400" />
                        </span>
                      ) : (
                        <span className="w-2 h-2 mx-0.5 rounded-full bg-zinc-700 shrink-0" />
                      )}
                      <span>{step.label}</span>
                    </div>
                    <span className="text-[10px] uppercase tracking-wider opacity-75">
                      {isDone ? 'OK' : isActive ? 'RUN' : 'WAIT'}
                    </span>
                  </div>
                );
              })}
            </div>
          ) : (
            /* Multi-face match mode selector */
            <div className="mt-3.5 flex items-center justify-between gap-2 rounded-2xl bg-white/[0.03] border border-white/10 p-1.5">
              <div className="flex items-center gap-1.5 pl-2 text-xs text-zinc-400">
                <Users className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                <span className="hidden sm:inline">Multi-face mode</span>
                <span className="sm:hidden">Faces</span>
              </div>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setMatchMode('any')}
                  className={`rounded-xl px-2.5 py-1.5 text-[11px] font-medium transition cursor-pointer ${
                    matchMode === 'any'
                      ? 'bg-indigo-500/25 text-white border border-indigo-400/40 shadow-[0_0_16px_-4px_rgba(99,102,241,0.5)]'
                      : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
                  }`}
                >
                  Anyone in frame
                </button>
                <button
                  type="button"
                  onClick={() => setMatchMode('all')}
                  className={`rounded-xl px-2.5 py-1.5 text-[11px] font-medium transition cursor-pointer ${
                    matchMode === 'all'
                      ? 'bg-indigo-500/25 text-white border border-indigo-400/40 shadow-[0_0_16px_-4px_rgba(99,102,241,0.5)]'
                      : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
                  }`}
                >
                  Together only
                </button>
              </div>
            </div>
          )}

          {/* Error Banner */}
          {scanError && (
            <div
              role="alert"
              className="mt-3 flex items-start gap-2.5 rounded-2xl bg-rose-500/10 border border-rose-400/30 px-3.5 py-2.5 text-xs text-rose-200"
            >
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              <span>{scanError}</span>
            </div>
          )}

          {/* Primary Gradient CTA + Secondary Upload Glass Button */}
          <div className="mt-3.5 flex flex-col sm:flex-row gap-2.5">
            <button
              type="button"
              onClick={handlePrimaryAction}
              disabled={!isReadyToScan}
              className="relative flex-1 inline-flex items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-indigo-500 via-violet-500 to-cyan-500 px-5 py-3.5 text-sm font-semibold text-white shadow-[0_0_28px_-4px_rgba(99,102,241,0.65)] hover:shadow-[0_0_36px_-2px_rgba(34,211,238,0.65)] hover:brightness-110 active:scale-[0.99] transition-all disabled:opacity-45 disabled:shadow-none disabled:cursor-not-allowed cursor-pointer"
            >
              <ScanFace className="w-4 h-4" />
              <span>
                {scanning
                  ? activeStepObj.label
                  : !modelsReady
                    ? 'Preparing AI Engine...'
                    : isUploadMode
                      ? 'Scan This Photo'
                      : 'Find My Photos'}
              </span>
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
              className="inline-flex items-center justify-center gap-2 rounded-2xl bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 px-4 py-3.5 text-sm font-medium text-zinc-200 transition disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer"
            >
              <Upload className="w-4 h-4 text-cyan-400" />
              <span>{isUploadMode ? 'Another Photo' : 'Upload Photo'}</span>
            </button>
          </div>
        </section>

        {/* Privacy note */}
        <footer className="mt-5 text-center">
          <p className="font-mono text-[11px] text-zinc-500">
            Face vectors stay in memory for matching only &bull; never uploaded or saved
          </p>
        </footer>
      </main>
    </div>
  );
}
