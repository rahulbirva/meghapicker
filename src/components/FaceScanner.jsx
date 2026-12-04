import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, Camera, RefreshCw, ScanFace, SwitchCamera } from 'lucide-react';
import { cosineSimilarity } from '../../lib/matcher.js';
import {
  FACE_EMBEDDING_DIM,
  averageNormalizedEmbeddings,
  detectFacesWithDescriptors,
  isFiniteNonZeroDescriptor,
  loadFaceEngine,
} from '../lib/faceEngine.js';

const SCAN_FRAMES = 2;
const FRAME_DELAY_MS = 100;
const MAX_SCAN_FACES = 5;
const MAX_SCAN_EDGE_PX = 640;
const MIN_SCAN_CONFIDENCE = 0.42;
const MIN_SCAN_FACE_PX = 24;
const MIN_SCAN_FACE_RATIO = 0.04;
const SAME_TRACK_COSINE = 0.45;
const MAX_TRACK_CENTER_SHIFT = 0.28;
const CAMERA_SWITCH_SETTLE_MS = 180;

async function acquireCameraStream(facingMode) {
  const attempts = [
    {
      video: {
        facingMode: { exact: facingMode },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    },
    {
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    },
    { video: true, audio: false },
  ];

  let lastErr = null;
  for (let i = 0; i < attempts.length; i++) {
    try {
      return await navigator.mediaDevices.getUserMedia(attempts[i]);
    } catch (err) {
      lastErr = err;
      const name = err?.name || '';
      // Do not keep retrying if camera permission was explicitly denied
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
        throw err;
      }
    }
  }
  throw lastErr;
}

function HeartSvg({ className = 'w-4 h-4', filled = true }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill={filled ? 'currentColor' : 'none'}
      stroke={filled ? 'none' : 'currentColor'}
      strokeWidth={filled ? undefined : 1.75}
      className={className}
      aria-hidden="true"
    >
      <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z" />
    </svg>
  );
}

export default function FaceScanner({
  indexedPhotos,
  onMatchComplete,
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  const [modelStage, setModelStage] = useState('LOADING MODELS');
  const [modelsReady, setModelsReady] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [scanError, setScanError] = useState('');
  const [scanning, setScanning] = useState(false);
  const [scanPhase, setScanPhase] = useState('');
  const [cameraAttempt, setCameraAttempt] = useState(0);
  const [facingMode, setFacingMode] = useState('user');
  const [matchMode, setMatchMode] = useState('any');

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

  const hasMountedCameraRef = useRef(false);

  // Request camera and bind stream to <video>
  useEffect(() => {
    let active = true;
    let readyTimer = null;

    async function startCamera() {
      stopCameraTracks();
      setCameraError('');
      setCameraReady(false);
      setScanError('');

      if (
        typeof navigator === 'undefined' ||
        !navigator.mediaDevices ||
        typeof navigator.mediaDevices.getUserMedia !== 'function'
      ) {
        setCameraError(
          'Camera access is unavailable. Open this site over HTTPS (or localhost) in a modern browser.'
        );
        return;
      }

      // Give mobile camera HAL time to release the previous lens when flipping or retrying
      if (hasMountedCameraRef.current) {
        await new Promise((resolve) => setTimeout(resolve, CAMERA_SWITCH_SETTLE_MS));
        if (!active) return;
      }
      hasMountedCameraRef.current = true;

      try {
        const stream = await acquireCameraStream(facingMode);

        if (!active) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;
        const videoEl = videoRef.current;
        if (videoEl) {
          videoEl.srcObject = stream;
          const checkReady = () => {
            if (!active || !videoEl) return false;
            if (videoEl.readyState >= 2 && videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
              setCameraReady(true);
              if (readyTimer) {
                clearInterval(readyTimer);
                readyTimer = null;
              }
              return true;
            }
            return false;
          };

          videoEl.play().then(checkReady).catch(() => {});
          if (!checkReady()) {
            readyTimer = setInterval(() => {
              if (!active) {
                clearInterval(readyTimer);
                readyTimer = null;
                return;
              }
              if (videoEl.paused) {
                videoEl.play().catch(() => {});
              }
              checkReady();
            }, 100);
          }
        }
      } catch (err) {
        if (!active) return;
        const name = err?.name || '';
        if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
          setCameraError(
            'Camera permission was denied. Allow camera access in your browser settings and tap Retry Camera.'
          );
        } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
          setCameraError('No camera was detected on this device.');
        } else if (name === 'NotReadableError' || name === 'TrackStartError') {
          setCameraError(
            'Your camera is currently in use by another app. Close the other app and tap Retry Camera.'
          );
        } else {
          setCameraError(
            'Unable to access camera. Ensure camera permissions are enabled over HTTPS.'
          );
        }
      }
    }

    startCamera();

    return () => {
      active = false;
      if (readyTimer) {
        clearInterval(readyTimer);
        readyTimer = null;
      }
      stopCameraTracks();
    };
  }, [cameraAttempt, facingMode, stopCameraTracks]);

  const handleVideoReady = () => {
    const videoEl = videoRef.current;
    if (videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      setCameraReady(true);
    }
  };

  async function handleScan() {
    if (!modelsReady || !cameraReady || scanning) {
      return;
    }

    const videoEl = videoRef.current;
    if (videoEl && videoEl.paused) {
      await videoEl.play().catch(() => {});
    }
    if (!videoEl || videoEl.readyState < 2 || videoEl.videoWidth === 0) {
      setScanError('Camera feed is not ready yet. Wait a moment and try again.');
      return;
    }

    setScanning(true);
    setScanPhase('Detecting face...');
    setScanError('');

    try {
      let canvas = canvasRef.current;
      if (!canvas) {
        canvas = document.createElement('canvas');
        canvasRef.current = canvas;
      }

      const scale = Math.min(
        1,
        MAX_SCAN_EDGE_PX / Math.max(videoEl.videoWidth, videoEl.videoHeight)
      );
      canvas.width = Math.max(1, Math.round(videoEl.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(videoEl.videoHeight * scale));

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
              isFiniteNonZeroDescriptor(det?.descriptor)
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
          const detScore = det.detection?.score || 0;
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

            const lastVector = track.vectors[track.vectors.length - 1];
            const sim = cosineSimilarity(lastVector, descriptor);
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
            if (detScore > track.maxScore) track.maxScore = detScore;
            usedTracks.add(bestTrackIdx);
          } else if (tracks.length < MAX_SCAN_FACES) {
            tracks.push({ vectors: [descriptor], cx, cy, maxArea: area, maxScore: detScore });
            usedTracks.add(tracks.length - 1);
          }
        }

        if (frameIdx < SCAN_FRAMES - 1) {
          await new Promise((resolve) => setTimeout(resolve, FRAME_DELAY_MS));
        }
      }

      // Prefer multi-frame tracks; fall back to high-confidence tracks or the largest detected face
      const stableTracks = tracks
        .filter((t) => t.vectors.length >= 2)
        .sort((a, b) => b.maxArea - a.maxArea);
      const confidentSingleTracks = tracks
        .filter((t) => t.maxScore >= 0.48)
        .sort((a, b) => b.maxArea - a.maxArea);
      const selectedTracks =
        stableTracks.length > 0
          ? stableTracks
          : confidentSingleTracks.length > 0
            ? confidentSingleTracks
            : tracks.length > 0
              ? [[...tracks].sort((a, b) => b.maxArea - a.maxArea)[0]]
              : [];

      const embeddings = selectedTracks
        .map((track) => averageNormalizedEmbeddings(track.vectors))
        .filter((vec) => vec.length === FACE_EMBEDDING_DIM);

      if (embeddings.length === 0) {
        setScanError('No face detected. Face the light and center your face(s) in the frame.');
        setScanning(false);
        setScanPhase('');
        return;
      }

      setScanPhase('Matching photos...');
      const response = await fetch('/api/match', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'match',
          embeddings,
          matchMode,
        }),
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        setScanError(data.error || 'Matching request failed. Please try again.');
        setScanning(false);
        setScanPhase('');
        return;
      }

      stopCameraTracks();
      onMatchComplete(
        Array.isArray(data.matches) ? data.matches : [],
        typeof data.totalIndexed === 'number' ? data.totalIndexed : indexedPhotos,
        {
          scannedFaces:
            typeof data.scannedFaces === 'number' ? data.scannedFaces : embeddings.length,
          matchMode: data.matchMode === 'all' ? 'all' : matchMode,
        }
      );
    } catch (err) {
      console.error('[FaceScanner] Scan failed:', err);
      setScanError('Scan failed. Keep still in clear lighting and try again.');
      setScanning(false);
      setScanPhase('');
    }
  }

  const isReadyToScan = modelsReady && cameraReady && !cameraError && !scanning;
  const statusLabel = cameraError
    ? 'CAMERA BLOCKED'
    : !modelsReady
      ? modelStage
      : !cameraReady
        ? 'STARTING CAMERA'
        : scanning
          ? 'ANALYZING FACE'
          : 'CAMERA READY';

  return (
    <div className="min-h-dvh w-full bg-gradient-to-b from-[#FFE6EC] via-[#FFF7F8] to-[#FFFBFB] text-[#2A0D13] flex flex-col px-3.5 pt-[max(0.875rem,env(safe-area-inset-top))] pb-[max(1rem,env(safe-area-inset-bottom))] sm:px-6 sm:py-5">
      <header className="max-w-lg w-full mx-auto text-center space-y-1 sm:space-y-2 pb-2.5 sm:pb-4">
        <div className="inline-flex items-center gap-1.5 px-3 py-0.5 sm:py-1 rounded-full bg-white border border-[#F3D1D8] shadow-xs">
          <HeartSvg className="w-3 h-3 text-[#C81E3A]" />
          <span className="text-[10px] sm:text-[11px] font-semibold uppercase tracking-[0.18em] text-[#C81E3A]">
            Wedding Photo Finder
          </span>
          <HeartSvg className="w-3 h-3 text-[#C81E3A]" />
        </div>

        <h1 className="font-display text-xl sm:text-3xl font-bold tracking-tight text-[#2A0D13]">
          Megha
          <HeartSvg className="w-4 h-4 sm:w-6 sm:h-6 text-[#C81E3A] inline-block mx-1.5 sm:mx-2 -mt-1 animate-heart-pulse" />
          Shailendra
        </h1>

        <div className="flex flex-wrap items-center justify-center gap-2 text-xs text-[#784B54]">
          <span>Scan your face to find your photos</span>
          <span className="text-[#E5B8C2]" aria-hidden="true">
            •
          </span>
          <span className="font-semibold text-[#C81E3A]">
            {indexedPhotos} {indexedPhotos === 1 ? 'Photo' : 'Photos'}
          </span>
        </div>
      </header>

      <main className="max-w-lg w-full mx-auto flex-1 flex flex-col justify-center">
        <div className="relative bg-white border border-[#F3D1D8] rounded-3xl p-3.5 sm:p-6 shadow-[0_18px_45px_-20px_rgba(200,30,58,0.22)]">
          {/* Top bar */}
          <div className="flex items-center justify-between gap-2 mb-2.5 sm:mb-3.5">
            <div className="flex items-center gap-1.5 text-[#C81E3A] min-w-0">
              <HeartSvg className="w-3.5 h-3.5 shrink-0" />
              <span className="text-[11px] sm:text-xs font-semibold uppercase tracking-widest text-[#784B54] truncate">
                Live Face Scan
              </span>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => setFacingMode((m) => (m === 'user' ? 'environment' : 'user'))}
                disabled={scanning}
                aria-label="Switch front or back camera"
                className="min-h-[36px] px-2.5 rounded-full bg-[#FFF3F5] hover:bg-[#FFE4E9] disabled:opacity-50 border border-[#F3D1D8] text-[#C81E3A] text-[11px] font-semibold flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed"
              >
                <SwitchCamera className="w-3.5 h-3.5" />
                <span>Flip</span>
              </button>

              <span
                className={`font-mono text-[10px] sm:text-[11px] font-semibold uppercase tracking-wider px-2.5 py-1 rounded-full border ${
                  isReadyToScan
                    ? 'border-[#C81E3A]/30 text-[#C81E3A] bg-[#FFF1F3]'
                    : cameraError
                      ? 'border-red-300 text-red-700 bg-red-50'
                      : 'border-[#F3D1D8] text-[#784B54] bg-[#FFF8F9]'
                }`}
              >
                {statusLabel}
              </span>
            </div>
          </div>

          {/* Heart garland divider above camera */}
          <div className="flex items-center justify-center gap-2 mb-2.5 sm:mb-3" aria-hidden="true">
            <span className="h-px flex-1 bg-gradient-to-r from-transparent to-[#F3D1D8]" />
            <HeartSvg className="w-2.5 h-2.5 text-[#F43F5E]/60" />
            <HeartSvg className="w-3.5 h-3.5 text-[#C81E3A]" />
            <HeartSvg className="w-2.5 h-2.5 text-[#F43F5E]/60" />
            <span className="h-px flex-1 bg-gradient-to-l from-transparent to-[#F3D1D8]" />
          </div>

          {/* Camera wrapper with decorative outer hearts */}
          <div className="relative mx-1.5 sm:mx-0">
            {/* 4 outer corner heart medallions */}
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -top-2.5 -left-2.5 z-20 w-7 h-7 rounded-full bg-white border border-[#F3D1D8] shadow-sm flex items-center justify-center text-[#C81E3A]"
            >
              <HeartSvg className="w-3.5 h-3.5" />
            </div>
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -top-2.5 -right-2.5 z-20 w-7 h-7 rounded-full bg-white border border-[#F3D1D8] shadow-sm flex items-center justify-center text-[#C81E3A]"
            >
              <HeartSvg className="w-3.5 h-3.5" />
            </div>
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -bottom-2.5 -left-2.5 z-20 w-7 h-7 rounded-full bg-white border border-[#F3D1D8] shadow-sm flex items-center justify-center text-[#C81E3A]"
            >
              <HeartSvg className="w-3.5 h-3.5" />
            </div>
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -bottom-2.5 -right-2.5 z-20 w-7 h-7 rounded-full bg-white border border-[#F3D1D8] shadow-sm flex items-center justify-center text-[#C81E3A]"
            >
              <HeartSvg className="w-3.5 h-3.5" />
            </div>

            {/* Side heart accents on larger viewports */}
            <div
              aria-hidden="true"
              className="pointer-events-none hidden sm:flex absolute top-1/2 -left-3 -translate-y-1/2 z-20 w-6 h-6 rounded-full bg-[#FFF1F3] border border-[#F3D1D8] items-center justify-center text-[#E11D48]"
            >
              <HeartSvg className="w-3 h-3" />
            </div>
            <div
              aria-hidden="true"
              className="pointer-events-none hidden sm:flex absolute top-1/2 -right-3 -translate-y-1/2 z-20 w-6 h-6 rounded-full bg-[#FFF1F3] border border-[#F3D1D8] items-center justify-center text-[#E11D48]"
            >
              <HeartSvg className="w-3 h-3" />
            </div>

            {/* Camera viewport */}
            <div className="relative w-full aspect-square max-h-[44dvh] sm:max-h-none mx-auto bg-[#FFF3F5] border-2 border-[#E11D48]/30 rounded-2xl overflow-hidden">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                onLoadedMetadata={handleVideoReady}
                onLoadedData={handleVideoReady}
                onCanPlay={handleVideoReady}
                onPlaying={handleVideoReady}
                onTimeUpdate={handleVideoReady}
                style={{ transform: facingMode === 'user' ? 'scaleX(-1)' : 'none' }}
                className={`w-full h-full object-cover transition-opacity duration-300 ${
                  cameraReady && !cameraError ? 'opacity-100' : 'opacity-0'
                }`}
              />

              {/* Clean 4 corner viewfinder brackets */}
              {!cameraError && (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-5 sm:p-7">
                  <div className="relative w-full h-full">
                    <div className="absolute top-0 left-0 w-7 h-7 border-t-2 border-l-2 border-white/90 rounded-tl-lg" />
                    <div className="absolute top-0 right-0 w-7 h-7 border-t-2 border-r-2 border-white/90 rounded-tr-lg" />
                    <div className="absolute bottom-0 left-0 w-7 h-7 border-b-2 border-l-2 border-white/90 rounded-bl-lg" />
                    <div className="absolute bottom-0 right-0 w-7 h-7 border-b-2 border-r-2 border-white/90 rounded-br-lg" />
                  </div>
                </div>
              )}

              {/* Loading overlay while camera or models warm up */}
              {!cameraError && (!cameraReady || !modelsReady) && (
                <div className="absolute inset-0 bg-white/90 backdrop-blur-xs flex flex-col items-center justify-center p-6 text-center">
                  <div className="w-12 h-12 rounded-full bg-[#FFF1F3] border border-[#F3D1D8] flex items-center justify-center mb-3 text-[#C81E3A]">
                    <Camera className="w-6 h-6" />
                  </div>
                  <p className="font-mono text-xs font-semibold uppercase tracking-widest text-[#2A0D13]">
                    {!modelsReady ? modelStage : 'CONNECTING CAMERA'}
                  </p>
                  <p className="text-xs text-[#784B54] mt-2 max-w-xs">
                    First visit caches compact AI models locally in your browser.
                  </p>
                </div>
              )}

              {/* Camera permission / hardware error state */}
              {cameraError && (
                <div className="absolute inset-0 bg-[#FFF8F9] flex flex-col items-center justify-center p-6 text-center">
                  <div className="w-12 h-12 rounded-full bg-[#FFE4E9] border border-[#F3D1D8] flex items-center justify-center mb-3 text-[#C81E3A]">
                    <AlertTriangle className="w-6 h-6" />
                  </div>
                  <p className="text-sm font-semibold text-[#2A0D13] mb-2">Camera unavailable</p>
                  <p className="text-xs text-[#784B54] leading-relaxed max-w-xs mb-5">
                    {cameraError}
                  </p>
                  <button
                    type="button"
                    onClick={() => setCameraAttempt((n) => n + 1)}
                    className="min-h-[44px] px-5 bg-[#C81E3A] hover:bg-[#A6162F] text-white font-semibold text-xs uppercase tracking-wider rounded-full flex items-center gap-2 cursor-pointer shadow-sm"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    <span>Retry Camera</span>
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Bottom heart divider */}
          <div className="flex items-center justify-center gap-2 mt-2.5 sm:mt-3.5" aria-hidden="true">
            <span className="h-px flex-1 bg-gradient-to-r from-transparent to-[#F3D1D8]" />
            <HeartSvg className="w-2.5 h-2.5 text-[#F43F5E]/50" />
            <HeartSvg className="w-3 h-3 text-[#C81E3A]" />
            <HeartSvg className="w-2.5 h-2.5 text-[#F43F5E]/50" />
            <span className="h-px flex-1 bg-gradient-to-l from-transparent to-[#F3D1D8]" />
          </div>

          {scanError && (
            <div
              role="alert"
              className="mt-3 bg-[#FFF1F3] border border-[#F43F5E]/40 text-[#9F1239] text-xs px-3.5 py-2.5 rounded-xl leading-relaxed"
            >
              {scanError}
            </div>
          )}

          <div className="mt-3 sm:mt-4 space-y-2.5 sm:space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1.5 sm:gap-2">
              <span className="text-[11px] sm:text-xs font-medium text-[#784B54]">
                Multi-face mode
              </span>
              <div className="grid grid-cols-2 w-full sm:w-auto sm:inline-flex rounded-full border border-[#F3D1D8] bg-[#FFF3F5] p-0.5">
                <button
                  type="button"
                  onClick={() => setMatchMode('any')}
                  aria-pressed={matchMode === 'any'}
                  className={`min-h-[40px] sm:min-h-[34px] px-3 rounded-full text-xs font-medium transition-colors cursor-pointer ${
                    matchMode === 'any'
                      ? 'bg-[#C81E3A] text-white shadow-xs'
                      : 'text-[#784B54] hover:text-[#2A0D13]'
                  }`}
                >
                  Anyone in frame
                </button>
                <button
                  type="button"
                  onClick={() => setMatchMode('all')}
                  aria-pressed={matchMode === 'all'}
                  className={`min-h-[40px] sm:min-h-[34px] px-3 rounded-full text-xs font-medium transition-colors cursor-pointer ${
                    matchMode === 'all'
                      ? 'bg-[#C81E3A] text-white shadow-xs'
                      : 'text-[#784B54] hover:text-[#2A0D13]'
                  }`}
                >
                  Together only
                </button>
              </div>
            </div>

            <button
              type="button"
              onClick={handleScan}
              disabled={!isReadyToScan}
              className="w-full min-h-[50px] bg-gradient-to-r from-[#C81E3A] to-[#E11D48] hover:from-[#A6162F] hover:to-[#BE123C] disabled:from-[#F3D1D8] disabled:to-[#F3D1D8] disabled:text-[#9F737C] text-white font-semibold text-sm tracking-wide rounded-xl shadow-[0_10px_24px_-10px_rgba(200,30,58,0.65)] disabled:shadow-none transition-all flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed"
            >
              <ScanFace className="w-4 h-4" />
              <span>{scanning ? scanPhase || 'Scanning...' : 'Scan Face(s)'}</span>
            </button>

            <p className="text-[11px] text-[#784B54] text-center leading-relaxed">
              Scan 1 or multiple faces at once in clear lighting. Only numeric facial vectors leave
              this device.
            </p>
          </div>
        </div>
      </main>
    </div>
  );
}
