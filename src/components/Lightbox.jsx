import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  ExternalLink,
  ImageOff,
  RefreshCw,
  Share2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';

const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const DOUBLE_TAP_ZOOM = 2.5;
const DOUBLE_TAP_MS = 280;

function getPreviewUrl(id, retrySeed = 0) {
  return `https://drive.google.com/thumbnail?id=${encodeURIComponent(id)}&sz=w2000${
    retrySeed > 0 ? `&retry=${retrySeed}` : ''
  }`;
}

function clamp(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

export default function Lightbox({ matches, currentIndex, onClose, onNavigate }) {
  const [retrySeed, setRetrySeed] = useState(0);
  const [imgStatus, setImgStatus] = useState('loading');
  const [dragX, setDragX] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);

  const stageRef = useRef(null);
  const imgRef = useRef(null);
  const gestureRef = useRef(null);
  const mousePanRef = useRef(null);
  const lastTapRef = useRef(0);
  const wasGestureRef = useRef(false);

  const current = matches[currentIndex];
  const hasPrev = currentIndex > 0;
  const hasNext = currentIndex < matches.length - 1;
  const previewUrl = current ? getPreviewUrl(current.id, retrySeed) : '';

  const clampPan = useCallback((nextX, nextY, nextZoom) => {
    if (nextZoom <= 1) {
      return { x: 0, y: 0 };
    }
    const imgEl = imgRef.current;
    const stageEl = stageRef.current;
    const baseW = imgEl?.offsetWidth || stageEl?.clientWidth || 360;
    const baseH = imgEl?.offsetHeight || stageEl?.clientHeight || 480;
    const maxX = Math.max(0, (baseW * (nextZoom - 1)) / 2 + 24);
    const maxY = Math.max(0, (baseH * (nextZoom - 1)) / 2 + 24);
    return {
      x: clamp(nextX, -maxX, maxX),
      y: clamp(nextY, -maxY, maxY),
    };
  }, []);

  const applyZoom = useCallback(
    (nextZoom) => {
      const clamped = Number(clamp(nextZoom, MIN_ZOOM, MAX_ZOOM).toFixed(2));
      setZoom(clamped);
      setPan((prev) => clampPan(prev.x, prev.y, clamped));
      setDragX(0);
    },
    [clampPan]
  );

  const resetZoom = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setDragX(0);
  }, []);

  const stateRef = useRef({
    currentIndex,
    hasPrev,
    hasNext,
    onNavigate,
    zoom,
    pan,
    clampPan,
    applyZoom,
    resetZoom,
  });
  stateRef.current = {
    currentIndex,
    hasPrev,
    hasNext,
    onNavigate,
    zoom,
    pan,
    clampPan,
    applyZoom,
    resetZoom,
  };

  useEffect(() => {
    setImgStatus('loading');
    setRetrySeed(0);
    setDragX(0);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setIsDragging(false);
    gestureRef.current = null;
    mousePanRef.current = null;
  }, [currentIndex, current?.id]);

  // Immediately show already-preloaded / cached adjacent photos on swipe
  useEffect(() => {
    const el = imgRef.current;
    if (el && el.complete && el.naturalWidth > 0) {
      setImgStatus('loaded');
    }
  }, [previewUrl]);

  // Native non-passive touch listeners for swipe (1x), pinch-zoom (2 fingers), pan (>1x), and double-tap zoom
  useEffect(() => {
    const stageEl = stageRef.current;
    if (!stageEl) return undefined;

    function markGesture() {
      wasGestureRef.current = true;
      setTimeout(() => {
        wasGestureRef.current = false;
      }, 200);
    }

    function onTouchStart(e) {
      if (e.target instanceof Element && e.target.closest('button, a')) {
        return;
      }

      if (e.touches.length === 2) {
        const [t1, t2] = [e.touches[0], e.touches[1]];
        const dist = Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
        gestureRef.current = {
          mode: 'pinch',
          startDist: Math.max(1, dist),
          startZoom: stateRef.current.zoom,
          startMidX: (t1.clientX + t2.clientX) / 2,
          startMidY: (t1.clientY + t2.clientY) / 2,
          startPanX: stateRef.current.pan.x,
          startPanY: stateRef.current.pan.y,
        };
        setDragX(0);
        setIsDragging(true);
        return;
      }

      if (e.touches.length !== 1) {
        gestureRef.current = null;
        setDragX(0);
        setIsDragging(false);
        return;
      }

      const t = e.touches[0];
      const { zoom: curZoom, pan: curPan } = stateRef.current;
      gestureRef.current = {
        mode: curZoom > 1 ? 'pan' : 'swipe',
        startX: t.clientX,
        startY: t.clientY,
        startPanX: curPan.x,
        startPanY: curPan.y,
        startTime: Date.now(),
        lastDx: 0,
        moved: false,
        lock: null,
      };
    }

    function onTouchMove(e) {
      const g = gestureRef.current;
      if (!g) return;

      if (g.mode === 'pinch' && e.touches.length === 2) {
        if (e.cancelable) e.preventDefault();
        const [t1, t2] = [e.touches[0], e.touches[1]];
        const dist = Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
        const nextZoom = clamp(g.startZoom * (dist / g.startDist), MIN_ZOOM, MAX_ZOOM);
        const midX = (t1.clientX + t2.clientX) / 2;
        const midY = (t1.clientY + t2.clientY) / 2;
        const nextPan = stateRef.current.clampPan(
          g.startPanX + (midX - g.startMidX),
          g.startPanY + (midY - g.startMidY),
          nextZoom
        );
        setZoom(Number(nextZoom.toFixed(2)));
        setPan(nextPan);
        return;
      }

      if (e.touches.length !== 1) {
        return;
      }

      const t = e.touches[0];
      const dx = t.clientX - g.startX;
      const dy = t.clientY - g.startY;
      if (Math.hypot(dx, dy) >= 6) {
        g.moved = true;
      }

      if (g.mode === 'pan') {
        if (e.cancelable) e.preventDefault();
        const { zoom: curZoom, clampPan: clampFn } = stateRef.current;
        setIsDragging(true);
        setPan(clampFn(g.startPanX + dx, g.startPanY + dy, curZoom));
        return;
      }

      if (g.mode === 'swipe') {
        if (!g.lock) {
          if (Math.hypot(dx, dy) < 8) return;
          g.lock = Math.abs(dx) >= Math.abs(dy) ? 'x' : 'y';
        }
        if (g.lock !== 'x') return;

        if (e.cancelable) {
          e.preventDefault();
        }

        const { hasPrev: canPrev, hasNext: canNext } = stateRef.current;
        const atBoundary = (!canPrev && dx > 0) || (!canNext && dx < 0);
        g.lastDx = dx;
        setIsDragging(true);
        setDragX(atBoundary ? dx * 0.25 : dx);
      }
    }

    function onTouchFinish(e) {
      const g = gestureRef.current;
      if (e.touches.length > 0) {
        // Still holding 1 finger after a pinch release
        if (g?.mode === 'pinch') {
          gestureRef.current = null;
          setIsDragging(false);
          markGesture();
        }
        return;
      }

      gestureRef.current = null;
      setIsDragging(false);
      setDragX(0);

      if (!g) return;

      if (g.mode === 'pinch') {
        markGesture();
        if (stateRef.current.zoom <= 1.05) {
          stateRef.current.resetZoom();
        }
        return;
      }

      // Double-tap on photo toggles 1x <-> 2.5x zoom
      if (!g.moved && e.type === 'touchend') {
        const now = Date.now();
        if (now - lastTapRef.current <= DOUBLE_TAP_MS) {
          lastTapRef.current = 0;
          markGesture();
          if (stateRef.current.zoom > 1) {
            stateRef.current.resetZoom();
          } else {
            stateRef.current.applyZoom(DOUBLE_TAP_ZOOM);
          }
          return;
        }
        lastTapRef.current = now;
        return;
      }

      if (g.mode === 'pan') {
        markGesture();
        return;
      }

      // Swipe navigation at 1x zoom
      const t = e.changedTouches?.[0];
      const endDx = t ? t.clientX - g.startX : g.lastDx;
      const endDy = t ? t.clientY - g.startY : 0;
      const dx = g.lock === 'x' ? g.lastDx || endDx : endDx;
      const elapsed = Math.max(1, Date.now() - g.startTime);
      const velocity = Math.abs(dx) / elapsed;

      const isHorizontal =
        g.lock === 'x' || (Math.abs(endDx) > 30 && Math.abs(endDx) > Math.abs(endDy) * 1.2);
      if (!isHorizontal) return;

      const triggered = Math.abs(dx) > 40 || (Math.abs(dx) > 25 && velocity > 0.35);
      if (!triggered) return;

      markGesture();
      const { currentIndex: idx, hasPrev: canPrev, hasNext: canNext, onNavigate: go } =
        stateRef.current;
      if (dx > 0 && canPrev) {
        go(idx - 1);
      } else if (dx < 0 && canNext) {
        go(idx + 1);
      }
    }

    stageEl.addEventListener('touchstart', onTouchStart, { passive: true });
    stageEl.addEventListener('touchmove', onTouchMove, { passive: false });
    stageEl.addEventListener('touchend', onTouchFinish, { passive: true });
    stageEl.addEventListener('touchcancel', onTouchFinish, { passive: true });

    return () => {
      stageEl.removeEventListener('touchstart', onTouchStart);
      stageEl.removeEventListener('touchmove', onTouchMove);
      stageEl.removeEventListener('touchend', onTouchFinish);
      stageEl.removeEventListener('touchcancel', onTouchFinish);
    };
  }, []);

  // Preload adjacent full previews for instant swipe/arrow navigation
  useEffect(() => {
    const adjacent = [matches[currentIndex - 1], matches[currentIndex + 1]].filter(Boolean);
    for (const item of adjacent) {
      const img = new Image();
      img.referrerPolicy = 'no-referrer';
      img.src = getPreviewUrl(item.id);
    }
  }, [matches, currentIndex]);

  // Lock page scrolling only while Lightbox is mounted
  useEffect(() => {
    const prevBodyOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = prevBodyOverflow === 'hidden' ? '' : prevBodyOverflow;
    };
  }, []);

  useEffect(() => {
    function handleKeyDown(e) {
      if (e.key === 'Escape') {
        onClose();
      } else if (e.key === 'ArrowLeft' && hasPrev) {
        onNavigate(currentIndex - 1);
      } else if (e.key === 'ArrowRight' && hasNext) {
        onNavigate(currentIndex + 1);
      } else if (e.key === '+' || e.key === '=') {
        applyZoom(stateRef.current.zoom + 0.5);
      } else if (e.key === '-') {
        applyZoom(stateRef.current.zoom - 0.5);
      } else if (e.key === '0') {
        resetZoom();
      }
    }

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [applyZoom, currentIndex, hasNext, hasPrev, onClose, onNavigate, resetZoom]);

  if (!current) {
    return null;
  }

  const downloadUrl = `https://drive.usercontent.google.com/download?id=${encodeURIComponent(
    current.id
  )}&export=download&confirm=t`;
  const driveViewUrl = `https://drive.google.com/file/d/${encodeURIComponent(current.id)}/view`;
  const canWebShare = typeof navigator !== 'undefined' && typeof navigator.share === 'function';

  async function handleShare() {
    if (!canWebShare) return;
    try {
      await navigator.share({
        title: 'Megha & Shailendra — Photo',
        text: 'Photo from Megha & Shailendra',
        url: driveViewUrl,
      });
    } catch (err) {
      if (err?.name !== 'AbortError') {
        console.warn('[Lightbox] Web Share failed:', err);
      }
    }
  }

  function handleWheel(e) {
    if (imgStatus !== 'loaded') return;
    const delta = e.deltaY < 0 ? 0.35 : -0.35;
    applyZoom(zoom + delta);
  }

  function handleMouseDown(e) {
    if (zoom <= 1 || e.button !== 0) return;
    if (e.target instanceof Element && e.target.closest('button, a')) return;
    e.preventDefault();
    mousePanRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      startPanX: pan.x,
      startPanY: pan.y,
      moved: false,
    };
    setIsDragging(true);
  }

  function handleMouseMove(e) {
    const mp = mousePanRef.current;
    if (!mp) return;
    const dx = e.clientX - mp.startX;
    const dy = e.clientY - mp.startY;
    if (Math.hypot(dx, dy) > 4) mp.moved = true;
    setPan(clampPan(mp.startPanX + dx, mp.startPanY + dy, zoom));
  }

  function handleMouseUp() {
    const mp = mousePanRef.current;
    if (!mp) return;
    mousePanRef.current = null;
    setIsDragging(false);
    if (mp.moved) {
      wasGestureRef.current = true;
      setTimeout(() => {
        wasGestureRef.current = false;
      }, 150);
    }
  }

  const translateX = zoom > 1 ? pan.x : dragX;
  const translateY = zoom > 1 ? pan.y : 0;
  const imgTransform =
    translateX !== 0 || translateY !== 0 || zoom !== 1
      ? `translate3d(${translateX}px, ${translateY}px, 0) scale(${zoom})`
      : undefined;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Photo preview"
      className="fixed inset-0 z-50 bg-[#1A080D]/95 flex flex-col select-none"
    >
      {/* Top bar */}
      <div className="flex items-center justify-between gap-2 sm:gap-3 px-3 pt-[max(0.625rem,env(safe-area-inset-top))] pb-2.5 sm:px-4 sm:py-3 border-b border-[#F3D1D8] bg-white">
        <div className="flex items-center gap-1.5 sm:gap-2.5 font-mono text-xs font-semibold shrink-0">
          <span className="text-[#2A0D13]">
            {currentIndex + 1} / {matches.length}
          </span>

          {/* Zoom controls */}
          <div className="inline-flex items-center rounded-full border border-[#F3D1D8] bg-[#FFF8F9] p-0.5">
            <button
              type="button"
              onClick={() => applyZoom(zoom - 0.5)}
              disabled={zoom <= MIN_ZOOM}
              aria-label="Zoom out"
              className="min-h-[34px] min-w-[34px] rounded-full text-[#C81E3A] hover:bg-[#FFE4E9] disabled:opacity-35 flex items-center justify-center cursor-pointer disabled:cursor-not-allowed"
            >
              <ZoomOut className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={resetZoom}
              disabled={zoom <= MIN_ZOOM}
              aria-label="Reset zoom"
              className="px-1.5 text-[11px] font-mono text-[#2A0D13] disabled:text-[#784B54] cursor-pointer disabled:cursor-default"
            >
              {zoom.toFixed(zoom % 1 === 0 ? 0 : 1)}x
            </button>
            <button
              type="button"
              onClick={() => applyZoom(zoom + 0.5)}
              disabled={zoom >= MAX_ZOOM}
              aria-label="Zoom in"
              className="min-h-[34px] min-w-[34px] rounded-full text-[#C81E3A] hover:bg-[#FFE4E9] disabled:opacity-35 flex items-center justify-center cursor-pointer disabled:cursor-not-allowed"
            >
              <ZoomIn className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2">
          {canWebShare && (
            <button
              type="button"
              onClick={handleShare}
              aria-label="Share photo"
              className="min-h-[42px] px-2.5 sm:px-3.5 bg-[#FFF3F5] hover:bg-[#FFE4E9] border border-[#F3D1D8] text-[#C81E3A] font-semibold text-xs rounded-full flex items-center gap-1.5 cursor-pointer"
            >
              <Share2 className="w-4 h-4" />
              <span className="hidden sm:inline">Share</span>
            </button>
          )}

          <a
            href={downloadUrl}
            download
            referrerPolicy="no-referrer"
            aria-label="Download Original"
            className="min-h-[42px] px-3 sm:px-4 bg-[#C81E3A] hover:bg-[#A6162F] text-white font-semibold text-xs rounded-full flex items-center gap-1.5 shadow-xs"
          >
            <Download className="w-4 h-4" />
            <span className="hidden xs:inline sm:hidden">Save</span>
            <span className="hidden sm:inline">Download Original</span>
          </a>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close lightbox"
            className="min-h-[42px] min-w-[42px] bg-[#FFF8F9] hover:bg-[#FFE4E9] border border-[#F3D1D8] text-[#2A0D13] rounded-full flex items-center justify-center cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Main image stage */}
      <div
        ref={stageRef}
        style={{ touchAction: 'none' }}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        className="relative flex-1 flex items-center justify-center p-2 sm:p-8 overflow-hidden"
        onClick={(e) => {
          if (wasGestureRef.current) return;
          if (e.target === e.currentTarget) {
            onClose();
          }
        }}
      >
        {imgStatus === 'loading' && (
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            <span className="font-mono text-xs uppercase tracking-widest text-[#F3D1D8]">
              Loading Full Preview...
            </span>
          </div>
        )}

        {imgStatus === 'error' ? (
          <div className="bg-white border border-[#F3D1D8] rounded-2xl p-6 text-center max-w-sm shadow-lg">
            <ImageOff className="w-8 h-8 text-[#C81E3A] mx-auto mb-3" />
            <p className="text-sm font-semibold text-[#2A0D13] mb-1">Preview failed to load</p>
            <p className="text-xs text-[#784B54] mb-4">
              Google Drive may have rate-limited this preview request.
            </p>
            <div className="flex items-center justify-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setImgStatus('loading');
                  setRetrySeed((s) => s + 1);
                }}
                className="min-h-[44px] px-4 bg-[#C81E3A] hover:bg-[#A6162F] text-white font-semibold text-xs rounded-full flex items-center gap-1.5 cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Retry</span>
              </button>
              <a
                href={driveViewUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="min-h-[44px] px-4 bg-[#FFF3F5] hover:bg-[#FFE4E9] border border-[#F3D1D8] text-[#C81E3A] font-semibold text-xs rounded-full flex items-center gap-1.5"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                <span>Open in Drive</span>
              </a>
            </div>
          </div>
        ) : (
          <img
            ref={imgRef}
            key={previewUrl}
            src={previewUrl}
            alt={`Matched event photo ${currentIndex + 1}`}
            referrerPolicy="no-referrer"
            draggable={false}
            onDoubleClick={() => (zoom > 1 ? resetZoom() : applyZoom(DOUBLE_TAP_ZOOM))}
            onLoad={() => setImgStatus('loaded')}
            onError={() => setImgStatus('error')}
            style={{
              transform: imgTransform,
              touchAction: 'none',
              WebkitUserDrag: 'none',
              WebkitTouchCallout: 'none',
            }}
            className={`max-h-full max-w-full object-contain rounded-lg border border-white/15 bg-black/40 select-none ${
              zoom > 1 ? (isDragging ? 'cursor-grabbing' : 'cursor-grab') : 'cursor-zoom-in'
            } ${isDragging ? '' : 'transition-[transform,opacity] duration-200 ease-out'} ${
              imgStatus === 'loaded' ? 'opacity-100' : 'opacity-0'
            }`}
          />
        )}

        {/* Desktop side navigation buttons */}
        <button
          type="button"
          onClick={() => hasPrev && onNavigate(currentIndex - 1)}
          disabled={!hasPrev}
          aria-label="Previous photo"
          className="hidden sm:flex absolute left-5 top-1/2 -translate-y-1/2 min-h-[48px] min-w-[48px] bg-white/95 hover:bg-[#FFF1F3] disabled:opacity-30 border border-[#F3D1D8] text-[#C81E3A] rounded-full shadow-md items-center justify-center cursor-pointer disabled:cursor-not-allowed"
        >
          <ChevronLeft className="w-5 h-5" />
        </button>

        <button
          type="button"
          onClick={() => hasNext && onNavigate(currentIndex + 1)}
          disabled={!hasNext}
          aria-label="Next photo"
          className="hidden sm:flex absolute right-5 top-1/2 -translate-y-1/2 min-h-[48px] min-w-[48px] bg-white/95 hover:bg-[#FFF1F3] disabled:opacity-30 border border-[#F3D1D8] text-[#C81E3A] rounded-full shadow-md items-center justify-center cursor-pointer disabled:cursor-not-allowed"
        >
          <ChevronRight className="w-5 h-5" />
        </button>
      </div>

      {/* Mobile thumb-friendly bottom navigation bar */}
      <div className="flex sm:hidden items-center justify-between gap-3 px-3 pt-2.5 pb-[max(0.75rem,env(safe-area-inset-bottom))] bg-white border-t border-[#F3D1D8]">
        <button
          type="button"
          onClick={() => hasPrev && onNavigate(currentIndex - 1)}
          disabled={!hasPrev}
          aria-label="Previous photo"
          className="min-h-[44px] px-4 bg-[#FFF3F5] hover:bg-[#FFE4E9] disabled:opacity-35 border border-[#F3D1D8] text-[#C81E3A] font-semibold text-xs rounded-full flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed"
        >
          <ChevronLeft className="w-4 h-4" />
          <span>Prev</span>
        </button>

        <span className="text-[11px] font-medium text-[#784B54]">
          {zoom > 1 ? 'Drag to pan • Double-tap to reset' : 'Swipe or pinch to zoom'}
        </span>

        <button
          type="button"
          onClick={() => hasNext && onNavigate(currentIndex + 1)}
          disabled={!hasNext}
          aria-label="Next photo"
          className="min-h-[44px] px-4 bg-[#FFF3F5] hover:bg-[#FFE4E9] disabled:opacity-35 border border-[#F3D1D8] text-[#C81E3A] font-semibold text-xs rounded-full flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed"
        >
          <span>Next</span>
          <ChevronRight className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
}
