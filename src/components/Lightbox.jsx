import { useEffect, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  ExternalLink,
  ImageOff,
  RefreshCw,
  Share2,
  X,
} from 'lucide-react';

function getPreviewUrl(id, retrySeed = 0) {
  return `https://drive.google.com/thumbnail?id=${encodeURIComponent(id)}&sz=w2000${
    retrySeed > 0 ? `&retry=${retrySeed}` : ''
  }`;
}

export default function Lightbox({ matches, currentIndex, onClose, onNavigate }) {
  const [retrySeed, setRetrySeed] = useState(0);
  const [imgStatus, setImgStatus] = useState('loading');
  const [dragX, setDragX] = useState(0);
  const [isDragging, setIsDragging] = useState(false);

  const imgRef = useRef(null);
  const gestureRef = useRef(null);
  const wasSwipeRef = useRef(false);

  const current = matches[currentIndex];
  const hasPrev = currentIndex > 0;
  const hasNext = currentIndex < matches.length - 1;

  const previewUrl = current ? getPreviewUrl(current.id, retrySeed) : '';

  useEffect(() => {
    setImgStatus('loading');
    setRetrySeed(0);
    setDragX(0);
    setIsDragging(false);
    gestureRef.current = null;
  }, [currentIndex, current?.id]);

  // Handle cached/preloaded adjacent images immediately on index change
  useEffect(() => {
    const el = imgRef.current;
    if (el && el.complete && el.naturalWidth > 0) {
      setImgStatus('loaded');
    }
  }, [previewUrl]);

  // Preload adjacent full previews for instant swipe/arrow navigation
  useEffect(() => {
    const adjacent = [matches[currentIndex - 1], matches[currentIndex + 1]].filter(Boolean);
    for (const item of adjacent) {
      const img = new Image();
      img.referrerPolicy = 'no-referrer';
      img.src = getPreviewUrl(item.id);
    }
  }, [matches, currentIndex]);

  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    function handleKeyDown(e) {
      if (e.key === 'Escape') {
        onClose();
      } else if (e.key === 'ArrowLeft' && hasPrev) {
        onNavigate(currentIndex - 1);
      } else if (e.key === 'ArrowRight' && hasNext) {
        onNavigate(currentIndex + 1);
      }
    }

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [currentIndex, hasNext, hasPrev, onClose, onNavigate]);

  if (!current) {
    return null;
  }

  const downloadUrl = `https://drive.google.com/uc?export=download&id=${encodeURIComponent(
    current.id
  )}`;
  const driveViewUrl = `https://drive.google.com/file/d/${encodeURIComponent(current.id)}/view`;
  const canWebShare = typeof navigator !== 'undefined' && typeof navigator.share === 'function';
  const confidencePct =
    typeof current.score === 'number' && !Number.isNaN(current.score)
      ? Math.round(Math.max(0, Math.min(1, current.score)) * 100)
      : null;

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

  function handleTouchStart(e) {
    if (e.touches.length !== 1) {
      gestureRef.current = null;
      setDragX(0);
      setIsDragging(false);
      return;
    }

    if (e.target instanceof Element && e.target.closest('button, a')) {
      return;
    }

    const touch = e.touches[0];
    gestureRef.current = {
      startX: touch.clientX,
      startY: touch.clientY,
      lastDeltaX: 0,
      lock: null,
    };
  }

  function handleTouchMove(e) {
    const g = gestureRef.current;
    if (!g) return;

    if (e.touches.length !== 1) {
      gestureRef.current = null;
      setDragX(0);
      setIsDragging(false);
      return;
    }

    const touch = e.touches[0];
    const dx = touch.clientX - g.startX;
    const dy = touch.clientY - g.startY;

    if (!g.lock) {
      if (Math.hypot(dx, dy) < 8) return;
      g.lock = Math.abs(dx) >= Math.abs(dy) ? 'x' : 'y';
    }

    if (g.lock !== 'x') return;

    // Gentle resistance when pulling past the first/last photo
    const atBoundary = (!hasPrev && dx > 0) || (!hasNext && dx < 0);
    const visualDx = atBoundary ? dx * 0.25 : dx;

    g.lastDeltaX = dx;
    setIsDragging(true);
    setDragX(visualDx);
  }

  function finishTouchGesture(e) {
    const g = gestureRef.current;
    gestureRef.current = null;
    setIsDragging(false);
    setDragX(0);

    if (!g) return;

    const endTouch = e.changedTouches?.[0];
    const endDx = endTouch ? endTouch.clientX - g.startX : g.lastDeltaX;
    const endDy = endTouch ? endTouch.clientY - g.startY : 0;
    const dx = g.lock === 'x' ? g.lastDeltaX || endDx : endDx;

    const isHorizontalSwipe =
      g.lock === 'x' || (Math.abs(endDx) > 35 && Math.abs(endDx) > Math.abs(endDy) * 1.2);

    if (!isHorizontalSwipe) return;

    if (Math.abs(dx) > 40) {
      wasSwipeRef.current = true;
      setTimeout(() => {
        wasSwipeRef.current = false;
      }, 150);

      if (dx > 40 && hasPrev) {
        onNavigate(currentIndex - 1);
      } else if (dx < -40 && hasNext) {
        onNavigate(currentIndex + 1);
      }
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Photo ${currentIndex + 1} of ${matches.length}`}
      className="fixed inset-0 z-50 bg-[#09090B]/95 backdrop-blur-2xl flex flex-col select-none"
    >
      {/* Top Action Bar */}
      <div className="flex items-center justify-between gap-2 px-3 pt-[max(0.75rem,env(safe-area-inset-top))] pb-3 sm:px-6 border-b border-white/10 bg-white/[0.03] backdrop-blur-xl">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="font-mono text-xs sm:text-sm font-medium text-zinc-200 tracking-tight">
            {currentIndex + 1} / {matches.length}
          </span>
          {confidencePct !== null && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-white/[0.06] border border-white/10 px-2.5 py-0.5 font-mono text-[11px] text-cyan-300">
              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400" aria-hidden="true" />
              {confidencePct}% match
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2">
          {canWebShare && (
            <button
              type="button"
              onClick={handleShare}
              aria-label="Share photo"
              className="min-h-[40px] min-w-[40px] sm:px-3.5 bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 rounded-full text-xs font-medium text-zinc-200 flex items-center justify-center gap-1.5 transition cursor-pointer"
            >
              <Share2 className="w-4 h-4 text-cyan-400" />
              <span className="hidden sm:inline">Share</span>
            </button>
          )}

          <a
            href={downloadUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="min-h-[40px] px-3.5 sm:px-4 bg-gradient-to-r from-indigo-500 via-violet-500 to-cyan-500 hover:brightness-110 text-white rounded-full text-xs sm:text-sm font-semibold shadow-[0_0_24px_-6px_rgba(99,102,241,0.65)] flex items-center gap-1.5 transition"
          >
            <Download className="w-4 h-4" />
            <span className="hidden xs:inline sm:inline">Download Original</span>
            <span className="xs:hidden sm:hidden">Save</span>
          </a>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close photo viewer"
            className="min-h-[40px] min-w-[40px] rounded-full bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-zinc-200 flex items-center justify-center transition cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Swipeable Main Photo Stage */}
      <div
        style={{ touchAction: 'none' }}
        onTouchStart={handleTouchStart}
        onTouchMove={handleTouchMove}
        onTouchEnd={finishTouchGesture}
        onTouchCancel={finishTouchGesture}
        className="relative flex-1 flex items-center justify-center p-2 sm:p-8 overflow-hidden"
        onClick={(e) => {
          if (wasSwipeRef.current) return;
          if (e.target === e.currentTarget) {
            onClose();
          }
        }}
      >
        {/* Desktop Prev Button */}
        {hasPrev && (
          <button
            type="button"
            onClick={() => onNavigate(currentIndex - 1)}
            aria-label="Previous photo"
            className="hidden sm:flex absolute left-4 z-20 w-11 h-11 rounded-full bg-white/[0.06] hover:bg-white/[0.14] backdrop-blur-xl border border-white/10 text-zinc-100 items-center justify-center transition cursor-pointer"
          >
            <ChevronLeft className="w-6 h-6" />
          </button>
        )}

        {/* Shimmer Skeleton while full preview loads */}
        {imgStatus === 'loading' && (
          <div className="absolute inset-4 sm:inset-12 max-w-2xl max-h-[75vh] m-auto rounded-2xl skeleton-shimmer border border-white/10 flex flex-col items-center justify-center gap-2 pointer-events-none">
            <span className="font-mono text-xs uppercase tracking-wider text-zinc-400">
              Loading full preview...
            </span>
          </div>
        )}

        {imgStatus === 'error' ? (
          <div className="max-w-sm rounded-3xl bg-white/[0.04] backdrop-blur-xl border border-white/10 p-6 text-center text-zinc-100">
            <ImageOff className="w-8 h-8 text-zinc-500 mx-auto mb-3" />
            <p className="text-sm font-medium mb-4">Preview could not load in the viewer.</p>
            <div className="flex flex-wrap items-center justify-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setImgStatus('loading');
                  setRetrySeed((s) => s + 1);
                }}
                className="min-h-[40px] px-4 bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-zinc-100 rounded-full text-xs font-medium flex items-center gap-1.5 cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5 text-cyan-400" />
                <span>Retry Preview</span>
              </button>
              <a
                href={driveViewUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="min-h-[40px] px-4 bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-400/30 text-indigo-200 rounded-full text-xs font-medium flex items-center gap-1.5"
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
            alt={`Matched photo ${currentIndex + 1}`}
            referrerPolicy="no-referrer"
            draggable={false}
            onLoad={() => setImgStatus('loaded')}
            onError={() => setImgStatus('error')}
            style={{
              transform: dragX !== 0 ? `translate3d(${dragX}px, 0, 0)` : undefined,
            }}
            className={`max-h-full max-w-full object-contain rounded-xl shadow-2xl select-none ${
              isDragging ? '' : 'transition-[transform,opacity] duration-200 ease-out'
            } ${imgStatus === 'loaded' ? 'opacity-100' : 'opacity-0'}`}
          />
        )}

        {/* Desktop Next Button */}
        {hasNext && (
          <button
            type="button"
            onClick={() => onNavigate(currentIndex + 1)}
            aria-label="Next photo"
            className="hidden sm:flex absolute right-4 z-20 w-11 h-11 rounded-full bg-white/[0.06] hover:bg-white/[0.14] backdrop-blur-xl border border-white/10 text-zinc-100 items-center justify-center transition cursor-pointer"
          >
            <ChevronRight className="w-6 h-6" />
          </button>
        )}
      </div>

      {/* Mobile Bottom Navigation Bar */}
      <div className="sm:hidden flex items-center justify-between gap-3 px-4 pt-2 pb-[max(0.875rem,env(safe-area-inset-bottom))] border-t border-white/10 bg-white/[0.03] backdrop-blur-xl">
        <button
          type="button"
          disabled={!hasPrev}
          onClick={() => onNavigate(currentIndex - 1)}
          className="min-h-[42px] px-4 rounded-full bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-xs font-medium text-zinc-200 flex items-center gap-1 disabled:opacity-35 cursor-pointer"
        >
          <ChevronLeft className="w-4 h-4" />
          <span>Prev</span>
        </button>

        <span className="font-mono text-[11px] text-zinc-400">Swipe to browse</span>

        <button
          type="button"
          disabled={!hasNext}
          onClick={() => onNavigate(currentIndex + 1)}
          className="min-h-[42px] px-4 rounded-full bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-xs font-medium text-zinc-200 flex items-center gap-1 disabled:opacity-35 cursor-pointer"
        >
          <span>Next</span>
          <ChevronRight className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
}
