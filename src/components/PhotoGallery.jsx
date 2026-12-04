import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  CheckSquare,
  Download,
  ExternalLink,
  ImageOff,
  RefreshCw,
  ScanFace,
  Square,
  X,
} from 'lucide-react';
import Lightbox from './Lightbox.jsx';

const BATCH_SIZE = 24;
const DOWNLOAD_STAGGER_MS = 800;
const IFRAME_CLEANUP_MS = 60000;

function compareMatchesTimeAsc(a, b) {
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

function getDriveDownloadUrl(id) {
  return `https://drive.google.com/uc?export=download&id=${encodeURIComponent(id)}`;
}

function formatConfidencePct(score) {
  if (typeof score !== 'number' || Number.isNaN(score)) return null;
  return Math.round(Math.max(0, Math.min(1, score)) * 100);
}

function PhotoCard({
  match,
  index,
  selectMode,
  isSelected,
  onToggleSelect,
  onOpen,
}) {
  const imgRef = useRef(null);
  const [retrySeed, setRetrySeed] = useState(0);
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);

  const thumbUrl = `https://drive.google.com/thumbnail?id=${encodeURIComponent(
    match.id
  )}&sz=w1000${retrySeed > 0 ? `&retry=${retrySeed}` : ''}`;
  const downloadUrl = getDriveDownloadUrl(match.id);
  const driveViewUrl = `https://drive.google.com/file/d/${encodeURIComponent(match.id)}/view`;
  const confidencePct = formatConfidencePct(match.score);

  useEffect(() => {
    setLoaded(false);
    const el = imgRef.current;
    if (el && el.complete && el.naturalWidth > 0) {
      setLoaded(true);
    }
  }, [thumbUrl]);

  return (
    <article
      className={`group relative rounded-xl overflow-hidden bg-white/[0.03] border transition-colors ${
        selectMode && isSelected
          ? 'border-indigo-400 ring-2 ring-indigo-500/35'
          : 'border-white/10 hover:border-white/25'
      }`}
    >
      <div className="aspect-[4/5] bg-[#0d0d12] relative overflow-hidden">
        {!loaded && !failed && (
          <div className="absolute inset-0 skeleton-shimmer" aria-hidden="true" />
        )}

        {failed ? (
          <div
            onClick={selectMode ? () => onToggleSelect(match.id) : undefined}
            className={`w-full h-full flex flex-col items-center justify-center p-4 text-center ${
              selectMode ? 'cursor-pointer' : ''
            }`}
          >
            <ImageOff className="w-5 h-5 text-zinc-500 mb-2" />
            <p className="text-xs text-zinc-400 mb-3">Preview unavailable</p>
            {!selectMode && (
              <div className="flex flex-wrap items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setFailed(false);
                    setLoaded(false);
                    setRetrySeed((s) => s + 1);
                  }}
                  className="min-h-[36px] px-3 bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 rounded-lg text-xs font-medium text-zinc-200 flex items-center gap-1.5 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Retry</span>
                </button>
                <a
                  href={driveViewUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="min-h-[36px] px-3 bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 rounded-lg text-xs font-medium text-zinc-200 flex items-center gap-1.5"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  <span>Open</span>
                </a>
              </div>
            )}
          </div>
        ) : (
          <button
            type="button"
            onClick={() => (selectMode ? onToggleSelect(match.id) : onOpen(index))}
            aria-pressed={selectMode ? isSelected : undefined}
            aria-label={
              selectMode
                ? `${isSelected ? 'Deselect' : 'Select'} photo ${index + 1}`
                : `Open photo ${index + 1}`
            }
            className="w-full h-full block text-left cursor-pointer"
          >
            <img
              ref={imgRef}
              src={thumbUrl}
              alt={`Matched event photo ${index + 1}`}
              referrerPolicy="no-referrer"
              loading="lazy"
              onLoad={() => setLoaded(true)}
              onError={() => setFailed(true)}
              className={`w-full h-full object-cover transition-all duration-300 ${
                loaded ? 'opacity-100' : 'opacity-0'
              } ${selectMode ? '' : 'group-hover:scale-[1.02]'}`}
            />
          </button>
        )}

        {/* Minimal frosted confidence tag */}
        {confidencePct !== null && (
          <span className="pointer-events-none absolute top-2 left-2 z-10 font-mono text-[10px] bg-black/55 backdrop-blur-md text-zinc-200 px-2 py-0.5 rounded-md">
            {confidencePct}%
          </span>
        )}

        {/* Selection checkbox in select mode */}
        {selectMode && (
          <span
            aria-hidden="true"
            className={`pointer-events-none absolute top-2 right-2 z-10 w-6 h-6 rounded-full border flex items-center justify-center transition-colors ${
              isSelected
                ? 'bg-indigo-500 border-indigo-300 text-white'
                : 'bg-black/55 backdrop-blur-md border-white/30 text-transparent'
            }`}
          >
            <Check className="w-3.5 h-3.5 stroke-[2.5]" />
          </span>
        )}

        {/* Discreet download button (normal mode only) */}
        {!selectMode && (
          <a
            href={downloadUrl}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={`Download original photo ${index + 1}`}
            onClick={(e) => e.stopPropagation()}
            className="absolute bottom-2 right-2 z-10 min-h-[38px] min-w-[38px] bg-black/55 hover:bg-black/80 backdrop-blur-md text-zinc-200 hover:text-white border border-white/15 rounded-full flex items-center justify-center transition-colors"
          >
            <Download className="w-4 h-4" />
          </a>
        )}
      </div>
    </article>
  );
}

export default function PhotoGallery({
  matches,
  scannedFaces = 1,
  matchMode = 'any',
  onScanAgain,
}) {
  const [visibleCount, setVisibleCount] = useState(BATCH_SIZE);
  const [lightboxIndex, setLightboxIndex] = useState(null);
  const [sortOrder, setSortOrder] = useState('oldest');
  const [selectMode, setSelectMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState(() => new Set());
  const [batchDownloading, setBatchDownloading] = useState(false);
  const [batchProgress, setBatchProgress] = useState({ current: 0, total: 0 });

  const batchCancelRef = useRef(false);
  const activeIframesRef = useRef([]);
  const cleanupTimersRef = useRef([]);

  useEffect(() => {
    const iframesRef = activeIframesRef;
    const timersRef = cleanupTimersRef;
    return () => {
      batchCancelRef.current = true;
      timersRef.current.forEach((timerId) => clearTimeout(timerId));
      timersRef.current = [];
      iframesRef.current.forEach((iframe) => {
        if (iframe.parentNode) {
          iframe.parentNode.removeChild(iframe);
        }
      });
      iframesRef.current = [];
    };
  }, []);

  const sortedMatches = useMemo(() => {
    const list = [...matches];
    if (sortOrder === 'oldest') {
      return list.sort(compareMatchesTimeAsc);
    }
    if (sortOrder === 'newest') {
      return list.sort((a, b) => compareMatchesTimeAsc(b, a));
    }
    return list.sort((a, b) => (b.score || 0) - (a.score || 0));
  }, [matches, sortOrder]);

  const visibleMatches = sortedMatches.slice(0, visibleCount);
  const remaining = sortedMatches.length - visibleMatches.length;

  function toggleSelect(id) {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  }

  function toggleSelectAll() {
    if (selectedIds.size === sortedMatches.length) {
      setSelectedIds(new Set());
    } else {
      setSelectedIds(new Set(sortedMatches.map((m) => m.id)));
    }
  }

  function triggerSingleAnchorDownload(id) {
    const link = document.createElement('a');
    link.href = getDriveDownloadUrl(id);
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.download = `Megha-Shailendra-${id}.jpg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  function triggerIframeDownload(id) {
    const iframe = document.createElement('iframe');
    iframe.style.display = 'none';
    iframe.referrerPolicy = 'no-referrer';
    iframe.src = getDriveDownloadUrl(id);
    document.body.appendChild(iframe);
    activeIframesRef.current.push(iframe);

    const timerId = setTimeout(() => {
      if (iframe.parentNode) {
        iframe.parentNode.removeChild(iframe);
      }
      activeIframesRef.current = activeIframesRef.current.filter((el) => el !== iframe);
      cleanupTimersRef.current = cleanupTimersRef.current.filter((t) => t !== timerId);
    }, IFRAME_CLEANUP_MS);
    cleanupTimersRef.current.push(timerId);
  }

  async function handleDownloadSelected() {
    const idsToDownload = sortedMatches.filter((m) => selectedIds.has(m.id)).map((m) => m.id);
    if (idsToDownload.length === 0 || batchDownloading) return;

    if (idsToDownload.length === 1) {
      triggerSingleAnchorDownload(idsToDownload[0]);
      return;
    }

    batchCancelRef.current = false;
    setBatchDownloading(true);
    setBatchProgress({ current: 0, total: idsToDownload.length });

    for (let i = 0; i < idsToDownload.length; i++) {
      if (batchCancelRef.current) break;
      setBatchProgress({ current: i + 1, total: idsToDownload.length });
      triggerIframeDownload(idsToDownload[i]);

      if (i < idsToDownload.length - 1) {
        await new Promise((resolve) => setTimeout(resolve, DOWNLOAD_STAGGER_MS));
      }
    }

    setBatchDownloading(false);
  }

  const allSelected = sortedMatches.length > 0 && selectedIds.size === sortedMatches.length;

  return (
    <div className="relative min-h-dvh w-full bg-[#09090B] text-zinc-100 flex flex-col">
      <div className="pointer-events-none fixed inset-0 bg-dot-grid" aria-hidden="true" />

      {/* Clean Sticky Header */}
      <header className="sticky top-0 z-30 bg-[#09090B]/85 backdrop-blur-lg border-b border-white/10 px-3 pt-[max(0.625rem,env(safe-area-inset-top))] pb-2.5 sm:px-6 sm:py-3">
        <div className="max-w-6xl mx-auto flex items-center justify-between gap-2 sm:gap-3">
          <div className="min-w-0">
            <p className="text-sm sm:text-base font-semibold tracking-tight text-zinc-100 truncate">
              Megha &amp; Shailendra
            </p>
            <h1 className="font-mono text-[11px] text-zinc-400 truncate">
              {matches.length} {matches.length === 1 ? 'photo' : 'photos'}
              {scannedFaces > 1
                ? ` • ${scannedFaces} faces${matchMode === 'all' ? ' (together)' : ''}`
                : ''}
            </h1>
          </div>

          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            {sortedMatches.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setSelectMode((prev) => {
                    const next = !prev;
                    if (!next) {
                      batchCancelRef.current = true;
                      setSelectedIds(new Set());
                    }
                    return next;
                  });
                }}
                className={`min-h-[38px] px-3 rounded-lg text-xs font-medium flex items-center gap-1.5 transition border cursor-pointer ${
                  selectMode
                    ? 'bg-white/10 border-white/25 text-white'
                    : 'bg-white/[0.04] hover:bg-white/[0.08] border-white/10 text-zinc-200'
                }`}
              >
                {selectMode ? (
                  <>
                    <X className="w-3.5 h-3.5" />
                    <span>Cancel</span>
                  </>
                ) : (
                  <>
                    <CheckSquare className="w-3.5 h-3.5" />
                    <span>Select</span>
                  </>
                )}
              </button>
            )}

            <button
              type="button"
              onClick={onScanAgain}
              className="min-h-[38px] px-3 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 text-xs font-medium text-zinc-100 flex items-center gap-1.5 transition cursor-pointer"
            >
              <ScanFace className="w-3.5 h-3.5" />
              <span className="hidden xs:inline sm:inline">Scan Again</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main
        className={`relative z-10 flex-1 max-w-6xl w-full mx-auto px-3 sm:px-6 py-4 sm:py-6 ${
          selectMode ? 'pb-28' : 'pb-12'
        }`}
      >
        {sortedMatches.length === 0 ? (
          <div className="max-w-sm mx-auto mt-12 rounded-2xl bg-white/[0.03] border border-white/10 p-7 text-center">
            <ScanFace className="w-7 h-7 text-zinc-400 mx-auto mb-3" />
            <h2 className="text-base font-semibold text-zinc-100">No matching photos found</h2>
            <p className="mt-1.5 text-sm text-zinc-400">
              Try a clearer front-facing selfie or upload another photo.
            </p>
            <button
              type="button"
              onClick={onScanAgain}
              className="mt-5 inline-flex items-center justify-center gap-2 rounded-xl bg-white hover:bg-zinc-200 px-4 py-2.5 text-sm font-semibold text-zinc-950 transition cursor-pointer"
            >
              <ScanFace className="w-4 h-4" />
              <span>Try Another Scan</span>
            </button>
          </div>
        ) : (
          <>
            {/* Minimal borderless sort bar */}
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1">
                {[
                  { key: 'oldest', label: 'Oldest' },
                  { key: 'newest', label: 'Newest' },
                  { key: 'best', label: 'Best' },
                ].map((opt) => (
                  <button
                    key={opt.key}
                    type="button"
                    onClick={() => setSortOrder(opt.key)}
                    className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${
                      sortOrder === opt.key
                        ? 'bg-white/10 text-white'
                        : 'text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.04]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              {selectMode && (
                <button
                  type="button"
                  onClick={toggleSelectAll}
                  className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-zinc-300 hover:text-white hover:bg-white/[0.05] transition cursor-pointer"
                >
                  {allSelected ? (
                    <CheckSquare className="w-3.5 h-3.5" />
                  ) : (
                    <Square className="w-3.5 h-3.5" />
                  )}
                  <span>{allSelected ? 'Deselect All' : 'Select All'}</span>
                </button>
              )}
            </div>

            {/* Responsive Photo Grid */}
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3 sm:gap-4">
              {visibleMatches.map((match, index) => (
                <PhotoCard
                  key={match.id}
                  match={match}
                  index={index}
                  selectMode={selectMode}
                  isSelected={selectedIds.has(match.id)}
                  onToggleSelect={toggleSelect}
                  onOpen={setLightboxIndex}
                />
              ))}
            </div>

            {/* Load More pagination */}
            {remaining > 0 && (
              <div className="mt-7 flex justify-center">
                <button
                  type="button"
                  onClick={() => setVisibleCount((prev) => prev + BATCH_SIZE)}
                  className="inline-flex items-center gap-2 rounded-xl bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 px-5 py-2.5 text-xs sm:text-sm font-medium text-zinc-200 transition cursor-pointer"
                >
                  <span>Load More</span>
                  <span className="font-mono text-xs text-zinc-400">({remaining} left)</span>
                </button>
              </div>
            )}
          </>
        )}
      </main>

      {/* Bottom Action Bar in Multi-Select Mode */}
      {selectMode && sortedMatches.length > 0 && (
        <div className="fixed bottom-0 inset-x-0 z-30 bg-[#09090B]/90 backdrop-blur-lg border-t border-white/10 px-3 pt-2.5 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:px-6">
          <div className="max-w-6xl mx-auto flex items-center justify-between gap-3">
            <p className="font-mono text-xs sm:text-sm text-zinc-300 truncate">
              {batchDownloading
                ? `Downloading ${batchProgress.current} / ${batchProgress.total}...`
                : `${selectedIds.size} selected`}
            </p>

            <div className="flex items-center gap-2 shrink-0">
              {batchDownloading && (
                <button
                  type="button"
                  onClick={() => {
                    batchCancelRef.current = true;
                    setBatchDownloading(false);
                  }}
                  className="min-h-[40px] px-3 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-xs font-medium text-zinc-200 cursor-pointer"
                >
                  Stop
                </button>
              )}

              <button
                type="button"
                onClick={handleDownloadSelected}
                disabled={selectedIds.size === 0 || batchDownloading}
                className="min-h-[40px] px-4 rounded-xl bg-white hover:bg-zinc-200 text-xs sm:text-sm font-semibold text-zinc-950 transition flex items-center gap-2 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
              >
                <Download className="w-4 h-4" />
                <span>
                  {batchDownloading
                    ? 'Downloading...'
                    : `Download${selectedIds.size > 0 ? ` (${selectedIds.size})` : ''}`}
                </span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Fullscreen Lightbox */}
      {lightboxIndex !== null && sortedMatches[lightboxIndex] && (
        <Lightbox
          matches={sortedMatches}
          currentIndex={lightboxIndex}
          onClose={() => setLightboxIndex(null)}
          onNavigate={setLightboxIndex}
        />
      )}
    </div>
  );
}
