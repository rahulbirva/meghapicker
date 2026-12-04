import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  CheckSquare,
  Clock,
  Download,
  ExternalLink,
  Heart,
  ImageOff,
  RefreshCw,
  ScanFace,
  Square,
  X,
} from 'lucide-react';
import Lightbox from './Lightbox.jsx';

const BATCH_SIZE = 24;
const DOWNLOAD_STAGGER_MS = 650;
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
  return `https://drive.usercontent.google.com/download?id=${encodeURIComponent(
    id
  )}&export=download&confirm=t`;
}

function PhotoCard({
  match,
  index,
  selectMode,
  isSelected,
  onToggleSelect,
  onOpen,
}) {
  const [retrySeed, setRetrySeed] = useState(0);
  const [failed, setFailed] = useState(false);

  const thumbUrl = `https://drive.google.com/thumbnail?id=${encodeURIComponent(
    match.id
  )}&sz=w1000${retrySeed > 0 ? `&retry=${retrySeed}` : ''}`;
  const downloadUrl = getDriveDownloadUrl(match.id);
  const driveViewUrl = `https://drive.google.com/file/d/${encodeURIComponent(match.id)}/view`;

  return (
    <article
      className={`group relative bg-white rounded-2xl overflow-hidden border shadow-xs transition-all ${
        selectMode && isSelected
          ? 'border-[#C81E3A] ring-2 ring-[#C81E3A]/40'
          : 'border-[#F3D1D8] hover:border-[#E11D48]/50'
      }`}
    >
      <div className="aspect-[4/5] bg-[#FFF3F5] relative overflow-hidden">
        {failed ? (
          <div
            onClick={selectMode ? () => onToggleSelect(match.id) : undefined}
            className={`w-full h-full flex flex-col items-center justify-center p-4 text-center ${
              selectMode ? 'cursor-pointer' : ''
            }`}
          >
            <ImageOff className="w-6 h-6 text-[#9F737C] mb-2" />
            <p className="text-xs text-[#784B54] mb-3">Preview unavailable</p>
            {!selectMode && (
              <div className="flex flex-wrap items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setFailed(false);
                    setRetrySeed((s) => s + 1);
                  }}
                  className="min-h-[44px] px-3 bg-white hover:bg-[#FFF8F9] border border-[#F3D1D8] rounded-full text-xs font-medium text-[#2A0D13] flex items-center gap-1.5 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5 text-[#C81E3A]" />
                  <span>Retry</span>
                </button>
                <a
                  href={driveViewUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="min-h-[44px] px-3 bg-white hover:bg-[#FFF8F9] border border-[#F3D1D8] rounded-full text-xs font-medium text-[#C81E3A] flex items-center gap-1.5"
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
              src={thumbUrl}
              alt={`Matched event photo ${index + 1}`}
              referrerPolicy="no-referrer"
              loading="lazy"
              onError={() => setFailed(true)}
              className={`w-full h-full object-cover transition-transform duration-300 ${
                selectMode ? '' : 'group-hover:scale-[1.02]'
              }`}
            />
          </button>
        )}

        {/* Selection checkbox in select mode */}
        {selectMode && (
          <span
            aria-hidden="true"
            className={`pointer-events-none absolute top-2.5 right-2.5 w-7 h-7 rounded-full border flex items-center justify-center shadow-xs transition-colors ${
              isSelected
                ? 'bg-[#C81E3A] border-[#C81E3A] text-white'
                : 'bg-white/90 border-[#E5B8C2] text-transparent'
            }`}
          >
            <Check className="w-4 h-4 stroke-[2.5]" />
          </span>
        )}

        {/* One-click direct download button (normal mode only) */}
        {!selectMode && (
          <a
            href={downloadUrl}
            download
            referrerPolicy="no-referrer"
            aria-label={`Download original photo ${index + 1}`}
            onClick={(e) => e.stopPropagation()}
            className="absolute bottom-2.5 right-2.5 min-h-[44px] min-w-[44px] bg-white/95 hover:bg-[#C81E3A] text-[#C81E3A] hover:text-white border border-[#F3D1D8] rounded-full shadow-sm flex items-center justify-center transition-colors"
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
  totalIndexed,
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

  // Guarantee scrolling is unlocked and starts at top when results open
  useEffect(() => {
    document.body.style.overflow = '';
    document.documentElement.style.overflow = '';
    window.scrollTo(0, 0);
  }, []);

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
    const copy = [...matches];
    if (sortOrder === 'newest') {
      copy.sort((a, b) => compareMatchesTimeAsc(b, a));
    } else if (sortOrder === 'best') {
      copy.sort((a, b) => (b.score - a.score) || compareMatchesTimeAsc(a, b));
    } else {
      copy.sort(compareMatchesTimeAsc);
    }
    return copy;
  }, [matches, sortOrder]);

  const visibleMatches = sortedMatches.slice(0, visibleCount);
  const remaining = Math.max(0, sortedMatches.length - visibleCount);
  const allSelected = sortedMatches.length > 0 && selectedIds.size === sortedMatches.length;

  function toggleSelectMode() {
    if (batchDownloading) {
      batchCancelRef.current = true;
    }
    setSelectMode((prev) => {
      if (prev) {
        setSelectedIds(new Set());
      }
      return !prev;
    });
  }

  function handleToggleSelect(id) {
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

  function handleSelectAll() {
    setSelectedIds(new Set(sortedMatches.map((m) => m.id)));
  }

  function handleClearSelection() {
    setSelectedIds(new Set());
  }

  function triggerSingleAnchorDownload(id) {
    const link = document.createElement('a');
    link.href = getDriveDownloadUrl(id);
    link.download = '';
    link.referrerPolicy = 'no-referrer';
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

  async function startBatchDownload(idsToDownload) {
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

  function handleDownloadSelected() {
    const idsToDownload = sortedMatches.filter((m) => selectedIds.has(m.id)).map((m) => m.id);
    startBatchDownload(idsToDownload);
  }

  function handleDownloadAll() {
    const idsToDownload = sortedMatches.map((m) => m.id);
    startBatchDownload(idsToDownload);
  }

  return (
    <div className="min-h-dvh w-full bg-[#FFFBFB] text-[#2A0D13] flex flex-col">
      {/* Sticky header */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-md border-b border-[#F3D1D8] px-3 pt-[max(0.625rem,env(safe-area-inset-top))] pb-2.5 sm:px-6 sm:py-3">
        <div className="max-w-6xl mx-auto flex items-center justify-between gap-2 sm:gap-3">
          <div className="flex items-center gap-2 sm:gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-full bg-[#FFF1F3] border border-[#F3D1D8] flex items-center justify-center text-[#C81E3A] shrink-0">
              <Heart className="w-4 h-4 fill-[#C81E3A]" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <p className="font-display text-sm sm:text-base font-semibold text-[#2A0D13] truncate">
                Megha &amp; Shailendra
              </p>
              <h1 className="text-[11px] sm:text-xs font-medium text-[#784B54] truncate">
                <span className="font-semibold text-[#C81E3A]">
                  {matches.length} {matches.length === 1 ? 'Photo' : 'Photos'}
                </span>
                <span>
                  {' '}
                  • {totalIndexed} total
                  {scannedFaces > 1
                    ? ` • ${scannedFaces} faces${matchMode === 'all' ? ' (together)' : ''}`
                    : ''}
                </span>
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            {matches.length > 0 && (
              <button
                type="button"
                onClick={toggleSelectMode}
                disabled={batchDownloading}
                className={`min-h-[42px] sm:min-h-[44px] px-3 sm:px-4 border rounded-full text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed transition-colors whitespace-nowrap ${
                  selectMode
                    ? 'bg-[#FFF1F3] border-[#C81E3A] text-[#C81E3A]'
                    : 'bg-white hover:bg-[#FFF8F9] border-[#F3D1D8] text-[#2A0D13]'
                }`}
              >
                {selectMode ? <X className="w-4 h-4" /> : <CheckSquare className="w-4 h-4 text-[#C81E3A]" />}
                <span>{selectMode ? 'Done' : 'Select'}</span>
              </button>
            )}

            <button
              type="button"
              onClick={onScanAgain}
              className="min-h-[42px] sm:min-h-[44px] px-3 sm:px-4 bg-[#C81E3A] hover:bg-[#A6162F] text-white font-semibold text-xs rounded-full flex items-center gap-1.5 cursor-pointer shadow-xs transition-colors whitespace-nowrap"
            >
              <ScanFace className="w-4 h-4" />
              <span className="sm:hidden">Scan</span>
              <span className="hidden sm:inline">Scan Again</span>
            </button>
          </div>
        </div>
      </header>

      <main
        className={`max-w-6xl w-full mx-auto flex-1 px-3 py-4 sm:px-6 sm:py-6 ${
          selectMode ? 'pb-44 sm:pb-36' : 'pb-[max(1.5rem,env(safe-area-inset-bottom))]'
        }`}
      >
        {matches.length === 0 ? (
          <div className="max-w-md mx-auto my-12 bg-white border border-[#F3D1D8] rounded-3xl p-6 sm:p-8 text-center shadow-[0_18px_40px_-22px_rgba(200,30,58,0.2)]">
            <div className="w-12 h-12 rounded-full bg-[#FFF1F3] border border-[#F3D1D8] flex items-center justify-center mx-auto mb-3 text-[#C81E3A]">
              <Heart className="w-6 h-6 fill-[#C81E3A]" />
            </div>
            <h2 className="font-display text-xl font-semibold text-[#2A0D13] mb-2">
              {totalIndexed === 0 ? 'No photos indexed yet' : 'No matching photos found'}
            </h2>
            <p className="text-sm text-[#784B54] leading-relaxed mb-6">
              {totalIndexed === 0
                ? 'The photo index (data/meta.json and data/faces.bin) is currently empty. Index your photos in /admin-index and place both files in data/ before scanning.'
                : scannedFaces > 1 && matchMode === 'all'
                  ? `No photos found with all ${scannedFaces} people together. Try switching to 'Anyone in frame' or scan again in clear lighting.`
                  : 'Try facing brighter, even light, removing sunglasses or hats, and holding your camera at eye level before scanning again.'}
            </p>
            <button
              type="button"
              onClick={onScanAgain}
              className="w-full min-h-[48px] bg-gradient-to-r from-[#C81E3A] to-[#E11D48] hover:from-[#A6162F] hover:to-[#BE123C] text-white font-semibold text-sm rounded-full flex items-center justify-center gap-2 cursor-pointer shadow-sm"
            >
              <ScanFace className="w-4 h-4" />
              <span>Try Scanning Again</span>
            </button>
          </div>
        ) : (
          <>
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5 mb-3.5 sm:mb-4 pb-3 border-b border-[#F3D1D8]">
              {!selectMode && (
                <div className="flex items-center gap-2">
                  {batchDownloading ? (
                    <button
                      type="button"
                      onClick={() => {
                        batchCancelRef.current = true;
                      }}
                      className="w-full sm:w-auto min-h-[42px] px-4 bg-[#FFF1F3] hover:bg-[#FFE4E9] border border-[#F43F5E]/40 text-[#9F1239] font-semibold text-xs rounded-full flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <X className="w-4 h-4" />
                      <span>
                        Downloading {batchProgress.current} / {batchProgress.total} (Stop)
                      </span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={handleDownloadAll}
                      className="w-full sm:w-auto min-h-[42px] px-4 bg-[#C81E3A] hover:bg-[#A6162F] text-white font-semibold text-xs rounded-full flex items-center justify-center gap-2 cursor-pointer shadow-xs transition-colors"
                    >
                      <Download className="w-4 h-4" />
                      <span>
                        {sortedMatches.length === 1
                          ? 'Download Photo'
                          : `Download All (${sortedMatches.length})`}
                      </span>
                    </button>
                  )}
                </div>
              )}

              {sortedMatches.length > 1 && (
                <div className="flex flex-col sm:flex-row sm:items-center gap-1.5 sm:gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-[#784B54]">
                    <Clock className="w-3.5 h-3.5 text-[#C81E3A]" aria-hidden="true" />
                    <span>Sort</span>
                  </div>
                  <div className="grid grid-cols-3 w-full sm:w-auto sm:inline-flex rounded-full border border-[#F3D1D8] bg-[#FFF3F5] p-0.5">
                    {[
                      { id: 'oldest', label: 'Oldest First' },
                      { id: 'newest', label: 'Newest First' },
                      { id: 'best', label: 'Best Match' },
                    ].map((option) => (
                      <button
                        key={option.id}
                        type="button"
                        onClick={() => {
                          setSortOrder(option.id);
                          setLightboxIndex(null);
                        }}
                        aria-pressed={sortOrder === option.id}
                        className={`min-h-[38px] sm:min-h-[34px] px-2 sm:px-3 rounded-full text-[11px] sm:text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                          sortOrder === option.id
                            ? 'bg-[#C81E3A] text-white shadow-xs'
                            : 'text-[#784B54] hover:text-[#2A0D13]'
                        }`}
                      >
                        {option.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2.5 sm:gap-4">
              {visibleMatches.map((match, idx) => (
                <PhotoCard
                  key={match.id}
                  match={match}
                  index={idx}
                  selectMode={selectMode}
                  isSelected={selectedIds.has(match.id)}
                  onToggleSelect={handleToggleSelect}
                  onOpen={(openedIndex) => setLightboxIndex(openedIndex)}
                />
              ))}
            </div>

            {remaining > 0 && (
              <div className="mt-8 flex flex-col items-center gap-2">
                <p className="text-xs text-[#784B54]">
                  Showing {visibleMatches.length} of {sortedMatches.length} matched photos
                </p>
                <button
                  type="button"
                  onClick={() => setVisibleCount((prev) => prev + BATCH_SIZE)}
                  className="min-h-[46px] px-6 bg-white hover:bg-[#FFF3F5] border border-[#F3D1D8] text-[#C81E3A] font-semibold text-xs uppercase tracking-widest rounded-full cursor-pointer shadow-xs transition-colors"
                >
                  Load More ({Math.min(BATCH_SIZE, remaining)} of {remaining} remaining)
                </button>
              </div>
            )}
          </>
        )}
      </main>

      {/* Sticky bottom multi-select action bar */}
      {selectMode && matches.length > 0 && (
        <div className="fixed bottom-0 inset-x-0 z-40 bg-white/95 backdrop-blur-md border-t border-[#F3D1D8] shadow-[0_-10px_30px_-15px_rgba(200,30,58,0.18)] px-3 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:px-6">
          <div className="max-w-6xl mx-auto flex flex-col gap-2">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Heart className="w-3.5 h-3.5 text-[#C81E3A] fill-[#C81E3A]" aria-hidden="true" />
                  <span className="text-xs font-semibold text-[#2A0D13]">
                    {batchDownloading
                      ? `Starting download ${batchProgress.current} of ${batchProgress.total}...`
                      : `${selectedIds.size} selected`}
                  </span>
                </div>

                <div className="flex items-center gap-1.5 sm:hidden">
                  <button
                    type="button"
                    onClick={allSelected ? handleClearSelection : handleSelectAll}
                    disabled={batchDownloading}
                    className="min-h-[38px] px-3 bg-white hover:bg-[#FFF8F9] disabled:opacity-50 border border-[#F3D1D8] text-[#2A0D13] font-semibold text-xs rounded-full flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
                  >
                    <span>{allSelected ? 'Clear' : `All (${sortedMatches.length})`}</span>
                  </button>
                  {selectedIds.size > 0 && !allSelected && (
                    <button
                      type="button"
                      onClick={handleClearSelection}
                      disabled={batchDownloading}
                      className="min-h-[38px] px-3 bg-white hover:bg-[#FFF8F9] disabled:opacity-50 border border-[#F3D1D8] text-[#784B54] font-medium text-xs rounded-full cursor-pointer disabled:cursor-not-allowed"
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={allSelected ? handleClearSelection : handleSelectAll}
                  disabled={batchDownloading}
                  className="hidden sm:flex min-h-[44px] px-3.5 bg-white hover:bg-[#FFF8F9] disabled:opacity-50 border border-[#F3D1D8] text-[#2A0D13] font-semibold text-xs rounded-full items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
                >
                  {allSelected ? (
                    <Square className="w-3.5 h-3.5 text-[#784B54]" />
                  ) : (
                    <CheckSquare className="w-3.5 h-3.5 text-[#C81E3A]" />
                  )}
                  <span>{allSelected ? 'Clear' : `Select All (${sortedMatches.length})`}</span>
                </button>

                {selectedIds.size > 0 && !allSelected && (
                  <button
                    type="button"
                    onClick={handleClearSelection}
                    disabled={batchDownloading}
                    className="hidden sm:inline-flex min-h-[44px] px-3.5 bg-white hover:bg-[#FFF8F9] disabled:opacity-50 border border-[#F3D1D8] text-[#784B54] font-medium text-xs rounded-full cursor-pointer disabled:cursor-not-allowed"
                  >
                    Clear
                  </button>
                )}

                {batchDownloading ? (
                  <button
                    type="button"
                    onClick={() => {
                      batchCancelRef.current = true;
                    }}
                    className="w-full sm:w-auto min-h-[46px] sm:min-h-[44px] px-4 bg-[#FFF1F3] hover:bg-[#FFE4E9] border border-[#F43F5E]/40 text-[#9F1239] font-semibold text-xs rounded-full cursor-pointer"
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={handleDownloadSelected}
                    disabled={selectedIds.size === 0}
                    className="w-full sm:w-auto min-h-[46px] sm:min-h-[44px] px-4 bg-[#C81E3A] hover:bg-[#A6162F] disabled:bg-[#F3D1D8] disabled:text-[#9F737C] text-white font-semibold text-xs rounded-full flex items-center justify-center gap-1.5 cursor-pointer disabled:cursor-not-allowed shadow-xs"
                  >
                    <Download className="w-4 h-4" />
                    <span>Download Selected ({selectedIds.size})</span>
                  </button>
                )}
              </div>
            </div>

            <p className="text-[11px] text-[#784B54]">
              Direct downloads from Google Drive (no zipping). Allow multiple downloads if prompted.
            </p>
          </div>
        </div>
      )}

      {lightboxIndex !== null && (
        <Lightbox
          matches={sortedMatches}
          currentIndex={lightboxIndex}
          onClose={() => setLightboxIndex(null)}
          onNavigate={(nextIndex) => setLightboxIndex(nextIndex)}
        />
      )}
    </div>
  );
}
