import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  FileArchive,
  FileJson,
  FolderOpen,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Upload,
} from 'lucide-react';
import {
  FACE_EMBEDDING_DIM,
  detectFacesWithDescriptors,
  loadFaceEngine,
} from '../lib/faceEngine.js';
import {
  concatInt8Chunks,
  quantizeEmbedding,
  scoreAllPhotosBinary,
} from '../../lib/matcher.js';
import {
  parseExifTimestampFromBytes,
  parseTimestampFromFilename,
} from '../../lib/exifTime.js';

const MAX_EDGE_PX = 1600;
const MIN_FACE_BOX_PX = 24;
const DEFAULT_DIM = FACE_EMBEDDING_DIM;
const IMAGE_EXT_REGEX = /\.(jpe?g|png|webp|gif|bmp|avif|tiff?|heic|heif)$/i;
const EXIF_HEAD_BYTES = 65536;

async function resolveBrowserFileTimestamp(file, fileName) {
  if (file) {
    try {
      const headBuf = await file.slice(0, EXIF_HEAD_BYTES).arrayBuffer();
      const exifTs = parseExifTimestampFromBytes(new Uint8Array(headBuf));
      if (exifTs !== null) {
        return exifTs;
      }
    } catch {
      // Fall back to filename or lastModified
    }
  }

  const nameTs = parseTimestampFromFilename(fileName || file?.name || '');
  if (nameTs !== null) {
    return nameTs;
  }

  if (file && typeof file.lastModified === 'number' && file.lastModified > 0) {
    return file.lastModified;
  }

  return null;
}

function isImageFile(file) {
  if (file.type && file.type.startsWith('image/')) {
    return true;
  }
  return IMAGE_EXT_REGEX.test(file.name);
}

function normalizeRelPath(p) {
  if (typeof p !== 'string') return '';
  return p
    .replace(/\\/g, '/')
    .replace(/^(\.\/)+/, '')
    .replace(/^\/+/, '')
    .replace(/\/+/g, '/')
    .trim();
}

function getLocalPathCandidates(entry) {
  const fileName = entry.name || entry.file?.name || '';
  if (entry.isServerEntry) {
    const primaryRelPath = normalizeRelPath(entry.relPath || fileName);
    const secondaryRelPath = entry.rootFolderName
      ? normalizeRelPath(`${entry.rootFolderName}/${primaryRelPath}`)
      : primaryRelPath;
    return {
      primaryRelPath,
      secondaryRelPath,
      fileName,
    };
  }

  const fullRelPath = normalizeRelPath(
    entry.relPath || entry.file?.webkitRelativePath || fileName
  );
  const slashIdx = fullRelPath.indexOf('/');
  const strippedRelPath = slashIdx >= 0 ? fullRelPath.slice(slashIdx + 1) : fullRelPath;
  return {
    primaryRelPath: strippedRelPath,
    secondaryRelPath: fullRelPath,
    fileName,
  };
}

async function readAllDirectoryEntries(dirReader) {
  const all = [];
  while (true) {
    const batch = await new Promise((resolve, reject) => {
      dirReader.readEntries(resolve, reject);
    });
    if (!batch || batch.length === 0) break;
    all.push(...batch);
  }
  return all;
}

async function collectDroppedEntry(entry, prefix = '') {
  if (entry.isFile) {
    const file = await new Promise((resolve, reject) => {
      entry.file(resolve, reject);
    });
    const relPath = prefix ? `${prefix}/${file.name}` : file.name;
    return [{ file, relPath }];
  }

  if (entry.isDirectory) {
    const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
    const reader = entry.createReader();
    const children = await readAllDirectoryEntries(reader);
    const collected = [];
    for (const child of children) {
      const sub = await collectDroppedEntry(child, nextPrefix);
      collected.push(...sub);
    }
    return collected;
  }

  return [];
}

async function collectDroppedItems(dataTransfer) {
  const items = Array.from(dataTransfer?.items || []);
  const entries = items
    .map((item) => (typeof item.webkitGetAsEntry === 'function' ? item.webkitGetAsEntry() : null))
    .filter(Boolean);

  if (entries.length > 0) {
    const collected = [];
    for (const entry of entries) {
      const sub = await collectDroppedEntry(entry, '');
      collected.push(...sub);
    }
    return collected;
  }

  return Array.from(dataTransfer?.files || []).map((file) => ({
    file,
    relPath: file.webkitRelativePath || file.name,
  }));
}

function formatDuration(ms) {
  const totalSec = Math.max(0, Math.round(ms / 1000));
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  if (hrs > 0) {
    return `${hrs}h ${String(mins).padStart(2, '0')}m ${String(secs).padStart(2, '0')}s`;
  }
  return `${mins}m ${String(secs).padStart(2, '0')}s`;
}

function formatBytesMb(bytes) {
  return (bytes / (1024 * 1024)).toFixed(2);
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function validateBinaryPair(meta, binBytes) {
  if (!meta || typeof meta.dim !== 'number' || meta.dim <= 0 || !Array.isArray(meta.photos)) {
    throw new Error('meta.json must have { "dim": number, "photos": [...] }.');
  }

  let expectedFaces = 0;
  for (let i = 0; i < meta.photos.length; i++) {
    const p = meta.photos[i];
    if (!p || typeof p.id !== 'string' || typeof p.n !== 'number' || p.n < 0) {
      throw new Error(`Invalid photo entry at index ${i} in meta.json.`);
    }
    expectedFaces += p.n;
  }

  const expectedBytes = expectedFaces * meta.dim;
  if (binBytes.length !== expectedBytes) {
    throw new Error(
      `faces.bin size mismatch: expected ${expectedBytes} bytes (${expectedFaces} faces x ${meta.dim}), got ${binBytes.length} bytes.`
    );
  }

  if (meta.dim !== FACE_EMBEDDING_DIM) {
    throw new Error(
      `This index uses ${meta.dim}-D embeddings from an older model. Re-index with the upgraded ResNet-34 engine (${FACE_EMBEDDING_DIM}-D).`
    );
  }

  return expectedFaces;
}

async function detectImageOnCanvas(source, reusableCanvas) {
  const bitmap = await createImageBitmap(source);
  try {
    const srcW = bitmap.width;
    const srcH = bitmap.height;
    const longest = Math.max(srcW, srcH);
    const scale = longest > MAX_EDGE_PX ? MAX_EDGE_PX / longest : 1;
    const targetW = Math.max(1, Math.round(srcW * scale));
    const targetH = Math.max(1, Math.round(srcH * scale));

    reusableCanvas.width = targetW;
    reusableCanvas.height = targetH;
    const ctx = reusableCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not acquire 2D canvas context');
    }
    ctx.clearRect(0, 0, targetW, targetH);
    ctx.drawImage(bitmap, 0, 0, targetW, targetH);
  } finally {
    bitmap.close();
  }

  return detectFacesWithDescriptors(reusableCanvas, {
    minConfidence: 0.35,
    maxResults: 50,
  });
}

function DriveThumbCard({ id, score, label }) {
  const [failed, setFailed] = useState(false);
  const thumbUrl = `https://drive.google.com/thumbnail?id=${encodeURIComponent(id)}&sz=w400`;
  const driveUrl = `https://drive.google.com/file/d/${encodeURIComponent(id)}/view`;

  return (
    <div className="bg-white/[0.04] border border-white/10 rounded-sm overflow-hidden">
      <div className="aspect-square bg-[#09090B] relative flex items-center justify-center">
        {failed ? (
          <a
            href={driveUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="text-[11px] font-mono text-[#22D3EE] underline p-2 text-center"
          >
            Open Drive ID {id.slice(0, 8)}...
          </a>
        ) : (
          <img
            src={thumbUrl}
            alt={`Drive photo ${id}`}
            referrerPolicy="no-referrer"
            loading="lazy"
            onError={() => setFailed(true)}
            className="w-full h-full object-cover"
          />
        )}
        <span className="absolute top-1.5 left-1.5 bg-[#09090B]/85 backdrop-blur-md border border-white/10 px-1.5 py-0.5 rounded-xs font-mono text-[11px] text-[#22D3EE]">
          {score.toFixed(3)}
        </span>
      </div>
      <div className="px-2 py-1.5 flex items-center justify-between gap-2 border-t border-white/10">
        <span className="font-mono text-[10px] text-zinc-400 truncate">{id}</span>
        {label && (
          <span className="font-mono text-[10px] uppercase text-zinc-400 shrink-0">{label}</span>
        )}
      </div>
    </div>
  );
}

export default function Indexer() {
  const [activeTab, setActiveTab] = useState('indexer');

  // Shared ResNet-34 face engine canvas & status
  const reusableCanvasRef = useRef(null);
  const [engineStatus, setEngineStatus] = useState('IDLE');

  // Tab A: Drive manifest
  const folderInputRef = useRef(null);
  const filesInputRef = useRef(null);
  const [driveEntries, setDriveEntries] = useState([]);
  const [driveDuplicateCount, setDriveDuplicateCount] = useState(0);
  const [driveError, setDriveError] = useState('');

  // Tab A: Optional Resume from existing meta.json + faces.bin
  const [resumeMetaFile, setResumeMetaFile] = useState(null);
  const [resumeBinFile, setResumeBinFile] = useState(null);
  const [resumedIndex, setResumedIndex] = useState(null); // { meta, embeddings, faceCount }
  const [resumeError, setResumeError] = useState('');

  // Tab A: Folder match lists
  const [matchedAllFiles, setMatchedAllFiles] = useState([]);
  const [unmatchedLocalNames, setUnmatchedLocalNames] = useState([]);
  const [missingDriveNames, setMissingDriveNames] = useState([]);
  const [showUnmatchedLocal, setShowUnmatchedLocal] = useState(false);
  const [showMissingDrive, setShowMissingDrive] = useState(false);
  const [folderNotice, setFolderNotice] = useState('');
  const [folderBusy, setFolderBusy] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [localFolderPath, setLocalFolderPath] = useState('');

  // Tab A: Int8 binary storage refs (keeps RAM low across 10k+ photos)
  const metaDimRef = useRef(DEFAULT_DIM);
  const metaPhotosRef = useRef([]);
  const embeddingChunksRef = useRef([]);

  // Tab A: Batch processing state
  const [runState, setRunState] = useState('idle'); // 'idle' | 'initializing' | 'running' | 'paused' | 'done' | 'cancelled'
  const [totalIndexedPhotos, setTotalIndexedPhotos] = useState(0);
  const [zeroFaceCount, setZeroFaceCount] = useState(0);
  const [processedCount, setProcessedCount] = useState(0);
  const [facesExtracted, setFacesExtracted] = useState(0);
  const [skippedFiles, setSkippedFiles] = useState([]);
  const [showSkippedFiles, setShowSkippedFiles] = useState(false);
  const [currentFilename, setCurrentFilename] = useState('');
  const [elapsedMs, setElapsedMs] = useState(0);
  const [binBytesCount, setBinBytesCount] = useState(0);
  const [processError, setProcessError] = useState('');
  const [exportVersion, setExportVersion] = useState(0);

  const pausedRef = useRef(false);
  const cancelledRef = useRef(false);
  const resumeResolverRef = useRef(null);
  const pauseStartedAtRef = useRef(null);
  const totalPausedMsRef = useRef(0);

  // Tab B: Local Threshold Calibrator
  const [calMetaFile, setCalMetaFile] = useState(null);
  const [calBinFile, setCalBinFile] = useState(null);
  const [calUploadedIndex, setCalUploadedIndex] = useState(null); // { meta, embeddings, faceCount }
  const [calibratorError, setCalibratorError] = useState('');
  const [threshold, setThreshold] = useState(0.58);
  const [scoredPhotos, setScoredPhotos] = useState([]);
  const [testSelfiePreview, setTestSelfiePreview] = useState('');
  const [testBusy, setTestBusy] = useState(false);
  const [webcamOpen, setWebcamOpen] = useState(false);
  const webcamVideoRef = useRef(null);
  const webcamStreamRef = useRef(null);

  // Ensure webkitdirectory attribute is always set on folder <input>
  useEffect(() => {
    const input = folderInputRef.current;
    if (input) {
      input.webkitdirectory = true;
      input.directory = true;
      input.setAttribute('webkitdirectory', '');
      input.setAttribute('directory', '');
    }
  }, [activeTab]);

  const stopCalibratorWebcam = useCallback(() => {
    const stream = webcamStreamRef.current;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      webcamStreamRef.current = null;
    }
    if (webcamVideoRef.current) {
      webcamVideoRef.current.srcObject = null;
    }
    setWebcamOpen(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCalibratorWebcam();
      if (testSelfiePreview) {
        URL.revokeObjectURL(testSelfiePreview);
      }
    };
  }, [stopCalibratorWebcam, testSelfiePreview]);

  useEffect(() => {
    if (activeTab !== 'calibrator') {
      stopCalibratorWebcam();
    }
  }, [activeTab, stopCalibratorWebcam]);

  async function ensureEngineReady() {
    return loadFaceEngine((stage) => setEngineStatus(stage));
  }

  function getReusableCanvas() {
    if (!reusableCanvasRef.current) {
      reusableCanvasRef.current = document.createElement('canvas');
    }
    return reusableCanvasRef.current;
  }

  const driveLookup = useMemo(() => {
    const exactPathMap = new Map();
    const lowerPathMap = new Map();
    const exactNameCounts = new Map();
    const lowerNameCounts = new Map();
    const uniqueExactNameMap = new Map();
    const uniqueLowerNameMap = new Map();
    const legacyExactNameMap = new Map();
    const legacyLowerNameMap = new Map();

    for (const item of driveEntries) {
      if (!item || typeof item.name !== 'string' || typeof item.id !== 'string') continue;

      const relPath = normalizeRelPath(item.path || item.name);
      if (relPath && !exactPathMap.has(relPath)) {
        exactPathMap.set(relPath, item.id);
      }
      const lowerRelPath = relPath.toLowerCase();
      if (lowerRelPath && !lowerPathMap.has(lowerRelPath)) {
        lowerPathMap.set(lowerRelPath, item.id);
      }

      exactNameCounts.set(item.name, (exactNameCounts.get(item.name) || 0) + 1);
      const lowerName = item.name.toLowerCase();
      lowerNameCounts.set(lowerName, (lowerNameCounts.get(lowerName) || 0) + 1);

      if (!item.path) {
        if (!legacyExactNameMap.has(item.name)) {
          legacyExactNameMap.set(item.name, item.id);
        }
        if (!legacyLowerNameMap.has(lowerName)) {
          legacyLowerNameMap.set(lowerName, item.id);
        }
      }
    }

    for (const item of driveEntries) {
      if (!item || typeof item.name !== 'string' || typeof item.id !== 'string') continue;
      if (exactNameCounts.get(item.name) === 1) {
        uniqueExactNameMap.set(item.name, item.id);
      }
      const lowerName = item.name.toLowerCase();
      if (lowerNameCounts.get(lowerName) === 1) {
        uniqueLowerNameMap.set(lowerName, item.id);
      }
    }

    return {
      exactPathMap,
      lowerPathMap,
      uniqueExactNameMap,
      uniqueLowerNameMap,
      legacyExactNameMap,
      legacyLowerNameMap,
    };
  }, [driveEntries]);

  async function parseBinaryFilesPair(metaFile, binFile) {
    const [metaText, binBuf] = await Promise.all([metaFile.text(), binFile.arrayBuffer()]);
    const parsedMeta = JSON.parse(metaText);
    const embeddings = new Int8Array(binBuf);
    const faceCount = validateBinaryPair(parsedMeta, embeddings);
    return { meta: parsedMeta, embeddings, faceCount };
  }

  async function tryLoadResumePair(nextMetaFile, nextBinFile) {
    setResumeError('');
    if (!nextMetaFile || !nextBinFile) {
      setResumedIndex(null);
      return;
    }
    try {
      const loaded = await parseBinaryFilesPair(nextMetaFile, nextBinFile);
      setResumedIndex(loaded);
    } catch (err) {
      setResumedIndex(null);
      setResumeError(err.message || 'Could not validate meta.json + faces.bin pair.');
    }
  }

  function handleClearResume() {
    setResumeMetaFile(null);
    setResumeBinFile(null);
    setResumedIndex(null);
    setResumeError('');
  }

  const resumedIdSet = useMemo(() => {
    if (!resumedIndex) return new Set();
    return new Set(resumedIndex.meta.photos.map((p) => p.id));
  }, [resumedIndex]);

  const { filesToIndex, skippedViaResumeCount } = useMemo(() => {
    if (!resumedIndex || resumedIdSet.size === 0) {
      return { filesToIndex: matchedAllFiles, skippedViaResumeCount: 0 };
    }
    const remaining = [];
    let skipped = 0;
    for (const item of matchedAllFiles) {
      if (resumedIdSet.has(item.id)) {
        skipped += 1;
      } else {
        remaining.push(item);
      }
    }
    return { filesToIndex: remaining, skippedViaResumeCount: skipped };
  }, [matchedAllFiles, resumedIndex, resumedIdSet]);

  async function handleDriveJsonUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;

    setDriveError('');
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (!Array.isArray(parsed)) {
        throw new Error('Expected a JSON array of { name, id } objects.');
      }

      const valid = parsed
        .filter((entry) => entry && typeof entry.name === 'string' && typeof entry.id === 'string')
        .map((entry) => {
          const normalizedPath =
            typeof entry.path === 'string' && entry.path.trim()
              ? normalizeRelPath(entry.path)
              : '';
          const out = normalizedPath
            ? { name: entry.name, path: normalizedPath, id: entry.id }
            : { name: entry.name, id: entry.id };
          if (typeof entry.time === 'number' && Number.isFinite(entry.time)) {
            out.time = entry.time;
          }
          return out;
        });
      if (valid.length === 0) {
        throw new Error('No valid { name, id } entries found in JSON.');
      }

      const dupCheck = new Set();
      let dupCount = 0;
      for (const entry of valid) {
        const key = entry.path || entry.name;
        if (dupCheck.has(key)) dupCount += 1;
        dupCheck.add(key);
      }

      setDriveEntries(valid);
      setDriveDuplicateCount(dupCount);
      setMatchedAllFiles([]);
      setUnmatchedLocalNames([]);
      setMissingDriveNames([]);
    } catch (err) {
      setDriveError(err.message || 'Could not parse drive_files.json');
    }
  }

  function processLocalEntries(entries) {
    if (!entries || entries.length === 0) {
      setFolderNotice(
        'No files were returned. Check the folder path or try "Choose Image Files".'
      );
      return;
    }

    const imageEntries = entries.filter((entry) =>
      entry.isServerEntry ? IMAGE_EXT_REGEX.test(entry.name || '') : isImageFile(entry.file)
    );
    if (imageEntries.length === 0) {
      setFolderNotice(
        `Selected ${entries.length} file(s), but none were recognized as supported images (JPG, PNG, WebP, etc.).`
      );
      return;
    }

    setFolderNotice('');
    const matched = [];
    const unmatchedLocal = [];
    const matchedDriveIds = new Set();

    for (const entry of imageEntries) {
      const { primaryRelPath, secondaryRelPath, fileName } = getLocalPathCandidates(entry);
      const id =
        driveLookup.exactPathMap.get(primaryRelPath) ??
        driveLookup.lowerPathMap.get(primaryRelPath.toLowerCase()) ??
        driveLookup.exactPathMap.get(secondaryRelPath) ??
        driveLookup.lowerPathMap.get(secondaryRelPath.toLowerCase()) ??
        driveLookup.uniqueExactNameMap.get(fileName) ??
        driveLookup.uniqueLowerNameMap.get(fileName.toLowerCase()) ??
        driveLookup.legacyExactNameMap.get(fileName) ??
        driveLookup.legacyLowerNameMap.get(fileName.toLowerCase());

      if (id) {
        matched.push({
          file: entry.file || null,
          devServerRelPath: entry.isServerEntry ? entry.relPath : null,
          name: fileName,
          t: typeof entry.t === 'number' && Number.isFinite(entry.t) ? entry.t : null,
          id,
        });
        matchedDriveIds.add(id);
      } else {
        unmatchedLocal.push(primaryRelPath || secondaryRelPath || fileName);
      }
    }

    const missingFromLocal = [];
    for (const entry of driveEntries) {
      if (!matchedDriveIds.has(entry.id)) {
        missingFromLocal.push(entry.path || entry.name);
      }
    }

    setMatchedAllFiles(matched);
    setUnmatchedLocalNames(unmatchedLocal);
    setMissingDriveNames(missingFromLocal);
    setRunState('idle');
    setProcessedCount(0);
    setFacesExtracted(0);
    setTotalIndexedPhotos(0);
    setZeroFaceCount(0);
    setSkippedFiles([]);
    setBinBytesCount(0);
    setProcessError('');
  }

  async function handleLoadLocalPath(e) {
    if (e) e.preventDefault();
    const dirPath = localFolderPath.trim();
    if (driveEntries.length === 0 || !dirPath || folderBusy) return;

    setFolderBusy(true);
    setFolderNotice('');
    try {
      const res = await fetch('/__dev-local-index/scan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dirPath }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setFolderNotice(data.error || 'Could not scan local folder path.');
        return;
      }

      const files = Array.isArray(data.files) ? data.files : [];
      processLocalEntries(
        files.map((f) => ({
          name: f.name,
          relPath: f.relPath,
          t: typeof f.t === 'number' ? f.t : null,
          rootFolderName: data.folderName || '',
          isServerEntry: true,
        }))
      );
    } catch (err) {
      setFolderNotice(err?.message || 'Failed to reach local dev folder scanner.');
    } finally {
      setFolderBusy(false);
    }
  }

  function handleFileInputChange(e) {
    const fileList = Array.from(e.target.files || []);
    // Reset input value so re-selecting the same folder or files triggers onChange
    e.target.value = '';
    processLocalEntries(
      fileList.map((file) => ({
        file,
        relPath: file.webkitRelativePath || file.name,
      }))
    );
  }

  async function handleDrop(e) {
    e.preventDefault();
    setIsDragOver(false);
    if (driveEntries.length === 0) return;

    setFolderBusy(true);
    setFolderNotice('');
    try {
      const items = await collectDroppedItems(e.dataTransfer);
      processLocalEntries(items);
    } catch (err) {
      setFolderNotice(err?.message || 'Could not read dropped files or folder.');
    } finally {
      setFolderBusy(false);
    }
  }

  async function waitIfPaused() {
    if (!pausedRef.current) return;
    await new Promise((resolve) => {
      resumeResolverRef.current = resolve;
    });
  }

  async function handleStartIndexing() {
    if (filesToIndex.length === 0 && !resumedIndex) return;

    pausedRef.current = false;
    cancelledRef.current = false;
    pauseStartedAtRef.current = null;
    totalPausedMsRef.current = 0;
    setProcessError('');
    setRunState('initializing');
    setProcessedCount(0);
    setSkippedFiles([]);
    setElapsedMs(0);

    let initialZeroFaces = 0;
    // Seed from existing checkpoint if resuming
    if (resumedIndex) {
      metaDimRef.current = resumedIndex.meta.dim;
      metaPhotosRef.current = [...resumedIndex.meta.photos];
      embeddingChunksRef.current =
        resumedIndex.embeddings.length > 0 ? [resumedIndex.embeddings] : [];
      for (let i = 0; i < resumedIndex.meta.photos.length; i++) {
        if (resumedIndex.meta.photos[i].n === 0) {
          initialZeroFaces += 1;
        }
      }
      setTotalIndexedPhotos(resumedIndex.meta.photos.length);
      setZeroFaceCount(initialZeroFaces);
      setFacesExtracted(resumedIndex.faceCount);
      setBinBytesCount(resumedIndex.embeddings.byteLength);
    } else {
      metaDimRef.current = DEFAULT_DIM;
      metaPhotosRef.current = [];
      embeddingChunksRef.current = [];
      setTotalIndexedPhotos(0);
      setZeroFaceCount(0);
      setFacesExtracted(0);
      setBinBytesCount(0);
    }

    try {
      await ensureEngineReady();
    } catch (err) {
      setProcessError(`Failed to initialize AI models: ${err.message}`);
      setRunState('idle');
      return;
    }

    const canvas = getReusableCanvas();
    let runningFaces = resumedIndex ? resumedIndex.faceCount : 0;
    let runningBytes = resumedIndex ? resumedIndex.embeddings.byteLength : 0;
    let runningPhotos = resumedIndex ? resumedIndex.meta.photos.length : 0;
    let runningZeroFaces = initialZeroFaces;
    const localSkipped = [];
    const startTime = performance.now();

    setRunState('running');

    for (let i = 0; i < filesToIndex.length; i++) {
      if (cancelledRef.current) break;
      await waitIfPaused();
      if (cancelledRef.current) break;

      const { file, devServerRelPath, name, t: precomputedTime, id } = filesToIndex[i];
      const displayName = name || file?.name || id;
      setCurrentFilename(displayName);

      try {
        let source = file;
        if (!source && devServerRelPath) {
          const resp = await fetch(
            `/__dev-local-index/file?rel=${encodeURIComponent(devServerRelPath)}`
          );
          if (!resp.ok) {
            throw new Error(`HTTP ${resp.status}`);
          }
          source = await resp.blob();
        }
        const photoTime =
          typeof precomputedTime === 'number' && Number.isFinite(precomputedTime)
            ? precomputedTime
            : await resolveBrowserFileTimestamp(file, displayName);
        const detections = await detectImageOnCanvas(source, canvas);
        const rawFaces = Array.isArray(detections) ? detections : [];

        const quantizedFaces = [];
        for (let j = 0; j < rawFaces.length; j++) {
          const det = rawFaces[j];
          const box = det?.detection?.box;
          const hasValidBox =
            box &&
            box.width >= MIN_FACE_BOX_PX &&
            box.height >= MIN_FACE_BOX_PX;
          const descriptor = det?.descriptor;

          if (hasValidBox && descriptor && descriptor.length === FACE_EMBEDDING_DIM) {
            const q = quantizeEmbedding(descriptor);
            if (q) {
              if (runningFaces === 0 && !resumedIndex) {
                metaDimRef.current = q.length;
              }
              if (q.length === metaDimRef.current) {
                quantizedFaces.push(q);
              }
            }
          }
        }

        if (quantizedFaces.length > 0) {
          const dim = metaDimRef.current;
          const photoChunk = new Int8Array(quantizedFaces.length * dim);
          for (let qIdx = 0; qIdx < quantizedFaces.length; qIdx++) {
            photoChunk.set(quantizedFaces[qIdx], qIdx * dim);
          }
          embeddingChunksRef.current.push(photoChunk);
          metaPhotosRef.current.push(
            photoTime !== null
              ? { id, n: quantizedFaces.length, t: photoTime }
              : { id, n: quantizedFaces.length }
          );

          runningPhotos += 1;
          runningFaces += quantizedFaces.length;
          runningBytes += photoChunk.byteLength;
        } else {
          // Record 0-face photos so checkpoint resumes skip already-checked images
          metaPhotosRef.current.push(photoTime !== null ? { id, n: 0, t: photoTime } : { id, n: 0 });
          runningPhotos += 1;
          runningZeroFaces += 1;
        }
      } catch (err) {
        const msg = `${displayName} (${err?.message || 'decode failed'})`;
        localSkipped.push(msg);
        console.warn(`[Indexer] Skipped unsupported/unreadable file ${msg}`);
      }

      const done = i + 1;
      setProcessedCount(done);
      setTotalIndexedPhotos(runningPhotos);
      setZeroFaceCount(runningZeroFaces);
      setFacesExtracted(runningFaces);
      setBinBytesCount(runningBytes);
      setElapsedMs(Math.max(0, performance.now() - startTime - totalPausedMsRef.current));

      if (localSkipped.length > 0 && (done % 5 === 0 || done === filesToIndex.length)) {
        setSkippedFiles([...localSkipped]);
      }

      // Yield briefly to keep UI responsive and allow Pause/Cancel clicks
      await new Promise((r) => setTimeout(r, 0));
    }

    setSkippedFiles([...localSkipped]);
    setExportVersion((v) => v + 1);
    setCurrentFilename('');

    if (cancelledRef.current) {
      setRunState('cancelled');
    } else {
      setRunState('done');
    }
  }

  function handlePauseResume() {
    if (runState === 'running') {
      pausedRef.current = true;
      pauseStartedAtRef.current = performance.now();
      setExportVersion((v) => v + 1);
      setRunState('paused');
    } else if (runState === 'paused') {
      if (pauseStartedAtRef.current !== null) {
        totalPausedMsRef.current += performance.now() - pauseStartedAtRef.current;
        pauseStartedAtRef.current = null;
      }
      pausedRef.current = false;
      setRunState('running');
      if (resumeResolverRef.current) {
        resumeResolverRef.current();
        resumeResolverRef.current = null;
      }
    }
  }

  function handleCancel() {
    cancelledRef.current = true;
    pausedRef.current = false;
    pauseStartedAtRef.current = null;
    if (resumeResolverRef.current) {
      resumeResolverRef.current();
      resumeResolverRef.current = null;
    }
  }

  function buildMetaBlob() {
    const payload = {
      dim: metaDimRef.current,
      photos: metaPhotosRef.current,
    };
    return new Blob([JSON.stringify(payload)], { type: 'application/json' });
  }

  function buildBinBlob() {
    return new Blob(embeddingChunksRef.current, { type: 'application/octet-stream' });
  }

  function handleDownloadMeta() {
    triggerBlobDownload(buildMetaBlob(), 'meta.json');
  }

  function handleDownloadBin() {
    triggerBlobDownload(buildBinBlob(), 'faces.bin');
  }

  function handleDownloadBoth() {
    triggerBlobDownload(buildMetaBlob(), 'meta.json');
    setTimeout(() => {
      triggerBlobDownload(buildBinBlob(), 'faces.bin');
    }, 250);
  }

  // Tab B: Calibrator binary source (only concatenated when Tab B is active to avoid O(N^2) churn during Tab A)
  const inMemoryIndex = useMemo(() => {
    if (
      activeTab !== 'calibrator' ||
      metaPhotosRef.current.length === 0 ||
      embeddingChunksRef.current.length === 0
    ) {
      return null;
    }
    const faceCount = metaPhotosRef.current.reduce((sum, p) => sum + p.n, 0);
    return {
      meta: {
        dim: metaDimRef.current,
        photos: metaPhotosRef.current,
      },
      embeddings: concatInt8Chunks(embeddingChunksRef.current),
      faceCount,
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab, exportVersion]);

  const activeCalibratorIndex = calUploadedIndex ?? inMemoryIndex;

  async function tryLoadCalibratorPair(nextMetaFile, nextBinFile) {
    setCalibratorError('');
    if (!nextMetaFile || !nextBinFile) {
      return;
    }
    try {
      const loaded = await parseBinaryFilesPair(nextMetaFile, nextBinFile);
      setCalUploadedIndex(loaded);
      setScoredPhotos([]);
    } catch (err) {
      setCalUploadedIndex(null);
      setCalibratorError(err.message || 'Invalid meta.json + faces.bin pair.');
    }
  }

  async function runCalibrationOnSource(source, previewUrl) {
    if (!activeCalibratorIndex || activeCalibratorIndex.meta.photos.length === 0) {
      setCalibratorError('Load meta.json + faces.bin or run Tab A first.');
      return;
    }

    setTestBusy(true);
    setCalibratorError('');
    if (testSelfiePreview) {
      URL.revokeObjectURL(testSelfiePreview);
    }
    setTestSelfiePreview(previewUrl);

    try {
      await ensureEngineReady();
      const canvas = getReusableCanvas();
      const detections = await detectImageOnCanvas(source, canvas);
      const validFaces = (Array.isArray(detections) ? detections : []).filter(
        (d) => d?.descriptor && d.descriptor.length === FACE_EMBEDDING_DIM
      );
      if (validFaces.length === 0) {
        setCalibratorError('No face detected in test selfie.');
        setScoredPhotos([]);
        return;
      }

      let bestFace = validFaces[0];
      let bestArea =
        (bestFace.detection?.box?.width || 0) * (bestFace.detection?.box?.height || 0);
      for (let i = 1; i < validFaces.length; i++) {
        const box = validFaces[i].detection?.box;
        const area = (box?.width || 0) * (box?.height || 0);
        if (area > bestArea) {
          bestArea = area;
          bestFace = validFaces[i];
        }
      }

      const scored = scoreAllPhotosBinary(
        activeCalibratorIndex.meta,
        activeCalibratorIndex.embeddings,
        Array.from(bestFace.descriptor)
      );
      setScoredPhotos(scored);
    } catch (err) {
      setCalibratorError(err.message || 'Failed to score test selfie.');
    } finally {
      setTestBusy(false);
    }
  }

  function handleTestSelfieUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    const previewUrl = URL.createObjectURL(file);
    runCalibrationOnSource(file, previewUrl);
  }

  async function handleStartCalibratorWebcam() {
    setCalibratorError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 720 }, height: { ideal: 720 } },
        audio: false,
      });
      webcamStreamRef.current = stream;
      setWebcamOpen(true);
      requestAnimationFrame(() => {
        if (webcamVideoRef.current) {
          webcamVideoRef.current.srcObject = stream;
          webcamVideoRef.current.play().catch(() => {});
        }
      });
    } catch (err) {
      setCalibratorError(err.message || 'Could not access webcam.');
    }
  }

  function handleSnapFromWebcam() {
    const videoEl = webcamVideoRef.current;
    if (!videoEl || videoEl.readyState < 2 || videoEl.videoWidth === 0) {
      setCalibratorError('Webcam frame is not ready yet.');
      return;
    }

    const snapCanvas = document.createElement('canvas');
    snapCanvas.width = videoEl.videoWidth;
    snapCanvas.height = videoEl.videoHeight;
    const ctx = snapCanvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(videoEl, 0, 0, snapCanvas.width, snapCanvas.height);

    snapCanvas.toBlob(
      (blob) => {
        stopCalibratorWebcam();
        if (!blob) return;
        const previewUrl = URL.createObjectURL(blob);
        runCalibrationOnSource(blob, previewUrl);
      },
      'image/jpeg',
      0.92
    );
  }

  const matchedAboveThreshold = useMemo(
    () => scoredPhotos.filter((p) => p.rawScore >= threshold),
    [scoredPhotos, threshold]
  );
  const justMissed = useMemo(
    () => scoredPhotos.filter((p) => p.rawScore < threshold).slice(0, 5),
    [scoredPhotos, threshold]
  );

  const progressPct =
    filesToIndex.length > 0
      ? Math.round((processedCount / filesToIndex.length) * 100)
      : resumedIndex && matchedAllFiles.length > 0
        ? 100
        : 0;
  const avgMsPerPhoto = processedCount > 0 ? elapsedMs / processedCount : 0;
  const etaMs =
    processedCount > 0 ? Math.max(0, (filesToIndex.length - processedCount) * avgMsPerPhoto) : 0;
  const canDownloadCheckpoint =
    totalIndexedPhotos > 0 && runState !== 'initializing';

  return (
    <div className="min-h-dvh w-full bg-[#09090B] text-zinc-100 px-4 py-6 sm:px-8">
      <div className="max-w-5xl mx-auto space-y-6">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-5">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <span className="w-2.5 h-2.5 rounded-xs bg-[#6366F1]" aria-hidden="true" />
              <span className="font-mono text-xs uppercase tracking-[0.2em] text-[#22D3EE]">
                Dev-Only Admin Tool // /admin-index
              </span>
            </div>
            <h1 className="text-2xl font-semibold tracking-tight">
              Binary Photo Indexer &amp; Threshold Calibrator
            </h1>
          </div>

          <span className="font-mono text-[11px] uppercase px-2.5 py-1 bg-white/[0.03] border border-white/10 rounded-xs text-zinc-400">
            ENGINE: {engineStatus}
          </span>
        </header>

        {/* Tab switcher */}
        <nav className="flex gap-2 border-b border-white/10 pb-3">
          <button
            type="button"
            onClick={() => setActiveTab('indexer')}
            className={`min-h-[44px] px-4 rounded-sm font-mono text-xs uppercase tracking-wider border cursor-pointer ${
              activeTab === 'indexer'
                ? 'bg-[#6366F1] text-white border-[#6366F1] font-semibold'
                : 'bg-white/[0.03] text-zinc-400 border-white/10 hover:text-zinc-100'
            }`}
          >
            Tab A // Batch Photo Indexer
          </button>

          <button
            type="button"
            onClick={() => setActiveTab('calibrator')}
            className={`min-h-[44px] px-4 rounded-sm font-mono text-xs uppercase tracking-wider border cursor-pointer ${
              activeTab === 'calibrator'
                ? 'bg-[#6366F1] text-white border-[#6366F1] font-semibold'
                : 'bg-white/[0.03] text-zinc-400 border-white/10 hover:text-zinc-100'
            }`}
          >
            Tab B // Threshold Calibrator
          </button>
        </nav>

        {activeTab === 'indexer' ? (
          <div className="space-y-6">
            {/* Step 1: Upload drive_files.json */}
            <section className="bg-white/[0.03] border border-white/10 rounded p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-widest text-[#22D3EE]">
                    Step 01
                  </p>
                  <h2 className="text-base font-semibold">Upload drive_files.json</h2>
                  <p className="text-xs text-zinc-400 mt-1">
                    Exported by <code>scripts/export_drive_ids.gs</code> (Drive API v3) from your
                    Google Drive event folder.
                  </p>
                </div>

                <label className="min-h-[44px] px-4 bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 rounded-sm font-mono text-xs uppercase tracking-wider flex items-center gap-2 cursor-pointer">
                  <FileJson className="w-4 h-4 text-[#22D3EE]" />
                  <span>Select drive_files.json</span>
                  <input
                    type="file"
                    accept=".json,application/json"
                    onChange={handleDriveJsonUpload}
                    className="sr-only"
                  />
                </label>
              </div>

              {driveError && (
                <div className="bg-white/[0.04] border border-[#22D3EE]/40 text-rose-400 text-xs px-3 py-2 rounded-sm font-mono">
                  {driveError}
                </div>
              )}

              {driveEntries.length > 0 && (
                <div className="flex flex-wrap items-center gap-3 text-xs font-mono bg-white/[0.04] border border-white/10 px-3.5 py-2.5 rounded-sm">
                  <CheckCircle2 className="w-4 h-4 text-[#22D3EE]" />
                  <span>LOADED DRIVE IDS: {driveEntries.length}</span>
                  {driveDuplicateCount > 0 && (
                    <span className="text-[#22D3EE]">
                      ({driveDuplicateCount} duplicate paths detected in manifest)
                    </span>
                  )}
                </div>
              )}
            </section>

            {/* Optional Resume from existing index */}
            <section className="bg-white/[0.03] border border-white/10 rounded p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-widest text-zinc-400">
                    Optional Checkpoint
                  </p>
                  <h2 className="text-base font-semibold">Resume from existing index</h2>
                  <p className="text-xs text-zinc-400 mt-1">
                    Load an existing <code>meta.json</code> + <code>faces.bin</code> pair to skip
                    already-indexed Drive IDs and append only new photos.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <label className="min-h-[44px] px-3.5 bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 rounded-sm font-mono text-xs uppercase tracking-wider flex items-center gap-2 cursor-pointer">
                    <FileJson className="w-4 h-4 text-[#22D3EE]" />
                    <span>{resumeMetaFile ? resumeMetaFile.name : 'Select meta.json'}</span>
                    <input
                      type="file"
                      accept=".json,application/json"
                      onChange={(e) => {
                        const f = e.target.files?.[0] || null;
                        setResumeMetaFile(f);
                        tryLoadResumePair(f, resumeBinFile);
                      }}
                      className="sr-only"
                    />
                  </label>

                  <label className="min-h-[44px] px-3.5 bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 rounded-sm font-mono text-xs uppercase tracking-wider flex items-center gap-2 cursor-pointer">
                    <FileArchive className="w-4 h-4 text-[#22D3EE]" />
                    <span>{resumeBinFile ? resumeBinFile.name : 'Select faces.bin'}</span>
                    <input
                      type="file"
                      accept=".bin,application/octet-stream"
                      onChange={(e) => {
                        const f = e.target.files?.[0] || null;
                        setResumeBinFile(f);
                        tryLoadResumePair(resumeMetaFile, f);
                      }}
                      className="sr-only"
                    />
                  </label>

                  {(resumeMetaFile || resumeBinFile) && (
                    <button
                      type="button"
                      onClick={handleClearResume}
                      className="min-h-[44px] px-3 bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 text-zinc-400 font-mono text-xs uppercase rounded-sm flex items-center gap-1.5 cursor-pointer"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>Clear</span>
                    </button>
                  )}
                </div>
              </div>

              {resumeError && (
                <div className="bg-white/[0.04] border border-[#22D3EE]/40 text-rose-400 text-xs px-3 py-2 rounded-sm font-mono">
                  {resumeError}
                </div>
              )}

              {resumedIndex && (
                <div className="flex flex-wrap items-center gap-3 text-xs font-mono bg-white/[0.04] border border-white/10 px-3.5 py-2.5 rounded-sm">
                  <CheckCircle2 className="w-4 h-4 text-[#22D3EE]" />
                  <span>
                    CHECKPOINT LOADED: {resumedIndex.meta.photos.length} PHOTOS //{' '}
                    {resumedIndex.faceCount} FACES ({formatBytesMb(resumedIndex.embeddings.byteLength)}{' '}
                    MB)
                  </span>
                </div>
              )}
            </section>

            {/* Step 2: Select local photos folder or files */}
            <section
              onDragOver={(e) => {
                if (driveEntries.length === 0) return;
                e.preventDefault();
                if (!isDragOver) setIsDragOver(true);
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={handleDrop}
              className={`bg-white/[0.03] border rounded p-5 space-y-4 transition-colors ${
                isDragOver && driveEntries.length > 0
                  ? 'border-[#6366F1] bg-white/[0.04]'
                  : 'border-white/10'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-widest text-[#22D3EE]">
                    Step 02
                  </p>
                  <h2 className="text-base font-semibold">Select Local Photos Folder</h2>
                  <p className="text-xs text-zinc-400 mt-1">
                    Select your event folder, pick image files directly, or drag &amp; drop a
                    folder/files here. Processing runs 100% locally in Int8 binary memory.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={driveEntries.length === 0 || folderBusy}
                    onClick={() => folderInputRef.current?.click()}
                    className={`min-h-[44px] px-4 border rounded-sm font-mono text-xs uppercase tracking-wider flex items-center gap-2 ${
                      driveEntries.length === 0 || folderBusy
                        ? 'bg-white/[0.04] border-white/10 text-zinc-500 cursor-not-allowed'
                        : 'bg-white/[0.04] hover:bg-white/[0.08] border-white/10 text-zinc-100 cursor-pointer'
                    }`}
                  >
                    <FolderOpen className="w-4 h-4 text-[#22D3EE]" />
                    <span>Choose Photo Folder</span>
                  </button>

                  <button
                    type="button"
                    disabled={driveEntries.length === 0 || folderBusy}
                    onClick={() => filesInputRef.current?.click()}
                    className={`min-h-[44px] px-4 border rounded-sm font-mono text-xs uppercase tracking-wider flex items-center gap-2 ${
                      driveEntries.length === 0 || folderBusy
                        ? 'bg-white/[0.04] border-white/10 text-zinc-500 cursor-not-allowed'
                        : 'bg-white/[0.04] hover:bg-white/[0.08] border-white/10 text-zinc-100 cursor-pointer'
                    }`}
                  >
                    <Upload className="w-4 h-4 text-[#22D3EE]" />
                    <span>Choose Image Files</span>
                  </button>

                  <input
                    ref={folderInputRef}
                    type="file"
                    multiple
                    disabled={driveEntries.length === 0}
                    onChange={handleFileInputChange}
                    className="sr-only"
                  />
                  <input
                    ref={filesInputRef}
                    type="file"
                    multiple
                    accept="image/*"
                    disabled={driveEntries.length === 0}
                    onChange={handleFileInputChange}
                    className="sr-only"
                  />
                </div>
              </div>

              <form onSubmit={handleLoadLocalPath} className="flex flex-col sm:flex-row gap-2">
                <input
                  type="text"
                  value={localFolderPath}
                  onChange={(e) => setLocalFolderPath(e.target.value)}
                  disabled={driveEntries.length === 0 || folderBusy}
                  placeholder="/path/to/your/photos-folder"
                  aria-label="Local photo folder path"
                  className="flex-1 min-h-[44px] px-3 bg-white/[0.04] border border-white/10 rounded-sm font-mono text-xs text-zinc-100 placeholder:text-zinc-500 disabled:opacity-50"
                />
                <button
                  type="submit"
                  disabled={driveEntries.length === 0 || folderBusy || !localFolderPath.trim()}
                  className="min-h-[44px] px-4 bg-[#6366F1] hover:bg-[#4F46E5] disabled:bg-white/[0.06] disabled:text-zinc-500 text-white font-semibold font-mono text-xs uppercase tracking-wider rounded-sm flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed shrink-0"
                >
                  <FolderOpen className="w-4 h-4" />
                  <span>{folderBusy ? 'Scanning...' : 'Load Folder Path'}</span>
                </button>
              </form>

              {driveEntries.length > 0 && (
                <p className="font-mono text-[11px] text-zinc-400">
                  Recommended on Linux: paste your local photos folder path above and click{' '}
                  <strong>Load Folder Path</strong> to read directly from disk (bypasses browser
                  file-dialog limits on large folders).
                </p>
              )}

              {folderBusy && (
                <div className="bg-white/[0.04] border border-white/10 text-[#22D3EE] text-xs px-3 py-2 rounded-sm font-mono">
                  Scanning local folder...
                </div>
              )}

              {folderNotice && (
                <div className="bg-white/[0.04] border border-[#6366F1]/40 text-[#22D3EE] text-xs px-3 py-2 rounded-sm font-mono">
                  {folderNotice}
                </div>
              )}

              {(matchedAllFiles.length > 0 ||
                unmatchedLocalNames.length > 0 ||
                missingDriveNames.length > 0) && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs">
                    <div className="bg-white/[0.04] border border-white/10 p-3 rounded-sm">
                      <p className="text-zinc-400 text-[11px]">NEW TO INDEX</p>
                      <p className="text-lg text-[#22D3EE] mt-0.5">{filesToIndex.length}</p>
                    </div>
                    <div className="bg-white/[0.04] border border-white/10 p-3 rounded-sm">
                      <p className="text-zinc-400 text-[11px]">SKIPPED (RESUMED)</p>
                      <p className="text-lg text-zinc-100 mt-0.5">{skippedViaResumeCount}</p>
                    </div>
                    <div className="bg-white/[0.04] border border-white/10 p-3 rounded-sm">
                      <p className="text-zinc-400 text-[11px]">LOCAL NOT IN DRIVE JSON</p>
                      <p className="text-lg text-zinc-100 mt-0.5">{unmatchedLocalNames.length}</p>
                    </div>
                    <div className="bg-white/[0.04] border border-white/10 p-3 rounded-sm">
                      <p className="text-zinc-400 text-[11px]">DRIVE IDS MISSING LOCALLY</p>
                      <p className="text-lg text-zinc-100 mt-0.5">{missingDriveNames.length}</p>
                    </div>
                  </div>

                  {unmatchedLocalNames.length > 0 && (
                    <div className="bg-white/[0.04] border border-white/10 rounded-sm">
                      <button
                        type="button"
                        onClick={() => setShowUnmatchedLocal((prev) => !prev)}
                        className="w-full px-3.5 py-2.5 flex items-center justify-between text-xs font-mono text-[#22D3EE] cursor-pointer"
                      >
                        <span className="flex items-center gap-2">
                          <AlertTriangle className="w-3.5 h-3.5" />
                          {unmatchedLocalNames.length} local image(s) not found in drive_files.json
                        </span>
                        {showUnmatchedLocal ? (
                          <ChevronDown className="w-4 h-4" />
                        ) : (
                          <ChevronRight className="w-4 h-4" />
                        )}
                      </button>
                      {showUnmatchedLocal && (
                        <ul className="px-3.5 pb-3 max-h-40 overflow-y-auto text-xs font-mono text-zinc-400 space-y-1 border-t border-white/10 pt-2">
                          {unmatchedLocalNames.map((name, idx) => (
                            <li key={`${idx}-${name}`} className="truncate">
                              {name}
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}

                  {missingDriveNames.length > 0 && (
                    <div className="bg-white/[0.04] border border-white/10 rounded-sm">
                      <button
                        type="button"
                        onClick={() => setShowMissingDrive((prev) => !prev)}
                        className="w-full px-3.5 py-2.5 flex items-center justify-between text-xs font-mono text-zinc-400 cursor-pointer"
                      >
                        <span className="flex items-center gap-2">
                          <AlertTriangle className="w-3.5 h-3.5 text-[#22D3EE]" />
                          {missingDriveNames.length} Drive image(s) missing from local folder
                        </span>
                        {showMissingDrive ? (
                          <ChevronDown className="w-4 h-4" />
                        ) : (
                          <ChevronRight className="w-4 h-4" />
                        )}
                      </button>
                      {showMissingDrive && (
                        <ul className="px-3.5 pb-3 max-h-40 overflow-y-auto text-xs font-mono text-zinc-400 space-y-1 border-t border-white/10 pt-2">
                          {missingDriveNames.map((name, idx) => (
                            <li key={`${idx}-${name}`} className="truncate">
                              {name}
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* Step 3: Batch processing & Export */}
            <section className="bg-white/[0.03] border border-white/10 rounded p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-widest text-[#22D3EE]">
                    Step 03
                  </p>
                  <h2 className="text-base font-semibold">
                    Extract Int8 Face Vectors &amp; Export Checkpoint
                  </h2>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {(runState === 'idle' || runState === 'done' || runState === 'cancelled') && (
                    <button
                      type="button"
                      disabled={filesToIndex.length === 0 && !resumedIndex}
                      onClick={handleStartIndexing}
                      className="min-h-[44px] px-4 bg-[#6366F1] hover:bg-[#4F46E5] disabled:bg-white/[0.06] disabled:text-zinc-500 text-white font-semibold text-xs uppercase tracking-wider font-mono rounded-sm flex items-center gap-2 cursor-pointer disabled:cursor-not-allowed"
                    >
                      <Play className="w-4 h-4" />
                      <span>
                        {runState === 'done' ? 'Re-Run Indexing' : 'Start Indexing'}
                      </span>
                    </button>
                  )}

                  {(runState === 'running' || runState === 'paused') && (
                    <>
                      <button
                        type="button"
                        onClick={handlePauseResume}
                        className="min-h-[44px] px-4 bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 text-zinc-100 font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 cursor-pointer"
                      >
                        {runState === 'paused' ? (
                          <>
                            <Play className="w-4 h-4 text-[#22D3EE]" />
                            <span>Resume</span>
                          </>
                        ) : (
                          <>
                            <Pause className="w-4 h-4 text-[#22D3EE]" />
                            <span>Pause</span>
                          </>
                        )}
                      </button>

                      <button
                        type="button"
                        onClick={handleCancel}
                        className="min-h-[44px] px-4 bg-white/[0.04] hover:bg-white/[0.08] border border-[#22D3EE]/40 text-rose-400 font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 cursor-pointer"
                      >
                        <Square className="w-3.5 h-3.5" />
                        <span>Cancel</span>
                      </button>
                    </>
                  )}
                </div>
              </div>

              {processError && (
                <div className="bg-white/[0.04] border border-[#22D3EE]/40 text-rose-400 text-xs px-3.5 py-2.5 rounded-sm font-mono">
                  {processError}
                </div>
              )}

              {/* Progress bar + live telemetry */}
              <div className="space-y-3">
                <div className="w-full h-2 bg-white/[0.04] border border-white/10 rounded-xs overflow-hidden">
                  <div
                    className="h-full bg-[#6366F1] transition-all duration-150"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5 font-mono text-xs">
                  <div className="bg-white/[0.04] border border-white/10 p-2.5 rounded-sm">
                    <p className="text-[10px] text-zinc-400">NEW PROGRESS</p>
                    <p className="text-zinc-100 mt-0.5">
                      {processedCount} / {filesToIndex.length} ({progressPct}%)
                    </p>
                  </div>
                  <div className="bg-white/[0.04] border border-white/10 p-2.5 rounded-sm">
                    <p className="text-[10px] text-zinc-400">ELAPSED / ETA</p>
                    <p className="text-zinc-100 mt-0.5">
                      {formatDuration(elapsedMs)} / {formatDuration(etaMs)}
                    </p>
                  </div>
                  <div className="bg-white/[0.04] border border-white/10 p-2.5 rounded-sm">
                    <p className="text-[10px] text-zinc-400">TOTAL FACES</p>
                    <p className="text-[#22D3EE] mt-0.5">{facesExtracted}</p>
                  </div>
                  <div className="bg-white/[0.04] border border-white/10 p-2.5 rounded-sm">
                    <p className="text-[10px] text-zinc-400">INDEXED PHOTOS</p>
                    <p className="text-zinc-100 mt-0.5">
                      {totalIndexedPhotos}
                      {zeroFaceCount > 0 ? ` (${zeroFaceCount} 0-face)` : ''}
                      {skippedFiles.length > 0 ? ` (${skippedFiles.length} warn)` : ''}
                    </p>
                  </div>
                  <div className="bg-white/[0.04] border border-white/10 p-2.5 rounded-sm">
                    <p className="text-[10px] text-zinc-400">FACES.BIN SIZE</p>
                    <p className="text-zinc-100 mt-0.5">{formatBytesMb(binBytesCount)} MB</p>
                  </div>
                </div>

                {currentFilename && (
                  <p className="font-mono text-xs text-zinc-400 truncate">
                    PROCESSING: <span className="text-zinc-100">{currentFilename}</span>
                  </p>
                )}

                {skippedFiles.length > 0 && (
                  <div className="bg-white/[0.04] border border-white/10 rounded-sm">
                    <button
                      type="button"
                      onClick={() => setShowSkippedFiles((prev) => !prev)}
                      className="w-full px-3.5 py-2.5 flex items-center justify-between text-xs font-mono text-[#22D3EE] cursor-pointer"
                    >
                      <span className="flex items-center gap-2">
                        <AlertTriangle className="w-3.5 h-3.5" />
                        {skippedFiles.length} file(s) skipped (unsupported format or decode error)
                      </span>
                      {showSkippedFiles ? (
                        <ChevronDown className="w-4 h-4" />
                      ) : (
                        <ChevronRight className="w-4 h-4" />
                      )}
                    </button>
                    {showSkippedFiles && (
                      <ul className="px-3.5 pb-3 max-h-40 overflow-y-auto text-xs font-mono text-zinc-400 space-y-1 border-t border-white/10 pt-2">
                        {skippedFiles.map((entry, idx) => (
                          <li key={`${idx}-${entry}`} className="truncate">
                            {entry}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}

                {canDownloadCheckpoint && (
                  <div className="bg-white/[0.04] border border-white/10 p-4 rounded-sm space-y-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={handleDownloadBoth}
                        className="min-h-[44px] px-4 bg-[#6366F1] hover:bg-[#4F46E5] text-white font-semibold font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 cursor-pointer"
                      >
                        <Download className="w-4 h-4" />
                        <span>Download Both (Checkpoint)</span>
                      </button>

                      <button
                        type="button"
                        onClick={handleDownloadMeta}
                        className="min-h-[44px] px-3.5 bg-white/[0.03] hover:bg-white/[0.08] border border-white/10 text-zinc-100 font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 cursor-pointer"
                      >
                        <FileJson className="w-4 h-4 text-[#22D3EE]" />
                        <span>Download meta.json</span>
                      </button>

                      <button
                        type="button"
                        onClick={handleDownloadBin}
                        className="min-h-[44px] px-3.5 bg-white/[0.03] hover:bg-white/[0.08] border border-white/10 text-zinc-100 font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 cursor-pointer"
                      >
                        <FileArchive className="w-4 h-4 text-[#22D3EE]" />
                        <span>Download faces.bin</span>
                      </button>
                    </div>

                    <p className="text-xs text-zinc-400 leading-relaxed">
                      Save both files into <code>/data/meta.json</code> and{' '}
                      <code>/data/faces.bin</code> (works midway while paused as a checkpoint or
                      when complete), then tune <code>MATCH_THRESHOLD</code> in{' '}
                      <strong>Tab B // Threshold Calibrator</strong>.
                    </p>
                  </div>
                )}
              </div>
            </section>
          </div>
        ) : (
          /* Tab B — Local Threshold Calibrator */
          <div className="space-y-6">
            <section className="bg-white/[0.03] border border-white/10 rounded p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-widest text-[#22D3EE]">
                    Binary Index Source
                  </p>
                  <h2 className="text-base font-semibold">
                    Load meta.json + faces.bin for Calibration
                  </h2>
                  <p className="text-xs text-zinc-400 mt-1">
                    {calUploadedIndex
                      ? `Loaded uploaded binary index (${calUploadedIndex.meta.photos.length} photos, ${calUploadedIndex.faceCount} faces)`
                      : inMemoryIndex
                        ? `Using in-memory binary index from Tab A (${inMemoryIndex.meta.photos.length} photos, ${inMemoryIndex.faceCount} faces)`
                        : 'Select both /data/meta.json and /data/faces.bin or run Tab A first.'}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <label className="min-h-[44px] px-3.5 bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 rounded-sm font-mono text-xs uppercase tracking-wider flex items-center gap-2 cursor-pointer">
                    <FileJson className="w-4 h-4 text-[#22D3EE]" />
                    <span>{calMetaFile ? calMetaFile.name : 'Upload meta.json'}</span>
                    <input
                      type="file"
                      accept=".json,application/json"
                      onChange={(e) => {
                        const f = e.target.files?.[0] || null;
                        setCalMetaFile(f);
                        tryLoadCalibratorPair(f, calBinFile);
                      }}
                      className="sr-only"
                    />
                  </label>

                  <label className="min-h-[44px] px-3.5 bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 rounded-sm font-mono text-xs uppercase tracking-wider flex items-center gap-2 cursor-pointer">
                    <FileArchive className="w-4 h-4 text-[#22D3EE]" />
                    <span>{calBinFile ? calBinFile.name : 'Upload faces.bin'}</span>
                    <input
                      type="file"
                      accept=".bin,application/octet-stream"
                      onChange={(e) => {
                        const f = e.target.files?.[0] || null;
                        setCalBinFile(f);
                        tryLoadCalibratorPair(calMetaFile, f);
                      }}
                      className="sr-only"
                    />
                  </label>
                </div>
              </div>

              <div className="border-t border-white/10 pt-4 flex flex-wrap items-center gap-3">
                <label className="min-h-[44px] px-4 bg-[#6366F1] hover:bg-[#4F46E5] text-white font-semibold font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 cursor-pointer">
                  <Upload className="w-4 h-4" />
                  <span>Upload Test Selfie</span>
                  <input
                    type="file"
                    accept="image/*"
                    onChange={handleTestSelfieUpload}
                    className="sr-only"
                  />
                </label>

                {!webcamOpen ? (
                  <button
                    type="button"
                    onClick={handleStartCalibratorWebcam}
                    className="min-h-[44px] px-4 bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 text-zinc-100 font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 cursor-pointer"
                  >
                    <Camera className="w-4 h-4 text-[#22D3EE]" />
                    <span>Snap From Webcam</span>
                  </button>
                ) : (
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={handleSnapFromWebcam}
                      className="min-h-[44px] px-4 bg-[#6366F1] hover:bg-[#4F46E5] text-white font-semibold font-mono text-xs uppercase tracking-wider rounded-sm cursor-pointer"
                    >
                      Capture Frame
                    </button>
                    <button
                      type="button"
                      onClick={stopCalibratorWebcam}
                      className="min-h-[44px] px-3 bg-white/[0.04] border border-white/10 text-zinc-400 font-mono text-xs uppercase rounded-sm cursor-pointer"
                    >
                      Close Camera
                    </button>
                  </div>
                )}

                {testBusy && (
                  <span className="font-mono text-xs text-[#22D3EE]">
                    ANALYZING &amp; SCORING...
                  </span>
                )}
              </div>

              {webcamOpen && (
                <div className="max-w-xs bg-[#09090B] border border-white/10 rounded-sm overflow-hidden">
                  <video
                    ref={webcamVideoRef}
                    autoPlay
                    playsInline
                    muted
                    style={{ transform: 'scaleX(-1)' }}
                    className="w-full aspect-square object-cover"
                  />
                </div>
              )}

              {testSelfiePreview && !webcamOpen && (
                <div className="flex items-center gap-3">
                  <img
                    src={testSelfiePreview}
                    alt="Test selfie preview"
                    className="w-16 h-16 object-cover rounded-sm border border-white/10"
                  />
                  <span className="font-mono text-xs text-zinc-400">
                    Test query ready. Adjust the threshold slider below to inspect Int8 cosine
                    matches.
                  </span>
                </div>
              )}

              {calibratorError && (
                <div className="bg-white/[0.04] border border-[#22D3EE]/40 text-rose-400 text-xs px-3.5 py-2.5 rounded-sm font-mono">
                  {calibratorError}
                </div>
              )}
            </section>

            {/* Threshold slider & live results */}
            <section className="bg-white/[0.03] border border-white/10 rounded p-5 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex items-center gap-2">
                  <SlidersHorizontal className="w-4 h-4 text-[#22D3EE]" />
                  <h2 className="text-base font-semibold">Live Threshold Slider</h2>
                </div>

                <div className="font-mono text-sm bg-white/[0.04] border border-white/10 px-3 py-1.5 rounded-sm">
                  MATCH_THRESHOLD ={' '}
                  <span className="text-[#22D3EE] font-semibold">{threshold.toFixed(2)}</span>
                </div>
              </div>

              <div className="space-y-1.5">
                <input
                  type="range"
                  min="0.30"
                  max="0.90"
                  step="0.01"
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="w-full accent-[#6366F1] cursor-pointer"
                />
                <div className="flex justify-between font-mono text-[11px] text-zinc-400">
                  <span>0.30 (Looser)</span>
                  <span>0.58 (Default)</span>
                  <span>0.90 (Stricter)</span>
                </div>
              </div>

              {scoredPhotos.length > 0 && (
                <div className="space-y-6 pt-2">
                  <div>
                    <h3 className="font-mono text-xs uppercase tracking-wider text-zinc-100 mb-3">
                      Matched Photos ({matchedAboveThreshold.length})
                    </h3>
                    {matchedAboveThreshold.length === 0 ? (
                      <p className="text-xs text-zinc-400 font-mono">
                        No photos at or above {threshold.toFixed(2)}. Lower the slider to inspect
                        candidates.
                      </p>
                    ) : (
                      <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 gap-3">
                        {matchedAboveThreshold.map((item) => (
                          <DriveThumbCard
                            key={item.id}
                            id={item.id}
                            score={item.rawScore}
                            label="MATCH"
                          />
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="border-t border-white/10 pt-5">
                    <h3 className="font-mono text-xs uppercase tracking-wider text-zinc-400 mb-3">
                      Top 5 Just Missed (Below {threshold.toFixed(2)})
                    </h3>
                    {justMissed.length === 0 ? (
                      <p className="text-xs text-zinc-400 font-mono">
                        All scored photos are above the current threshold.
                      </p>
                    ) : (
                      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                        {justMissed.map((item) => (
                          <DriveThumbCard
                            key={item.id}
                            id={item.id}
                            score={item.rawScore}
                            label="MISSED"
                          />
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </section>
          </div>
        )}
      </div>
    </div>
  );
}
