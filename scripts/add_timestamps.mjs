#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import {
  parseExifTimestampFromBytes,
  parseTimestampFromFilename,
} from '../lib/exifTime.js';

const IMAGE_EXT_REGEX = /\.(jpe?g|png|webp|gif|bmp|avif|tiff?|heic|heif)$/i;
const EXIF_HEAD_BYTES = 65536;

function normalizeRelPath(p) {
  if (typeof p !== 'string') return '';
  return p
    .replace(/\\/g, '/')
    .replace(/^(\.\/)+/, '')
    .replace(/^\/+/, '')
    .replace(/\/+/g, '/')
    .trim();
}

function scanLocalFiles(rootDir) {
  const results = [];
  const queue = [{ absDir: rootDir, prefix: '' }];

  while (queue.length > 0) {
    const { absDir, prefix } = queue.shift();
    let entries;
    try {
      entries = fs.readdirSync(absDir, { withFileTypes: true });
    } catch {
      continue;
    }

    for (const entry of entries) {
      const fullPath = path.join(absDir, entry.name);
      const relPath = prefix ? `${prefix}/${entry.name}` : entry.name;

      let isDir = entry.isDirectory();
      let isFile = entry.isFile();
      if (entry.isSymbolicLink()) {
        try {
          const st = fs.statSync(fullPath);
          isDir = st.isDirectory();
          isFile = st.isFile();
        } catch {
          continue;
        }
      }

      if (isDir) {
        queue.push({ absDir: fullPath, prefix: relPath });
      } else if (isFile && IMAGE_EXT_REGEX.test(entry.name)) {
        results.push({ name: entry.name, relPath, fullPath });
      }
    }
  }

  return results;
}

function buildDriveLookup(driveEntries) {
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
    if (relPath && !exactPathMap.has(relPath)) exactPathMap.set(relPath, item.id);
    const lowerRel = relPath.toLowerCase();
    if (lowerRel && !lowerPathMap.has(lowerRel)) lowerPathMap.set(lowerRel, item.id);

    exactNameCounts.set(item.name, (exactNameCounts.get(item.name) || 0) + 1);
    const lowerName = item.name.toLowerCase();
    lowerNameCounts.set(lowerName, (lowerNameCounts.get(lowerName) || 0) + 1);

    if (!item.path) {
      if (!legacyExactNameMap.has(item.name)) legacyExactNameMap.set(item.name, item.id);
      if (!legacyLowerNameMap.has(lowerName)) legacyLowerNameMap.set(lowerName, item.id);
    }
  }

  for (const item of driveEntries) {
    if (!item || typeof item.name !== 'string' || typeof item.id !== 'string') continue;
    if (exactNameCounts.get(item.name) === 1) uniqueExactNameMap.set(item.name, item.id);
    const lowerName = item.name.toLowerCase();
    if (lowerNameCounts.get(lowerName) === 1) uniqueLowerNameMap.set(lowerName, item.id);
  }

  return {
    exactPathMap,
    lowerPathMap,
    uniqueExactNameMap,
    uniqueLowerNameMap,
    legacyExactNameMap,
    legacyLowerNameMap,
  };
}

function readTimestampWithSource(fullPath, fileName, headBuf) {
  let fd;
  try {
    fd = fs.openSync(fullPath, 'r');
    const bytesRead = fs.readSync(fd, headBuf, 0, EXIF_HEAD_BYTES, 0);
    if (bytesRead > 0) {
      const exifTs = parseExifTimestampFromBytes(headBuf.subarray(0, bytesRead));
      if (exifTs !== null) {
        return { t: exifTs, source: 'exif' };
      }
    }
  } catch {
    // Fallback below
  } finally {
    if (fd !== undefined) {
      try {
        fs.closeSync(fd);
      } catch {
        // Ignore close errors
      }
    }
  }

  const nameTs = parseTimestampFromFilename(fileName);
  if (nameTs !== null) {
    return { t: nameTs, source: 'filename' };
  }

  try {
    const st = fs.statSync(fullPath);
    if (Number.isFinite(st.mtimeMs) && st.mtimeMs > 0) {
      return { t: Math.round(st.mtimeMs), source: 'mtime' };
    }
  } catch {
    // Ignore stat errors
  }

  return { t: null, source: 'none' };
}

function main() {
  const [, , driveJsonArg, localDirArg] = process.argv;
  if (!driveJsonArg || !localDirArg) {
    console.error(
      'Usage: node scripts/add_timestamps.mjs <path-to-drive_files.json> <path-to-local-photos-folder>'
    );
    process.exit(1);
  }

  const driveJsonPath = path.resolve(driveJsonArg);
  const localDirPath = path.resolve(localDirArg);
  const metaPath = path.resolve(process.cwd(), 'data', 'meta.json');

  if (!fs.existsSync(metaPath)) {
    console.error(`Missing ${metaPath}`);
    process.exit(1);
  }

  const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  const driveEntries = JSON.parse(fs.readFileSync(driveJsonPath, 'utf8'));
  const lookup = buildDriveLookup(driveEntries);
  const rootFolderName = path.basename(localDirPath);
  const localFiles = scanLocalFiles(localDirPath);

  const idToLocal = new Map();
  for (const item of localFiles) {
    const primary = normalizeRelPath(item.relPath);
    const secondary = normalizeRelPath(`${rootFolderName}/${primary}`);
    const id =
      lookup.exactPathMap.get(primary) ??
      lookup.lowerPathMap.get(primary.toLowerCase()) ??
      lookup.exactPathMap.get(secondary) ??
      lookup.lowerPathMap.get(secondary.toLowerCase()) ??
      lookup.uniqueExactNameMap.get(item.name) ??
      lookup.uniqueLowerNameMap.get(item.name.toLowerCase()) ??
      lookup.legacyExactNameMap.get(item.name) ??
      lookup.legacyLowerNameMap.get(item.name.toLowerCase());
    if (id && !idToLocal.has(id)) {
      idToLocal.set(id, item);
    }
  }

  const headBuf = Buffer.allocUnsafe(EXIF_HEAD_BYTES);
  let fromExif = 0;
  let fromFilename = 0;
  let fromMtime = 0;
  let unmatched = 0;

  // Stamp `t` onto existing entries IN PLACE without changing meta.photos order
  for (let i = 0; i < meta.photos.length; i++) {
    const photo = meta.photos[i];
    const localItem = idToLocal.get(photo.id);
    if (!localItem) {
      unmatched += 1;
      continue;
    }

    const { t, source } = readTimestampWithSource(localItem.fullPath, localItem.name, headBuf);
    if (t !== null) {
      photo.t = t;
      if (source === 'exif') fromExif += 1;
      else if (source === 'filename') fromFilename += 1;
      else if (source === 'mtime') fromMtime += 1;
    } else {
      unmatched += 1;
    }
  }

  fs.writeFileSync(metaPath, JSON.stringify(meta));
  console.log(
    JSON.stringify(
      {
        totalPhotos: meta.photos.length,
        stamped: fromExif + fromFilename + fromMtime,
        fromExif,
        fromFilename,
        fromMtime,
        unmatched,
      },
      null,
      2
    )
  );
}

main();
