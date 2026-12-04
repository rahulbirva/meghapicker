/**
 * Pure isomorphic JPEG EXIF capture-time & filename timestamp helpers.
 * Runs cleanly in both Node.js (Vite dev middleware / CLI) and browser (Indexer).
 */

function parseExifDateString(str) {
  if (typeof str !== 'string') return null;
  const match = str.match(/^(\d{4}):(\d{2}):(\d{2})\s+(\d{2}):(\d{2}):(\d{2})/);
  if (!match) return null;

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4]);
  const minute = Number(match[5]);
  const second = Number(match[6]);

  if (
    year < 1990 ||
    year > 2100 ||
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > 31 ||
    hour > 23 ||
    minute > 59 ||
    second > 59
  ) {
    return null;
  }

  const ts = Date.UTC(year, month - 1, day, hour, minute, second);
  return Number.isFinite(ts) ? ts : null;
}

function readAscii(view, offset, count) {
  if (offset < 0 || count <= 0 || offset + count > view.byteLength) {
    return '';
  }
  let out = '';
  for (let i = 0; i < count; i++) {
    const ch = view.getUint8(offset + i);
    if (ch === 0) break;
    out += String.fromCharCode(ch);
  }
  return out;
}

function readIfdTags(view, tiffStart, ifdRelOffset, littleEndian, targetTags) {
  const found = {};
  const ifdAbs = tiffStart + ifdRelOffset;
  if (ifdAbs < tiffStart || ifdAbs + 2 > view.byteLength) {
    return found;
  }

  const entryCount = view.getUint16(ifdAbs, littleEndian);
  for (let i = 0; i < entryCount; i++) {
    const entryOffset = ifdAbs + 2 + i * 12;
    if (entryOffset + 12 > view.byteLength) break;

    const tag = view.getUint16(entryOffset, littleEndian);
    if (!targetTags.has(tag)) continue;

    const type = view.getUint16(entryOffset + 2, littleEndian);
    const count = view.getUint32(entryOffset + 4, littleEndian);

    if (type === 4 && count === 1) {
      // LONG pointer (e.g. ExifIFD)
      found[tag] = view.getUint32(entryOffset + 8, littleEndian);
    } else if (type === 2 && count > 0) {
      // ASCII string (4 bytes or fewer inline, otherwise relative offset from TIFF header)
      const strOffset =
        count <= 4 ? entryOffset + 8 : tiffStart + view.getUint32(entryOffset + 8, littleEndian);
      found[tag] = readAscii(view, strOffset, count);
    }
  }

  return found;
}

/**
 * Extract capture timestamp (epoch ms) from the leading bytes (e.g., first 64 KB)
 * of a JPEG file containing an EXIF APP1 block.
 * Priority: DateTimeOriginal (0x9003) > DateTimeDigitized (0x9004) > DateTime (0x0132).
 *
 * @param {Uint8Array} bytes
 * @returns {number | null}
 */
export function parseExifTimestampFromBytes(bytes) {
  if (!bytes || bytes.length < 16) return null;
  // Must start with JPEG SOI marker 0xFF 0xD8
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 2;

  while (pos + 4 <= view.byteLength) {
    if (view.getUint8(pos) !== 0xff) {
      pos += 1;
      continue;
    }

    const marker = view.getUint8(pos + 1);
    // Stop at SOS (Start of Scan) or EOI
    if (marker === 0xda || marker === 0xd9) break;
    // Skip padding 0xFF bytes or standalone markers
    if (marker === 0xff) {
      pos += 1;
      continue;
    }
    if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) {
      pos += 2;
      continue;
    }

    const segLength = view.getUint16(pos + 2, false);
    if (segLength < 2) break;

    if (marker === 0xe1 && pos + 10 <= view.byteLength) {
      // Check "Exif\0\0" header
      const isExif =
        view.getUint8(pos + 4) === 0x45 &&
        view.getUint8(pos + 5) === 0x78 &&
        view.getUint8(pos + 6) === 0x69 &&
        view.getUint8(pos + 7) === 0x66 &&
        view.getUint8(pos + 8) === 0x00 &&
        view.getUint8(pos + 9) === 0x00;

      if (isExif) {
        const tiffStart = pos + 10;
        if (tiffStart + 8 > view.byteLength) return null;

        const endian0 = view.getUint8(tiffStart);
        const endian1 = view.getUint8(tiffStart + 1);
        let littleEndian;
        if (endian0 === 0x49 && endian1 === 0x49) {
          littleEndian = true;
        } else if (endian0 === 0x4d && endian1 === 0x4d) {
          littleEndian = false;
        } else {
          return null;
        }

        if (view.getUint16(tiffStart + 2, littleEndian) !== 42) {
          return null;
        }

        const ifd0Offset = view.getUint32(tiffStart + 4, littleEndian);
        const ifd0 = readIfdTags(
          view,
          tiffStart,
          ifd0Offset,
          littleEndian,
          new Set([0x0132, 0x8769])
        );

        let exifTags = {};
        if (typeof ifd0[0x8769] === 'number') {
          exifTags = readIfdTags(
            view,
            tiffStart,
            ifd0[0x8769],
            littleEndian,
            new Set([0x9003, 0x9004])
          );
        }

        return (
          parseExifDateString(exifTags[0x9003]) ??
          parseExifDateString(exifTags[0x9004]) ??
          parseExifDateString(ifd0[0x0132]) ??
          null
        );
      }
    }

    pos += 2 + segLength;
  }

  return null;
}

/**
 * Fallback parser for camera/phone filenames like IMG_20250413_214240.jpg or 20250413-214240.jpg.
 *
 * @param {string} name
 * @returns {number | null}
 */
export function parseTimestampFromFilename(name) {
  if (typeof name !== 'string') return null;
  const match = name.match(/(?:^|[^0-9])(20\d{2})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})(?:[^0-9]|$)/);
  if (!match) return null;

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4]);
  const minute = Number(match[5]);
  const second = Number(match[6]);

  if (month < 1 || month > 12 || day < 1 || day > 31 || hour > 23 || minute > 59 || second > 59) {
    return null;
  }

  const ts = Date.UTC(year, month - 1, day, hour, minute, second);
  return Number.isFinite(ts) ? ts : null;
}
