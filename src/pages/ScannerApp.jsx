import { useEffect, useState } from 'react';
import FaceScanner from '../components/FaceScanner.jsx';
import PhotoGallery from '../components/PhotoGallery.jsx';

export default function ScannerApp() {
  const [screen, setScreen] = useState('scan');
  const [indexedPhotos, setIndexedPhotos] = useState(0);
  const [matches, setMatches] = useState([]);
  const [scanMeta, setScanMeta] = useState({ scannedFaces: 1, matchMode: 'any' });

  useEffect(() => {
    let active = true;

    fetch('/api/match', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'status' }),
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data && typeof data.indexedPhotos === 'number') {
          setIndexedPhotos(data.indexedPhotos);
        }
      })
      .catch(() => {});

    return () => {
      active = false;
    };
  }, []);

  if (screen === 'gallery') {
    return (
      <PhotoGallery
        matches={matches}
        totalIndexed={indexedPhotos}
        scannedFaces={scanMeta.scannedFaces}
        matchMode={scanMeta.matchMode}
        onScanAgain={() => setScreen('scan')}
      />
    );
  }

  return (
    <FaceScanner
      indexedPhotos={indexedPhotos}
      onMatchComplete={(matchedList, total, meta) => {
        setMatches(matchedList);
        setIndexedPhotos(total);
        setScanMeta(meta || { scannedFaces: 1, matchMode: 'any' });
        setScreen('gallery');
      }}
    />
  );
}
