// IndexedDB storage for track audio. Audio is kept as 16-bit PCM to halve storage use.
const DB = 'dozen';
const STORE = 'audio';

interface Stored {
  sampleRate: number;
  channels: Int16Array[];
}

let dbPromise: Promise<IDBDatabase> | null = null;
function db(): Promise<IDBDatabase> {
  dbPromise ??= new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbPromise;
}

function tx<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return db().then(
    (d) =>
      new Promise<T>((resolve, reject) => {
        const req = fn(d.transaction(STORE, mode).objectStore(STORE));
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      }),
  );
}

export async function saveAudio(id: string, buf: AudioBuffer): Promise<void> {
  const channels: Int16Array[] = [];
  for (let c = 0; c < Math.min(2, buf.numberOfChannels); c++) {
    const f = buf.getChannelData(c);
    const i16 = new Int16Array(f.length);
    for (let i = 0; i < f.length; i++) {
      const s = Math.max(-1, Math.min(1, f[i]));
      i16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    channels.push(i16);
  }
  await tx('readwrite', (s) => s.put({ sampleRate: buf.sampleRate, channels } satisfies Stored, id));
}

export async function loadAudio(id: string): Promise<AudioBuffer | null> {
  const rec = (await tx<Stored | undefined>('readonly', (s) => s.get(id))) ?? null;
  if (!rec || !rec.channels.length) return null;
  const buf = new AudioBuffer({ length: rec.channels[0].length, numberOfChannels: rec.channels.length, sampleRate: rec.sampleRate });
  rec.channels.forEach((i16, c) => {
    const f = buf.getChannelData(c);
    for (let i = 0; i < i16.length; i++) f[i] = i16[i] / 0x8000;
  });
  return buf;
}

export const deleteAudio = (id: string) => tx('readwrite', (s) => s.delete(id)).catch(() => undefined);
export const clearAudio = () => tx('readwrite', (s) => s.clear()).catch(() => undefined);
