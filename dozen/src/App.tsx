import { useEffect, useState } from 'react';
import { engine } from './audio/engine';
import { MAX_TRACKS, useStore } from './state/store';
import Transport from './components/Transport';
import Tracks from './components/Tracks';
import Beat from './components/Beat';
import Keys from './components/Keys';
import Studio from './components/Studio';

type Tab = 'tracks' | 'beat' | 'keys' | 'studio';

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: 'tracks', label: 'Tracks', icon: '≡' },
  { id: 'beat', label: 'Beat', icon: '▦' },
  { id: 'keys', label: 'Keys', icon: '◆' },
  { id: 'studio', label: 'Studio', icon: '⚙' },
];

export default function App() {
  const [tab, setTab] = useState<Tab>(() => (localStorage.getItem('dozen.tab') as Tab) || 'tracks');
  const ready = useStore((s) => s.rt.ready);
  const message = useStore((s) => s.rt.message);
  const trackCount = useStore((s) => s.tracks.length);

  useEffect(() => {
    try {
      localStorage.setItem('dozen.tab', tab);
    } catch {
      /* ignore */
    }
  }, [tab]);

  // Browsers only allow audio after a user gesture: wake the engine on the first touch.
  useEffect(() => {
    const wake = () => engine.ensure();
    window.addEventListener('pointerdown', wake, { capture: true });
    return () => window.removeEventListener('pointerdown', wake, { capture: true });
  }, []);

  return (
    <div className="app">
      <Transport />
      <main className="main">
        {tab === 'tracks' && <Tracks />}
        {tab === 'beat' && <Beat />}
        {tab === 'keys' && <Keys />}
        {tab === 'studio' && <Studio />}
      </main>
      {!ready && (
        <button className="wake" onClick={() => engine.ensure()}>
          Tap to start audio
        </button>
      )}
      {message && <div className="toast" role="status">{message}</div>}
      <nav className="tabbar">
        {TABS.map((t) => (
          <button key={t.id} className={tab === t.id ? 'on' : ''} onClick={() => setTab(t.id)}>
            <span className="ti">{t.icon}</span>
            <span>
              {t.label}
              {t.id === 'tracks' && <small> {trackCount}/{MAX_TRACKS}</small>}
            </span>
          </button>
        ))}
      </nav>
    </div>
  );
}
