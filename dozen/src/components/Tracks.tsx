import { useEffect, useRef, useState } from 'react';
import { engine } from '../audio/engine';
import { MAX_TRACKS, actions, stepDur, useStore, type Track } from '../state/store';
import { clamp, useFrame } from '../hooks';
import ConfirmButton from './ConfirmButton';

export default function Tracks() {
  const tracks = useStore((s) => s.tracks);
  const st = useStore((s) => s.settings);
  const fileRef = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const full = tracks.length >= MAX_TRACKS;

  const bounce = async () => {
    setBusy(true);
    await engine.bounceBeat(st.loopOn ? st.loopBars : 2);
    setBusy(false);
  };

  return (
    <section className="tracks">
      {tracks.length === 0 && (
        <div className="empty">
          <h2>Twelve layers, one pocket.</h2>
          <p>
            Hit <b className="r">●</b> to record over the beat. In loop mode each take is exactly one loop long, so
            stacking is easy. Switch the source to <b>Keys</b> to capture what you play on the Keys tab.
          </p>
          <p className="hint">Use headphones while recording, or the speaker will bleed into the mic.</p>
        </div>
      )}
      {tracks.map((t, i) => (
        <TrackCard key={t.id} t={t} index={i} count={tracks.length} open={open === t.id} onToggle={() => setOpen(open === t.id ? null : t.id)} />
      ))}
      <div className="addrow">
        <button disabled={full} onClick={() => fileRef.current?.click()}>
          + Import audio
        </button>
        <button disabled={full || busy} onClick={bounce}>
          {busy ? 'Bouncing…' : `⤓ Bounce beat → track`}
        </button>
        <input
          ref={fileRef}
          type="file"
          // no `accept` filter: iOS greys out audio files it doesn't label as audio (e.g. some .wav/.flac/.ogg)
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) engine.importFile(f);
            e.target.value = '';
          }}
        />
      </div>
    </section>
  );
}

function TrackCard({ t, index, count, open, onToggle }: { t: Track; index: number; count: number; open: boolean; onToggle: () => void }) {
  const bpm = useStore((s) => s.settings.bpm);
  const loopLen = useStore((s) => (s.settings.loopOn ? s.settings.loopBars * 4 * (60 / s.settings.bpm) : 0));
  const up = (p: Partial<Track>) => actions.updateTrack(t.id, p);
  const sixteenth = stepDur(bpm);
  const offRange = Math.max(2, loopLen || t.duration);
  const regionLen = t.trimEnd - t.trimStart;

  return (
    <article className={`track ${t.mute ? 'muted' : ''}`} style={{ ['--c' as string]: t.color }}>
      <div className="thead">
        <button className="swatch" onClick={onToggle} aria-label="Track details">
          {index + 1}
        </button>
        <input className="tname" value={t.name} onChange={(e) => up({ name: e.target.value.slice(0, 28) })} />
        <button className={`ms ${t.mute ? 'm on' : 'm'}`} onClick={() => up({ mute: !t.mute })}>M</button>
        <button className={`ms ${t.solo ? 's on' : 's'}`} onClick={() => up({ solo: !t.solo })}>S</button>
        <button className={`more ${open ? 'on' : ''}`} onClick={onToggle} aria-label="Edit">
          {open ? '▴' : '▾'}
        </button>
      </div>
      <Waveform t={t} />
      <div className="sliders">
        <Knob label="Vol" value={t.volume} min={0} max={1.5} step={0.01} fmt={(v) => `${Math.round(v * 100)}`} onChange={(v) => up({ volume: v })} reset={0.9} />
        <Knob label="Pan" value={t.pan} min={-1} max={1} step={0.01} fmt={(v) => (Math.abs(v) < 0.02 ? 'C' : v < 0 ? `L${Math.round(-v * 100)}` : `R${Math.round(v * 100)}`)} onChange={(v) => up({ pan: v })} reset={0} />
      </div>
      {open && (
        <div className="details">
          <div className="group">
            <h4>Timing</h4>
            <Knob label="Offset" value={t.offset} min={-offRange} max={offRange} step={0.001} fmt={(v) => `${v >= 0 ? '+' : ''}${(v * 1000).toFixed(0)}ms`} onChange={(v) => up({ offset: v })} reset={0} />
            <div className="nudges">
              <button onClick={() => up({ offset: t.offset - sixteenth })}>−1/16</button>
              <button onClick={() => up({ offset: t.offset - 0.01 })}>−10ms</button>
              <button onClick={() => up({ offset: t.offset + 0.01 })}>+10ms</button>
              <button onClick={() => up({ offset: t.offset + sixteenth })}>+1/16</button>
            </div>
          </div>
          <div className="group">
            <h4>Trim</h4>
            <Knob label="Start" value={t.trimStart} min={0} max={t.duration} step={0.001} fmt={(v) => `${v.toFixed(2)}s`} onChange={(v) => up({ trimStart: Math.min(v, t.trimEnd - 0.02) })} reset={0} />
            <Knob label="End" value={t.trimEnd} min={0} max={t.duration} step={0.001} fmt={(v) => `${v.toFixed(2)}s`} onChange={(v) => up({ trimEnd: Math.max(v, t.trimStart + 0.02) })} reset={t.duration} />
            <p className="meta">Region {regionLen.toFixed(2)}s{t.rate !== 1 ? ` → plays ${(regionLen / t.rate).toFixed(2)}s` : ''}</p>
          </div>
          <div className="group">
            <h4>Tape</h4>
            <Knob label="Speed" value={t.rate} min={0.25} max={2} step={0.01} fmt={(v) => `${v.toFixed(2)}×`} onChange={(v) => up({ rate: v })} reset={1} />
            <div className="nudges">
              {[0.5, 0.75, 1, 1.5, 2].map((r) => (
                <button key={r} className={Math.abs(t.rate - r) < 0.001 ? 'on' : ''} onClick={() => up({ rate: r })}>
                  {r}×
                </button>
              ))}
              <button className={t.reverse ? 'on' : ''} onClick={() => up({ reverse: !t.reverse })}>
                ◀ Rev
              </button>
            </div>
            <Knob label="Reverb" value={t.reverb} min={0} max={1} step={0.01} fmt={(v) => `${Math.round(v * 100)}`} onChange={(v) => up({ reverb: v })} reset={0} />
          </div>
          <div className="actions">
            <button disabled={index === 0} onClick={() => actions.moveTrack(t.id, -1)}>↑</button>
            <button disabled={index === count - 1} onClick={() => actions.moveTrack(t.id, 1)}>↓</button>
            <button onClick={() => engine.duplicateTrack(t.id)}>Duplicate</button>
            <ConfirmButton ask="Tap to delete" onConfirm={() => engine.deleteTrack(t.id)}>
              Delete
            </ConfirmButton>
          </div>
        </div>
      )}
    </article>
  );
}

export function Knob(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  fmt: (v: number) => string;
  onChange: (v: number) => void;
  reset?: number;
}) {
  const { label, value, min, max, step, fmt, onChange, reset } = props;
  return (
    <label className="knob">
      <span className="kl" onDoubleClick={() => reset !== undefined && onChange(reset)}>
        {label}
      </span>
      <input type="range" min={min} max={max} step={step} value={clamp(value, min, max)} onChange={(e) => onChange(Number(e.target.value))} />
      <span className="kv">{fmt(value)}</span>
    </label>
  );
}

function Waveform({ t }: { t: Track }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const head = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth;
      const h = c.clientHeight;
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
      const g = c.getContext('2d')!;
      g.scale(dpr, dpr);
      g.clearRect(0, 0, w, h);
      const peaks = engine.buffers.peaks(t.id, Math.max(60, Math.floor(w / 2)));
      if (!peaks) return;
      const x0 = (t.trimStart / t.duration) * w;
      const x1 = (t.trimEnd / t.duration) * w;
      const bw = w / peaks.length;
      for (let i = 0; i < peaks.length; i++) {
        const x = i * bw;
        const inside = x + bw >= x0 && x <= x1;
        const ph = Math.max(1, peaks[i] * (h - 6));
        g.fillStyle = inside ? t.color : 'rgba(255,255,255,0.13)';
        g.fillRect(x, (h - ph) / 2, Math.max(1, bw - 0.6), ph);
      }
      g.fillStyle = 'rgba(255,255,255,0.7)';
      g.fillRect(x0, 0, 1.5, h);
      g.fillRect(x1 - 1.5, 0, 1.5, h);
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(c);
    return () => ro.disconnect();
  }, [t.id, t.trimStart, t.trimEnd, t.duration, t.color]);

  useFrame(() => {
    const el = head.current;
    if (!el) return;
    const p = engine.position();
    if (!p || p.pos < 0) {
      el.style.opacity = '0';
      return;
    }
    const local = p.pos - t.offset; // output seconds since this track started
    const region = t.trimEnd - t.trimStart;
    if (local < 0 || local * t.rate > region) {
      el.style.opacity = '0';
      return;
    }
    const bufPos = t.reverse ? t.trimEnd - local * t.rate : t.trimStart + local * t.rate;
    el.style.opacity = '1';
    el.style.left = `${(bufPos / t.duration) * 100}%`;
  });

  return (
    <div className="wave">
      <canvas ref={canvas} />
      <div className="head" ref={head} />
      {t.reverse && <span className="badge">REV</span>}
      {t.rate !== 1 && <span className="badge r">{t.rate.toFixed(2)}×</span>}
    </div>
  );
}
