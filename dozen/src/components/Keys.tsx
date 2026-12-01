import { useRef, useState } from 'react';
import { engine } from '../audio/engine';
import { KEY_VOICES, NOTE_NAMES, SCALES, noteName, padNotes, type NoteHandle } from '../audio/synth';
import { actions, useStore } from '../state/store';
import { Knob } from './Tracks';

const COLS = 4;
const ROWS = 4;

export default function Keys() {
  const st = useStore((s) => s.settings);
  const rec = useStore((s) => s.rt.rec);
  const notes = padNotes(st.keysScale, st.keysRoot, st.keysOctave, COLS * ROWS);
  // bottom-left is lowest, like most pad instruments
  const rows = Array.from({ length: ROWS }, (_, r) => notes.slice((ROWS - 1 - r) * COLS, (ROWS - r) * COLS));
  const [tweak, setTweak] = useState(() => window.innerHeight > 760);
  const held = useRef(new Map<number, { midi: number; h: NoteHandle | null; el: HTMLElement }>());

  const start = (pointerId: number, el: HTMLElement) => {
    const midi = Number(el.dataset.midi);
    if (!Number.isFinite(midi)) return;
    const h = engine.noteOn(midi);
    el.classList.add('hit');
    held.current.set(pointerId, { midi, h, el });
  };
  const end = (pointerId: number) => {
    const cur = held.current.get(pointerId);
    if (!cur) return;
    cur.h?.release();
    cur.el.classList.remove('hit');
    held.current.delete(pointerId);
  };

  return (
    <section className="keys">
      <div className="voices">
        {KEY_VOICES.map((v) => (
          <button key={v.id} className={`chip ${st.keysVoice === v.id ? 'on' : ''}`} onClick={() => actions.setSettings({ keysVoice: v.id })}>
            {v.name}
          </button>
        ))}
      </div>
      <div className="keyopts">
        <select value={st.keysScale} onChange={(e) => actions.setSettings({ keysScale: e.target.value })}>
          {SCALES.map((s) => (
            <option key={s.id} value={s.id}>
              {s.name}
            </option>
          ))}
        </select>
        <select className="rootsel" value={st.keysRoot} onChange={(e) => actions.setSettings({ keysRoot: Number(e.target.value) })}>
          {NOTE_NAMES.map((n, i) => (
            <option key={n} value={i}>
              {n}
            </option>
          ))}
        </select>
        <div className="seg oct">
          <button onClick={() => actions.setSettings({ keysOctave: Math.max(1, st.keysOctave - 1) })} aria-label="Octave down">−</button>
          <span>{st.keysOctave}</span>
          <button onClick={() => actions.setSettings({ keysOctave: Math.min(6, st.keysOctave + 1) })} aria-label="Octave up">+</button>
        </div>
        <button className={`chip ${tweak ? 'on' : ''}`} onClick={() => setTweak(!tweak)} aria-label="Sound settings">
          ⚙
        </button>
      </div>
      {tweak && (
      <div className="sliders four">
        <Knob label="Bright" value={st.keysBright} min={0} max={1} step={0.01} fmt={(v) => `${Math.round(v * 100)}`} onChange={(v) => actions.setSettings({ keysBright: v })} reset={0.6} />
        <Knob label="Decay" value={st.keysDecay} min={0.3} max={2.5} step={0.01} fmt={(v) => `${v.toFixed(1)}×`} onChange={(v) => actions.setSettings({ keysDecay: v })} reset={1} />
        <Knob label="Echo" value={st.keysEcho} min={0} max={1} step={0.01} fmt={(v) => `${Math.round(v * 100)}`} onChange={(v) => actions.setSettings({ keysEcho: v })} reset={0.15} />
        <Knob label="Space" value={st.keysReverb} min={0} max={1} step={0.01} fmt={(v) => `${Math.round(v * 100)}`} onChange={(v) => actions.setSettings({ keysReverb: v })} reset={0.25} />
      </div>
      )}
      {st.recordSource !== 'keys' && rec === 'off' && <p className="hint">Tip: set the record source to “Keys” up top, then ● to capture a phrase as a track.</p>}
      <div
        className="pads"
        style={{ gridTemplateColumns: `repeat(${COLS}, 1fr)` }}
        onPointerDown={(e) => {
          const el = (e.target as HTMLElement).closest<HTMLElement>('.pad');
          if (!el) return;
          e.preventDefault();
          (e.currentTarget as HTMLElement).releasePointerCapture?.(e.pointerId);
          start(e.pointerId, el);
        }}
        onPointerMove={(e) => {
          const cur = held.current.get(e.pointerId);
          if (!cur) return;
          // glissando: slide across pads to play them
          const el = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>('.pad');
          if (el && el !== cur.el) {
            end(e.pointerId);
            start(e.pointerId, el);
          }
        }}
        onPointerUp={(e) => end(e.pointerId)}
        onPointerCancel={(e) => end(e.pointerId)}
        onContextMenu={(e) => e.preventDefault()}
      >
        {rows.flat().map((m) => (
          <div key={m} className={`pad ${m % 12 === st.keysRoot ? 'root' : ''}`} data-midi={m}>
            <span>{noteName(m)}</span>
          </div>
        ))}
      </div>
    </section>
  );
}
