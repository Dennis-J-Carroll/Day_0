import { useRef } from 'react';
import { engine } from '../audio/engine';
import { LANE_LABEL, PRESETS, voicesFor } from '../audio/drums';
import { STEPS, actions, defaultLanes, useStore, type Lane } from '../state/store';
import { useFrame } from '../hooks';
import { Knob } from './Tracks';
import ConfirmButton from './ConfirmButton';

// Probability of a hit per step for "Surprise me", by lane kind (index = step % 4 position in beat).
const DENSITY: Record<Lane['kind'], number[]> = {
  kick: [0.9, 0.1, 0.3, 0.15],
  snare: [0.05, 0.05, 0.05, 0.05],
  clap: [0.05, 0.03, 0.05, 0.03],
  hat: [0.85, 0.35, 0.8, 0.35],
  openhat: [0.02, 0.05, 0.2, 0.05],
  perc: [0.15, 0.2, 0.25, 0.2],
};

function surprise(lanes: Lane[]): Lane[] {
  return lanes.map((l) => {
    const steps = Array.from({ length: STEPS }, (_, i) => {
      let p = DENSITY[l.kind][i % 4];
      if (l.kind === 'kick' && i === 0) p = 1;
      if ((l.kind === 'snare' || l.kind === 'clap') && (i === 4 || i === 12)) p = l.kind === 'snare' ? 0.95 : 0.4;
      if (Math.random() >= p) return 0;
      return Math.random() < 0.25 ? 2 : 1;
    });
    const voices = voicesFor(l.kind);
    const voice = Math.random() < 0.35 ? voices[Math.floor(Math.random() * voices.length)].id : l.voice;
    return { ...l, steps, voice };
  });
}

export default function Beat() {
  const lanes = useStore((s) => s.lanes);
  const st = useStore((s) => s.settings);
  const gridRef = useRef<HTMLDivElement>(null);
  const lastStep = useRef(-1);

  useFrame(() => {
    const s = engine.currentStep();
    if (s === lastStep.current || !gridRef.current) return;
    gridRef.current.querySelectorAll('.cell.now').forEach((el) => el.classList.remove('now'));
    if (s >= 0) gridRef.current.querySelectorAll(`.cell[data-s="${s}"]`).forEach((el) => el.classList.add('now'));
    lastStep.current = s;
  });

  return (
    <section className="beat">
      <div className="beatbar">
        <button className={`chip ${st.beatOn ? 'on' : ''}`} onClick={() => actions.setSettings({ beatOn: !st.beatOn })}>
          {st.beatOn ? '● Beat on' : '○ Beat off'}
        </button>
        <select
          value=""
          onChange={(e) => {
            const p = PRESETS.find((x) => x.name === e.target.value);
            if (p) actions.setPattern(p.steps as never);
          }}
        >
          <option value="" disabled>
            Grooves…
          </option>
          {PRESETS.map((p) => (
            <option key={p.name}>{p.name}</option>
          ))}
        </select>
        <button className="chip" onClick={() => actions.setLanes(surprise(lanes))}>
          🎲 Surprise
        </button>
        <button className="chip" onClick={() => actions.setLanes(lanes.map((l) => ({ ...l, steps: Array(STEPS).fill(0) })))}>
          Clear
        </button>
      </div>
      <div className="sliders">
        <Knob label="Level" value={st.beatVolume} min={0} max={1.2} step={0.01} fmt={(v) => `${Math.round(v * 100)}`} onChange={(v) => actions.setSettings({ beatVolume: v })} reset={0.8} />
        <Knob label="Swing" value={st.swing} min={0} max={0.7} step={0.01} fmt={(v) => `${Math.round(v * 100)}%`} onChange={(v) => actions.setSettings({ swing: v })} reset={0} />
      </div>
      <p className="hint">Tap a step: on → accent → off. Tap a lane name to hear it.</p>
      <div className="grid" ref={gridRef}>
        {lanes.map((l) => (
          <LaneRow key={l.id} l={l} />
        ))}
      </div>
      <ConfirmButton className="linkish" ask="Tap again to reset all lanes" onConfirm={() => actions.setLanes(defaultLanes())}>
        Reset kit
      </ConfirmButton>
    </section>
  );
}

function LaneRow({ l }: { l: Lane }) {
  const voices = voicesFor(l.kind);
  return (
    <div className={`lane ${l.mute ? 'muted' : ''}`}>
      <div className="lhead">
        <button className="lname" onClick={() => engine.previewDrum(l.voice, l.id, l.tune)}>
          {LANE_LABEL[l.kind]}
        </button>
        <select value={l.voice} onChange={(e) => {
          actions.updateLane(l.id, { voice: e.target.value });
          engine.previewDrum(e.target.value, l.id, l.tune);
        }}>
          {voices.map((v) => (
            <option key={v.id} value={v.id}>
              {v.name}
            </option>
          ))}
        </select>
        <label className="mini">
          <span>Tune {l.tune > 0 ? '+' : ''}{l.tune}</span>
          <input type="range" min={-12} max={12} step={1} value={l.tune} onChange={(e) => actions.updateLane(l.id, { tune: Number(e.target.value) })} />
        </label>
        <label className="mini">
          <span>Vol</span>
          <input type="range" min={0} max={1.2} step={0.01} value={l.volume} onChange={(e) => actions.updateLane(l.id, { volume: Number(e.target.value) })} />
        </label>
        <button className={`ms m ${l.mute ? 'on' : ''}`} onClick={() => actions.updateLane(l.id, { mute: !l.mute })}>
          M
        </button>
      </div>
      <div className="steps">
        {l.steps.map((v, i) => (
          <button
            key={i}
            data-s={i}
            className={`cell v${v} ${i % 4 === 0 ? 'beat1' : ''}`}
            onPointerDown={(e) => {
              e.preventDefault();
              actions.cycleStep(l.id, i);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                actions.cycleStep(l.id, i);
              }
            }}
            aria-label={`${LANE_LABEL[l.kind]} step ${i + 1}`}
          />
        ))}
      </div>
    </div>
  );
}
