import { useRef } from 'react';
import { engine } from '../audio/engine';
import { actions, useStore } from '../state/store';
import { clamp, useFrame } from '../hooks';

const BARS = [1, 2, 4, 8];

export default function Transport() {
  const st = useStore((s) => s.settings);
  const rt = useStore((s) => s.rt);
  const posRef = useRef<HTMLSpanElement>(null);
  const barRef = useRef<HTMLDivElement>(null);
  const taps = useRef<number[]>([]);

  useFrame(() => {
    const p = engine.position();
    const el = posRef.current;
    if (!el) return;
    if (!p) {
      el.textContent = st.loopOn ? `1.1 / ${st.loopBars} bar${st.loopBars > 1 ? 's' : ''}` : '0:00.0';
      if (barRef.current) barRef.current.style.transform = 'scaleX(0)';
      return;
    }
    if (p.pos < 0) {
      el.textContent = `count-in ${Math.ceil(-p.pos / (60 / st.bpm))}`;
      return;
    }
    const beat = 60 / st.bpm;
    if (st.loopOn) {
      const beats = Math.floor(p.pos / beat);
      el.textContent = `${Math.floor(beats / 4) + 1}.${(beats % 4) + 1} / ${st.loopBars} bar${st.loopBars > 1 ? 's' : ''}`;
      if (barRef.current && p.cycleLen) barRef.current.style.transform = `scaleX(${clamp(p.pos / p.cycleLen, 0, 1)})`;
    } else {
      const m = Math.floor(p.pos / 60);
      el.textContent = `${m}:${(p.pos % 60).toFixed(1).padStart(4, '0')}`;
      if (barRef.current) barRef.current.style.transform = 'scaleX(0)';
    }
  });

  const setBpm = (v: number) => actions.setSettings({ bpm: Math.round(clamp(v, 50, 200)) });

  const tap = () => {
    const now = performance.now();
    const t = taps.current.filter((x) => now - x < 2500);
    t.push(now);
    taps.current = t;
    if (t.length >= 3) {
      const avg = (t[t.length - 1] - t[0]) / (t.length - 1);
      setBpm(60000 / avg);
    }
  };

  const onRecord = () => {
    if (rt.rec === 'off') engine.record();
    else engine.finishRecording();
  };

  return (
    <header className="transport">
      <div className="row top">
        <div className="brand">
          DOZEN<span className="dot" />
        </div>
        <div className="bpm">
          <button onClick={() => setBpm(st.bpm - 1)} aria-label="Slower">−</button>
          <label>
            <input
              type="number"
              inputMode="numeric"
              value={st.bpm}
              onChange={(e) => setBpm(Number(e.target.value) || st.bpm)}
            />
            <small>BPM</small>
          </label>
          <button onClick={() => setBpm(st.bpm + 1)} aria-label="Faster">+</button>
          <button className="tap" onClick={tap}>TAP</button>
        </div>
      </div>
      <div className="row controls">
        <button
          className={`big play ${rt.playing ? 'on' : ''}`}
          onClick={() => (rt.playing ? engine.stop() : engine.play())}
          aria-label={rt.playing ? 'Stop' : 'Play'}
        >
          {rt.playing ? '■' : '▶'}
        </button>
        <button
          className={`big rec ${rt.rec}`}
          onClick={onRecord}
          aria-label={rt.rec === 'off' ? 'Record' : 'Stop recording'}
        >
          <span className="recdot" />
        </button>
        <div className="seg src">
          <button className={st.recordSource === 'mic' ? 'on' : ''} onClick={() => actions.setSettings({ recordSource: 'mic' })} disabled={rt.rec !== 'off'}>
            Mic
          </button>
          <button className={st.recordSource === 'keys' ? 'on' : ''} onClick={() => actions.setSettings({ recordSource: 'keys' })} disabled={rt.rec !== 'off'}>
            Keys
          </button>
        </div>
        <button className={`chip ${st.metronome ? 'on' : ''}`} onClick={() => actions.setSettings({ metronome: !st.metronome })} aria-label="Metronome">
          ♩
        </button>
      </div>
      <div className="row loop">
        <button className={`chip ${st.loopOn ? 'on' : ''}`} onClick={() => actions.setSettings({ loopOn: !st.loopOn })} disabled={rt.playing}>
          ⟲ Loop
        </button>
        {st.loopOn && (
          <div className="seg">
            {BARS.map((b) => (
              <button key={b} className={st.loopBars === b ? 'on' : ''} onClick={() => actions.setSettings({ loopBars: b })} disabled={rt.playing}>
                {b}
              </button>
            ))}
          </div>
        )}
        <span className="pos" ref={posRef} />
      </div>
      <div className="progress">
        <div ref={barRef} />
      </div>
      {rt.rec !== 'off' && (
        <div className="recbar">
          <span>{rt.rec === 'armed' ? (st.loopOn ? 'Armed — recording starts at the top of the loop' : 'Armed — recording starts on the next bar') : `Recording ${st.recordSource === 'keys' ? 'keys' : 'mic'}…`}</span>
          <div className="meter">
            <div style={{ transform: `scaleX(${rt.inputLevel})` }} />
          </div>
        </div>
      )}
    </header>
  );
}
