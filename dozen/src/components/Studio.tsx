import { useEffect, useState } from 'react';
import { engine } from '../audio/engine';
import { deliverFile } from '../audio/wav';
import { actions, useStore } from '../state/store';
import { Knob } from './Tracks';
import ConfirmButton from './ConfirmButton';

export default function Studio() {
  const st = useStore((s) => s.settings);
  const ready = useStore((s) => s.rt.ready);
  const trackCount = useStore((s) => s.tracks.length);
  const [loops, setLoops] = useState(4);
  const [busy, setBusy] = useState(false);
  const [persisted, setPersisted] = useState<boolean | null>(null);
  const auto = ready ? engine.autoLatency(true) : null;

  useEffect(() => {
    navigator.storage?.persisted?.().then(setPersisted).catch(() => undefined);
  }, []);

  const doExport = async () => {
    setBusy(true);
    try {
      const blob = await engine.exportMix(loops);
      const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
      const how = await deliverFile(blob, `dozen-${stamp}.wav`);
      actions.flash(how === 'shared' ? 'Mix ready.' : 'Mix downloaded.');
    } catch (e) {
      console.error(e);
      const code = (e as { code?: string }).code;
      actions.flash(code === 'declined' ? 'Export cancelled.' : `Export failed${(e as Error).message ? `: ${(e as Error).message}` : '.'}`);
    }
    setBusy(false);
  };

  return (
    <section className="studio">
      <div className="card">
        <h3>Export mix</h3>
        <p className="meta">
          Renders every track and the beat into one stereo WAV, exactly as you hear it.
          {st.loopOn ? ' Choose how many times the loop repeats.' : ' Free mode exports the whole song.'}
        </p>
        {st.loopOn && (
          <div className="seg">
            {[1, 2, 4, 8, 16].map((n) => (
              <button key={n} className={loops === n ? 'on' : ''} onClick={() => setLoops(n)}>
                {n}×
              </button>
            ))}
          </div>
        )}
        <button className="primary" disabled={busy} onClick={doExport}>
          {busy ? 'Rendering…' : '⤓ Export WAV'}
        </button>
      </div>

      <div className="card">
        <h3>Recording</h3>
        <label className="toggle">
          <input type="checkbox" checked={st.countIn} onChange={(e) => actions.setSettings({ countIn: e.target.checked })} />
          <span>One-bar count-in when recording from stop</span>
        </label>
        <label className="toggle">
          <input
            type="checkbox"
            checked={st.latencyMs === null}
            onChange={(e) => actions.setSettings({ latencyMs: e.target.checked ? null : auto ?? 40 })}
          />
          <span>Auto latency compensation {auto !== null && <em>(≈{auto} ms)</em>}</span>
        </label>
        {st.latencyMs !== null && (
          <Knob label="Latency" value={st.latencyMs} min={0} max={400} step={1} fmt={(v) => `${v} ms`} onChange={(v) => actions.setSettings({ latencyMs: v })} />
        )}
        <p className="meta">
          If takes land late, raise latency; if early, lower it. Each track also has its own Offset nudge. Bluetooth
          headphones add 150–300 ms, so wired is best for overdubs.
        </p>
      </div>

      <div className="card">
        <h3>Master</h3>
        <Knob label="Volume" value={st.masterVolume} min={0} max={1.2} step={0.01} fmt={(v) => `${Math.round(v * 100)}`} onChange={(v) => actions.setSettings({ masterVolume: v })} reset={0.9} />
        <Knob label="Keys" value={st.keysVolume} min={0} max={1.2} step={0.01} fmt={(v) => `${Math.round(v * 100)}`} onChange={(v) => actions.setSettings({ keysVolume: v })} reset={0.8} />
      </div>

      <div className="card">
        <h3>Project</h3>
        <p className="meta">
          {trackCount} track{trackCount === 1 ? '' : 's'} saved on this device.{' '}
          {persisted === false && (
            <button className="linkish" onClick={() => navigator.storage?.persist?.().then(setPersisted)}>
              Protect storage from cleanup
            </button>
          )}
          {persisted && 'Storage is protected.'}
        </p>
        <ConfirmButton ask="Tap again: delete all tracks" onConfirm={() => engine.newProject()}>
          New project
        </ConfirmButton>
      </div>

      <div className="card help">
        <h3>Install on your phone</h3>
        <ul>
          <li><b>iPhone:</b> Safari → Share → <i>Add to Home Screen</i>.</li>
          <li><b>Android:</b> Chrome menu → <i>Install app</i>.</li>
          <li>The mic only works over HTTPS: open Dozen through your <code>tailscale serve</code> URL.</li>
          <li>iPhone silent switch muting sound? Turn the volume up once audio has started; Dozen asks iOS for playback mode.</li>
        </ul>
      </div>
    </section>
  );
}
