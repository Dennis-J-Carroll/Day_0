import { BufferBank, Graph } from './graph';
import { playClick, playDrum } from './drums';
import { clearAudio, deleteAudio, loadAudio, saveAudio } from './storage';
import { encodeWav } from './wav';
import {
  MAX_TRACKS, STEPS, actions, barDur, nextTrackColor, savedTrackMeta, stepDur, store, uid,
  type AppState, type Track,
} from '../state/store';
import type { NoteHandle } from './synth';
import workletSrc from './recorder-worklet.js?raw';

async function loadWorklet(ctx: AudioContext) {
  try {
    const url = URL.createObjectURL(new Blob([workletSrc], { type: 'text/javascript' }));
    await ctx.audioWorklet.addModule(url);
  } catch {
    await ctx.audioWorklet.addModule('data:text/javascript;base64,' + btoa(workletSrc));
  }
}

// iOS mutes Web Audio when the ring/silent switch is on, unless a media element is playing.
// Looping a short silent WAV moves the page into the "playback" audio category, which ignores the switch.
let unlockEl: HTMLAudioElement | null = null;
function silentWavUrl(): string {
  const n = 4000; // 0.5 s at 8 kHz, 16-bit mono, all zeros
  const v = new DataView(new ArrayBuffer(44 + n * 2));
  const w = (o: number, t: string) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 8000, true); v.setUint32(28, 16000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, 'data'); v.setUint32(40, n * 2, true);
  let bin = '';
  new Uint8Array(v.buffer).forEach((b) => (bin += String.fromCharCode(b)));
  return 'data:audio/wav;base64,' + btoa(bin);
}
/** Must run inside a user gesture (tap). Safe to call repeatedly. */
function unlockSilentSwitch() {
  try {
    if (!unlockEl) {
      unlockEl = document.createElement('audio');
      unlockEl.setAttribute('playsinline', '');
      unlockEl.setAttribute('x-webkit-airplay', 'deny');
      unlockEl.preload = 'auto';
      unlockEl.loop = true;
      unlockEl.src = silentWavUrl();
    }
    if (unlockEl.paused) unlockEl.play().catch(() => undefined);
  } catch {
    /* best effort */
  }
}

/** True when running inside a claude.ai artifact frame (mic is unavailable there). */
export const inArtifact = () => 'claude' in window;

const LOOKAHEAD = 0.12; // seconds scheduled ahead of the audio clock
const TICK_MS = 25;

type AudioSessionNav = Navigator & { audioSession?: { type: string } };
function setAudioSession(type: 'playback' | 'play-and-record') {
  const s = (navigator as AudioSessionNav).audioSession;
  if (s) {
    try {
      s.type = type;
    } catch {
      /* not supported */
    }
  }
}

interface Capture {
  chunks: Float32Array[];
  startTime: number; // context time where capture begins
  endTime: number; // Infinity until stopped
  latency: number;
  timelineOffset: number; // where the take sits on the timeline/cycle
  source: 'mic' | 'keys';
  done: Promise<void>;
  resolve: () => void;
}

class Engine {
  ctx: AudioContext | null = null;
  graph: Graph | null = null;
  readonly buffers = new BufferBank();

  private timer: Worker | number | null = null;
  private t0 = 0; // timeline origin (context time)
  private nextStepTime = 0;
  private stepN = 0;
  private cycles: { start: number; end: number }[] = [];
  private stepMarks: { n: number; t: number }[] = [];
  private lastStep = -1;

  private recNode: AudioWorkletNode | null = null;
  private micStream: MediaStream | null = null;
  private inputNode: AudioNode | null = null;
  private capture: Capture | null = null;
  private armed = false;
  private starting: Promise<void> | null = null;

  constructor() {
    store.subscribe(() => this.graph?.applyMix(store.get()));
  }

  // ---------- boot ----------

  /** Create/resume the AudioContext. Must be called from a user gesture the first time. */
  ensure(): Promise<void> {
    unlockSilentSwitch();
    if (this.ctx && this.ctx.state === 'running') return Promise.resolve();
    if (this.ctx) {
      return this.ctx.resume().then(() => actions.setRt({ ready: this.ctx!.state === 'running' }));
    }
    this.starting ??= (async () => {
      setAudioSession('playback'); // iOS: play even with the silent switch on
      const ctx = new AudioContext({ latencyHint: 'interactive' });
      this.ctx = ctx;
      this.graph = new Graph(ctx);
      this.graph.applyMix(store.get(), true);
      ctx.onstatechange = () => actions.setRt({ ready: ctx.state === 'running' });
      const resumed = ctx.resume();
      try {
        await loadWorklet(ctx);
      } catch (e) {
        console.warn('recorder worklet failed to load', e);
      }
      await resumed;
      actions.setRt({ ready: ctx.state === 'running' });
    })();
    return this.starting;
  }

  /** Restore tracks saved in a previous session. */
  async restore() {
    const metas = savedTrackMeta();
    for (const m of metas) {
      try {
        const buf = await loadAudio(m.id);
        if (buf) {
          this.buffers.set(m.id, buf);
          actions.addTrack({ ...m, mute: m.mute ?? false, solo: false });
        }
      } catch (e) {
        console.warn('could not restore track', m.id, e);
      }
    }
  }

  // ---------- transport ----------

  get playing() {
    return this.timer !== null;
  }

  async play(countIn = false) {
    await this.ensure();
    if (this.playing || !this.ctx || !this.graph) return;
    const st = store.get().settings;
    const now = this.ctx.currentTime + 0.08;
    let t0 = now;
    if (countIn) {
      const beat = 60 / st.bpm;
      for (let i = 0; i < 4; i++) playClick(this.ctx, this.graph.metroBus, now + i * beat, i === 0);
      t0 = now + 4 * beat;
    }
    this.t0 = t0;
    this.nextStepTime = t0;
    this.stepN = 0;
    this.cycles = [];
    this.stepMarks = [];
    this.lastStep = -1;
    this.startTimer();
    actions.setRt({ playing: true });
    this.tick();
  }

  stop() {
    if (this.capture) this.finishRecording();
    this.armed = false;
    this.stopTimer();
    this.graph?.stopAll();
    this.cycles = [];
    this.stepMarks = [];
    this.lastStep = -1;
    actions.setRt({ playing: false, rec: this.capture ? 'recording' : 'off' });
  }

  private startTimer() {
    try {
      // a worker timer keeps ticking when the main thread is busy (and is throttled less)
      const w = new Worker(URL.createObjectURL(new Blob([`setInterval(()=>postMessage(0),${TICK_MS})`], { type: 'text/javascript' })));
      w.onmessage = () => this.tick();
      this.timer = w;
    } catch {
      this.timer = window.setInterval(() => this.tick(), TICK_MS);
    }
  }

  private stopTimer() {
    if (this.timer instanceof Worker) this.timer.terminate();
    else if (this.timer !== null) clearInterval(this.timer);
    this.timer = null;
  }

  private tick() {
    const ctx = this.ctx;
    const g = this.graph;
    if (!ctx || !g || this.timer === null) return;
    const horizon = ctx.currentTime + LOOKAHEAD;
    while (this.nextStepTime < horizon) {
      this.scheduleStep(this.stepN, this.nextStepTime);
      this.nextStepTime += stepDur(store.get().settings.bpm);
      this.stepN++;
    }
  }

  private scheduleStep(n: number, t: number) {
    const state = store.get();
    const st = state.settings;
    const g = this.graph!;
    const spc = st.loopBars * STEPS;
    if (st.loopOn) {
      if (n % spc === 0) {
        const end = t + spc * stepDur(st.bpm);
        this.cycles.push({ start: t, end });
        if (this.cycles.length > 4) this.cycles.shift();
        g.scheduleTracks(state, this.buffers, t, end);
        if (this.armed) this.beginCapture(t, end, 0);
      }
    } else {
      if (n === 0) {
        this.cycles = [{ start: t, end: Infinity }];
        g.scheduleTracks(state, this.buffers, t, Infinity);
      }
      if (this.armed && n % STEPS === 0) this.beginCapture(t, Infinity, t - this.t0);
    }
    g.scheduleStep(state, n, t, st.metronome);
    this.stepMarks.push({ n, t });
  }

  /** Seconds into the current loop cycle (or timeline), or null when stopped. */
  position(): { pos: number; cycleLen: number } | null {
    if (!this.ctx || !this.playing) return null;
    const now = this.ctx.currentTime;
    const c = [...this.cycles].reverse().find((c) => c.start <= now);
    if (!c) return { pos: now - this.t0, cycleLen: 0 };
    return { pos: now - c.start, cycleLen: c.end === Infinity ? 0 : c.end - c.start };
  }

  /** The 16th step currently sounding (for the grid highlight). */
  currentStep(): number {
    if (!this.ctx || !this.playing) return -1;
    const now = this.ctx.currentTime;
    while (this.stepMarks.length && this.stepMarks[0].t <= now) {
      this.lastStep = this.stepMarks.shift()!.n;
    }
    return this.lastStep < 0 ? -1 : this.lastStep % STEPS;
  }

  // ---------- recording ----------

  latencyFor(source: 'mic' | 'keys'): number {
    const st = store.get().settings;
    if (st.latencyMs !== null) return source === 'keys' ? Math.min(st.latencyMs, this.autoLatency(false)) / 1000 : st.latencyMs / 1000;
    return this.autoLatency(source === 'mic') / 1000;
  }

  /** Best-effort round-trip estimate in ms. */
  autoLatency(includeInput = true): number {
    const c = this.ctx as (AudioContext & { outputLatency?: number }) | null;
    if (!c) return includeInput ? 40 : 20;
    const out = (c.baseLatency || 0) + (c.outputLatency || 0);
    let input = 0;
    if (includeInput) {
      const tr = this.micStream?.getAudioTracks()[0];
      const s = tr?.getSettings() as (MediaTrackSettings & { latency?: number }) | undefined;
      input = s?.latency || 0.012;
    }
    return Math.round((out + input) * 1000);
  }

  async record() {
    await this.ensure();
    const state = store.get();
    if (state.tracks.length >= MAX_TRACKS) {
      actions.flash(`All ${MAX_TRACKS} tracks used — delete one to record more.`);
      return;
    }
    if (!this.recNode && !(await this.setupRecorderNode())) return;
    const source = state.settings.recordSource;
    if (!(await this.connectInput(source))) return;
    this.armed = true;
    actions.setRt({ rec: 'armed' });
    if (!this.playing) await this.play(state.settings.countIn && source === 'mic');
  }

  private async setupRecorderNode(): Promise<boolean> {
    const ctx = this.ctx!;
    try {
      this.recNode = new AudioWorkletNode(ctx, 'dozen-recorder', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    } catch {
      try {
        await loadWorklet(ctx);
        this.recNode = new AudioWorkletNode(ctx, 'dozen-recorder', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
      } catch (e) {
        console.error(e);
        actions.flash('Recording is not supported in this browser.');
        return false;
      }
    }
    const silent = ctx.createGain();
    silent.gain.value = 0;
    this.recNode.connect(silent).connect(ctx.destination); // keeps the worklet pulled
    let lastLevel = 0;
    this.recNode.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'chunk') this.capture?.chunks.push(m.data);
      else if (m.type === 'done') this.capture?.resolve();
      else if (m.type === 'level') {
        const lvl = Math.round(m.peak * 20) / 20;
        if (lvl !== lastLevel) {
          lastLevel = lvl;
          actions.setRt({ inputLevel: lvl });
        }
      }
    };
    return true;
  }

  private async connectInput(source: 'mic' | 'keys'): Promise<boolean> {
    const ctx = this.ctx!;
    this.disconnectInput();
    if (source === 'keys') {
      this.inputNode = this.graph!.keysBus;
      this.inputNode.connect(this.recNode!);
      return true;
    }
    if (inArtifact() || !window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      if (inArtifact()) {
        actions.flash('The mic is off in this preview link. Switch the source to Keys, or open Dozen via Tailscale to record your voice.');
        return false;
      }
      actions.flash('Mic needs HTTPS. Open Dozen through `tailscale serve` (see README).');
      return false;
    }
    try {
      setAudioSession('play-and-record');
      this.micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      this.inputNode = ctx.createMediaStreamSource(this.micStream);
      this.inputNode.connect(this.recNode!);
      return true;
    } catch (e) {
      console.error(e);
      setAudioSession('playback');
      actions.flash(
        inArtifact()
          ? 'The mic is off in this preview link. Switch the source to Keys, or open Dozen via Tailscale to record your voice.'
          : 'Microphone permission was denied.',
      );
      return false;
    }
  }

  private disconnectInput() {
    if (this.inputNode && this.recNode) {
      try {
        this.inputNode.disconnect(this.recNode);
      } catch {
        /* not connected */
      }
    }
    if (this.inputNode && this.inputNode !== this.graph?.keysBus) this.inputNode.disconnect();
    this.inputNode = null;
    this.micStream?.getTracks().forEach((t) => t.stop());
    this.micStream = null;
    setAudioSession('playback');
  }

  private beginCapture(start: number, cycleEnd: number, timelineOffset: number) {
    this.armed = false;
    const source = store.get().settings.recordSource;
    const latency = this.latencyFor(source);
    let resolve!: () => void;
    const done = new Promise<void>((r) => (resolve = r));
    const endTime = cycleEnd === Infinity ? Infinity : cycleEnd + latency;
    this.capture = { chunks: [], startTime: start, endTime, latency, timelineOffset, source, done, resolve };
    this.recNode!.port.postMessage({ cmd: 'start', at: start, until: endTime === Infinity ? null : endTime });
    actions.setRt({ rec: 'recording' });
    done.then(() => this.commitCapture());
  }

  /** Stop an in-progress take (keeps what was captured). Cancels an armed take. */
  finishRecording() {
    if (this.armed && !this.capture) {
      this.armed = false;
      this.disconnectInput();
      actions.setRt({ rec: 'off' });
      return;
    }
    if (!this.capture || !this.ctx) return;
    const at = Math.max(this.ctx.currentTime + this.capture.latency, this.capture.startTime + 0.05);
    this.recNode!.port.postMessage({ cmd: 'stop', at });
  }

  private async commitCapture() {
    const cap = this.capture;
    this.capture = null;
    this.disconnectInput();
    actions.setRt({ rec: 'off', inputLevel: 0 });
    if (!cap || !this.ctx) return;
    const total = cap.chunks.reduce((a, c) => a + c.length, 0);
    const sr = this.ctx.sampleRate;
    if (total < sr * 0.1) {
      actions.flash('Take too short — discarded.');
      return;
    }
    const buf = new AudioBuffer({ length: total, numberOfChannels: 1, sampleRate: sr });
    const data = buf.getChannelData(0);
    let o = 0;
    for (const c of cap.chunks) {
      data.set(c, o);
      o += c.length;
    }
    const n = store.get().tracks.length + 1;
    const label = cap.source === 'keys' ? 'Keys' : 'Take';
    await this.addBuffer(buf, `${label} ${n}`, {
      trimStart: Math.min(cap.latency, buf.duration * 0.5),
      offset: cap.timelineOffset,
    });
  }

  // ---------- track management ----------

  async addBuffer(buf: AudioBuffer, name: string, patch: Partial<Track> = {}): Promise<Track | null> {
    const state = store.get();
    if (state.tracks.length >= MAX_TRACKS) {
      actions.flash(`All ${MAX_TRACKS} tracks used.`);
      return null;
    }
    const id = uid();
    this.buffers.set(id, buf);
    const track: Track = {
      id,
      name,
      color: nextTrackColor(state.tracks),
      duration: buf.duration,
      volume: 0.9,
      pan: 0,
      mute: false,
      solo: false,
      offset: 0,
      trimStart: 0,
      trimEnd: buf.duration,
      rate: 1,
      reverse: false,
      reverb: 0,
      createdAt: Date.now(),
      ...patch,
    };
    actions.addTrack(track);
    if (this.playing && this.ctx && this.graph) {
      // cycles up to LOOKAHEAD ahead are already scheduled; slot the new track into them
      const now = this.ctx.currentTime;
      for (const c of this.cycles) {
        if (c.end > now) this.graph.scheduleTrack(track, this.buffers.get(id, track.reverse)!, c.start, c.end);
      }
    }
    saveAudio(id, buf).catch((e) => {
      console.warn(e);
      actions.flash('Could not save audio to the device (storage full?). It will be lost on reload.');
    });
    return track;
  }

  async importFile(file: File) {
    await this.ensure();
    try {
      const buf = await this.ctx!.decodeAudioData(await file.arrayBuffer());
      await this.addBuffer(buf, file.name.replace(/\.[^.]+$/, '').slice(0, 24) || 'Import');
    } catch (e) {
      console.error(e);
      actions.flash(`Couldn't read “${file.name}”. Try WAV, MP3, M4A/AAC, AIFF or FLAC.`);
    }
  }

  async duplicateTrack(id: string) {
    const t = store.get().tracks.find((x) => x.id === id);
    const buf = this.buffers.raw(id);
    if (!t || !buf) return;
    const { id: _id, color: _c, createdAt: _cr, ...rest } = t;
    await this.addBuffer(buf, `${t.name} copy`.slice(0, 28), rest);
  }

  deleteTrack(id: string) {
    actions.removeTrack(id);
    this.buffers.delete(id);
    this.graph?.removeStrip(id);
    deleteAudio(id);
  }

  async newProject() {
    this.stop();
    for (const t of store.get().tracks) this.graph?.removeStrip(t.id);
    actions.clearTracks();
    this.buffers.clear();
    await clearAudio();
  }

  // ---------- live keys / pads ----------

  noteOn(midi: number, vel = 0.85): NoteHandle | null {
    if (!this.ctx || !this.graph) {
      this.ensure();
      return null;
    }
    return this.graph.playNote(store.get(), midi, this.ctx.currentTime + 0.005, vel);
  }

  previewDrum(voice: string, laneId: string, tune: number) {
    if (!this.ctx || !this.graph) {
      this.ensure();
      return;
    }
    playDrum(this.ctx, this.graph.lane(laneId), voice, this.ctx.currentTime + 0.005, 0.9, tune);
  }

  // ---------- offline rendering ----------

  private async render(state: AppState, seconds: number, opts: { tracks: boolean; drums: boolean }): Promise<AudioBuffer> {
    const sr = this.ctx?.sampleRate ?? 48000;
    const off = new OfflineAudioContext(2, Math.ceil(seconds * sr), sr);
    const g = new Graph(off);
    const s: AppState = opts.drums ? state : { ...state, settings: { ...state.settings, beatOn: false } };
    g.applyMix(s, true);
    const st = s.settings;
    const sd = stepDur(st.bpm);
    const spc = st.loopBars * STEPS;
    const totalSteps = Math.floor((seconds - 0.001) / sd);
    for (let n = 0; n < totalSteps; n++) {
      const t = n * sd;
      if (opts.tracks) {
        if (st.loopOn && n % spc === 0) g.scheduleTracks(s, this.buffers, t, t + spc * sd);
        else if (!st.loopOn && n === 0) g.scheduleTracks(s, this.buffers, 0, Infinity);
      }
      if (opts.drums) g.scheduleStep(s, n, t, false);
    }
    return off.startRendering();
  }

  /** Length of the whole song in free (non-loop) mode, rounded up to whole bars. */
  songLength(state: AppState): number {
    const st = state.settings;
    const bar = barDur(st.bpm);
    let end = bar;
    for (const t of state.tracks) {
      end = Math.max(end, t.offset + (t.trimEnd - t.trimStart) / t.rate);
    }
    return Math.ceil(end / bar - 0.001) * bar;
  }

  async exportMix(loops: number): Promise<Blob> {
    await this.ensure();
    const state = store.get();
    const st = state.settings;
    const body = st.loopOn ? loops * st.loopBars * barDur(st.bpm) : this.songLength(state);
    const buf = await this.render(state, body + 2, { tracks: true, drums: true });
    return encodeWav(buf);
  }

  async bounceBeat(bars: number) {
    await this.ensure();
    const state = store.get();
    const len = bars * barDur(state.settings.bpm);
    // render with a tail, then fold the tail back onto the start so the loop is seamless
    const tail = 1.5;
    const r = await this.render({ ...state, settings: { ...state.settings, beatOn: true } }, len + tail, { tracks: false, drums: true });
    const sr = r.sampleRate;
    const n = Math.round(len * sr);
    const out = new AudioBuffer({ length: n, numberOfChannels: 2, sampleRate: sr });
    for (let c = 0; c < 2; c++) {
      const src = r.getChannelData(c);
      const dst = out.getChannelData(c);
      dst.set(src.subarray(0, n));
      for (let i = n; i < src.length && i - n < n; i++) dst[i - n] += src[i];
    }
    await this.addBuffer(out, `Beat ×${bars}`);
  }
}

export const engine = new Engine();
export const micSupported = () => window.isSecureContext && !!navigator.mediaDevices?.getUserMedia;
