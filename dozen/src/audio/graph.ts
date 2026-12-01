// The mixing graph + timeline scheduling. Shared by the live engine and offline rendering,
// so what you export is exactly what you hear.
import { playClick, playDrum } from './drums';
import { keyVoice } from './synth';
import { STEPS, stepDur, type AppState, type Track } from '../state/store';

type Ctx = BaseAudioContext;

export interface Strip {
  input: GainNode;
  gain: GainNode;
  pan: StereoPannerNode;
  send: GainNode;
}

function makeImpulse(ctx: Ctx, seconds = 2.4): AudioBuffer {
  const len = Math.floor(ctx.sampleRate * seconds);
  const b = ctx.createBuffer(2, len, ctx.sampleRate);
  for (let c = 0; c < 2; c++) {
    const d = b.getChannelData(c);
    let lp = 0;
    for (let i = 0; i < len; i++) {
      const env = Math.pow(1 - i / len, 3);
      lp = lp * 0.6 + (Math.random() * 2 - 1) * 0.4; // gentle darkening
      d[i] = lp * env;
    }
  }
  return b;
}

export class Graph {
  readonly master: GainNode;
  readonly reverbIn: GainNode;
  readonly drumBus: GainNode;
  readonly drumSend: GainNode;
  readonly keysBus: GainNode;
  readonly keysSend: GainNode;
  readonly echoSend: GainNode;
  readonly echoDelay: DelayNode;
  readonly metroBus: GainNode;
  readonly strips = new Map<string, Strip>();
  readonly laneGains = new Map<string, GainNode>();
  readonly sources = new Set<AudioScheduledSourceNode>();

  constructor(readonly ctx: Ctx) {
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -10;
    comp.knee.value = 6;
    comp.ratio.value = 8;
    comp.attack.value = 0.003;
    comp.release.value = 0.15;
    this.master = ctx.createGain();
    this.master.connect(comp).connect(ctx.destination);

    const verb = ctx.createConvolver();
    verb.buffer = makeImpulse(ctx);
    this.reverbIn = ctx.createGain();
    const verbOut = ctx.createGain();
    verbOut.gain.value = 0.6;
    this.reverbIn.connect(verb).connect(verbOut).connect(this.master);

    this.drumBus = ctx.createGain();
    this.drumBus.connect(this.master);
    this.drumSend = ctx.createGain();
    this.drumSend.gain.value = 0.08;
    this.drumBus.connect(this.drumSend).connect(this.reverbIn);

    this.keysBus = ctx.createGain();
    this.keysBus.connect(this.master);
    this.keysSend = ctx.createGain();
    this.keysBus.connect(this.keysSend).connect(this.reverbIn);
    // ping-ish echo on the keys
    this.echoSend = ctx.createGain();
    this.echoDelay = ctx.createDelay(2);
    const fb = ctx.createGain();
    fb.gain.value = 0.38;
    const tone = ctx.createBiquadFilter();
    tone.type = 'lowpass';
    tone.frequency.value = 3500;
    this.keysBus.connect(this.echoSend).connect(this.echoDelay).connect(tone).connect(fb).connect(this.echoDelay);
    tone.connect(this.master);

    this.metroBus = ctx.createGain();
    this.metroBus.connect(ctx.destination); // metronome bypasses the mix
  }

  strip(id: string): Strip {
    let s = this.strips.get(id);
    if (!s) {
      const input = this.ctx.createGain();
      const gain = this.ctx.createGain();
      const pan = this.ctx.createStereoPanner();
      const send = this.ctx.createGain();
      send.gain.value = 0;
      input.connect(gain).connect(pan).connect(this.master);
      pan.connect(send).connect(this.reverbIn);
      s = { input, gain, pan, send };
      this.strips.set(id, s);
    }
    return s;
  }

  lane(id: string): GainNode {
    let g = this.laneGains.get(id);
    if (!g) {
      g = this.ctx.createGain();
      g.connect(this.drumBus);
      this.laneGains.set(id, g);
    }
    return g;
  }

  removeStrip(id: string) {
    const s = this.strips.get(id);
    if (!s) return;
    s.pan.disconnect();
    s.send.disconnect();
    this.strips.delete(id);
  }

  /** Push mixer state onto the audio nodes. `immediate` for offline renders. */
  applyMix(state: AppState, immediate = false) {
    const now = this.ctx.currentTime;
    const set = (p: AudioParam, v: number) => (immediate ? (p.value = v) : p.setTargetAtTime(v, now, 0.012));
    const st = state.settings;
    const anySolo = state.tracks.some((t) => t.solo);
    for (const t of state.tracks) {
      const s = this.strip(t.id);
      const audible = !t.mute && (!anySolo || t.solo);
      set(s.gain.gain, audible ? t.volume : 0);
      set(s.pan.pan, t.pan);
      set(s.send.gain, t.reverb);
    }
    for (const l of state.lanes) set(this.lane(l.id).gain, l.mute ? 0 : l.volume);
    set(this.drumBus.gain, st.beatOn ? st.beatVolume : 0);
    set(this.keysBus.gain, st.keysVolume);
    set(this.keysSend.gain, st.keysReverb);
    set(this.echoSend.gain, st.keysEcho * 0.6);
    set(this.echoDelay.delayTime, Math.min(1.9, stepDur(st.bpm) * 3));
    set(this.master.gain, st.masterVolume);
  }

  stopAll(at = this.ctx.currentTime) {
    for (const s of this.sources) {
      try {
        s.stop(at);
      } catch {
        /* already stopped */
      }
    }
    this.sources.clear();
  }

  // ---------- timeline ----------

  /** Schedule every track for a cycle (or the whole timeline when cycleEnd is Infinity). */
  scheduleTracks(state: AppState, buffers: BufferBank, cycleStart: number, cycleEnd: number) {
    for (const t of state.tracks) {
      const buf = buffers.get(t.id, t.reverse);
      if (buf) this.scheduleTrack(t, buf, cycleStart, cycleEnd);
    }
  }

  scheduleTrack(t: Track, buf: AudioBuffer, cycleStart: number, cycleEnd: number) {
    const ctx = this.ctx;
    const dur = buf.duration;
    const trimEnd = Math.min(t.trimEnd, dur);
    const regionStart = t.reverse ? dur - trimEnd : t.trimStart;
    const regionEnd = t.reverse ? dur - t.trimStart : trimEnd;
    let when = cycleStart + t.offset;
    let off = regionStart;
    if (when < cycleStart) {
      off += (cycleStart - when) * t.rate;
      when = cycleStart;
    }
    if (when < ctx.currentTime) {
      off += (ctx.currentTime - when) * t.rate;
      when = ctx.currentTime;
    }
    if (off >= regionEnd - 0.005) return;
    const stopAt = Math.min(when + (regionEnd - off) / t.rate, cycleEnd);
    if (stopAt - when < 0.01) return;

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = t.rate;
    // 4 ms fades kill clicks at region edges
    const fade = ctx.createGain();
    const f = Math.min(0.004, (stopAt - when) / 3);
    fade.gain.setValueAtTime(0, when);
    fade.gain.linearRampToValueAtTime(1, when + f);
    fade.gain.setValueAtTime(1, stopAt - f);
    fade.gain.linearRampToValueAtTime(0, stopAt);
    src.connect(fade).connect(this.strip(t.id).input);
    src.start(when, off);
    src.stop(stopAt + 0.01);
    this.sources.add(src);
    src.onended = () => {
      this.sources.delete(src);
      fade.disconnect();
    };
  }

  /** Drums + metronome for one 16th step. */
  scheduleStep(state: AppState, n: number, t: number, metronome: boolean) {
    const st = state.settings;
    const sd = stepDur(st.bpm);
    const step = n % STEPS;
    if (metronome && n % 4 === 0) playClick(this.ctx, this.metroBus, t, step === 0);
    if (!st.beatOn) return;
    const swing = step % 2 === 1 ? st.swing * sd * 0.5 : 0;
    for (const l of state.lanes) {
      const v = l.steps[step];
      if (!v || l.mute) continue;
      playDrum(this.ctx, this.lane(l.id), l.voice, t + swing, v === 2 ? 1 : 0.72, l.tune);
    }
  }

  playNote(state: AppState, midi: number, t: number, vel = 0.85) {
    const st = state.settings;
    const freq = 440 * Math.pow(2, (midi - 69) / 12);
    return keyVoice(st.keysVoice).play(this.ctx, this.keysBus, freq, t, vel, { bright: st.keysBright, decay: st.keysDecay });
  }
}

/** Holds decoded audio per track plus cached reversed copies and waveform peaks. */
export class BufferBank {
  private bufs = new Map<string, AudioBuffer>();
  private rev = new Map<string, AudioBuffer>();
  private peakCache = new Map<string, Float32Array>();

  set(id: string, b: AudioBuffer) {
    this.bufs.set(id, b);
    this.rev.delete(id);
    this.peakCache.delete(id);
  }
  has(id: string) {
    return this.bufs.has(id);
  }
  delete(id: string) {
    this.bufs.delete(id);
    this.rev.delete(id);
    this.peakCache.delete(id);
  }
  clear() {
    this.bufs.clear();
    this.rev.clear();
    this.peakCache.clear();
  }
  raw(id: string) {
    return this.bufs.get(id);
  }
  get(id: string, reversed = false): AudioBuffer | undefined {
    const b = this.bufs.get(id);
    if (!b || !reversed) return b;
    let r = this.rev.get(id);
    if (!r) {
      r = new AudioBuffer({ length: b.length, numberOfChannels: b.numberOfChannels, sampleRate: b.sampleRate });
      for (let c = 0; c < b.numberOfChannels; c++) {
        const src = b.getChannelData(c);
        const dst = r.getChannelData(c);
        for (let i = 0, j = src.length - 1; i < src.length; i++, j--) dst[i] = src[j];
      }
      this.rev.set(id, r);
    }
    return r;
  }
  /** Peak envelope (max abs per bucket), normalised to 0..1. */
  peaks(id: string, buckets = 360): Float32Array | null {
    const b = this.bufs.get(id);
    if (!b) return null;
    const cached = this.peakCache.get(id);
    if (cached && cached.length === buckets) return cached;
    const out = new Float32Array(buckets);
    const per = Math.max(1, Math.floor(b.length / buckets));
    let max = 0.0001;
    for (let c = 0; c < b.numberOfChannels; c++) {
      const d = b.getChannelData(c);
      for (let k = 0; k < buckets; k++) {
        let m = 0;
        const end = Math.min(d.length, (k + 1) * per);
        for (let i = k * per; i < end; i++) {
          const v = Math.abs(d[i]);
          if (v > m) m = v;
        }
        if (m > out[k]) out[k] = m;
        if (m > max) max = m;
      }
    }
    for (let k = 0; k < buckets; k++) out[k] /= max;
    this.peakCache.set(id, out);
    return out;
  }
}
