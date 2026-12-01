// Mallet & synth key voices. Built from oscillators so they run anywhere, offline included.
type Ctx = BaseAudioContext;

export interface NoteParams {
  bright: number; // 0..1
  decay: number; // multiplier
}

export interface NoteHandle {
  release(at?: number): void;
}

export interface KeyVoice {
  id: string;
  name: string;
  sustain: boolean; // holds while finger is down
  play(ctx: Ctx, out: AudioNode, freq: number, t: number, vel: number, p: NoteParams): NoteHandle;
}

const NOOP: NoteHandle = { release() {} };

function partial(ctx: Ctx, out: AudioNode, freq: number, t: number, amp: number, attack: number, decay: number, type: OscillatorType = 'sine') {
  if (amp <= 0.0005 || freq > ctx.sampleRate * 0.45) return;
  const o = ctx.createOscillator();
  o.type = type;
  o.frequency.value = freq;
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(amp, t + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, t + attack + decay);
  o.connect(g).connect(out);
  o.start(t);
  o.stop(t + attack + decay + 0.05);
}

function mallet(ctx: Ctx, out: AudioNode, freq: number, t: number, amp: number) {
  // short filtered noise "tock" that sells the mallet hit
  const len = Math.floor(ctx.sampleRate * 0.03);
  const b = ctx.createBuffer(1, len, ctx.sampleRate);
  const d = b.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / len) ** 3;
  const s = ctx.createBufferSource();
  s.buffer = b;
  const f = ctx.createBiquadFilter();
  f.type = 'bandpass';
  f.frequency.value = Math.min(freq * 3, 9000);
  f.Q.value = 1.2;
  const g = ctx.createGain();
  g.gain.value = amp;
  s.connect(f).connect(g).connect(out);
  s.start(t);
}

/** Additive voice from a list of [ratio, amp, decaySeconds]. */
function additive(partials: [number, number, number][], attack: number, clickAmt: number) {
  return (ctx: Ctx, out: AudioNode, freq: number, t: number, vel: number, p: NoteParams): NoteHandle => {
    partials.forEach(([ratio, amp, dec], i) => {
      const a = i === 0 ? amp : amp * (0.25 + p.bright * 1.1);
      // higher notes ring shorter, like real bars
      const pitchDamp = Math.min(1.4, Math.max(0.4, 400 / freq) ** 0.35);
      partial(ctx, out, freq * ratio, t, vel * a * 0.5, attack, dec * p.decay * pitchDamp);
    });
    if (clickAmt) mallet(ctx, out, freq, t, vel * clickAmt * (0.4 + p.bright));
    return NOOP;
  };
}

const bell: KeyVoice['play'] = (ctx, out, freq, t, vel, p) => {
  // two-operator FM with an inharmonic ratio
  const car = ctx.createOscillator();
  const mod = ctx.createOscillator();
  const modGain = ctx.createGain();
  car.frequency.value = freq;
  mod.frequency.value = freq * 3.5;
  const idx = freq * (1 + p.bright * 4);
  const dec = 2.4 * p.decay;
  modGain.gain.setValueAtTime(idx, t);
  modGain.gain.exponentialRampToValueAtTime(Math.max(1, idx * 0.02), t + dec * 0.6);
  mod.connect(modGain).connect(car.frequency);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(vel * 0.3, t + 0.003);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dec);
  car.connect(g).connect(out);
  car.start(t);
  mod.start(t);
  car.stop(t + dec + 0.05);
  mod.stop(t + dec + 0.05);
  return NOOP;
};

const pluck: KeyVoice['play'] = (ctx, out, freq, t, vel, p) => {
  const dec = 0.7 * p.decay;
  const f = ctx.createBiquadFilter();
  f.type = 'lowpass';
  f.Q.value = 4;
  const top = Math.min(freq * (3 + p.bright * 14), 14000);
  f.frequency.setValueAtTime(top, t);
  f.frequency.exponentialRampToValueAtTime(Math.max(freq * 1.2, 80), t + dec * 0.5);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(vel * 0.25, t + 0.004);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dec);
  for (const [type, det] of [['sawtooth', -6], ['square', 6]] as const) {
    const o = ctx.createOscillator();
    o.type = type;
    o.frequency.value = freq;
    o.detune.value = det;
    o.connect(f);
    o.start(t);
    o.stop(t + dec + 0.05);
  }
  f.connect(g).connect(out);
  return NOOP;
};

function held(build: (ctx: Ctx, freq: number, t: number, p: NoteParams) => { src: AudioNode; stops: OscillatorNode[] }, attack: number, release: number, level: number): KeyVoice['play'] {
  return (ctx, out, freq, t, vel, p) => {
    const { src, stops } = build(ctx, freq, t, p);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(vel * level, t + attack);
    src.connect(g).connect(out);
    let released = false;
    const doRelease = (at?: number) => {
      if (released) return;
      released = true;
      const r = Math.max(at ?? ctx.currentTime, t + attack * 0.5);
      const rel = release * p.decay;
      g.gain.cancelScheduledValues(r);
      g.gain.setValueAtTime(g.gain.value || vel * level, r);
      g.gain.setTargetAtTime(0, r, rel / 4);
      stops.forEach((o) => o.stop(r + rel + 0.1));
    };
    // safety: never ring forever if a release gets lost
    stops.forEach((o) => o.stop(t + 30));
    return { release: doRelease };
  };
}

const pad = held(
  (ctx, freq, t, p) => {
    const f = ctx.createBiquadFilter();
    f.type = 'lowpass';
    f.frequency.value = Math.min(freq * 2 + p.bright * 3500, 12000);
    f.Q.value = 0.8;
    const stops: OscillatorNode[] = [];
    for (const [type, det, mul] of [['sawtooth', -8, 1], ['sawtooth', 8, 1], ['triangle', 0, 0.5]] as const) {
      const o = ctx.createOscillator();
      o.type = type;
      o.frequency.value = freq * mul;
      o.detune.value = det;
      o.connect(f);
      o.start(t);
      stops.push(o);
    }
    return { src: f, stops };
  },
  0.35,
  1.2,
  0.12,
);

const chip = held(
  (ctx, freq, t, p) => {
    const o = ctx.createOscillator();
    o.type = 'square';
    o.frequency.value = freq;
    // little vibrato for character
    const lfo = ctx.createOscillator();
    const depth = ctx.createGain();
    lfo.frequency.value = 6;
    depth.gain.value = freq * 0.006 * p.bright;
    lfo.connect(depth).connect(o.frequency);
    o.start(t);
    lfo.start(t);
    const f = ctx.createBiquadFilter();
    f.type = 'lowpass';
    f.frequency.value = 2500 + p.bright * 6000;
    o.connect(f);
    return { src: f, stops: [o, lfo] };
  },
  0.005,
  0.15,
  0.12,
);

export const KEY_VOICES: KeyVoice[] = [
  { id: 'xylo', name: 'Xylophone', sustain: false, play: additive([[1, 1, 0.55], [3.0, 0.35, 0.18], [6.1, 0.12, 0.06]], 0.0015, 0.5) },
  { id: 'marimba', name: 'Marimba', sustain: false, play: additive([[1, 1, 1.1], [4.0, 0.22, 0.25], [9.9, 0.06, 0.08]], 0.004, 0.25) },
  { id: 'kalimba', name: 'Kalimba', sustain: false, play: additive([[1, 1, 0.9], [2.0, 0.08, 0.4], [5.9, 0.28, 0.07]], 0.002, 0.35) },
  { id: 'glock', name: 'Glock', sustain: false, play: additive([[1, 1, 1.4], [2.76, 0.4, 0.5], [5.4, 0.25, 0.2], [8.93, 0.1, 0.08]], 0.001, 0.3) },
  { id: 'bell', name: 'FM Bell', sustain: false, play: bell },
  { id: 'pluck', name: 'Synth Pluck', sustain: false, play: pluck },
  { id: 'pad', name: 'Soft Pad', sustain: true, play: pad },
  { id: 'chip', name: 'Chip Key', sustain: true, play: chip },
];

export const keyVoice = (id: string) => KEY_VOICES.find((v) => v.id === id) ?? KEY_VOICES[0];

// ---------- music theory ----------
export const NOTE_NAMES = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B'];

export const SCALES: { id: string; name: string; steps: number[] }[] = [
  { id: 'penta-major', name: 'Penta Major', steps: [0, 2, 4, 7, 9] },
  { id: 'penta-minor', name: 'Penta Minor', steps: [0, 3, 5, 7, 10] },
  { id: 'major', name: 'Major', steps: [0, 2, 4, 5, 7, 9, 11] },
  { id: 'minor', name: 'Minor', steps: [0, 2, 3, 5, 7, 8, 10] },
  { id: 'dorian', name: 'Dorian', steps: [0, 2, 3, 5, 7, 9, 10] },
  { id: 'blues', name: 'Blues', steps: [0, 3, 5, 6, 7, 10] },
  { id: 'japanese', name: 'In Sen', steps: [0, 1, 5, 7, 10] },
  { id: 'whole', name: 'Whole Tone', steps: [0, 2, 4, 6, 8, 10] },
  { id: 'chromatic', name: 'Chromatic', steps: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] },
];

/** MIDI note numbers for `count` pads starting at the root of `octave`. */
export function padNotes(scaleId: string, root: number, octave: number, count: number): number[] {
  const scale = SCALES.find((s) => s.id === scaleId) ?? SCALES[0];
  const base = 12 * (octave + 1) + root;
  const out: number[] = [];
  for (let i = 0; out.length < count; i++) {
    const oct = Math.floor(i / scale.steps.length);
    out.push(base + oct * 12 + scale.steps[i % scale.steps.length]);
  }
  return out;
}

export const midiToFreq = (m: number) => 440 * Math.pow(2, (m - 69) / 12);
export const noteName = (m: number) => NOTE_NAMES[m % 12] + (Math.floor(m / 12) - 1);
