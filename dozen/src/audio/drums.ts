// Synthesized drum & percussion voices. Every voice works on any BaseAudioContext,
// so the same code drives live playback and offline (export / bounce) rendering.
import type { LaneKind } from '../state/store';

type Ctx = BaseAudioContext;
export type PlayFn = (ctx: Ctx, out: AudioNode, t: number, vel: number, tune: number) => void;

export interface DrumVoice {
  id: string;
  name: string;
  kind: LaneKind;
  play: PlayFn;
}

// ---------- shared helpers ----------
const noiseCache = new WeakMap<Ctx, AudioBuffer>();
function noiseBuffer(ctx: Ctx): AudioBuffer {
  let b = noiseCache.get(ctx);
  if (!b) {
    b = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
    const d = b.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    noiseCache.set(ctx, b);
  }
  return b;
}

function noise(ctx: Ctx, t: number, dur: number): AudioBufferSourceNode {
  const s = ctx.createBufferSource();
  s.buffer = noiseBuffer(ctx);
  s.start(t, Math.random() * 0.9);
  s.stop(t + Math.min(dur, 1));
  return s;
}

function osc(ctx: Ctx, type: OscillatorType, freq: number, t: number, dur: number): OscillatorNode {
  const o = ctx.createOscillator();
  o.type = type;
  o.frequency.setValueAtTime(freq, t);
  o.start(t);
  o.stop(t + dur + 0.05);
  return o;
}

/** Percussive envelope: tiny attack, exponential decay. Returns the gain node. */
function perc(ctx: Ctx, t: number, peak: number, attack: number, decay: number): GainNode {
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(Math.max(peak, 0.0002), t + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, t + attack + decay);
  return g;
}

function filter(ctx: Ctx, type: BiquadFilterType, freq: number, q = 0.7): BiquadFilterNode {
  const f = ctx.createBiquadFilter();
  f.type = type;
  f.frequency.value = Math.min(freq, ctx.sampleRate * 0.45);
  f.Q.value = q;
  return f;
}

const curveCache = new Map<number, Float32Array<ArrayBuffer>>();
function drive(ctx: Ctx, amount: number): WaveShaperNode {
  let c = curveCache.get(amount);
  if (!c) {
    c = new Float32Array(1024);
    const k = amount * 10;
    for (let i = 0; i < c.length; i++) {
      const x = (i / (c.length - 1)) * 2 - 1;
      c[i] = ((1 + k) * x) / (1 + k * Math.abs(x));
    }
    curveCache.set(amount, c);
  }
  const ws = ctx.createWaveShaper();
  ws.curve = c;
  return ws;
}

const semis = (n: number) => Math.pow(2, n / 12);

// ---------- kicks ----------
function kick(p: { f0: number; f1: number; pd: number; ad: number; click?: number; drive?: number }): PlayFn {
  return (ctx, out, t, vel, tune) => {
    const o = osc(ctx, 'sine', p.f0 * tune, t, p.ad + 0.05);
    o.frequency.exponentialRampToValueAtTime(p.f1 * tune, t + p.pd);
    const g = perc(ctx, t, vel, 0.002, p.ad);
    if (p.drive) {
      const ws = drive(ctx, p.drive);
      o.connect(ws).connect(g);
    } else o.connect(g);
    g.connect(out);
    if (p.click) {
      const n = noise(ctx, t, 0.02);
      const ng = perc(ctx, t, vel * p.click, 0.001, 0.012);
      n.connect(filter(ctx, 'highpass', 2500)).connect(ng).connect(out);
    }
  };
}

// ---------- snares ----------
function snare(p: { tone: number; td: number; hp: number; nd: number; nAmt?: number; attack?: number }): PlayFn {
  return (ctx, out, t, vel, tune) => {
    if (p.tone) {
      const o = osc(ctx, 'triangle', p.tone * tune, t, p.td);
      o.frequency.exponentialRampToValueAtTime(p.tone * tune * 0.75, t + p.td);
      o.connect(perc(ctx, t, vel * 0.7, 0.001, p.td)).connect(out);
    }
    const n = noise(ctx, t, p.nd + 0.05);
    const g = perc(ctx, t, vel * (p.nAmt ?? 0.8), p.attack ?? 0.001, p.nd);
    n.connect(filter(ctx, 'highpass', p.hp * tune)).connect(g).connect(out);
  };
}

// ---------- claps ----------
function clap(p: { bp: number; tail: number; q?: number }): PlayFn {
  return (ctx, out, t, vel, tune) => {
    const n = noise(ctx, t, p.tail + 0.1);
    const f = filter(ctx, 'bandpass', p.bp * tune, p.q ?? 1.2);
    const g = ctx.createGain();
    const a = g.gain;
    a.setValueAtTime(0.0001, t);
    for (let i = 0; i < 3; i++) {
      const s = t + i * 0.011;
      a.setValueAtTime(vel, s);
      a.exponentialRampToValueAtTime(vel * 0.15, s + 0.009);
    }
    a.setValueAtTime(vel * 0.9, t + 0.033);
    a.exponentialRampToValueAtTime(0.0001, t + 0.033 + p.tail);
    n.connect(f).connect(g).connect(out);
  };
}

// ---------- hats (with open-hat choke) ----------
const METAL = [205.3, 304.4, 369.6, 522.7, 540, 800];
const chokes = new WeakMap<Ctx, GainNode[]>();

function metalSource(ctx: Ctx, t: number, dur: number, tune: number, dest: AudioNode) {
  for (const f of METAL) osc(ctx, 'square', f * 1.6 * tune, t, dur).connect(dest);
}

function hat(p: { decay: number; metal: boolean; hp: number; level?: number; open?: boolean }): PlayFn {
  return (ctx, out, t, vel, tune) => {
    // a closed hat (or another open hat) chokes the ringing open hat
    const list = chokes.get(ctx) ?? [];
    for (const c of list) {
      c.gain.cancelScheduledValues(t);
      c.gain.setTargetAtTime(0, t, 0.008);
    }
    list.length = 0;
    const level = vel * (p.level ?? 1);
    const g = perc(ctx, t, level * (p.metal ? 0.35 : 0.6), 0.001, p.decay);
    const choke = ctx.createGain();
    const hp = filter(ctx, 'highpass', p.hp * Math.min(tune, 1.4));
    if (p.metal) {
      const bp = filter(ctx, 'bandpass', 10000 * Math.min(tune, 1.2), 0.8);
      const sum = ctx.createGain();
      sum.gain.value = 0.25;
      metalSource(ctx, t, p.decay + 0.05, tune, sum);
      sum.connect(bp).connect(hp);
    } else {
      noise(ctx, t, p.decay + 0.05).connect(hp);
    }
    hp.connect(g).connect(choke).connect(out);
    if (p.open) list.push(choke);
    chokes.set(ctx, list);
  };
}

// ---------- percussion ----------
function tonal(p: { f0: number; f1: number; decay: number; type?: OscillatorType; level?: number; noiseAmt?: number; pd?: number }): PlayFn {
  return (ctx, out, t, vel, tune) => {
    const o = osc(ctx, p.type ?? 'sine', p.f0 * tune, t, p.decay);
    o.frequency.exponentialRampToValueAtTime(p.f1 * tune, t + (p.pd ?? p.decay * 0.5));
    o.connect(perc(ctx, t, vel * (p.level ?? 1), 0.002, p.decay)).connect(out);
    if (p.noiseAmt) {
      noise(ctx, t, 0.04)
        .connect(filter(ctx, 'bandpass', p.f0 * 4 * tune, 1))
        .connect(perc(ctx, t, vel * p.noiseAmt, 0.001, 0.03))
        .connect(out);
    }
  };
}

const rim: PlayFn = (ctx, out, t, vel, tune) => {
  const g = perc(ctx, t, vel * 0.6, 0.001, 0.035);
  const hp = filter(ctx, 'highpass', 300);
  osc(ctx, 'triangle', 1667 * tune, t, 0.05).connect(hp);
  osc(ctx, 'square', 455 * tune, t, 0.05).connect(hp);
  hp.connect(g).connect(out);
};

const cowbell: PlayFn = (ctx, out, t, vel, tune) => {
  const bp = filter(ctx, 'bandpass', 900 * tune, 1.5);
  const sum = ctx.createGain();
  sum.gain.value = 0.4;
  osc(ctx, 'square', 540 * tune, t, 0.4).connect(sum);
  osc(ctx, 'square', 800 * tune, t, 0.4).connect(sum);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(vel * 0.7, t + 0.002);
  g.gain.exponentialRampToValueAtTime(vel * 0.2, t + 0.06);
  g.gain.exponentialRampToValueAtTime(0.0001, t + 0.38);
  sum.connect(bp).connect(g).connect(out);
};

const shaker: PlayFn = (ctx, out, t, vel, tune) => {
  noise(ctx, t, 0.15)
    .connect(filter(ctx, 'bandpass', 6500 * tune, 0.9))
    .connect(perc(ctx, t, vel * 0.55, 0.025, 0.07))
    .connect(out);
};

const tambourine: PlayFn = (ctx, out, t, vel, tune) => {
  const hp = filter(ctx, 'highpass', 6000);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  // a few jingle "rattles"
  for (let i = 0; i < 4; i++) {
    const s = t + i * 0.018;
    g.gain.setValueAtTime(vel * (0.5 - i * 0.08), s);
    g.gain.exponentialRampToValueAtTime(vel * 0.05, s + 0.016);
  }
  g.gain.exponentialRampToValueAtTime(0.0001, t + 0.28);
  const sum = ctx.createGain();
  sum.gain.value = 0.3;
  metalSource(ctx, t, 0.3, tune * 1.3, sum);
  sum.connect(hp);
  noise(ctx, t, 0.3).connect(hp);
  hp.connect(g).connect(out);
};

const snap: PlayFn = (ctx, out, t, vel, tune) => {
  noise(ctx, t, 0.08)
    .connect(filter(ctx, 'bandpass', 2600 * tune, 3))
    .connect(perc(ctx, t, vel * 1.4, 0.001, 0.05))
    .connect(out);
};

const triangle: PlayFn = (ctx, out, t, vel, tune) => {
  const g = perc(ctx, t, vel * 0.25, 0.001, 1.2);
  osc(ctx, 'sine', 4200 * tune, t, 1.2).connect(g);
  osc(ctx, 'sine', 5650 * tune, t, 1.2).connect(perc(ctx, t, vel * 0.08, 0.001, 0.5)).connect(out);
  g.connect(out);
};

const zap: PlayFn = (ctx, out, t, vel, tune) => {
  const o = osc(ctx, 'sawtooth', 1800 * tune, t, 0.18);
  o.frequency.exponentialRampToValueAtTime(70 * tune, t + 0.16);
  o.connect(filter(ctx, 'lowpass', 3000)).connect(perc(ctx, t, vel * 0.35, 0.001, 0.16)).connect(out);
};

// ---------- registry ----------
export const DRUM_VOICES: DrumVoice[] = [
  { id: 'kick-punch', name: 'Punch', kind: 'kick', play: kick({ f0: 160, f1: 50, pd: 0.08, ad: 0.38, click: 0.35 }) },
  { id: 'kick-808', name: '808 Boom', kind: 'kick', play: kick({ f0: 120, f1: 44, pd: 0.12, ad: 1.2, drive: 0.5 }) },
  { id: 'kick-sub', name: 'Deep Sub', kind: 'kick', play: kick({ f0: 85, f1: 38, pd: 0.2, ad: 0.8 }) },
  { id: 'kick-tight', name: 'Tight', kind: 'kick', play: kick({ f0: 230, f1: 60, pd: 0.04, ad: 0.18, click: 0.6 }) },
  { id: 'kick-lofi', name: 'Lo-Fi', kind: 'kick', play: kick({ f0: 140, f1: 48, pd: 0.07, ad: 0.42, drive: 3 }) },

  { id: 'snare-crack', name: 'Crack', kind: 'snare', play: snare({ tone: 200, td: 0.1, hp: 1800, nd: 0.18 }) },
  { id: 'snare-fat', name: 'Fat', kind: 'snare', play: snare({ tone: 160, td: 0.16, hp: 900, nd: 0.28 }) },
  { id: 'snare-trap', name: 'Trap', kind: 'snare', play: snare({ tone: 240, td: 0.07, hp: 2600, nd: 0.12, nAmt: 1 }) },
  { id: 'snare-brush', name: 'Brush', kind: 'snare', play: snare({ tone: 0, td: 0, hp: 3000, nd: 0.3, nAmt: 0.5, attack: 0.03 }) },
  { id: 'snare-rim', name: 'Rimshot', kind: 'snare', play: (c, o, t, v, tu) => { rim(c, o, t, v, tu); snare({ tone: 330, td: 0.05, hp: 3000, nd: 0.08, nAmt: 0.5 })(c, o, t, v, tu); } },

  { id: 'clap-clap', name: 'Clap', kind: 'clap', play: clap({ bp: 1100, tail: 0.2 }) },
  { id: 'clap-big', name: 'Big Clap', kind: 'clap', play: clap({ bp: 900, tail: 0.45, q: 0.8 }) },
  { id: 'clap-snap', name: 'Snappy', kind: 'clap', play: clap({ bp: 2200, tail: 0.1, q: 1.6 }) },
  { id: 'clap-finger', name: 'Finger Snap', kind: 'clap', play: snap },

  { id: 'hat-metal', name: 'Metal', kind: 'hat', play: hat({ decay: 0.05, metal: true, hp: 7000 }) },
  { id: 'hat-crisp', name: 'Crisp', kind: 'hat', play: hat({ decay: 0.045, metal: false, hp: 8000 }) },
  { id: 'hat-soft', name: 'Soft', kind: 'hat', play: hat({ decay: 0.035, metal: false, hp: 9500, level: 0.5 }) },
  { id: 'hat-tick', name: 'Tick', kind: 'hat', play: hat({ decay: 0.015, metal: true, hp: 9000 }) },

  { id: 'ohat-metal', name: 'Metal Open', kind: 'openhat', play: hat({ decay: 0.35, metal: true, hp: 7000, open: true }) },
  { id: 'ohat-air', name: 'Air', kind: 'openhat', play: hat({ decay: 0.45, metal: false, hp: 7500, open: true, level: 0.7 }) },
  { id: 'ohat-sizzle', name: 'Sizzle', kind: 'openhat', play: hat({ decay: 0.8, metal: true, hp: 9000, open: true, level: 0.8 }) },

  { id: 'perc-shaker', name: 'Shaker', kind: 'perc', play: shaker },
  { id: 'perc-tamb', name: 'Tambourine', kind: 'perc', play: tambourine },
  { id: 'perc-rim', name: 'Rim', kind: 'perc', play: rim },
  { id: 'perc-cowbell', name: 'Cowbell', kind: 'perc', play: cowbell },
  { id: 'perc-clave', name: 'Clave', kind: 'perc', play: tonal({ f0: 2500, f1: 2450, decay: 0.05, level: 0.6 }) },
  { id: 'perc-wood', name: 'Woodblock', kind: 'perc', play: tonal({ f0: 1250, f1: 1150, decay: 0.07, type: 'triangle', level: 0.7 }) },
  { id: 'perc-congahi', name: 'Conga Hi', kind: 'perc', play: tonal({ f0: 340, f1: 310, decay: 0.2, noiseAmt: 0.25 }) },
  { id: 'perc-congalo', name: 'Conga Lo', kind: 'perc', play: tonal({ f0: 225, f1: 200, decay: 0.26, noiseAmt: 0.25 }) },
  { id: 'perc-bongo', name: 'Bongo', kind: 'perc', play: tonal({ f0: 480, f1: 400, decay: 0.11, noiseAmt: 0.3, pd: 0.03 }) },
  { id: 'perc-tomhi', name: 'Tom Hi', kind: 'perc', play: tonal({ f0: 210, f1: 140, decay: 0.35, noiseAmt: 0.15 }) },
  { id: 'perc-tomlo', name: 'Tom Lo', kind: 'perc', play: tonal({ f0: 125, f1: 80, decay: 0.45, noiseAmt: 0.15 }) },
  { id: 'perc-triangle', name: 'Triangle', kind: 'perc', play: triangle },
  { id: 'perc-snap', name: 'Snap', kind: 'perc', play: snap },
  { id: 'perc-zap', name: 'Laser Zap', kind: 'perc', play: zap },
];

const byId = new Map(DRUM_VOICES.map((v) => [v.id, v]));
export const voicesFor = (kind: LaneKind) => DRUM_VOICES.filter((v) => v.kind === kind);

export function playDrum(ctx: Ctx, out: AudioNode, voiceId: string, t: number, vel: number, tuneSemis: number) {
  const v = byId.get(voiceId);
  if (v) v.play(ctx, out, t, vel, semis(tuneSemis));
}

export function playClick(ctx: Ctx, out: AudioNode, t: number, accent: boolean) {
  const o = osc(ctx, 'sine', accent ? 1760 : 1175, t, 0.04);
  o.connect(perc(ctx, t, accent ? 0.5 : 0.3, 0.001, 0.035)).connect(out);
}

export const LANE_LABEL: Record<LaneKind, string> = {
  kick: 'Kick',
  snare: 'Snare',
  clap: 'Clap',
  hat: 'Hat',
  openhat: 'Open Hat',
  perc: 'Perc',
};

/** Original starter grooves. Keys: kick, snare, clap, hat, openhat, perc1..3 (x = hit, X = accent). */
export const PRESETS: { name: string; steps: Record<string, string> }[] = [
  { name: 'Head Nod', steps: { kick: 'X...x.....x.x...', snare: '....X.......X...', hat: 'x.x.x.x.x.x.x.xx' } },
  { name: 'Four Floor', steps: { kick: 'X...X...X...X...', clap: '....x.......x...', hat: '..x...x...x...x.', openhat: '..x...x...x...x.', perc1: 'xxxxxxxxxxxxxxxx' } },
  { name: 'Skitter', steps: { kick: 'X......x..X.....', snare: '........X.......', hat: 'xxxxxxXxxxxxxXxx', perc3: '..........x.....' } },
  { name: 'Island', steps: { kick: 'X...x...X...x...', snare: '...x..x....x..x.', hat: 'x.x.x.x.x.x.x.x.', perc2: 'x..x..x...x.x...' } },
  { name: 'Bossa-ish', steps: { kick: 'X..x....X..x....', snare: '', hat: 'x.x.x.x.x.x.x.x.', perc1: '', perc3: 'X..x..x...x..x..' } },
  { name: 'Lazy Shuffle', steps: { kick: 'X.....x...x.....', snare: '....X..x....X...', hat: 'x..xx..xx..xx..x', perc1: '..x...x...x...x.' } },
];
