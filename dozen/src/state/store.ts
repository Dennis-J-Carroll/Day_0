import { useSyncExternalStore } from 'react';

export const MAX_TRACKS = 12;
export const STEPS = 16;

export const TRACK_COLORS = [
  '#ff5d73', '#ffa24c', '#ffd84d', '#9be15d', '#3ddc97', '#2ed1d1',
  '#4cb8ff', '#6c8cff', '#a77bff', '#e070ff', '#ff6fb5', '#c9c9d6',
];

export interface Track {
  id: string;
  name: string;
  color: string;
  duration: number; // seconds of underlying audio
  volume: number; // 0..1.5
  pan: number; // -1..1
  mute: boolean;
  solo: boolean;
  offset: number; // seconds from timeline/cycle start (may be negative)
  trimStart: number; // seconds into buffer
  trimEnd: number; // seconds into buffer
  rate: number; // 0.25..2 (tape style: speed + pitch)
  reverse: boolean;
  reverb: number; // send 0..1
  createdAt: number;
}

export type LaneKind = 'kick' | 'snare' | 'clap' | 'hat' | 'openhat' | 'perc';

export interface Lane {
  id: string;
  kind: LaneKind;
  voice: string;
  volume: number; // 0..1.2
  tune: number; // semitones -12..12
  mute: boolean;
  steps: number[]; // 0 off, 1 on, 2 accent
}

export type RecordSource = 'mic' | 'keys';

export interface Settings {
  bpm: number;
  swing: number; // 0..1
  loopOn: boolean;
  loopBars: number;
  metronome: boolean;
  countIn: boolean;
  latencyMs: number | null; // null = auto
  beatOn: boolean;
  beatVolume: number;
  recordSource: RecordSource;
  keysVoice: string;
  keysScale: string;
  keysRoot: number; // 0..11, 0 = C
  keysOctave: number; // 2..6
  keysBright: number; // 0..1
  keysDecay: number; // 0.3..2.5 multiplier
  keysEcho: number; // 0..1
  keysReverb: number; // 0..1
  keysVolume: number;
  masterVolume: number;
}

export type RecState = 'off' | 'armed' | 'recording';

export interface Runtime {
  ready: boolean; // audio context running
  playing: boolean;
  rec: RecState;
  message: string | null;
  inputLevel: number;
}

export interface AppState {
  tracks: Track[];
  lanes: Lane[];
  settings: Settings;
  rt: Runtime;
}

const emptySteps = () => Array(STEPS).fill(0) as number[];
const pat = (s: string) => s.split('').map((c) => (c === 'x' ? 1 : c === 'X' ? 2 : 0));

export function defaultLanes(): Lane[] {
  return [
    { id: 'l1', kind: 'kick', voice: 'kick-punch', volume: 1, tune: 0, mute: false, steps: pat('X...x.....x.x...') },
    { id: 'l2', kind: 'snare', voice: 'snare-crack', volume: 0.9, tune: 0, mute: false, steps: pat('....X.......X...') },
    { id: 'l3', kind: 'clap', voice: 'clap-clap', volume: 0.8, tune: 0, mute: false, steps: emptySteps() },
    { id: 'l4', kind: 'hat', voice: 'hat-metal', volume: 0.6, tune: 0, mute: false, steps: pat('x.x.x.x.x.x.x.xx') },
    { id: 'l5', kind: 'openhat', voice: 'ohat-metal', volume: 0.5, tune: 0, mute: false, steps: emptySteps() },
    { id: 'l6', kind: 'perc', voice: 'perc-shaker', volume: 0.6, tune: 0, mute: false, steps: emptySteps() },
    { id: 'l7', kind: 'perc', voice: 'perc-congahi', volume: 0.7, tune: 0, mute: false, steps: emptySteps() },
    { id: 'l8', kind: 'perc', voice: 'perc-cowbell', volume: 0.5, tune: 0, mute: false, steps: emptySteps() },
  ];
}

export function defaultSettings(): Settings {
  return {
    bpm: 92,
    swing: 0,
    loopOn: true,
    loopBars: 2,
    metronome: false,
    countIn: true,
    latencyMs: null,
    beatOn: true,
    beatVolume: 0.8,
    recordSource: 'mic',
    keysVoice: 'xylo',
    keysScale: 'penta-major',
    keysRoot: 0,
    keysOctave: 4,
    keysBright: 0.6,
    keysDecay: 1,
    keysEcho: 0.15,
    keysReverb: 0.25,
    keysVolume: 0.8,
    masterVolume: 0.9,
  };
}

// ---------- persistence of small state (settings + pattern + track metadata) ----------
const LS_KEY = 'dozen.v1';

function loadInitial(): AppState {
  const base: AppState = {
    tracks: [],
    lanes: defaultLanes(),
    settings: defaultSettings(),
    rt: { ready: false, playing: false, rec: 'off', message: null, inputLevel: 0 },
  };
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (!raw) return base;
    const saved = JSON.parse(raw);
    return {
      ...base,
      settings: { ...base.settings, ...(saved.settings ?? {}) },
      lanes: Array.isArray(saved.lanes) && saved.lanes.length ? saved.lanes : base.lanes,
      // tracks are restored only once their audio is loaded (see storage bootstrap)
      tracks: [],
      pendingTracks: saved.tracks ?? [],
    } as AppState;
  } catch {
    return base;
  }
}

let state: AppState = loadInitial();
const listeners = new Set<() => void>();

export function savedTrackMeta(): Track[] {
  const s = state as AppState & { pendingTracks?: Track[] };
  const list = s.pendingTracks ?? [];
  delete s.pendingTracks;
  return list;
}

let saveTimer: number | undefined;
function scheduleSave() {
  clearTimeout(saveTimer);
  saveTimer = window.setTimeout(() => {
    try {
      localStorage.setItem(LS_KEY, JSON.stringify({ settings: state.settings, lanes: state.lanes, tracks: state.tracks }));
    } catch {
      /* storage full or blocked: the session still works, it just won't persist */
    }
  }, 300);
}

export const store = {
  get: () => state,
  set(update: (s: AppState) => AppState, persist = true) {
    state = update(state);
    if (persist) scheduleSave();
    listeners.forEach((l) => l());
  },
  subscribe(l: () => void) {
    listeners.add(l);
    return () => listeners.delete(l);
  },
};

export function useStore<T>(sel: (s: AppState) => T): T {
  return useSyncExternalStore(store.subscribe, () => sel(store.get()));
}

// ---------- actions ----------
export const actions = {
  setSettings(patch: Partial<Settings>) {
    store.set((s) => ({ ...s, settings: { ...s.settings, ...patch } }));
  },
  setRt(patch: Partial<Runtime>) {
    store.set((s) => ({ ...s, rt: { ...s.rt, ...patch } }), false);
  },
  flash(message: string) {
    actions.setRt({ message });
    window.setTimeout(() => {
      if (store.get().rt.message === message) actions.setRt({ message: null });
    }, 3200);
  },
  addTrack(t: Track) {
    store.set((s) => ({ ...s, tracks: [...s.tracks, t] }));
  },
  updateTrack(id: string, patch: Partial<Track>) {
    store.set((s) => ({ ...s, tracks: s.tracks.map((t) => (t.id === id ? { ...t, ...patch } : t)) }));
  },
  removeTrack(id: string) {
    store.set((s) => ({ ...s, tracks: s.tracks.filter((t) => t.id !== id) }));
  },
  moveTrack(id: string, dir: -1 | 1) {
    store.set((s) => {
      const i = s.tracks.findIndex((t) => t.id === id);
      const j = i + dir;
      if (i < 0 || j < 0 || j >= s.tracks.length) return s;
      const tracks = [...s.tracks];
      [tracks[i], tracks[j]] = [tracks[j], tracks[i]];
      return { ...s, tracks };
    });
  },
  updateLane(id: string, patch: Partial<Lane>) {
    store.set((s) => ({ ...s, lanes: s.lanes.map((l) => (l.id === id ? { ...l, ...patch } : l)) }));
  },
  cycleStep(laneId: string, step: number) {
    store.set((s) => ({
      ...s,
      lanes: s.lanes.map((l) =>
        l.id === laneId ? { ...l, steps: l.steps.map((v, i) => (i === step ? (v + 1) % 3 : v)) } : l,
      ),
    }));
  },
  setPattern(steps: Record<LaneKind | 'perc1' | 'perc2' | 'perc3', string>) {
    store.set((s) => {
      let percIdx = 0;
      return {
        ...s,
        lanes: s.lanes.map((l) => {
          const key = (l.kind === 'perc' ? `perc${++percIdx}` : l.kind) as keyof typeof steps;
          const p = steps[key];
          return { ...l, steps: p ? pat(p.padEnd(STEPS, '.')) : emptySteps() };
        }),
      };
    });
  },
  setLanes(lanes: Lane[]) {
    store.set((s) => ({ ...s, lanes }));
  },
  clearTracks() {
    store.set((s) => ({ ...s, tracks: [] }));
  },
};

export function nextTrackColor(tracks: Track[]): string {
  const used = new Set(tracks.map((t) => t.color));
  return TRACK_COLORS.find((c) => !used.has(c)) ?? TRACK_COLORS[tracks.length % TRACK_COLORS.length];
}

export function uid(): string {
  return Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
}

export const stepDur = (bpm: number) => 60 / bpm / 4;
export const barDur = (bpm: number) => (60 / bpm) * 4;
