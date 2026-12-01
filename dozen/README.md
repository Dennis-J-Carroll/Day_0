# Dozen: a 12-track pocket studio

Record up to **12 layers** on your phone, stack them over a beat, and shape them however you like. It also has a synthesized **beat machine** and playable **mallet/synth keys**. It's an installable web app (PWA), so it goes on your home screen like a native app, and you open it over **Tailscale**.

## What it does

| Tab | What you can do |
| --- | --- |
| **Tracks** | 12 track slots. Each has volume, pan, mute/solo, a waveform with a live playhead, **offset nudge** (±10 ms or ±1/16 note), **trim** start/end, tape-style **speed** (0.25×–2×, which shifts pitch too), **reverse**, reverb send, duplicate, reorder and delete. You can also import any audio file, or **bounce the beat into a track** and then reverse or slow it down. |
| **Beat** | 16-step sequencer with 8 lanes: Kick, Snare, Clap, Hat, Open Hat and 3 Perc lanes. Each lane has variants (35 sounds: 808 Boom, Lo-Fi kick, Trap snare, Brush, Rimshot, Shaker, Tambourine, Conga, Bongo, Toms, Cowbell, Clave, Woodblock, Triangle, Laser Zap…) plus per-lane **tune** (±12 semitones) and volume. Steps cycle off → on → **accent**. There are swing, starter grooves and a 🎲 *Surprise* generator. Open hats get cut off by closed hats, like a real kit. |
| **Keys** | 16 playable pads locked to a scale, so wrong notes are impossible. Voices: **Xylophone, Marimba, Kalimba, Glock, FM Bell, Synth Pluck, Soft Pad, Chip Key**. Controls for brightness, decay, echo and reverb ("Space"), and 9 scales in any key. Slide your finger across pads for a glissando, and use several fingers at once. |
| **Studio** | Export the whole mix as a stereo **WAV** through your phone's share sheet. Also latency compensation, count-in, master volume and new project. |

**Recording.** Hit ● to record.
- **Loop mode** (default): each take is exactly one loop long and lines up with the beat, so stacking is easy. Arm ● while it's playing and recording starts at the top of the next loop.
- **Free mode** (Loop off): record for as long as you like, starting on the next bar.
- **Source** (top bar): *Mic*, or *Keys* to record what you play on the pads straight into a track with no mic noise.

Everything saves on the device (IndexedDB), so your tracks are still there after closing the app.

## Run it on your phone with Tailscale

You need Node 18+ on a computer that's on your tailnet, and the Tailscale app on your phone.

```bash
cd dozen
npm install
npm start                    # builds and serves on http://localhost:4173
tailscale serve --bg 4173    # in another terminal: HTTPS on your tailnet
```

`tailscale serve` prints a URL like `https://your-machine.your-tailnet.ts.net`. Open it on your phone, then:

- **iPhone:** Safari → Share → **Add to Home Screen**
- **Android:** Chrome → ⋮ → **Install app**

> **Why `tailscale serve` and not just the IP?** Browsers only allow the microphone on **HTTPS**. `tailscale serve` gives you a real certificate for free. If it complains about certificates, enable **MagicDNS** and **HTTPS Certificates** in the Tailscale admin console (DNS page). Stop sharing with `tailscale serve reset`.

Once it's installed, the app shell is cached for offline use, so the beat machine and keys keep working when you're off the tailnet. (Your tracks are always stored on the phone.)

**Developing:** `npm run dev` then `tailscale serve --bg 5173` gives live reload on your phone.

## Tips

- **Wear headphones (wired if you can) when recording.** Otherwise the speaker bleeds into the mic, and Bluetooth adds 150–300 ms of delay.
- If takes sound late or early, set the latency under Studio → Recording, or nudge single tracks with Offset.
- Double-tap a slider's label to reset it.
- iPhone silent switch: Dozen asks iOS for "playback" audio so it should sound with the switch on. If it's silent, flip the switch and tap play again.
- `window.dozen` in the browser console exposes the engine and store for tinkering.

## How it's built

React + TypeScript + Vite, with **no audio samples**. Every drum and key sound is synthesized live with the Web Audio API (oscillators, filtered noise, FM).

- `src/audio/graph.ts`: the mixer graph and timeline scheduler. Live playback and offline export share it, so **what you export is what you hear**.
- `src/audio/engine.ts`: the transport, using a lookahead scheduler on a Worker clock, with recording, bounce and export.
- `public/recorder-worklet.js`: an AudioWorklet that captures the mic between two exact audio-clock times. That's why loop takes line up to the sample.
- `src/audio/drums.ts`, `src/audio/synth.ts`: the sound design.

### Why not Expo Go?

The original idea was Expo Go. Its audio modules can play and record files, but they can't schedule sounds at precise times, pan, reverse, or render a mixdown. A drum machine and a multitrack overdubber need all four. The phone's browser has a complete audio engine built in, and Tailscale already gives HTTPS, so a PWA gets the better instrument without the native build. A native wrapper (Expo + `react-native-audio-api`, as a dev build) is a possible next step if App Store distribution ever matters.
