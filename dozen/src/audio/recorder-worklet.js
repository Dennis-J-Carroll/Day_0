// Dozen recorder: captures mono PCM between two exact audio-clock times.
// Runs on the audio thread, so takes line up with the beat to the sample.
class DozenRecorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.startF = 0;
    this.stopF = Infinity;
    this.capturing = false;
    this.buf = new Float32Array(16384);
    this.len = 0;
    this.peak = 0;
    this.blocks = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.cmd === 'start') {
        this.startF = Math.round(m.at * sampleRate);
        this.stopF = m.until == null ? Infinity : Math.round(m.until * sampleRate);
        this.len = 0;
        this.capturing = true;
      } else if (m.cmd === 'stop') {
        this.stopF = Math.round(m.at * sampleRate);
      }
    };
  }

  flush() {
    if (this.len > 0) {
      const out = this.buf.slice(0, this.len);
      this.port.postMessage({ type: 'chunk', data: out }, [out.buffer]);
      this.len = 0;
    }
  }

  process(inputs) {
    const input = inputs[0] || [];
    const chs = input.length;
    const n = chs ? input[0].length : 128;
    const f0 = currentFrame;
    for (let i = 0; i < n; i++) {
      let v = 0;
      for (let c = 0; c < chs; c++) v += input[c][i];
      if (chs > 1) v /= chs;
      const a = v < 0 ? -v : v;
      if (a > this.peak) this.peak = a;
      if (this.capturing) {
        const f = f0 + i;
        if (f >= this.startF && f < this.stopF) {
          this.buf[this.len++] = v;
          if (this.len === this.buf.length) this.flush();
        }
      }
    }
    if (this.capturing && f0 + n >= this.stopF) {
      this.flush();
      this.capturing = false;
      this.port.postMessage({ type: 'done' });
    }
    if (++this.blocks >= 8) {
      this.port.postMessage({ type: 'level', peak: Math.min(1, this.peak) });
      this.peak = 0;
      this.blocks = 0;
    }
    return true;
  }
}

registerProcessor('dozen-recorder', DozenRecorder);
