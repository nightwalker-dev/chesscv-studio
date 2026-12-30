// Synthesized Web Audio feedback (zero external sound files or CDNs).

class SoundFX {
  constructor() {
    this.enabled = true;
    this.ctx = null;
  }

  _ensure() {
    if (!this.enabled) return null;
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
    }
    if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
    return this.ctx;
  }

  tone(freq, dur = 0.09, type = 'sine', gainVal = 0.08, endFreq = null) {
    const ctx = this._ensure();
    if (!ctx) return;
    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, t);
    if (endFreq) osc.frequency.exponentialRampToValueAtTime(endFreq, t + dur);
    g.gain.setValueAtTime(gainVal, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    osc.connect(g).connect(ctx.destination);
    osc.start(t);
    osc.stop(t + dur);
  }

  move() {
    this.tone(265, 0.085, 'triangle', 0.13, 148);
    setTimeout(() => this.tone(420, 0.045, 'sine', 0.045, 310), 25);
  }
  capture() {
    // Deep clay impact slam + crisp percussive shatter + tactical chime
    this.tone(150, 0.15, 'triangle', 0.18, 52);
    this.tone(520, 0.07, 'sawtooth', 0.10, 140);
    setTimeout(() => this.tone(310, 0.09, 'square', 0.065, 115), 42);
    setTimeout(() => this.tone(680, 0.11, 'sine', 0.07, 440), 75);
  }
  check() { this.tone(660, 0.12, 'sine', 0.11); setTimeout(() => this.tone(880, 0.14, 'sine', 0.09), 95); }
  warn() { this.tone(220, 0.14, 'square', 0.06, 175); }
  lowTime() { this.tone(920, 0.06, 'sine', 0.06); }
  gameOver() {
    [523, 659, 784].forEach((f, i) => setTimeout(() => this.tone(f, 0.22, 'triangle', 0.1), i * 110));
  }
}

export const sound = new SoundFX();
