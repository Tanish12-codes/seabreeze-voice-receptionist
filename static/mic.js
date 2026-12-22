// Microphone capture and end-of-speech detection. Hands over each utterance as a WAV file.

const FRAME_MS = 20;
// The pause that ends a turn; it counts towards the reported total. It can be this short because
// a guest who carries on before the reply starts gets both halves joined (see onStart).
export const SILENCE_WAIT_MS = 500;
const PRE_ROLL_FRAMES = 15;           // keep 300 ms before detection so first syllables survive
const MAX_FRAMES = 28000 / FRAME_MS;  // the server refuses clips over 30 s

// While the agent talks, demand louder and longer speech so leftover echo doesn't interrupt it.
const QUIET_ROOM = { floor: 0.012, ratio: 3.5, frames: 4 };
const OVER_SPEAKER = { floor: 0.03, ratio: 6, frames: 11 };

// onStart returns true if this speech continues the last utterance, which is then sent again whole.
export class Mic {
  constructor({ onStart, onEnd, onLevel }) {
    Object.assign(this, { onStart, onEnd, onLevel });
    this.auto = true;          // false = push-to-talk
    this.agentTalking = false;
    this.paused = false;       // ignore the room, e.g. while the system voice speaks
    this.last = [];            // the previous utterance
    this.clear();
    this.noise = 0.004;
  }

  async open() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    try {
      this.context = new AudioContext({ sampleRate: 16000 });
      this.source = this.context.createMediaStreamSource(this.stream);
    } catch {   // some browsers insist on the device's own rate
      await this.context?.close();
      this.context = new AudioContext();
      this.source = this.context.createMediaStreamSource(this.stream);
    }
    await this.context.audioWorklet.addModule("/static/mic-worklet.js");
    this.node = new AudioWorkletNode(this.context, "mic-frames", { numberOfOutputs: 0 });
    this.node.port.onmessage = (e) => this.onFrame(e.data);
    this.source.connect(this.node);
    await this.context.resume();
    this.stream.getAudioTracks()[0].onended = () => this.onLost?.();
  }

  clear() {
    this.recent = [];
    this.clip = null;
    this.loudFrames = 0;
    this.quietFrames = 0;
  }

  // Push-to-talk
  press() {
    this.clear();
    this.held = true;
    this.clip = [];
    this.startClip();
  }
  release() {
    if (!this.held) return;
    this.held = false;
    if (this.clip) this.finish(performance.now(), 0);
  }

  onFrame(frame) {
    let sum = 0;
    for (const s of frame) sum += s * s;
    const level = Math.sqrt(sum / frame.length);
    this.onLevel(level);

    if (this.held) {
      if (!this.clip) return;
      this.clip.push(frame);
      if (this.clip.length >= MAX_FRAMES) this.finish(performance.now(), 0);
      return;
    }
    if (!this.auto || this.paused) return this.clear();

    // The noise estimate drops at once and rises slowly, so a fan ends up ignored but speech doesn't.
    this.noise = Math.max(0.0005, Math.min(level, this.noise * (this.clip ? 1.002 : 1.01)));
    const rule = this.agentTalking && !this.clip ? OVER_SPEAKER : QUIET_ROOM;
    const threshold = Math.max(rule.floor, this.noise * rule.ratio) * (this.clip ? 0.6 : 1);
    const loud = level > threshold;

    if (!this.clip) {
      this.recent.push(frame);
      if (this.recent.length > PRE_ROLL_FRAMES + rule.frames) this.recent.shift();
      this.loudFrames = loud ? this.loudFrames + 1 : Math.max(0, this.loudFrames - 1);
      if (this.loudFrames < rule.frames) return;
      this.clip = this.recent;
      this.recent = [];
      this.quietFrames = 0;
      this.lastLoud = performance.now();
      this.startClip();
      return;
    }
    this.clip.push(frame);
    if (loud) {
      this.quietFrames = 0;
      this.lastLoud = performance.now();
    } else {
      this.quietFrames++;
    }
    if (this.quietFrames * FRAME_MS >= SILENCE_WAIT_MS || this.clip.length >= MAX_FRAMES) {
      this.finish(this.lastLoud, performance.now() - this.lastLoud);
    }
  }

  startClip() {
    if (this.onStart() && this.last.length + this.clip.length < MAX_FRAMES * 0.8) {
      this.clip = this.last.concat(this.clip);
    }
  }

  finish(speechEnd, silenceWait) {
    this.last = this.clip;
    const wav = encodeWav(this.clip, this.context.sampleRate);
    this.clear();
    this.onEnd(wav, speechEnd, silenceWait);
  }

  close() {
    this.stream?.getTracks().forEach((t) => { t.onended = null; t.stop(); });
    this.context?.close();
  }
}

function encodeWav(frames, rate) {
  const count = frames.reduce((n, f) => n + f.length, 0);
  const view = new DataView(new ArrayBuffer(44 + count * 2));
  const ascii = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  ascii(0, "RIFF"); view.setUint32(4, 36 + count * 2, true); ascii(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ascii(36, "data"); view.setUint32(40, count * 2, true);
  let at = 44;
  for (const f of frames) for (const s of f) {
    view.setInt16(at, Math.max(-1, Math.min(1, s)) * 32767, true);
    at += 2;
  }
  return view.buffer;
}
