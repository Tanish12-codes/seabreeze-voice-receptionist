// Microphone, speech detection (Silero, running in the browser) and turn-taking.
// Hands over each utterance as a 16 kHz mono WAV file.

const RATE = 16000;
const FRAME_MS = 32;
const SPEECH = 0.5;                    // Silero's probability that a frame is speech
const STILL_SPEECH = 0.35;             // lower once someone is talking, so soft endings count
const START_FRAMES = 3;                // about 100 ms
const INTERRUPT_FRAMES = 10;           // about 300 ms, so a cough doesn't cancel a reply
const ECHO_LEVEL = 0.01;               // while the agent talks, ignore quiet leftovers of its voice
const PRE_ROLL_FRAMES = 10;            // keep 320 ms before detection so first syllables survive
const MAX_FRAMES = 28000 / FRAME_MS;   // the server refuses clips over 30 s

const loadScript = (src) => new Promise((resolve, reject) => {
  const script = document.createElement("script");
  Object.assign(script, { src, onload: resolve, onerror: () => reject(new Error(`Could not load ${src}`)) });
  document.head.append(script);
});
let library = null;
// Call early: the detector is about 17 MB, and this keeps Start quick.
export function preload() {
  library ??= loadScript("/static/vendor/ort.wasm.min.js").then(() => loadScript("/static/vendor/bundle.min.js"));
  library.catch(() => { library = null; });
  return library;
}

// onStart returns true if this speech continues the last utterance, which is then sent again whole.
export class Mic {
  constructor({ onStart, onEnd, onLevel, silenceMs }) {
    Object.assign(this, { onStart, onEnd, onLevel, silenceMs });
    this.auto = true;          // false = push-to-talk
    this.agentBusy = false;    // thinking or talking
    this.agentTalking = false;
    this.paused = false;       // ignore the room, e.g. while the system voice speaks
    this.last = [];            // the previous utterance
    this.clear();
  }

  async open() {
    await preload();
    this.detector = await window.vad.MicVAD.new({
      model: "v5",
      baseAssetPath: "/static/vendor/",
      onnxWASMBasePath: "/static/vendor/",
      startOnLoad: false,
      ortConfig: (ort) => { ort.env.logLevel = "error"; ort.env.wasm.numThreads = 1; },
      getStream: async () => {
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
        });
        return this.stream;
      },
      onFrameProcessed: ({ isSpeech }, frame) => this.onFrame(isSpeech, frame),
    });
    await this.detector.start();
    this.stream.getAudioTracks()[0].onended = () => this.onLost?.();
  }

  clear() {
    this.recent = [];
    this.clip = null;
    this.speechFrames = 0;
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

  onFrame(probability, frame) {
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

    if (!this.clip) {
      const needed = this.agentBusy ? INTERRUPT_FRAMES : START_FRAMES;
      const speech = probability > SPEECH && (!this.agentTalking || level > ECHO_LEVEL);
      this.recent.push(frame);
      if (this.recent.length > PRE_ROLL_FRAMES + needed) this.recent.shift();
      this.speechFrames = speech ? this.speechFrames + 1 : Math.max(0, this.speechFrames - 1);
      if (this.speechFrames < needed) return;
      this.clip = this.recent;
      this.recent = [];
      this.quietFrames = 0;
      this.lastSpeech = performance.now();
      this.startClip();
      return;
    }
    this.clip.push(frame);
    if (probability > STILL_SPEECH) {
      this.quietFrames = 0;
      this.lastSpeech = performance.now();
    } else {
      this.quietFrames++;
    }
    if (this.quietFrames * FRAME_MS >= this.silenceMs || this.clip.length >= MAX_FRAMES) {
      this.finish(this.lastSpeech, performance.now() - this.lastSpeech);
    }
  }

  startClip() {
    if (this.onStart() && this.last.length + this.clip.length < MAX_FRAMES * 0.8) {
      this.clip = this.last.concat(this.clip);
    }
  }

  finish(speechEnd, silenceWait) {
    this.last = this.clip;
    const wav = encodeWav(this.clip);
    this.clear();
    this.onEnd(wav, speechEnd, silenceWait);
  }

  close() {
    this.stream?.getTracks().forEach((t) => { t.onended = null; t.stop(); });
    if (this.detector?.listening) this.detector.destroy();
  }
}

function encodeWav(frames) {
  const count = frames.reduce((n, f) => n + f.length, 0);
  const view = new DataView(new ArrayBuffer(44 + count * 2));
  const ascii = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  ascii(0, "RIFF"); view.setUint32(4, 36 + count * 2, true); ascii(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ascii(36, "data"); view.setUint32(40, count * 2, true);
  let at = 44;
  for (const f of frames) for (const s of f) {
    view.setInt16(at, Math.max(-1, Math.min(1, s)) * 32767, true);
    at += 2;
  }
  return view.buffer;
}
