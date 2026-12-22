// Sends the microphone to the page in 20 ms frames.
class MicFrames extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Float32Array(Math.floor(sampleRate / 50));
    this.used = 0;
  }
  process([input]) {
    for (const sample of input[0] ?? []) {
      this.frame[this.used++] = sample;
      if (this.used === this.frame.length) {
        this.port.postMessage(this.frame);   // copied by postMessage
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor("mic-frames", MicFrames);
