// Plays the reply in sentence order while its MP3 data is still arriving.
//
// Browsers can't decode part of an MP3 stream, but decoding everything received so far always
// gives the same samples. So each step decodes the sentence again from its start and schedules
// only the new samples. Sentences are a few seconds long, so this costs very little.

const RATE = 24000;
const MP3_FRAME = 144;             // bytes; 24 ms at 48 kbit/s
const FIRST_BYTES = 14 * MP3_FRAME;   // about 1/3 s, of which 1/4 s is silence that gets cut
const MORE_BYTES = 20 * MP3_FRAME;
const HOLD_BACK = 1152;            // the last samples of a partial decode may still change
const LOUD = 0.006;
const TAIL_S = 0.18;               // pause left after a sentence; the service adds about 0.85 s

export class Player {
  constructor({ onLine, onSilent, onIdle }) {
    Object.assign(this, { onLine, onSilent, onIdle });
    this.run = 0;                  // goes up on stop(), which ends any older playback loop
    this.waiters = [];
    this.systemVoice = false;
    this.reset();
  }

  // Must be called from a click, or the browser keeps audio muted.
  unlock() {
    if (!this.context) {
      this.context = new AudioContext({ sampleRate: RATE, latencyHint: "interactive" });
      this.meter = this.context.createAnalyser();
      this.meter.fftSize = 512;
      this.meter.connect(this.context.destination);
      this.samples = new Float32Array(this.meter.fftSize);
    }
    window.speechSynthesis?.getVoices();   // some browsers load the list on first use
    return this.context.resume();
  }

  level() {
    if (this.systemVoice) return 0.06 + 0.04 * Math.sin(performance.now() / 90);
    if (!this.sources.size) return 0;
    this.meter.getFloatTimeDomainData(this.samples);
    return Math.sqrt(this.samples.reduce((n, s) => n + s * s, 0) / this.samples.length);
  }

  reset() {
    this.lines = [];
    this.count = null;             // number of sentences, known when the turn is done
    this.sources = new Set();
    this.nextAt = 0;
  }

  // Freezes the reply where it is, for a noise that may turn out not to be speech.
  pause() { return this.context.suspend(); }
  resume() { return this.context.resume(); }

  begin() {
    this.stop();
    this.context.resume();
    this.loop(this.run);
  }

  stop() {
    this.run++;
    for (const s of this.sources) { s.onended = null; s.stop(); }
    if (this.systemVoice) speechSynthesis.cancel();
    this.systemVoice = false;
    this.reset();
    this.notify();
  }

  // ---- messages from the server ----
  line(seq) { return (this.lines[seq] ??= { chunks: [], bytes: 0, text: "", lang: "en" }); }
  sentence(seq, text, lang) { Object.assign(this.line(seq), { text, lang }); }
  push(seq, chunk) {
    const line = this.line(seq);
    line.chunks.push(chunk);
    line.bytes += chunk.length;
    this.notify();
  }
  end(seq) { this.line(seq).ended = true; this.notify(); }
  speak(seq, say) { Object.assign(this.line(seq), { speak: true, text: say }); this.notify(); }
  finish(count) { this.count = count; this.notify(); }

  notify() { this.waiters.splice(0).forEach((w) => w()); }

  // Resolves to false when playback was stopped meanwhile.
  async until(run, ready) {
    while (run === this.run && !ready()) await new Promise((r) => this.waiters.push(r));
    return run === this.run;
  }
  // Waits for a moment on the audio clock, which stands still while paused.
  async reach(run, at) {
    let left;
    while (run === this.run && (left = at - this.context.currentTime) > 0) {
      await new Promise((r) => { this.waiters.push(r); setTimeout(r, Math.max(10, left * 1000)); });
    }
  }

  async loop(run) {
    for (let seq = 0; ; seq++) {
      const ready = () => {
        const l = this.lines[seq];
        return (l && (l.speak || l.ended || (!isWav(l) && l.bytes >= FIRST_BYTES))) || (this.count !== null && seq >= this.count);
      };
      if (!(await this.until(run, ready))) return;
      if (this.count !== null && seq >= this.count) break;
      const line = this.lines[seq];
      if (!line.speak && !(await this.playAudio(run, seq, line)) && run === this.run) line.speak = true;
      if (run !== this.run) return;
      if (line.speak) await this.playSystemVoice(run, seq, line);
      if (run !== this.run) return;
    }
    this.onIdle();
  }

  heard(seq, delay) { this.onLine(seq, performance.now() + delay * 1000); }

  // Returns false if the sentence couldn't be played or was cut short by a TTS failure.
  async playAudio(run, seq, line) {
    let position = 0, decoded = 0, started = false;
    for (;;) {
      const enough = () => line.ended || line.speak || !isWav(line) && line.bytes - decoded >= (started ? MORE_BYTES : FIRST_BYTES);
      if (!(await this.until(run, enough))) return false;
      const last = line.ended || line.speak;
      const size = isWav(line) ? line.bytes : Math.floor(line.bytes / MP3_FRAME) * MP3_FRAME;
      if (!size) return false;
      let buffer;
      try {
        buffer = await this.context.decodeAudioData(joined(line.chunks, size));
      } catch {
        if (last) return started;
        decoded = size;
        continue;
      }
      if (run !== this.run) return false;
      decoded = size;

      const pcm = buffer.getChannelData(0);
      const limit = last ? pcm.length : pcm.length - HOLD_BACK;
      if (!started) {
        while (position < limit && Math.abs(pcm[position]) < LOUD) position++;
        if (position < limit) position = Math.max(0, position - 0.02 * buffer.sampleRate);
      }
      let end = limit;
      while (end > position && Math.abs(pcm[end - 1]) < LOUD) end--;
      if (last) end = Math.min(limit, end + Math.round(TAIL_S * buffer.sampleRate));

      if (end > position && (started || position < limit)) {
        const piece = this.context.createBuffer(1, end - position, buffer.sampleRate);
        piece.copyToChannel(pcm.subarray(position, end), 0);
        const source = this.context.createBufferSource();
        source.buffer = piece;
        source.connect(this.meter);
        source.onended = () => this.sources.delete(source);
        const at = Math.max(this.context.currentTime + 0.01, this.nextAt);
        source.start(at);
        this.sources.add(source);
        this.nextAt = at + piece.duration;
        position = end;
        if (!started) {
          started = true;
          this.heard(seq, at - this.context.currentTime + (this.context.outputLatency || 0));
        }
      }
      if (last) {
        await this.reach(run, this.nextAt - 0.03);
        return started && !line.speak;
      }
    }
  }

  async playSystemVoice(run, seq, line) {
    const wanted = { en: ["en-IN", "en"], hi: ["hi"] }[line.lang] ?? ["hi", "en-IN"];
    const voices = window.speechSynthesis?.getVoices() ?? [];
    const voice = wanted.map((w) => voices.find((v) => v.lang.replace("_", "-").startsWith(w))).find(Boolean);
    let spoken = false;
    if (voice && line.text) {
      this.systemVoice = true;
      const speech = new SpeechSynthesisUtterance(line.text);
      speech.voice = voice;
      speech.lang = voice.lang;
      let over = false;
      speech.onstart = () => { if (run === this.run) { spoken = true; this.heard(seq, 0); } };
      speech.onend = speech.onerror = () => { over = true; this.notify(); };
      speechSynthesis.speak(speech);
      // Some browsers never report the end, so don't wait for ever.
      const limit = setTimeout(speech.onend, 4000 + line.text.length * 120);
      await this.until(run, () => over);
      clearTimeout(limit);
      if (run !== this.run) return;
      this.systemVoice = false;
    }
    if (!spoken) this.onSilent(seq);
  }
}

// The backup voice sends a whole sentence as one WAV, which can only be decoded when complete.
const isWav = (line) => line.chunks[0]?.[0] === 0x52 && line.chunks[0][1] === 0x49;

function joined(chunks, size) {
  const all = new Uint8Array(size);
  let at = 0;
  for (const c of chunks) {
    all.set(c.subarray(0, size - at), at);
    at += Math.min(c.length, size - at);
    if (at === size) break;
  }
  return all.buffer;
}
