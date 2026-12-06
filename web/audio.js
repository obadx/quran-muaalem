// Raw microphone / file audio helpers.
// The streaming model consumes 16 kHz mono Float32 PCM chunks.

function withTimeout(promise, ms, label) {
  let timer;
  // Suppress a late rejection from the losing branch.
  promise.catch(() => {});
  return Promise.race([
    promise.finally(() => clearTimeout(timer)),
    new Promise((_, reject) => {
      timer = setTimeout(
        () => reject(new Error(`${label} timed out after ${ms} ms`)),
        ms
      );
    }),
  ]);
}

/**
 * Stateful Lanczos resampler.
 *
 * The previous implementation ran a separate OfflineAudioContext for every
 * 100 ms mic chunk, which put a filter discontinuity at every chunk boundary.
 * This class keeps the input history and output phase across calls so live
 * capture stays continuous when the browser refuses to create a 16 kHz
 * AudioContext (common on mobile Safari).
 */
export class StreamingResampler {
  constructor(srcRate, dstRate = 16000, radius = 3) {
    this.srcRate = srcRate;
    this.dstRate = dstRate;
    this.ratio = srcRate / dstRate;
    this.radius = radius;
    // Prime with zeros so the first output sample has left-hand context.
    this.start = -radius;
    this.buffer = new Float32Array(radius);
    this.nextPos = 0;
  }

  _sinc(x) {
    if (Math.abs(x) < 1e-8) return 1;
    const px = Math.PI * x;
    return Math.sin(px) / px;
  }

  _weight(x) {
    if (Math.abs(x) >= this.radius) return 0;
    return this._sinc(x) * this._sinc(x / this.radius);
  }

  process(input) {
    if (this.srcRate === this.dstRate) return input;
    if (!input.length) return new Float32Array(0);

    const merged = new Float32Array(this.buffer.length + input.length);
    merged.set(this.buffer);
    merged.set(input, this.buffer.length);
    this.buffer = merged;

    const out = [];
    while (true) {
      const center = Math.floor(this.nextPos);
      if (center + this.radius >= this.start + this.buffer.length) break;

      const frac = this.nextPos - center;
      let sum = 0;
      let wsum = 0;
      for (let k = -this.radius + 1; k <= this.radius; k++) {
        const index = center + k;
        const relative = index - this.start;
        if (relative < 0 || relative >= this.buffer.length) continue;
        const weight = this._weight(k - frac);
        if (weight === 0) continue;
        sum += this.buffer[relative] * weight;
        wsum += weight;
      }
      out.push(wsum ? sum / wsum : 0);
      this.nextPos += this.ratio;
    }

    // Keep only the history still needed by the next output position.
    const keepFrom = Math.max(
      0,
      Math.floor(this.nextPos) - this.radius - 2 - this.start
    );
    if (keepFrom > 0) {
      this.buffer = this.buffer.slice(keepFrom);
      this.start += keepFrom;
    }
    return Float32Array.from(out);
  }

  flush() {
    if (this.srcRate === this.dstRate) return new Float32Array(0);
    // Extra zeros let the final real samples receive right-hand filter
    // context. The few trailing zero samples are harmless for ASR.
    return this.process(new Float32Array(this.radius * 2 + 2));
  }
}

export class MicRecorder {
  async start(onReady, onChunk) {
    this._onChunk = onChunk;
    this._chunks = [];
    this._total = 0;
    this._sourceSamples = 0;
    this._peak = 0;
    this._sumSq = 0;
    this._lastFeed = Promise.resolve();
    this._finishing = false;
    this._stopped = false;
    this._captureMode = "pending";
    this._contextRate = null;
    this._resampler = null;

    let stream;
    try {
      // Create/resume the AudioContext inside the click gesture. Mobile
      // Safari can leave a context created after `await getUserMedia()`
      // suspended, which means no worklet/processor callbacks at all.
      try {
        this._ctx = new (window.AudioContext || window.webkitAudioContext)({
          sampleRate: 16000,
          latencyHint: "interactive",
        });
      } catch {
        this._ctx = new (window.AudioContext || window.webkitAudioContext)({
          latencyHint: "interactive",
        });
      }
      this._contextRate = this._ctx.sampleRate;
      if (this._contextRate !== 16000) {
        this._resampler = new StreamingResampler(this._contextRate);
      }
      const done = new Promise((resolve, reject) => {
        this._resolve = resolve;
        this._reject = reject;
      });
      await this._ctx.resume().catch(() => {});
      if (this._stopped) {
        this._finish();
        return done;
      }

      stream = await withTimeout(
        navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: { ideal: 1 },
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
            sampleRate: { ideal: 16000 },
          },
        }),
        30000,
        "getUserMedia"
      );
      this._stream = stream;
      if (this._finishing) {
        stream.getTracks().forEach((t) => t.stop());
        this._stream = null;
        return done;
      }

      const source = this._ctx.createMediaStreamSource(stream);
      this._source = source;
      const analyser = this._ctx.createAnalyser();
      analyser.fftSize = 2048;

      // Keep the graph pulling without monitoring the mic.
      const silent = this._ctx.createGain();
      silent.gain.value = 0;
      source.connect(analyser);
      analyser.connect(silent);
      silent.connect(this._ctx.destination);

      let workletReady = false;
      if (this._ctx.audioWorklet && this._ctx.audioWorklet.addModule) {
        try {
          // AudioWorklet is the preferred path. Some headless/embedded
          // browsers never resolve addModule(); fall back rather than hang
          // on "opening the mic" forever.
          await withTimeout(
            this._ctx.audioWorklet.addModule("pcm-worklet.js"),
            4000,
            "AudioWorklet.addModule"
          );
          workletReady = true;
        } catch (err) {
          console.warn("AudioWorklet unavailable; using ScriptProcessor:", err);
        }
      }

      if (this._finishing) return done;

      if (workletReady) {
        this._captureMode = "worklet";
        const node = new AudioWorkletNode(this._ctx, "raw-capture");
        this._node = node;
        source.connect(node);
        node.connect(silent);
        node.port.onmessage = (event) => {
          const msg = event.data;
          if (msg.type === "chunk") {
            this._accept(new Float32Array(msg.buffer));
          } else if (msg.type === "flush") {
            this._finish();
          }
        };
      } else if (this._ctx.createScriptProcessor) {
        this._captureMode = "scriptprocessor";
        // Deprecated but still the most portable raw-PCM capture fallback.
        const node = this._ctx.createScriptProcessor(4096, 1, 1);
        this._node = node;
        node.onaudioprocess = (event) => {
          const channel = event.inputBuffer.getChannelData(0);
          this._accept(new Float32Array(channel));
        };
        source.connect(node);
        node.connect(silent);
      } else {
        throw new Error("This browser cannot capture raw PCM audio");
      }

      if (onReady) {
        onReady(analyser, this._ctx.sampleRate, this.diagnostics());
      }
      if (this._stopped) this._finish();
      return done;
    } catch (err) {
      this._cleanup();
      throw err;
    }
  }

  diagnostics() {
    return {
      captureMode: this._captureMode,
      contextSampleRate: this._contextRate,
      sourceSamples: this._sourceSamples,
      outputSamples: this._total,
      resampled: !!this._resampler,
      resampleRatio: this._resampler ? this._resampler.ratio : 1,
      peak: this._peak,
      rms:
        this._sourceSamples > 0
          ? Math.sqrt(this._sumSq / this._sourceSamples)
          : 0,
    };
  }

  _accept(pcm) {
    this._sourceSamples += pcm.length;
    for (let i = 0; i < pcm.length; i++) {
      const abs = Math.abs(pcm[i]);
      if (abs > this._peak) this._peak = abs;
      this._sumSq += pcm[i] * pcm[i];
    }

    let out = pcm;
    if (this._resampler) out = this._resampler.process(pcm);
    if (!out.length) return;

    this._chunks.push(out);
    this._total += out.length;
    this._lastFeed = this._lastFeed
      .then(async () => {
        if (this._onChunk) await this._onChunk(out);
      })
      .catch((err) => this._fail(err));
  }

  _finish() {
    if (this._finishing) return;
    this._finishing = true;
    if (this._stream) this._stream.getTracks().forEach((t) => t.stop());

    // Flush the resampler tail before assembling the final PCM buffer.
    this._lastFeed = this._lastFeed.then(async () => {
      if (!this._resampler) return;
      const tail = this._resampler.flush();
      if (!tail.length) return;
      this._chunks.push(tail);
      this._total += tail.length;
      if (this._onChunk) await this._onChunk(tail);
    });

    this._lastFeed
      .then(() => {
        let length = this._total;
        if (this._resampler && this._contextRate) {
          const expected = Math.round(
            (this._sourceSamples * 16000) / this._contextRate
          );
          length = Math.min(length, expected);
        }
        const wav = new Float32Array(length);
        let offset = 0;
        for (const chunk of this._chunks) {
          if (offset >= length) break;
          const take = Math.min(chunk.length, length - offset);
          wav.set(chunk.subarray(0, take), offset);
          offset += take;
        }
        this._total = length;
        const resolve = this._resolve;
        this._cleanup();
        if (resolve) resolve({ wav, trueLen: length, seconds: length / 16000 });
      })
      .catch((err) => this._fail(err));
  }

  _fail(err) {
    const reject = this._reject;
    this._cleanup();
    if (reject) reject(err);
  }

  stop() {
    this._stopped = true;
    if (this._node && this._node.port) {
      this._node.port.postMessage("flush");
    } else if (this._resolve) {
      this._finish();
    }
  }

  _cleanup() {
    if (this._stream) this._stream.getTracks().forEach((t) => t.stop());
    if (this._ctx) this._ctx.close().catch(() => {});
    this._stream = null;
    this._source = null;
    this._node = null;
    this._ctx = null;
  }
}

export async function fileToPcm(file) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuffer = await ctx.decodeAudioData(await file.arrayBuffer());
  await ctx.close();

  const channels = [];
  for (let ch = 0; ch < audioBuffer.numberOfChannels; ch++) {
    channels.push(audioBuffer.getChannelData(ch));
  }
  const mono = new Float32Array(audioBuffer.length);
  for (const channel of channels) {
    for (let i = 0; i < channel.length; i++) {
      mono[i] += channel[i] / channels.length;
    }
  }
  const wav = await resampleTo16k(mono, audioBuffer.sampleRate);
  return {
    wav,
    trueLen: wav.length,
    seconds: audioBuffer.duration,
  };
}

async function resampleTo16k(pcm, srcRate) {
  if (srcRate === 16000) return pcm;
  const realLen = Math.round((pcm.length / srcRate) * 16000);
  const off = new OfflineAudioContext(1, Math.max(realLen, 1), 16000);
  const buf = off.createBuffer(1, pcm.length, srcRate);
  buf.copyToChannel(pcm, 0);
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0);
}

export function pcmToWavBlob(pcm, numSamples) {
  const n = Math.max(0, Math.min(numSamples, pcm.length));
  const buffer = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buffer);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}
