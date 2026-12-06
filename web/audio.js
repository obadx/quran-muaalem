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

export class MicRecorder {
  async start(onReady, onChunk) {
    this._onChunk = onChunk;
    this._chunks = [];
    this._total = 0;
    this._lastFeed = Promise.resolve();
    this._finishing = false;
    this._stopped = false;

    let stream;
    try {
      stream = await withTimeout(
        navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
            latency: 0,
          },
        }),
        30000,
        "getUserMedia"
      );
      this._stream = stream;
      this._ctx = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: 16000,
        latencyHint: "interactive",
      });
      const done = new Promise((resolve, reject) => {
        this._resolve = resolve;
        this._reject = reject;
      });
      if (this._stopped) {
        this._finish();
        return done;
      }
      await this._ctx.resume().catch(() => {});
      if (this._finishing) return done;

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

      if (onReady) onReady(analyser, this._ctx.sampleRate);
      if (this._stopped) this._finish();
      return done;
    } catch (err) {
      this._cleanup();
      throw err;
    }
  }

  _accept(pcm) {
    const rate = this._ctx ? this._ctx.sampleRate : 16000;
    this._lastFeed = this._lastFeed
      .then(async () => {
        let out = pcm;
        if (rate !== 16000) out = await resampleTo16k(pcm, rate);
        this._chunks.push(out);
        this._total += out.length;
        if (this._onChunk) await this._onChunk(out);
      })
      .catch((err) => this._fail(err));
  }

  _finish() {
    if (this._finishing) return;
    this._finishing = true;
    if (this._stream) this._stream.getTracks().forEach((t) => t.stop());
    this._lastFeed
      .then(() => {
        const wav = new Float32Array(this._total);
        let offset = 0;
        for (const chunk of this._chunks) {
          wav.set(chunk, offset);
          offset += chunk.length;
        }
        const resolve = this._resolve;
        this._cleanup();
        if (resolve) resolve({ wav, trueLen: this._total, seconds: this._total / 16000 });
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
