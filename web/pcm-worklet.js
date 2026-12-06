// AudioWorklet: raw Float32 PCM from the mic.
// Posts ~100 ms chunks while recording, then the remaining samples on flush.
const CHUNK_SAMPLES = 1600; // 100 ms @ 16 kHz

class RawCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buffer = new Float32Array(CHUNK_SAMPLES);
    this._filled = 0;
    this.port.onmessage = (event) => {
      if (event.data === "flush") {
        if (this._filled) {
          const out = this._buffer.slice(0, this._filled);
          this._filled = 0;
          this.port.postMessage(
            { type: "chunk", buffer: out.buffer },
            [out.buffer]
          );
        }
        this.port.postMessage({ type: "flush" });
      }
    };
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel || !channel.length) return true;

    let offset = 0;
    while (offset < channel.length) {
      const room = CHUNK_SAMPLES - this._filled;
      const take = Math.min(room, channel.length - offset);
      this._buffer.set(
        channel.subarray(offset, offset + take),
        this._filled
      );
      this._filled += take;
      offset += take;
      if (this._filled === CHUNK_SAMPLES) {
        const out = this._buffer.slice();
        this._filled = 0;
        this.port.postMessage(
          { type: "chunk", buffer: out.buffer },
          [out.buffer]
        );
      }
    }
    return true;
  }
}

registerProcessor("raw-capture", RawCaptureProcessor);
