// LiteRT.js streaming inference.
//
// The exported models are full streaming models:
//   processor: raw PCM chunk -> mel frames
//   ASR:       mel chunk + caches -> phonemes logits + new caches
//
// The ASR model runs on 8 WASM threads and the processor on 1. Decoding is
// greedy CTC: argmax per frame, collapse repeats, drop blank/EOS.

const LITERT_VERSION = "2.6.0";
const CORE_URL = `https://cdn.jsdelivr.net/npm/@litertjs/core@${LITERT_VERSION}/+esm`;
// The threaded Emscripten runtime creates `new Worker(...)`, and browsers
// reject workers whose script is cross-origin. Keep the WASM runtime next to
// the app so the 8-thread path works. The files are from @litertjs/core
// 2.6.0 (keep this in sync with LITERT_VERSION).
const WASM_URL = new URL("./vendor/litert/", import.meta.url).href;

const HF_REPO = "obadx/muaalem-fastconformer-base-v1";
const PROCESSOR_FILE = "fastconformer_streaming_processor_f32.tflite";
const MODEL_FILE = "fastconformer_streaming_int8.tflite";
const MODEL_CACHE = "muaalem-streaming-int8-v1";

const SAMPLE_RATE = 16000;
const HOP = 160;
const FRONT_PAD = 120;
const PROCESSOR_CHUNK = 8560;
const PROCESSOR_OVERLAP = 240;
const PROCESSOR_SAMPLES = 8680;
const PROCESSOR_FRAMES = 55;
const DROP_START = 2;
const DROP_END = 1;
const FIRST_FRAMES = 49;
const CHUNK_FRAMES = 52;
const OVERLAP_FRAMES = 5;
const MODEL_FRAMES = 57;
const WARMUP_FRAMES = 8;
const ENCODER_FRAMES = 13;
const MODEL_THREADS = 4;
const PROCESSOR_THREADS = 1;

const LEVELS = [
  "ghonna", "hams_or_jahr", "istitala", "itbaq", "phonemes", "qalqla",
  "safeer", "shidda_or_rakhawa", "tafashie", "tafkheem_or_taqeeq", "tikraar",
];

let core = null;
let processor = null;
let model = null;
let vocab = null;
let phonemeIdToChar = null;
let cacheInputDetails = null;
let outputHeadCount = LEVELS.length;
let phonemeOutputIndex = LEVELS.indexOf("phonemes");
let threadsEnabled = false;
let runtimeInfo = null;
// ---------------------------------------------------------------- model cache
async function openOpfsDir() {
  if (!navigator.storage || !navigator.storage.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(MODEL_CACHE, { create: true });
  } catch {
    return null;
  }
}

async function opfsRead(dir, file) {
  try {
    const handle = await dir.getFileHandle(file);
    return new Uint8Array(await (await handle.getFile()).arrayBuffer());
  } catch {
    return null;
  }
}

async function opfsWrite(dir, file, bytes) {
  try {
    const handle = await dir.getFileHandle(file, { create: true });
    const writable = await handle.createWritable();
    await writable.write(bytes);
    await writable.close();
    return true;
  } catch (err) {
    console.warn("OPFS write failed:", err);
    return false;
  }
}

async function fetchModelBytes(file, onProgress, update) {
  const opfsDir = await openOpfsDir();
  if (opfsDir) {
    const cached = await opfsRead(opfsDir, file);
    if (cached) {
      if (update) update("model.cached", { file });
      return cached;
    }
  }

  const url = `https://huggingface.co/${HF_REPO}/resolve/main/${file}`;
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`تنزيل ${file}: HTTP ${resp.status}`);
  }
  const total = Number(resp.headers.get("content-length") || 0);
  const reader = resp.body.getReader();
  let bytes;
  if (total > 0) {
    // Pre-allocate a single buffer when Content-Length is known to avoid a
    // 2x peak RAM spike on mobile browsers (e.g. iOS Safari).
    bytes = new Uint8Array(total);
    let offset = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.length > bytes.length) {
        const grown = new Uint8Array(Math.max(bytes.length * 2, offset + value.length));
        grown.set(bytes.subarray(0, offset));
        bytes = grown;
      }
      bytes.set(value, offset);
      offset += value.length;
      if (onProgress) onProgress(offset, total);
    }
    if (offset !== bytes.length) bytes = bytes.subarray(0, offset);
  } else {
    const chunks = [];
    let got = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      if (onProgress) onProgress(got, total);
    }
    bytes = new Uint8Array(got);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
  }
  if (opfsDir) await opfsWrite(opfsDir, file, bytes);
  return bytes;
}

export async function getModelCacheInfo() {
  try {
    const dir = await openOpfsDir();
    if (!dir) return { entries: 0, bytes: 0 };
    let entries = 0;
    let bytes = 0;
    for await (const [, handle] of dir.entries()) {
      if (handle.kind !== "file") continue;
      entries++;
      bytes += (await handle.getFile()).size;
    }
    return { entries, bytes };
  } catch {
    return { entries: 0, bytes: 0 };
  }
}

export async function clearModelCache() {
  try {
    if (navigator.storage && navigator.storage.getDirectory) {
      const root = await navigator.storage.getDirectory();
      await root.removeEntry(MODEL_CACHE, { recursive: true });
      return true;
    }
  } catch {
    /* absent */
  }
  return false;
}

// ---------------------------------------------------------------- runtime
async function loadRuntime(update) {
  if (core) return runtimeInfo;
  update("model.runtime");
  core = await import(CORE_URL);

  runtimeInfo = {
    crossOriginIsolated: !!self.crossOriginIsolated,
    sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
    threadsFeature: false,
    relaxedSimdFeature: false,
    hardwareConcurrency:
      typeof navigator !== "undefined" ? navigator.hardwareConcurrency || null : null,
    serviceWorkerControlled: !!(
      navigator.serviceWorker && navigator.serviceWorker.controller
    ),
    threadedRuntime: false,
    threadsEnabled: false,
    threadReason: "unknown",
  };

  threadsEnabled = false;
  if (!runtimeInfo.crossOriginIsolated) {
    runtimeInfo.threadReason = "not-cross-origin-isolated";
  } else if (!runtimeInfo.sharedArrayBuffer) {
    runtimeInfo.threadReason = "shared-array-buffer-unavailable";
  } else {
    try {
      runtimeInfo.threadsFeature = core.supportsFeature
        ? await core.supportsFeature("threads")
        : false;
      if (!runtimeInfo.threadsFeature) {
        runtimeInfo.threadReason = "threads-unsupported";
      } else {
        runtimeInfo.relaxedSimdFeature = core.supportsFeature
          ? await core.supportsFeature("relaxedSimd")
          : false;
        if (!runtimeInfo.relaxedSimdFeature) {
          runtimeInfo.threadReason = "relaxed-simd-unsupported";
        } else {
          threadsEnabled = true;
          runtimeInfo.threadReason = "ok";
        }
      }
    } catch (err) {
      runtimeInfo.threadReason = "feature-check-failed";
      console.warn("LiteRT thread feature check failed:", err);
    }
  }

  if (threadsEnabled) {
    try {
      await core.loadLiteRt(WASM_URL, { threads: true });
      runtimeInfo.threadedRuntime = true;
    } catch (err) {
      console.warn("Threaded LiteRT WASM failed; falling back:", err);
      threadsEnabled = false;
      runtimeInfo.threadReason = "threaded-runtime-failed";
    }
  }
  if (!threadsEnabled) {
    await core.loadLiteRt(WASM_URL, { threads: false });
  }
  runtimeInfo.threadsEnabled = threadsEnabled;
  return runtimeInfo;
}

function zerosFor(detail) {
  const size = detail.shape.reduce((a, b) => a * b, 1);
  return detail.dtype === "int32"
    ? new Int32Array(size)
    : new Float32Array(size);
}

function newCacheTensors(details) {
  return details.map(
    (detail) => new core.Tensor(zerosFor(detail), Array.from(detail.shape))
  );
}

export async function initModel(update, progress) {
  const runtime = await loadRuntime(update);

  // Fetch processor, encoder, and vocab concurrently instead of serially.
  update("model.modelDownload");
  const [procBytes, modelBytes, vocabResp] = await Promise.all([
    fetchModelBytes(PROCESSOR_FILE, null, update),
    fetchModelBytes(MODEL_FILE, progress, update),
    fetch("data/vocab.json"),
  ]);
  vocab = await vocabResp.json();
  phonemeIdToChar = buildIdToCharArray(vocab.phonemes);

  update("model.processorCompile");
  processor = await core.loadAndCompile(procBytes, {
    accelerator: "wasm",
    cpuOptions: { numThreads: PROCESSOR_THREADS },
  });

  const requestedThreads = threadsEnabled ? MODEL_THREADS : 1;
  update("model.modelCompile", { threads: requestedThreads });
  try {
    model = await core.loadAndCompile(modelBytes, {
      accelerator: "wasm",
      cpuOptions: { numThreads: requestedThreads },
    });
  } catch (err) {
    if (requestedThreads <= 1) throw err;
    console.warn(
      `Model compile with ${requestedThreads} threads failed; retrying single-thread:`,
      err
    );
    threadsEnabled = false;
    runtimeInfo.threadsEnabled = false;
    runtimeInfo.threadReason = "model-compile-failed";
    update("model.modelCompile", { threads: 1 });
    model = await core.loadAndCompile(modelBytes, {
      accelerator: "wasm",
      cpuOptions: { numThreads: 1 },
    });
  }

  const details = model.getInputDetails();
  if (details.length < 4) {
    throw new Error(`عدد مدخلات النموذج غير متوقع: ${details.length}`);
  }
  cacheInputDetails = details.slice(1);
  const outDetails = model.getOutputDetails ? model.getOutputDetails() : null;
  const cacheCount = cacheInputDetails.length;
  if (outDetails && outDetails.length === cacheCount + 2) {
    // Pruned 1-head model: [phonemes, encoded_length, ...caches]
    outputHeadCount = 1;
    phonemeOutputIndex = 0;
  } else {
    // Original 11-head model: [11 heads..., encoded_length, ...caches]
    outputHeadCount = LEVELS.length;
    phonemeOutputIndex = LEVELS.indexOf("phonemes");
  }

  update("model.ready");
  return {
    threads: threadsEnabled,
    modelThreads: threadsEnabled ? MODEL_THREADS : 1,
    processorThreads: PROCESSOR_THREADS,
    threadReason: runtimeInfo.threadReason,
    checks: runtime,
  };
}

export function levels() {
  return LEVELS;
}

function buildIdToCharArray(phonemeVocab) {
  let maxId = 0;
  for (const i of Object.values(phonemeVocab)) {
    if (i > maxId) maxId = i;
  }
  const arr = new Array(maxId + 1).fill("");
  for (const [ch, i] of Object.entries(phonemeVocab)) arr[i] = ch;
  return arr;
}

function decodeIds(ids) {
  const id2char = phonemeIdToChar || buildIdToCharArray(vocab.phonemes);
  let prev = -1;
  const chars = [];
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (id !== prev && id !== 0 && id !== 1) chars.push(id2char[id] || "");
    prev = id;
  }
  return chars.join("");
}

function preEncodeLength(frames) {
  return Math.floor((Math.floor(frames / 2) + 1) / 2) + 1;
}

// ---------------------------------------------------------------- recognizer
export class StreamingRecognizer {
  constructor({ onPhonemes, onStatus } = {}) {
    this.onPhonemes = onPhonemes || (() => {});
    this.onStatus = onStatus || (() => {});
    this._queue = Promise.resolve();
    this.reset();
  }

  reset() {
    this._deleteCaches();
    this.audio = new Float32Array(SAMPLE_RATE * 60);
    this.audioLength = 0;
    this.processedChunks = 0;
    // Flat row-major [frame][80] buffer avoids 52 small Float32Array allocations per chunk.
    this._melCap = 4096;
    this._melBuf = new Float32Array(this._melCap * 80);
    this._melCount = 0;
    this._procInput = new Float32Array(PROCESSOR_SAMPLES);
    this._procLen = new Int32Array([PROCESSOR_SAMPLES]);
    this._melInput = new Float32Array(80 * MODEL_FRAMES);
    this.nextModelStep = 0;
    this.frameIds = [];
    this._prevCtcId = -1;
    this._decodedChars = [];
    this.finalized = false;
    this.caches = newCacheTensors(cacheInputDetails);
    this.onPhonemes("");
  }

  _deleteCaches() {
    if (this.caches) {
      for (const tensor of this.caches) tensor.delete();
      this.caches = null;
    }
  }

  _append(samples) {
    const need = this.audioLength + samples.length;
    if (need > this.audio.length) {
      let capacity = this.audio.length;
      while (capacity < need) capacity *= 2;
      const grown = new Float32Array(capacity);
      grown.set(this.audio.subarray(0, this.audioLength));
      this.audio = grown;
    }
    this.audio.set(samples, this.audioLength);
    this.audioLength = need;
  }

  feed(samples) {
    this._queue = this._queue.then(() => this._feed(samples));
    return this._queue;
  }

  flush() {
    this._queue = this._queue.then(() => this._flush());
    return this._queue;
  }

  async _feed(samples) {
    if (this.finalized) return;
    this._append(samples);
    while (this._canProcessChunk(false)) {
      await this._processNextChunk(false);
    }
    while (this._canRunStep(false)) {
      await this._runNextStep(false);
    }
  }

  async _flush() {
    if (this.finalized) return this._result();
    const numIter = Math.max(
      1,
      Math.floor(
        (this.audioLength - PROCESSOR_CHUNK) /
          (PROCESSOR_CHUNK - PROCESSOR_OVERLAP)
      ) + 2
    );
    while (this.processedChunks < numIter) {
      await this._processNextChunk(true);
    }

    const totalFrames =
      Math.floor((this.audioLength + FRONT_PAD) / HOP) + 1;
    if (this._melCount > totalFrames) {
      this._melCount = totalFrames;
    }
    while (this._canRunStep(true)) {
      await this._runNextStep(true);
    }

    const valid = Math.min(
      this.frameIds.length,
      preEncodeLength(totalFrames)
    );
    this.frameIds = this.frameIds.slice(0, valid);
    this.finalized = true;
    this._deleteCaches();
    return this._result();
  }

  _result() {
    return {
      phonemesText: decodeIds(this.frameIds),
      nValid: this.frameIds.length,
      frameIds: this.frameIds.slice(),
      wav: this.audio.slice(0, this.audioLength),
      trueLen: this.audioLength,
      seconds: this.audioLength / SAMPLE_RATE,
    };
  }

  _canProcessChunk(isLast) {
    const start = this.processedChunks * (PROCESSOR_CHUNK - PROCESSOR_OVERLAP);
    if (isLast) return start < this.audioLength;
    // Keep at least one future sample so a live chunk is never mistaken for
    // the final chunk (the final chunk keeps one extra frame).
    return this.audioLength > start + PROCESSOR_CHUNK;
  }

  _ensureMelCapacity(needFrames) {
    if (needFrames <= this._melCap) return;
    let cap = this._melCap;
    while (cap < needFrames) cap *= 2;
    const grown = new Float32Array(cap * 80);
    grown.set(this._melBuf.subarray(0, this._melCount * 80));
    this._melBuf = grown;
    this._melCap = cap;
  }

  async _processNextChunk(isLast) {
    const chunkIndex = this.processedChunks;
    const start = chunkIndex * (PROCESSOR_CHUNK - PROCESSOR_OVERLAP);
    const available = Math.min(PROCESSOR_CHUNK, Math.max(0, this.audioLength - start));
    const input = this._procInput;
    input.fill(0, 0, FRONT_PAD);
    if (available > 0) {
      input.set(this.audio.subarray(start, start + available), FRONT_PAD);
    }
    if (available < PROCESSOR_CHUNK) {
      input.fill(0, FRONT_PAD + available, PROCESSOR_SAMPLES);
    }

    const audioT = new core.Tensor(input, [1, PROCESSOR_SAMPLES]);
    const lenT = new core.Tensor(this._procLen, [1]);
    let outs;
    try {
      outs = await processor.run([audioT, lenT]);
    } finally {
      audioT.delete();
      lenT.delete();
    }

    const mel = outs[0];
    const melLen = outs[1];
    const data = await mel.data();
    const isFirst = chunkIndex === 0;
    const isFinal = isLast && start + PROCESSOR_CHUNK >= this.audioLength;
    const keepStart = isFirst ? 0 : DROP_START;
    const keepEnd = isFirst
      ? PROCESSOR_FRAMES - DROP_END
      : isFinal
      ? PROCESSOR_FRAMES
      : PROCESSOR_FRAMES - DROP_END;

    const addFrames = Math.max(0, keepEnd - keepStart);
    this._ensureMelCapacity(this._melCount + addFrames);
    const melBuf = this._melBuf;
    for (let t = keepStart; t < keepEnd; t++) {
      const dstBase = this._melCount * 80;
      for (let b = 0; b < 80; b++) {
        melBuf[dstBase + b] = data[b * PROCESSOR_FRAMES + t];
      }
      this._melCount++;
    }

    mel.delete();
    melLen.delete();
    this.processedChunks++;
  }

  _canRunStep(isLast) {
    const offset =
      this.nextModelStep === 0
        ? 0
        : FIRST_FRAMES - OVERLAP_FRAMES + CHUNK_FRAMES * (this.nextModelStep - 1);
    if (isLast) return offset < this._melCount;
    const needed = this.nextModelStep === 0 ? FIRST_FRAMES : MODEL_FRAMES;
    return offset + needed <= this._melCount;
  }

  async _runNextStep() {
    const step = this.nextModelStep;
    const offset =
      step === 0
        ? 0
        : FIRST_FRAMES - OVERLAP_FRAMES + CHUNK_FRAMES * (step - 1);
    const warmup = step === 0 ? WARMUP_FRAMES : 0;
    const mel = this._melInput;
    mel.fill(0);
    const melBuf = this._melBuf;
    for (let t = warmup; t < MODEL_FRAMES; t++) {
      const frameIndex = offset + (t - warmup);
      if (frameIndex >= this._melCount) break;
      const srcBase = frameIndex * 80;
      for (let b = 0; b < 80; b++) {
        mel[b * MODEL_FRAMES + t] = melBuf[srcBase + b];
      }
    }

    const melT = new core.Tensor(mel, [1, 80, MODEL_FRAMES]);
    const oldCaches = this.caches;
    let outs;
    try {
      outs = await model.run([melT, ...oldCaches]);
    } finally {
      melT.delete();
      for (const c of oldCaches) c.delete();
    }

    const logits = outs[phonemeOutputIndex];
    const logitsData = await logits.data();
    const vocabSize = logits.shape[2];
    const id2char = phonemeIdToChar || buildIdToCharArray(vocab.phonemes);
    for (let t = 0; t < ENCODER_FRAMES; t++) {
      const base = t * vocabSize;
      let best = 0;
      let bestVal = logitsData[base];
      for (let v = 1; v < vocabSize; v++) {
        const val = logitsData[base + v];
        if (val > bestVal) {
          bestVal = val;
          best = v;
        }
      }
      this.frameIds.push(best);
      if (best !== this._prevCtcId && best !== 0 && best !== 1) {
        this._decodedChars.push(id2char[best] || "");
      }
      this._prevCtcId = best;
    }
    for (let i = 0; i < outputHeadCount; i++) outs[i].delete();
    outs[outputHeadCount].delete();
    this.caches = outs.slice(
      outputHeadCount + 1,
      outputHeadCount + 1 + cacheInputDetails.length
    );
    this.nextModelStep++;
    this.onPhonemes(this._decodedChars.join(""));
  }
}

export function createRecognizer(handlers) {
  return new StreamingRecognizer(handlers);
}

export async function transcribeFile(wav, onPhonemes, update) {
  if (!model || !processor) throw new Error("Model is not loaded");
  const recognizer = new StreamingRecognizer({ onPhonemes });
  await recognizer.feed(wav);
  const result = await recognizer.flush();
  return result;
}
