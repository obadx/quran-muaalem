import {
  initModel,
  createRecognizer,
  getModelCacheInfo,
  clearModelCache,
} from "./inference.js";
import {
  initQuran,
  quranSearch,
  quranExplain,
  quranMoshafSchema,
  quranMoshafDefaults,
  QURAN_TRANSCRIPT_VERSION,
} from "./quran.js";
import { MicRecorder, fileToPcm, pcmToWavBlob } from "./audio.js";
import {
  getLang,
  initI18n,
  setLang,
  t,
  suraNameEn,
} from "./i18n.js";

initI18n();

const $ = (id) => document.getElementById(id);
const SETTINGS_KEY = "moshaf_settings";
const ERROR_TYPE_KEYS = {
  normal: "error.type.normal",
  tajweed: "error.type.tajweed",
  tashkeel: "error.type.tashkeel",
};
const SPEECH_TYPE_KEYS = {
  replace: "error.op.replace",
  delete: "error.op.delete",
  insert: "error.op.insert",
};
const TASHKEEL_KEYS = {
  fatha: "error.tashkeel.fatha",
  dama: "error.tashkeel.dama",
  kasra: "error.tashkeel.kasra",
  skoon: "error.tashkeel.skoon",
};
const BASIC_FIELDS = [
  "rewaya",
  "recitation_speed",
  "madd_monfasel_len",
  "madd_mottasel_len",
  "madd_mottasel_waqf",
  "madd_aared_len",
  "madd_alleen_len",
  "tasheel_or_madd",
  "meem_mokhfah",
  "ghonna_lam_and_raa",
];

const state = {
  modelReady: false,
  quranReady: false,
  recording: false,
  searching: false,
  loading: false,
  processing: false,
  fileBusy: false,
  modelInfo: null,
  recorder: null,
  recorderPromise: null,
  recognizer: null,
  audio: null,
  phonemesText: "",
  results: [],
  selected: 0,
  explanation: null,
  activeErrorIndex: null,
  status: {},
  diagnostics: {},
  moshafSchema: null,
  moshafSchemaError: false,
  moshafDefaults: {},
  raf: null,
  playbackUrl: null,
};

const enumLabel = (keys, value) => (keys[value] ? t(keys[value]) : value);

const setDisabled = (id, value) => {
  const el = $(id);
  if (el) el.disabled = value;
};

function setStatus(id, key, params = {}) {
  state.status[id] = key ? { key, params } : null;
  renderStatus(id);
}

function clearStatus(id) {
  state.status[id] = null;
  renderStatus(id);
}

function renderStatus(id) {
  const el = $(id);
  if (!el) return;
  const entry = state.status[id];
  el.textContent = entry ? t(entry.key, entry.params) : "";
}

function renderAllStatuses() {
  for (const id of Object.keys(state.status)) renderStatus(id);
}

function renderDiagnostics() {
  const el = $("diagOutput");
  if (!el) return;
  el.textContent = JSON.stringify(state.diagnostics, null, 2);
}

function updateDiagnostics(patch) {
  for (const [key, value] of Object.entries(patch)) {
    if (
      value &&
      typeof value === "object" &&
      !Array.isArray(value) &&
      state.diagnostics[key] &&
      typeof state.diagnostics[key] === "object" &&
      !Array.isArray(state.diagnostics[key])
    ) {
      state.diagnostics[key] = { ...state.diagnostics[key], ...value };
    } else {
      state.diagnostics[key] = value;
    }
  }
  window.__muaalemDiag = state.diagnostics;
  renderDiagnostics();
}

async function environmentDiagnostics() {
  let serviceWorker = { controlled: false, scope: null };
  if (navigator.serviceWorker) {
    try {
      const registration = await navigator.serviceWorker.getRegistration();
      serviceWorker = {
        controlled: !!navigator.serviceWorker.controller,
        scope: registration ? registration.scope : null,
      };
    } catch {
      /* ignore */
    }
  }
  return {
    userAgent: navigator.userAgent,
    language: navigator.language,
    secureContext: window.isSecureContext,
    crossOriginIsolated: !!window.crossOriginIsolated,
    sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
    hardwareConcurrency: navigator.hardwareConcurrency || null,
    serviceWorker,
  };
}

$("copyDiagBtn").addEventListener("click", async () => {
  const text = JSON.stringify(state.diagnostics, null, 2);
  try {
    await navigator.clipboard.writeText(text);
    setStatus("liveStatus", "diag.copied");
  } catch (err) {
    console.warn("clipboard copy failed:", err);
    const pre = $("diagOutput");
    if (pre) {
      const range = document.createRange();
      range.selectNodeContents(pre);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    }
  }
});

function downloadProgress(got, total) {
  const el = $("dlProgress");
  el.hidden = false;
  el.value = total ? Math.round((got / total) * 100) : 0;
}

function enableMic() {
  const ready = state.modelReady && state.quranReady;
  const busy = state.loading || state.processing || state.fileBusy;
  setDisabled("micBtn", !ready || state.recording || busy);
  setDisabled("stopBtn", !state.recording);
  $("stopBtn").hidden = !state.recording;
}

function setLivePhonemes(text) {
  state.phonemesText = text || "";
  $("livePhonemes").textContent = state.phonemesText;
}

function isMicAllowed() {
  return (
    window.isSecureContext ||
    ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)
  );
}

function updateLangToggle() {
  const button = $("langToggle");
  if (!button) return;
  const arabic = getLang() === "ar";
  button.textContent = arabic ? t("lang.english") : t("lang.arabic");
  button.setAttribute(
    "aria-label",
    t(arabic ? "lang.switchToEnglish" : "lang.switchToArabic")
  );
}

function renderWarnings() {
  const msgs = [];
  if (!isMicAllowed()) {
    msgs.push(t("warn.micSecure"));
  }
  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  if (mobile || (navigator.deviceMemory && navigator.deviceMemory < 4)) {
    msgs.push(t("warn.mobileMemory"));
  }
  const el = $("mobileWarn");
  if (msgs.length) {
    el.hidden = false;
    el.textContent = msgs.join(" — ");
  } else {
    el.hidden = true;
    el.textContent = "";
  }
}

// ------------------------------------------------------------- model cache
async function updateCacheInfo() {
  const info = await getModelCacheInfo();
  const el = $("cacheInfo");
  if (!el) return;
  if (info.entries) {
    el.textContent = t("settings.cacheInfo", {
      n: info.entries,
      mb: (info.bytes / 1e6).toFixed(0),
    });
    $("clearCacheBtn").hidden = false;
  } else {
    el.textContent = t("settings.noCache");
    $("clearCacheBtn").hidden = true;
  }
}

$("clearCacheBtn").addEventListener("click", async () => {
  await clearModelCache();
  await updateCacheInfo();
  setStatus("liveStatus", "settings.cleared");
});

// ------------------------------------------------------------- settings form
async function loadMoshafSchema() {
  $("moshafForm").textContent = t("settings.loading");
  try {
    const resp = await fetch("data/moshaf_schema.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.moshafSchema = data.schema;
    state.moshafDefaults = data.defaults || {};
    state.moshafSchemaError = false;
    buildMoshafForm();
  } catch (err) {
    console.warn("moshaf schema unavailable:", err);
    state.moshafSchemaError = true;
    $("moshafForm").textContent = t("settings.schemaError");
  }
}

function fieldChoices(prop) {
  if (prop.enum) return { values: prop.enum, nullable: false };
  if (Array.isArray(prop.anyOf)) {
    const values = [];
    let nullable = false;
    for (const alt of prop.anyOf) {
      if (alt.type === "null") nullable = true;
      else if (alt.enum) values.push(...alt.enum);
      else if (alt.const !== undefined) values.push(alt.const);
    }
    if (values.length) return { values, nullable };
  }
  if (prop.const !== undefined) return { values: [prop.const], nullable: false };
  return null;
}

function saveMoshafForm() {
  const values = {};
  document.querySelectorAll("#moshafForm [data-field]").forEach((el) => {
    let v = el.value;
    if (v === "__null__") {
      values[el.dataset.field] = null;
      return;
    }
    if (/^-?\d+$/.test(v)) v = Number(v);
    values[el.dataset.field] = v;
  });
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(values));
}

function getMoshafSettings() {
  try {
    return JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
  } catch {
    return {};
  }
}

function makeMoshafGroup(props, keys, title) {
  const group = document.createElement("div");
  group.className = "moshaf-group";
  if (title) {
    const h = document.createElement("div");
    h.className = "moshaf-group-title";
    h.textContent = title;
    group.appendChild(h);
  }
  const saved = getMoshafSettings();
  const arabic = getLang() === "ar";
  for (const key of keys) {
    const prop = props[key];
    if (!prop) continue;
    const row = document.createElement("label");
    row.className = "moshaf-row";
    const name = document.createElement("span");
    name.className = "moshaf-name";
    name.textContent = arabic
      ? prop.field_arabic_name || prop.title || key
      : prop.title || prop.field_arabic_name || key;
    if (prop.description) name.title = prop.description;
    row.appendChild(name);

    const choices = fieldChoices(prop);
    let input;
    if (choices) {
      input = document.createElement("select");
      if (choices.nullable) {
        const opt = document.createElement("option");
        opt.value = "__null__";
        opt.textContent = t("settings.auto");
        input.appendChild(opt);
      }
      for (const value of choices.values) {
        const opt = document.createElement("option");
        opt.value = String(value);
        opt.textContent = String(value);
        input.appendChild(opt);
      }
      const current =
        key in saved
          ? saved[key]
          : prop.default !== undefined
          ? prop.default
          : state.moshafDefaults[key];
      input.value =
        current === null || current === undefined ? "__null__" : String(current);
      if (input.value === "") {
        const opt = document.createElement("option");
        opt.value = String(prop.default);
        opt.textContent = String(prop.default);
        input.insertBefore(opt, input.firstChild);
        input.value = String(prop.default);
      }
    } else {
      input = document.createElement("input");
      input.type = "text";
      const current =
        key in saved
          ? saved[key]
          : prop.default !== undefined
          ? prop.default
          : state.moshafDefaults[key];
      input.value = current === undefined || current === null ? "" : String(current);
    }
    input.dataset.field = key;
    input.className = "moshaf-input";
    input.addEventListener("change", saveMoshafForm);
    row.appendChild(input);
    group.appendChild(row);
  }
  return group;
}

function buildMoshafForm() {
  const schema = state.moshafSchema;
  const form = $("moshafForm");
  if (!schema) {
    form.textContent = t(state.moshafSchemaError ? "settings.schemaError" : "settings.loading");
    return;
  }
  const props = schema.properties || {};
  form.replaceChildren();
  form.appendChild(makeMoshafGroup(props, BASIC_FIELDS, t("settings.basic")));
  const advancedKeys = Object.keys(props).filter((k) => !BASIC_FIELDS.includes(k));
  if (advancedKeys.length) {
    const details = document.createElement("details");
    details.className = "moshaf-advanced";
    const summary = document.createElement("summary");
    summary.textContent = t("settings.advanced", { n: advancedKeys.length });
    details.appendChild(summary);
    details.appendChild(makeMoshafGroup(props, advancedKeys, ""));
    form.appendChild(details);
  }
}

$("resetMoshafBtn").addEventListener("click", () => {
  localStorage.removeItem(SETTINGS_KEY);
  buildMoshafForm();
});

$("errRatio").addEventListener("input", () => {
  $("errRatioVal").textContent = Number($("errRatio").value).toFixed(2);
});

// ------------------------------------------------------------- model loading
async function boot() {
  state.loading = true;
  setStatus("modelStatus", "status.model.loading");
  setStatus("quranStatus", "status.quran.loading");
  enableMic();
  updateDiagnostics({ environment: await environmentDiagnostics() });

  const modelPromise = initModel(
    (key, params) => setStatus("modelStatus", key, params),
    downloadProgress
  )
    .then((info) => {
      state.modelReady = true;
      state.modelInfo = info;
      if (info.threads) {
        setStatus("modelStatus", "model.readyInfo", {
          threads: info.modelThreads,
          processorThreads: info.processorThreads,
        });
      } else {
        setStatus("modelStatus", "model.readyInfoLow", {
          reason: info.threadReason,
        });
        setStatus("liveStatus", "model.singleThread");
      }
      $("dlProgress").hidden = true;
      updateDiagnostics({
        model: {
          ...info.checks,
          threads: info.threads,
          modelThreads: info.modelThreads,
          processorThreads: info.processorThreads,
          threadReason: info.threadReason,
        },
      });
    })
    .catch((err) => {
      console.error(err);
      setStatus("modelStatus", "model.failed", { message: String(err) });
      updateDiagnostics({ model: { error: String(err) } });
    });

  const quranPromise = initQuran((key, params) =>
    setStatus("quranStatus", key, params)
  )
    .then(() => {
      state.quranReady = true;
      setStatus("quranStatus", "quran.readyInfo", {
        version: QURAN_TRANSCRIPT_VERSION,
      });
      if (!state.moshafSchema) {
        state.moshafSchema = quranMoshafSchema();
        state.moshafDefaults = quranMoshafDefaults();
        state.moshafSchemaError = false;
        buildMoshafForm();
      }
    })
    .catch((err) => {
      console.error(err);
      setStatus("quranStatus", "quran.failed", { message: String(err) });
    });

  await Promise.allSettled([modelPromise, quranPromise]);
  state.loading = false;
  if (navigator.storage && navigator.storage.persist) {
    navigator.storage.persist().catch(() => {});
  }
  await updateCacheInfo();
  enableMic();
}

// ------------------------------------------------------------- live waveform
function startWave(analyser) {
  const canvas = $("liveWave");
  canvas.hidden = false;
  const ctx = canvas.getContext("2d");
  const data = new Uint8Array(analyser.fftSize);
  const draw = () => {
    if (!state.recording) return;
    analyser.getByteTimeDomainData(data);
    const w = canvas.clientWidth || 600;
    const h = canvas.clientHeight || 80;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "#0f766e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    const step = w / data.length;
    let peak = 0;
    for (let i = 0; i < data.length; i++) {
      const v = (data[i] - 128) / 128;
      const x = i * step;
      const y = h / 2 + v * (h / 2 - 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      peak = Math.max(peak, Math.abs(v));
    }
    ctx.stroke();
    if (state.recording) {
      setStatus("liveStatus", "live.listening", {
        level: (peak * 100).toFixed(0),
      });
    } else {
      clearStatus("liveStatus");
    }
    state.raf = requestAnimationFrame(draw);
  };
  state.raf = requestAnimationFrame(draw);
}

function stopWave() {
  if (state.raf) cancelAnimationFrame(state.raf);
  state.raf = null;
  $("liveWave").hidden = true;
}

function renderPlayback(audio) {
  const el = $("playback");
  if (state.playbackUrl) URL.revokeObjectURL(state.playbackUrl);
  state.playbackUrl = URL.createObjectURL(pcmToWavBlob(audio.wav, audio.trueLen));
  el.src = state.playbackUrl;
  el.hidden = false;
}

// ------------------------------------------------------------- recording
async function startRecording() {
  if (
    state.recording ||
    state.processing ||
    state.fileBusy ||
    !state.modelReady ||
    !state.quranReady
  ) {
    return;
  }
  if (!isMicAllowed()) {
    setStatus("liveStatus", "live.secureContext");
    return;
  }
  state.recording = true;
  state.results = [];
  state.selected = 0;
  state.explanation = null;
  state.activeErrorIndex = null;
  $("resultSection").hidden = true;
  $("othersSection").hidden = true;
  clearStatus("searchStatus");
  setLivePhonemes("");
  setStatus("liveStatus", "live.openMic");
  enableMic();

  state.recognizer = createRecognizer({
    onPhonemes: (text) => setLivePhonemes(text),
  });
  state.recorder = new MicRecorder();
  state.recorderPromise = state.recorder
    .start(
      (analyser, sampleRate, audioDiag) => {
        updateDiagnostics({
          audio: {
            ...audioDiag,
            requestedSampleRate: 16000,
            resultSampleRate: sampleRate,
          },
        });
        startWave(analyser);
      },
      (chunk) => state.recognizer.feed(chunk)
    )
    .catch((err) => {
      console.error(err);
      state.recording = false;
      state.recognizer = null;
      $("micBtn").classList.remove("recording");
      stopWave();
      setStatus("liveStatus", "live.micError", { message: String(err) });
      updateDiagnostics({ audio: { error: String(err) } });
      enableMic();
      return null;
    });
  $("micBtn").classList.add("recording");
}

async function stopRecording() {
  if (!state.recording) return;
  state.recording = false;
  state.processing = true;
  $("micBtn").classList.remove("recording");
  enableMic();
  setStatus("liveStatus", "live.finishing");
  stopWave();
  if (state.recorder) state.recorder.stop();

  try {
    await state.recorderPromise;
    const result = await state.recognizer.flush();
    state.audio = result;
    renderPlayback(result);
    setLivePhonemes(result.phonemesText);
    setStatus("liveStatus", "live.done");
    await runSearch(result.phonemesText);
  } catch (err) {
    console.error(err);
    setStatus("liveStatus", "live.processingError", {
      message: String(err),
    });
  } finally {
    if (state.recorder) {
      updateDiagnostics({ audio: state.recorder.diagnostics() });
    }
    state.recorder = null;
    state.recorderPromise = null;
    state.recognizer = null;
    state.processing = false;
    enableMic();
  }
}

$("micBtn").addEventListener("click", startRecording);
$("stopBtn").addEventListener("click", stopRecording);

$("fileInput").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file || state.recording || state.processing || state.fileBusy) return;
  state.fileBusy = true;
  enableMic();
  try {
    state.results = [];
    state.selected = 0;
    state.explanation = null;
    state.activeErrorIndex = null;
    $("resultSection").hidden = true;
    $("othersSection").hidden = true;
    clearStatus("searchStatus");
    setLivePhonemes("");
    setStatus("liveStatus", "live.fileDecode");
    const audio = await fileToPcm(file);
    state.audio = { ...audio, trueLen: audio.wav.length };
    updateDiagnostics({
      audio: {
        source: "file",
        requestedSampleRate: 16000,
        outputSampleRate: 16000,
        outputSamples: audio.wav.length,
        seconds: audio.seconds,
      },
    });
    renderPlayback(state.audio);
    setStatus("liveStatus", "live.fileRecognizing");
    state.recognizer = createRecognizer({
      onPhonemes: setLivePhonemes,
    });
    const chunk = 1600;
    for (let offset = 0; offset < audio.wav.length; offset += chunk) {
      await state.recognizer.feed(audio.wav.subarray(offset, offset + chunk));
    }
    const result = await state.recognizer.flush();
    state.audio = result;
    setLivePhonemes(result.phonemesText);
    setStatus("liveStatus", "live.done");
    await runSearch(result.phonemesText);
  } catch (err) {
    console.error(err);
    setStatus("liveStatus", "live.fileError", { message: String(err) });
  } finally {
    state.fileBusy = false;
    state.recognizer = null;
    event.target.value = "";
    enableMic();
  }
});

// ------------------------------------------------------------- search
function refLabel(result) {
  const arabic = getLang() === "ar";
  const startName = arabic ? result.sura_name : suraNameEn(result.start[0]);
  const start = t("ref.start", {
    name: startName,
    sura: result.start[0],
    aya: result.start[1],
  });
  const same = result.end[0] === result.start[0];
  const end = same
    ? String(result.end[1])
    : t("ref.start", {
        name: arabic ? result.end_sura_name : suraNameEn(result.end[0]),
        sura: result.end[0],
        aya: result.end[1],
      });
  return `${start} ${t("ref.arrow")} ${end}`;
}

async function runSearch(phonemesText) {
  if (state.searching) return;
  if (!phonemesText.trim()) {
    setStatus("searchStatus", "search.noText");
    return;
  }
  state.searching = true;
  state.explanation = null;
  state.activeErrorIndex = null;
  setStatus("searchStatus", "search.searching");
  try {
    const ratio = Number($("errRatio").value);
    const out = quranSearch(phonemesText, ratio);
    state.results = out.results || [];
    if (!state.results.length) {
      $("resultSection").hidden = true;
      $("othersSection").hidden = true;
      setStatus("searchStatus", "search.noResults");
      return;
    }
    renderResults();
    selectResult(0);
  } catch (err) {
    console.error(err);
    setStatus("searchStatus", "search.error", { message: String(err) });
  } finally {
    state.searching = false;
  }
}

function renderResults() {
  const container = $("otherResults");
  container.replaceChildren();
  if (state.results.length < 2) {
    $("othersSection").hidden = true;
    return;
  }
  $("othersSection").hidden = false;
  state.results.forEach((result, index) => {
    const item = document.createElement("div");
    item.className = "result-item";
    item.dataset.index = index;
    item.classList.toggle("active", index === state.selected);
    const ref = document.createElement("div");
    ref.className = "ref";
    ref.textContent = refLabel(result);
    const text = document.createElement("div");
    text.className = "txt";
    text.textContent =
      result.uthmani.slice(0, 100) + (result.uthmani.length > 100 ? "…" : "");
    item.append(ref, text);
    item.addEventListener("click", () => selectResult(index));
    container.appendChild(item);
  });
}

function renderSelectedMeta() {
  const result = state.results[state.selected];
  if (!result) return;
  $("bestTitle").textContent = t("result.nOfM", {
    n: state.selected + 1,
    total: state.results.length,
  });
  $("bestMeta").textContent = refLabel(result);
}

function selectResult(index) {
  const result = state.results[index];
  if (!result) return;
  state.selected = index;
  state.activeErrorIndex = null;
  document.querySelectorAll(".result-item").forEach((item) => {
    item.classList.toggle("active", Number(item.dataset.index) === index);
  });

  try {
    const explanation = quranExplain(
      result.start[0],
      result.start[1],
      state.phonemesText,
      {
        snippet: result.uthmani,
        endSura: result.end[0],
        endAya: result.end[1],
        wordStart: result.start[2],
        wordEnd: result.end[2],
        settings: getMoshafSettings(),
      }
    );

    state.explanation = explanation;
    $("resultSection").hidden = false;
    renderSelectedMeta();
    renderAya(explanation);
    clearStatus("searchStatus");
  } catch (err) {
    console.error(err);
    setStatus("searchStatus", "search.explainError", {
      message: String(err),
    });
  }
}

// ------------------------------------------------------------- report render
function clearHighlights() {
  if (window.CSS && CSS.highlights) {
    CSS.highlights.delete("rt-error");
    CSS.highlights.delete("rt-error-active");
    CSS.highlights.delete("rt-rule");
  }
}

function makeRange(textNode, start, end) {
  const length = textNode.length;
  const s = Math.max(0, Math.min(start, length));
  const e = Math.max(s, Math.min(end, length));
  if (s === e) return null;
  const range = document.createRange();
  range.setStart(textNode, s);
  range.setEnd(textNode, e);
  return range;
}

function makeErrorRange(textNode, start, end) {
  const length = textNode.length;
  if (!length) return null;
  let s = Math.max(0, Math.min(start, length));
  let e = Math.max(s, Math.min(end, length));
  if (s === e) {
    // Insertions can have an empty Uthmani span. Point at the nearest
    // character instead of doing nothing.
    if (s < length) {
      e = s + 1;
    } else if (s > 0) {
      s -= 1;
      e = s + 1;
    } else {
      return null;
    }
  }
  return makeRange(textNode, s, e);
}

function ruleChip(rule) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "chip";
  chip.textContent =
    getLang() === "ar"
      ? rule.name_ar || rule.name_en || rule.type
      : rule.name_en || rule.name_ar || rule.type;
  if (rule.start !== undefined && rule.end !== undefined) {
    chip.dataset.start = rule.start;
    chip.dataset.end = rule.end;
    chip.classList.add("chip-click");
  }
  return chip;
}

function renderAya(explanation) {
  const uthmani = explanation.uthmani;
  const container = $("bestAya");
  container.replaceChildren();
  clearHighlights();

  const errors = [...explanation.errors].sort(
    (a, b) =>
      a.uthmani_pos[0] - b.uthmani_pos[0] ||
      a.uthmani_pos[1] - b.uthmani_pos[1]
  );

  const textNode = document.createTextNode(uthmani);
  container.appendChild(textNode);

  const supportsHighlights = !!(
    window.CSS &&
    CSS.highlights &&
    typeof window.Highlight === "function"
  );
  $("hlWarning").hidden = supportsHighlights;

  if (supportsHighlights) {
    const errorHighlight = new Highlight();
    for (const error of errors) {
      const range = makeErrorRange(
        textNode,
        error.uthmani_pos[0],
        error.uthmani_pos[1]
      );
      if (range) errorHighlight.add(range);
    }
    if (errors.length) CSS.highlights.set("rt-error", errorHighlight);
  }

  const full = $("fullAya");
  const fullLabel = $("fullAyaLabel");
  if (explanation.full_uthmani && explanation.full_uthmani !== uthmani) {
    full.hidden = false;
    fullLabel.hidden = false;
    full.textContent = explanation.full_uthmani;
  } else {
    full.hidden = true;
    fullLabel.hidden = true;
  }

  const panel = $("bestExplain");
  panel.replaceChildren();
  if (!errors.length) {
    state.activeErrorIndex = null;
    const ok = document.createElement("div");
    ok.className = "no-errors";
    ok.textContent = t("error.noErrors");
    panel.appendChild(ok);
    return;
  }

  const arabic = getLang() === "ar";
  const cards = [];
  const setActiveError = (index, { scroll = false, toggle = false } = {}) => {
    if (toggle && state.activeErrorIndex === index) {
      state.activeErrorIndex = null;
      cards.forEach((card) => card.classList.remove("active"));
      if (supportsHighlights) CSS.highlights.delete("rt-error-active");
      return;
    }
    state.activeErrorIndex = index;
    cards.forEach((card, i) => {
      card.classList.toggle("active", i === index);
    });
    if (supportsHighlights) {
      const error = errors[index];
      const range = makeErrorRange(
        textNode,
        error.uthmani_pos[0],
        error.uthmani_pos[1]
      );
      if (range) {
        const highlight = new Highlight();
        highlight.add(range);
        CSS.highlights.set("rt-error-active", highlight);
      } else {
        CSS.highlights.delete("rt-error-active");
      }
    }
    if (scroll) {
      container.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  errors.forEach((error, index) => {
    const card = document.createElement("div");
    card.className = `err-card type-${error.error_type}`;
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.addEventListener("click", (event) => {
      if (event.target.closest("button.chip")) return;
      setActiveError(index, { scroll: true, toggle: true });
    });
    card.addEventListener("keydown", (event) => {
      if (event.target.closest("button.chip")) return;
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        setActiveError(index, { scroll: true, toggle: true });
      }
    });

    const head = document.createElement("div");
    head.className = "err-head";
    const num = document.createElement("span");
    num.className = "err-num";
    num.textContent = String(index + 1);
    const type = document.createElement("span");
    type.className = "badge badge-type";
    type.textContent = enumLabel(ERROR_TYPE_KEYS, error.error_type);
    const op = document.createElement("span");
    op.className = "badge badge-op";
    op.textContent = enumLabel(SPEECH_TYPE_KEYS, error.speech_error_type);
    head.append(num, type, op);
    card.appendChild(head);

    const loc = document.createElement("div");
    loc.className = "line loc";
    loc.appendChild(document.createTextNode(`${t("error.location")}: `));
    const snippet = uthmani.slice(error.uthmani_pos[0], error.uthmani_pos[1]);
    const code = document.createElement("span");
    code.className = "uth-snippet";
    code.dir = "rtl";
    code.textContent = snippet || "—";
    loc.appendChild(code);
    card.appendChild(loc);

    const expectedNames = arabic
      ? error.expected_names_ar ?? error.expected_names
      : error.expected_names_en ?? error.expected_names;
    const predictedNames = arabic
      ? error.predicted_names_ar ?? error.predicted_names
      : error.predicted_names_en ?? error.predicted_names;

    if (error.error_type === "normal") {
      const line = document.createElement("div");
      line.className = "line";
      if (error.speech_error_type === "replace") {
        line.textContent = `${t("error.expected")}: ${expectedNames} — ${t(
          "error.heard"
        )}: ${predictedNames}`;
      } else if (error.speech_error_type === "insert") {
        line.textContent = `${t("error.added")}: ${predictedNames}`;
      } else {
        line.textContent = `${t("error.deleted")}: ${expectedNames}`;
      }
      card.appendChild(line);
    } else if (error.error_type === "tashkeel") {
      const line = document.createElement("div");
      line.className = "line";
      const expected = arabic
        ? error.expected_tashkeel_ar
        : error.expected_tashkeel_en;
      const heard = arabic
        ? error.predicted_tashkeel_ar
        : error.predicted_tashkeel_en;
      const expectedLabel =
        expected ||
        (TASHKEEL_KEYS[error.expected_tashkeel]
          ? t(TASHKEEL_KEYS[error.expected_tashkeel])
          : error.expected_tashkeel) ||
        "—";
      const heardLabel =
        heard ||
        (TASHKEEL_KEYS[error.predicted_tashkeel]
          ? t(TASHKEEL_KEYS[error.predicted_tashkeel])
          : error.predicted_tashkeel) ||
        "—";
      line.textContent = `${t("error.correctHaraka")}: ${expectedLabel} — ${t(
        "error.heardHaraka"
      )}: ${heardLabel}`;
      card.appendChild(line);
    }

    if (error.error_type !== "normal") {
      const ruleSections = [
        ["error.refRules", error.ref_rules],
        ["error.insertedRules", error.inserted_rules],
        ["error.replacedRules", error.replaced_rules],
        ["error.missingRules", error.missing_rules],
      ];
      for (const [key, rules] of ruleSections) {
        if (!rules || !rules.length) continue;
        const line = document.createElement("div");
        line.className = "line";
        line.appendChild(document.createTextNode(`${t(key)}: `));
        for (const rule of rules) {
          const chip = ruleChip(rule);
          if (chip.dataset.start !== undefined && supportsHighlights) {
            chip.addEventListener("click", (event) => {
              event.stopPropagation();
              if (chip.classList.contains("active")) {
                CSS.highlights.delete("rt-rule");
                chip.classList.remove("active");
                return;
              }
              const range = makeRange(
                textNode,
                Number(chip.dataset.start),
                Number(chip.dataset.end)
              );
              const highlight = new Highlight();
              if (range) highlight.add(range);
              CSS.highlights.set("rt-rule", highlight);
              document.querySelectorAll("button.chip.active").forEach((el) => {
                el.classList.remove("active");
              });
              chip.classList.add("active");
            });
          }
          line.appendChild(chip);
          line.appendChild(document.createTextNode(" "));
        }
        card.appendChild(line);
      }
    }

    if (error.expected_len !== -1) {
      const count = document.createElement("div");
      count.className = "line count";
      count.textContent = t("error.countChanged", {
        expected: error.expected_len,
        heard: error.predicted_len,
      });
      card.appendChild(count);
    }

    panel.appendChild(card);
    cards.push(card);
  });

  if (
    state.activeErrorIndex !== null &&
    state.activeErrorIndex >= 0 &&
    state.activeErrorIndex < cards.length
  ) {
    setActiveError(state.activeErrorIndex);
  } else {
    state.activeErrorIndex = null;
  }
}

function syncLanguageUi() {
  updateLangToggle();
  renderWarnings();
  renderAllStatuses();
  if (state.moshafSchema) buildMoshafForm();
  else {
    $("moshafForm").textContent = t(
      state.moshafSchemaError ? "settings.schemaError" : "settings.loading"
    );
  }
  updateCacheInfo();
  if (state.results.length) {
    renderResults();
    renderSelectedMeta();
    if (state.explanation) renderAya(state.explanation);
  }
}

$("langToggle").addEventListener("click", () => {
  setLang(getLang() === "ar" ? "en" : "ar");
  syncLanguageUi();
});

// ------------------------------------------------------------- boot
updateLangToggle();
renderWarnings();
loadMoshafSchema();
updateCacheInfo();
boot();
