// Small dependency-free UI translation layer. The Quran text itself always
// stays Arabic/RTL; only the interface chrome switches direction and language.

const STORAGE_KEY = "ui_lang";

const STRINGS = {
  ar: {
    "app.title": "المعلم القرآني",
    "header.title": "المعلم القرآني",
    "lang.english": "English",
    "lang.arabic": "العربية",
    "lang.switchToEnglish": "التبديل إلى الإنجليزية",
    "lang.switchToArabic": "التبديل إلى العربية",

    "legend.error": "موضع الخطأ",
    "legend.rule": "موضع القاعدة",

    "advisory.title": "تنبيه ذكاء اصطناعي:",
    "advisory.titleEn": "AI advisory:",
    "advisory.ar":
      "هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة.",
    "advisory.en":
      "This Quranic Teacher is an AI model that may make mistakes. It is an aid only and must not be relied upon or used as a substitute for an authorized teacher.",

    "note.title": "قبل التسجيل",
    "note.body":
      "لتصحيح التلاوة، يجب أن يكون البدء صحيحًا والوقف صحيحًا، وألا يكون في المقطع الواحد أكثر من وقف واحد؛ لأن ميزة التصحيح تعمل على مقطع واحد. النموذج يدعم التسميع، لكن التصحيح أثناء التسميع ميزة مستقبلية إن شاء الله.",

    "status.model.loading": "جارٍ تحميل النموذج…",
    "status.quran.loading": "جارٍ تحميل البحث والتصحيح…",
    "model.runtime": "تحميل بيئة LiteRT.js…",
    "model.cached": "تحميل {file} من الذاكرة المحلية…",
    "model.processorDownload": "تنزيل معالج الصوت fp32…",
    "model.processorCompile": "ترجمة معالج الصوت (خيط واحد)…",
    "model.modelDownload": "تنزيل نموذج FastConformer int8…",
    "model.modelCompile":
      "ترجمة نموذج FastConformer int8 ({threads} خيوط)…",
    "model.ready": "النموذج جاهز",
    "model.readyInfo":
      "النموذج int8 جاهز — النموذج {threads} خيوط · المعالج {processorThreads}",
    "model.readyInfoLow":
      "النموذج int8 جاهز — خيط واحد · السبب: {reason}",
    "model.failed": "فشل تحميل النموذج: {message}",
    "model.singleThread":
      "تنبيه: SharedArrayBuffer غير متاح، لذلك يعمل النموذج بخيط واحد.",
    "model.notLoaded": "النموذج غير محمّل",

    "quran.manifest": "قراءة بيانات حزمة quran-transcript…",
    "quran.pyodide": "تحميل بيئة بايثون (Pyodide)…",
    "quran.numpy": "تحميل numpy…",
    "quran.micropip": "تحميل micropip…",
    "quran.deps": "تثبيت fuzzysearch + xmltodict…",
    "quran.wheel": "تثبيت حزمة quran-transcript داخل المتصفح…",
    "quran.index": "تهيئة البحث الصوتي في القرآن…",
    "quran.ready": "حزمة quran-transcript جاهزة (تعمل داخل المتصفح)",
    "quran.readyInfo": "البحث والتصحيح جاهزان (quran-transcript {version})",
    "quran.failed": "فشل تحميل quran-transcript: {message}",
    "quran.notReady": "quran-transcript غير جاهز بعد",

    "mic.aria": "تسجيل التلاوة",
    "mic.stop": "إيقاف",
    "live.label": "الفونيمات المسموعة",
    "live.listening": "يستمع… (المستوى {level}%)",
    "live.openMic": "جارٍ فتح الميكروفون…",
    "live.finishing": "إنهاء المعالجة…",
    "live.done": "تم التعرف — راجع النتيجة أدناه.",
    "live.micError": "تعذّر فتح الميكروفون: {message}",
    "live.processingError": "خطأ أثناء المعالجة: {message}",
    "live.fileDecode": "فك ترميز الملف…",
    "live.fileRecognizing": "جارٍ التعرف على الفونيمات…",
    "live.fileError": "خطأ في الملف: {message}",
    "live.secureContext": "الميكروفون يتطلب HTTPS أو localhost.",
    "warn.micSecure":
      "الميكروفون يتطلب HTTPS أو localhost — افتح الصفحة عبر HTTPS أو على localhost.",
    "warn.mobileMemory":
      "تنبيه: نموذج int8 حجمه ~120MB. إن فشل التحميل أو التشغيل فقد لا تكفي ذاكرة الجهاز.",

    "settings.summary": "إعدادات القراءة والتصحيح",
    "settings.note":
      "تُستخدم هذه الإعدادات في النسخة المرجعية التي تُقارن بها تلاوتك. النموذج مُدرَّب على مستوى الفونيمات فقط.",
    "settings.loading": "جارٍ تحميل الإعدادات…",
    "settings.basic": "أساسي",
    "settings.advanced": "متقدم ({n} حقلاً)",
    "settings.auto": "تلقائي",
    "settings.reset": "استعادة الافتراضي",
    "settings.cacheInfo": "الملفات المحفوظة: {n} ملف (~{mb}MB)",
    "settings.noCache": "لا توجد ملفات محفوظة — سيُنزَّل النموذج في المرة الأولى.",
    "settings.clearCache": "حذف الملفات المحفوظة",
    "settings.cleared": "تم حذف الملفات المحفوظة.",
    "settings.schemaError": "تعذّر تحميل إعدادات القراءة.",
    "settings.errRatio": "نسبة الأخطاء في البحث",
    "settings.upload": "أو ارفع ملفًا صوتيًا",
    "diag.summary": "التشخيص",
    "diag.hint":
      "افتح هذا القسم إذا كان النموذج يعمل بخيط واحد أو إذا كان التسجيل غير واضح.",
    "diag.copy": "نسخ التشخيص",
    "diag.copied": "تم نسخ التشخيص.",

    "search.noText": "لم يُسمع نص كافٍ — أعد التسجيل بميكروفون قريب.",
    "search.searching": "جارٍ البحث في القرآن…",
    "search.noResults": "لا توجد نتائج — جرّب رفع نسبة الأخطاء.",
    "search.error": "خطأ في البحث: {message}",
    "search.explainError": "خطأ في التصحيح: {message}",

    "result.best": "أفضل نتيجة",
    "result.nOfM": "نتيجة {n} من {total}",
    "result.otherHeading": "نتائج البحث الأخرى",
    "result.fullContext": "الآية كاملة للسياق",

    "error.noErrors": "لا توجد أخطاء وفق المحاذاة الحالية.",
    "error.location": "الموضع",
    "error.expected": "المتوقع",
    "error.heard": "المسموع",
    "error.added": "أُضيف",
    "error.deleted": "حُذف",
    "error.countChanged": "تغيّر العدد: المتوقع {expected} — المسموع {heard}",
    "error.refRules": "القواعد المرجعية",
    "error.insertedRules": "أُضيفت",
    "error.replacedRules": "استُبدلت",
    "error.missingRules": "فُقدت",
    "error.correctHaraka": "الحركة الصحيحة",
    "error.heardHaraka": "المسموعة",
    "error.type.normal": "عادي",
    "error.type.tajweed": "تجويد",
    "error.type.tashkeel": "حركات",
    "error.op.replace": "استبدال",
    "error.op.delete": "حذف",
    "error.op.insert": "إضافة",
    "error.tashkeel.fatha": "فتحة",
    "error.tashkeel.dama": "ضمة",
    "error.tashkeel.kasra": "كسرة",
    "error.tashkeel.skoon": "سكون",

    "warn.highlight":
      "هذا المتصفح لا يدعم CSS Custom Highlight API، لذا لن تظهر التمييزات الدقيقة داخل الآية. ستظهر الأخطاء في البطاقات أدناه.",
    "footer.text":
      "يعمل النموذج بالكامل على جهازك — لا يُرفع الصوت إلى أي خادم.",
    "links.model": "النموذج على Hugging Face",
    "links.repo": "المشروع على GitHub",

    "ref.start": "سورة {name} ({sura}) : {aya}",
    "ref.arrow": "←",
  },

  en: {
    "app.title": "The Quranic Teacher",
    "header.title": "The Quranic Teacher",
    "lang.english": "English",
    "lang.arabic": "العربية",
    "lang.switchToEnglish": "Switch to English",
    "lang.switchToArabic": "Switch to Arabic",

    "legend.error": "Error position",
    "legend.rule": "Rule position",

    "advisory.title": "تنبيه ذكاء اصطناعي:",
    "advisory.titleEn": "AI advisory:",
    "advisory.ar":
      "هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة.",
    "advisory.en":
      "This Quranic Teacher is an AI model that may make mistakes. It is an aid only and must not be relied upon or used as a substitute for an authorized teacher.",

    "note.title": "Before recording",
    "note.body":
      "For recitation correction, start at a correct point and stop at a valid stopping point. Do not use more than one stop within the same segment, because correction works on one segment. The model supports recitation, but live correction during recitation is a future feature, in shaa Allah.",

    "status.model.loading": "Loading the model…",
    "status.quran.loading": "Loading search and correction…",
    "model.runtime": "Loading the LiteRT.js runtime…",
    "model.cached": "Loading {file} from local cache…",
    "model.processorDownload": "Downloading the fp32 audio processor…",
    "model.processorCompile": "Compiling the audio processor (1 thread)…",
    "model.modelDownload": "Downloading the FastConformer int8 model…",
    "model.modelCompile":
      "Compiling the FastConformer int8 model ({threads} threads)…",
    "model.ready": "Model ready",
    "model.readyInfo":
      "The int8 model is ready — model {threads} threads · processor {processorThreads}",
    "model.readyInfoLow":
      "The int8 model is ready — single thread · reason: {reason}",
    "model.failed": "Model load failed: {message}",
    "model.singleThread":
      "Note: SharedArrayBuffer is unavailable, so the model is running on a single thread.",
    "model.notLoaded": "Model is not loaded",

    "quran.manifest": "Reading the quran-transcript build manifest…",
    "quran.pyodide": "Loading the Python runtime (Pyodide)…",
    "quran.numpy": "Loading numpy…",
    "quran.micropip": "Loading micropip…",
    "quran.deps": "Installing fuzzysearch + xmltodict…",
    "quran.wheel": "Installing quran-transcript in the browser…",
    "quran.index": "Initializing the Quran phonetic search index…",
    "quran.ready": "The quran-transcript package is ready (running in the browser)",
    "quran.readyInfo": "Search and correction ready (quran-transcript {version})",
    "quran.failed": "quran-transcript failed to load: {message}",
    "quran.notReady": "quran-transcript is not ready yet",

    "mic.aria": "Record recitation",
    "mic.stop": "Stop",
    "live.label": "Recognized phonemes",
    "live.listening": "Listening… (level {level}%)",
    "live.openMic": "Opening the microphone…",
    "live.finishing": "Finishing processing…",
    "live.done": "Recognized — review the result below.",
    "live.micError": "Could not open the microphone: {message}",
    "live.processingError": "Processing error: {message}",
    "live.fileDecode": "Decoding the audio file…",
    "live.fileRecognizing": "Recognizing phonemes…",
    "live.fileError": "Audio file error: {message}",
    "live.secureContext": "The microphone requires HTTPS or localhost.",
    "warn.micSecure":
      "The microphone requires HTTPS or localhost — open the page over HTTPS or on localhost.",
    "warn.mobileMemory":
      "Note: the int8 model is ~120 MB. If loading or inference fails, the device may not have enough memory.",

    "settings.summary": "Recitation and correction settings",
    "settings.note":
      "These settings are used for the reference version your recitation is compared against. The model is trained on the phonemes level only.",
    "settings.loading": "Loading settings…",
    "settings.basic": "Basic",
    "settings.advanced": "Advanced ({n} fields)",
    "settings.auto": "Auto",
    "settings.reset": "Restore defaults",
    "settings.cacheInfo": "Cached files: {n} (~{mb} MB)",
    "settings.noCache":
      "No cached files — the model will download on first use.",
    "settings.clearCache": "Delete cached files",
    "settings.cleared": "Cached files deleted.",
    "settings.schemaError": "Could not load recitation settings.",
    "settings.errRatio": "Search error ratio",
    "settings.upload": "Or upload an audio file",
    "diag.summary": "Diagnostics",
    "diag.hint":
      "Open this if the model is running on one thread or the recording sounds unclear.",
    "diag.copy": "Copy diagnostics",
    "diag.copied": "Diagnostics copied.",

    "search.noText":
      "Not enough speech was recognized — try recording closer to the microphone.",
    "search.searching": "Searching the Quran…",
    "search.noResults": "No results — try increasing the error ratio.",
    "search.error": "Search error: {message}",
    "search.explainError": "Correction error: {message}",

    "result.best": "Best match",
    "result.nOfM": "Result {n} of {total}",
    "result.otherHeading": "Other search results",
    "result.fullContext": "Full verse for context",

    "error.noErrors": "No errors under the current alignment.",
    "error.location": "Location",
    "error.expected": "Expected",
    "error.heard": "Heard",
    "error.added": "Added",
    "error.deleted": "Deleted",
    "error.countChanged": "Count changed: expected {expected} — heard {heard}",
    "error.refRules": "Reference rules",
    "error.insertedRules": "Added",
    "error.replacedRules": "Replaced",
    "error.missingRules": "Missing",
    "error.correctHaraka": "Correct haraka",
    "error.heardHaraka": "Heard haraka",
    "error.type.normal": "Normal",
    "error.type.tajweed": "Tajweed",
    "error.type.tashkeel": "Tashkeel",
    "error.op.replace": "Substitution",
    "error.op.delete": "Deletion",
    "error.op.insert": "Insertion",
    "error.tashkeel.fatha": "Fatha",
    "error.tashkeel.dama": "Damma",
    "error.tashkeel.kasra": "Kasra",
    "error.tashkeel.skoon": "Sukoon",

    "warn.highlight":
      "This browser does not support the CSS Custom Highlight API, so precise in-verse highlights will not show. The errors will still appear in the cards below.",
    "footer.text":
      "The model runs entirely on your device — audio is never uploaded.",
    "links.model": "Model on Hugging Face",
    "links.repo": "Project on GitHub",

    "ref.start": "Surah {name} ({sura}): {aya}",
    "ref.arrow": "→",
  },
};

// Standard English transliterations, indexed by 1-based sura number.
const SURA_NAMES_EN = [
  "Al-Fatihah", "Al-Baqarah", "Ali 'Imran", "An-Nisa", "Al-Ma'idah",
  "Al-An'am", "Al-A'raf", "Al-Anfal", "At-Tawbah", "Yunus",
  "Hud", "Yusuf", "Ar-Ra'd", "Ibrahim", "Al-Hijr",
  "An-Nahl", "Al-Isra", "Al-Kahf", "Maryam", "Taha",
  "Al-Anbya", "Al-Hajj", "Al-Mu'minun", "An-Nur", "Al-Furqan",
  "Ash-Shu'ara", "An-Naml", "Al-Qasas", "Al-'Ankabut", "Ar-Rum",
  "Luqman", "As-Sajdah", "Al-Ahzab", "Saba", "Fatir",
  "Ya-Sin", "As-Saffat", "Sad", "Az-Zumar", "Ghafir",
  "Fussilat", "Ash-Shuraa", "Az-Zukhruf", "Ad-Dukhan", "Al-Jathiyah",
  "Al-Ahqaf", "Muhammad", "Al-Fath", "Al-Hujurat", "Qaf",
  "Adh-Dhariyat", "At-Tur", "An-Najm", "Al-Qamar", "Ar-Rahman",
  "Al-Waqi'ah", "Al-Hadid", "Al-Mujadila", "Al-Hashr", "Al-Mumtahanah",
  "As-Saf", "Al-Jumu'ah", "Al-Munafiqun", "At-Taghabun", "At-Talaq",
  "At-Tahrim", "Al-Mulk", "Al-Qalam", "Al-Haqqah", "Al-Ma'arij",
  "Nuh", "Al-Jinn", "Al-Muzzammil", "Al-Muddaththir", "Al-Qiyamah",
  "Al-Insan", "Al-Mursalat", "An-Naba", "An-Nazi'at", "'Abasa", "At-Takwir",
  "Al-Infitar", "Al-Mutaffifin", "Al-Inshiqaq", "Al-Buruj", "At-Tariq",
  "Al-A'la", "Al-Ghashiyah", "Al-Fajr", "Al-Balad", "Ash-Shams",
  "Al-Layl", "Ad-Duhaa", "Ash-Sharh", "At-Tin", "Al-'Alaq",
  "Al-Qadr", "Al-Bayyinah", "Az-Zalzalah", "Al-'Adiyat", "Al-Qari'ah",
  "At-Takathur", "Al-'Asr", "Al-Humazah", "Al-Fil", "Quraysh",
  "Al-Ma'un", "Al-Kawthar", "Al-Kafirun", "An-Nasr", "Al-Masad",
  "Al-Ikhlas", "Al-Falaq", "An-Nas",
];

function detectLanguage() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored === "ar" || stored === "en") return stored;
  } catch {
    /* storage may be unavailable */
  }
  const browser = (
    (typeof navigator !== "undefined" && navigator.language) ||
    ""
  ).toLowerCase();
  return browser.startsWith("ar") ? "ar" : "en";
}

let currentLang = detectLanguage();

function applyLanguageAttributes() {
  if (typeof document === "undefined") return;
  document.documentElement.lang = currentLang;
  document.documentElement.dir = currentLang === "ar" ? "rtl" : "ltr";
  document.documentElement.classList.toggle("lang-en", currentLang === "en");
}

export function getLang() {
  return currentLang;
}

export function setLang(lang, { persist = true } = {}) {
  if (lang !== "ar" && lang !== "en") return currentLang;
  currentLang = lang;
  if (persist) {
    try {
      localStorage.setItem(STORAGE_KEY, lang);
    } catch {
      /* storage may be unavailable */
    }
  }
  applyLanguageAttributes();
  applyTranslations();
  return currentLang;
}

export function initI18n() {
  applyLanguageAttributes();
  applyTranslations();
  return currentLang;
}

export function t(key, params = {}) {
  const table = STRINGS[currentLang] || STRINGS.ar;
  let value = table[key] ?? STRINGS.ar[key] ?? key;
  value = String(value).replace(/\{(\w+)\}/g, (_, name) =>
    params[name] === undefined ? `{${name}}` : String(params[name])
  );
  return value;
}

export function applyTranslations(
  root = typeof document !== "undefined" ? document : null
) {
  if (!root) return;
  root.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  root.querySelectorAll("[data-i18n-aria]").forEach((el) => {
    el.setAttribute("aria-label", t(el.dataset.i18nAria));
  });
  if (typeof document !== "undefined") document.title = t("app.title");
}

export function suraNameEn(suraIndex) {
  return SURA_NAMES_EN[suraIndex - 1] || `Surah ${suraIndex}`;
}
