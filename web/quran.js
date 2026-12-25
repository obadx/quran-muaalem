// Pyodide bridge: runs the REAL quran-transcript package in the browser —
// PhoneticSearch, quran_phonetizer, explain_error.
let pyodide = null;
let ready = false;
let manifest = null;

export async function initQuran(update) {
  if (ready) return manifest;
  update("quran.manifest");
  const manifestResp = await fetch("data/manifest.json", { cache: "no-store" });
  if (!manifestResp.ok) {
    throw new Error(
      `Could not load data/manifest.json (HTTP ${manifestResp.status})`
    );
  }
  manifest = await manifestResp.json();
  if (!manifest || !manifest.wheel || !manifest.version) {
    throw new Error("Invalid data/manifest.json");
  }

  update("quran.pyodide");
  pyodide = await loadPyodide({
    indexURL: "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/",
  });

  update("quran.numpy");
  await pyodide.loadPackage("numpy");
  update("quran.micropip");
  await pyodide.loadPackage("micropip");
  await pyodide.loadPackage("pydantic"); // includes pydantic-core (Pyodide build)
  const micropip = pyodide.pyimport("micropip");

  update("quran.deps");
  await micropip.install(manifest.deps.map((name) => `data/${name}`));

  update("quran.wheel");
  // deps=False: numpy/pydantic-levenstein handled above; fuzzysearch and
  // xmltodict installed above; the C `Levenshtein` dependency is provided
  // by our pure-Python shim just below (validated opcode-for-opcode).
  await micropip.install(`data/${manifest.wheel}`, { deps: false });

  // Pure-python Levenshtein port (C ext is unavailable under Pyodide).
  // build busts stale browser caches when the package changes.
  const levenshtein = manifest.levenshtein || "Levenshtein.py";
  const shimResp = await fetch(
    `data/${levenshtein}?v=${encodeURIComponent(manifest.build || manifest.version)}`
  );
  if (!shimResp.ok) throw new Error(`Failed to load data/${levenshtein}`);
  const sitePackages = pyodide.runPython(
    "import sysconfig; sysconfig.get_paths()['purelib']"
  );
  pyodide.FS.writeFile(
    `${sitePackages}/Levenshtein.py`,
    await shimResp.text(),
    { encoding: "utf8" }
  );

  update("quran.index");
  // Initialize the search index/class once (whole-Quran index load).
  pyodide.runPython(`
from quran_transcript import Aya, MoshafAttributes, quran_phonetizer, explain_error
from quran_transcript import alphabet as alph
from quran_transcript.phonetics.search import PhoneticSearch, NoPhonemesSearchResult

MOSHAF = MoshafAttributes(
    rewaya="hafs",
    madd_monfasel_len=4,
    madd_mottasel_len=4,
    madd_mottasel_waqf=4,
    madd_aared_len=4,
    tasheel_or_madd="madd",
)

# MoshafAttributes has no pydantic defaults for the four madd fields; these
# are the model's training settings and the UI form's initial values.
DEFAULT_MOSHAF = {
    "rewaya": "hafs",
    "madd_monfasel_len": 4,
    "madd_mottasel_len": 4,
    "madd_mottasel_waqf": 4,
    "madd_aared_len": 4,
    "tasheel_or_madd": "madd",
}
ps = PhoneticSearch()
_ = ps.search("ءَعُۥذُبِللَااهِمِنَششَيطَاانِررَجِۦۦۦۦم", error_ratio=0.2)

import json

TASHKEEL_TO_PH = {
    "fatha": alph.phonetics.fatha,
    "dama": alph.phonetics.dama,
    "kasra": alph.phonetics.kasra,
}

def _tashkeel_name(value, lang):
    if value is None:
        return None
    if value == "skoon":
        return "سكون" if lang == "ar" else "Sukoon"
    ph_char = TASHKEEL_TO_PH.get(value)
    if ph_char is None:
        ph_char = value if value in alph.ph_to_name else None
    if ph_char is None:
        return value
    name = alph.ph_to_name[ph_char]
    return getattr(name, lang, None) or name.en

def _rules_to_ar(rules):
    out = []
    for rule in rules:
        item = {
            "type": rule.rule_type.name,
            "name_ar": rule.name.ar or rule.rule_type.name,
            "name_en": rule.name.en or rule.rule_type.name,
            "description_ar": rule.description.ar or "",
        }
        # The report highlights the union of the pivot and its dependencies.
        spans = [rule.uth_pivot, *rule.uth_deps]
        valid = [s for s in spans if s[0] >= 0 and s[1] >= 0]
        if valid:
            item["start"] = min(s[0] for s in valid)
            item["end"] = max(s[1] for s in valid)
        # Do not carry meaningless -1 lengths (golden_len) to the UI.
        golden_len = getattr(rule, "golden_len", -1)
        if golden_len is not None and golden_len != -1:
            item["golden_len"] = golden_len
        out.append(item)
    return out

def quran_search(query, error_ratio=0.1):
    # The CTC decode already drops PAD/EOS, but be defensive if a caller
    # passes raw ids or a string with stray whitespace.
    query = (query or "").strip()
    if not query:
        return json.dumps({"results": []})
    try:
        results = ps.search(query, error_ratio=error_ratio)
    except NoPhonemesSearchResult:
        return json.dumps({"results": []})
    outs = []
    for r in results:
        uth = ps.get_uthmani_from_result(r)
        start_aya = Aya(r.start.sura_idx, r.start.aya_idx).get()
        end_aya = Aya(r.end.sura_idx, r.end.aya_idx).get()
        outs.append({
            "start": [r.start.sura_idx, r.start.aya_idx, r.start.uthmani_word_idx],
            "end": [r.end.sura_idx, r.end.aya_idx, r.end.uthmani_word_idx],
            "sura_name": start_aya.sura_name,
            "end_sura_name": end_aya.sura_name,
            "uthmani": uth,
        })
    return json.dumps({"results": outs})

def quran_explain(sura, aya_idx, predicted_ph, snippet=None, word_start=None,
                  end_sura=None, end_aya=None, word_end=None, settings_json=None):
    """Correct against the EXACT matched segment (search start/end words).

    The segment's uthmani words are taken from the search result span, joined
    and phonetized with the user's MoshafAttributes settings as ground truth,
    then explain_error runs on that segment only (never the whole aya).
    """
    aya_obj = Aya(sura, aya_idx)
    full_uthmani = aya_obj.get().uthmani

    text = snippet
    if word_start is not None and word_end is not None:
        words = []
        cur_sura, cur_aya = sura, aya_idx
        first = True
        # NOTE: Aya.step() has an off-by-one bug (internal indices are
        # 0-based), so advance the indices manually.
        for _ in range(20):  # safety: segments never span more ayat
            a = Aya(cur_sura, cur_aya).get()
            is_end = cur_sura == end_sura and cur_aya == end_aya
            words.extend(
                a.uthmani_words[
                    (word_start if first else 0):(word_end + 1 if is_end else None)
                ]
            )
            if is_end:
                break
            first = False
            if cur_aya < a.num_ayat_in_sura:
                cur_aya += 1
            else:
                cur_sura, cur_aya = cur_sura + 1, 1
        text = " ".join(words)
    if not text:
        text = full_uthmani

    settings = json.loads(settings_json) if settings_json else {}
    moshaf_kwargs = {**DEFAULT_MOSHAF, **settings}
    # null means "auto" in the UI → fall back to the default value.
    moshaf_kwargs = {k: v for k, v in moshaf_kwargs.items() if v is not None}
    moshaf = MoshafAttributes(**moshaf_kwargs)

    # explain_error aligns the CTC prediction against the reference phoneme
    # stream. The CTC prediction has no spaces, so the reference must also be
    # space-free; otherwise the alignment can attach an error to the wrong
    # Uthmani span (e.g. a meem-count error on "ثِير" instead of "مِّ").
    ph_out = quran_phonetizer(text, moshaf, remove_spaces=True)
    errors = explain_error(
        uthmani_text=text,
        ref_ph_text=ph_out.phonemes,
        predicted_ph_text=(predicted_ph or "").replace(" ", "").strip(),
        mappings=ph_out.mappings,
    )
    out_errors = []

    def names(ph_text, lang):
        parts = []
        for ch in ph_text:
            if ch in alph.ph_to_name:
                name = alph.ph_to_name[ch]
                parts.append(getattr(name, lang, None) or name.en or ch)
            else:
                parts.append(ch)
        return " + ".join(parts)

    for err in errors:
        expected_names_ar = names(err.expected_ph, "ar")
        expected_names_en = names(err.expected_ph, "en")
        predicted_names_ar = names(err.preditected_ph, "ar")
        predicted_names_en = names(err.preditected_ph, "en")
        out_errors.append({
            "error_type": str(err.error_type),
            "speech_error_type": str(err.speech_error_type),
            "uthmani_pos": list(err.uthmani_pos),
            "ph_pos": list(err.ph_pos),
            "expected_ph": err.expected_ph,
            "predicted_ph": err.preditected_ph,
            "expected_len": err.expected_len,
            "predicted_len": err.predicted_len,
            "expected_names": expected_names_ar,
            "predicted_names": predicted_names_ar,
            "expected_names_ar": expected_names_ar,
            "expected_names_en": expected_names_en,
            "predicted_names_ar": predicted_names_ar,
            "predicted_names_en": predicted_names_en,
            "expected_tashkeel": err.expected_tashkeel,
            "predicted_tashkeel": err.predicted_tashkeel,
            "expected_tashkeel_ar": _tashkeel_name(err.expected_tashkeel, "ar"),
            "expected_tashkeel_en": _tashkeel_name(err.expected_tashkeel, "en"),
            "predicted_tashkeel_ar": _tashkeel_name(err.predicted_tashkeel, "ar"),
            "predicted_tashkeel_en": _tashkeel_name(err.predicted_tashkeel, "en"),
            "ref_rules": _rules_to_ar(err.ref_tajweed_rules),
            "inserted_rules": _rules_to_ar(err.inserted_tajweed_rules),
            "replaced_rules": _rules_to_ar(err.replaced_tajweed_rules),
            "missing_rules": _rules_to_ar(err.missing_tajweed_rules),
        })
    return json.dumps({
        "uthmani": text,
        "full_uthmani": full_uthmani,
        "ref_ph": ph_out.phonemes,
        "errors": out_errors,
        "moshaf": settings,
    })

def quran_moshaf_schema():
    return json.dumps(MoshafAttributes.model_json_schema())

def quran_moshaf_defaults():
    return json.dumps(DEFAULT_MOSHAF)
`);
  ready = true;
  update("quran.ready");
  return manifest;
}

export function quranVersion() {
  return manifest ? manifest.version : "";
}

export function quranSearch(query, errorRatio = 0.1) {
  if (!ready) throw new Error("quran-transcript is not ready yet");
  const raw = pyodide.runPython(`quran_search(${JSON.stringify(query)}, ${errorRatio})`);
  return JSON.parse(raw);
}

export function quranExplain(
  sura,
  aya,
  predictedPh,
  { snippet = null, endSura = null, endAya = null, wordStart = null, wordEnd = null, settings = null } = {}
) {
  if (!ready) throw new Error("quran-transcript is not ready yet");
  const raw = pyodide.runPython(
    `quran_explain(${sura}, ${aya}, ${JSON.stringify(predictedPh)}, ` +
      `${snippet ? JSON.stringify(snippet) : "None"}, ` +
      `${wordStart === null ? "None" : wordStart}, ` +
      `${endSura === null ? "None" : endSura}, ` +
      `${endAya === null ? "None" : endAya}, ` +
      `${wordEnd === null ? "None" : wordEnd}, ` +
      `${settings ? JSON.stringify(JSON.stringify(settings)) : "None"})`
  );
  return JSON.parse(raw);
}

export function quranMoshafSchema() {
  if (!ready) throw new Error("quran-transcript is not ready yet");
  return JSON.parse(pyodide.runPython("quran_moshaf_schema()"));
}

export function quranMoshafDefaults() {
  if (!ready) throw new Error("quran-transcript is not ready yet");
  return JSON.parse(pyodide.runPython("quran_moshaf_defaults()"));
}
